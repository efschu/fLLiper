# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-WIDE-ROUND: the recurrent layers of both models as the server runs them -- their backend, the pools, the metadata of a recorded round, the commit -- on random rows, in rounds of the
drafter's width one after the other and in one wide round. Used by test_formhp_wide_round_real_1223 (Triton's interpreter, small) and by the probe on the card (karte/experten/breit_lesen_karte.py, the
models' real sizes, bf16)."""
from __future__ import annotations

import contextlib
import types
from typing import Any, Dict, Optional, Sequence

import torch

from flliper.srt.speculative import formhp_short_read as SR
from flliper.srt.speculative import formhp_wide_round as WR

SLOT, KEPT, ROW, KW, AT = 5, (7, 2, 8), 3, 4, 99


@contextlib.contextmanager
def on_a_card(want: bool = True):
    """The commit's two copies refuse a tensor that is on no card."""
    if not want or "is_cuda" in torch.Tensor.__dict__:
        yield
        return
    torch.Tensor.is_cuda = property(lambda self: True)
    try:
        yield
    finally:
        del torch.Tensor.is_cuda


def graphs(runner: Any, W: int) -> Any:
    return types.SimpleNamespace(num_tokens_per_bs=W, speculative_num_draft_tokens=W, speculative_num_steps=W - 1, _wide_active=None, max_bs=8, model_runner=runner)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt())


class Case:
    """``kind`` = "qwen" (GDN, the ring of records, conv folded into the verify) or "95B" (GDP, a state a step)."""

    def __init__(self, kind: str, wide: int, *, H: int, K: int, V: int, HV: int = 0, R: int = 3, device: str = "cpu", dtype: torch.dtype = torch.float32, layers: int = 2, seed: int = 3):
        self.kind, self.wide, self.device, self.dtype, self.L, self.W = kind, int(wide), device, dtype, layers, 8 if kind == "qwen" else 4
        self.H, self.HV, self.K, self.V, self.R = H, HV or H, K, V, R
        g, long = torch.Generator().manual_seed(seed), 3 * int(wide)
        rnd = lambda *s, sc=1.0, dt=dtype: (torch.randn(*s, generator=g) * sc).to(dt).to(device)  # noqa: E731
        f32 = torch.float32
        if kind == "qwen":
            self.dim, self.out = 2 * H * K + self.HV * V, (self.HV, V)
            self.layers = [types.SimpleNamespace(layer_id=i, num_q_heads=H, num_k_heads=H, num_v_heads=self.HV, head_q_dim=K, head_k_dim=K, head_v_dim=V, q_dim=H * K, k_dim=H * K, v_dim=self.HV * V,
                                                 conv_weights=rnd(self.dim, KW, sc=0.5), bias=None, activation="silu", A_log=rnd(self.HV, sc=0.3, dt=f32), dt_bias=rnd(self.HV, sc=0.3, dt=f32))
                           for i in range(layers)]
            self.rows = [(rnd(long, self.dim), rnd(long, self.HV), rnd(long, self.HV)) for _ in self.layers]
        else:
            self.dim, self.out = H * K + H * R * K + H * R * V, (H * V,)
            cols = self.dim + H * V + H + H * R
            self.layers = [dict(cw=rnd(self.dim, KW, sc=0.5), a_log=rnd(H, sc=0.3, dt=f32), dt_bias=rnd(H, sc=0.3, dt=f32), o_norm=rnd(H * V, sc=0.1) + 1) for _ in range(layers)]
            self.rows = [(rnd(long, cols),) for _ in self.layers]
        self.start = (rnd(layers, self.HV, V, K, sc=0.2, dt=f32), rnd(layers, self.dim, KW - 1))

    def world(self) -> Any:
        """A target's runner: the state pool as the server builds it, the backend of its recurrent layers, the graph's static inputs."""
        from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape
        from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
        from flliper.srt.layers.attention.linear import gdn_backend, gdp_backend
        from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool

        qwen, ids = self.kind == "qwen", list(range(self.L))
        shape = Mamba2StateShape(conv=[(self.dim, KW - 1)], temporal=(self.HV, self.V, self.K), intermediate_size=self.dim, conv_dim=self.dim, ssm_state_size=self.V, num_heads=self.HV, head_dim=self.K,
                                 state_size=self.K, conv_kernel=KW, num_k_heads_per_tp=self.H)
        cp = Mamba2CacheParams(shape=shape, layers=ids, dtype=Mamba2StateDType(conv=self.dtype, temporal=torch.float32))
        more = dict(enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16) if qwen else {}
        r2t = HybridReqToTokenPool(size=8, mamba_size=9, mamba_spec_state_size=8, max_context_len=512, device=self.device, enable_memory_saver=False, cache_params=cp, mamba_layer_ids=ids,
                                   enable_mamba_extra_buffer=False, speculative_num_draft_tokens=self.W, speculative_eagle_topk=1, **more)
        r2t.req_index_to_mamba_index_mapping[ROW] = SLOT
        c = r2t.mamba_pool.mamba_cache
        c.temporal.fill_(-4)
        c.conv[0].fill_(-4)
        c.temporal[:, SLOT], c.conv[0][:, SLOT] = self.start
        runner = types.SimpleNamespace(device=self.device, server_args=types.SimpleNamespace(speculative_eagle_topk=1, enable_unified_memory=False), is_draft_worker=False, req_to_token_pool=r2t,
                                       token_to_kv_pool=types.SimpleNamespace(), mambaish_config=object(), model=None)
        full = types.SimpleNamespace(token_to_kv_pool=None, req_to_token_pool=r2t, needs_cpu_seq_lens=False, init_cuda_graph_state=lambda *a: None, init_forward_metadata_out_graph=lambda *a, **k: None,
                                     _cuda_graph_metadata={})
        runner.attn_backend = HybridLinearAttnBackend(full, (gdn_backend.GDNAttnBackend if qwen else gdp_backend.GDPAttnBackend)(runner), [])
        runner.attn_backend.init_cuda_graph_state(8, 8 * self.W)
        return runner

    def batch(self, w: int) -> Any:
        from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        d = self.device
        fb = ForwardBatch(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=1, input_ids=torch.zeros(w, dtype=torch.int64, device=d), req_pool_indices=torch.tensor([ROW], device=d),
                          seq_lens=torch.tensor([AT], device=d), out_cache_loc=torch.zeros(w, dtype=torch.int64, device=d), seq_lens_sum=AT)
        fb.spec_info, fb.seq_lens_cpu, fb.num_padding = types.SimpleNamespace(draft_token_num=w, retrieve_next_token=None), torch.tensor([AT]), 0
        return fb

    def layer(self, runner: Any, fb: Any, i: int, rows: tuple) -> torch.Tensor:
        """One layer of a round, as the model calls it."""
        w = int(fb.spec_info.draft_token_num)
        back = runner.attn_backend.linear_attn_backend
        if self.kind == "qwen":
            x, a, b = rows
            a, b = (a[None], b[None]) if i % 2 else (a, b)                       # (the model's gates come with or without a batch dimension)
            return back.forward_extend(layer=self.layers[i], forward_batch=fb, mixed_qkv=x, a=a, b=b).reshape(w, *self.out)
        from flliper.kernels.ops.mamba.gdp_step import gdp_step

        lay = self.layers[i]

        def verify_pool(x, s_buf, conv_buf, slots, inter_ssm, inter_conv, irows, w_, phys=None, places=None):      # (GDPMixer._fused_step behind its two products)
            return gdp_step(x, cw=lay["cw"], conv_buf=conv_buf, s_buf=s_buf, slots=slots.to(torch.int64), a_log=lay["a_log"], dt_bias=lay["dt_bias"], o_norm=lay["o_norm"], heads=self.H, key_dim=self.K,
                            value_dim=self.V, householder=self.R, eps=1e-6, lower=None, width=w_, conv_cm=True, inter=(inter_ssm, phys, irows), places=places)

        return back.forward_extend(types.SimpleNamespace(layer_id=i, verify_pool=verify_pool), fb, mixed_qkv=rows[0]).reshape(w, *self.out)

    def take(self, i: int, at: int, n: int, w: int) -> tuple:
        """``n`` rows of the prompt from ``at``, then rows of nobody (behind its end)."""
        return tuple(torch.cat([t[at:at + n], (t[at + n - 1:at + n] * 3).expand(w - n, *t.shape[1:])]) for t in self.rows[i])

    def round(self, runner: Any, at: int, n: int, w: int) -> torch.Tensor:
        fb = self.batch(w)
        runner.attn_backend.init_forward_metadata_out_graph(fb)                  # (what a replay sets for the recorded round)
        return torch.stack([self.layer(runner, fb, i, self.take(i, at, n, w))[:n].clone() for i in range(self.L)])

    def read(self, runner: Any, N: int, w: int, kept: Sequence[tuple] = (), wide: Any = None) -> torch.Tensor:
        """``N`` rows as formhp_short_read reads them: its windows, its commit, the states it keeps of them ((behind so many rows, slot))."""
        worker = types.SimpleNamespace(target_worker=types.SimpleNamespace(model_runner=runner), device=self.device, token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=object))
        out = []
        states = [[(o, torch.tensor([slot])) for o, slot in kept]]
        for _kind, ((_i, d, v),) in SR._apart([("wide" if wide is not None else "window", x) for x in SR.windows([N], w)], states, wide):
            with wide.around(ROW, AT + d, v, AT + N, (), [o - d - 1 for o, _slot in kept if d < o <= d + v]) if wide is not None else contextlib.nullcontext():
                out.append(self.round(runner, d, v, w))
                with on_a_card(self.device == "cpu"):
                    SR._commit(worker, None, [(0, d, v)], states, w)
        return torch.cat(out, 1)

    def compare(self, N: int, keep: Sequence[int] = (), drop: Optional[str] = None) -> Dict[str, Any]:
        """``N`` rows in rounds of the drafter's width and in wide rounds, from the same start: how far apart are the outputs, the state behind them and those kept behind ``keep`` rows."""
        state = lambda r, slot: (r.req_to_token_pool.mamba_pool.mamba_cache.temporal[:, slot], r.req_to_token_pool.mamba_pool.mamba_cache.conv[0][:, slot])  # noqa: E731
        one, many = self.world(), self.world()
        want = self.read(many, N, self.W)
        w = WR.Wide(graphs(one, self.W), self.wide)
        w.put = [x for x in w.put if x[1] != drop]                               # (a mutant)
        out = self.read(one, N, self.wide, list(zip(keep, KEPT)), w)
        off, conv = [], [rel(state(one, SLOT)[1], state(many, SLOT)[1])]
        for o, slot in zip(keep, KEPT):
            there = self.world()
            self.read(there, o, self.W)                                          # (the state behind exactly so many rows)
            off.append(rel(state(one, slot)[0], state(there, SLOT)[0]))
            conv.append(rel(state(one, slot)[1], state(there, SLOT)[1]))
        a, b = (r.req_to_token_pool.mamba_pool.mamba_cache.temporal for r in (one, many))
        others = [i for i in range(a.shape[1]) if i not in (SLOT, *KEPT[:len(keep)])]
        return dict(N=N, out=rel(out, want), state=rel(a[:, SLOT], b[:, SLOT]), kept=max(off, default=0.0), conv=max(conv), others=bool(torch.equal(a[:, others], b[:, others])),
                    moved=rel(b[:, SLOT], self.start[0]), wide=one)
