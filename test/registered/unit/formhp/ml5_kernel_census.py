# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p9), TEST HELPER of test_formhp_ml5_onekernel_1219.py: the census of Triton kernel variants over Mistral Large 5's
REAL mixer code, run as a child process in COMPILED mode (this directory's conftest sets TRITON_INTERPRET for the whole pytest
process, and an interpreted kernel has no launch to record).

How it counts: ``JITFunction.run`` is replaced by a recorder (nothing is compiled, nothing runs), then Triton's OWN binder
(``create_function_from_signature``) and ``compute_cache_key`` give the cache key of every recorded launch for a named card -- the
key Triton would compile for. The mixers pick their kernel paths by ``is_cuda``: the rows here are CPU tensors of a subclass that
says so. ``main()`` prints one ``RESULT <json>`` line."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable, Dict, List, Tuple
from unittest import mock

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
# nemochonk-1221 (d): the census counts TRITON launches of the real mixer code; the indexer's fused top-k (FLLIPER_ML5_SDSA_TOPK, a JIT CUDA
# module) is not one -- the census keeps the torch selection it was written for (index_topk + pad), the fused one is held by
# test_ml5_sdsa_topk_1221 and its boot selftest
os.environ.setdefault("FLLIPER_ML5_SDSA_TOPK", "0")
sys.path.insert(0, os.path.join(_HERE, "..", "models"))

TOPK = 64
#: context lengths: the decode line's three (19 / 14 / 6 tokens), around the top-k, multiples of 16 (Triton's alignment
#: specialisation), 1 (its value specialisation), long ones
CONTEXTS = [1, 2, 3, 6, 14, 16, 19, 32, 33, 48, TOPK - 1, TOPK, TOPK + 1, 100, 128, 300, 1000, 1024, 4080]
#: tokens of a GDP pass: x R Householder steps = the delta rule's sequence (<= 768 steps the recurrent kernel, above the chunked ones)
GDP_TOKENS = [1, 3, 6, 14, 16, 19, 100, 255, 256, 257, 300, 703, 1000, 1367, 1406, 2109, 3697, 3925, 4080, 4095]
LENGTHS = list(range(1, 301)) + [511, 512, 513, 4080, 8160, 58003, 252976, 1048576]


class Card(torch.Tensor):
    """A CPU tensor that says ``is_cuda``. No kernel runs on it (the launch is recorded)."""

    is_cuda = property(lambda self: True)


#: kernel name -> the distinct autotune keys seen (an autotuned kernel benchmarks every configuration once a key: a key that
#: followed the length would be a benchmark a length)
AUTOTUNE: Dict[str, set] = {}


def record(fn: Callable[[], Any]) -> List[Tuple[Any, tuple, dict]]:
    from triton.runtime import autotuner as tauto
    from triton.runtime import jit as tjit

    calls: List[Tuple[Any, tuple, dict]] = []

    def fake_run(self, *args, grid, warmup, **kwargs):
        calls.append((self, args, dict(kwargs)))
        return None

    def fake_tuned(self, *args, **kwargs):
        # no card to benchmark on: the first configuration, and the autotune key noted (Autotuner.run's own: the named arguments)
        named = {**dict(zip(self.arg_names, args)), **kwargs}
        AUTOTUNE.setdefault(self.base_fn.__name__, set()).add(repr(tuple(named[k] for k in self.keys if k in named)))
        return self.fn.run(*args, **kwargs, **self.configs[0].all_kwargs())

    with mock.patch.object(tjit.JITFunction, "run", fake_run), mock.patch.object(tauto.Autotuner, "run", fake_tuned):
        fn()
    return calls


_BINDERS: Dict[Tuple[int, int], Any] = {}


def keys(calls, arch: int = 120) -> Dict[str, int]:
    """Kernel name -> number of distinct Triton cache keys among ``calls`` for an sm_<arch> card."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.runtime import jit as tjit

    out: Dict[str, set] = {}
    for fn, args, kwargs in calls:
        b = _BINDERS.get((id(fn), arch))
        if b is None:
            b = _BINDERS[(id(fn), arch)] = tjit.create_function_from_signature(fn.signature, fn.params, make_backend(GPUTarget("cuda", arch, 32)))
        _, spec, opts = b(*args, **kwargs)
        out.setdefault(fn.fn.__name__, set()).add(tjit.compute_cache_key({}, spec, opts))
    return {k: len(v) for k, v in out.items()}


def _cfg():
    import nc_ref as R
    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params

    p = R.small_params()
    for v in p.values():
        if isinstance(v, dict) and "topk" in v:
            v.update(topk=TOPK, n_heads=4, head_dim=128)      # the index kernel's own limits: >= 16 key columns, <= 16 heads
    cfg = mistral_large_5_config_from_params(p)
    assert (cfg.index_topk, cfg.index_n_heads, cfg.index_head_dim) == (TOPK, 4, 128)
    return cfg


def _filled(module):
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.dtype))
    return module


class _Pool:
    """What ``_mqa_pool_attend`` reads of the runtime's K/V pool: K, V and the token-exact index keys, by slot."""

    def __init__(self, cfg, slots):
        self.k = torch.zeros(slots, 1, cfg.head_dim, dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        self.ik = torch.zeros(slots, cfg.index_head_dim, dtype=torch.bfloat16)

    def set_kv_buffer(self, layer, loc, k, v):
        self.k[loc], self.v[loc] = k.as_subclass(torch.Tensor), v.as_subclass(torch.Tensor)

    def set_index_k_buffer(self, layer_id, loc, ik):
        self.ik[loc] = ik.as_subclass(torch.Tensor)

    def get_index_k_buffer(self, layer_id):
        return self.ik

    def get_key_buffer(self, layer_id):
        return self.k

    def get_value_buffer(self, layer_id):
        return self.v


def _x(rows, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cfg.hidden_size, generator=g).to(torch.bfloat16).as_subclass(Card)


def _score(fn, n_ctx, t=5, pos=True):
    q = torch.zeros(t, 4, 128, dtype=torch.bfloat16)
    return fn(q, torch.zeros(t, 4), torch.zeros(max(min(n_ctx, 4096), 4), 128, dtype=torch.bfloat16), torch.zeros(n_ctx, dtype=torch.int32), n_ctx,
              pos=torch.zeros(t, dtype=torch.int32) if pos else None)


def main() -> None:
    assert "TRITON_INTERPRET" not in os.environ
    import dsa_score_constexpr_ref as REF
    from flliper.kernels.ops.attention import dsa_index_score as K
    from flliper.srt.layers.attention.fla import l2norm as L2
    from flliper.srt.layers.attention.qsa import sparse_attn as SA
    from flliper.srt.models import mistral_large_5 as M
    from flliper.test import triton_compile_check as tcc

    os.environ.pop(L2.L2NORM_RUNTIME_T_ENV, None)                     # the serving start of 20.12.: not the launcher's env
    out: Dict[str, Any] = {"kernel_type": type(K._dsa_score_kernel).__name__}

    # ---- 1. the index score kernel alone
    one = record(lambda: [_score(K.dsa_index_scores, n) for n in LENGTHS])
    both = record(lambda: [_score(K.dsa_index_scores, n, pos=p) for n in LENGTHS for p in (True, False)])
    out["score"] = {str(a): keys(one, a) for a in (120, 86)}
    out["score_both"] = {str(a): keys(both, a) for a in (120, 86)}
    out["score_ref"] = keys(record(lambda: [_score(REF.dsa_index_scores_constexpr_stride, n) for n in LENGTHS]))
    out["n_lengths"] = len(LENGTHS)
    p = {k.name: k for k in K._dsa_score_kernel.params}
    out["params"] = {"constexpr": [n for n, k in p.items() if k.is_constexpr], "n_ctx_unspecialised": bool(p["n_ctx"].do_not_specialize)}
    with tcc.capture(K, "_dsa_score_kernel") as rec:
        for n in (16, 19, 4096):
            _score(K.dsa_index_scores, n)
    names = [k.name for k in K._dsa_score_kernel.params]
    variants, aligned = set(), False
    for ln in rec:
        sig, cx, attrs, _options, key = tcc._signature(ln)
        aligned = aligned or (names.index("n_ctx"),) in attrs
        variants.add((tuple(sorted(sig.items())), key, tuple(sorted(attrs))))
    out["tcc"] = {"variants": len(variants), "n_ctx_alignment_attr": aligned}

    # ---- 2. the attention mixer's real code
    cfg = _cfg()
    attn = _filled(M.SparseMQAMixer(cfg, torch.bfloat16))
    attn.layer_id = 0
    gdp = _filled(M.GDPMixer(cfg, torch.bfloat16))
    SA.pin_rows_config((64, 4, 2))                                    # the rows kernel's tiles without a card (it asks the device's arch otherwise)
    SA._note_rows_prewarm_sig = lambda *a, **k: None
    SA._note_rows_launch = lambda *a, **k: None

    def attend(ctx, rows=None, width=4200):
        """One eager prefill pass of the attention mixer: ``rows`` new rows behind a prefix, ``ctx`` positions scored."""
        rows = min(ctx, 24) if rows is None else rows
        pos = torch.arange(ctx - rows, ctx)
        page = torch.arange(width, dtype=torch.int32)[None, :].contiguous()
        with torch.no_grad():
            return attn.pool_attend(_x(rows, cfg, ctx), _Pool(cfg, width + 8), pos.clone(), page, [0, rows], pos, [ctx])

    calls = record(lambda: [attend(c) for c in CONTEXTS])
    out["attn"] = keys(calls)
    rn = [k.name for k in SA._sparse_attn_rows_fwd.params]
    tables = [(a[rn.index("rows")], int(a[rn.index("topk")])) for f, a, _k in calls if f.fn.__name__ == "_sparse_attn_rows_fwd"]
    out["attn_tables"] = {"n": len(tables), "contexts": len(CONTEXTS),
                          "all_top_k_wide": all(tuple(r.shape)[1] == TOPK and t == TOPK and r.dtype == torch.int32 and r.is_contiguous() for r, t in tables)}

    # the selection of a context below the top-k: what the kernel is handed (the launch is mocked: scores by position)
    seen, picked = [], []
    real_rows, real_topk = SA.sparse_attn_rows_triton, M.index_topk

    def rows_spy(q, kp, vp, rows, scale, *a, **k):
        seen.append(rows.clone())
        return real_rows(q, kp, vp, rows, scale, *a, **k)

    def topk_spy(sc, k):
        idx = real_topk(torch.arange(sc.shape[1], 0, -1, dtype=torch.float32).expand(sc.shape[0], -1).contiguous(), k)
        picked.append(idx.clone())
        return idx

    with mock.patch.object(SA, "sparse_attn_rows_triton", rows_spy), mock.patch.object(M, "index_topk", topk_spy):
        record(lambda: attend(19, rows=5))
    (rows,), (idx,) = seen, picked
    pos = torch.arange(14, 19)
    want = torch.where(idx > pos[:, None], torch.full_like(idx, -1), idx).to(torch.int32)     # the page is the identity here
    out["pad"] = {"shape": list(rows.shape), "picked": list(idx.shape), "selection_kept": bool(torch.equal(rows[:, :19], want)),
                  "surplus_minus_one": bool((rows[:, 19:] == -1).all()), "some_live": bool((want >= 0).any())}
    padded = []
    real_pad = M.F.pad
    with mock.patch.object(M.F, "pad", lambda *a, **k: (padded.append(1), real_pad(*a, **k))[1]):
        record(lambda: [attend(c) for c in (TOPK, TOPK + 1, 300)])
    out["pad_at_or_above_top_k"] = len(padded)

    def rows_why():
        for kn in (6, 14, 19, TOPK):
            kp = torch.zeros(64, 1, 16, dtype=torch.bfloat16)
            SA.sparse_attn_rows_triton(torch.zeros(5, 4, 16, dtype=torch.bfloat16), kp, kp.clone(), torch.zeros(5, kn, dtype=torch.int32), 0.25)

    out["rows_why"] = keys(record(rows_why))
    rp = {k.name: k for k in SA._sparse_attn_rows_fwd.params}
    out["rows_params"] = {"sr_m_constexpr": bool(rp["sr_m"].is_constexpr), "topk_constexpr": bool(rp["topk"].is_constexpr)}

    # ---- 3. the GDP mixer's real code: the short way, the long way, the convolution; a fresh and a continued sequence
    def gdp_pass(tokens, fresh):
        c = gdp.h * gdp.kd * (1 + gdp.r) + gdp.h * gdp.r * gdp.vd
        state = {} if fresh else {"conv": torch.zeros(int(gdp.q_conv1d.shape[1]) - 1, c, dtype=torch.bfloat16), "S": torch.zeros(gdp.h, gdp.vd, gdp.kd)}
        with torch.no_grad():
            return gdp(_x(tokens, cfg, tokens), state)

    out["gdp_both_ways"] = bool(max(GDP_TOKENS) * gdp.r > M._FLA_RECURRENT_MAX_STEPS > min(GDP_TOKENS) * gdp.r)
    AUTOTUNE.clear()
    out["gdp_half"] = keys(record(lambda: [gdp_pass(t, f) for t in GDP_TOKENS[::2] for f in (True, False)]))
    out["gdp_half_autotune"] = {k: len(v) for k, v in AUTOTUNE.items()}
    out["gdp"] = keys(record(lambda: [gdp_pass(t, f) for t in GDP_TOKENS for f in (True, False)]))
    out["gdp_autotune"] = {k: len(v) for k, v in AUTOTUNE.items()}

    # ---- 4. the l2norm's switch for the other callers
    x = [torch.empty(1, t, 4, 16, dtype=torch.bfloat16) for t in (300, 301, 1000)]
    l2 = [keys(record(lambda: [L2.l2norm_fwd(v) for v in x])), keys(record(lambda: [L2.l2norm_fwd(v, runtime_t=True) for v in x]))]
    os.environ[L2.L2NORM_RUNTIME_T_ENV] = "1"
    l2 += [keys(record(lambda: [L2.l2norm_fwd(v, runtime_t=False) for v in x])), keys(record(lambda: [L2.l2norm_fwd(v) for v in x]))]
    out["l2"] = l2
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
