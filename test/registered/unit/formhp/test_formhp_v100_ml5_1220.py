# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100 S1): the V100 computes Mistral Large 5's routed experts -- the ONE-MATRIX kind (``w1`` -> clamped ReLU^2 with the model's
bf16 roundings -> ``w2``, MXFP4 with E8M0 scales) on the existing TurboMind MXFP4 form (formhp_v100_experts_tm), read from a ``params.json`` checkpoint.

Pinned here (CPU; the sm_70 TurboMind ops are replaced by a layout-scrambling emulation of their contract, as in test_formhp_v100_formats_1107 --
the real ones run at the V100 rank's load self-check):
  * formhp_v100_forms reads params.json with the stdlib (the V100 rank's lean hull refuses transformers): geometry = the MoE latent / hidden /
    experts / top-k / MoE blocks, format mxfp4, kind ``clamped_relu2:<clamp>`` -- the same key as ``expfmt.registry.ExpertKind``; the MoE ordinal ->
    checkpoint sublayer map equals ``configs.mistral_large_5.parse_hybrid_layer_pattern`` on the real pattern; a SwiGLU checkpoint's handshake is
    byte for byte the one of before;
  * the experts against the FLOAT64 ORACLE (``grouped_common.expert_forward_f64``) under the tolerance rule (layers/formhp_tolerance.py:
    no bit equality; ids / moved bytes exact), every route variant (Triton route kernels in the interpreter, the torch chain), decode work + prefill;
  * the activation kernel against its definition (``grouped_common.clamped_relu2_f32``);
  * export (read_slot) and the swap payload give the checkpoint's bytes back exactly; the e17 admission on a w1 row of a dead unit; a live one refused;
  * the member contract: ``_prefill``, the words ``prefill_ladder`` / ``spare_booked`` / ``prefill_graph`` of formhp_onecat_tier.build_onecat_experts;
  * the Mistral model on a 1cat card asks the loader for no expert tensor and places none (want 0).

Plain pytest, never -n.
"""
from __future__ import annotations

import json
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.kernel_impl import grouped_gpu as GG  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as GC  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4 as MX  # noqa: E402
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind  # noqa: E402
from flliper.srt.layers.formhp_tolerance import lean_close, tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as PEER  # noqa: E402

CPU = torch.device("cpu")
CLAMP = 16.0
#: the hybrid layer pattern of NemoChonk-Nano-95B-A7B-Preview params.json (19.12.2026): 28 MoE blocks
REAL_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
#: params.json of NemoChonk-Nano-95B-A7B-Preview (19.12.2026), the text-model keys the server's config reads
REAL_PARAMS = {
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
    "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576, "nope": "nope", "yarn": None,
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-06,
            "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,"
                       "off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,"
                       "off,off,off,off,off", "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 512, "num_experts_per_tok": 10,
            "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1,
            "expert_latent_dim": 768, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True, "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "nope": "nope", "shortcut_moe": True},
    "hybrid_layer_pattern": REAL_PATTERN, "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                                              "retention": {"init": 0.999, "max_forget": 0.1}}},
    "converted": {"PackMxfp4RoutedExperts": True},
}


# ======================================================================================================================================
# the TurboMind ops' contract, emulated on the CPU (scrambled layout: the code under test may rely on no layout)
# ======================================================================================================================================
class TmOpsRef:
    name = "cpu-turbomind-emulation"
    needs_sm70 = False

    @staticmethod
    def _perm(n: int, seed: int) -> torch.Tensor:
        return torch.randperm(n, generator=torch.Generator().manual_seed(seed))

    def prepare(self, kind, codes, scales, group):
        k, n = codes.shape
        src = self._perm(k * n, k * 100003 + n)
        src_s = self._perm(scales.numel(), k * 7919 + n + 1)
        u = codes.contiguous().view(torch.uint8).reshape(-1)[src]
        w = (u[0::2] | (u[1::2] << 4)).contiguous().view(torch.int32).reshape(k, n // 8)
        s = scales.reshape(-1)[src_s].reshape(scales.shape)
        return [w, s, torch.tensor([k, n], dtype=torch.int64)]

    def build_ptrs(self, w, s, k_ld, q_ld, n):
        return [w, s]

    def _undo(self, pw, ps, k, n):
        src = self._perm(k * n, k * 100003 + n)
        src_s = self._perm(ps.numel(), k * 7919 + n + 1)
        b = pw.contiguous().view(torch.uint8).reshape(-1)
        u = torch.stack([b & 15, b >> 4], -1).reshape(-1)
        codes = torch.empty(k * n, dtype=torch.uint8)
        codes[src] = u
        sc = torch.empty(ps.numel(), dtype=ps.dtype)
        sc[src_s] = ps.reshape(-1)
        return codes.reshape(k, n), sc.reshape(k // 16, n)

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        # the real stage: fp16 activations x fp16-dequantised weights, fp32 accumulation, fp16 out
        for e in range(c):
            a, b = int(offs[e]), int(offs[e + 1])
            if b <= a:
                continue
            codes, sc = self._undo(pw[e], ps[e], k, n)
            W = _E2M1[codes.long()] * sc.float().repeat_interleave(16, 0)
            out[a:b] = (x[a:b].float() @ W).half()


# ======================================================================================================================================
# a small Mistral-format checkpoint (params.json + consolidated index + one shard)
# ======================================================================================================================================
def _params(pattern: str, H: int, I: int, E: int, K: int, clamp: float = CLAMP) -> dict:
    return {"dim": 64, "n_layers": len(pattern), "hybrid_layer_pattern": pattern, "gdp": {"n_qk_heads": 2, "n_v_heads": 2},
            "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": clamp,
            "moe": {"num_experts": E, "num_experts_per_tok": K, "expert_hidden_dim": I, "expert_latent_dim": H, "experts_fake_quant": "mxfp4"},
            "converted": {"PackMxfp4RoutedExperts": True}}


def _mx(n: int, k: int, gen: torch.Generator, lo: int = 118, hi: int = 126):
    """One MXFP4 matrix [n, k]: packed e2m1 [n, k/2] (low nibble = even column) + e8m0 codes [n, k/32]."""
    w = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.int64).to(torch.uint8)
    s = torch.randint(lo, hi, (n, k // 32), generator=gen, dtype=torch.int64).to(torch.uint8)
    return w, s


def ml5_checkpoint(path: str, H: int = 128, I: int = 256, E: int = 8, K: int = 3, pattern: str = "M-*EME", seed: int = 3, tweak=None):
    """-> {(ordinal, expert): {"up_proj": (w1, s1), "down_proj": (w2, s2)}} (the bytes as written)."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    p = _params(pattern, H, I, E, K)
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(p, f)
    subs = F.ml5_moe_sublayers(p)
    gen = torch.Generator().manual_seed(seed)
    tensors, truth = {}, {}
    for o, sub in enumerate(subs):
        for e in range(E):
            w1, s1 = _mx(I, H, gen)
            w2, s2 = _mx(H, I, gen)
            if tweak is not None:
                w1, s1, w2, s2 = tweak(o, e, w1, s1, w2, s2)
            truth[(o, e)] = {"up_proj": (w1, s1), "down_proj": (w2, s2)}
            for m, (w, s) in (("w1", (w1, s1)), ("w2", (w2, s2))):
                tensors[f"layers.{sub}.experts.{e}.{m}.weight"] = w
                tensors[f"layers.{sub}.experts.{e}.{m}.weight_scale"] = s
    tensors["layers.0.norm.weight"] = torch.ones(4)
    save_file(tensors, os.path.join(path, "consolidated-00001-of-00001.safetensors"))
    with open(os.path.join(path, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}, f)
    return truth


def _proj(w, s, name=""):
    return MX.ml5_from_tensors({"weight": w, "weight_scale": s}, name)


def oracle(truth, layer, held, h, ids, wts):
    """The FLOAT64 oracle of the experts this card holds (grouped_common.expert_forward_f64 of the one-matrix kind), the activation's rounding decisions
    taken from the pre-activation the stage computed itself (``pre32``: fp16 activations x the stage's fp16 output -- what the emulated stage does), as
    the e1 tests do; foreign lanes add 0. -> float64 [T, H]."""
    kind = ExpertKind(1, ACT_CLAMPED_RELU2, CLAMP)
    D = MX.MXFP4_DESC
    T = int(h.shape[0])
    x = h.to(torch.float16).float()
    out = torch.zeros(T, x.shape[1], dtype=torch.float64)
    for t in range(T):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e not in held:
                continue
            up, down = _proj(*truth[(layer, e)]["up_proj"]), _proj(*truth[(layer, e)]["down_proj"])
            W1 = GC.dequant_f64(D, up).float()
            pre = (x[t:t + 1] @ W1.T).half().float()                    # the stage's own pre-activation (fp32 accumulate, fp16 out)
            y = GC.expert_forward_f64(D, kind, None, up, down, x[t:t + 1], pre32=pre)
            out[t] += float(wts[t, j]) * y[0]
    return out


def _route(T, E, K, gen):
    ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)])
    wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
    return ids, wts


@pytest.fixture
def ck(tmp_path):
    d = str(tmp_path / "ml5")
    return d, ml5_checkpoint(d)


# ======================================================================================================================================
# formhp_v100_forms: params.json, the kind, the handshake
# ======================================================================================================================================
def test_the_moe_sublayers_of_the_real_pattern_are_the_servers_parse():
    from flliper.srt.configs.mistral_large_5 import FFN_MOE, parse_hybrid_layer_pattern

    want = tuple(b.mixer_sublayer for b in parse_hybrid_layer_pattern(REAL_PATTERN) if b.ffn == FFN_MOE)
    assert F.ml5_moe_sublayers({"hybrid_layer_pattern": REAL_PATTERN}) == want
    assert len(want) == 28 and want[0] == 5            # MoE ordinal 0 = checkpoint sublayer 5 (the attention block at position 5)
    with pytest.raises(F.V100FormRefused, match="unexpected"):
        F.ml5_moe_sublayers({"hybrid_layer_pattern": "M-X"})


def test_params_json_gives_geometry_format_and_the_one_matrix_kind(ck):
    d, _truth = ck
    assert F.readable(d)
    sel = F.select_for_checkpoint(d, env={})
    g = sel.geometry
    assert (g.hidden, g.inter, g.n_experts, g.top_k, g.n_layers) == (128, 256, 8, 3, 2)
    assert (sel.format, sel.form, sel.act) == ("mxfp4", "grouped", "fp16")
    assert sel.kind == "clamped_relu2:16" == ExpertKind(1, ACT_CLAMPED_RELU2, CLAMP).key and not sel.gated and sel.clamp == CLAMP
    assert "kind=clamped_relu2:16" in sel.on_line("host")
    assert F.expert_bytes(sel) == 2 * 256 * 128 // 2 + 2 * 256 * 128 // 32         # w1 + w2, no gate
    hs = sel.handshake()
    assert hs["kind"] == "clamped_relu2:16"
    assert PEER.validate_kernel(hs) == hs                                          # the peer passes the kind through ...
    with pytest.raises(PEER.V100PeerError, match="expert kind"):
        PEER.validate_kernel(dict(hs, kind="gelu:1"))                             # ... and refuses an unknown one by name


def test_a_swiglu_handshake_is_byte_for_byte_the_one_of_before():
    g = F.Geometry(2560, 640, 512, 10, 48)
    sel = F.select("mxfp4", g, env={})
    assert sel.kind == F.KIND_SWIGLU and sel.gated
    assert set(sel.handshake()) == {"format", "form", "act", "n_experts", "max_experts_per_layer"}
    assert "kind=" not in sel.on_line()
    assert F.expert_bytes(sel) == (3 * 640 * 2560) // 2 + (3 * 640 * 2560) // 32


@pytest.mark.parametrize("fmt", ["nvfp4", "fp8", "int4", "gguf"])
def test_the_one_matrix_kind_is_refused_by_name_outside_the_mxfp4_form(fmt):
    with pytest.raises(F.V100FormRefused, match="only the MXFP4 TurboMind form"):
        F.select(fmt, F.Geometry(768, 4096, 512, 10, 28), env={}, kind="clamped_relu2:16")


def test_bf16_experts_and_another_ffn_are_refused_by_name(tmp_path):
    d = str(tmp_path / "bf16")
    os.makedirs(d)
    p = _params("M-*E", 128, 256, 8, 2)
    p["converted"] = {}
    json.dump(p, open(os.path.join(d, "params.json"), "w"))
    assert F.format_from_checkpoint(d)[0] == "unknown"
    with pytest.raises(F.V100FormRefused):
        F.select_for_checkpoint(d, env={})
    p2 = dict(_params("M-*E", 128, 256, 8, 2), ffn_type="swiglu")
    with pytest.raises(F.V100FormRefused, match="squared_relu"):
        F.ml5_kind(p2)


# ======================================================================================================================================
# the activation kernel
# ======================================================================================================================================
def test_the_activation_kernel_is_its_definition():
    gen = torch.Generator().manual_seed(9)
    g = (torch.randn(40, 64, generator=gen) * 20.0)
    g[0, :6] = torch.tensor([0.0, -1e-5, 1e-5, 1e5, -1e5, 2.5])
    g = g.half().contiguous()
    nv = torch.tensor([33], dtype=torch.int32)
    got = GG.clamped_relu2_rows(g, CLAMP, nvalid=nv)
    ref = GC.clamped_relu2_f32(g.float(), CLAMP)
    assert got.dtype == torch.float16
    ok, why, _w = tol_pair(ref[:33].bfloat16(), got[:33].bfloat16())
    assert ok, why
    assert torch.equal(got[:33].float(), ref[:33].half().float())                   # here even bit-equal (same op chain); the contract is the tolerance
    assert bool((got[33:] == 0).all())
    assert torch.equal(got[:33].float().bfloat16().float(), got[:33].float())       # bf16 values, held exactly in fp16
    full = GG.clamped_relu2_rows(g, CLAMP)
    assert torch.equal(full[:33], got[:33]) and torch.equal(full[33:].float(), ref[33:].half().float())


# ======================================================================================================================================
# the experts against the float64 oracle
# ======================================================================================================================================
@pytest.mark.parametrize("route", ["kernels", "chain"])
def test_the_experts_equal_the_float64_oracle_within_the_tolerance_rule(ck, route, monkeypatch):
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    held = {0: [1, 2, 5, 7], 1: [0, 3, 4]}
    if route == "chain":
        monkeypatch.setattr(TM.V100ExpertsTm, "_route_mod", lambda self: None)
    lines = []
    x = TM.V100ExpertsTm(d, held, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, spare=1, prefill_slab_tokens=8)
    assert not x.gated and x.n1 == 256 and x.spec.convention == "ml5" and x.spec.proj == ("up_proj", "down_proj")
    assert any("FORMHP-V100-ACT kind=clamped_relu2:16 kernel" in ln for ln in lines), lines
    # the fp16 range of the second stage: the bound clamp^2 * sum|w2 row| over the loaded experts, from the checkpoint's values
    want = max(float(CLAMP ** 2 * (_E2M1[torch.stack([w & 15, w >> 4], -1).reshape(w.shape[0], -1).long()].abs()
                                   * torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)).sum(1).max())
               for L, es in held.items() for e in es for (w, s) in (truth[(L, e)]["down_proj"],))
    yb = [ln for ln in lines if "FORMHP-V100-ACT range" in ln]
    import re

    m = re.search(r"bounded by (\d+) over 7 experts", yb[0]) if yb else None
    assert m and abs(int(m.group(1)) - want) <= 1e-4 * want + 1 and "no overflow possible" in yb[0], (yb, want)
    gen = torch.Generator().manual_seed(5)
    for L in (0, 1):
        for T in (1, 5, 13):                                  # 13 > the slab of 8: two slabs
            h = (torch.randn(T, 128, generator=gen) * 2.0).bfloat16()
            ids, wts = _route(T, 8, 3, gen)
            got = x.partial(L, h, ids, wts)
            ref = oracle(truth, L, set(held[L]), h, ids, wts)
            assert got.dtype == torch.float32 and got.shape == (T, 128)
            ok, why, worst = tol_pair(ref.float().bfloat16(), got.bfloat16())
            assert ok, (L, T, why)
            assert lean_close(got.double(), ref), (L, T)
            if float(ref.norm()) == 0.0:                  # every lane of the rows is foreign: exactly 0
                assert not bool(got.any()), (L, T)
            else:
                assert float((got.double() - ref).norm() / ref.norm()) < 2e-3, (L, T)
            # the decode work (static out per T) gives the same rows -- within the tolerance rule (layers/
            # formhp_tolerance), not by bits: decode_into is ONE expert call over the T rows, partial cuts them into slabs (13 = 8 + 5),
            # and a row's GEMM result depends on the batch it sits in (measured 21.12.: L=0 T=13 one value of 1664 off by 1.3e-03,
            # 2.0e-06 of the tensor's largest)
            if T <= x.DECODE_MAX_TOKENS:
                wk = x.work_for(T)
                ok, why, _w = tol_pair(got, x.decode_into(wk, L, h, ids, wts))
                assert ok, (L, T, why)
            assert torch.equal(x._prefill(L, h, ids, wts), got)


def test_a_lane_of_an_expert_this_card_does_not_hold_adds_exactly_zero(ck):
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    x = TM.V100ExpertsTm(d, {0: [2]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None)
    h = torch.randn(3, 128).bfloat16()
    ids = torch.tensor([[0, 1, 3], [4, 5, 6], [7, 0, 1]])
    assert torch.equal(x.partial(0, h, ids, torch.ones(3, 3)), torch.zeros(3, 128))
    ids2 = torch.tensor([[-1, 2, 0]])                                                    # a masked lane (-1) is foreign too
    got = x.partial(0, h[:1], ids2, torch.tensor([[1.0, 0.5, 1.0]]))
    assert tol_pair(oracle(truth, 0, {2}, h[:1], ids2, torch.tensor([[1.0, 0.5, 1.0]])).float().bfloat16(), got.bfloat16())[0]


def test_export_and_the_swap_payload_give_the_checkpoints_bytes_back(ck):
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    held = {0: [1, 6], 1: [3]}
    x = TM.V100ExpertsTm(d, held, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1)
    assert x.can_export
    for L, es in held.items():
        for l, e in enumerate(es):
            rec = x.read_slot(L, l)
            assert set(rec) == {"up_proj", "down_proj"}
            for p in ("up_proj", "down_proj"):
                assert torch.equal(rec[p][0], truth[(L, e)][p][0]) and torch.equal(rec[p][1], truth[(L, e)][p][1]), (L, e, p)
    up, down = x.dequant_expert(0, 1)
    assert tuple(up.shape) == (256, 128) and tuple(down.shape) == (128, 256)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    pay = ing.export_payload(0, 6)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes
    assert set(ing.codec.spec_x.payload_shapes()) == {"up_w", "up_s", "down_w", "down_s"}                 # no gate field in the payload
    assert torch.equal(RAW.checkpoint_payload(sel, d, 0, 6)[:pay.numel()], pay)
    assert "layer" in ing.selftest()


def test_a_dead_units_low_scale_is_admitted_and_changes_no_output_a_live_one_is_refused(tmp_path):
    def dead(o, e, w1, s1, w2, s2):
        if (o, e) == (0, 2):
            s1 = s1.clone()
            s1[7, 1] = 61                          # a w1 scale 2^-66 ...
            w2 = w2.clone()
            col = 7                                 # ... of a unit whose w2 column is exactly 0 (codes 0 / 8 = -0)
            w2[:, col // 2] = (w2[:, col // 2] & 0xF0) if col % 2 == 0 else (w2[:, col // 2] & 0x0F) | 0x80
        return w1, s1, w2, s2

    d = str(tmp_path / "dead")
    truth = ml5_checkpoint(d, tweak=dead)
    sel = F.select_for_checkpoint(d, env={})
    x = TM.V100ExpertsTm(d, {0: [2, 4]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None)
    assert x.load_report[0]["dead_unit_scales"] == 1 and x.load_report[0]["dead_unit_experts"] == 1
    h = torch.randn(4, 128).bfloat16()
    ids = torch.tensor([[2, 4, 0]] * 4)
    w = torch.full((4, 3), 0.5)
    got = x.partial(0, h, ids, w)
    assert tol_pair(oracle(truth, 0, {2, 4}, h, ids, w).float().bfloat16(), got.bfloat16())[0]   # the oracle holds the TRUE scale 2^-66

    def live(o, e, w1, s1, w2, s2):
        if (o, e) == (1, 5):
            s1 = s1.clone()
            s1[3, 0] = 80                          # below the fp16 range, the unit's w2 column is NOT zero
        return w1, s1, w2, s2

    d2 = str(tmp_path / "live")
    ml5_checkpoint(d2, tweak=live)
    with pytest.raises(TM.V100ExpertsError, match="LIVE hidden"):
        TM.V100ExpertsTm(d2, {1: [5]}, CPU, selection=F.select_for_checkpoint(d2, env={}), ops=TmOpsRef(), log=lambda s: None)


def test_the_member_words_of_build_onecat_experts_are_taken(ck):
    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe import formhp_v100_experts as X

    d, _truth = ck
    seen = []

    def make(ckpt, assignment, device, **kw):
        seen.append(sorted(kw))
        return X.make_experts(ckpt, assignment, device, ops=TmOpsRef(), **kw)

    lib = OT.build_onecat_experts(d, {0: [1, 2], 1: [0]}, CPU, spare={0: 2, 1: 1}, decode_ladder=[1, 2, 4], prefill_ladder=[64, 128], log=lambda s: None,
                                  make=make, spare_booked={0: 1, 1: 0})
    assert isinstance(lib, TM.V100ExpertsTm) and lib.decode_ladder == (1, 2, 4) and lib.prefill_ladder == (64, 128)
    assert lib.cap == {0: 4, 1: 2} and lib.plan["slots"] == 3 + 1          # the VA rows of ``spare``; the plan prices the booked homes
    tier = OT.OneCatTierExperts(lib)
    assert tier.decode_max_tokens == TM.DECODE_WORK_MAX_TOKENS
    h = torch.randn(2, 128).bfloat16()
    slots = torch.tensor([[0, 1, -1], [1, -1, -1]], dtype=torch.int32)           # the HOST's slots of this tier: arena rows
    w = torch.rand(2, 3)
    got = tier(0, h, slots, w)
    want = lib.partial(0, h, torch.tensor([[1, 2, -1], [2, -1, -1]]), w)
    assert torch.equal(got, want)


# ======================================================================================================================================
# the Mistral model on a 1cat card (the V100 world member): the loader places no expert
# ======================================================================================================================================
def test_the_mistral_model_on_a_1cat_card_takes_no_expert_from_the_loader(monkeypatch):
    from flliper.srt import formhp_construct as FC
    from flliper.srt.models import mistral_large_5 as ML

    onecat = types.SimpleNamespace(experts_via_model_loader=lambda: False)
    marlin = types.SimpleNamespace(experts_via_model_loader=lambda: True)
    monkeypatch.setattr(FC, "_PROFILE_SET", True)
    monkeypatch.setattr(FC, "_PROCESS_PROFILE", onecat)
    assert ML._tier_experts_via_loader() is False
    monkeypatch.setattr(FC, "_PROCESS_PROFILE", marlin)
    assert ML._tier_experts_via_loader() is True
    monkeypatch.setattr(FC, "_PROCESS_PROFILE", None)
    assert ML._tier_experts_via_loader() is True                                 # no profile (a desk, Form B off): the stock path


def test_the_mistral_loader_on_a_1cat_card_reads_and_places_no_expert_and_wants_none(monkeypatch):
    from flliper.srt import formhp_construct as FC
    from flliper.srt.configs.mistral_large_5 import parse_hybrid_layer_pattern
    from flliper.srt.models import mistral_large_5 as ML

    blocks = parse_hybrid_layer_pattern("M-*E")
    model = types.SimpleNamespace(config=types.SimpleNamespace(blocks=blocks), named_parameters=lambda: iter(()))
    stub = types.SimpleNamespace(formb_role="peer3", model=model, config=types.SimpleNamespace(blocks=blocks), ordinal_of_block={1: 0},
                                 tiers=[types.SimpleNamespace(num_local_experts=5)])
    stub._formb_assignment = lambda name: ML.MistralLarge5ForCausalLM._formb_assignment(stub, name)
    expert = ("layers.2.experts.3.w1.weight", torch.zeros(4, 2, dtype=torch.uint8))
    monkeypatch.setattr(FC, "_PROFILE_SET", True)
    monkeypatch.setattr(FC, "_PROCESS_PROFILE", types.SimpleNamespace(experts_via_model_loader=lambda: False))
    assert ML.MistralLarge5ForCausalLM.weight_name_needed(stub, expert[0]) is False          # the loader never reads it ...
    ML.MistralLarge5ForCausalLM._load_weights_formb(stub, [expert])                          # ... and wants none placed: no error
    # the Marlin card of before: the same call wants its experts placed (the tier module's rows) -- the refusal by name stays
    monkeypatch.setattr(FC, "_PROCESS_PROFILE", types.SimpleNamespace(experts_via_model_loader=lambda: True))
    with pytest.raises(ValueError, match="expert tensors placed"):
        ML.MistralLarge5ForCausalLM._load_weights_formb(stub, [])


# ======================================================================================================================================
# the cells an sm70 card may not hold: counted with Mxfp4Spec.admit, kept off the V100 by the plan, fixed in the exchange
# ======================================================================================================================================
def _three_kinds(o, e, w1, s1, w2, s2):
    """(0, 2): a dead unit's w1 scale below the range (admitted); (0, 6): a w2 scale below the range on non-zero codes (refused); (1, 5): a LIVE w1
    unit below the range (refused); (1, 1): a code above the range (refused: to_kernel never takes it)."""
    w1, s1, w2, s2 = w1.clone(), s1.clone(), w2.clone(), s2.clone()
    if (o, e) == (0, 2):
        s1[7, 1] = 61
        w2[:, 3] = w2[:, 3] & 0x0F | 0x80          # column 7 (high nibble of byte 3) exactly -0 in every row: unit 7 is dead
    if (o, e) == (0, 6):
        s2[5, 2] = 90
        w2[5, 2 * 16] = 0x11                     # a non-zero code in that group
    if (o, e) == (1, 5):
        s1[3, 0] = 80
    if (o, e) == (1, 1):
        s2[0, 0] = 150
    return w1, s1, w2, s2


def test_the_cells_an_sm70_card_may_not_hold_are_what_admit_refuses_counted_over_the_checkpoint(tmp_path):
    d = str(tmp_path / "k")
    truth = ml5_checkpoint(d, tweak=_three_kinds)
    lines = []
    res = TM.sm70_refused_cells(d, threads=3, log=lines.append)
    assert res["cells"] == [(0, 6), (1, 1), (1, 5)] and res["experts"] == 16 and res["format"] == "mxfp4"
    assert lines and lines[0].startswith("FORMHP-V100-ADMIT format=mxfp4 kind=clamped_relu2:16 counted 16 experts") and "3 cell(s) NOT admitted" in lines[0]
    # the SAME verdict as the load's own check on the FULL record (admit + the scale conversion of write_slot), expert by expert
    spec = TM.Mxfp4Spec(d, 128, 256)
    for (o, e), rec in truth.items():
        try:
            ok = spec.admit(rec)
            for p in ("up_proj", "down_proj"):
                spec.to_kernel(p, *rec[p], low_ok=ok.get(p))
            refused = False
        except TM.V100ExpertsError:
            refused = True
        assert refused == ((o, e) in res["cells"]), (o, e)
    assert "LIVE hidden" in res["why"][(1, 5)] and "non-zero codes" in res["why"][(0, 6)] and "above 142" in res["why"][(1, 1)]


def test_a_checkpoint_of_another_format_counts_nothing(tmp_path, monkeypatch):
    assert TM.sm70_refused_cells(str(tmp_path))["cells"] == []                                  # nothing readable: nothing to count (the selection names it)
    monkeypatch.setattr(F, "readable", lambda d: True)
    monkeypatch.setattr(F, "select_for_checkpoint", lambda d, env=None: F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48), env={}))
    res = TM.sm70_refused_cells(str(tmp_path))
    assert res["cells"] == [] and "format=nvfp4" in res["line"]


def _tables_five(E=16, L=2, cpu=0):
    from flliper.srt import formhp_placement as P

    caps = {P.TIER_HOST: 3, P.peer_tier(0): 3, P.peer_tier(1): 3, P.peer_tier(2): 3, P.peer_tier(3): 4 - cpu}
    caps[P.TIER_CPU] = E - sum(caps.values())
    heat = np.tile(np.linspace(1.0, 0.1, E), (L, 1))
    return P, P.deal_placement(heat, caps, E, L, heat_source="test", cold_tiers=(P.peer_tier(2), P.peer_tier(3))), heat


import numpy as np  # noqa: E402


@pytest.mark.parametrize("cpu", [0, 2])
def test_the_deal_keeps_a_refused_cell_off_the_sm70_tiers_and_every_count_stays(cpu):
    P, t, heat = _tables_five(cpu=cpu)
    v100 = (P.peer_tier(2), P.peer_tier(3))
    before = {tier: t.layer_counts(tier).copy() for tier in t.capacity}
    on_v100 = [int(e) for e in np.flatnonzero(np.isin(t.tier_of[1], v100))]
    cell = (1, on_v100[0])
    t2, moved = P.keep_cells_off_tiers(t, [cell, (0, 0)], v100, heat)
    assert int(t2.tier_of[1, cell[1]]) not in v100
    assert all(np.array_equal(before[tier], t2.layer_counts(tier)) for tier in t2.capacity)      # every tier keeps its count on every layer
    t2.validate()
    assert len(moved) == 1 and moved[0][:2] == cell and moved[0][2] in v100          # (0, 0) sat on the host: nothing to do for it
    partner, ptier = moved[0][3], moved[0][4]
    if cpu:
        assert ptier == P.TIER_CPU                                              # the hottest CPU expert comes up
        assert int(t2.tier_of[1, partner]) in v100
    else:
        assert ptier not in v100 and ptier != P.TIER_CPU                        # the coldest expert of an allowed card
        assert int(t2.tier_of[1, partner]) in v100


def test_a_refused_cell_without_an_allowed_partner_is_a_named_error():
    from flliper.srt import formhp_placement as P

    E, L = 4, 1
    caps = {P.TIER_HOST: 0, P.peer_tier(2): 2, P.peer_tier(3): 2, P.TIER_CPU: 0}
    t = P.deal_placement(None, caps, E, L, heat_source="test", cold_tiers=(P.peer_tier(2), P.peer_tier(3)))
    with pytest.raises(P.PlacementError, match="no allowed tier"):
        P.keep_cells_off_tiers(t, [(0, 0)], (P.peer_tier(2), P.peer_tier(3)))


def test_the_boot_plan_with_two_v100_never_puts_a_refused_cell_there(tmp_path, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo

    cards = ("name=3080a,prefill=1;name=3080b,prefill=1;"
             "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
             "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")
    for name in ("FLLIPER_FORMHP_BUFSWAP", "FLLIPER_FORMHP_FORMSTORE", fc.PLAN_BUFFER_ROWS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, cards)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    monkeypatch.delenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", raising=False)
    ext = topo.external_cards(2)

    def solve(refused=()):
        return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                                prefill_mirror=fc._mirror_cards(3, ext), sm70_refused=tuple(refused)))

    base = solve()
    v100 = sorted(fc.sm70_tiers(fc._peer_cards(4)))
    assert v100 == [topo_tier for topo_tier in v100] and len(v100) == 2
    L = base.tables.num_layers
    picks = []
    for layer in (0, L - 1):
        on = np.flatnonzero(np.isin(base.tables.tier_of[layer], v100))
        assert on.size, layer                                              # the V100s hold experts in this plan
        picks.append((layer, int(on[0])))
    now = solve(picks)
    for layer, e in picks:
        assert int(now.tables.tier_of[layer, e]) not in v100, (layer, e)
    for tier in base.tables.capacity:
        assert np.array_equal(base.tables.layer_counts(tier), now.tables.layer_counts(tier))
    lines = [ln for ln in fc.plan_lines(now) if "FORMHP-V100-ADMIT plan" in ln]
    assert lines and "2 cell(s) never on an sm70 card" in lines[0]
    assert not any("FORMHP-V100-ADMIT" in ln for ln in fc.plan_lines(base))
    # the cell list of a boot without an sm70 card changes nothing (no tier to keep it off)
    assert fc.sm70_tiers(()) == frozenset()


def test_the_host_counts_only_with_an_sm70_card_and_a_failed_count_is_named_for_every_rank(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo

    runner = types.SimpleNamespace(tp_size=5)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "0")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=3080a,prefill=1;name=3080b,prefill=1;name=c,prefill=1;name=d,prefill=1")
    called = []
    assert fc._host_sm70_count(runner, count=lambda d: called.append(d) or {"cells": [(0, 74)], "line": "x"}) is None and not called
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=3080a,prefill=1;name=3080b,prefill=1;"
                       "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,vram=16144,bdf=0000:14:00.0;"
                       "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,vram=16144,bdf=0000:11:00.0")
    import flliper.srt.runtime_context as rc

    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(model_path="/m"))
    got = fc._host_sm70_count(runner, count=lambda d: called.append(d) or {"cells": [(0, 74)], "line": "FORMHP-V100-ADMIT x"})
    assert got == {"cells": [[0, 74]], "line": "FORMHP-V100-ADMIT x"} and called == ["/m"]

    def boom(d):
        raise OSError("shard unreadable")

    bad = fc._host_sm70_count(runner, count=boom)
    assert bad["error"].startswith("OSError: shard unreadable")


def test_the_exchange_holds_the_refused_cells_fixed(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    assert SC._sm70_fixed_cells() == () or fc._PROCESS_BOOT is not None
    fake = types.SimpleNamespace(inputs=types.SimpleNamespace(sm70_refused=((0, 74), (3, 1))))
    monkeypatch.setattr(fc, "_PROCESS_BOOT", (fake, "host"))
    assert fc.sm70_refused_of_process() == ((0, 74), (3, 1)) and SC._sm70_fixed_cells() == ((0, 74), (3, 1))


def test_a_member_of_a_raw_format_is_a_static_seat_by_name_and_an_nvfp4_member_swaps(ck, monkeypatch):
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    d, _truth = ck
    monkeypatch.delenv(OT.SWAPS_ENV, raising=False)
    why = OT.member_swaps_refusal(d)
    assert why and "format mxfp4" in why and "STATIC" in why and not OT.member_swaps_for(d)
    monkeypatch.setattr(F, "select_for_checkpoint", lambda m, env=None: F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48), env={}))
    assert OT.member_swaps_refusal(d) is None and OT.member_swaps_for(d)
    monkeypatch.setenv(OT.SWAPS_ENV, "0")
    assert not OT.member_swaps_for(d)


def test_an_sm70_card_buys_its_slots_at_its_arena_bytes(ck, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as FP
    from flliper.srt import formhp_topology as topo

    d, _truth = ck
    sel = F.select_for_checkpoint(d, env={})
    ab = F.arena_expert_bytes(sel)
    x = TM.V100ExpertsTm(d, {0: [1]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None)
    assert ab == x.plan["slot_bytes"] == 2 * (256 * 128 // 2 + 256 * 128 // 16 * 2)        # codes + an fp16 scale per 16 values, as prepare lays them
    assert ab > F.expert_bytes(sel)                                                          # 1.25 B / value against the checkpoint's 1.0625
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=3080a,prefill=1;name=3080b,prefill=1;"
                       "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,vram=16144,bdf=0000:14:00.0;"
                       "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,vram=16144,bdf=0000:11:00.0")
    cards = [FP.FormHPCard(i, f"c{i}", 16000, "host" if i == 0 else "peer") for i in range(5)]
    inputs = types.SimpleNamespace(model_dir=d, geometry=types.SimpleNamespace(expert_layer_bytes=F.expert_bytes(sel)))
    out, note = fc.sm70_slot_scaled(cards, inputs)
    want = ab / F.expert_bytes(sel)
    assert [c.slot_scale for c in out] == [1.0, 1.0, 1.0, want, want] and "FORMHP-V100-SLOT" in note and f"{ab} B" in note
    # no sm70 card / no readable checkpoint: unchanged, no note
    assert fc.sm70_slot_scaled(cards, types.SimpleNamespace(model_dir="", geometry=inputs.geometry)) == (cards, "")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=a,prefill=1;name=b,prefill=1;name=c,prefill=1;name=e,prefill=1")
    assert fc.sm70_slot_scaled(cards, inputs) == (cards, "")
    # the solver buys floor(left / (slot x scale)) slots on such a card
    geo = FP.QWEN38_FLASH_NEXT_GEOMETRY
    plain = FP.solve_form_hp([FP.FormHPCard(0, "h", 32607, "host"), FP.FormHPCard(1, "p", 16144)], FP.FormHPPosts.section_2_3(mtp_gib=1.0), geo)
    scaled = FP.solve_form_hp([FP.FormHPCard(0, "h", 32607, "host"), FP.FormHPCard(1, "p", 16144, slot_scale=1.25)], FP.FormHPPosts.section_2_3(mtp_gib=1.0), geo)
    assert plain.slots[0] == scaled.slots[0] and scaled.slots[1] == int(plain.expert_gib[1] // (geo.slot_gib * 1.25)) < plain.slots[1]


def test_the_v100_members_book_no_pf2b_stage_for_a_model_without_a_stage_path(ck, tmp_path, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_pf2b_gate as gate
    from flliper.srt import formhp_plan as FP

    d, _truth = ck
    real = str(tmp_path / "real")                                        # the real NemoChonk params.json (a declaration the server accepts)
    os.makedirs(real)
    json.dump(REAL_PARAMS, open(os.path.join(real, "params.json"), "w"))
    qwen = str(tmp_path / "qwen")
    os.makedirs(qwen)
    json.dump({"architectures": ["Qwen4ExpForConditionalGeneration"]}, open(os.path.join(qwen, "config.json"), "w"))
    assert gate.model_file_of("Qwen4ExpForConditionalGeneration") in gate.MODEL_FILES
    assert gate.model_has_stage_path(qwen) is True                       # the model files the stage path was built for: Qwen keeps its post
    assert gate.model_file_of("MistralLarge5ForCausalLM") == "models/mistral_large_5.py"
    sel = F.select_for_checkpoint(real, env={})                           # the real declaration through the stdlib reader
    g = sel.geometry
    assert (g.hidden, g.inter, g.n_experts, g.top_k, g.n_layers, sel.format, sel.kind) == (768, 4096, 512, 10, 28, "mxfp4", "clamped_relu2:16")
    assert F.expert_bytes(sel) == 3342336 and F.arena_expert_bytes(sel) == 3932160
    assert gate.architecture_of(real) == "MistralLarge5ForCausalLM"
    assert gate.model_has_stage_path(real) is False                      # params.json declares an architecture whose file has no stage path
    assert gate.model_has_stage_path(str(tmp_path)) is None              # no declaration: unknown
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGESVC", raising=False)
    monkeypatch.delenv(FP.V100_STAGE_ENV, raising=False)
    before = FP.boot_pf2b_stage_path()
    try:
        for has, want_zero in ((None, False), (True, False), (False, True)):
            FP.set_boot_pf2b_stage_path(has)
            got = FP.v100_stage_mib("v100a")
            assert (got == 0) == want_zero, (has, got)
            assert (FP.V100_STAGE_ITEM in FP.v100_member_posts_mib("v100a", 4)) == (not want_zero)
        fc._pf2b_stage_path_of_boot(types.SimpleNamespace(posts=None, model_dir=real))
        assert FP.boot_pf2b_stage_path() is False
        fc._pf2b_stage_path_of_boot(types.SimpleNamespace(posts=None, model_dir=qwen))
        assert FP.boot_pf2b_stage_path() is True
        fc._pf2b_stage_path_of_boot(types.SimpleNamespace(posts=None, model_dir=""))
        assert FP.boot_pf2b_stage_path() is None
    finally:
        FP.set_boot_pf2b_stage_path(before)


class _Args(types.SimpleNamespace):
    """Resolved server args: a field changes through ``override`` alone (ServerArgs.override)."""

    def override(self, source, **fields):
        self.__dict__.update(fields)


def test_a_world_member_runs_its_scheduler_without_a_tokenizer_under_form_b(tmp_path, monkeypatch):
    """Boot 20.12.2026: both V100 members died in Scheduler.init_tokenizer (their venv's mistral_common refused tekken.json) -- a Form B partner never
    tokenizes, the member's entry sets skip_tokenizer_init for its own rank."""
    import multiprocessing as mp
    import pickle

    from flliper.srt.entrypoints import foreign_scheduler_main as fsm

    def payload(sa):
        f = tmp_path / f"pl{id(sa)}.pkl"
        f.write_bytes(pickle.dumps((sa, {"port": "args"}, 0, 3, 0, 0, 0, 0, None)))
        return str(f)

    def run(sa):
        r, w = mp.Pipe(duplex=False)
        seen = {}
        rc = fsm.run(["--ready-fd", str(os.dup(w.fileno())), "--payload", payload(sa), "--tp-rank", "3"], runner=lambda *a: seen.update(sa=a[0]))
        w.close()
        return rc, seen["sa"]

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    rc, sa = run(_Args(skip_tokenizer_init=False, model_path="/m"))
    assert rc == 0 and sa.skip_tokenizer_init is True
    rc, sa = run({"server": "args"})                                     # server args without the field: untouched
    assert rc == 0 and sa == {"server": "args"}
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert fsm.partner_without_tokenizer(types.SimpleNamespace(skip_tokenizer_init=False), 3) is False   # outside Form B: as before


# ======================================================================================================================================
# the grouped stage: ONE start per TurboMind stage over all local experts (device 20.12.2026: compute_layer_us 429 against Qwen's 28.7)
# ======================================================================================================================================
class GroupedRef:
    """The grouped call's semantics (TurboMind's grouped GEMM over ``c`` groups, ONE call): group g = rows [offs[g], offs[g+1]) x the weights of slot
    ids[g]; a group without rows does nothing; rows in no group are untouched. ``mode`` breaks it the two ways the load check must catch."""
    name = "cpu-grouped-emulation"
    lib_path = "-"

    def __init__(self, mode: str = "right"):
        self.ops, self.mode, self.calls = TmOpsRef(), mode, 0

    def stage(self, kind, out, x, offs, ids, pw, ps, c, k, n, group):
        self.calls += 1
        if self.mode == "everything":
            out.zero_()
        for g in range(int(c)):
            a, b = int(offs[g]), int(offs[g + 1])
            if b <= a:
                continue
            slot = g if self.mode == "no-map" else int(ids[g])
            codes, sc = self.ops._undo(pw[slot], ps[slot], k, n)
            W = _E2M1[codes.long()] * sc.float().repeat_interleave(16, 0)
            out[a:b] = (x[a:b].float() @ W).half()


HELD = {0: [1, 2, 5, 7], 1: [0, 3, 4]}


@pytest.mark.parametrize("route", ["kernels", "chain"])
def test_the_grouped_stage_passes_its_check_and_gives_the_loops_rows_in_one_call_per_stage(ck, route, monkeypatch):
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    if route == "chain":
        monkeypatch.setattr(TM.V100ExpertsTm, "_route_mod", lambda self: None)
    lines = []
    gr = GroupedRef()
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, spare=1, prefill_slab_tokens=8, grouped=gr)
    on = [ln for ln in lines if "FORMHP-V100-TMGROUPED ON" in ln]
    assert x.grouped_note == "on" and x._grouped is gr and on and "grouped selfcheck 13:k128xn256" in on[0] and "2:k256xn128" in on[0], lines
    loop = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8, grouped=None)
    assert loop._grouped is None and loop.grouped_note.startswith("off")
    gen = torch.Generator().manual_seed(9)
    for L in (0, 1):
        for T in (1, 5, 13):
            h = (torch.randn(T, 128, generator=gen) * 2.0).bfloat16()
            ids, wts = _route(T, 8, 3, gen)
            n0 = gr.calls
            got = x.partial(L, h, ids, wts)
            assert torch.equal(got, loop.partial(L, h, ids, wts)), (L, T)
            assert gr.calls - n0 == 2 * ((T + 7) // 8), "two stages per slab, ONE call each (the loop: one per local expert)"
            ok, why, _w = tol_pair(oracle(truth, L, set(HELD[L]), h, ids, wts).float().bfloat16(), got.bfloat16())
            assert ok, (L, T, why)


@pytest.mark.parametrize("mode,why", [("no-map", "computes wrong"), ("everything", "wrote rows outside every group")])
def test_a_grouped_stage_that_fails_its_load_check_is_the_loop_by_name(ck, mode, why):
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    lines = []
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, spare=1, grouped=GroupedRef(mode))
    assert x._grouped is None and x.grouped_note.startswith("fallback") and why in x.grouped_note, x.grouped_note
    assert any("FORMHP-V100-TMGROUPED FALLBACK to 1Cat's loop" in ln for ln in lines), lines
    h = torch.randn(3, 128).bfloat16()
    ids = torch.tensor([[1, 2, 3], [5, 0, 7], [2, 4, 6]])
    w = torch.full((3, 3), 1.0 / 3)
    assert tol_pair(oracle(truth, 0, set(HELD[0]), h, ids, w).float().bfloat16(), x.partial(0, h, ids, w).bfloat16())[0]


def test_the_switch_and_a_card_without_1cat_keep_the_loop(ck, monkeypatch):
    d, _t = ck
    sel = F.select_for_checkpoint(d, env={})
    lines = []
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, grouped="auto")
    assert x._grouped is None and x.grouped_note == "off (no 1Cat ops on a CUDA card)"
    monkeypatch.setenv("FLLIPER_V100_TM_GROUPED", "0")
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, grouped=GroupedRef())
    assert x._grouped is None and x.grouped_note == "off (switch)" and any("FORMHP-V100-TMGROUPED OFF" in ln for ln in lines)


def test_the_loaded_1cat_library_is_found_and_never_loaded_a_second_time():
    import importlib

    TG = importlib.import_module("flliper.srt.layers.moe.formhp_v100_tm_grouped")
    lib = "/opt/flliper/v100/lib/python3.12/site-packages/vllm/_C.abi3.so"
    maps = "\n".join([
        "7f0000000000-7f0000001000 r-xp 00000000 08:01 11 /opt/venv/lib/python3.12/site-packages/torch/_C.cpython-312-x86_64-linux-gnu.so",
        "7f0000002000-7f0000003000 r-xp 00000000 08:01 12 /opt/flliper/v100/lib/python3.12/site-packages/vllm/_moe_C.abi3.so",
        f"7f0000004000-7f0000005000 r-xp 00000000 08:01 13 {lib}",
        f"7f0000006000-7f0000007000 r--p 00001000 08:01 13 {lib}",
        "7f0000008000-7f0000009000 rw-p 00000000 00:00 0 ",
    ])
    assert TG.loaded_onecat_lib(maps) == lib
    assert TG.loaded_onecat_lib("7f-7f r-xp 0 08:01 1 /usr/lib/libc.so.6") is None
    with pytest.raises(TG.GroupedUnavailable, match="no 1Cat _C.abi3.so is loaded"):
        TG.open_grouped(maps_text="")
    with pytest.raises(TG.GroupedUnavailable, match="is not loaded in this process"):
        TG.impl_address("/nonexistent/vllm/_C.abi3.so")   # RTLD_NOLOAD: a library the process has not loaded is never opened


def test_the_shims_call_is_the_vendors_signature_and_the_symbol_its_mangling():
    """1Cat awq_sm70_gemm.cu:10563 nvfp4_moe_gemm_sm70_out_impl(Tensor out, Tensor sorted_input, Tensor expert_offsets, Tensor strided_ptrs_w,
    Tensor strided_ptrs_s, int64 num_experts, int64 k, int64 n, int64 group_size, Tensor b_group_indices, bool compact_grouped_rows = false,
    int64 logical_total_tokens = -1, Tensor a_indices = {}, bool gated_silu = false) -- the mangled name of `nm -D` on the clone venv's _C.abi3.so."""
    import importlib
    import re

    TG = importlib.import_module("flliper.srt.layers.moe.formhp_v100_tm_grouped")
    m = re.fullmatch(r"_Z28nvfp4_moe_gemm_sm70_out_implN2at6TensorE(.*)", TG.IMPL_SYMBOL)
    assert m and len("nvfp4_moe_gemm_sm70_out_impl") == 28
    rest, params = m.group(1), ["Tensor"]
    while rest:
        if rest.startswith("S0_"):
            params.append("Tensor")
            rest = rest[3:]
        else:
            params.append({"l": "int64", "b": "bool"}[rest[0]])
            rest = rest[1:]
    assert params == ["Tensor"] * 5 + ["int64"] * 4 + ["Tensor", "bool", "int64", "Tensor", "bool"]
    typedef = re.search(r"using ImplFn = void \(\*\)\((.*?)\);", TG.SRC, re.S).group(1)
    assert [p.strip().replace("at::", "").replace("int64_t", "int64") for p in typedef.split(",")] == params
    assert "g_impl(out, x, offs, pw, ps, c, k, n, group, ids, false, -1, at::Tensor(), false);" in TG.SRC   # not compact, all rows, no A index, no fused gate


# ======================================================================================================================================
# a STATIC V100 seat of the grouped TurboMind form books the deal's places at its arena bytes
# ======================================================================================================================================
def test_the_seats_whose_arena_is_exactly_the_deal_are_the_grouped_form_without_headroom(ck, tmp_path, monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo
    from flliper.srt import formhp_v100_room as VR
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    d, _truth = ck
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=3080a,prefill=1;name=3080b,prefill=1;"
                       "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,vram=16144,bdf=0000:14:00.0;"
                       "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,vram=16144,bdf=0000:11:00.0")
    cards = fc._peer_cards(4)
    v100 = fc.sm70_tiers(cards)
    inputs = types.SimpleNamespace(model_dir=d)
    monkeypatch.setattr(VR, "switch_on", lambda: True)
    monkeypatch.delenv(OT.SWAPS_ENV, raising=False)
    assert not OT.member_swaps_for(d) and fc.sm70_exact_rows_tiers(cards, inputs) == v100 and len(v100) == 2   # MXFP4: static by its format
    monkeypatch.setattr(OT, "member_swaps_for", lambda m, env=None: True)
    assert fc.sm70_exact_rows_tiers(cards, inputs) == frozenset()                       # a member that swaps keeps its free rows booked
    monkeypatch.setattr(VR, "switch_on", lambda: False)
    assert fc.sm70_exact_rows_tiers(cards, inputs) == v100                              # the room off: spare 0 (finish_tier_modules)
    monkeypatch.setattr(F, "select_for_checkpoint", lambda m, env=None: F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48), env={}))
    assert fc.sm70_exact_rows_tiers(cards, inputs) == frozenset()                       # Qwen's NVFP4 form: its library builds the rows (the plan of before)
    assert fc.sm70_exact_rows_tiers(cards, types.SimpleNamespace(model_dir="")) == frozenset()
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "name=a,prefill=1;name=b,prefill=1;name=c,prefill=1;name=e,prefill=1")
    assert fc.sm70_exact_rows_tiers(fc._peer_cards(4), inputs) == frozenset()


def test_a_static_v100_seat_books_the_deals_places_at_its_arena_bytes(monkeypatch):
    """Device 20.12.2026: v100a bought 122 x 28 expert-layers, the deal placed 60 x 28 -- "serve booked=14506 used=8853"."""
    import dataclasses

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo
    from flliper.srt import formhp_vram_ledger as VL
    from flliper.srt.formhp_placement import peer_tier

    cards = ("name=3080a,prefill=1;name=3080b,prefill=1;"
             "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
             "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")
    for name in ("FLLIPER_FORMHP_BUFSWAP", "FLLIPER_FORMHP_FORMSTORE", fc.PLAN_BUFFER_ROWS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, cards)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    monkeypatch.delenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", raising=False)
    ext = topo.external_cards(2)
    monkeypatch.setattr(fc, "sm70_slot_scaled", lambda cs, inp: ([dataclasses.replace(c, slot_scale=1.25) if int(c.rank) >= 3 else c for c in cs], "FORMHP-V100-SLOT x1.25"))

    def solve(exact: bool):
        monkeypatch.setattr(fc, "sm70_exact_rows_tiers", (lambda cs, inp: fc.sm70_tiers(cs)) if exact else (lambda cs, inp: frozenset()))
        return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                                prefill_mirror=fc._mirror_cards(3, ext)))

    static, before = solve(True), solve(False)
    base = int(static.inputs.geometry.expert_layer_bytes)
    for i in (3, 4):
        t = peer_tier(i - 1)
        placed = int(static.tables.layer_counts(t).sum())
        assert 0 < placed == static.plan.expert_layers[i] < before.plan.expert_layers[i], (i, placed, before.plan.expert_layers[i])
        (e,) = [x for x in VL.entries_for_card(static, i) if x.name == "experts"]
        assert e.mib == placed * round(base * 1.25) / 2**20 and "arena slot: x1.2500" in e.source, (e,)
        (e0,) = [x for x in VL.entries_for_card(before, i) if x.name == "experts"]
        assert e0.mib == before.plan.expert_layers[i] * round(base * 1.25) / 2**20          # the capacity, at the card's own bytes
    assert static.plan.expert_layers[:3] == before.plan.expert_layers[:3]                    # the tensor-parallel cards: e25's business, untouched here
    assert np.array_equal(static.tables.tier_of, before.tables.tier_of)                      # the deal itself is the same
    lines = [ln for ln in fc.plan_lines(static) if "grouped TurboMind form" in ln]
    assert lines and "booked expert rows = built rows" in lines[0] and not any("grouped TurboMind form" in ln for ln in fc.plan_lines(before))
    (h,) = [x for x in VL.entries_for_card(static, 0) if x.name == "experts"]                # a card without a scale: the plan's slot as before
    assert h.mib == static.plan.expert_layers[0] * base / 2**20 and "arena slot" not in h.source


@pytest.mark.skipif(os.environ.get("FLLIPER_V100_SHIM_BUILD_TEST", "0") != "1", reason="compiles the shim (~1 min): FLLIPER_V100_SHIM_BUILD_TEST=1")
def test_the_shim_builds_and_refuses_a_call_before_it_is_bound(tmp_path, monkeypatch):
    """The one-file extension compiles against this torch (load_inline, no CUDA code) and guards the unbound pointer; the call itself needs a V100."""
    import importlib

    TG = importlib.import_module("flliper.srt.layers.moe.formhp_v100_tm_grouped")
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path))
    mod = TG.build_module(print)
    assert int(mod.bind_impl(0)) == 0
    t = torch.zeros(1, 16, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="the 1Cat function is not bound"):
        mod.grouped_stage(t, t, torch.zeros(2, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), t, t, 1, 16, 16, 16)


def test_an_eager_chain_slab_gives_the_stages_only_this_cards_lanes(ck, monkeypatch):
    """Device 20.12.2026: a prefill round waited "collect_ms=131" for the V100s ("mid_ms=164" against the 3080s' 52) -- the chain sized every buffer
    for all R lanes. An eager slab now hands the stages exactly the lanes on this card; the rows equal the route kernels' within the tolerance rule."""
    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})

    class Rows(GroupedRef):
        def __init__(self):
            super().__init__()
            self.rows = []

        def stage(self, kind, out, x, offs, ids, pw, ps, c, k, n, group):
            self.rows.append((int(x.shape[0]), int(offs[int(c)])))
            super().stage(kind, out, x, offs, ids, pw, ps, c, k, n, group)

    gr = Rows()
    lines = []
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, spare=1, prefill_slab_tokens=64, grouped=gr)
    routed = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=64, grouped=GroupedRef())
    gen = torch.Generator().manual_seed(21)
    h = (torch.randn(40, 128, generator=gen) * 2.0).bfloat16()
    ids, wts = _route(40, 8, 3, gen)
    want = routed.partial(0, h, ids, wts)                                   # the route kernels (R = 120 lanes fit them)
    monkeypatch.setattr(TM.V100ExpertsTm, "_route_mod", lambda self: None)  # the chain, eager
    gr.rows.clear()
    got = x.partial(0, h, ids, wts)
    local = int(sum(int(e) in HELD[0] for e in ids.reshape(-1).tolist()))
    assert 0 < local < ids.numel() and gr.rows == [(local, local), (local, local)], (gr.rows, local)   # both stages: only the card's lanes, no foreign row
    said = [ln for ln in lines if "FORMHP-V100-COMPACT" in ln]
    assert len(said) == 1 and f"eager call of {ids.numel()} lanes" in said[0] and f"this card's {local} lane(s)" in said[0], said
    ok, why, _w = tol_pair(want.bfloat16(), got.bfloat16())
    assert ok, why
    ok, why, _w = tol_pair(oracle(truth, 0, set(HELD[0]), h, ids, wts).float().bfloat16(), got.bfloat16())
    assert ok, why
    none = torch.tensor([[0, 3, 4]] * 5)                                     # no lane on this card: exactly 0, no stage call
    gr.rows.clear()
    assert torch.equal(x.partial(0, h[:5], none, wts[:5]), torch.zeros(5, 128)) and gr.rows == []


class _NanEmpty:
    """``torch`` whose ``empty`` is filled with NaN (floats) / -7 (ints): a row nobody writes poisons whatever reads it unmasked."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, k):
        return getattr(self._real, k)

    def empty(self, *a, **k):
        t = self._real.empty(*a, **k)
        return t.fill_(float("nan")) if t.is_floating_point() else t.fill_(-7)


def test_the_live_only_kernels_leave_every_row_beyond_the_live_count_alone():
    """v10: ``gather_rows`` / ``swiglu`` / ``clamped_relu2_rows`` with ``live_only`` give the rows < nvalid of their default call bit for bit and neither
    compute nor write a row beyond (the sentinel stays) -- a block of dead rows included (the activation's 16-row block 2 here)."""
    RTm = TM.load_route()
    gen = torch.Generator().manual_seed(5)
    h = torch.randn(9, 32, generator=gen).bfloat16()
    sidx = torch.randperm(12, generator=gen)
    nv = torch.tensor([5], dtype=torch.int32)
    full = RTm.gather_rows(h, sidx, nv, 3)
    got = RTm.gather_rows(h, sidx, nv, 3, out=torch.full((12, 32), 9.0, dtype=torch.float16), live_only=True)
    assert torch.equal(got[:5], full[:5]) and bool((got[5:] == 9.0).all())
    gu = torch.randn(12, 32, generator=gen).half()
    full = RTm.swiglu(gu, nv, 16)
    got = RTm.swiglu(gu, nv, 16, out=torch.full((12, 16), 9.0, dtype=torch.float16), live_only=True)
    assert torch.equal(got[:5], full[:5]) and bool((got[5:] == 9.0).all())
    g = (torch.randn(40, 96, generator=gen) * 24.0).half()
    nv2 = torch.tensor([21], dtype=torch.int32)
    full = GG.clamped_relu2_rows(g, CLAMP, nvalid=nv2)
    got = GG.clamped_relu2_rows(g, CLAMP, nvalid=nv2, out=torch.full((40, 96), 9.0, dtype=torch.float16), live_only=True)
    assert torch.equal(got[:21], full[:21]) and bool((got[21:] == 9.0).all())


def test_a_slab_wider_than_one_routing_program_computes_only_this_cards_lanes_without_a_host_read(ck, monkeypatch):
    """v10 (device 20.12.2026, c20bfdd17a: "FORMHP-PEER-PFTIME rank=4 seat=3 ... mid_ms=161.5 ... us_per_piece=...,mid:2884" with 1-2 experts a
    layer and the x16's "mid:3195" with 60: the CAPTURED prefill piece ran the chain over all R lanes of its bucket -- v7 made only the eager slab
    compact). A slab the route kernels do not sort (here forced: ``fits`` False) now takes the live slab, captured and eager alike: the stages get the
    R-lane buffers but only the card's rows in their groups, every buffer beyond the live lanes may hold anything (NaN here) without reaching the result,
    the rows equal the route kernels' and the float64 oracle within the tolerance rule, a slab without a lane here is exactly 0, the load check passes,
    and the path reads nothing on the host."""
    import ast
    import inspect
    import textwrap

    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})

    class Rows(GroupedRef):
        def __init__(self):
            super().__init__()
            self.rows = []

        def stage(self, kind, out, x, offs, ids, pw, ps, c, k, n, group):
            self.rows.append((int(x.shape[0]), int(offs[int(c)])))
            super().stage(kind, out, x, offs, ids, pw, ps, c, k, n, group)

    gr = Rows()
    lines = []
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lines.append, spare=1, prefill_slab_tokens=64, grouped=gr)
    routed = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=64, grouped=GroupedRef())
    gen = torch.Generator().manual_seed(22)
    h = (torch.randn(40, 128, generator=gen) * 2.0).bfloat16()
    ids, wts = _route(40, 8, 3, gen)
    want = routed.partial(0, h, ids, wts)                                   # the route kernels (R = 120 lanes fit them)
    RTm = x._route_mod()
    assert RTm is not None
    monkeypatch.setattr(RTm, "fits", lambda lanes, cap: False)              # a slab no routing program sorts (a prefill bucket of 2048 x 10 lanes)
    for mod in (TM, RTm, GG):
        monkeypatch.setattr(mod, "torch", _NanEmpty(torch))
    gr.rows.clear()
    got = x.partial(0, h, ids, wts)
    local = int(sum(int(e) in HELD[0] for e in ids.reshape(-1).tolist()))
    assert 0 < local < ids.numel() and gr.rows == [(ids.numel(), local)] * 2, (gr.rows, local)   # the R-lane buffers, the card's rows in the groups
    assert bool(torch.isfinite(got).all()), "a row beyond the live lanes reached the result"
    said = [ln for ln in lines if "FORMHP-V100-COMPACT" in ln]
    assert len(said) == 1 and f"live slab of {ids.numel()} lanes" in said[0], said
    assert not [ln for ln in lines if "torch chain for a call" in ln or "eager call of" in ln], lines
    ok, why, _w = tol_pair(want.bfloat16(), got.bfloat16())
    assert ok, why
    ok, why, _w = tol_pair(oracle(truth, 0, set(HELD[0]), h, ids, wts).float().bfloat16(), got.bfloat16())
    assert ok, why
    none = torch.tensor([[0, 3, 4]] * 5)                                     # no lane on this card: exactly 0 (the stages see empty groups only)
    gr.rows.clear()
    assert torch.equal(x.partial(0, h[:5], none, wts[:5]), torch.zeros(5, 128)) and all(n == 0 for _r, n in gr.rows)
    line = x._live_check(rows=40)                                            # the load check against the host-read slab
    assert line is not None and "live check ON" in line and x._live_ok, line
    fn = ast.parse(textwrap.dedent(inspect.getsource(TM.V100ExpertsTm._moe_live))).body[0]
    reads = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call) and (
        (isinstance(n.func, ast.Name) and n.func.id in ("int", "float", "bool")) or
        (isinstance(n.func, ast.Attribute) and n.func.attr in ("item", "tolist", "cpu", "numpy", "synchronize")))]
    assert reads == [], reads


def test_a_failed_live_check_keeps_the_previous_slab_paths_by_name(ck, monkeypatch):
    """v10: when the live slab disagrees with the host-read slab at load, the check is NAMED and the slabs keep the previous paths (``_live_ok`` False:
    the host-read slab eager, the chain under capture) -- never a silent wrong row."""
    d, _truth = ck
    sel = F.select_for_checkpoint(d, env={})
    x = TM.V100ExpertsTm(d, HELD, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=64, grouped=GroupedRef())
    RTm = x._route_mod()
    monkeypatch.setattr(RTm, "fits", lambda lanes, cap: False)

    def bad(self, *a, **k):
        a[6].fill_(1.0)          # out: wrong rows

    monkeypatch.setattr(TM.V100ExpertsTm, "_moe_live", bad)
    line = x._live_check(rows=40)
    assert line is not None and "live check FAILED" in line and "the slabs keep the chain" in line and x._live_ok is False, line


# ======================================================================================================================================
# a STATIC V100 seat abstains in the swap codec vote (boot 20.12.2026: "FORMHP-SWAP mailbox unavailable ... profile sm70 builds the swap codec for the nvfp4 expert
# format only, this boot's format is 'grouped' ...: the cascade is OFF for this boot" on every rank)
# ======================================================================================================================================
class _Stop(Exception):
    pass


def _vote_world(monkeypatch, builds):
    """``_swap_codec_uniform`` on every rank of a fake world: pass 1 collects each rank's vote, pass 2 hands every rank the whole list (the gather's answer)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_transport as tr

    got = []

    def grab(group, obj, label, **kw):
        got.append(obj)
        raise _Stop()

    monkeypatch.setattr(tr, "bounded_gather_object", grab)
    for b in builds:
        with pytest.raises(_Stop):
            fc._swap_codec_uniform(None, b)
    monkeypatch.setattr(tr, "bounded_gather_object", lambda group, obj, label, **kw: list(got))
    return [fc._swap_codec_uniform(None, b) for b in builds]


GROUPED_SHAPES = {"w13": ((48, 1024), torch.int32), "s13": ((48, 512), torch.float8_e4m3fn), "w2": ((256, 96), torch.int32), "s2": ((256, 48), torch.float8_e4m3fn)}


def test_a_static_seat_abstains_and_opens_the_mailbox_with_the_hosts_codec(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    host = sc.MarlinPayloadCodec(GROUPED_SHAPES)

    def static():
        raise fc.StaticSeatNoCodec("rank 3 seat 2 is static (world member (kernel_lib 1cat): format mxfp4 ...): profile sm70 builds the swap codec for the nvfp4 only")

    res = _vote_world(monkeypatch, [lambda: host, lambda: sc.MarlinPayloadCodec(GROUPED_SHAPES), lambda: sc.MarlinPayloadCodec(GROUPED_SHAPES), static, static])
    assert all(why == "" and c is not None for c, why in res), res
    for c, _w in res[3:]:
        assert c.describe() == host.describe() and c.nbytes == host.nbytes and c.offsets == host.offsets   # the mailbox file and slot stride are the host's
    assert sc.SwapMailbox.bytes_needed(res[3][0], 4, 4) == sc.SwapMailbox.bytes_needed(host, 4, 4)
    # a real error still turns the cascade off on every rank, by name; every seat static = no codec anywhere
    res = _vote_world(monkeypatch, [lambda: host, lambda: (_ for _ in ()).throw(ValueError("broken layer 7"))])
    assert all(c is None and "swap codec unavailable (rank 1: ValueError: broken layer 7)" in why for c, why in res)
    res = _vote_world(monkeypatch, [static, static])
    assert all(c is None and "every seat is static" in why for c, why in res)


def test_only_a_static_seat_turns_the_cards_refusal_into_an_abstention(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as efx

    class Prof:
        kernel_lib = "1cat"

        def swap_codec(self, blocks, fmt):
            raise ValueError(f"FORMHP-CARD-PROFILE: profile sm70 builds the swap codec for the nvfp4 expert format only, this boot's format is {fmt!r}")

    monkeypatch.setattr(fc, "process_profile", lambda: Prof())
    monkeypatch.setattr(efx, "current", lambda: types.SimpleNamespace(name="grouped"))
    monkeypatch.setitem(fc._JOIN_STATIC, 2, "world member (kernel_lib 1cat): format mxfp4 (kind clamped_relu2:16): ... (STATIC)")
    with pytest.raises(fc.StaticSeatNoCodec, match="rank 3 seat 2 is static .*format is 'grouped'"):
        fc._swap_codec_of_blocks([], 3)
    with pytest.raises(ValueError, match="nvfp4 expert format only") as e:
        fc._swap_codec_of_blocks([], 4)                                   # seat 3 takes swaps (not in the join's static set): the refusal stays an error
    assert not isinstance(e.value, fc.StaticSeatNoCodec)
    with pytest.raises(ValueError):
        fc._swap_codec_of_blocks([])                                      # no rank given: as before


def test_the_codec_layout_travels_byte_for_byte():
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    import pickle

    plain = sc.MarlinPayloadCodec(GROUPED_SHAPES)
    back = fc.codec_of_spec(pickle.loads(pickle.dumps(fc.codec_spec(plain))))
    assert back.describe() == plain.describe() and back.nbytes == plain.nbytes and back.offsets == plain.offsets and not back.layered
    other = {"w13": ((48, 2048), torch.int32), "s13": ((48, 1024), torch.float8_e4m3fn), "w2": ((512, 96), torch.int32), "s2": ((512, 48), torch.float8_e4m3fn)}
    table = sc.MarlinPayloadCodec.from_layer_shapes({0: GROUPED_SHAPES, 1: other, 2: GROUPED_SHAPES})
    back = fc.codec_of_spec(pickle.loads(pickle.dumps(fc.codec_spec(table))))
    assert back.layered and back.nbytes == table.nbytes and back.describe() == table.describe()
    assert all(back.for_layer(l).describe() == table.for_layer(l).describe() for l in (0, 1, 2))


# ======================================================================================================================================
# the V100 members TAKE PART in the exchange: a raw-format member swaps in mailbox mode 'ckpt' -- LAND reads its checkpoint, PREPARE writes the
# receipt, the host fills the UP payload from its own source (the external peer's pieces: V100RawIngest, arena_io mb_mode 'ckpt', install_up_fill)
# ======================================================================================================================================
def test_a_raw_format_member_swaps_in_ckpt_mode_when_the_host_can_land_its_experts(ck, monkeypatch):
    from flliper.srt.expfmt import entry as EE
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as MG
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    d, _truth = ck
    monkeypatch.delenv(OT.SWAPS_ENV, raising=False)
    desc = types.SimpleNamespace(key="fp4-e2m1:4b/g32/float8_e8m0fnu/none/ct-pack-quantized")
    monkeypatch.setattr(EE, "_detect_full", lambda m: (types.SimpleNamespace(name="grouped"), None, desc, "params.json"))
    monkeypatch.setattr(MG, "marlin_refusal", lambda dd: None)
    assert OT.member_swaps_refusal(d) is None and OT.member_swaps_for(d) and OT.member_ckpt_mode(d)
    monkeypatch.setattr(MG, "marlin_refusal", lambda dd: "fp4 group 16: not MXFP4")
    why = OT.member_swaps_refusal(d)
    assert why and "mailbox mode 'ckpt'" in why and "no Marlin arena instance" in why and "STATIC" in why and not OT.member_ckpt_mode(d)
    monkeypatch.setattr(EE, "_detect_full", lambda m: (_ for _ in ()).throw(ValueError("no index")))
    assert "not readable" in OT.member_swaps_refusal(d)
    monkeypatch.setattr(EE, "_detect_full", lambda m: (types.SimpleNamespace(name="grouped"), None, desc, "params.json"))
    monkeypatch.setattr(MG, "marlin_refusal", lambda dd: None)
    monkeypatch.setenv(OT.SWAPS_ENV, "0")
    assert not OT.member_swaps_for(d) and not OT.member_ckpt_mode(d)                     # the switch still wins
    monkeypatch.delenv(OT.SWAPS_ENV, raising=False)
    monkeypatch.setattr(F, "select_for_checkpoint", lambda m, env=None: F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48), env={}))
    assert OT.member_swaps_refusal(d) is None and not OT.member_ckpt_mode(d)              # NVFP4 swaps by payload, as before


def test_the_ckpt_member_swap_data_lands_from_its_checkpoint_and_names_the_mode(ck, monkeypatch):
    from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    d, truth = ck
    sel = F.select_for_checkpoint(d, env={})
    x = TM.V100ExpertsTm(d, {0: [1, 2], 1: [0, 3]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=2, grouped=GroupedRef())
    seen = {}

    class Prof:
        name = "sm70"

        def arena_io(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(**kw)

    def swap_cls(mailbox, blocks, tier, seat, tmap, arena_io=None):
        return types.SimpleNamespace(io=arena_io, tier=tier, seat=seat)

    lines = []
    data = OT.build_onecat_swap_data(x, types.SimpleNamespace(codec=types.SimpleNamespace(nbytes=4096)), 4, 2, None, profile=Prof(), log=lines.append,
                                     swap_data_cls=swap_cls)
    assert seen["mb_mode"] == "ckpt" and seen["fmt"] == "mxfp4" and seen["errors"] == (RAW.V100IngestError,) and isinstance(seen["ingest"], RAW.V100RawIngest)
    assert seen["buf_down"].numel() == 4096 and data.seat == 2 and data.tier == 4
    path = [ln for ln in lines if "FORMHP-SWAP PATH shared seat=2" in ln]
    assert path and "mb_mode=ckpt fmt=mxfp4" in path[0] and "dry land PASS" in path[0], lines
    ing = seen["ingest"]
    assert sorted(ing.holds(0)) == [1, 2] and ing.stats["ingest"] == 0 and ing.stats["release"] == 0   # the dry land left nothing behind
    # a LAND from the checkpoint computes like the boot's load: the landed expert equals the float64 oracle within the tolerance rule
    slot = ing.ingest_checkpoint(0, 5)
    ing.publish(0, 5)
    assert 5 in ing.holds(0, live_only=True) and int(x.g2l[x.li[0], 5]) == slot
    h = (torch.randn(4, 128) * 2.0).bfloat16()
    ids = torch.tensor([[5, 1, 7], [2, 5, 0], [6, 4, 3], [5, 2, 1]])
    w = torch.full((4, 3), 1.0 / 3)
    ok, why, _w = tol_pair(oracle(truth, 0, {1, 2, 5}, h, ids, w).float().bfloat16(), x.partial(0, h, ids, w).bfloat16())
    assert ok, why
    ing.release(0, 5)
    assert int(x.g2l[x.li[0], 5]) == -1 and 5 not in ing.holds(0)


def test_a_ckpt_member_abstains_in_the_codec_vote_and_the_host_fills_its_up_payloads(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as efx
    from flliper.srt.layers.moe import formhp_onecat_tier as OT
    from flliper.srt.layers.moe import formhp_v100_host as VH

    class Prof:
        kernel_lib = "1cat"

        def swap_codec(self, blocks, fmt):
            raise ValueError(f"FORMHP-CARD-PROFILE: profile sm70 builds the swap codec for the nvfp4 expert format only, this boot's format is {fmt!r}")

    monkeypatch.setattr(fc, "process_profile", lambda: Prof())
    monkeypatch.setattr(efx, "current", lambda: types.SimpleNamespace(name="grouped"))
    monkeypatch.setattr(OT, "member_ckpt_mode", lambda m, env=None: m == "/ckpt")
    with pytest.raises(fc.StaticSeatNoCodec, match="mailbox mode 'ckpt'"):
        fc._swap_codec_of_blocks([], 3, "/ckpt")                                   # a swapping raw-format member: no codec of its own (the host's layout)
    with pytest.raises(ValueError) as e:
        fc._swap_codec_of_blocks([], 3, "/other")
    assert not isinstance(e.value, fc.StaticSeatNoCodec)
    # the host registers ITS source for the members' UP payloads (seat = rank - 1), only in 'ckpt' mode
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", '[{"tp_rank":3,"bdf":"0000:14:00.0"},{"tp_rank":4,"bdf":"0000:11:00.0"}]')
    monkeypatch.setattr(F, "select_for_checkpoint", lambda m, env=None: types.SimpleNamespace(format="mxfp4"))
    src = lambda layer, expert: ({}, (1.0, 1.0))                                   # noqa: E731
    monkeypatch.setattr(VH, "format_up_source", lambda sel, m, param_dtype=None: src)
    mb = types.SimpleNamespace(up_sources={})
    boot = types.SimpleNamespace(inputs=types.SimpleNamespace(model_dir="/ckpt"))
    assert fc.install_member_up_fill(mb, boot, 5) == [2, 3] and mb.up_sources == {2: src, 3: src}
    mb2 = types.SimpleNamespace(up_sources={})
    assert fc.install_member_up_fill(mb2, types.SimpleNamespace(inputs=types.SimpleNamespace(model_dir="/other")), 5) == [] and mb2.up_sources == {}
    monkeypatch.setattr(VH, "format_up_source", lambda sel, m, param_dtype=None: None)  # the host cannot: named, nothing registered
    monkeypatch.setattr(VH, "raw_up_blocker", lambda f=None: "no Marlin arena")
    mb3 = types.SimpleNamespace(up_sources={})
    assert fc.install_member_up_fill(mb3, boot, 5) == [] and mb3.up_sources == {}


def test_the_v100_homes_cover_every_cpu_expert_and_one_buffer_row_per_card_in_every_layer(monkeypatch):
    """With the V100 tiers movable their headroom IS the buffer of every card (plan_buffer_rows = 0 when a card is sm70) -- the PLAN gives each layer
    homes for its CPU experts plus one buffer row per card (formhp_construct.peer_headroom_for / formhp_v100_room.homes_by_need). Pinned for the five-card form."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo
    from flliper.srt.formhp_placement import TIER_CPU, peer_tier

    cards = ("name=3080a,prefill=1;name=3080b,prefill=1;"
             "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=1,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
             "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,swaps=1,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")
    for name in ("FLLIPER_FORMHP_BUFSWAP", "FLLIPER_FORMHP_FORMSTORE", fc.PLAN_BUFFER_ROWS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, cards)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    monkeypatch.delenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", raising=False)
    ext = topo.external_cards(2)
    peer_cards = fc._peer_cards(4)
    assert fc.plan_buffer_rows(types.SimpleNamespace(model_dir=""), peer_cards)[0] == 0          # a card is sm70: no planned buffer row on ANY card
    for budgets in ((40000, 20480, 20480), (40000, 14336, 14336)):                               # the V100s take a rest / a large rest
        boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=budgets + tuple(c.vram_mib for c in ext), external_cards=2,
                                                prefill_mirror=fc._mirror_cards(3, ext)))
        spare, per, note = fc.peer_headroom_for(boot, peer_cards)
        cpu = boot.tables.layer_counts(TIER_CPU)
        v100 = [int(peer_tier(2)), int(peer_tier(3))]
        n_cards = len(peer_cards) + 1
        for l in range(boot.tables.num_layers):
            homes = sum(int(per[t][l]) for t in v100 if t in per)
            room = sum(max(0, int(boot.plan.slots[s + 1]) - int(boot.tables.layer_counts(peer_tier(s))[l])) for s in (2, 3))
            assert homes >= min(int(cpu[l]) + n_cards, room), (budgets, l, homes, int(cpu[l]), room, note)


def test_a_raw_member_runs_the_members_commit_path_with_its_real_ingest(ck, monkeypatch):
    """v9b: the COMMIT path of a swapping raw-format member -- ``OneCatCommitHooks.pre_commit`` / ``post_cells`` as ``PeerControl`` runs them
    for EVERY COMMIT record (formhp_control: ``post_cells`` right after ``apply_cells``) -- over the REAL ``V100RawIngest`` (the hooks' tests used a stand-in
    ingest WITH ``sync_g2l``; the raw ingest had none: v9's first COMMIT would have raised AttributeError on TP3 / TP4). A buffer-swap load landed expert 5
    from the checkpoint (LANDED); the record brings it in and sends expert 1 away: g2l routes 5 to its slot, 1 nowhere, 1's slot is released, the id table
    the graphs read follows; a record that does not touch this card syncs too. MUTANT: without ``sync_g2l`` the same record raises."""
    import numpy as np

    from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    d, _truth = ck
    sel = F.select_for_checkpoint(d, env={})
    x = TM.V100ExpertsTm(d, {0: [1, 2], 1: [0, 3]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=2, grouped=GroupedRef())
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    tier, E = 4, int(x.E)

    def tmap():
        tof = torch.tensor([[tier if e in (1, 2) else 1 for e in range(E)], [tier if e in (0, 3) else 1 for e in range(E)]], dtype=torch.uint8)
        return types.SimpleNamespace(tier_of=tof, slot_of=torch.zeros_like(tof, dtype=torch.int16), cpu_row=torch.full(tof.shape, -1, dtype=torch.int32),
                                     num_layers=2, num_experts=E)

    def no_bytes(cells, job):
        raise AssertionError("the landed expert needs no bytes at the COMMIT")

    tm = tmap()
    data = types.SimpleNamespace(io=types.SimpleNamespace(ing=ing), commit=no_bytes)
    ad = OT.OneCatTierExperts(x, decode_max_tokens=8)
    h = OT.OneCatCommitHooks(data, ad, tm, tier)
    slot5 = ing.ingest_checkpoint(0, 5)                                        # the buffer-swap load (V100CkptLoader): LANDED, not live
    slot1 = ing.local_of(0, 1)
    assert int(x.g2l[x.li[0]][5]) == -1 and ing.state[0][slot5] == RAW.LANDED
    cells = np.asarray([(0, 5, tier, slot5, -1), (0, 1, 1, 0, -1)], np.int32).reshape(-1, 5)
    assert h.pre_commit(1, cells, 7) is None
    tm.tier_of[0, 5], tm.tier_of[0, 1] = tier, 1                                # what apply_cells does between the two hooks
    tm.slot_of[0, 5], tm.slot_of[0, 2] = slot5, ing.local_of(0, 2)              # (the rows too: post_cells asks whether they hold what the tables say)
    h.post_cells(1, cells, 7)
    g0 = x.g2l[x.li[0]]
    assert int(g0[5]) == slot5 and int(g0[1]) == -1 and int(g0[2]) == ing.local_of(0, 2) and ing.state[0][slot5] == RAW.LIVE
    assert ing.local_of(0, 1) is None and ing.state[0][slot1] == RAW.FREE and h.stats["released"] == 1
    assert ad._id_table[0].tolist()[slot5] == 5 and 1 not in ad._id_table[0].tolist()
    other = np.asarray([(1, 6, 1, 0, -1)], np.int32).reshape(-1, 5)             # a record of another card's cells: the member applies and syncs it too
    assert h.pre_commit(2, other, 8) is None
    h.post_cells(2, other, 8)
    assert int(x.g2l[x.li[1]][0]) >= 0 and int(x.g2l[x.li[1]][3]) >= 0
    # the MUTANT: the raw ingest of v9 (no sync_g2l) -- the first COMMIT record raises
    monkeypatch.delattr(RAW.V100RawIngest, "sync_g2l")
    assert h.pre_commit(3, other, 9) is None
    with pytest.raises(AttributeError, match="sync_g2l"):
        h.post_cells(3, other, 9)
