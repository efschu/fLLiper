"""formhp-gdnfuse-1029: the GDN block's split and gated RMSNorm leave the decode / verify graph -- bit-identical.

formb178d FORMHP-DENSECLOCK-FINE (per GDN layer x 36, median): bs6 in_proj 34.8, split 4.7, core 32.1, gnorm 4.1, out_proj 11.3 us; ~3.7 us is
the fixed cost of a small graph node. FLLIPER_FORMHP_GDN_SPLIT_VIEWS: the target verify reads q/k/v, z, b, a as strided views of the in_proj
output (the contiguous split was an identity copy). FLLIPER_FORMHP_GDN_CORE_GNORM: the gated RMSNorm is the epilogue of the ReplaySSM verify
kernel (the last of a head's V-tile programs normalises the head's rows).

Pinned (CPU; kernels under TRITON_INTERPRET=1, the card's compiler through ``triton_compile_check`` without the interpreter):
(1) epilogue vs the pair (verify kernel, then the real ``layernorm_gated.RMSNorm`` = the 1-pass kernel) at 1 / 8 / 48 rows, one padded
request, swish and sigmoid gates, fp32 and 16-bit checkpoint, a strided gate: ``o`` and ``y`` bitwise, the counters back at 0; the boot
self-test passes; (2) three mutants of the epilogue -- the rounding to the output dtype before the gate, eps inside the row sum, the mean over
V - 1 -- turn (1) red and fail the self-test (a fourth, the gate's product order (y * z) * sigmoid(z), is a 1-ulp fp32 reordering that the
interpreter's fp16 output rounding absorbed at 1 / 8 / 48 rows: not used as a pin); (3) ``prepare`` declines where the epilogue is not the pair (one-row 1-pass tile, a norm with a bias /
gate before norm / another class, the switch off, a capture before the verdict); (4) the model: target verify hands the attention strided
views (switch on) or the split copies (off) with the same result, offers the norm only for the 1-pass RMSNorm, and a taken offer skips the
norm; the verify conv keeps its dense output layout for a strided input; (5) both switches default on; (6) every variant the verify wrapper
launches (gnorm on / off, swish / sigmoid, fp32 / bf16 checkpoint, residual caches on / off, BV 64 / 128) COMPILES for sm_120, the epilogue's
row sum without a reduce over a whole head (the 1-pass kernel's fma chain).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import contextlib, inspect, linecache, os, types, torch, triton
    from flliper.srt.layers.attention.fla import layernorm_gated as lg
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.srt.layers import gdn_core_gnorm as gcg
    lg._use_cpu = False                                  # the Triton 1-pass kernel, as on the card (interpreted)
    RPB = [4]
    lg.calc_rows_per_block = lambda M, dev: RPB[0]       # the card's value for >= 8 tokens x 48 heads (170 SMs)
    lg.is_arch_support_pdl = lambda: False
    lg.device_context = lambda d: contextlib.nullcontext()
    DT = torch.float16                                   # the interpreter's tl.dot cannot run bf16 (test_gdn_replayssm_spec_equivalence_s1)
    H, HV, K, V, L = 2, 4, 32, 128, 16

    def mknorm(act="swish", seed=5):
        n = lg.RMSNorm(V, eps=1e-6, group_size=None, norm_before_gate=True, device="cpu", dtype=DT, activation=act)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            n.weight.copy_((1.0 + torch.randn(V, generator=g) * 0.1).to(DT))
        return n

    def cache(state_dt=torch.float32, residual=False, nrow=8):
        g = torch.Generator().manual_seed(11)
        return types.SimpleNamespace(
            temporal=(torch.randn(nrow, HV, V, K, generator=g) * 0.2).to(state_dt),
            replayssm_d=(torch.randn(nrow, HV, L, V, generator=g) * 0.2).to(DT),
            replayssm_k=(torch.randn(nrow, H, L, K, generator=g) * 0.2).to(DT),
            replayssm_rawv=(torch.randn(nrow, HV, L, V, generator=g) * 0.01).to(DT) if residual else None,
            replayssm_rawk=(torch.randn(nrow, H, L, K, generator=g) * 0.01).to(DT) if residual else None,
        )

    def window(B, S, seed=3, pad=True):
        g = torch.Generator().manual_seed(seed)
        T = B * S
        q = torch.randn(T, H, K, generator=g).to(DT); k = torch.randn(T, H, K, generator=g).to(DT)
        v = (torch.randn(T, HV, V, generator=g) * 0.5).to(DT)
        ab = torch.randn(T, 2 * HV + 3, generator=g).to(DT)
        zb = (torch.randn(T, HV * V + 64, generator=g) * 1.3).to(DT)
        slots = list(range(1, B + 1))
        if pad and B > 1:
            slots[-1] = -1
        return dict(T=T, S=S, B=B, q=q, k=k, v=v, a=ab[:, :HV], b=ab[:, HV:2 * HV], z=zb[:, :HV * V].view(T, HV, V),
                    A_log=(torch.randn(HV, generator=g) * 0.1).float(), dt_bias=(torch.randn(HV, generator=g) * 0.1).float(),
                    qsl=torch.arange(0, T + 1, S, dtype=torch.int32), slots=torch.tensor(slots, dtype=torch.int32),
                    rows=torch.arange(B, dtype=torch.int32),
                    wp=torch.randint(0, L - S + 1, (8,), generator=g, dtype=torch.int32),
                    cb=torch.randint(0, L, (8,), generator=g, dtype=torch.int32))

    def launch(w, c, out, gn, block_v=64):
        sd.gdn_replayssm_spec_decode(
            q=w["q"], k=w["k"], v=w["v"], a=w["a"], b=w["b"], A_log=w["A_log"], dt_bias=w["dt_bias"], checkpoint_state=c.temporal,
            d_cache=c.replayssm_d, k_cache=c.replayssm_k, g_cache=torch.full((8, HV, L), -0.1), rawv_cache=c.replayssm_rawv,
            rawk_cache=c.replayssm_rawk, beta_cache=None, out=out, query_start_loc=w["qsl"], ssm_state_indices=w["slots"],
            replay_indices=w["rows"], write_pos=w["wp"], cache_base=w["cb"], is_flush=torch.zeros(8, dtype=torch.int8), max_cache_len=L,
            max_spec_len=w["S"], scale=K ** -0.5, use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", gnorm=gn,
            dot_precision="ieee", block_v=block_v)

    def bits(t):
        return t.contiguous().view(torch.int16)

    def compare(w, c, norm, block_v=64):
        T = w["T"]
        o_ref = torch.empty(T, HV, V, dtype=DT)
        launch(w, c, o_ref, None, block_v)
        y_ref = norm(o_ref.view(T * HV, V), w["z"]).view(T, HV, V)
        o = torch.empty_like(o_ref); y = torch.empty_like(o_ref)
        cnt = torch.zeros(w["B"] * HV, dtype=torch.int32)
        launch(w, c, o, dict(z=w["z"], weight=norm.weight, y=y, cnt=cnt, eps=norm.eps, swish=norm.activation != "sigmoid",
                             gpu_tree=False), block_v)
        return (bool(torch.equal(bits(o), bits(o_ref))), bool(torch.equal(bits(y), bits(y_ref))), int(cnt.abs().sum()),
                int((bits(y) != bits(y_ref)).sum()))

    MUTANTS = {
        # the normed value rounded to the output dtype BEFORE the gate (the 1-pass kernel rounds once, at the store)
        "round_before_gate": ("        if GN_SWISH:\\n            y *= z * tl.sigmoid(z)",
                              "        y = y.to(gn_y.dtype.element_ty).to(tl.float32)\\n        if GN_SWISH:\\n            y *= z * tl.sigmoid(z)"),
        # eps inside the row sum instead of after the mean
        "eps_in_sum": ("        var = ssq / V\\n        rstd = tl.rsqrt(var + gn_eps)",
                       "        var = (ssq + gn_eps) / V\\n        rstd = tl.rsqrt(var)"),
        # the mean over V - 1 columns (a variance's Bessel divisor) instead of V
        "mean_over_v_minus_1": ("        var = ssq / V\\n", "        var = ssq / (V - 1)\\n"),
    }

    def mutate(name):
        old, new = MUTANTS[name]
        src = inspect.getsource(sd._gnorm_epilogue.fn)
        assert src.count(old) == 1, name
        src = src.replace(old, new)
        fname = f"<gdn-core-gnorm-mutant-{name}>"
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
        ns = dict(sd.__dict__)
        exec(compile(src, fname, "exec"), ns)
        sd._gnorm_epilogue = ns["_gnorm_epilogue"]
    """
)


def _run(code: str, **env_extra):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY, **env_extra)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_epilogue_is_bit_identical_to_kernel_plus_1pass_norm():
    r = _run("""
        res = []
        for (B, S) in ((1, 1), (1, 8), (6, 8)):            # 1 / 8 / 48 rows; the 6-request window has a padded request
            for act in ("swish", "sigmoid"):
                for state_dt, resid in ((torch.float32, False), (DT, True)):
                    res.append(((B * S, act, str(state_dt)), compare(window(B, S, seed=B + S), cache(state_dt, resid), mknorm(act))))
        res.append((("bv128",), compare(window(6, 8), cache(), mknorm(), block_v=128)))   # NV = 1: no arrival counter
        print("RES", res)
    """)
    bad = [(k, v) for k, v in r if v[:3] != (True, True, 0)]
    assert len(r) == 13 and bad == [], bad


def test_selftest_passes_on_the_real_norm():
    r = _run("""
        out_like = torch.empty(8, HV, V, dtype=DT)
        q_like = torch.empty(8, H, K, dtype=DT)
        res = [gcg.selftest(mknorm(), out_like, q_like, q_like, cache(), 8, dict(dot_precision="ieee"))]
        res.append(gcg.selftest(mknorm("sigmoid"), out_like, q_like, q_like, cache(DT, True), 8, dict(dot_precision="ieee")))
        RPB[0] = 1
        res.append(gcg.selftest(mknorm(), out_like, q_like, q_like, cache(), 8, dict(dot_precision="ieee")))
        print("RES", [(ok, why[:80]) for ok, why in res])
    """)
    assert r[0][0] is True and r[1][0] is True, r
    assert r[2][0] is False and "multi-row" in r[2][1], r   # the one-row 1-pass tile: nothing to test, the pair stays


# formhp-p2b-1107: "round_before_gate" (the normed value rounded to the output dtype BEFORE the gate) moves a rounding by one bf16 ulp -- within the tolerance, a
# placement of a rounding is not an error any more; the other two change the VALUE and stay red
@pytest.mark.parametrize("mutant", ["eps_in_sum", "mean_over_v_minus_1"])
def test_mutant_turns_red(mutant):
    r = _run(f"""
        mutate({mutant!r})
        res = [compare(window(1, 8, seed=9), cache(), mknorm()), compare(window(6, 8, seed=14), cache(), mknorm())]
        out_like = torch.empty(8, HV, V, dtype=DT)
        st = gcg.selftest(mknorm(), out_like, out_like.new_empty(8, H, K), out_like.new_empty(8, H, K), cache(), 8,
                          dict(dot_precision="ieee"))
        print("RES", [res, st[0], st[1][:60]])
    """)
    cmp, st_ok, why = r
    assert all(c[0] for c in cmp), cmp            # the core output itself is untouched by the mutant
    assert any(not c[1] for c in cmp), cmp        # ... the normed rows are not the pair's any more
    assert st_ok is False and "differ" in why, (st_ok, why)


def test_prepare_declines_where_the_epilogue_is_not_the_pair():
    r = _run("""
        c = cache()
        def prep(norm, T=8, **kw):
            out = torch.empty(T, HV, V, dtype=DT)
            z = kw.pop("z", torch.empty(T, HV * V + 8, dtype=DT)[:, :HV * V].view(T, HV, V))
            owner = types.SimpleNamespace()
            return gcg.prepare(gcg.GnormRequest(z, norm), owner, 3, out, q=out.new_empty(T, H, K), k=out.new_empty(T, H, K),
                               layer_cache=c, batch=1, max_spec_len=8, verify_kwargs=dict(dot_precision="ieee"))
        n = mknorm()
        res = []
        g = prep(n)
        res.append(g is not None and g["gpu_tree"] is False and g["cnt"].shape[0] == gcg.COUNTER_MAX_REQUESTS * HV)
        RPB[0] = 1
        res.append(prep(n) is None)                                             # the 1-pass kernel's one-row tile: another tree
        RPB[0] = 4
        nb = mknorm(); nb.bias = torch.nn.Parameter(torch.zeros(V, dtype=DT))
        res.append(prep(nb) is None)                                            # a norm bias
        ng = mknorm(); ng.norm_before_gate = False
        res.append(prep(ng) is None)                                            # gate before norm
        res.append(prep(types.SimpleNamespace(weight=n.weight, eps=1e-6)) is None)   # another norm class
        res.append(prep(n, z=torch.empty(8, HV, V + 1, dtype=DT)[:, :, :V]) is None)  # head stride != V
        os.environ["FLLIPER_FORMHP_GDN_CORE_GNORM"] = "0"
        res.append(prep(n) is None)                                             # the switch
        os.environ["FLLIPER_FORMHP_GDN_CORE_GNORM"] = "1"
        gcg.CoreGnormState.ok.clear()
        gcg._capturing = lambda: True
        res.append(prep(n) is None)                                             # a capture before the self-test verdict
        print("RES", res)
    """)
    assert r == [True] * 8, r


def test_switches_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_GDN_SPLIT_VIEWS.get() is True
    assert envs.FLLIPER_FORMHP_GDN_CORE_GNORM.get() is True


# ---- (4) the model and the verify conv (pure torch, no kernel) ---------------------------------------------------------------

HEAD = 16


class _Attn:
    def __init__(self, v_heads, take_norm=False):
        self.v_heads, self.take_norm, self.seen, self.kw = v_heads, take_norm, None, None

    def __call__(self, forward_batch, mixed_qkv, a, b, **kw):
        self.seen, self.kw = (mixed_qkv, a, b), kw
        mixed_qkv, a, b = mixed_qkv.contiguous(), a.contiguous(), b.contiguous()
        T = mixed_qkv.shape[0]
        v = mixed_qkv[:, -self.v_heads * HEAD:].reshape(T, self.v_heads, HEAD)
        out = (v * (torch.sigmoid(a).unsqueeze(-1) + torch.tanh(b).unsqueeze(-1)) + mixed_qkv[:, 0:1].unsqueeze(-1)).unsqueeze(0)
        req = kw.get("gnorm")
        if self.take_norm and req is not None:
            req.done, req.y = True, out[0] * 2.0
        return out


class _Norm:
    def __init__(self):
        self.weight = torch.randn(HEAD)
        self.calls = 0

    def __call__(self, x, z):
        self.calls += 1
        z2 = z.reshape(-1, z.shape[-1])
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight * torch.nn.functional.silu(z2)


def _gdn(k_heads=6, v_heads=18, norm=None, take_norm=False):
    from flliper.srt.models import qwen3_5

    gdn = object.__new__(qwen3_5.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn.num_k_heads, gdn.num_v_heads = 16, 48
    gdn.local_num_k_heads, gdn.local_num_v_heads = k_heads, v_heads
    gdn.head_k_dim = gdn.head_v_dim = HEAD
    gdn.attn = _Attn(v_heads, take_norm)
    gdn.__dict__["norm"] = norm if norm is not None else _Norm()
    gdn.out_proj = lambda x: (x, None)
    return gdn


def _split_copy(qkvz, ba, hk, hv, dk, dv):
    """the contiguous split kernel's result (an identity copy), in torch"""
    from flliper.jit_kernel.triton.gdn_fused_proj import qwen3_5_gdn_prefill_projection_views

    return tuple(t.contiguous() for t in qwen3_5_gdn_prefill_projection_views(qkvz, ba, hk, hv, dk, dv))


def _run_verify(gdn, monkeypatch, views: bool):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from flliper.srt.models import qwen3_5

    g = torch.Generator().manual_seed(2)
    fused = torch.randn(5, 2 * 6 * HEAD + 2 * 18 * HEAD + 2 * 18 + 4, generator=g)
    w = 2 * 6 * HEAD + 2 * 18 * HEAD
    qkvz, ba = fused[:, :w], fused[:, w:w + 36]
    gdn._forward_input_proj = lambda h: (qkvz, ba)
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_SPLIT_VIEWS", "1" if views else "0")
    with patch.object(qwen3_5, "_is_cuda", True), patch.object(qwen3_5, "_GDN_FUSED_QKVZBA_RATIOS", (1, 2, 3, 4)), \
            patch.object(qwen3_5, "fused_qkvzba_split_reshape_cat_contiguous", _split_copy):
        out = gdn.forward(torch.empty(5, 1), SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY))
    return out, qkvz, ba


def test_target_verify_hands_views_with_the_switch_on_and_copies_off(monkeypatch):
    gdn = _gdn()
    out_v, qkvz, ba = _run_verify(gdn, monkeypatch, True)
    mixed_qkv, a, b = gdn.attn.seen
    assert mixed_qkv.data_ptr() == qkvz.data_ptr() and not mixed_qkv.is_contiguous()
    assert b.data_ptr() == ba.data_ptr() and a.stride(0) == ba.stride(0)
    assert gdn.attn.kw == {}                                   # _Norm is not the 1-pass RMSNorm: no offer
    out_c, _, _ = _run_verify(gdn, monkeypatch, False)
    assert gdn.attn.seen[0].is_contiguous()
    assert torch.equal(out_v, out_c)


def test_the_norm_is_offered_for_the_1pass_rmsnorm_and_a_taken_offer_skips_it(monkeypatch):
    from flliper.srt.layers.attention.fla import layernorm_gated as lg

    monkeypatch.setattr(lg, "_use_cpu", False)
    norm = lg.RMSNorm(HEAD, eps=1e-6, norm_before_gate=True, device="cpu", dtype=torch.float32)
    calls = []
    monkeypatch.setattr(lg.RMSNorm, "forward", lambda self, x, z=None: calls.append(1) or x)
    gdn = _gdn(norm=norm, take_norm=True)
    out, qkvz, _ = _run_verify(gdn, monkeypatch, True)
    req = gdn.attn.kw["gnorm"]
    assert req.done and req.norm is norm and req.z.dim() == 3 and req.z.data_ptr() != 0
    assert calls == []                                          # the epilogue's rows go straight to out_proj
    assert torch.equal(out, req.y.reshape(5, -1))
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_CORE_GNORM", "0")
    gdn2 = _gdn(norm=norm, take_norm=True)
    _run_verify(gdn2, monkeypatch, True)
    assert gdn2.attn.kw == {} and calls == [1]                  # switch off: no offer, the norm runs


def test_verify_conv_keeps_the_dense_output_layout_for_a_strided_input(monkeypatch):
    from flliper.srt.layers.attention.linear import gdn_backend as gb

    seen = {}

    def fake_conv(x, state, w, bias, act, out=None, **kw):
        seen["x"], seen["out"] = x, out
        o = torch.empty_like(x) if out is None else out
        o.copy_(x * 2)
        return o

    monkeypatch.setattr(gb, "causal_conv1d_update", fake_conv)
    be = object.__new__(gb.GDNAttnBackend)
    be._verify_conv_scratch = torch.zeros(4, 8, 3)
    be._seed_verify_conv_window = lambda *a: torch.zeros(2, dtype=torch.int32)
    layer = SimpleNamespace(conv_weights=None, bias=None, activation="silu")
    B, D, dim, W = 2, 4, 8, 13
    base = torch.randn(B * D, W)
    for mixed in (base[:, :dim].contiguous(), base[:, :dim]):    # dense, then the split view
        xr = mixed.view(B, D, -1).transpose(1, 2)
        got = be._target_verify_conv(layer, xr, torch.zeros(4, 8, 3), torch.zeros(B, dtype=torch.int32), None,
                                     torch.arange(B), None, None, None)
        assert torch.equal(got.transpose(1, 2).reshape(B * D, -1), mixed * 2)
        flat = got.transpose(1, 2).view(B * D, -1)                # the backend's .view after the conv stays legal
        assert flat.is_contiguous()
    assert seen["out"] is not None and seen["out"].stride() == (D * dim, 1, dim)


# ---- (6) the card's compiler ----------------------------------------------------------------------------------------------------

_COMPILE = textwrap.dedent(
    """
    import re, types, torch, triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    H, HV, K, V, L, S = 16, 48, 128, 128, 16, 8          # the NF GDN geometry on the host (all heads), DFlash2 block 8, ring 16
    rec_all = []
    with tcc.capture(sd, "gdn_replayssm_spec_circular_kernel") as rec:
        for B in (1, 6):
            T = B * S
            q = torch.empty(T, H, K, dtype=DT); k = torch.empty(T, H, K, dtype=DT); v = torch.empty(T, HV, V, dtype=DT)
            ab = torch.empty(T, 2 * HV + 4, dtype=DT)
            zb = torch.empty(T, HV * V + 2 * H * K + HV * V, dtype=DT)
            z = zb[:, :HV * V].view(T, HV, V)
            for state_dt in (torch.float32, DT):
                for resid in (False, True):
                    for gn_mode in (None, "swish", "sigmoid"):
                        for bv in (64, 128):
                            out = torch.empty(T, HV, V, dtype=DT)
                            gn = None if gn_mode is None else dict(z=z, weight=torch.empty(V, dtype=DT), y=torch.empty_like(out),
                                                                   cnt=torch.zeros(64 * HV, dtype=torch.int32), eps=1e-6,
                                                                   swish=gn_mode == "swish", gpu_tree=True)
                            sd.gdn_replayssm_spec_decode(
                                q=q, k=k, v=v, a=ab[:, :HV], b=ab[:, HV:2 * HV], A_log=torch.empty(HV), dt_bias=torch.empty(HV),
                                checkpoint_state=torch.empty(8, HV, V, K, dtype=state_dt), d_cache=torch.empty(8, HV, L, V, dtype=DT),
                                k_cache=torch.empty(8, H, L, K, dtype=DT), g_cache=torch.empty(8, HV, L),
                                rawv_cache=torch.empty(8, HV, L, V, dtype=DT) if resid else None,
                                rawk_cache=torch.empty(8, H, L, K, dtype=DT) if resid else None, beta_cache=None, out=out,
                                query_start_loc=torch.arange(0, T + 1, S, dtype=torch.int32),
                                ssm_state_indices=torch.zeros(B, dtype=torch.int32), replay_indices=torch.zeros(B, dtype=torch.int32),
                                write_pos=torch.zeros(8, dtype=torch.int32), cache_base=torch.zeros(8, dtype=torch.int32),
                                is_flush=torch.zeros(8, dtype=torch.int8), max_cache_len=L, max_spec_len=S, scale=K ** -0.5,
                                use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", gnorm=gn, block_v=bv,
                                dot_precision="tf32")
    res = tcc.compile_all(rec, cc=120)
    bad = [k + " -> " + e for k, e in res if e is not None]
    lay = []
    for ln in rec:
        sig, cx, attrs, opts, key = tcc._signature(ln)
        if not cx.get("FUSE_GNORM"):
            continue
        kk = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=opts)
        wide = re.search(r"\\}\\) : \\(tensor<\\d+x128xf32", kk.asm["ttgir"])       # a reduce over a whole head: the compiler's tree
        sq = len(re.findall(r"fma\\.rn\\.f32(?:x2)?\\s+%\\w+, (%\\w+), \\1,", kk.asm["ptx"]))   # fma(x, x, acc): the 1-pass chain
        n_atom = len(re.findall(r"atom\\.global\\.gpu\\.acq_rel\\.add", kk.asm["ptx"]))   # arrival: one per epilogue call site
        atom = (n_atom == 3 and "ld.global.cg" in kk.asm["ptx"]) if cx.get("NV", 1) > 1 else n_atom == 0
        lay.append("ok" if (wide is None and sq > 0 and atom) else f"wide={wide is not None} sq_fma={sq} atom={atom}")
        break_after = len(lay) >= 4
        if break_after:
            break
    print("RES", [len(rec), len(res), bad[:3], sorted(set(lay))])
    """
)


def test_every_verify_variant_compiles_for_sm120_with_the_reference_row_sum_tree():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=3600)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_variants, bad, lays = ast.literal_eval(out[0][4:])
    assert n_launch == 48 and n_variants >= 24, (n_launch, n_variants)
    assert bad == [], bad
    assert lays == ["ok"], lays
