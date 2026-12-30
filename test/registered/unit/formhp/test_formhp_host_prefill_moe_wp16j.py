"""WP16 wiring: --formhp-host-prefill-arith called from the host tier's prefill MoE. CPU only.

Pinned here:
  * the phase: EXTEND / MIXED / SPLIT_PREFILL are prefill; DECODE, IDLE, TARGET_VERIFY and "nothing published" are
    decode (the conservative answer = Marlin);
  * the per-call decision matrix (flag x phase x card x tokens per expert x kernel presence x MoE config), pure
    and with META tensors (no data touched on any Marlin-bound path);
  * the native path over waves of scratch, against a dense reference: every used expert converted exactly once,
    scratch never larger than the wave, tokens without a lookup in the tier get 0, routed scaling applied;
  * the scratch conversion on REAL layouts (Marlin block -> native scratch bit-exact to the native source) and
    the NAMED fallback warning when the fused kernel is not importable;
  * the wiring in ModelOptNvFp4FusedMoEMethod.apply: no hook = the unchanged Marlin call; decode = Marlin; prefill
    w4a4 = the native combine and no Marlin call.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

try:
    import torch

    from flliper.srt.layers.moe import formhp_host_prefill_arith as A
    from flliper.srt.layers.moe import formhp_host_prefill_moe as H
    from flliper.srt.layers.moe import formhp_phase as P
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(A.ENV, raising=False)
    monkeypatch.delenv(H.WAVE_EXPERTS_ENV, raising=False)
    monkeypatch.delenv(H.HOST_TIER_ENV, raising=False)
    H._warned.clear()


# ---------------------------------------------------------------------------
# phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,phase",
    [
        (ForwardMode.EXTEND, "prefill"),
        (ForwardMode.MIXED, "prefill"),
        (ForwardMode.SPLIT_PREFILL, "prefill"),
        (ForwardMode.DECODE, "decode"),
        (ForwardMode.IDLE, "decode"),
        (ForwardMode.TARGET_VERIFY, "decode"),
        (None, "decode"),
    ],
)
def test_phase_from_forward_mode(mode, phase):
    assert P.phase_from_forward_mode(mode) == phase


def test_phase_scope_publishes_nests_and_restores():
    assert P.current_phase() == "decode"  # nothing published: conservative
    with P.host_prefill_phase_scope(ForwardMode.EXTEND):
        assert P.current_phase() == "prefill"
        with P.host_prefill_phase_scope(ForwardMode.DECODE):
            assert P.current_phase() == "decode"
        assert P.current_phase() == "prefill"
    assert P.current_phase() == "decode"
    with pytest.raises(RuntimeError):
        with P.host_prefill_phase_scope(ForwardMode.EXTEND):
            raise RuntimeError("boom")
    assert P.current_phase() == "decode"  # restored on error


def test_qwen4_exp_wraps_the_mlp_in_the_phase_scope():
    """Source-level pin of the model-side insertion point (the model file is too heavy to build here)."""
    import inspect

    from flliper.srt.models import qwen4_exp

    src = inspect.getsource(qwen4_exp.Qwen4ExpDecoderLayer._run_qwen4_exp_mlp) if hasattr(
        qwen4_exp, "Qwen4ExpDecoderLayer"
    ) else None
    if src is None:  # class name differs: find the owner of the method
        for obj in vars(qwen4_exp).values():
            if isinstance(obj, type) and "_run_qwen4_exp_mlp" in vars(obj):
                src = inspect.getsource(vars(obj)["_run_qwen4_exp_mlp"])
                break
    assert src is not None
    assert "with host_prefill_phase_scope(forward_batch.forward_mode):" in src
    assert "self.mlp(hidden_states, forward_batch)" in src


# ---------------------------------------------------------------------------
# decision matrix (pure)
# ---------------------------------------------------------------------------


def _d(**kw):
    base = dict(
        requested="w4a4", capability_major=12, phase="prefill", num_tokens=8192, top_k=10, num_experts=512,
        native_kernel_present=True,
    )
    base.update(kw)
    return H.decide_dispatch(**base)


def test_prefill_w4a4_on_the_5090_is_native_with_an_inverse_scratch():
    d = _d()
    assert d.native and d.arith == "w4a4" and d.convert == "inverse_scratch"
    assert d.tokens_per_expert == pytest.approx(160.0)
    assert d.kernel == A.SM12X_NATIVE_KERNEL


def test_decode_is_marlin_whatever_the_flag_says():
    for t in (1, 4, 8, 8192, 100000):
        d = _d(phase="decode", num_tokens=t)
        assert not d.native and d.arith == "w4a16" and d.convert == "none" and d.kernel == A.MARLIN_KERNEL


def test_flag_w4a16_is_marlin_in_place():
    d = _d(requested="w4a16")
    assert not d.native and d.arith == "w4a16" and d.convert == "none"


def test_break_even_sits_at_64_tokens_per_expert():
    # 64 tokens/expert at top-10 of 512 = 3276.8 tokens
    assert _d(num_tokens=3277).native
    short = _d(num_tokens=3276)
    assert not short.native and "break-even" in short.reason
    assert not _d(num_tokens=2048).native


def test_sm8x_peer_never_runs_native():
    d = _d(capability_major=8)
    assert not d.native and d.arith == "w4a16" and "FP4 tensor cores" in d.reason


def test_missing_native_kernel_falls_back_to_marlin_by_name(caplog):
    d = _d(native_kernel_present=False)
    assert not d.native and "fallback" in d.reason
    with pytest.raises(RuntimeError):
        _d(native_kernel_present=False, strict=True)


def test_unsupported_moe_config_forces_marlin_with_the_reason():
    d = _d(unsupported="swiglu clamp limit")
    assert not d.native and "swiglu clamp limit" in d.reason


def test_unsupported_native_reason_reads_the_runner_config():
    ok = types.SimpleNamespace(is_gated=True, activation="silu", gemm1_alpha=None, gemm1_clamp_limit=None, swiglu_limit=None)
    assert H.unsupported_native_reason(ok) is None
    for field, val, word in (
        ("activation", "gelu", "activation"),
        ("is_gated", False, "non-gated"),
        ("gemm1_alpha", 1.7, "gemm1_alpha"),
        ("swiglu_limit", 7.0, "clamp"),
        ("apply_router_weight_on_input", True, "router_weight"),
    ):
        cfg = types.SimpleNamespace(**{**vars(ok), field: val})
        assert word in H.unsupported_native_reason(cfg)


def test_tokens_per_expert_estimate_is_static():
    assert H.expected_tokens_per_expert(8192, 10, 512) == 160.0
    with pytest.raises(ValueError):
        H.expected_tokens_per_expert(1, 1, 0)


# ---------------------------------------------------------------------------
# waves
# ---------------------------------------------------------------------------


def test_plan_waves():
    assert H.plan_waves([], 4) == []
    assert H.plan_waves([5, 1, 3], 0) == [[1, 3, 5]]
    assert H.plan_waves([5, 1, 3], 5) == [[1, 3, 5]]
    assert H.plan_waves(range(10), 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


class FakeBlock:
    """Stands in for a MarlinExpertBlock where the layout is irrelevant."""

    def __init__(self, e, h):
        self.num_experts, self.hidden = e, h


class FakeScratch:
    def __init__(self, ids, gs):
        self.ids, self.gs = list(ids), gs  # gs: per-expert identity value (stands in for the expert)


def _fake_run(e=8, h=16, t=40, k=3, seed=0, wave=0, mask_some=True):
    g = torch.Generator().manual_seed(seed)
    gs = torch.rand(e, generator=g) + 0.5
    x = torch.randn(t, h, generator=g)
    ids = torch.randint(0, e, (t, k), generator=g)
    w = torch.rand(t, k, generator=g)
    local = ids.clone()
    if mask_some:
        local[torch.rand(t, k, generator=g) < 0.4] = -1
    conv_calls, native_calls = [], []

    def convert(block, wave_ids):
        conv_calls.append(list(wave_ids))
        return FakeScratch(wave_ids, gs[list(wave_ids)])

    def native(rows, scratch, ids_k1, weights_k1, in13, in2):
        native_calls.append((rows.shape[0], scratch))
        assert ids_k1.shape == (rows.shape[0], 1) and ids_k1.dtype == torch.int32
        assert int(ids_k1.max()) < len(scratch.ids) and int(ids_k1.min()) >= 0  # wave-local ids
        return rows * weights_k1 * scratch.gs[ids_k1[:, 0].long()].unsqueeze(1)

    out = H.run_native_waves(
        x, local, w, FakeBlock(e, h), torch.tensor(1.0), torch.tensor(1.0),
        wave_experts=wave, native_fn=native, convert_fn=convert,
    )
    ref = torch.zeros(t, h)
    for ti in range(t):
        for ki in range(k):
            if local[ti, ki] >= 0:
                ref[ti] += x[ti] * w[ti, ki] * gs[local[ti, ki]]
    return out, ref, local, conv_calls, native_calls


@pytest.mark.parametrize("wave", [0, 1, 3, 100])
def test_native_waves_equal_the_dense_reference(wave):
    out, ref, local, conv_calls, native_calls = _fake_run(wave=wave)
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-6)
    used = sorted(set(local[local >= 0].tolist()))
    converted = [e for c in conv_calls for e in c]
    assert sorted(converted) == used and len(converted) == len(set(converted))  # each used expert exactly once
    if wave:
        assert all(len(c) <= wave for c in conv_calls)
        assert len(conv_calls) == -(-len(used) // wave)
    else:
        assert len(conv_calls) == 1
    # every live lookup ran exactly once across the waves
    assert sum(n for n, _ in native_calls) == int((local >= 0).sum())


def test_tokens_without_a_lookup_in_the_tier_get_zero_and_nothing_converts():
    x = torch.randn(4, 8)
    conv = []
    out = H.run_native_waves(
        x, torch.full((4, 2), -1), torch.ones(4, 2), FakeBlock(4, 8), torch.tensor(1.0), torch.tensor(1.0),
        convert_fn=lambda b, i: conv.append(i), native_fn=lambda *a: pytest.fail("native call without lookups"),
    )
    assert conv == [] and torch.count_nonzero(out) == 0 and out.dtype == x.dtype


def test_output_dtype_follows_the_input_and_accumulation_is_fp32():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(10, 8, generator=g).to(torch.bfloat16)
    ids = torch.zeros(10, 4, dtype=torch.long)
    seen = {}

    def native(rows, scratch, ids_k1, w, a, b):
        seen["rows"] = rows.dtype
        return rows * w.to(rows.dtype)

    out = H.run_native_waves(
        x, ids, torch.full((10, 4), 0.25), FakeBlock(1, 8), torch.tensor(1.0), torch.tensor(1.0),
        native_fn=native, convert_fn=lambda b, i: FakeScratch(i, None),
    )
    assert out.dtype == torch.bfloat16 and seen["rows"] == torch.bfloat16
    assert torch.allclose(out.float(), x.float(), atol=1e-2)  # 4 lookups x 0.25 = identity


# ---------------------------------------------------------------------------
# scratch conversion on real layouts
# ---------------------------------------------------------------------------


def _native_problem(e=6, h=128, i=64, seed=0):
    from test.registered.unit.formhp.test_formhp_nvfp4_layouts_wp16 import _native, _problem

    return _native(_problem(e=e, h=h, i=i, seed=seed))


def _import_problem():
    try:
        return _native_problem()
    except Exception:  # package-relative import of the sibling test file is environment dependent
        g = torch.Generator().manual_seed(0)
        e, h, i = 6, 128, 64
        sc = lambda *s: torch.randint(0, 127, s, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)  # noqa: E731
        return L.native_block_from_checkpoint(
            torch.randint(0, 256, (e, 2 * i, h // 2), generator=g, dtype=torch.uint8),
            torch.randint(0, 256, (e, h, i // 2), generator=g, dtype=torch.uint8),
            sc(e, 2 * i, h // 16), sc(e, h, i // 16),
            torch.rand(e, generator=g) * 4e-4 + 2e-5, torch.rand(e, generator=g) * 4e-4 + 2e-5,
        )


def test_convert_scratch_is_bit_exact_and_warns_by_name_without_the_fused_kernel(caplog, monkeypatch):
    native = _import_problem()
    marlin = L.native_to_marlin(native)
    monkeypatch.setattr(A, "fused_kernel_available", lambda: False)
    if hasattr(A, "_fused_usable"):
        monkeypatch.setattr(A, "_fused_usable", lambda block: False)
    assert H.conversion_impl(marlin) == "gather"
    ids = [4, 1, 3]
    with caplog.at_level("WARNING"):
        scratch = H.convert_scratch(marlin, ids)
        H.convert_scratch(marlin, ids)  # second call: no second warning
    warns = [r for r in caplog.records if H.FALLBACK_WARNING in r.getMessage()]
    assert len(warns) == 1 and "237 ms" in warns[0].getMessage()
    sel = native.__class__(*(getattr(native, f)[ids] for f in ("w13", "w2", "s13", "s2", "gs13", "gs2")))
    for f in ("w13", "w2"):
        assert torch.equal(getattr(scratch, f), getattr(sel, f))
    for f in ("s13", "s2"):
        assert torch.equal(getattr(scratch, f).view(torch.uint8), getattr(sel, f).view(torch.uint8))
    assert torch.equal(scratch.gs13, sel.gs13)  # fp32 sidecar: exact


def test_waves_over_a_real_marlin_block_hand_the_native_call_the_right_scratch(monkeypatch):
    native = _import_problem()
    marlin = L.native_to_marlin(native)
    monkeypatch.setattr(A, "fused_kernel_available", lambda: False)
    if hasattr(A, "_fused_usable"):
        monkeypatch.setattr(A, "_fused_usable", lambda block: False)
    g = torch.Generator().manual_seed(7)
    t, k = 24, 3
    x = torch.randn(t, marlin.hidden, generator=g)
    local = torch.randint(0, native.num_experts, (t, k), generator=g)
    local[0, 0] = -1
    seen = []

    def native_fn(rows, scratch, ids_k1, w, a, b):
        wave_ids = sorted(set(local[local >= 0].tolist()))
        seen.append((scratch, ids_k1[:, 0].tolist()))
        return torch.zeros(rows.shape[0], marlin.hidden)

    H.run_native_waves(x, local, torch.ones(t, k), marlin, torch.tensor(1.0), torch.tensor(1.0), wave_experts=2,
                       native_fn=native_fn)
    used = sorted(set(local[local >= 0].tolist()))
    assert len(seen) == -(-len(used) // 2)
    for n, (scratch, wave_local) in enumerate(seen):
        ids = used[n * 2 : n * 2 + 2]
        assert torch.equal(scratch.w13, native.w13[ids])
        assert scratch.num_experts == len(ids) and max(wave_local) < len(ids)


# ---------------------------------------------------------------------------
# the hook on a layer (CPU tensors + fake native call, and META tensors for every Marlin-bound path)
# ---------------------------------------------------------------------------


def _layer_from(native, e_global):
    marlin = L.native_to_marlin(native)
    e = marlin.num_experts
    layer = types.SimpleNamespace(
        w13_weight=marlin.w13, w2_weight=marlin.w2, w13_weight_scale=marlin.s13, w2_weight_scale=marlin.s2,
        w13_weight_scale_2=marlin.gs13, w2_weight_scale_2=marlin.gs2,
        w13_input_scale=torch.full((e, 2), 0.5), w2_input_scale=torch.full((e,), 0.25),
        num_experts=e_global,
    )
    return layer, marlin


def _cfg(**kw):
    base = dict(is_gated=True, activation="silu", gemm1_alpha=None, gemm1_clamp_limit=None, swiglu_limit=None,
                routed_scaling_factor=None, apply_router_weight_on_input=False, num_experts=8)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _hook(**kw):
    base = dict(requested="w4a4", capability_major=12, native_kernel_present=True, num_experts=8)
    base.update(kw)
    return H.HostTierPrefillHook(**base)


def _out(x, ids, w):
    return types.SimpleNamespace(hidden_states=x, topk_output=types.SimpleNamespace(topk_ids=ids, topk_weights=w))


def test_hook_native_prefill_combine_matches_the_dense_reference_with_expert_map_and_scaling():
    native = _import_problem()
    e_local = native.num_experts  # 6 local experts of 8 global
    layer, marlin = _layer_from(native, e_global=8)
    gs = native.gs13.clone()
    expert_map = torch.tensor([0, 1, -1, 2, 3, -1, 4, 5])  # global -> local; globals 2 and 5 live elsewhere
    t, k = 256, 2  # 256 * 2 / 8 = 64 tokens/expert: exactly the break-even
    g = torch.Generator().manual_seed(3)
    x = torch.randn(t, marlin.hidden, generator=g)
    ids = torch.randint(0, 8, (t, k), generator=g)
    w = torch.rand(t, k, generator=g)

    calls = []

    def native_fn(rows, scratch, ids_k1, weights_k1, in13, in2):
        calls.append((float(in13), float(in2)))
        return rows * weights_k1 * scratch.gs13[ids_k1[:, 0].long()].unsqueeze(1)

    hook = _hook(native_fn=native_fn, wave_experts=4)
    with P.host_prefill_phase_scope(ForwardMode.EXTEND):
        res = hook.try_apply(layer, _out(x, ids, w), _cfg(routed_scaling_factor=2.5), expert_map)
    assert res is not None
    ref = torch.zeros_like(x)
    for ti in range(t):
        for ki in range(k):
            loc = int(expert_map[ids[ti, ki]])
            if loc >= 0:
                ref[ti] += x[ti] * w[ti, ki] * gs[loc]
    assert torch.allclose(res.hidden_states, ref * 2.5, rtol=1e-4, atol=1e-5)
    assert calls and all(c == (0.5, 0.25) for c in calls)  # per-layer activation scales: max over the layer
    assert hook.counts == {"w4a4:native": 1}


def test_hook_steps_aside_to_marlin_by_decision_and_touches_no_data():
    """Meta tensors: no Marlin-bound path may read a value."""
    layer = types.SimpleNamespace(num_experts=512)
    x = torch.empty(8192, 2560, device="meta", dtype=torch.bfloat16)
    ids = torch.empty(8192, 10, device="meta", dtype=torch.int64)
    w = torch.empty(8192, 10, device="meta")
    short_x = torch.empty(1024, 2560, device="meta", dtype=torch.bfloat16)
    short_i = torch.empty(1024, 10, device="meta", dtype=torch.int64)

    def run(hook, phase_mode, xx=x, ii=ids, ww=w, cfg=None):
        with P.host_prefill_phase_scope(phase_mode):
            return hook.try_apply(layer, _out(xx, ii, ww), cfg or _cfg(num_experts=512), None)

    boom = lambda *a, **k: pytest.fail("data touched on a Marlin-bound path")  # noqa: E731
    h16 = _hook(requested="w4a16", num_experts=512, native_fn=boom, convert_fn=boom)
    h4 = _hook(num_experts=512, native_fn=boom, convert_fn=boom)
    assert run(h4, ForwardMode.DECODE) is None and h4.counts == {}  # decode: not even counted
    assert run(h4, ForwardMode.TARGET_VERIFY) is None and h4.counts == {}
    assert run(h16, ForwardMode.EXTEND) is None and h16.counts == {"w4a16:marlin": 1}
    assert run(h4, ForwardMode.EXTEND, short_x, short_i) is None and h4.counts == {"w4a16:marlin": 1}
    assert run(h4, ForwardMode.EXTEND, cfg=_cfg(num_experts=512, swiglu_limit=7.0)) is None
    assert h4.counts == {"w4a16:marlin": 2}
    h_sm8 = _hook(capability_major=8, num_experts=512, native_fn=boom, convert_fn=boom)
    assert run(h_sm8, ForwardMode.EXTEND) is None and h_sm8.counts == {"w4a16:marlin": 1}


def test_hook_for_layer_is_none_unless_marked_on_an_sm12x_card(monkeypatch):
    layer = types.SimpleNamespace()
    assert H.hook_for_layer(layer) is None
    assert layer._formhp_host_prefill_hook is False  # negative answer cached
    assert H.hook_for_layer(layer) is None
    marked = types.SimpleNamespace(formhp_host_tier=True)
    assert H.hook_for_layer(marked) is None  # no CUDA here
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    marked2 = types.SimpleNamespace(formhp_host_tier=True)
    hook = H.hook_for_layer(marked2)
    assert isinstance(hook, H.HostTierPrefillHook) and H.hook_for_layer(marked2) is hook
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    assert H.hook_for_layer(types.SimpleNamespace(formhp_host_tier=True)) is None
    monkeypatch.setenv(H.HOST_TIER_ENV, "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    assert H.hook_for_layer(types.SimpleNamespace()) is not None  # process-wide mark


# ---------------------------------------------------------------------------
# wiring in ModelOptNvFp4FusedMoEMethod.apply
# ---------------------------------------------------------------------------


def _method():
    from flliper.srt.layers.moe.utils import MoeRunnerBackend
    from flliper.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod

    m = object.__new__(ModelOptNvFp4FusedMoEMethod)
    m.moe_runner_config = _cfg()
    m._moe_runner_backend = MoeRunnerBackend.MARLIN
    ran = []
    m.runner = types.SimpleNamespace(run=lambda dispatch_output, quant_info: ran.append(quant_info) or "MARLIN-RESULT")
    return m, ran


def test_apply_wiring_marlin_unchanged_without_hook_decode_marlin_prefill_native():
    native = _import_problem()
    layer, marlin = _layer_from(native, e_global=8)
    layer.w13_weight_scale_2 = marlin.gs13
    m, ran = _method()
    t, k = 256, 2
    x = torch.randn(t, marlin.hidden)
    ids = torch.randint(0, 6, (t, k))
    w = torch.rand(t, k)
    do = _out(x, ids, w)

    # 1. a layer that is not a host-tier layer: the Marlin call, nothing else
    layer._formhp_host_prefill_hook = False
    with P.host_prefill_phase_scope(ForwardMode.EXTEND):
        assert m.apply(layer, do) == "MARLIN-RESULT"
    assert len(ran) == 1

    # 2. host-tier layer, decode: Marlin
    native_calls = []
    layer._formhp_host_prefill_hook = _hook(
        num_experts=8,
        native_fn=lambda rows, s, i, ww, a, b: native_calls.append(1) or torch.zeros(rows.shape[0], marlin.hidden),
        convert_fn=lambda b, i: FakeScratch(i, None),
    )
    with P.host_prefill_phase_scope(ForwardMode.DECODE):
        assert m.apply(layer, do) == "MARLIN-RESULT"
    assert len(ran) == 2 and native_calls == []

    # 3. host-tier layer, prefill chunk above the break-even, w4a4: the native combine, no Marlin call
    with P.host_prefill_phase_scope(ForwardMode.EXTEND):
        res = m.apply(layer, do)
    assert len(ran) == 2 and native_calls
    assert res.hidden_states.shape == x.shape

    # 4. same layer, short prefill chunk: Marlin again
    short = _out(x[:16], ids[:16], w[:16])
    with P.host_prefill_phase_scope(ForwardMode.EXTEND):
        assert m.apply(layer, short) == "MARLIN-RESULT"
    assert len(ran) == 3
