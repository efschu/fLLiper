"""WP16: --formhp-host-prefill-arith plumbing, the per-call arithmetic decision,
the layout-conversion dispatch and the cost model / decision matrix. CPU only."""

import argparse
import os

import pytest

try:
    import torch

    from flliper.srt.layers.moe import formhp_host_prefill_arith as A
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(A.ENV, raising=False)


# ---------------------------------------------------------------------------
# flag plumbing
# ---------------------------------------------------------------------------


def test_default_is_w4a16_and_parse_is_strict():
    assert A.DEFAULT == "w4a16" and A.CHOICES == ("w4a4", "w4a16")
    assert A.parse_host_prefill_arith(" W4A16 ") == "w4a16"
    with pytest.raises(ValueError):
        A.parse_host_prefill_arith("w8a8")


def test_flag_precedence_env_over_server_args_over_default(monkeypatch):
    ns = argparse.Namespace(formhp_host_prefill_arith="w4a16")
    assert A.host_prefill_arith(argparse.Namespace()) == "w4a16"  # no field: default W4A16
    assert A.host_prefill_arith(ns) == "w4a16"
    monkeypatch.setenv(A.ENV, "w4a4")
    assert A.host_prefill_arith(ns) == "w4a4"
    monkeypatch.setenv(A.ENV, "nonsense")
    with pytest.raises(ValueError):
        A.host_prefill_arith(ns)


def test_server_args_cli_field():
    from flliper.srt.server_args import ServerArgs

    p = argparse.ArgumentParser()
    ServerArgs.add_cli_args(p)
    # default w4a16 since 29.10. (experts W4A16 everywhere); w4a4 stays selectable for A/B
    assert p.parse_args(["--model-path", "x"]).formhp_host_prefill_arith == "w4a16"
    assert p.parse_args(["--model-path", "x", "--formhp-host-prefill-arith", "w4a4"]).formhp_host_prefill_arith == "w4a4"
    with pytest.raises(SystemExit):
        p.parse_args(["--model-path", "x", "--formhp-host-prefill-arith", "fp8"])
    import dataclasses

    default = {f.name: f.default for f in dataclasses.fields(ServerArgs)}["formhp_host_prefill_arith"]
    assert default == "w4a16"


def test_env_declared_with_empty_default():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_HOST_PREFILL_ARITH.get() == ""


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------


def R(**kw):
    base = dict(requested="w4a4", capability_major=12, phase="prefill", resident_layout="marlin",
                tokens_per_expert=160, native_kernel_present=True)
    base.update(kw)
    return A.resolve_expert_arith(**base)


def test_decode_is_w4a16_everywhere_whatever_the_flag():
    for req in A.CHOICES:
        for cc in (8, 12):
            d = R(requested=req, capability_major=cc, phase="decode")
            assert d.arith == "w4a16" and d.convert == "none"
    assert R(phase="decode").kernel == A.MARLIN_KERNEL
    assert R(phase="decode", resident_layout="native").kernel == A.NATIVE_W4A16_GROUPED


def test_peer_cards_always_run_marlin_in_prefill():
    d = R(capability_major=8)
    assert (d.arith, d.kernel, d.convert) == ("w4a16", A.MARLIN_KERNEL, "none")
    with pytest.raises(ValueError):
        R(capability_major=8, resident_layout="native")


def test_host_prefill_w4a4_converts_only_when_the_resident_layout_is_marlin():
    d = R()
    assert (d.arith, d.kernel, d.convert) == ("w4a4", A.SM12X_NATIVE_KERNEL, "inverse_scratch")
    d = R(resident_layout="native")
    assert (d.arith, d.convert) == ("w4a4", "none")


def test_flag_w4a16_runs_marlin_and_converts_only_from_native():
    assert (R(requested="w4a16").arith, R(requested="w4a16").convert) == ("w4a16", "none")
    d = R(requested="w4a16", resident_layout="native")
    assert (d.arith, d.kernel, d.convert) == ("w4a16", A.MARLIN_KERNEL, "forward_scratch")


def test_small_chunks_stay_on_marlin_without_conversion_when_resident_marlin():
    d = R(tokens_per_expert=A.MIN_TOKENS_PER_EXPERT - 1)
    assert (d.arith, d.convert) == ("w4a16", "none") and "break-even" in d.reason
    assert R(tokens_per_expert=A.MIN_TOKENS_PER_EXPERT).arith == "w4a4"
    d = R(tokens_per_expert=8, resident_layout="native")
    assert (d.arith, d.convert) == ("w4a16", "forward_scratch")


def test_missing_native_kernel_falls_back_loudly_or_raises_when_strict(caplog):
    with caplog.at_level("WARNING"):
        d = R(native_kernel_present=False)
    assert d.arith == "w4a16" and "fallback" in d.reason
    assert any("falls back to Marlin" in r.message for r in caplog.records)
    with pytest.raises(RuntimeError):
        R(native_kernel_present=False, strict=True)


def test_bad_inputs():
    with pytest.raises(ValueError):
        R(phase="train")
    with pytest.raises(ValueError):
        R(resident_layout="ggml")
    with pytest.raises(ValueError):
        R(requested="fp8")


# ---------------------------------------------------------------------------
# conversion dispatch
# ---------------------------------------------------------------------------


def _marlin_block(e=4, h=128, i=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    nb = L.native_block_from_checkpoint(
        torch.randint(0, 256, (e, 2 * i, h // 2), generator=g, dtype=torch.uint8),
        torch.randint(0, 256, (e, h, i // 2), generator=g, dtype=torch.uint8),
        torch.randint(0, 127, (e, 2 * i, h // 16), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.randint(0, 127, (e, h, i // 16), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.rand(e, generator=g) * 1e-3 + 1e-5,
        torch.rand(e, generator=g) * 1e-3 + 1e-5,
    )
    return nb, L.native_to_marlin(nb)


def test_convert_for_prefill_picks_gather_and_matches_the_reference():
    # CPU tensors: auto never picks the fused kernel (it needs CUDA tensors)
    assert not A._fused_usable(_marlin_block(e=1)[1])
    nb, mb = _marlin_block()
    for impl in ("auto", "gather", "ref"):
        out = A.convert_for_prefill(mb, impl=impl)
        for name in ("w13", "w2", "s13", "s2"):
            assert torch.equal(getattr(out, name).view(torch.uint8), getattr(nb, name).view(torch.uint8)), (impl, name)
    wave = A.convert_for_prefill(mb, ids=[3, 1])
    assert wave.num_experts == 2 and torch.equal(wave.w2, nb.w2[[3, 1]])


def test_fused_kernel_needs_cuda_or_interpreter_and_unknown_impl_is_refused(monkeypatch):
    _, mb = _marlin_block(e=1)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(RuntimeError, match="TRITON_INTERPRET"):
        A.convert_for_prefill(mb, impl="fused")
    with pytest.raises(ValueError):
        A.convert_for_prefill(mb, impl="turbo")


# ---------------------------------------------------------------------------
# cost model and matrix
# ---------------------------------------------------------------------------


def test_expert_bytes_and_wave_scratch():
    assert A.expert_bytes() == 2_764_800
    assert abs(A.expert_bytes() / 2**20 - 2.637) < 1e-3
    assert abs(A.scratch_bytes(134) / 2**20 - 353.3) < 0.2  # whole host tier of config C2
    assert A.scratch_bytes(34) / 2**20 < 126.6  # a 34-expert wave is below one expert slot (126.6 MiB/slot)


def test_move_cost_numbers_quoted_in_the_report():
    assert round(A.copy_us(A.expert_bytes(), 24.0)) == 107
    assert round(A.copy_us(A.expert_bytes(), 13.3)) == 194
    assert round(A.permute_us(A.expert_bytes(), 500.0)) == 16
    un = A.move_cost_us(link_gibps=24.0, perm_gbps=500.0, fused=False)
    fu = A.move_cost_us(link_gibps=24.0, perm_gbps=500.0, fused=True)
    assert fu["total_us"] == fu["copy_us"] < un["total_us"] == un["copy_us"] + un["permute_us"]
    assert un["permute_us"] / un["copy_us"] < 0.2  # the permutation is not what a move costs
    # whole host tier once per prefill chunk (config C2: 134 experts, 48 layers)
    assert round(A.prefill_conversion_ms_per_chunk(134, perm_gbps=1200.0, passes=1.0)) == 30
    assert round(A.prefill_conversion_ms_per_chunk(134, perm_gbps=1200.0, passes=8.0)) == 237


def test_decision_matrix_covers_every_card_and_phase_for_both_plans():
    assert set(A.DECISION_MATRIX) == {"5090 sm_120 (host)", "3080 sm_86 (peer)", "CPU tier (CCD0)"}
    for card, phases in A.DECISION_MATRIX.items():
        assert phases, card
        for phase, plans in phases.items():
            assert set(plans) == {"A", "V2"}, (card, phase)
            assert all(isinstance(v, str) and v for v in plans.values())
    host = A.DECISION_MATRIX["5090 sm_120 (host)"]
    assert set(host) == {"decode", "prefill w4a4", "prefill w4a16"}
    assert len(A.MOVE_MATRIX) >= 6 and all({"move", "how", "cost"} <= set(m) for m in A.MOVE_MATRIX)
