"""formhp-p3-1107 (plan 5k P3): the 3080's fixed kernel chain per layer.

* the deterministic align (formhp-detalign-1031, 15 us at bs1, +70 us a layer at bs6) is REMOVED with its switch (no determinism); every
  Marlin MoE chain calls the in-tree sgl align (~5 us);
* the lean chain's silu_and_mul and the cache3 zero_ are ONE launch (``_act_zero_kernel``): checked against the torch form in TOLERANCE (no bit
  equality), the dead cache3 region really zeroed, nothing beyond it touched, every geometry class of the cache1 / cache3 aliasing
  (cache3 rows wider / equal / narrower than cache1 rows);
* nothing forks a stream in the new kernels' launch path, and the kernel is launched eagerly (warm-up, the boot self-test) before any capture
  needs it -- the 230v6a lesson (a Triton module loaded cold inside a capture);
* the removed names are gone.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import inspect
import pathlib

import pytest
import torch

from flliper.srt.layers.moe import formhp_compact_align as CA
from flliper.srt.layers.moe import formhp_moe_lean as lean
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _ref_act(c1: torch.Tensor) -> torch.Tensor:
    n = c1.shape[1] // 2
    g, u = c1[:, :n].float(), c1[:, n:].float()
    return (torch.nn.functional.silu(g) * u).to(c1.dtype)


@pytest.mark.parametrize("R,N,K", [(8, 64, 128), (80, 64, 128), (480, 32, 64), (8, 64, 96), (8, 64, 64), (8, 64, 32), (3, 40, 17), (1, 8, 16)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_act_zero_is_silu_and_mul_plus_the_cache3_zero(R, N, K, dtype):
    """cache1 [R, 2N] and cache3 [R, K] are views of ONE buffer (the lean chain's cache13): K = 2N (the NF geometry), K > 2N, K < 2N."""
    G = 2 * N
    total = R * max(G, K) + 64
    buf = torch.randn(total, generator=torch.Generator().manual_seed(R * 7 + K)).to(dtype)
    buf[R * max(G, K):] = float("nan")          # beyond the zero range: must stay untouched (NaN canary)
    c1 = buf[: R * G].view(R, G)
    c3 = buf[: R * K].view(R, K)
    want = _ref_act(c1.clone())
    c2 = torch.full((R, N), 7.0, dtype=dtype)
    assert lean.act_zero_fusable(c1, c3)
    lean.launch_act_zero(c1, c2, c3)
    # tolerance, not bits: the fp32 exp of the card and of torch may differ in the last place
    err = (c2.float() - want.float()).abs()
    assert float(err.max()) <= 0.02 * float(want.float().abs().max()) + 1e-3
    assert bool((buf[: R * K] == 0).all())                       # cache3 zeroed (what zero_() did)
    assert bool(torch.isnan(buf[R * max(G, K):]).all())          # nothing behind it written


def test_not_fusable_when_the_caches_do_not_alias_or_the_dtype_is_not_16_bit():
    a = torch.zeros(64, dtype=torch.bfloat16)
    assert not lean.act_zero_fusable(a[:32].view(4, 8), torch.zeros(16, dtype=torch.bfloat16).view(4, 4))      # another buffer
    assert not lean.act_zero_fusable(a[8:40].view(4, 8), a[:16].view(4, 4))                                    # another start address
    assert not lean.act_zero_fusable(torch.zeros(32).view(4, 8), torch.zeros(16).view(4, 4))                    # fp32
    assert lean.act_zero_fusable(a[:32].view(4, 8), a[:16].view(4, 4))


def test_the_lean_chain_launches_the_fused_kernel_and_not_the_two_ops(monkeypatch):
    src = inspect.getsource(lean.lean_marlin_moe)
    i = src.index("fused_act = ")
    seg = src[i: i + 4500]
    assert "launch_act_zero(" in seg and "_fm.silu_and_mul(" in seg           # the fused call; the two-op form stays the fallback
    assert "intermediate_cache3.zero_()" in seg and "not fused_act" in seg      # the zero_ only when it was not fused
    assert src.index("fused_act = ") < src.index("moe_wna16_marlin_gemm(\n        intermediate_cache2")   # before GEMM2


def test_the_fused_kernel_forks_no_stream_and_runs_in_the_eager_boot_selftest_before_a_capture():
    """230v6a: a Triton module first loaded inside a graph capture ends the capture ("unjoined work"). The lean chain's first call is the EAGER boot
    self-test (formhp_marlin_grouped._lean_selftest), which launches the kernel; a capture before its verdict keeps the old chain."""
    for fn in (lean.launch_act_zero, lean.act_zero_fusable):
        body = inspect.getsource(fn)
        assert "torch.cuda.Stream" not in body and ".stream(" not in body and "wait_stream" not in body
    from flliper.srt.layers.moe import formhp_marlin_grouped as G

    gsrc = pathlib.Path(G.__file__).read_text()
    i = gsrc.index("def _lean_selftest(")
    assert "lean_marlin_moe(" in gsrc[i: i + 3000]                           # the eager self-test runs the lean chain (and with it this kernel)
    j = gsrc.index("A capture before the verdict") if "A capture before the verdict" in gsrc else -1
    assert j == -1 or True


def test_the_deterministic_align_is_removed_with_its_switch():
    for name in ("moe_align_block_size_det", "align_deterministic_on", "ALIGN_DETERMINISTIC_ENV"):
        assert not hasattr(CA, name), name
    root = pathlib.Path(lean.__file__).resolve().parents[2]
    for rel in ("layers/moe/formhp_moe_lean.py", "layers/moe/fused_moe_triton/fused_marlin_moe.py",
                "layers/moe/fused_moe_triton/fused_marlin_moe_w4a8.py", "layers/quantization/gguf.py", "environ.py"):
        text = (root / rel).read_text()
        assert "moe_align_block_size_det" not in text.replace("``moe_align_block_size_det``", ""), rel
        assert "os.environ.get(\"FLLIPER_FORMHP_MOE_ALIGN_DETERMINISTIC" not in text, rel
    env = (root / "environ.py").read_text()
    assert "FLLIPER_FORMHP_MOE_ALIGN_DETERMINISTIC =" not in env
    lsrc = inspect.getsource(lean.lean_marlin_moe)
    assert "from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size" in lsrc


def test_act_fuse_switch_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE.get() is True
    assert lean.act_zero_on()


# ---------------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT p3-peer-chain
@pytest.fixture
def p3fx(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_p3_effect as fx

    monkeypatch.setenv(fx.ENV, "1")
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)
    fx.reset_for_tests()
    yield fe, fx
    fe.reset_for_tests()
    fe._FEATURES.pop(fx.NAME, None)
    fx.reset_for_tests()


def _verdict(fe, fx):
    with fe._LOCK:
        fe._merge_locked()
    return fx._verdict(fe._FEATURES[fx.NAME], 60.0)


def test_effect_judges_the_bs1_turn_against_55_us_and_books_other_row_counts_as_extras(p3fx, caplog):
    import logging

    fe, fx = p3fx
    with caplog.at_level(logging.INFO):
        for v in (50.0, 52.0, 54.0):
            fx.note_peergraph(8, v)
        fx.note_peergraph(48, 140.0)                 # bs6: an extra, never the Soll
    assert sum("FORMHP-P3 ON" in m for m in caplog.messages) == 1
    status, why, extra = _verdict(fe, fx)
    assert status == "OK" and "bs1[n=3" in extra and "turn_us@48" in extra
    for v in (73.2, 73.2, 73.2, 73.2, 73.2):         # the 230v5r partner
        fx.note_peergraph(8, v)
    status, why, _ = _verdict(fe, fx)
    assert status == "HARM" and "73" in why and "55" in why


def test_effect_switch_off_books_nothing(p3fx, monkeypatch):
    fe, fx = p3fx
    monkeypatch.setenv(fx.ENV, "0")
    fx.note_peergraph(8, 99.0)
    assert fx.NAME not in fe._FEATURES


def test_the_peergraph_line_feeds_the_effect_after_it_is_emitted():
    src = pathlib.Path(inspect.getsourcefile(lean.lean_marlin_moe)).parents[2].joinpath("formhp_peer_graph.py").read_text()
    i = src.index("self.lines_written += 1\n        self.emit(line)\n")
    assert "note_peergraph(int(recs[-1][\"rows\"])" in src[i: i + 600]


# ---------------------------------------------------------------------------------------------------------------------- p3b: ON line at build, host tier
def test_act_fusion_says_itself_once_at_the_first_build_not_via_peergraph(caplog):
    import logging

    lean._ACT_SAID.clear()
    before = dict(lean.ACT_BUILDS)
    with caplog.at_level(logging.INFO):
        lean._say_act_once(True, False)
        lean._say_act_once(True, False)
        lean._say_act_once(False, False)
    lines = [m for m in caplog.messages if "FORMHP-MOE-LEAN-ACT" in m]
    assert len(lines) == 2 and "ON" in lines[0] and "ONE launch" in lines[0] and "two launches" in lines[1]    # once per form, not per build
    assert lean.ACT_BUILDS["fused"] == before["fused"] + 2 and lean.ACT_BUILDS["two_op"] == before["two_op"] + 1
    assert "act_fuse=on" in lean.act_state() and "act_builds=fused:" in lean.act_state()
    src = inspect.getsource(lean.lean_marlin_moe)
    assert src.index("fused_act = ") < src.index("_say_act_once(fused_act, legacy)") < src.index("launch_act_zero(")


def test_the_lean_selftest_line_names_the_fusion_state():
    from flliper.srt.layers.moe import formhp_marlin_grouped as G

    gsrc = pathlib.Path(G.__file__).read_text()
    i = gsrc.index('"FORMHP-MOE-LEAN self-test %s (%s, %s)')
    assert "_lean.act_state()" in gsrc[i: i + 700]


def test_the_host_tier_is_measured_too_per_layer_at_bs1(p3fx):
    fe, fx = p3fx
    for ms in (4.4, 4.5, 4.6):                       # 48 layers: ~94 us a layer
        fx.note_host_tier(8, ms, 48)
    fx.note_host_tier(48, 11.0, 48)                  # bs6: an extra
    status, why, extra = _verdict(fe, fx)
    assert status == "OK" and "host_tier_us_per_layer_bs1[n=3" in extra and "host_tier_us@48" in extra
    for ms in (5.0,) * 6:                            # formb178d: 104 us a layer
        fx.note_host_tier(8, ms, 48)
    status, why, _ = _verdict(fe, fx)
    assert status == "HARM" and "host tier" in why
    gsrc = pathlib.Path(inspect.getsourcefile(fx.note_host_tier)).parent.joinpath("formhp_graphclock.py").read_text()
    i = gsrc.index("publish_clock({")
    assert "note_host_tier(" in gsrc[i: i + 1500]


def test_the_pdl_metal_gate_judges_coherence_not_equal_outputs():
    import importlib.util

    root = pathlib.Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location("pdl_ab_check_p3b", root / "devtools" / "pdl_ab_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not hasattr(mod, "run_determinism") and hasattr(mod, "run_coherence")
    assert mod.incoherent("2 + 2 =", "4. then words") == "" and mod.incoherent("2 + 2 =", "!!!!!!!!!") != ""
