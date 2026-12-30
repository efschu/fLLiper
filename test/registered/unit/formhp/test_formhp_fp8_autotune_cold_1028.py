"""formhp-fp8cold-1028: FORMHP-FP8-AUTOTUNE times each lane with the L2 flushed before every call (the weights come from DRAM, as in the
decode graph), not L2-warm.

Finding (formb154 boot, …_b9ac7eed6d_1028_175658.D.log): ``FORMHP-FP8-AUTOTUNE N=16384 K=2560 bm=64 ... best=w8a8:torch 20.3us`` -- below the
DRAM floor of that weight (42 MB / 1.79 TB/s = 23.4 us): ``graph_time_us`` replays eight calls on the SAME weight, which stays in the 5090's
96 MB L2, so the ranking was made on L2 hits. In the decode graph every layer's weight is cold: FORMHP-DENSECLOCK-FINE gdn_block.in_proj 37 us,
out_proj (2560 x 6144, autotuned 18.9 us warm) 18.5 us against a 8.8 us floor. The cold timer reads a flush buffer larger than the L2 before
every call and subtracts the flush-only time.

Pinned (CPU, the graph timer stubbed):
(1) ``cold_graph_time_us`` = time(flush + call) - time(flush), never below 0, and the flush runs before EVERY call;
(2) ``timer_for``: switch on + a flush buffer -> the cold timer, labelled ``cold(flush <MiB>MiB)``; switch off -> the warm timer
    ``warm(off)``; a buffer that cannot be made -> the warm timer, the reason named;
(3) the tuner's line carries the timing label; ``pick`` hands the chosen timer to ``tune``.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import torch

from flliper.srt.layers.quantization import formhp_fp8_autotune as at


def test_cold_time_subtracts_the_flush_and_flushes_before_every_call(monkeypatch):
    seq = []
    flush = torch.zeros(16, dtype=torch.int32)

    def fake_graph_time(fn, **kw):
        seq.clear()
        fn()
        return 130.0 if "call" in seq else 100.0

    monkeypatch.setattr(at, "graph_time_us", fake_graph_time)
    monkeypatch.setattr(at, "_flush_read", lambda buf: seq.append("flush"))
    us = at.cold_graph_time_us(lambda: seq.append("call"), flush=flush)
    assert us == 30.0
    fake_graph_time(lambda: (at._flush_read(flush), seq.append("call")))
    assert seq == ["flush", "call"]
    monkeypatch.setattr(at, "graph_time_us", lambda fn, **kw: 90.0 if ("call" in (fn() or [])) else 100.0)
    assert at.cold_graph_time_us(lambda: ["call"], flush=flush) >= 0.0


def test_timer_for_switch_buffer_and_fallback(monkeypatch):
    envs = {"FLLIPER_FORMHP_FP8_AUTOTUNE_COLD": True, "FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB": 128}
    monkeypatch.setattr(at, "_env", lambda name, default: envs.get(name, default))
    monkeypatch.setattr(at, "_flush_buffer", lambda device, mib: torch.zeros(4, dtype=torch.int32))
    timer, label = at.timer_for("cuda")
    assert label == "cold(flush 128MiB)" and timer is not at.graph_time_us
    envs["FLLIPER_FORMHP_FP8_AUTOTUNE_COLD"] = False
    timer, label = at.timer_for("cuda")
    assert label == "warm(off)" and timer is at.graph_time_us
    envs["FLLIPER_FORMHP_FP8_AUTOTUNE_COLD"] = True

    def boom(device, mib):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(at, "_flush_buffer", boom)
    timer, label = at.timer_for("cuda")
    assert timer is at.graph_time_us and label.startswith("warm(no flush buffer: RuntimeError")


def test_tune_line_names_the_timing_and_pick_passes_the_timer(monkeypatch):
    run = lambda kind, spec: (lambda: None)
    dec, line = at.tune(64, 64, 64, run, ("w8a8", "cutlass"), 170, timer=lambda fn: 10.0, allow_gemv=False, timing="cold(flush 128MiB)")
    assert "timing=cold(flush 128MiB)" in line
    seen = {}
    monkeypatch.setattr(at, "_capturing", lambda: False)
    monkeypatch.setattr(at, "timer_for", lambda device: ("T", "cold(flush 128MiB)"))
    monkeypatch.setattr(at, "tune", lambda *a, **k: (seen.update(k) or (None, "keep")))
    at.reset()

    class FakeMethod:
        def small_t(self):
            return 16

    layer = types.SimpleNamespace(weight=torch.zeros(4096, 2560, dtype=torch.float8_e4m3fn), weight_scale=torch.ones(2560))
    x = types.SimpleNamespace(is_cuda=True, device="cuda", dtype=torch.bfloat16, shape=(48, 4096), dim=lambda: 2, numel=lambda: 48 * 4096)
    from flliper.srt.layers.quantization import formhp_fp8_gemv as fg

    monkeypatch.setattr(fg, "_sm_count", lambda device=None: 170)
    at.pick(FakeMethod(), layer, x)
    assert seen.get("timer") == "T" and seen.get("timing") == "cold(flush 128MiB)"
