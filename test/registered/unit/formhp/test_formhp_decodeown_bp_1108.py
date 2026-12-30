"""230v7j question: what does ``bp_ms_per_min`` count? The engine's SPIN64 ops of a round are the back-pressure spin (ring slot free: the consumer is ring - lag rounds behind) and the lag spin
(round R - lag published by the CARD). The instrument is ``spin_ns - lag`` -- a card that is the slower side must therefore show NO back-pressure with a fast consumer."""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = _load("_s2b2_world_bp", "test_formhp_cxxrun_s2b2_1105.py")


@pytest.fixture(scope="module")
def L():
    return rl.lib()


def test_a_slow_card_and_a_fast_consumer_show_no_back_pressure(L, monkeypatch):
    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1")):
        monkeypatch.setenv(k, v)
    fdo.reset_for_tests()
    s, w = W._loop(L, monkeypatch, run_on=True, sched_s=0.0, gpu_s=0.020, launch_s=0.0, max_tokens=90)
    rounds = max(1, len(w.epochs))
    from flliper.srt.speculative import formhp_decodeown as d

    bp = float(d._S["bp_ms"])
    print("BP-PROBE rounds", rounds, "bp_ms", bp, "per round", bp / rounds, "gpu_s 20 ms")
    assert bp / rounds < 2.0, (bp, rounds)        # the card's 20 ms per round is the LAG wait, not back-pressure


S2 = _load("_s2_switch_bp", "test_formhp_decodeown_s2_switch_1107.py")


def test_a_slow_card_with_a_composer_switch_inside_the_run_still_shows_no_back_pressure(L, monkeypatch):
    import threading

    from flliper.srt.managers.scheduler import Scheduler

    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"), ("FLLIPER_FORMHP_CXXRUN_GRANT", "400")):
        monkeypatch.setenv(k, v)
    S2.rr.reset_for_tests()
    S2.rs.reset_for_tests()
    fdo.reset_for_tests()
    w = S2.SwitchWorld(L, max_tokens=170, gpu_s=0.010)
    w.reqs[0].max_tokens = 40
    c = S2.W.Req(2, 7, 150, 120)
    c.first_bonus = 13
    c.track_slots, c.next_track = [20, 21], 0
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13
    jb = S2.SBatch([c])
    s = S2.SwitchStub(w, jb, 30)
    w.consumed_fn = lambda: len(s.log)
    s.batch = w.batch = S2.SBatch(w.reqs)
    s.reqs = w.reqs
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive()
    w.close()
    rounds = max(1, len(s.log))
    bp = float(fdo._S["bp_ms"])
    print("BP-PROBE-SWITCH rounds", rounds, "bp_ms", bp, "per round", bp / rounds, "switches", w.run.counts.get("switch_activated", 0))
    assert w.run.counts.get("switch_activated", 0) >= 1
    assert bp / rounds < 2.0, (bp, rounds)


def test_probe_is_sampled_before_the_tuple_is_built_and_the_new_keys_reset(monkeypatch, caplog):
    """review r3 H4/H5: the 8-tuple of one round is built only when ``probe_due`` says so (first 24 and every 2048th), ``lag_ms`` / ``probe_n`` live in
    ``_S`` and ``reset_for_tests``."""
    from flliper.srt.speculative import formhp_round_run as rr

    fdo.reset_for_tests()
    assert fdo._S["lag_ms"] == 0.0 and fdo._S["probe_n"] == 0
    built = []

    def probe():
        built.append(1)
        return (7, 1.0, 0.5, 0.75, 0.25, 0.5, 3, 5)

    with caplog.at_level("INFO"):
        for _ in range(30):
            rr._decodeown_bp(8, 0.0, 0.25, probe)
    assert len(built) == 24 and fdo._S["probe_n"] == 30  # rounds 25..30 build nothing
    assert sum("BPPROBE" in r.getMessage() for r in caplog.records) == 24
    assert abs(fdo._S["lag_ms"] - 30 * 0.25) < 1e-9
    assert any("ring_occupancy=2" in r.getMessage() for r in caplog.records)  # next_round 5 - consumed 3
    fdo.reset_for_tests()
    assert fdo._S["lag_ms"] == 0.0 and fdo._S["probe_n"] == 0
