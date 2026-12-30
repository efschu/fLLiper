"""S-E1 step 1 (Zielbild entkopplung-zielbild-1107.md §2 "Rueckdruck" [ZP-20]): ring 8 -> 64 as a setting, E and the composition's generation in every
ring slot, the acceptance instruments (bp_ms per minute, longest consumer pause against the ring's slack).

  * the depth: ``FLLIPER_FORMHP_CXXLOOP_RING_DEPTH`` (default 64, clamped 4..1024), the ResultRing / engine / word ring all follow it;
  * the gate stamps every ISSUED round's slot with E (a switch = one transaction) and the generation of its composition, the consumer maps a consumed
    round by the slot's generation -- a disagreement with the switch-word mapping is a DEFECT, the slot wins;
  * a consumer that lags by dozens of rounds (a GIL spike of 0.3 s) costs the card nothing with ring 64 (bp 0) and does with ring 8 (bp > 0);
  * the ring's slack instrument: a consumer pause at / past (ring - lag) x best round is named.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as fdo  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _load(name, fname):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B2 = _load("_b2_world_s1", "test_formhp_decodeown_b2_1107.py")
BLOCK, START = B2.BLOCK, B2.START


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    rr.reset_for_tests()
    fdo.reset_for_tests()
    yield
    rr.reset_for_tests()
    fdo.reset_for_tests()


class World(B2.World):
    """The B2 world with a ring of ``ring`` slots."""

    def __init__(self, L, ring, gpu_s=0.0):
        self.L, self.gpu_s = L, gpu_s
        self.ring = ct.ResultRing(block=BLOCK, ring=ring, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=ring, L=L, spin_timeout_ns=int(10e9))
        self.last = {i: s[0] for i, s in START.items()}
        self.length = {i: s[1] for i, s in START.items()}
        self.rounds_run = []


# -- the depth ----------------------------------------------------------------------------------------------------------------------------
def test_a_default_ring_depth_is_64_and_the_env_sets_it_clamped(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", raising=False)
    assert ct.ring_depth() == 64
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "16")
    assert ct.ring_depth() == 16
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "1")
    assert ct.ring_depth() == 4
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "999999")
    assert ct.ring_depth() == 1024
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "garbage")
    assert ct.ring_depth() == 64


def test_the_module_ring_constant_is_the_depth_unless_the_env_overrode_it_at_import():
    want = int(os.environ.get("FLLIPER_FORMHP_CXXLOOP_RING_DEPTH", "64"))
    assert ct.RING == max(4, min(1024, want))
    r = ct.ResultRing(block=BLOCK, backend="mmap")      # the default argument is the constant
    try:
        assert r.ring == ct.RING and r.slot_bytes * r.ring == len(r._buf)
        assert r.off_epoch == 8 and r.off_gen == 16 and r.off_tokens == 64   # E / generation sit in the header, before the tokens
    finally:
        r.close()


# -- E and the generation in the slot ------------------------------------------------------------------------------------------------------
def _switch_run(L, ring, grant=70, gpu_s=0.002):
    ids_a, ids_b = [0, 1, 2], [0, 2]
    w = World(L, ring, gpu_s=gpu_s)
    got = []
    drv = rr.RunDriver(w.eng, w.ring, rows=3, block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=grant)
    body, keep = w.program_body(ids_a)
    drv.install(0, body, keep=keep)
    drv.leave_on = True
    drv.set_stop_ids([])
    body_b, keep_b = w.program_body(ids_b)
    t, gl = drv.composition(2, max_len=[1 << 40, 1 << 40], leave=True)
    drv.install(1, body_b, keep=keep_b + [t, gl], pre=[rl.gate_load_op(gl, L)], live=True)
    return w, drv, got, t


def test_b_every_round_slot_carries_e_and_the_generation_and_a_switch_is_one_transaction(L):
    w, drv, got, t = _switch_run(L, 64)
    try:
        assert drv.start(0, 10, grant=70)
        g0 = int(drv.gate.gen)
        assert g0 > 0 and drv.gen_rows[g0] == 3 and t.gen != g0 and drv.gen_rows[t.gen] == 2
        e0 = int(drv.gate.epoch)
        t_end = time.monotonic() + 20
        while drv.consumed.value < 14 and time.monotonic() < t_end:
            drv.poll()
            time.sleep(0.0005)
        assert drv.switch(1, rows=2) is not None
        while drv.pending_switch is not None and time.monotonic() < t_end:
            drv.poll()
            time.sleep(0.0005)
        S = drv.comps[0][0]
        end = drv.finish()
        assert end.status == "declined" and end.why == "grant"
        before = [o for o in got if o.round < S]
        after = [o for o in got if o.round >= S]
        assert before and after
        assert {o.gen for o in before} == {g0} and {o.gen for o in after} == {t.gen}          # the slot says which composition issued the round
        assert {o.epoch for o in before} == {e0} and {o.epoch for o in after} == {e0 + 1}     # a switch is one applied transaction: E + 1
        assert [o.rows for o in before] == [3] * len(before) and [o.rows for o in after] == [2] * len(after)
        assert drv.gen_mismatch == 0 and drv.gen_unknown == 0
        assert fdo.snapshot()["counts"].get("slot_gen_mismatch", 0) == 0
    finally:
        w.close()


def test_c_a_slot_generation_that_disagrees_with_the_switch_word_is_a_defect_and_the_slot_wins(L, caplog):
    w, drv, got, t = _switch_run(L, 64)
    try:
        drv.gen_rows[t.gen] = 3        # sabotage: the table claims the successor generation has 3 rows (the program ran 2)
        assert drv.start(0, 10, grant=40)
        t_end = time.monotonic() + 20
        while drv.consumed.value < 13 and time.monotonic() < t_end:
            drv.poll()
            time.sleep(0.0005)
        assert drv.switch(1, rows=2) is not None
        with caplog.at_level(logging.ERROR, logger=rr.logger.name):
            while drv.pending_switch is not None and time.monotonic() < t_end:
                drv.poll()
                time.sleep(0.0005)
            drv.finish()
        assert drv.gen_mismatch > 0 and any("DEFECT slot_gen_mismatch" in r.getMessage() for r in caplog.records)
        assert fdo.snapshot()["counts"].get("slot_gen_mismatch", 0) == drv.gen_mismatch
        after = [o for o in got if o.gen == t.gen]
        assert after and all(o.rows == 3 for o in after)      # the slot's (here: wrong) generation wins over the switch word -- named, never silent
    finally:
        w.close()


def test_c2_a_round_with_no_stamp_is_mapped_by_the_switch_word_as_before_and_counted(L):
    w, drv, got, t = _switch_run(L, 64)
    try:
        drv.gate.slot_stamp = 0                                # the gate stamps nothing (an older gate / a ring without header room)
        drv.stamped = True
        assert drv.start(0, 10, grant=30)
        drv.gate.slot_stamp = 0
        drv.finish()
        assert drv.gen_unknown == len(got) > 0 and all(o.rows == 3 for o in got) and all(o.gen == 0 for o in got)
    finally:
        w.close()


# -- depth against a consumer spike -----------------------------------------------------------------------------------------------------------
def _spike_bp(L, ring):
    """A card of 2 ms rounds, a consumer that stops for 0.1 s once: the engine's back-pressure wait (summed over the run, from the engine's own trace)."""
    w = World(L, ring, gpu_s=0.002)
    got = []
    drv = rr.RunDriver(w.eng, w.ring, rows=2, block=BLOCK, on_round=lambda o: got.append(o), L=L, grant=120)
    body, keep = w.program_body([0, 1])
    drv.install(0, body, keep=keep)
    try:
        assert drv.start(0, 10, grant=120)
        t0 = time.monotonic()
        stalled = False
        end = None
        while end is None and time.monotonic() - t0 < 30:
            if not stalled and drv.consumed.value >= 20:
                stalled = True
                time.sleep(0.1)            # the scheduler thread has lost the GIL for 0.1 s (50 rounds of 2 ms: inside ring 64, past ring 8)
            end = drv.step()
            time.sleep(0.0002)
        assert end is not None and end.why == "grant", end
        bp = 0.0
        for tr in w.eng.trace(10, 400):
            bp += rr.bp_wait_ms(tr)
        return bp
    finally:
        w.close()


def test_d_ring_64_absorbs_a_consumer_spike_of_50_rounds_ring_8_does_not(L):
    bp64, bp8 = _spike_bp(L, 64), _spike_bp(L, 8)
    assert bp8 > 30.0, bp8                  # 8 slots = ~4 rounds ahead of the consumer: the engine waits most of the 0.1 s
    assert bp64 < 5.0, bp64                 # 64 slots hold the spike: the card is not held


# -- the acceptance instruments ----------------------------------------------------------------------------------------------------------------
def test_e_the_decodeown_line_reports_bp_per_minute_the_ring_slack_and_names_a_pause_past_it(caplog):
    fdo.note_ring(64, 2)
    for _ in range(3):
        fdo.note_consume(1, 0.5, 20.0)
    assert fdo.ring_slack_ms(1) == pytest.approx(62 * rr.best_round_ms(1), rel=1e-6)    # 62 rounds x 17.5 ms ~ 1.08 s
    assert fdo.slack_violation() is None
    fdo.note_bp(1, 3.0)
    with caplog.at_level(logging.INFO, logger=fdo.logger.name):
        fdo.reset_for_tests() if False else None
        os.environ["FLLIPER_FORMHP_DECODEOWN_EVERY"] = "1"
        try:
            line = fdo.note_round()
            line = fdo.note_round() or line
        finally:
            os.environ.pop("FLLIPER_FORMHP_DECODEOWN_EVERY", None)
    assert line is not None and "ring=64 lag=2" in line and "ring_slack_ms={bs1:1085}" in line and "bp_ms_per_min=" in line
    fdo.note_consume(1, 0.5, 2000.0)         # a pause of 2 s: past the slack of 1.08 s
    msg = fdo.slack_violation()
    assert msg is not None and "consume_gap_max 2000.0 ms >= ring slack 1085 ms" in msg
    os.environ["FLLIPER_FORMHP_DECODEOWN_EVERY"] = "1"
    try:
        with caplog.at_level(logging.ERROR, logger=fdo.logger.name):
            fdo.note_round()
    finally:
        os.environ.pop("FLLIPER_FORMHP_DECODEOWN_EVERY", None)
    assert any("DEFECT ring_slack" in r.getMessage() for r in caplog.records)


def test_f_the_fe_verdict_names_a_back_pressure_above_the_target():
    class F:
        counters = {"bp_ms": 500.0}

    v, why, _extra = fdo._verdict(F(), 60.0)        # 500 ms in a 60 s window = 500 ms/min
    assert v == "IMPL_GAP" and "back-pressure 500 ms/min" in why

    class G:
        counters = {"bp_ms": 5.0}

    assert fdo._verdict(G(), 60.0)[0] == "OK"
