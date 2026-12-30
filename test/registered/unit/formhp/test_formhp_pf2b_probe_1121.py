# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (5): the switch-over probe of the buffer-swap executor -- one burst per 3080 into its free buffer rows, once per boot.

What a layer-bound PF2b episode pays to place its experts and to put the rows back was never measured: the heat exchange only shows a few dozen loads
per second, paced by the decode's boundaries. The probe sends ONE burst through the same lane into rows nobody routes to and names GiB/s. Pinned on
the executor's own integration rig (real driver, real executor, real lane board; its invariants name every landing on a live home row): the probe
touches free rows only, runs with nothing else in flight, holds the exchange for its duration and gives it back.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging

import numpy as np
import pytest

import test_formhp_bufswap_integration_1120 as IT
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

BX, Rig, H = IT.BX, IT.Rig, IT.H


@pytest.fixture(autouse=True)
def _reset():
    IT.ke.set_boot_tokens(None)
    IT.ke.install(None)
    for k in list(BX.STATS):
        BX.STATS[k] = 0.0 if isinstance(BX.STATS[k], float) else (0 if isinstance(BX.STATS[k], int) else BX.STATS[k])
    yield
    IT.ke.install(None)


def _rig(monkeypatch, rows=12):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    for ld in rig.peers.values():                              # the cards' loaders know the raw landing (formhp_bufswap_peer does on the device)
        ld.rings[LN.RING_MARLIN_RAW] = ld.rings[LN.RING_MARLIN]
    rig.settle()
    rig.bx.probe_rows = rows
    rig.bx.probe_block_s = 0.0                                 # pumped at the boundaries (the rig's cards answer there); the tight loop has its own test
    return rig


def _lines(caplog, what="SWITCH-PROBE cold card="):
    return [r.getMessage() for r in caplog.records if what in r.getMessage()]


def test_one_burst_into_free_rows_only_then_the_exchange_goes_on(monkeypatch, caplog):
    rig = _rig(monkeypatch)
    tables0 = (np.asarray(rig.w.mirror.tier_of).copy(), np.asarray(rig.w.mirror.slot_of).copy())
    rig.bx.probe_after_s = 0.0
    held = []
    with caplog.at_level(logging.INFO):
        for _ in range(200):
            rig.run(1)
            held.append(rig.bx.__dict__.get("pf2b_hold"))
            if rig.bx._probe_done:
                break
    assert rig.bx._probe_done and rig.bx._probe is None and rig.bx.pf2b_hold is None
    assert "switch probe" in held, "the executor was not held while the probe ran"
    assert rig.violations == [], rig.violations                # no landing on a live home row, none beyond a card's rows
    assert np.array_equal(tables0[0], rig.w.mirror.tier_of) and np.array_equal(tables0[1], rig.w.mirror.slot_of), "a probe changes no table"
    lines = _lines(caplog)
    assert len(lines) == 1 and "card=tier1 " in lines[0] and "rows=12 done=12 failed=0 open=0 waiting=0" in lines[0], lines
    warm = _lines(caplog, "SWITCH-PROBE warm card=")           # the same records again, now out of the ring
    assert len(warm) == 1 and "card=tier1 " in warm[0] and "rows=12 done=12 failed=0 open=0 waiting=0" in warm[0], warm
    assert "DEADLINE" not in lines[0] and BX.STATS.get("pf2b_probe_done") == 1 and BX.STATS.get("pf2b_probe_cards") == 1
    assert any("SWITCH-PROBE ON (Soll)" in r.getMessage() for r in caplog.records)
    # ... and the heat exchange is what it was: a heat shift still reaches its order
    rig.heat[:, 7] = 20.0
    rig.settle()
    want = IT._by_heat_target(rig)
    assert IT._on_host(rig) == {k for k, t in want.items() if t == H}
    n = len(_lines(caplog))
    rig.run(20)
    assert len(_lines(caplog)) == n and BX.STATS.get("pf2b_probe_done") == 1, "the probe ran a second time"
    rig.finish()


def test_the_probe_waits_for_an_idle_boundary_never_inside_a_prefill_chain_or_beside_a_flight(monkeypatch):
    rig = _rig(monkeypatch)
    rig.chain_open = True
    rig.bx.probe_after_s = 0.0
    rig.run(10)
    assert rig.bx._probe is None and not rig.bx._probe_done, "started inside a prefill chain"
    rig.chain_open = False
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    saw_flight_and_probe = False
    for _ in range(300):
        rig.run(1)
        if rig.bx._probe is not None and rig.bx.flights:
            saw_flight_and_probe = True
        if rig.bx._probe_done:
            break
    assert rig.bx._probe_done and not saw_flight_and_probe, "the probe ran beside a group in flight"
    assert rig.violations == [], rig.violations
    rig.settle()
    rig.finish()


def test_zero_rows_is_no_probe_and_the_default_waits_minutes_after_the_boot(monkeypatch):
    rig = _rig(monkeypatch, rows=0)
    rig.bx.probe_after_s = 0.0
    rig.run(30)
    assert rig.bx._probe is None and not rig.bx._probe_done
    rig2 = Rig(monkeypatch, plan_thread=False, xchg=True)
    assert rig2.bx.probe_rows == 480 and rig2.bx.probe_after_s == 420.0 and rig2.bx.probe_window == 256        # the defaults (ON)
    assert rig2.bx.probe_block_s == 5.0
    rig2.settle()
    assert rig2.bx._probe is None and not rig2.bx._probe_done, "the probe started before its time"
    rig.finish()
    rig2.finish()


def test_a_card_that_does_not_answer_ends_the_probe_by_its_deadline_and_the_exchange_goes_on(monkeypatch, caplog):
    rig = _rig(monkeypatch)
    rig.bx.probe_after_s = 0.0
    rig.bx.probe_deadline_s = 0.0
    rig.peers_on = False                                       # the cards' loaders stand still
    with caplog.at_level(logging.INFO):
        for _ in range(50):
            rig.run(1)
            if rig.bx._probe_done:
                break
    assert rig.bx._probe_done and rig.bx.pf2b_hold is None
    lines = _lines(caplog)
    assert len(lines) == 1 and "DEADLINE" in lines[0] and "done=0" in lines[0]
    assert _lines(caplog, "SWITCH-PROBE warm card=") == [], "no second burst behind a card that did not answer the first"
    rig.peers_on = True
    rig.settle()
    assert rig.violations == [], rig.violations
    rig.finish()


def test_the_tight_loop_runs_both_bursts_inside_one_boundary_as_an_episodes_placement_would(monkeypatch, caplog):
    """Default: the probe pumps on the scheduler thread (at most 5 s per burst) -- what an episode's placement does. On the rig the stand-in cards answer
    through the loop's test hook; the whole probe is over when the boundary that started it returns."""
    rig = _rig(monkeypatch)
    rig.bx.probe_block_s = 2.0
    rig.bx._probe_step = rig.pump
    rig.bx.probe_after_s = 0.0
    with caplog.at_level(logging.INFO):
        n = 0
        while not rig.bx._probe_done and n < 50:
            before = rig.bx._probe is None
            rig.run(1)
            n += 1
            if before and rig.bx._probe_done:
                break
    assert rig.bx._probe_done and rig.bx.pf2b_hold is None
    assert len(_lines(caplog)) == 1 and len(_lines(caplog, "SWITCH-PROBE warm card=")) == 1
    assert "done=12 failed=0" in _lines(caplog)[0] and "done=12 failed=0" in _lines(caplog, "SWITCH-PROBE warm card=")[0]
    assert rig.violations == [], rig.violations
    rig.settle()
    rig.finish()


class _Lanes:
    """The direct BAR1 lanes as the probe uses them: ``write_cross`` records its items and reports a device time through ``rec``."""

    def __init__(self, take=True):
        self.calls, self.take = [], take

    def write_cross(self, seat, job, items, blocks, rec=None):
        if not self.take:
            return None
        self.calls.append((int(seat), [tuple(int(x) for x in it) for it in items]))
        if rec is not None:
            rec(len(items) * 1000, 1e-4, {})
        return len(items) * 1000


def _run_probe(rig, caplog):
    rig.bx.probe_after_s = 0.0
    with caplog.at_level(logging.INFO):
        for _ in range(200):
            rig.run(1)
            if rig.bx._probe_done:
                break
    assert rig.bx._probe_done


def test_the_third_burst_goes_card_to_card_from_the_5090s_own_rows_into_free_rows_only(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    rig = _rig(monkeypatch, rows=7)
    lanes = _Lanes()
    monkeypatch.setitem(SB._ING, "lanes", lanes)
    monkeypatch.setitem(SB._ING, "host_blocks", {l: object() for l in range(rig.L)})
    T, SL = np.asarray(rig.w.mirror.tier_of).copy(), np.asarray(rig.w.mirror.slot_of).copy()
    _run_probe(rig, caplog)
    lines = _lines(caplog, "SWITCH-PROBE p2p card=")
    assert len(lines) == 1 and "card=tier1 seat=0 rows=7 " in lines[0] and "dev_gib_s=" in lines[0], lines
    assert lanes.calls and all(seat == 0 for seat, _its in lanes.calls) and sum(len(its) for _s, its in lanes.calls) == 7
    for _seat, items in lanes.calls:
        assert len({(dl, dr) for _sl, _e, _ss, dl, dr in items}) == len(items), "a destination named twice in one job"
        for sl, e, ss, dl, dr in items:
            assert sl == (dl + 1) % rig.L, "not a cross write (the next layer's expert)"
            assert int(T[sl, e]) == H and int(SL[sl, e]) == ss, f"({sl}, {e}) slot {ss} is not the 5090's row of that expert"
            assert not ((T[dl] == IT.P1) & (SL[dl] == dr)).any(), f"row {dr} of layer {dl} on the 3080 is a live home"
    assert np.array_equal(T, rig.w.mirror.tier_of) and np.array_equal(SL, rig.w.mirror.slot_of)
    rig.settle()
    rig.finish()


def test_without_direct_lanes_the_third_burst_is_named_not_measured(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    rig = _rig(monkeypatch, rows=6)
    monkeypatch.setitem(SB._ING, "lanes", None)
    _run_probe(rig, caplog)
    assert _lines(caplog, "SWITCH-PROBE p2p card=") == []
    assert any("SWITCH-PROBE p2p not measured: no direct BAR1 lanes" in r.getMessage() for r in caplog.records)
    assert len(_lines(caplog)) == 1 and len(_lines(caplog, "SWITCH-PROBE warm card=")) == 1          # the two ring bursts are measured all the same
    rig.finish()


def test_a_lane_that_does_not_take_the_cross_write_ends_the_third_burst_by_name(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    rig = _rig(monkeypatch, rows=6)
    monkeypatch.setitem(SB._ING, "lanes", _Lanes(take=False))
    monkeypatch.setitem(SB._ING, "host_blocks", {l: object() for l in range(rig.L)})
    _run_probe(rig, caplog)
    assert any("SWITCH-PROBE p2p card=tier1 seat=0 not taken by the moves path after 0 row(s)" in r.getMessage() for r in caplog.records)
    assert rig.bx.pf2b_hold is None
    rig.finish()
