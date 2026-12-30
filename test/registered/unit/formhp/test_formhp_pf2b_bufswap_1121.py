# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-bufswap-1121: the buffer-swap executor stands clear of a PF2b place swap.

The place swap plans its moves from the routing tables (a 3080's free slots become the stage's dense tail, free 5090 rows take the displaced experts). A load of
the executor in flight writes into a row those tables still call free; its later switch would route an expert to a row the swap overwrote. The PF2b modules
(13.-16.11.) predate the executor (19.11.) and never asked it. Pinned here on the executor's own integration rig (real driver, real executor, CPU only):
under the hold nothing is launched, the open groups leave, the build's question turns clear, the release resumes the exchange, and a hold nobody released is
named and dropped.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import numpy as np
import pytest

import test_formhp_bufswap_integration_1120 as IT
from flliper.srt import formhp_pf2b_swapbuild as SB

BX, Rig, H = IT.BX, IT.Rig, IT.H



@pytest.fixture(autouse=True)
def _reset():
    """The integration rig's own reset (its fixture is autouse in ITS module only)."""
    IT.ke.set_boot_tokens(None)
    IT.ke.install(None)
    for k in list(BX.STATS):
        BX.STATS[k] = 0.0 if isinstance(BX.STATS[k], float) else (0 if isinstance(BX.STATS[k], int) else BX.STATS[k])
    SB._BUFSWAP_SAID["n"] = 0
    for k in list(SB.DRAIN_STATS):
        SB.DRAIN_STATS[k] = 0
    os.environ[SB.BUFSWAP_DRAIN_MS_ENV] = "3"       # (296) the rig's loads end at its own boundaries, never while a test thread sleeps: a short wait
    yield
    os.environ.pop(SB.BUFSWAP_DRAIN_MS_ENV, None)
    IT.ke.install(None)


def _launched() -> float:
    return BX.STATS.get("xchg_launched", 0) + BX.STATS.get("loads_host", 0) + BX.STATS.get("loads_peer", 0)


def _rig_with_groups_in_flight(monkeypatch):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    for _ in range(40):
        rig.run(1)
        if rig.bx.flights:
            break
    assert rig.bx.flights, "the rig produced no group in flight"
    return rig


def test_under_the_hold_nothing_is_launched_the_open_groups_leave_and_the_release_resumes(monkeypatch):
    rig = _rig_with_groups_in_flight(monkeypatch)
    note = SB.bufswap_hold(rig.d)
    assert note is not None and "in flight" in note and rig.bx.pf2b_hold is not None
    n0, tables0 = _launched(), np.asarray(rig.w.mirror.tier_of).copy()
    for _ in range(60):
        rig.run(1)
        if rig.bx.idle_for_pf2b():
            break
    assert rig.bx.idle_for_pf2b(), "the open groups did not leave under the hold"
    assert SB.bufswap_hold(rig.d) is None                      # the build's next ask: clear
    assert _launched() == n0, "a load was launched under the hold"
    assert BX.STATS.get("pf2b_dropped_groups", 0) >= 1 and not rig.bx.reserved()
    assert (np.asarray(rig.w.mirror.tier_of) == tables0).all(), "a dropped group must not change the tables"
    rig.run(10)
    assert _launched() == n0, "still held: nothing is launched"
    monkeypatch.setitem(SB._ING, "driver", rig.d)
    SB.bufswap_release("episode end")
    assert rig.bx.pf2b_hold is None and BX.STATS.get("pf2b_hold_released", 0) == 1
    rig.settle()
    want = IT._by_heat_target(rig)
    assert IT._on_host(rig) == {k for k, t in want.items() if t == H}, "the exchange did not resume after the release"
    rig.finish()


def test_mutant_a_hold_that_keeps_launching_is_caught(monkeypatch):
    """MUTANT: ``_tick`` ignores the hold. The executor keeps launching and the build's question never turns clear on a moving heat order."""
    rig = _rig_with_groups_in_flight(monkeypatch)
    real = BX.BufSwapHost._tick

    def mutant(self):
        hold, self.__dict__["pf2b_hold"] = self.__dict__.get("pf2b_hold"), None
        try:
            real(self)
        finally:
            self.__dict__["pf2b_hold"] = hold

    monkeypatch.setattr(BX.BufSwapHost, "_tick", mutant)
    assert SB.bufswap_hold(rig.d) is not None
    n0 = _launched()
    rig.heat[:, 9] = 30.0                                     # the heat keeps moving: an executor that is not held keeps launching
    rig.run(12)
    assert _launched() > n0, "the mutant must be seen launching (else this test proves nothing)"
    monkeypatch.setattr(BX.BufSwapHost, "_tick", real)
    rig.bx.hold_for_pf2b(False)
    rig.settle()
    rig.finish()


def test_no_executor_or_the_switch_off_is_no_wait(monkeypatch):
    assert SB.bufswap_hold(None) is None and SB.bufswap_hold(SimpleNamespace()) is None
    rig = _rig_with_groups_in_flight(monkeypatch)
    monkeypatch.setenv(SB.BUFSWAP_CLEAR_ENV, "0")
    assert SB.bufswap_hold(rig.d) is None and rig.bx.__dict__.get("pf2b_hold") is None
    rig.settle()
    rig.finish()


def test_a_hold_left_standing_with_no_swap_attached_is_released_and_named(monkeypatch, caplog):
    rig = Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    monkeypatch.setattr(BX.BufSwapHost, "PF2B_HOLD_MAX_TICKS", 5)
    rig.bx.hold_for_pf2b(True, "an episode that never ended")
    with caplog.at_level("WARNING"):
        rig.run(12)
    assert rig.bx.pf2b_hold is None and BX.STATS.get("pf2b_hold_defect", 0) == 1
    assert any("PF2B-HOLD DEFECT" in r.getMessage() for r in caplog.records)
    rig.finish()


def test_the_build_raises_rows_pending_while_groups_are_in_flight(monkeypatch):
    """``build`` asks before it reads a table: RowsPending (the executor's own wait class -- asked again at the next forward, never a refusal)."""
    rig = _rig_with_groups_in_flight(monkeypatch)
    monkeypatch.setitem(SB._ING, "driver", rig.d)
    plan = SimpleNamespace(stages=[SimpleNamespace(card="3080a", l0=0, l1=1)])
    monkeypatch.setattr(SB, "_need", lambda name: 3 if name == "tp_world" else (_ for _ in ()).throw(AssertionError(f"build read '{name}' before the executor was clear")))
    with pytest.raises(SB.RowsPending) as ei:
        SB.build(plan, None, None)
    assert "buffer-swap executor" in str(ei.value)
    rig.bx.hold_for_pf2b(False)
    rig.settle()
    rig.finish()


# ------------------------------------------------------------------------------------------------- formhp-pf2b-bufdrain-1127 (296)
class _FakeBx:
    """The executor's face toward the build: flights that end after ``polls`` collects, nothing published."""

    def __init__(self, n=2, polls=3):
        self.flights = [object() for _ in range(n)]
        self.switched, self.polls, self.collects, self.pf2b_hold, self._xchg_sig = [], polls, 0, None, "sig"

    def hold_for_pf2b(self, on, why=""):
        self.pf2b_hold = (why or "pf2b") if on else None

    def idle_for_pf2b(self):
        return not self.flights and not self.switched

    def collect(self):
        self.collects += 1
        return list(self.flights) if self.collects >= self.polls else []


def test_296_the_build_waits_a_moment_for_the_loads_in_flight_instead_of_a_whole_forward(monkeypatch, caplog):
    """Z1D73: "BUFSWAP-WAIT the buffer-swap executor still has 1 group(s) in flight and 0 published ... asked again at the next
    forward", "PREP phases ms: ... swap 1788" (others: 150-230) -- a bridging pass of 1.3-1.9 s given away for a load that ends in ms."""
    import logging

    monkeypatch.setenv(SB.BUFSWAP_DRAIN_MS_ENV, "500")
    monkeypatch.delenv(SB.BUFSWAP_DRAIN_ENV, raising=False)
    bx = _FakeBx(n=2, polls=3)
    with caplog.at_level(logging.INFO):
        assert SB.bufswap_hold(SimpleNamespace(_bufswap=bx)) is None, "clear in THIS forward"
    assert bx.pf2b_hold is not None and bx.flights == [] and bx._xchg_sig is None and bx.collects == 3
    assert SB.DRAIN_STATS["cleared"] == 1 and SB.DRAIN_STATS["dropped"] == 2 and BX.STATS.get("pf2b_dropped_groups", 0) == 2
    assert "BUFSWAP-DRAIN #1: 2 group(s) in flight at the build -- clear, the build goes on in this forward" in caplog.text
    # a load that does not end within the bound: the wait of before (asked again at the next forward), named
    monkeypatch.setenv(SB.BUFSWAP_DRAIN_MS_ENV, "5")
    bx2 = _FakeBx(n=1, polls=10 ** 9)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        note = SB.bufswap_hold(SimpleNamespace(_bufswap=bx2))
    assert note is not None and "1 group(s) in flight" in note and len(bx2.flights) == 1 and SB.DRAIN_STATS["left"] == 1
    assert "1 still in flight / 0 published: asked again at the next forward" in caplog.text
    # a published switch is not waited for here (it commits at the cascade's boundary), and the switch off = no wait at all
    bx3 = _FakeBx(n=1, polls=1)
    bx3.switched = [object()]
    assert SB.bufswap_hold(SimpleNamespace(_bufswap=bx3)) is not None and bx3.collects == 0
    monkeypatch.setenv(SB.BUFSWAP_DRAIN_ENV, "0")
    bx4 = _FakeBx(n=1, polls=1)
    assert SB.bufswap_hold(SimpleNamespace(_bufswap=bx4)) is not None and bx4.collects == 0 and len(bx4.flights) == 1


def test_296_the_real_executors_groups_are_dropped_as_its_own_boundary_drops_them(monkeypatch):
    """Against the integration rig: the drain uses the executor's own collect -- a group whose loads have ended leaves, the tables do not change."""
    rig = _rig_with_groups_in_flight(monkeypatch)
    tables0 = np.asarray(rig.w.mirror.tier_of).copy()
    note = SB.bufswap_hold(rig.d)                       # the rig's loads end at ITS boundaries: within 3 ms nothing ends -> the wait of before
    if note is not None:
        for _ in range(60):
            rig.run(1)
            if rig.bx.idle_for_pf2b():
                break
        note = SB.bufswap_hold(rig.d)
    assert note is None and rig.bx.idle_for_pf2b() and not rig.bx.reserved()
    assert (np.asarray(rig.w.mirror.tier_of) == tables0).all(), "a dropped group must not change the tables"
    rig.bx.hold_for_pf2b(False)
    rig.settle()
    rig.finish()
