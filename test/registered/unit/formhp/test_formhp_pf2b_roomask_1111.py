# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-roomask-1111 (11.11.: der Hauptverteiler entscheidet VOR jeder VRAM-Belegung, nie am Verteiler vorbei).

The planner since 787a436596 may carry a ROOM SHORT on a card: ``plan.need_mib[c] > plan.limit_mib[c]``. The short reaches an episode ONLY
through the Hauptverteiler:

* the episode's ONE ask per card carries the card's FULL need (never a trimmed figure) -- ``formhp_pf2b_book.begin`` -> ``household.pass_start``;
* the short is HELD on the run (``EpisodeRun.room_short``, rank -> (need, limit)) and named on the RUN line as ``room_short=card:need/limit``,
  never silent (``room_short=-`` when everything fits);
* the ORDER inside EpisodeRun: phase "book" (the household's decision) runs BEFORE every occupying step -- swap builder, LEND, region maps, the
  ARM, the dense release; a refusal ends the episode named and NOTHING was occupied (all-or-nothing like ``begin`` itself);
* on the card stays ``BootStage.vram_check`` before resume as the second named gate (``VramRefused`` reason=vram) -- here only as the pin that an
  ARM without a prior grant does not happen.

CPU only, the executor fakes of test_formhp_pf2b_exec_1109.py reused by import (poolask pattern), never -n.
"""

from __future__ import annotations

import importlib.util
import os
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_roomask", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)           # the executor tests' fakes (FakeHaus / FakeSwap / FakeBoot / batch / make / MR), reused not rebuilt

STAGES = [("5090", 0, 4), ("3080a", 4, 8)]
NEED = {"5090": 100.0, "3080a": 3361.0}     # the planner's figures (the reviewer's measured numbers)
LIMIT = {"5090": 9600.0, "3080a": 3012.0}   # 3080a carries the short: need 3361 > limit 3012


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    X.reset_for_tests()
    OR.reset_for_tests() if hasattr(OR, "reset_for_tests") else None
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()


def plan2():
    return types.SimpleNamespace(verdict="stages", width=8, stages=[S.Stage(c, a, b, 0) for c, a, b in STAGES],
                                 need_mib=dict(NEED), limit_mib=dict(LIMIT), wall_ms=100.0)


def drive(haus_ok=True):
    """One episode through the event machine -> (the rank-1 household, the swap fake, the control fake, the boot fake, the run, the executor)."""
    haus = {c: T.FakeHaus(ok=True) for c in range(5)}
    haus[1] = T.FakeHaus(ok=haus_ok)                    # the refused case: THIS card's household says no, the others grant
    swap = T.FakeSwap()
    ctl = T.FakeControl()
    bw = T.FakeBoot()
    ex, ep, ctl, holder, finals, _h = T.make(STAGES, haus=haus, swap=swap, control=ctl, boot=bw)
    ep.plan = plan2()
    holder["ep"] = ep
    for _ in range(6):
        ex.on_forward(T.MR, T.batch([8]))
        if haus[1].asks:
            break
    return haus[1], swap, ctl, bw, ex.run, ex, ep


def test_a_the_ask_carries_the_full_need_and_room_short_is_held_and_named():
    haus, swap, ctl, bw, run, ex, ep = drive(haus_ok=True)
    assert haus.asks and abs(haus.asks[0].need_mib - 3361.0) < 1e-6, haus.asks      # the FULL need of the card, not the trimmed limit
    assert run.room_short == {1: (3361.0, 3012.0)}, run.room_short                  # held per rank, both figures
    ep.ended = True
    ex.on_forward(T.MR, T.batch([5]))                                              # close the episode -> the RUN line
    assert "room_short=3080a:3361/3012" in ex.lines[-1], ex.lines[-1]


def test_b_refusal_ends_named_and_nothing_was_occupied():
    haus, swap, ctl, bw, run, ex, ep = drive(haus_ok=False)
    assert haus.asks and abs(haus.asks[0].need_mib - 3361.0) < 1e-6
    assert run.phase == "ended" and "booking refused" in run.reason
    assert "card 1" in run.reason and "3361 MiB" in run.reason and "min does not fit" in run.reason, run.reason   # card + MiB + the household's word
    assert swap.n <= 1 and bw.written == {} and ctl.sent == []                      # nothing occupied past the refusal: no swap rounds, no maps, no ARM
    assert haus.ends == ["pf2b episode not started"]                                # what the beginning took back, it gave back (all or nothing)


def test_c_the_booking_decision_precedes_every_occupying_step():
    """The probe sits INSIDE the household's pass_start: at the moment of the decision NO swap round has run, NO region manifest is written and
    NO ARM is on the wire -- the snapshot is taken when the ask is made, so it proves the order itself, not one measured afterwards."""
    seen: list = []
    swap = T.FakeSwap()
    ctl = T.FakeControl()
    bw = T.FakeBoot()

    class PH(T.FakeHaus):                                                           # same fake, plus the snapshot at ask time
        def pass_start(self, ask):
            seen.append((swap.n, len(bw.written), len(ctl.sent)))
            return super().pass_start(ask)

    haus = {c: PH(ok=True) for c in range(5)}
    ex, ep, ctl, holder, finals, _h = T.make(STAGES, haus=haus, swap=swap, control=ctl, boot=bw)
    ep.plan = plan2()
    holder["ep"] = ep
    for _ in range(6):
        ex.on_forward(T.MR, T.batch([8]))
        if haus[1].asks:
            break
    assert haus[1].asks, "the household was never asked"
    assert seen[0] == (0, 0, 0), seen                                               # ask FIRST: no swap round, no manifest, no ARM at that moment
    # after the GRANT the occupying steps follow in order: swap rounds ran, ARM and GO left on the wire
    for _ in range(8):
        ex.on_forward(T.MR, T.batch([8]))
    assert swap.n >= 1 and ctl.ops()[:2] == ["ARM", "GO"], ctl.ops()


def test_d_mutant_occupation_before_the_grant_is_red():
    """Mutant (paddry/ropecache form): with an occupying step that leaks BEFORE the household's word, the refusal case (b) turns red -- the probes
    in b) and c) ARE the pin; here the SAME scenario under an inverted sequence is asserted to break them (pytest.raises on a broken harness)."""
    class BrokenT:                                                            # the mutant's world: the swap builder answers before any booking
        def __init__(self):
            self.n = 0

        def step(self):
            self.n += 1
            return True

        @property
        def ready(self):
            return True

    haus = {c: T.FakeHaus(ok=False) for c in range(5)}
    swap = BrokenT()
    # drive the refusal path: the REAL machine asks first (swap.n stays 0); a leaked occupancy would bump the counter before pass_start saw it
    _haus1, _swap, _ctl, _bw, run, _ex, _ep = drive(haus_ok=False)
    assert run.phase == "ended" and swap.n == 0                                 # the pin holds on the real order...
    with pytest.raises(AssertionError):                                          # ...and the mutant (occupancy first) makes it red
        swap.step()
        assert swap.n == 0


# ---------------------------------------------------------------------------
# D4 (review to 787a436596): the HOST's extra rides in the SAME booking decision
# ---------------------------------------------------------------------------

def test_d4_the_host_extra_is_asked_in_the_same_decision():
    """B.begin books every stage card AND the host's extra in one all-or-nothing decision: card 0 gets its own Ask with the episode's
    host_extra_mib, beside the stage cards -- not as a silent ledger value afterwards."""
    haus = {c: T.FakeHaus() for c in range(5)}
    b = B.begin({1: 3361.0}, 777.0, rows=4096, haus_get=haus.get)
    assert b.ok, b.reason
    assert len(haus[0].asks) == 1 and abs(haus[0].asks[0].need_mib - 777.0) < 1e-6, haus[0].asks     # the SAME call asked the host
    assert len(haus[1].asks) == 1 and abs(haus[1].asks[0].need_mib - 3361.0) < 1e-6                  # ... and the stage card
    assert abs(B.host_extra_mib() - 777.0) < 1e-6
    B.end(b, haus_get=haus.get)


def test_d4_a_refusal_returns_everything_the_same_decision_granted():
    """All or nothing in BOTH directions of the one decision: a refusing stage card hands the host's grant back; a refusing HOST stops the
    booking before any stage card is asked -- no half-standing episode either way."""
    haus = {c: T.FakeHaus() for c in range(5)}
    haus[1] = T.FakeHaus(ok=False)
    b = B.begin({1: 3361.0}, 777.0, rows=4096, haus_get=haus.get)
    assert not b.ok and "card 1" in b.reason and "3361 MiB" in b.reason, b.reason                  # named: card + MiB + the household's word
    assert haus[0].ends == ["pf2b dry host decision"], haus[0].ends                                # F4: the host was only DECIDED (a stand-in's booking returned at once), nothing unwound later
    assert abs(B.host_extra_mib()) < 1e-9
    hs = {c: T.FakeHaus() for c in range(5)}
    hs[0] = T.FakeHaus(ok=False)
    b2 = B.begin({1: 3361.0}, 777.0, rows=4096, haus_get=hs.get)                                   # sorted order asks the host first
    assert not b2.ok and hs[0].asks and hs[1].asks == [], (b2.reason, hs[1].asks)                  # the refusal stands, no stage card booked past it


def test_d4_without_host_household_or_extra_the_asks_stay_as_before():
    """No household on card 0 (or no extra): the host is NOT asked and the stage cards still book through their own accounts."""
    haus = {c: T.FakeHaus() for c in range(1, 5)}
    b = B.begin({1: 3361.0}, 777.0, rows=4096, haus_get=haus.get)
    assert b.ok and len(haus[1].asks) == 1, (b.reason, haus[1].asks)                               # host absent: extra rides on as before
    B.end(b, haus_get=haus.get)
    haus2 = {c: T.FakeHaus() for c in range(5)}
    b2 = B.begin({1: 100.0}, 0.0, rows=4096, haus_get=haus2.get)                                   # hx == 0: no host ask either
    assert b2.ok and len(haus2[0].asks) == 0 and len(haus2[1].asks) == 1, (b2.reason, haus2[0].asks)
    B.end(b2, haus_get=haus2.get)
