"""formhp-bs32-hf7d5-1112: the boot at 16 and 32 decode seats on the hf7d5 line (CPU only, plain pytest, never -n).

What the boot can die of at more than 8 seats, pinned for the seat counts the next images start with (NF_FORMB_SEATS=16 then 32):
  * the warm hold at the cap: every pair of the cap is held and mapped when the arena can pay it (7 pairs at 16 seats, 15 at 32), the arena that can pay only k pairs gets a PARTIAL
    hold of exactly k pairs, and a card whose free before the hold misses the hard line maps NOTHING (the hold is given back) -- never a pair mapped under the line;
  * the graph capture at 16 and 32 seats with the REAL ladder (formhp_rows.seat_ladder): per rung only the pairs the rung's rows index (with the production zero buffers: none),
    a budget of ONE pair is enough, nothing stays mapped, the open ledger scope never exceeds one pair; the control (the old whole-runner window) dies on the same budget;
  * the ladder and the profile follow the seat count (11 rungs at 16, 15 at 32), never a dense 1..N.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_seathold_1110 as SH  # noqa: E402
import test_formhp_seats_dyn_1109 as D  # noqa: E402
from flliper.srt import formhp_capture_rung as CR  # noqa: E402
from flliper.srt import formhp_rows as ROWS  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1 << 20
PAIR = SH.PAIR                       # 704 MiB of seats per pair in the hold's book
SEAT_CASES = [(16, 7, 11), (32, 15, 15)]     # (seats, hot pairs of the cap, rungs of seat_ladder)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    SH.FS._WARM.update(pending=False, over=False, peak=0)
    yield
    SH.FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)
    H.reset_for_tests()


def _rt_warm_cap(cap, *, free_mib, max_hold=None, refuse=False):
    """``test_formhp_seathold_1110._rt_warm`` at ``cap`` seats instead of 8."""
    zp = D._zp(cap=cap)
    log = []
    a = D._alloc(size=cap * 5, hot=zp.a_cap)
    ex_thread = D.SyncExecutor()
    ops = D.FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k)))
    boss = D.FakeBoss()
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: PAIR}, boss=boss, fence=lambda: D.Fence(log))
    fex = SH.FakeEx(log, refuse=refuse, free_mib=free_mib, max_hold=max_hold)
    rt.hold_ex = fex
    rt.driver_free = lambda: fex.free_now()
    FS.install(rt)
    FS._WARM["pending"] = True
    rt.engage(0)
    rt.tick(0)
    return rt, a, log, fex, boss


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the geometry the next images start with
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_1_the_geometry_of_16_and_32_seats(seats, pairs, rungs):
    zp = D._zp(cap=seats)
    assert zp.cap_seats == seats and zp.pairs == pairs
    lad = ROWS.seat_ladder(seats)
    assert len(lad) == rungs and lad[-1] == seats and list(lad[:8]) == list(range(1, 9)), "1..8 dense, then steps -- never a dense 1..N"
    assert zp.seats_for_pairs(pairs) >= seats


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the warm hold at the cap
# ---------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_2_the_hold_at_the_cap_holds_and_maps_every_pair_when_the_arena_pays_it(seats, pairs, rungs):
    rt, a, log, fex, boss = _rt_warm_cap(seats, free_mib=30000.0)
    assert rt.granted == seats == rt.zp.cap_seats
    assert fex.calls[0] == int(PAIR * pairs * MIB) and fex.seat_hold == fex.calls[0]
    maps = [e for e in log if e[0] == "map"]
    assert maps, "the pairs were mapped"
    ask = boss.asks[-1]
    assert ask.hold is True and ask.n_want == seats and ask.mib == {0: PAIR * pairs}
    assert rt._hold_partial_n == 0


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
@pytest.mark.parametrize("pay", [1, 3])
def test_3_an_arena_that_can_pay_only_k_pairs_gets_a_partial_hold_of_exactly_k(seats, pairs, rungs, pay, caplog):
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm_cap(seats, free_mib=30000.0, max_hold=int(PAIR * pay * MIB))
    zp = rt.zp
    assert fex.calls[0] == int(PAIR * pairs * MIB), "the cap's place was asked first"
    assert fex.seat_hold == int(PAIR * pay * MIB), "then fewer pairs one at a time down to what the arena pays"
    assert rt.granted == zp.seats_for_pairs(pay) < seats and rt._hold_partial_n == 1
    assert boss.asks[-1].mib == {0: PAIR * pay}
    assert any(f"HOLD warmup PARTIAL: {pay} of {pairs} pair(s)" in r.getMessage() for r in caplog.records)
    assert sum(1 for e in log if e[0] == "map") >= pay, "the pairs that fit were mapped"


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_4_a_card_whose_free_before_the_hold_misses_the_hard_line_maps_nothing(seats, pairs, rungs, caplog):
    """The arena hands its place to the card, the seats take it back: the line is judged on what the card had BEFORE -- below the hard line no pair is mapped, the hold is given back."""
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        rt, a, log, fex, boss = _rt_warm_cap(seats, free_mib=PAIR * (pairs - 1) + H.NEAR_OOM_MIB)
    assert not [e for e in log if e[0] == "map"] and not boss.asks
    assert fex.seat_hold == 0 and fex.calls[-1] == 0
    assert rt.granted == D._zp(cap=seats).seats_for_pairs(0)
    assert any("NOT held" in r.getMessage() and "hard floor" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_5_mutant_a_hold_that_ignores_the_line_is_caught(monkeypatch, seats, pairs, rungs):
    """MUTANT (Warmlauf mappt alles): the hold maps although the card is below the line. Test 4's body is red against it."""
    real = FS.SeatRuntime._phys_line_mib
    monkeypatch.setattr(FS.SeatRuntime, "_phys_line_mib", lambda self: -1.0e9)
    rt, a, log, fex, boss = _rt_warm_cap(seats, free_mib=PAIR * (pairs - 1) + H.NEAR_OOM_MIB)
    assert [e for e in log if e[0] == "map"], "the mutant maps under the line (so test 4 would be red)"
    monkeypatch.setattr(FS.SeatRuntime, "_phys_line_mib", real)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the graph capture with the real ladder
# ---------------------------------------------------------------------------------------------------------------------------------------------
class World:
    def __init__(self, pairs, budget_pairs):
        self.budget = budget_pairs
        step = 2
        self.state = {"floor": 3, "zones": {
            "hot": {"first": 4, "ids": pairs * step, "pairs": [None] * pairs, "mapped": [False] * pairs, "kind": "dev"},
            "track": {"first": 1000, "ids": pairs * 8, "pairs": [None] * pairs, "mapped": [False] * pairs, "kind": "host"}}}
        self.peak = 0
        self.scopes = []

    def hot_mapped(self):
        return sum(self.state["zones"]["hot"]["mapped"])

    def zone_map(self, name, pair, *, driver=None, zero=None):
        zn = self.state["zones"][name]
        if zn["mapped"][pair]:
            return 0
        if zn["kind"] == "dev" and self.hot_mapped() + 1 > self.budget:
            raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(device 6 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
        zn["mapped"][pair] = True
        self.peak = max(self.peak, self.hot_mapped())
        return 216 * MIB if zn["kind"] == "dev" else 864 * MIB

    def zone_unmap(self, name, pair, *, driver=None):
        zn = self.state["zones"][name]
        if not zn["mapped"][pair]:
            return 0
        zn["mapped"][pair] = False
        return 216 * MIB if zn["kind"] == "dev" else 864 * MIB


class Runner:
    def __init__(self, world, max_bs):
        self.buffers = types.SimpleNamespace(req_pool_indices=torch.zeros(max_bs, dtype=torch.int64))
        mapping = torch.arange(64, dtype=torch.int64)
        mapping[0] = 0
        self.model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_index_to_mamba_index_mapping=mapping, mamba_pool=object()))
        self.world = world
        self.captured = []

    def capture_one_shape(self, size, *a, **k):
        for name, zn in self.world.state["zones"].items():
            for i in CR.ids_read_by_rung(self, size):
                p = CR.pair_of_id(zn, i)
                assert p is None or zn["mapped"][p], (size, name, i, p)
        self.captured.append(int(size))


def _world(monkeypatch, pairs, budget):
    w = World(pairs, budget)
    monkeypatch.setattr(S, "zone_state", lambda: w.state)
    monkeypatch.setattr(S, "zone_map", w.zone_map)
    monkeypatch.setattr(S, "zone_unmap", w.zone_unmap)
    monkeypatch.setattr(FS, "armed", lambda *a, **k: True)
    monkeypatch.setattr(FS, "_ledger_seat_verify", lambda *a, **k: None)
    monkeypatch.setattr(FS, "_ledger_capture", lambda n: w.scopes.append(int(n)))
    monkeypatch.setattr(FS, "_RT", None)
    monkeypatch.setitem(FS._RING, "streams", [])
    monkeypatch.setitem(FS._RING, "arenas", [])
    monkeypatch.delenv(CR.ENV, raising=False)
    return w


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_6_the_capture_at_16_and_32_seats_with_the_real_ladder_needs_one_pair_at_most(monkeypatch, seats, pairs, rungs):
    w = _world(monkeypatch, pairs, budget=1)
    r = Runner(w, seats)
    ladder = tuple(reversed(ROWS.seat_ladder(seats)))
    with CR.runner_capture(r):
        for bs in ladder:
            r.capture_one_shape(bs, "fwd", None, None)
    assert r.captured == list(ladder) and len(ladder) == rungs
    assert w.peak <= 1 and w.hot_mapped() == 0 and max(w.scopes + [0]) <= 1
    assert not any(w.state["zones"]["track"]["mapped"])


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_7_control_the_old_whole_runner_window_dies_on_the_same_budget(monkeypatch, seats, pairs, rungs):
    w = _world(monkeypatch, pairs, budget=1)
    with pytest.raises(S.StateCacheError, match="OUT_OF_MEMORY"):
        with FS.capture_window():
            pass
    assert w.hot_mapped() == 0


@pytest.mark.parametrize("seats,pairs,rungs", SEAT_CASES)
def test_8_mutant_a_capture_that_maps_every_pair_per_rung_is_caught(monkeypatch, seats, pairs, rungs):
    """MUTANT (Capture-OOM): the rung maps every unmapped pair of both zones. With a budget of one pair it dies in cuMemCreate exactly as boot 092534 did."""
    w = _world(monkeypatch, pairs, budget=1)
    r = Runner(w, seats)
    monkeypatch.setattr(CR, "pairs_for_ids", lambda zones, ids: [(n, p) for n, zn in zones.items() for p in range(len(zn["pairs"]))])
    with pytest.raises(S.StateCacheError, match="OUT_OF_MEMORY"):
        with CR.runner_capture(r):
            r.capture_one_shape(seats, "fwd", None, None)
    assert w.hot_mapped() == 0, "what the rung had mapped before it failed was given back"
