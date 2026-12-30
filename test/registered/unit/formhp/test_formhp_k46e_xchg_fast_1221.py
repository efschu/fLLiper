# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k46e;
P2P Karte<->Karte zuerst, exchange_now einmal je Runde, Budget je Scan wie Basalt, Entscheidung vektorisiert).

Device 21.12. (ace55ab8ff): 199 615 promotions, bar1_down = bar1_up = 0 in all 33 329 flip jobs -- every 5090 load landed from the host
ring (host_land, 82.3 s of the scheduler thread), every 3080 load by a board post + lease (40.8 s); exchange_now ran from after_launch AND from the
ticks (DSTEP v_scan 6-8 ms + v_tick 3.5-5.7 ms a round). Pinned:
  * ``DirectLanes.cross_async`` lands exactly the bytes of the waited ``write_cross`` / ``read_cross`` (the CPU engine), as ONE job, not waited;
  * in the integration rig the 5090 <-> 3080 exchange goes card to card: no host landing and no ring lease / board post for those moves, ONE
    moves job a seat and direction per scan, the flip job carries ``p2p_down`` / ``p2p_up``, every invariant holds -- MUTANT
    FLLIPER_FORMHP_XCHG_P2P=0: the ring path as before (host landings, leases);
  * a job the engine does not take: the groups go (their rows free only after the jobs that went out ended), after ``P2P_FAIL_MAX`` batches the
    ring path takes over, named -- the rig still reaches the heat order;
  * a tick in the round of an after-launch scan does not scan again;
  * the promotion budget is one a layer and scan (Basalt), not the round time.
"""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# ---- the direct lanes' asynchronous cross job (the real CPU moves engine) --------------------------------------------------------------------
@pytest.fixture
def engine(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _wait_done(hd, limit_s=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        r = se.async_done(hd)
        if r is not None:
            return r
        time.sleep(0.001)
    raise AssertionError("the asynchronous job did not end")


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("down", [True, False])
def test_k46e_the_async_cross_job_lands_the_bytes_of_the_waited_one(engine, seat, down):
    import test_formhp_directnative_1029 as DN
    import test_formhp_pf2b_writecross_1121 as WC

    from flliper.srt.layers.moe import formhp_swap_direct as sd

    items = WC.CROSS if down else WC.CROSS_UP
    host_r, peers_r = DN._host(), DN._peers()
    ref = sd.DirectLanes.in_process(peers_r)
    want = (ref.write_cross if down else ref.read_cross)(seat, 9, items, host_r)
    assert want and want > 0
    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    j0 = se.stats["jobs"]
    hd = lanes.cross_async(seat, items, host, down=down)
    assert hd is not None and se.stats["jobs"] - j0 == 1, "the exchange's card <-> card copies are ONE moves job"
    assert _wait_done(hd) is True
    got = lanes.cross_note(seat, down, None, se.async_info(hd))
    se.async_release(hd)
    assert got == want, (got, want)
    for l in range(3):
        if down:
            assert DN._same(DN._bits(peers[seat][l]), DN._bits(peers_r[seat][l])), f"3080 layer {l} differs from the waited cross write"
        else:
            assert DN._same(DN._bits(host[l]), DN._bits(host_r[l])), f"5090 layer {l} differs from the waited cross read"
    assert lanes.xfer["cross" if down else "cross_up"] == len(items)
    assert lanes.xfer["cross_bytes" if down else "cross_up_bytes"] == want


def test_k46e_without_the_moves_path_the_async_job_is_not_taken_and_nothing_moves(engine, monkeypatch):
    import test_formhp_directnative_1029 as DN
    import test_formhp_pf2b_writecross_1121 as WC

    from flliper.srt.layers.moe import formhp_swap_direct as sd

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "0")
    host, peers = DN._host(), DN._peers()
    before = {l: DN._bits(peers[0][l]) for l in range(3)}
    assert sd.DirectLanes.in_process(peers).cross_async(0, WC.CROSS, host, down=True) is None
    assert all(DN._same(DN._bits(peers[0][l]), before[l]) for l in range(3))


# ---- the exchange in the integration rig ----------------------------------------------------------------------------------------------------
_JOBS: dict = {}


class _FakeLanes:
    """The direct lanes of the rig: seat 0 (the 3080, tier P1) is a BAR1 seat; a job lands its items ``latency`` boundaries after the submit."""

    def __init__(self, rig, latency=2, take=True):
        self.rig, self.latency, self.take = rig, latency, take
        self.jobs = []
        self.xfer = {}

    def has_seat(self, seat):
        return int(seat) == 0

    def cross_async(self, seat, items, blocks, *, down):
        if not self.take:
            return None
        hd = 1 + max(_JOBS) if _JOBS else 1
        _JOBS[hd] = dict(rig=self.rig, seat=int(seat), down=bool(down), items=list(items), due=self.rig.now + self.latency, done=False)
        self.jobs.append((self.rig.now, int(seat), bool(down), list(items)))
        return hd

    def cross_note(self, seat, down, dev, info):
        return int(info.get("bytes", 0))


def _land(j):
    if j["done"]:
        return
    j["done"] = True
    for sl, e, ss, dl, ds in j["items"]:
        if j["down"]:
            j["rig"].peer_land(j["seat"], dl, e, ds)
        else:
            j["rig"].write_host(dl, ds, e, via="p2p")


def _fake_engine(monkeypatch):
    _JOBS.clear()

    def done(hd):
        j = _JOBS.get(int(hd))
        if j is None:
            return False
        if not j["done"] and j["rig"].now < j["due"]:
            return None
        _land(j)
        return True

    def wait(hd):
        j = _JOBS.get(int(hd))
        if j is not None:
            _land(j)
        return True

    monkeypatch.setattr(se, "async_done", done)
    monkeypatch.setattr(se, "async_wait", wait)
    monkeypatch.setattr(se, "async_info", lambda hd: {"bytes": 4096 * len(_JOBS.get(int(hd), {}).get("items", ()))})
    monkeypatch.setattr(se, "async_release", lambda hd: _JOBS.pop(int(hd), None))


def _rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "0")
    monkeypatch.setenv(PM.ENV_ON, "0")          # the heat decides in the rig (the rule has its own tests): this pins the copy path, not the choice
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


def _spy_flips(rig):
    jobs = []
    real = rig.d._launch

    def launch(job, _real=real):
        jobs.append(job)
        return _real(job)

    rig.d._launch = launch
    return jobs


def _booking_peers(BI, rig):
    """The rig's seat loaders with the booking ring mapped (LN.RING_P2P_BOOK): a booking writes nothing; it checks that the row already holds the
    expert the host wrote card to card (else a violation: booked before the bytes) and records itself with the boundary it came at."""
    LN = BI.LN
    booked = []

    def land_for(s):
        def land(l, e, r, src, rid):
            if int(rid) == LN.RING_P2P_BOOK:
                tier = BI.P1 if s == 0 else BI.P2
                if rig.peer_rows.get((tier, int(l), int(r))) != int(e):
                    rig.violations.append(f"P2P book of ({l}, {e}) row {r} on seat {s} before its bytes were there")
                booked.append((rig.now, s, int(l), int(e), int(r)))
                return None
            return rig.peer_land(s, l, e, r)
        return land

    rings = {LN.RING_MARLIN: np.zeros(1 << 22, np.uint8), LN.RING_ONECAT: np.zeros(1 << 22, np.uint8), LN.RING_P2P_BOOK: np.zeros(0, np.uint8)}
    rig.peers = {s: LN.SeatLoader(rig.board, s, rings, land_for(s)) for s in (0, 1)}
    return booked


@pytest.mark.parametrize("p2p", ["1", "0"])
def test_k46e_in_the_rig_the_5090_3080_exchange_goes_card_to_card(monkeypatch, p2p):
    monkeypatch.setenv("FLLIPER_FORMHP_XCHG_P2P", p2p)
    BI, rig = _rig(monkeypatch)
    try:
        _fake_engine(monkeypatch)
        lanes = _FakeLanes(rig)
        rig.d.mailbox.bar = lanes
        flips = _spy_flips(rig)
        booked = _booking_peers(BI, rig)
        landed, leased = [], []
        real_land = rig.bx.host_land
        rig.bx.host_land = lambda l, e, r, _f=real_land: (landed.append((int(l), int(e))), _f(l, e, r))[1]
        ring = rig.rings[BI.LN.RING_MARLIN]
        real_lease = ring.lease
        ring.lease = lambda keys, _f=real_lease: (leased.extend((int(l), int(e)) for l, e in keys), _f(keys))[1]
        T = np.asarray(rig.w.mirror.tier_of)
        p1 = [int(e) for e in range(rig.E) if (T[:, e] == BI.P1).all()]
        assert p1, "the rig has no expert on the 3080 in every layer"
        rig.heat[:, p1[0]] = 50.0                                      # a 3080 expert turns hottest: it must come up to the 5090, the coldest goes down
        rig.settle()
        T = np.asarray(rig.w.mirror.tier_of)
        assert (T[:, p1[0]] == BI.H).all(), "the hot 3080 expert did not reach the 5090"
        n_dn = sum(int(getattr(j, "p2p_down", 0) or 0) for j in flips)
        n_up = sum(int(getattr(j, "p2p_up", 0) or 0) for j in flips)
        if p2p == "1":
            assert lanes.jobs, "no card <-> card job"
            assert n_up >= rig.L and n_dn >= 1, (n_up, n_dn)
            per_scan = {}
            for now, seat, down, _its in lanes.jobs:
                per_scan[(now, seat, down)] = per_scan.get((now, seat, down), 0) + 1
            assert max(per_scan.values()) == 1, "more than ONE job a seat and direction in one scan"
            moved = {(int(it[0]), int(it[1])) for _n, _s, _d, its in lanes.jobs for it in its}
            assert all((l, p1[0]) in moved for l in range(rig.L)), "the hot expert did not come card to card"
            assert not (moved & set(landed)), f"card <-> card moves also landed from the ring on the 5090: {sorted(moved & set(landed))[:4]}"
            assert not (moved & set(leased)), f"card <-> card moves also leased a ring record: {sorted(moved & set(leased))[:4]}"
            assert BX.STATS.get("xchg_p2p_moves", 0) >= n_up + n_dn
            # device: every 5090 -> 3080 move is BOOKED by the 3080 (after its bytes were there) before the flip that carries it
            downs = {(int(it[0]), int(it[1]), int(it[4])) for _n, _s, d_, its in lanes.jobs if d_ for it in its}
            assert downs and downs <= {(l, e, r) for _t, _s, l, e, r in booked}, f"down moves without a booking: {sorted(downs - {(l, e, r) for _t, _s, l, e, r in booked})[:4]}"
            assert BX.STATS.get("xchg_p2p_books", 0) >= len(downs)
        else:
            assert not lanes.jobs and n_up == 0 and n_dn == 0
            assert any(e == p1[0] for _l, e in landed), "MUTANT: the ring path brings the expert up (host_land)"
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_k46e_a_card_to_card_job_the_engine_does_not_take_drops_its_groups_and_the_ring_takes_over(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_XCHG_P2P", "1")
    BI, rig = _rig(monkeypatch)
    try:
        _fake_engine(monkeypatch)
        lanes = _FakeLanes(rig, take=False)
        rig.d.mailbox.bar = lanes
        T = np.asarray(rig.w.mirror.tier_of)
        p1 = [int(e) for e in range(rig.E) if (T[:, e] == BI.P1).all()]
        rig.heat[:, p1[0]] = 50.0
        rig.settle()
        T = np.asarray(rig.w.mirror.tier_of)
        assert (T[:, p1[0]] == BI.H).all(), "after the failed batches the ring path did not bring the expert up"
        assert rig.bx.__dict__.get("_p2p_off") is True and BX.STATS.get("xchg_p2p_not_taken", 0) >= rig.bx.P2P_FAIL_MAX
        assert BX.STATS.get("xchg_p2p_failed_groups", 0) >= 1
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


# ---- one scan a round, the budget a scan ------------------------------------------------------------------------------------------------------
def test_k46e_a_tick_in_the_round_of_an_after_launch_scan_does_not_scan_again():
    fake = SimpleNamespace(after_launch_on=True, _round_scanned=True, _round_t=BX.time.monotonic(), _ram_on=lambda: True)      # (inside a running decode)
    BX.STATS["tick_scans_skipped"] = 0
    assert BX.BufSwapHost._tick_scan_ok(fake) is False and BX.STATS["tick_scans_skipped"] == 1
    fake._round_t, fake._ram_on = 0.0, lambda: False             # an idle server without the step between RAM and a card (main-1224): no scans of its own, as before
    assert BX.BufSwapHost._tick_scan_ok(fake) is False and BX.STATS["tick_scans_skipped"] == 2
    fake._ram_on = lambda: True                                  # ... and with it: it goes on scanning
    assert BX.BufSwapHost._tick_scan_ok(fake) is True
    fake._round_scanned = False                                  # a new round (the replay tick reset it) / no after-launch scan yet: the tick scans
    assert BX.BufSwapHost._tick_scan_ok(fake) is True
    assert BX.BufSwapHost._tick_scan_ok(SimpleNamespace(_round_scanned=True)) is True   # no after-launch path: every tick scans as before
    # the round boundary: a replay tick defers and resets the round's mark
    bx = SimpleNamespace(after_launch_on=True, _round_scanned=True, drv=SimpleNamespace(_replay_tick=True))
    assert BX.BufSwapHost._defer_scan(bx) is True and bx._round_scanned is False and bx._scan_due is True


def test_k46e_the_promotion_budget_is_one_a_layer_and_scan_like_basalt():
    b = PM.Budget(0.25)
    assert b.per_scan(28) == 28 and "Basalt" in b.why
    b.note(5.0, 1)                                              # a measured launch does not shrink it (no coupling to the round or the price)
    assert b.per_scan(28) == 28
    assert b.per_scan(0) == 1


# ---- the 3080's side of a card <-> card move (device 21.12., d3f4d42647: TP1 / TP2 died at the first flip) ---------------------------
def _peer_data(monkeypatch):
    import types

    import torch

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    mb = types.SimpleNamespace(index=lambda seat, direction, job: {}, bar=None, codec=SimpleNamespace())
    tm = types.SimpleNamespace(tier_of=torch.zeros((4, 16), dtype=torch.int8), slot_of=torch.zeros((4, 16), dtype=torch.int16))
    data = SC.PeerSwapData(mb, types.SimpleNamespace(blocks={l: SimpleNamespace(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(4)}), 1, 0, tm,
                           arena_io=types.SimpleNamespace())
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))
    copied = []
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: copied.append(list(addrs)) or 1)
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: (_ for _ in ()).throw(SC.ScaleNonfiniteError("nan")) if rows[0][1] == 9 else 2)
    return SC, data, copied


@pytest.mark.parametrize("booked", [True, False])
def test_k46e_the_3080_books_a_row_the_host_wrote_card_to_card_and_its_commit_flips_it(monkeypatch, booked):
    """The REAL PeerSwapData commit of the 3080: a row the host wrote over BAR1 is booked by the card's loader (LN.RING_P2P_BOOK, no bytes, no copy)
    and the switch's COMMIT then flips it. MUTANT (booked=False, the d3f4d42647 boot): the card has no book of the row -- its COMMIT raises
    "no DOWN slot carries its bytes" (on the device the rank died)."""
    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "0")
    SC, data, copied = _peer_data(monkeypatch)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    pl = BP.PeerBufferLoader(data, board, 0, torch.zeros(4096, dtype=torch.uint8), stream=None)
    if booked:
        s = board.post(0, [(2, 7, 11, LN.RING_P2P_BOOK, 0, 0, 1), (3, 5, 9, LN.RING_P2P_BOOK, 0, 0, 1)])
        pl.at_round()
        pl.at_round()
        assert board.status(0, s[0])[0] == LN.DONE and board.status(0, s[1])[0] == LN.FAIL      # row 9's scales are not finite: never booked
        assert data.shadow_slots() == {(2, 7): 11} and copied == [] and pl.p2p_booked == 2     # a booking copies nothing
    moved = []
    data._copy_in = lambda todo, btodo, job: (moved.append((list(todo), list(btodo))) or (0, None))
    if booked:
        data.commit(np.asarray([[2, 7, 1, 11, -1]], np.int64), job=40)
        assert moved == [([], [])] and data.stats.get("flipped") == 1 and data.shadow_slots() == {}
    else:
        with pytest.raises(SC.FormhpControlError, match="no DOWN slot carries its bytes"):
            data.commit(np.asarray([[2, 7, 1, 11, -1]], np.int64), job=40)


@pytest.mark.parametrize("drop", [None, "peer2"])
def test_k46e_a_mixed_flip_like_job_1_commits_on_both_3080s_in_both_directions(monkeypatch, drop):
    """Device job 1 carried 25 moves in BOTH directions on BOTH 3080s (peer1>host=18 peer2>host=7 host>peer1=18 host>peer2=7 in its
    DIR line). The REAL PeerSwapData commit of each 3080 (rank 1 = tier 1 / seat 0, rank 2 = tier 2 / seat 1) on the SAME record: the experts
    entering a 3080 (5090 -> 3080, written card to card) are booked by that card's loader and flip without a copy; the experts leaving it for the
    5090 (3080 -> 5090) are not this card's cells. MUTANT (drop='peer2'): one entering expert of the second 3080 without its booking -- that
    card's COMMIT raises "no DOWN slot carries its bytes" (the device's death), the first card's still flips."""
    import types

    import torch

    from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "0")
    monkeypatch.setattr(SC, "record_land_plan", lambda block, codec: (["plan"], torch.device("cpu")))
    copied = []
    monkeypatch.setattr(SC, "land_records", lambda block, plan, recs, addrs, codec: copied.append(list(addrs)) or 1)
    monkeypatch.setattr(SC, "tensor_rows_scale_gate", lambda rows, what: 2)
    L, E = 4, 32
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 32) // 8, np.int64), 2, 32, create=True)
    cards = {}
    for tier, seat in ((1, 0), (2, 1)):
        mb = types.SimpleNamespace(index=lambda seat_, direction, job: {}, bar=None, codec=SimpleNamespace())
        tm = types.SimpleNamespace(tier_of=torch.full((L, E), tier, dtype=torch.int8), slot_of=torch.arange(E, dtype=torch.int16).repeat(L, 1))
        data = SC.PeerSwapData(mb, types.SimpleNamespace(blocks={l: SimpleNamespace(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(L)}),
                               tier, seat, tm, arena_io=types.SimpleNamespace())
        data._copy_in = lambda todo, btodo, job, _c=copied: (_c.append((list(todo), list(btodo))) or (0, None))
        cards[tier] = (data, BP.PeerBufferLoader(data, board, seat, torch.zeros(4096, dtype=torch.uint8), stream=None))
    # job 1's shape: 18 + 7 experts come up to the 5090 (their cells name the host), 18 + 7 go down into the 3080s' buffer rows
    cells, books = [], {0: [], 1: []}
    n = {1: 18, 2: 7}
    for tier, seat in ((1, 0), (2, 1)):
        for i in range(n[tier]):
            l, e_up, e_dn = i % L, (i * 3) % E, E - 1 - i
            cells.append((l, e_up, 0, 100 + i, -1))                       # 3080 -> 5090: the 5090's row 100+i (not this card's cell)
            cells.append((l, e_dn, tier, 20 + i, -1))                      # 5090 -> 3080: this card's buffer row 20+i, written card to card
            books[seat].append((l, e_dn, 20 + i, LN.RING_P2P_BOOK, 0, 0, 1))
    if drop == "peer2":
        books[1] = books[1][1:]
    for seat in (0, 1):
        board.post(seat, books[seat])
    for _tier, (data, pl) in cards.items():
        pl.at_round()
        pl.at_round()
    rec = np.asarray(cells, np.int64)
    assert len(rec) == 50
    d1, _ = cards[1]
    d1.commit(rec, job=1)
    assert d1.stats.get("flipped") == 18 and d1.shadow_slots() == {}
    d2, _ = cards[2]
    if drop is None:
        d2.commit(rec, job=1)
        assert d2.stats.get("flipped") == 7 and d2.shadow_slots() == {}
        assert all(t == ([], []) for t in copied)                          # no card copied a byte: every entering row was already written
    else:
        with pytest.raises(SC.FormhpControlError, match="no DOWN slot carries its bytes"):
            d2.commit(rec, job=1)


# ---- k46f: the rule's verdict in ONE native call --------------------------------------------
def _rule_state(seed, L=28, E=512, n_tiers=3, faithful=True):
    rng = np.random.default_rng(seed)
    c = PM.Counters(L, E, top_k=10, settings=PM.Settings(faithful=faithful))
    c.admitted_now[:] = (rng.random((L, E)) > 0.6).astype(np.float64)      # k46i: Basalt's admitted set (the faithful pick reads it)
    c.looks[:] = rng.integers(0, 16, size=(L, E)).astype(np.float64)          # small integers: ties in the looks everywhere
    c.uses[:] = rng.integers(0, 4, size=(L, E)).astype(np.float64)            # admit_uses 2 sits inside the range: ties at the threshold
    c.stamp[:] = rng.integers(0, 50, size=(L, E))                              # ties in the stamps too
    T = rng.integers(0, n_tiers, size=(L, E)).astype(np.int8)
    movable = rng.random((L, E)) > 0.1
    if seed % 3 == 0:
        T[0, :] = 1                                                            # a layer without a 5090 expert
        T[1, :] = 0                                                            # a layer without a candidate
    return c, T, movable


@pytest.mark.parametrize("faithful", [True, False])
@pytest.mark.parametrize("seed", range(12))
def test_k46f_the_native_rule_gives_the_numpy_verdict_bit_for_bit(seed, faithful):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native rule on this box: {PM._NATIVE['why']}")
    c, T, movable = _rule_state(seed, faithful=faithful)
    for cand in ((1,), (1, 2)):
        a = PM.pick_numpy(c, T, movable, 0, cand)
        b = PM._pick_native(c, T, movable, 0, cand)
        assert b is not None
        for f in ("hot", "cold", "ok", "has_c", "has_h", "admitted"):
            assert np.array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f))), (seed, cand, f)


def test_k46f_the_margin_is_inclusive_and_the_oldest_victim_wins_mutants_would_differ():
    """looks(hot) == looks(victim) + margin promotes (>=, a strict '>' is the mutant), and among the 5090 experts with the fewest looks the one
    looked up longest ago is the victim (a 'last index' or 'newest' mutant picks another)."""
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native rule on this box: {PM._NATIVE['why']}")
    L, E = 1, 8
    c = PM.Counters(L, E, top_k=1, settings=PM.Settings(faithful=False))     # the k46 admission: uses set by hand
    T = np.array([[0, 0, 0, 1, 1, 0, 1, 0]], np.int8)
    c.looks[0] = [3, 1, 1, 3, 3, 4, 1, 9]
    c.uses[0] = [0, 0, 0, 5, 5, 0, 0, 0]
    c.stamp[0] = [7, 9, 4, 0, 0, 0, 0, 2]
    p = PM._pick_native(c, T, np.ones((L, E), bool), 0, (1,))
    assert int(p.hot[0]) == 3                                                   # admitted 3080 experts 3 and 4 tie at 3 looks: the first
    assert int(p.cold[0]) == 2                                                  # 5090 experts 1 and 2 tie at 1 look: the older stamp (4 < 9)
    assert bool(p.ok[0])                                                        # 3 >= 1 + 2: the inclusive margin
    q = PM.pick_numpy(c, T, np.ones((L, E), bool), 0, (1,))
    assert int(q.hot[0]) == 3 and int(q.cold[0]) == 2 and bool(q.ok[0])


def test_k46f_without_the_native_library_the_numpy_form_decides(monkeypatch):
    calls = []
    monkeypatch.setattr(PM, "_native_lib", lambda: None)
    monkeypatch.setattr(PM, "pick_numpy", lambda *a: calls.append(1) or "numpy")
    assert PM.pick(*_rule_state(1), 0, (1,)) == "numpy" and calls == [1]
    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_NATIVE", "0")
    assert PM.pick(*_rule_state(1), 0, (1,)) == "numpy"


def test_k46f_the_native_rule_is_faster_at_the_production_geometry():
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native rule on this box: {PM._NATIVE['why']}")
    c, T, movable = _rule_state(5)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        PM.pick_numpy(c, T, movable, 0, (1, 2))
    t_np = (time.perf_counter() - t0) * 1e3 / n
    t0 = time.perf_counter()
    for _ in range(n):
        PM._pick_native(c, T, movable, 0, (1, 2))
    t_c = (time.perf_counter() - t0) * 1e3 / n
    print(f"\nK46F-PICK 28 x 512: numpy {t_np:.3f} ms, native {t_c:.3f} ms a scan")
    assert t_c < t_np


# ---- k46f: the driver's spare rule by one mask (the exchange asks it twice per promotion) ----------------------------------------------------------
def _spares_reference(self, l, tier, taken=None):
    """The rule as it stood before k46f (formhp_swap_cascade.CascadeSwapDriver._spares, the card branch), verbatim."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    t = self.executor.tables
    row = np.asarray(t.tier_of[l])
    taken = taken or set()
    if int(tier) == SC_.TIER_HOST:
        _kvm = sys.modules.get("flliper.srt.formhp_kv_elastic")
        _lk = _kvm.fill_exclusions(int(l))[1] if _kvm is not None and hasattr(_kvm, "fill_exclusions") else ()
        if _lk:
            taken = set(taken) | {(int(l), SC_.TIER_HOST, int(x)) for x in _lk}
    ref = set(int(x) for x in np.asarray(t.slot_of[l])[SC_._holds_home(row, int(tier), self._lent_tier_code())].tolist())
    ref.update(SC_.CascadeSwapDriver._slotq_of(self, l, tier))
    bx = self.__dict__.get("_bufswap")
    if bx is not None:
        try:
            ref.update(int(r) for r in bx.reserved().get((int(tier), int(l)), ()))
        except Exception:  # noqa: BLE001
            pass
    return [x for x in range(self._cap(l, tier)) if x not in ref and (l, int(tier), x) not in taken]


def _spare_world(seed, L=28, E=512, caps=(176, 174, 190), lent=9, sparse=False):
    """The production geometry: 172 experts a layer on the 5090 (tier 0), 170 on each 3080 (tiers 1, 2), a few spare rows each; some cells LENT (their
    5090 slot held), some slots quarantined / NACKed, some rows reserved by flights, some 5090 slots locked by the fill gate -- each of these on a SPARE
    row as well as on a random one (a term the mask forgets changes the answer)."""
    rng = np.random.default_rng(seed)
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.full((L, E), -1, np.int32)
    n_cells = (172, 170, 170)
    spare = {}
    for l in range(L):
        perm = rng.permutation(E)
        o = 0
        for k in range(3):
            cells = perm[o:o + n_cells[k]]
            o += n_cells[k]
            tier_of[l, cells] = k
            rows = rng.permutation(caps[k])[:len(cells)]
            slot_of[l, cells] = rows
            spare[(l, k)] = sorted(set(range(caps[k])) - set(int(r) for r in rows))
        if not sparse and l % 4 == 1:
            lc = perm[rng.integers(0, n_cells[0], 3)]
            tier_of[l, lc] = lent                                                # LENT 5090 cells keep their slot
    slotq, nackq, resv, locks = {}, {}, {}, {}

    def _some(l, k, n):
        sp = spare[(l, k)]
        out = [int(x) for x in rng.integers(0, caps[k] + 5, n)]
        if sp:
            out.append(int(sp[int(rng.integers(0, len(sp)))]))
        return out

    if not sparse:
        for l in range(L):
            for k in range(3):
                if rng.random() < 0.3:
                    slotq[(l, k)] = frozenset(_some(l, k, 1))
                if rng.random() < 0.2:
                    nackq[(l, k)] = frozenset(_some(l, k, 1))
                if rng.random() < 0.4:
                    resv[(k, l)] = set(x for x in _some(l, k, 1) if x < caps[k])
            if rng.random() < 0.3:
                locks[l] = frozenset(_some(l, 0, 2))
    tb = SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=np.zeros((L, E), np.int32))
    bx = SimpleNamespace(reserved=lambda: resv)
    drv = SimpleNamespace(executor=SimpleNamespace(tables=tb), _cap=lambda l, t: int(caps[int(t)]) if int(t) < 3 else 0, _slotq=slotq, _nackq=nackq,
                          _lent_tier_code=lambda: lent, _bufswap=bx)
    return drv, locks


@pytest.mark.parametrize("seed", range(6))
def test_k46f_the_spare_rule_by_one_mask_gives_the_reference_rows(seed, monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    drv, locks = _spare_world(seed)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), locks.get(int(l), frozenset())))
    monkeypatch.setattr(SC_, "slot_quarantine_on", lambda: True)
    rng = np.random.default_rng(100 + seed)
    for l in range(28):
        for tier in (0, 1, 2, 4):                                                # 4: a card tier without rows here
            taken = {(l, tier, int(x)) for x in rng.integers(0, 190, 6)} | {(l + 1, tier, 0), "x", (l, tier, 2.5)}
            for tk in (None, taken):
                a = _spares_reference(drv, l, tier, tk)
                b = SC_.CascadeSwapDriver._spares(drv, l, tier, tk)
                assert a == b, (seed, l, tier, tk is not None)
                assert all(type(x) is int for x in b)


def test_k46f_a_mask_without_the_reservations_differs_mutant(monkeypatch):
    """MUTANT: the mask without the rows a flight reserved -- the comparison above must catch it (the P2B68 crash: a booked row written twice)."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    drv, locks = _spare_world(1)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), locks.get(int(l), frozenset())))
    monkeypatch.setattr(SC_, "slot_quarantine_on", lambda: True)
    mut = SimpleNamespace(**{k: v for k, v in drv.__dict__.items() if k != "_bufswap"})
    diff = sum(_spares_reference(drv, l, t) != SC_.CascadeSwapDriver._spares(mut, l, t) for l in range(28) for t in (0, 1, 2))
    assert diff > 0


def test_k46f_the_spare_rule_cost_at_the_production_geometry(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    drv, _locks = _spare_world(3, sparse=True)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), frozenset()))
    n = 300
    for fn, name in ((_spares_reference, "reference"), (SC_.CascadeSwapDriver._spares, "mask")):
        t0 = time.perf_counter()
        for i in range(n):
            fn(drv, i % 28, i % 2)
        print(f"\nK46F-SPARES {name}: {(time.perf_counter() - t0) * 1e3 / n:.4f} ms a call (28 x 512, 5090 173 rows / 3080 171 rows)")


def test_k46f_a_row_reserved_by_an_exchange_in_flight_does_not_read_the_heat():
    """Device 4f62aa210a (21.12.): xchg_heat_reads=1204 of 1319 scans -- the 3080 row a promotion's victim goes to is reserved, the estimate says
    "no unoccupied row" for that layer, and the heat was read for a restore the loop never visits (the layer has its exchange in flight). MUTANT (k46d,
    no exclusion of the layers in flight): the heat is read."""
    L, E = 28, 512
    T = np.zeros((L, E), np.int64)
    T[:, 172:342] = 1
    T[:, 342:] = 2
    er = np.where(T == 0, 0, 1)                                                  # TP3: no CPU expert, no card below the 3080s
    rank = [0, 1, 1]
    est = np.ones((L, 3), np.int64)                                              # every card full with its buffer row
    used = np.array([[172, 170, 170]] * L, np.int64)
    est[5, 1] = 0                                                                # layer 5: its 3080 row reserved by the promotion in flight
    est[9, 2] = 0
    f = BX.BufSwapHost._heat_needed_by_cards
    assert f(est, used, er, rank, 3, 0, L, {5, 9}) is False
    assert f(est, used, er, rank, 3, 0, L, set()) is True                       # MUTANT: the layers in flight count
    est[11, 1] = 0                                                               # a layer NOT in flight lost its row: the restore needs the heat
    assert f(est, used, er, rank, 3, 0, L, {5, 9}) is True
    est[11, 1] = 1
    er2 = er.copy()
    er2[3, 400] = 2                                                              # a CPU expert below the full 3080s of layer 3: a candidate
    assert f(est, used, er2, rank, 3, 0, L, {5, 9}) is True
    assert f(est, used, er2, rank, 3, 0, L, {3, 5, 9}) is False                 # ... in a layer in flight: not visited
    used0 = used.copy()
    used0[7, 2] = 0
    est[7, 2] = 0
    assert f(est, used0, er, rank, 3, 0, L, {5, 9}) is False                    # an empty card without a row does nothing (k46d)


def test_k46f_the_first_scans_never_wait_for_the_compiler(monkeypatch):
    """The library is built on its own thread: a pick while it builds decides by the numpy form at once. MUTANT (the build on the calling thread): the
    pick waits for the build."""
    import threading as _th

    gate = _th.Event()
    monkeypatch.setattr(PM, "_NATIVE", {"lib": None, "done": False, "thread": None, "why": "", "calls": 0})
    monkeypatch.setattr(PM, "_native_build", lambda: (gate.wait(5.0), PM._NATIVE.__setitem__("done", True)))
    c, T, movable = _rule_state(2)
    t0 = time.perf_counter()
    got = PM.pick(c, T, movable, 0, (1,))
    dt = time.perf_counter() - t0
    ref = PM.pick_numpy(c, T, movable, 0, (1,))
    assert dt < 1.0 and np.array_equal(got.hot, ref.hot) and np.array_equal(got.ok, ref.ok)
    assert PM._NATIVE["thread"] is not None and PM._NATIVE["thread"].is_alive()
    gate.set()
    PM._NATIVE["thread"].join(5.0)
    assert PM._NATIVE["done"] and PM._native_lib() is None                  # built "nothing": the numpy form stays, no second build


# ---- k46f
# -----------------------------------------------------------------------------------------------------------------------------
def _fresh_world(seed, L=28, E=512):
    rng = np.random.default_rng(seed)
    heat = rng.exponential(40.0, (L, E)) * (rng.random((L, E)) > 0.2)
    fresh = rng.poisson(0.6, (L, E)).astype(np.float64) * rng.random((L, E))
    fresh_dec = fresh * (rng.random((L, E)) > 0.1)
    fresh_dec[rng.integers(0, L, 5)] *= 1e-3                                   # layers below fresh_min
    fresh_t = 100.0 - rng.random(L) * 8.0
    fresh_t[rng.integers(0, L, 3)] = np.nan                                     # never seen
    fresh_t[0] = 100.5                                                          # a clock behind the layer (dt < 0 -> 0)
    return heat, fresh, fresh_dec, fresh_t


def _fresh_numpy(heat, fresh, fresh_dec, fresh_t, now, half_s, fmin, fmin_e, w, monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_NATIVE", "0")
    ex = SimpleNamespace(heat_fresh=fresh, heat_fresh_dec=fresh_dec, _fresh_t=fresh_t, fresh_half_s=half_s, clock=lambda: now)
    ex._fresh_decay = lambda layers, t: SC_.CascadeExecutor._fresh_decay(ex, layers, t)
    me = SimpleNamespace(fresh_w=w, fresh_min=fmin, fresh_min_e=fmin_e)
    out = BX.BufSwapHost._heat_with_fresh(me, ex, heat)
    monkeypatch.delenv("FLLIPER_FORMHP_PROMO_NATIVE")
    return out, int(BX.STATS.get("xchg_fresh_layers", 0)), int(BX.STATS.get("xchg_fresh_led", 0))


@pytest.mark.parametrize("seed", range(5))
def test_k46f_the_native_fresh_blend_gives_the_numpy_forms_bit_for_bit(seed, monkeypatch):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    heat, fresh, fresh_dec, fresh_t = _fresh_world(seed)
    now, half_s, fmin, fmin_e, w = 101.25, 3.0, 64.0 if seed % 2 else 1.0, 2.0, 2.0
    A = [x.copy() for x in (fresh, fresh_dec, fresh_t)]
    B = [x.copy() for x in (fresh, fresh_dec, fresh_t)]
    BX.STATS["xchg_fresh_led"] = -1
    ref, n_ok, led = _fresh_numpy(heat, *A, now, half_s, fmin, fmin_e, w, monkeypatch)
    got = PM.heat_fresh_native(heat, *B, now, half_s, fmin, fmin_e, w)
    assert got is not None
    out, n_ok2, led2 = got
    assert (out is None) == (ref is heat)
    if out is not None:
        assert np.array_equal(out, ref) and led2 == led
    assert n_ok2 == n_ok
    for a, b in zip(A, B):                                                      # the decay's side effects: both fresh arrays and the clock of every layer
        assert np.array_equal(a, b, equal_nan=True)
    # MUTANT: the blend without the decay to NOW (the fresh heat as it was) -- a different answer
    C = [x.copy() for x in (fresh, fresh_dec)]
    stale = PM.heat_fresh_native(heat, C[0], C[1], np.full_like(fresh_t, now), now, half_s, fmin, fmin_e, w)
    if out is not None and stale[0] is not None:
        assert not np.array_equal(stale[0], out)


def test_k46f_no_layer_with_fresh_lookups_keeps_the_usage(monkeypatch):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    heat, fresh, fresh_dec, fresh_t = _fresh_world(7)
    got = PM.heat_fresh_native(heat, fresh, fresh_dec * 0.0, fresh_t, 101.0, 3.0, 64.0, 2.0, 2.0)
    assert got is not None and got[0] is None and got[1] == 0
    assert np.all(fresh_t == 101.0)                                             # the clocks still moved (the numpy form decays before it checks)


def test_k46f_the_native_heat_read_is_faster_at_the_production_geometry(monkeypatch):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    heat, fresh, fresh_dec, fresh_t = _fresh_world(3)
    n = 100
    t0 = time.perf_counter()
    for i in range(n):
        _fresh_numpy(heat, fresh, fresh_dec, fresh_t, 101.0 + 0.02 * i, 3.0, 64.0, 2.0, 2.0, monkeypatch)
    t_np = (time.perf_counter() - t0) * 1e3 / n
    t0 = time.perf_counter()
    for i in range(n):
        PM.heat_fresh_native(heat, fresh, fresh_dec, fresh_t, 103.0 + 0.02 * i, 3.0, 64.0, 2.0, 2.0)
    t_c = (time.perf_counter() - t0) * 1e3 / n
    print(f"\nK46F-HEAT 28 x 512: fresh decay + blend numpy {t_np:.3f} ms, native {t_c:.3f} ms")
    assert t_c < t_np


def test_k46f_every_scan_decays_the_usage_without_a_time_cadence():
    """A scan that needs no heat (the rule decides the 5090, no visited layer needs the 3080s' heat) still runs
    the decay prologue -- the usage memory decays and the tuner takes its block every scan; HEAT_REFRESH_S is gone. MUTANT (k46: the prologue only with
    a heat read, else at least every 0.25 s): the skipping scan runs no prologue."""
    assert not hasattr(BX.BufSwapHost, "HEAT_REFRESH_S")
    calls = {"pro": 0, "read": 0}
    fake = SimpleNamespace(_heat_needed_by_cards=BX.BufSwapHost._heat_needed_by_cards,
                           _heat_prologue=lambda ex_: calls.__setitem__("pro", calls["pro"] + 1),
                           _xchg_heat=lambda ex_, L, E: (calls.__setitem__("read", calls["read"] + 1), (np.ones((L, E)), np.ones((L, E))))[1])
    L, E = 28, 512
    T = np.zeros((L, E), np.int64)
    T[:, 172:342] = 1
    T[:, 342:] = 2
    er = np.where(T == 0, 0, 1)
    est = np.ones((L, 3), np.int64)
    est[5, 1] = 0                                                                # the reserved row of a promotion in flight
    used = np.array([[172, 170, 170]] * L, np.int64)
    pk = SimpleNamespace(ok=np.zeros(L, bool))
    for _ in range(3):
        H, U, how = BX.BufSwapHost._scan_heat(fake, None, L, E, est, pk, used, er, [0, 1, 1], 3, 0, {5})
        assert how == "skip" and H is None
    assert calls == {"pro": 3, "read": 0}                                       # every scan decayed, none read the heat
    est[11, 1] = 0                                                               # a visited layer lost its row: the restore reads the heat
    H, U, how = BX.BufSwapHost._scan_heat(fake, None, L, E, est, pk, used, er, [0, 1, 1], 3, 0, {5})
    assert how == "read" and H is not None and calls["read"] == 1
    H, U, how = BX.BufSwapHost._scan_heat(fake, None, L, E, None, pk, used, er, [0, 1, 1], 3, 0, {5})
    assert how == "read"                                                         # the exact scan (no estimate) reads


# ---- k46g: the rule's spare rows in ONE native call, the fixed cells by one gather ----------------
def _pairs_of(drv, locks, L=28, tiers=(0, 1, 2)):
    layers, codes, lents, caps, excl = [], [], [], [], []
    for l in range(L):
        for t in tiers:
            ex = list(drv._nackq.get((l, t), ())) + list(drv._slotq.get((l, t), ())) + list(drv._bufswap.reserved().get((t, l), ()))
            if t == 0:
                ex += list(locks.get(l, ()))
            layers.append(l)
            codes.append(t)
            lents.append(drv._lent_tier_code() if t == 0 else PM.NO_LENT)
            caps.append(drv._cap(l, t))
            excl.append(ex)
    return layers, codes, lents, caps, excl


@pytest.mark.parametrize("seed", range(6))
def test_k46g_the_native_spare_rows_are_the_rules_rows(seed, monkeypatch):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    from flliper.srt import formhp_kv_elastic as KE

    drv, locks = _spare_world(seed)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), locks.get(int(l), frozenset())))
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_
    monkeypatch.setattr(SC_, "slot_quarantine_on", lambda: True)
    T, SL = drv.executor.tables.tier_of, drv.executor.tables.slot_of
    layers, codes, lents, caps, excl = _pairs_of(drv, locks)
    for TT in (T, T.astype(np.uint8)):
        first, count = PM.spare_first_native(TT, SL, layers, codes, lents, caps, excl)
        for i, (l, t) in enumerate(zip(layers, codes)):
            ref = _spares_reference(drv, l, t)
            assert (int(first[i]), int(count[i])) == ((ref[0] if ref else -1), len(ref)), (seed, l, t)
    # MUTANT: without the LENT code the 5090's lent cells' slots count as spare -- a different answer where a layer has lent cells
    lents0 = [PM.NO_LENT] * len(lents)
    f0, c0 = PM.spare_first_native(T, SL, layers, codes, lents0, caps, excl)
    assert any(int(c0[i]) != int(count[i]) for i in range(len(layers)) if codes[i] == 0)


def _asks(drv, one_look):
    """The executor in front of ``drv``: with the one look at all rows (BufSwapHost._rows_now), or asking pair by pair."""
    bx = object.__new__(BX.BufSwapHost)
    bx.drv, bx._cap_memo, bx.reserved = drv, {}, lambda: (drv.__dict__.get("_bufswap") or SimpleNamespace(reserved=dict)).reserved()
    drv.seat_of_tier = {1: 0, 2: 1}
    if not one_look:
        bx._rows_now = lambda *a: None
    return bx


@pytest.mark.parametrize("one_look", [True, False])
def test_k46g_the_scans_map_is_the_drivers_rule_and_another_rule_keeps_its_own(monkeypatch, one_look):
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    w, locks = _spare_world(4)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), locks.get(int(l), frozenset())))
    monkeypatch.setattr(SC_, "slot_quarantine_on", lambda: True)

    class _Drv(SC_.CascadeSwapDriver):
        def __init__(self):  # noqa: D107 -- a bare driver: the spare rule's inputs only
            pass

    drv = _Drv()
    for k, v in w.__dict__.items():
        setattr(drv, k, v)
    w.executor.tables.tier_of = np.asarray(w.executor.tables.tier_of).astype(np.uint8)      # (the server's form)
    me = _asks(drv, one_look)
    pairs = [(l, t) for l in range(28) for t in (0, 1, 2)]
    assert (me._rows_now(w.executor.tables.tier_of, w.executor.tables.slot_of, [0, 1, 2]) is not None) is one_look
    sp = BX.BufSwapHost._spare_first_map(me, pairs, w.executor.tables.tier_of, w.executor.tables.slot_of)
    assert len(sp) == len(pairs)
    for (l, t) in pairs:
        rows = SC_.CascadeSwapDriver._spares(drv, l, t)
        assert sp[(l, t)] == ((rows[0] if rows else -1), len(rows)), (l, t)
        assert BX.BufSwapHost._spare_rows_from(SimpleNamespace(_spare_rows=lambda *a, **k: rows), sp, l, t, None, None, {}) == rows \
            or len(rows) > 1
    # a driver whose spare rule is its own: no map (its rule decides per call)
    class _Own(_Drv):
        def _spares(self, l, tier, taken=None):
            return [0]
    own = _Own()
    for k, v in w.__dict__.items():
        setattr(own, k, v)
    assert BX.BufSwapHost._spare_first_map(_asks(own, one_look), pairs, w.executor.tables.tier_of, w.executor.tables.slot_of) == {}


@pytest.mark.parametrize("one_look", [True, False])
@pytest.mark.parametrize("seed", range(4))
def test_every_rule_for_a_free_place_leaves_out_what_a_refill_copies_into(seed, monkeypatch, one_look):
    """The 5090's places of a refill that runs, or was stopped and has not landed (formhp_kv_elastic.fill_places), are free on the map. The row lists, the scan's quick map -- where one place is left and where the first is
    all that is asked for -- and the counts give the same answer; without the refill's places the lowest free one, the first a refill copies into, is what they name."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as SC_

    w, locks = _spare_world(seed)
    monkeypatch.setattr(KE, "fill_exclusions", lambda l: (frozenset(), locks.get(int(l), frozenset())))
    monkeypatch.setattr(SC_, "slot_quarantine_on", lambda: True)

    class _Drv(SC_.CascadeSwapDriver):
        def __init__(self):  # noqa: D107 -- a bare driver: the spare rule's inputs only
            pass

    drv = _Drv()
    for k, v in w.__dict__.items():
        setattr(drv, k, v)
    before = {l: _spares_reference(drv, l, 0) for l in range(28)}
    takes = {l: (rows[:-1] if l % 3 == 0 else rows[:1] if l % 3 == 1 else []) for l, rows in before.items()}      # all but one / the lowest / none
    batches = [(l, [(500 + i, i, s) for i, s in enumerate(rows)]) for l, rows in takes.items() if rows]
    ex = SimpleNamespace(_fill_job={"batches": batches, "t0": 1.0})
    stamp = KE.fill_gate_fingerprint()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    assert KE.fill_gate_fingerprint() != stamp                                       # (what is reckoned ahead of a plan goes by this)
    want = {l: [s for s in before[l] if s not in takes[l]] for l in before}
    assert any(before[l] and before[l][0] != (want[l] or [None])[0] for l in want) and any(len(want[l]) == 1 for l in want)
    assert {l: SC_.CascadeSwapDriver._spares(drv, l, 0) for l in want} == want
    alone = SimpleNamespace(**{**w.__dict__, "_bufswap": None})                      # (the counts do not know the places a load has booked)
    counts = SC_.CascadeSwapDriver._spare_counts(alone, 0, cap=np.array([w._cap(l, 0) for l in range(28)]))
    assert counts.tolist() == [len(SC_.CascadeSwapDriver._spares(alone, l, 0)) for l in range(28)]
    if PM._native_lib(wait=True) is None:
        pytest.skip(f"no native library on this box: {PM._NATIVE['why']}")
    pairs = [(l, t) for l in range(28) for t in (0, 1, 2)]
    w.executor.tables.tier_of = np.asarray(w.executor.tables.tier_of).astype(np.uint8)
    me = _asks(drv, one_look)
    assert (me._rows_now(w.executor.tables.tier_of, w.executor.tables.slot_of, [0, 1, 2]) is not None) is one_look
    sp = BX.BufSwapHost._spare_first_map(me, pairs, w.executor.tables.tier_of, w.executor.tables.slot_of)
    me = SimpleNamespace(_spare_rows=lambda l, tier, *a, **k: SC_.CascadeSwapDriver._spares(drv, l, tier))
    for l in range(28):
        assert BX.BufSwapHost._spare_rows_from(me, sp, l, 0, None, None, {}) == want[l], l
        assert BX.BufSwapHost._spare_rows_from(me, sp, l, 0, None, None, {}, first_only=True) == want[l][:1], l


@pytest.mark.parametrize("dt", [np.uint8, np.int8, np.int64])
def test_k46g_the_fixed_cells_by_one_gather_are_np_isin(dt):
    rng = np.random.default_rng(3)
    lo = -5 if dt in (np.int8, np.int64) else 0
    T = rng.integers(lo, 12, size=(28, 512)).astype(dt)
    for codes in ({3}, {0, 9}, {-1, 4} if lo < 0 else {255, 4}, set(), {300, 2}):
        assert np.array_equal(PM.codes_in(T, codes), np.isin(T, list(codes))), (dt, codes)


def test_k46g_in_the_rig_the_native_scan_launches_what_the_python_scan_launches(monkeypatch):
    """The rule-on rig twice -- the native spare map on and off: the same groups, move for move (the layers' order follows the scan's rotation start
    and its time budget). MUTANT (a map without the reserved rows) would hand a flight's row to a second exchange: the rig's violation check."""
    import test_formhp_k46_promo_1221 as K46

    seqs = {}
    for nat in ("1", "0"):
        monkeypatch.setenv(PM.ENV_ON, "1")
        monkeypatch.setenv(PM.RULE_ENV, "looks")                       # nemochonk-1223: the counters are set by hand below
        monkeypatch.setenv("FLLIPER_FORMHP_PROMO_NATIVE", nat)
        BI, rig = K46._rig(monkeypatch)
        try:
            rig.bx.promo = PM.on()
            got = []
            orig = BX.BufSwapHost._launch

            def spy(self, group, tiers, cr, _o=orig, _g=got):
                f = _o(self, group, tiers, cr)
                if f is not None:
                    _g.append((int(group.layer), tuple(tuple(int(x) for x in m) for m in group.moves)))
                return f

            monkeypatch.setattr(BX.BufSwapHost, "_launch", spy)
            BX.STATS["xchg_spare_native"] = 0
            T = np.asarray(rig.w.mirror.tier_of)
            c = PM.Counters(rig.L, rig.E, top_k=1, settings=PM.Settings(faithful=False))   # the k46 admission: uses set by hand
            for l in range(rig.L):
                for e in [int(x) for x in np.flatnonzero(T[l] == BI.P1)][:2]:
                    c.uses[l, e] = 5.0
                    c.looks[l, e] = 12.0 + e
            rig.d.executor._promo = c
            for _ in range(50):
                rig.heat += 1e-6
                rig.boundary()
            seqs[nat] = (got, int(BX.STATS.get("xchg_spare_native", 0)))
            assert not rig.violations, rig.violations
            rig.finish()
            monkeypatch.setattr(BX.BufSwapHost, "_launch", orig)
        finally:
            BI.ke.install(None)
    for k_ in ("1", "0"):
        print(f"\nK46G-RIG native={k_} spare_native={seqs[k_][1]} launches={len(seqs[k_][0])}")
        for g_ in seqs[k_][0]:
            print("   ", g_)
    assert seqs["1"][1] > 0 and seqs["0"][1] == 0, seqs
    # the same groups (the order of the layers follows the scan's rotation start and its time budget, not the rule)
    assert seqs["1"][0] and sorted(seqs["1"][0]) == sorted(seqs["0"][0]), seqs
