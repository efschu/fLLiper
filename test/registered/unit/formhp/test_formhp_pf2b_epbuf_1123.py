# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-epbuf-1123 (70): the EPISODE BUFFER -- what the stage cards displace lies in pinned RAM while the episode stands. CPU only.

Plan 0a items 2 / 9 / 10 / 14. Z1B95: the end read 8041 rows back through the form ring in
6.6 s and the 5090 streamed the same experts out of the page cache for 20.4 s of a 37.3 s episode. Pinned here on real bytes: the buffer's directory, the
3080's save / load tables (the engine's moves job emulated field by field), the stream's store, and the swap's begin and end on two toy cards -- the ring
is asked for NO saved row, a refused save falls back to the ring, and the end state is byte for byte the begin state.
"""
from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_xput_1123 as XT  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt import formhp_pf2b_epbuf as EB  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as SD  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as SE  # noqa: E402

REC = XT.REC
STRIDE = 4096


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    monkeypatch.setenv(EB.ON_ENV, "1")                    # the tests below run the mechanism; its DEFAULT is off since (75) -- test_switch_and_seats
    del LS.OUT[:]
    del LS.RETURNING[:]
    EB._PEER.update(buf=None, attach=None)
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]
    b = EB._PEER.get("buf")
    if b is not None:
        b.drop()
    EB._PEER.update(buf=None, attach=None)


def _buf(n=64, episode=3, exact_off=-1, offsets=None):
    return EB.EpBuf(n, STRIDE, REC + (8 if exact_off >= 0 else 0), offsets or {"w": (0, REC)}, exact_off, episode=episode)


def test_records_are_handed_out_in_row_order_and_published_only_after_the_save():
    b = _buf()
    try:
        rows = b.assign(1, [(4, 1, 40), (0, 0, 7), (0, 1, 9), (4, 0, 41)])
        assert rows == [(0, 0, 0), (0, 1, 1), (4, 0, 2), (4, 1, 3)]                       # neighbouring rows -> neighbouring records
        assert b.assign(2, [(1, 3, 5)]) == [(1, 3, 4)] and b.cards == {1: (0, 4), 2: (4, 1)}
        assert b.record(0, 7) is None                                                    # assigned is not saved: the stream sees nothing yet
        b.blk.t[0:REC] = 77
        assert b.publish(1) == 4 and b.record(0, 7).tolist() == [77] * REC and b.record(1, 5) is None
        b.forget(2)
        assert 2 not in b.rows and b.record(1, 5) is None
        assert b.assign(3, [(0, i, i) for i in range(64)]) is None and 3 not in b.cards   # no room: nothing assigned
        assert os.path.exists(b.path) and os.path.exists(EB.meta_path(b.token))
    finally:
        b.release()
    assert not os.path.exists(b.path) and not os.path.exists(EB.meta_path(b.token)) and b.record(0, 7) is None
    b.release()                                                                          # twice is nothing


def test_a_record_without_a_finite_exact_pair_is_not_served():
    b = _buf(exact_off=REC)
    try:
        b.assign(1, [(0, 0, 5), (0, 1, 6)])
        b.publish(1)
        b.blk.t[REC:REC + 8].view(torch.float32).copy_(torch.tensor([1.5, 2.5]))
        b.blk.t[STRIDE + REC:STRIDE + REC + 8].view(torch.float32).copy_(torch.tensor([1.5, float("nan")]))
        assert b.record(0, 5) is not None
        assert b.record(0, 6) is None and b.stats["not_finite"] == 1 and (0, 6) not in b.live   # the stream's landing would keep a stale scale
    finally:
        b.release()


def test_the_buffers_size_is_the_stage_cards_experts_of_the_5090s_layers():
    T = np.zeros((6, 6), np.int64)
    T[:, :2], T[:, 2:4] = 1, 2
    assert EB.displaced_count(T, {1: [2], 2: [3]}, {1: 1, 2: 2}) == 2 * 4 * 2           # 4 layers of the 5090 x 2 experts x 2 cards
    assert EB.displaced_count(T, {1: list(range(6))}, {1: 1}) == 0


def _emulate(monkeypatch):
    """formhp_swap_engine.run_moves as plain host copies of FIELD_COPY rows (what the engine's 2D copies do)."""
    jobs = []

    def run_moves(dev, host, fields, moves, *, what, ce_min=16384, large_sm=False, **kw):
        nbytes = 0
        for g, s_, d_ in zip(moves["group"].tolist(), moves["src_slot"].tolist(), moves["dst_slot"].tolist()):
            for f in fields:
                src, dst, width, sp, dp, ns, nd, grp, mode = (int(x) for x in f.tolist())
                if grp != g:
                    continue
                assert mode == SE.FIELD_COPY and 0 <= s_ < ns and 0 <= d_ < nd
                ctypes.memmove(dst + d_ * dp, src + s_ * sp, width)
                nbytes += width
        jobs.append((what, int(moves.shape[0]), ce_min, large_sm))
        return {"bytes": nbytes}

    monkeypatch.setattr(SE, "run_moves", run_moves)
    return jobs


def _blocks(seed, sidecars):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l in range(3):
        d = {f: torch.randint(0, 255, (5, 16), dtype=torch.uint8, generator=g) for f in SD._fields()}
        if sidecars:
            d.update(gs13_f32=torch.rand(5, generator=g), gs2_f32=torch.rand(5, generator=g))
        out[l] = SimpleNamespace(**d)
    return out


def test_a_3080_saves_rows_into_records_and_loads_them_back_bit_for_bit(monkeypatch):
    jobs = _emulate(monkeypatch)
    fs = SD._fields()
    offsets = {f: (i * 16, 16) for i, f in enumerate(fs)}
    ex = len(fs) * 16
    host = EB.EpBuf(8, STRIDE, ex + 8, offsets, ex, episode=11)
    try:
        blocks = _blocks(1, True)
        want = {l: {k: v.clone() for k, v in vars(b).items()} for l, b in blocks.items()}
        runs = [(0, 0, EB.SEAT_META, 0, host.token), (0, 1, EB.SEAT_SAVE, 0, 0), (0, 2, EB.SEAT_SAVE, 0, 1), (2, 4, EB.SEAT_SAVE, 0, 5)]
        cells = PR.xput_cells(1, PR.xput_runs_of(runs))
        moved, why = EB.peer_runs(PR.xput_decode(cells), lambda: blocks, 7)
        assert why == "" and moved == 3 * (len(fs) * 16 + 8)
        assert jobs == [("epbuf_save", 3, 0, False)]                                     # ONE moves job, every piece by the copy engine (the far side is host RAM)
        for (l, row), rec in {(0, 1): 0, (0, 2): 1, (2, 4): 5}.items():
            r = host.blk.t[rec * STRIDE: rec * STRIDE + ex + 8]
            for f in fs:
                assert r[offsets[f][0]: offsets[f][0] + 16].tolist() == want[l][f][row].tolist()
            assert r[ex:ex + 8].view(torch.float32).tolist() == [float(want[l]["gs13_f32"][row]), float(want[l]["gs2_f32"][row])]
        for l, b in blocks.items():                                                      # the episode overwrites the rows ...
            for v in vars(b).values():
                v.zero_()
        moved, why = EB.peer_runs([(0, 1, 2, EB.SEAT_LOAD, 0, 0), (2, 4, 1, EB.SEAT_LOAD, 0, 5)], lambda: blocks, 8)
        assert why == "" and jobs[-1][0] == "epbuf_load"
        for (l, row) in ((0, 1), (0, 2), (2, 4)):                                         # ... and gets them back, sidecars too
            for k in want[l]:
                assert torch.equal(vars(blocks[l])[k][row], want[l][k][row]), (l, row, k)
        assert int(blocks[0].gs13_f32[0]) == 0 and int(vars(blocks[1])[fs[0]].sum()) == 0   # nothing else was written
        pb = EB._PEER["buf"]
        assert pb is not None and pb.episode == 11
        assert EB.peer_runs([(0, 0, 1, EB.SEAT_DROP, 0, host.token)], lambda: blocks, 9) == (0, "") and EB._PEER["buf"] is None
    finally:
        host.release()


def test_what_cannot_be_done_is_named_and_writes_nothing(monkeypatch):
    jobs = _emulate(monkeypatch)
    fs = SD._fields()
    offsets = {f: (i * 16, 16) for i, f in enumerate(fs)}
    ex = len(fs) * 16
    assert EB.peer_runs([(0, 1, 1, EB.SEAT_SAVE, 0, 0)], lambda: {}, 1) == (None, "no episode buffer attached on this card (no META run before the first save / load)")
    moved, why = EB.peer_runs([(0, 0, 1, EB.SEAT_META, 0, 999999999)], lambda: {}, 1)
    assert moved is None and "could not be attached" in why
    host = EB.EpBuf(4, STRIDE, ex + 8, offsets, ex, episode=2)
    try:
        meta = (0, 0, 1, EB.SEAT_META, 0, host.token)
        moved, why = EB.peer_runs([meta, (0, 0, 2, EB.SEAT_SAVE, 0, 3)], lambda: _blocks(2, True), 1)
        assert moved is None and "records 3..4 outside the buffer's 4" in why
        half = _blocks(2, True)
        del half[0].gs2_f32                                                               # ONE sidecar: neither the 3080's form (none) nor the 5090's (both)
        moved, why = EB.peer_runs([meta, (0, 0, 1, EB.SEAT_SAVE, 0, 0)], lambda: half, 1)
        assert moved is None and "layer 0: the block carries ['gs13_f32'] but not both exact sidecars" in why
        odd = _blocks(2, True)
        setattr(odd[0], fs[0], torch.zeros(5, 24, dtype=torch.uint8))
        moved, why = EB.peer_runs([meta, (0, 0, 1, EB.SEAT_SAVE, 0, 0)], lambda: odd, 1)
        assert moved is None and f"layer 0 field {fs[0]}: 24 B per expert on this card, 16 B in the record" in why
        monkeypatch.setattr(SE, "run_moves", lambda *a, **k: None)
        moved, why = EB.peer_runs([meta, (0, 0, 1, EB.SEAT_SAVE, 0, 0)], lambda: _blocks(2, True), 1)
        assert moved is None and "the swap engine did not take the job" in why
        assert jobs == []
    finally:
        host.release()


def test_the_3080s_executor_routes_buffer_runs_to_the_buffer_and_needs_no_pair_path_for_them(monkeypatch):
    seen = []
    monkeypatch.setattr(EB, "peer_runs", lambda runs, blocks_fn, job=0: (seen.append((list(runs), job)) or 4242, ""))
    lanes = SimpleNamespace(peer_seats=[], peer_why="the probe did not pass", write_cross=lambda *a: 1 / 0)
    fn = SD.peer_xput(lanes, [])
    runs = [(0, 0, 1, EB.SEAT_META, 0, 77), (3, 2, 5, EB.SEAT_SAVE, 0, 10)]
    assert fn(runs, 5) == (4242, "") and seen == [(runs, 5)]
    moved, why = fn(runs + [(3, 0, 1, 1, 4, 0)], 6)                                       # a run to another card on a card without the pair path: refused by name
    assert moved is None and "no 3080 <-> 3080 path" in why


def test_the_streams_store_takes_saved_experts_out_of_the_buffer_and_the_rest_from_the_store_it_had():
    b = _buf()
    try:
        b.assign(1, [(2, 0, 4), (2, 1, 5)])
        b.publish(1)
        b.blk.t[0:REC] = 4
        b.blk.t[STRIDE:STRIDE + REC] = 5
        calls = {"get": [], "after": [], "now": [], "pre": [], "ahead": []}
        inner = SimpleNamespace(get_many=lambda keys: (calls["get"].append(list(keys)) or [torch.full((REC,), 100 + e, dtype=torch.uint8) for _l, e in keys]),
                                release_after=lambda l, e, ev: calls["after"].append((l, e)), release_now=lambda l, e: calls["now"].append((l, e)),
                                ready_or_prefetch=lambda keys: calls["pre"].append(list(keys)), read_ahead=lambda keys: (calls["ahead"].append(list(keys)) or 3),
                                cached_layers=frozenset({9}))
        st = EB.EpBufStore(inner, lambda: b)
        recs = st.get_many([(2, 9), (2, 4), (2, 5), (3, 4)])
        assert [int(r[0]) for r in recs] == [109, 4, 5, 104] and calls["get"] == [[(2, 9), (3, 4)]]      # order kept, only the misses asked
        for k in [(2, 9), (2, 4), (2, 5), (3, 4)]:
            st.release_after(k[0], k[1], None)
        assert calls["after"] == [(2, 9), (3, 4)]                                                       # a buffer record is no ring slot
        st.ready_or_prefetch([(2, 4), (2, 9)])
        assert calls["pre"] == [[(2, 9)]] and st.read_ahead([(2, 5)]) == 0 and calls["ahead"] == []     # no file read is asked for what the buffer holds
        assert st.cached_layers == frozenset({9})                                                       # everything else is the inner store's
        assert b.stats["served"] == 2 and b.stats["served_bytes"] == 2 * b.rec_bytes
        b.release()
        assert [int(r[0]) for r in st.get_many([(2, 4)])] == [104]                                       # a released buffer serves nothing
        assert EB.EpBufStore(inner, lambda: None).get_many([(2, 4)])[0][0] == 104
    finally:
        b.release()


# -- the swap, two toy cards (the rig of test_formhp_pf2b_xput_1123, its ROWS api taught the buffer's seats) -----------------------------------------------

def _rig(refuse=(), peer_seats=(0, 1), n=64):
    g = XT._rig(peer_seats=peer_seats)
    eb = EB.EpBuf(n, STRIDE, REC, {"w": (0, REC)}, -1, episode=7)
    real_send = g.rows.host_send_xput
    seen = []

    def host_send_xput(control, live_map, tier, runs):
        buf_runs = [r for r in runs if EB.is_buf_seat(r[3])]
        if not buf_runs:
            return real_send(control, live_map, tier, runs)
        assert all(EB.is_buf_seat(r[3]) for r in runs), "a record mixes buffer runs and card runs"
        g.rows.n += 1
        got = PR.xput_decode(PR.xput_cells(tier, runs))
        card = {v: k for k, v in XT.TIER_OF_CARD.items()}[int(tier)]
        kinds = sorted({r[3] for r in got})
        what = "save" if EB.SEAT_SAVE in kinds else "load" if EB.SEAT_LOAD in kinds else "drop" if EB.SEAT_DROP in kinds else "meta"
        ok = (card, what) not in refuse
        if ok:
            for l, r0, cnt, seat, _dl, rec0 in got:
                for k in range(cnt):
                    view = eb.blk.t[(rec0 + k) * STRIDE:(rec0 + k) * STRIDE + REC] if seat in (EB.SEAT_SAVE, EB.SEAT_LOAD) else None
                    if seat == EB.SEAT_SAVE:
                        view.copy_(g.blocks[card][l].w[r0 + k])
                    elif seat == EB.SEAT_LOAD:
                        g.blocks[card][l].w[r0 + k].copy_(view)
        seen.append((card, what, sum(r[2] for r in got if r[3] in (EB.SEAT_SAVE, EB.SEAT_LOAD)), ok, EB.SEAT_META in kinds))
        g.rows.out[g.rows.n] = ok
        return None, g.rows.n

    g.rows.host_send_xput = host_send_xput
    released = []
    g.sw.epbuf_fn = lambda: eb if eb.alive else None
    g.sw.epbuf_release = lambda: (released.append(1), eb.release())
    g.eb, g.seen, g.released = eb, seen, released
    return g


def test_the_displaced_rows_go_into_the_buffer_before_anything_overwrites_them_and_come_back_from_it():
    g = _rig()
    try:
        g.sw.place()
        XT._pool_ok(g)
        saves = [x for x in g.seen if x[1] == "save"]
        assert [x[0] for x in saves] == [1, 2] and all(x[3] and x[4] for x in saves)                       # each card saved, the attach in the same record
        # every row of the 5090's layers that the placement overwrote or lent lies in the buffer, with the bytes it had BEFORE
        for cp in g.sw.plan.cards:
            other = set(XT.STAGE[2 if cp.card == 1 else 1])
            want = sorted((l, r) for l, _e, _l, r in cp.back if l not in other)
            assert sorted((l, r) for l, r, _rec in g.eb.rows[cp.card]) == want and len(want) == saves[cp.card - 1][2]
            for l, r, rec in g.eb.rows[cp.card]:
                assert torch.equal(g.eb.blk.t[rec * STRIDE: rec * STRIDE + REC], g.before[cp.card][l][r])
        # ... and the 5090's stream may take exactly these experts (layers 0, 1, 4, 5: the 5090's)
        assert g.eb.record(0, 0) is not None and g.eb.record(2, 2) is None and g.eb.record(3, 0) is None
        assert g.sw.saved == {1: True, 2: True} and g.sw.clock["saved_rows"] == sum(len(v) for v in g.eb.rows.values())
        n_ring = len(g.ring)
        g.sw.request_end()
        assert XT._live_same(g) and not g.sw.out
        assert [x[:2] for x in g.seen if x[1] in ("load", "drop")] == [(1, "load"), (2, "load"), (1, "drop"), (2, "drop")]
        assert g.ring[n_ring:] == [], "the ring was asked for a row although every displaced row lay in RAM or on the other card"
        assert g.sw.clock["back_ram"] == g.sw.clock["saved_rows"] and g.sw.clock["back_ring"] == 0
        assert g.released == [1] and not g.eb.alive                                                       # the buffer lived for this episode only
    finally:
        g.eb.release()


def test_a_refused_save_leaves_that_cards_rows_to_the_ring_and_serves_nothing_of_them():
    g = _rig(refuse=[(2, "save")])
    try:
        g.sw.place()
        XT._pool_ok(g)
        assert g.sw.saved == {1: True} and 2 not in g.eb.rows and g.eb.record(0, 2) is None and g.eb.record(0, 0) is not None
        n = len(g.ring)
        g.sw.request_end()
        assert XT._live_same(g)
        back = g.ring[n:]
        assert back and all(x[1] == 2 for x in back)                                                      # card 2 from the ring, card 1 from RAM
        assert [x[:2] for x in g.seen if x[1] == "load"] == [(1, "load")]
    finally:
        g.eb.release()


def test_a_refused_load_is_restored_from_the_ring():
    g = _rig(refuse=[(1, "load")])
    try:
        g.sw.place()
        n = len(g.ring)
        g.sw.request_end()
        assert XT._live_same(g)
        assert g.ring[n:] and all(x[1] == 1 for x in g.ring[n:])
        assert g.released == [1]
    finally:
        g.eb.release()


def test_without_a_buffer_or_with_one_that_is_too_small_the_swap_is_what_it_was(caplog):
    g = XT._rig()
    g.sw.place()
    n = len(g.ring)
    g.sw.request_end()
    assert XT._live_same(g) and len(g.ring) > n and "saved_rows" in g.sw.clock and g.sw.clock["saved_rows"] == 0
    g = _rig(n=3)                                                                                          # room for neither card's rows
    try:
        with caplog.at_level("INFO"):
            g.sw.place()
        assert "the episode buffer has no room for its" in caplog.text and g.sw.saved == {} and [x for x in g.seen if x[1] == "save"] == []
        g.sw.request_end()
        assert XT._live_same(g)
    finally:
        g.eb.release()


def test_the_buffer_is_made_in_the_background_and_a_failure_is_named_not_raised(caplog):
    made = EB.Prep(lambda: _buf(n=4, episode=21), episode=21)
    made.done.wait(10)
    b = made.get()
    assert b is not None and b.episode == 21 and os.path.exists(b.path)
    made.release()
    assert made.get() is None and not os.path.exists(b.path)
    with caplog.at_level("WARNING"):
        bad = EB.Prep(lambda: (_ for _ in ()).throw(MemoryError("cannot allocate")), episode=22)
        bad.done.wait(10)
    assert bad.get() is None and "MemoryError" in bad.why and "the buffer could not be made" in caplog.text
    bad.release()


def test_switch_and_seats(monkeypatch):
    assert sorted((EB.SEAT_LOAD, EB.SEAT_DROP, EB.SEAT_META, EB.SEAT_SAVE)) == [123, 124, 125, 126]
    assert all(EB.is_buf_seat(s_) for s_ in (123, 124, 125, 126)) and not EB.is_buf_seat(0) and not EB.is_buf_seat(1)
    monkeypatch.delenv(EB.ON_ENV)
    assert EB.mode() == "off" and EB.on() is False and EB.keep_on() is False      # (75) the default: made per episode it costs more than it brings
    for v, m in (("0", "off"), ("1", "episode"), ("episode", "episode"), ("keep", "keep"), ("KEEP", "keep")):
        monkeypatch.setenv(EB.ON_ENV, v)
        assert EB.mode() == m and EB.on() is (m != "off") and EB.keep_on() is (m == "keep")


def test_a_kept_buffer_is_made_once_reused_by_the_next_episode_and_never_dropped_by_a_return(monkeypatch, caplog):
    """(75) Z1C00: made per episode (7-8 s, the 5090 slowed meanwhile) the normal path finished the 60k request before the episode was ready."""
    monkeypatch.setenv(EB.ON_ENV, "keep")
    from flliper.srt import formhp_pf2b_exec as EX0

    monkeypatch.setitem(EX0._EPBUF_KEPT, "prep", None)
    EX, run = _run(monkeypatch)
    prep = run.lb_epbuf
    try:
        assert prep is not None and prep.done.wait(10) and EX._EPBUF_KEPT["prep"] is prep
        b = prep.get()
        b.assign(1, [(0, 0, 3)])
        b.publish(1)
        pb, _ = EB._peer_attach(b.token, "at the record")
        assert EB.peer_drop() is False and EB._PEER["buf"] is pb                    # a ROWS RETURN leaves a kept buffer mapped on the card
        run.swap = SimpleNamespace(out=False)
        EX._lb_epbuf_end(run, "after the put-back")
        assert run.lb_epbuf is None and b.alive and os.path.exists(b.path)           # the episode's end releases nothing
        run2 = SimpleNamespace(episode=77, plan=run.plan, swap=None)
        with caplog.at_level("INFO"):
            EX._lb_epbuf_begin(run2)
        assert run2.lb_epbuf is prep and run2.lb_epbuf.get() is b and b.episode == 77 and b.next == 0 and b.live == {} and b.rows == {}
        assert "the KEPT buffer stands" in caplog.text
        same, _ = EB._peer_attach(b.token, "at the record")
        assert same is pb                                                            # the card's mapping is the one it had: nothing registered again
        assert EB.peer_drop(force=True) is True                                      # only the host's DROP run takes it
    finally:
        EX._EPBUF_KEPT["prep"] = None
        prep.release()


# -- the executor's side: made at the cut, released only when the rows are back ----------------------------------------------------------------------------

def _run(monkeypatch, on=True):
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_swapbuild as SBD
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    T = np.zeros((6, 6), np.int64)
    T[:, :2], T[:, 2:4] = 1, 2
    cards = [c for c, r in P.RANKS.items() if r in (1, 2)]
    host = next(c for c, r in P.RANKS.items() if r == 0)
    by_rank = {P.RANKS[c]: c for c in cards}
    stages = [SimpleNamespace(card=host, l0=0, l1=2), SimpleNamespace(card=by_rank[1], l0=2, l1=3), SimpleNamespace(card=by_rank[2], l0=3, l1=4),
              SimpleNamespace(card=host, l0=4, l1=6)]
    monkeypatch.setitem(SBD._ING, "live_map", SimpleNamespace(host_tables=lambda: (T, T)))
    monkeypatch.setitem(SBD._ING, "tiers", {1: 1, 2: 2})
    monkeypatch.setitem(CS.FORM_SOURCE, "store", SimpleNamespace(stride=STRIDE, rec_bytes=REC + 8))
    monkeypatch.setitem(CS.FORM_SOURCE, "codec_fn", lambda l: SimpleNamespace(offsets={"w": (0, REC)}, fields=("w", "gs13"), exact_off=REC))
    if not on:
        monkeypatch.setenv(EB.ON_ENV, "0")
    run = SimpleNamespace(episode=31, plan=SimpleNamespace(stages=stages), swap=None)
    EX._lb_epbuf_begin(run)
    return EX, run


def test_the_executor_makes_the_buffer_at_the_cut_sized_by_the_tier_table(monkeypatch, caplog):
    with caplog.at_level("INFO"):
        EX, run = _run(monkeypatch)
    prep = run.lb_epbuf
    assert prep is not None and prep.done.wait(10)
    b = prep.get()
    try:
        assert b is not None and b.episode == 31 and b.stride == STRIDE and b.rec_bytes == REC + 8 and b.exact_off == REC
        assert b.n == int(16 * 1.02) + 16 and prep.nbytes == b.n * STRIDE                    # 2 cards x 2 experts x 4 layers of the 5090, + 2 % + 16
        assert "is being made in the background" in caplog.text and "MemAvailable" in caplog.text
        # rows still out: the end path must NOT take the buffer away (their only copy may lie in it)
        run.swap = SimpleNamespace(out=True)
        EX._lb_epbuf_end(run, "episode end")
        assert run.lb_epbuf is prep and b.alive
        run.swap.out = False
        with caplog.at_level("INFO"):
            EX._lb_epbuf_end(run, "after the put-back")
        assert run.lb_epbuf is None and not b.alive and not os.path.exists(b.path) and "the 5090's stream took 0 record(s)" in caplog.text
        EX._lb_epbuf_end(run)                                                                # again: nothing
    finally:
        prep.release()


def test_switched_off_or_without_a_form_store_there_is_no_buffer_and_nothing_raises(monkeypatch, caplog):
    from flliper.srt import formhp_pf2b_exec as EX0

    monkeypatch.setitem(EX0._EPBUF_KEPT, "said", False)
    with caplog.at_level("INFO"):
        EX, run = _run(monkeypatch, on=False)
        EX._lb_epbuf_begin(SimpleNamespace(episode=33, plan=run.plan, swap=None))
    assert run.lb_epbuf is None and caplog.text.count(f"no buffer ({EB.ON_ENV} is off") == 1      # named once per boot, with the reason
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    monkeypatch.setenv(EB.ON_ENV, "1")
    monkeypatch.setitem(CS.FORM_SOURCE, "store", None)
    run2 = SimpleNamespace(episode=32, plan=run.plan, swap=None)
    EX._lb_epbuf_begin(run2)
    assert run2.lb_epbuf is None
    EX._host_room_end(run2)                                                                   # the end path with no buffer, no sender: nothing raises


def test_a_stage_card_attaches_early_in_the_background_by_the_common_parents_token(monkeypatch):
    assert EB.default_token() == os.getppid()
    th = EB.peer_preattach(wait_s=5.0)                                 # the host has made nothing yet: the thread waits
    host = _buf(n=4, episode=41)                                       # ... now it has (token = the common parent's pid)
    try:
        th.join(10)
        pb = EB._PEER["buf"]
        assert pb is not None and pb.episode == 41 and pb.path == host.path and EB._PEER["early"] >= 1
        same, why = EB._peer_attach(host.token, "at the record")       # the record's META run then finds it attached
        assert same is pb and why == ""
        host.release()
        nxt = _buf(n=4, episode=42)                                    # the next episode's buffer: the old mapping goes, the new one comes
        try:
            got, _ = EB._peer_attach(nxt.token, "at the record")
            assert got is not pb and got.episode == 42 and EB._PEER["buf"] is got
        finally:
            nxt.release()
    finally:
        host.release()
    assert EB.peer_preattach(wait_s=0.2, token=987654321).join(5) is None and True   # nothing to find: nothing happens
    monkeypatch.setenv(EB.ON_ENV, "0")
    assert EB.peer_preattach() is None


def test_the_buffer_is_filled_by_the_kernel_first_and_registered_after_and_leaves_no_file():
    b = _buf(n=8, episode=51)
    assert os.path.getsize(b.path) == 8 * STRIDE and b.t_fill > 0 and b.t_reg > 0 and "[fill " in b.line()
    b.release()
    assert not os.path.exists(b.path)


def test_the_3080_uses_its_own_arena_blocks_the_ones_with_the_exact_sidecars(monkeypatch):
    """(71) Z1B96: "a block of this card does not fit the buffer's record layout (fields / widths / exact sidecars)" -- both saves refused, 0 rows in RAM:
    the executor had rebuilt the blocks from the layers (no sidecars); the card's own arena blocks (PeerSwapData.arenas.blocks) carry them."""
    seen = {}
    monkeypatch.setattr(EB, "peer_runs", lambda runs, blocks_fn, job=0: (seen.update(blocks=blocks_fn()) or 1, ""))
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    monkeypatch.setattr(nl.MarlinExpertBlock, "from_layer", classmethod(lambda cls, layer, fmt=None: ("rebuilt", layer)))
    fn = SD.peer_xput(SimpleNamespace(peer_seats=[], peer_why=""), [(0, SimpleNamespace(experts="L0"))])
    arena = ["arena block 0", "arena block 1"]
    assert fn([(0, 0, 1, EB.SEAT_SAVE, 0, 0)], 1, SimpleNamespace(arenas=SimpleNamespace(blocks=arena))) == (1, "") and seen["blocks"] is arena
    assert fn([(0, 0, 1, EB.SEAT_SAVE, 0, 0)], 1) == (1, "") and seen["blocks"] == {0: ("rebuilt", "L0")}      # no data plane (a test): the rebuilt ones
    # the cross write to the other 3080 takes the arena blocks too
    calls = []
    lanes = SimpleNamespace(peer_seats=[1], peer_why="", write_cross=lambda seat, job, items, blocks: (calls.append(blocks) or 10))
    assert SD.peer_xput(lanes, [])([(2, 5, 1, 1, 0, 40)], 3, SimpleNamespace(arenas=SimpleNamespace(blocks=arena))) == (10, "") and calls == [arena]


def test_a_card_lets_the_buffer_go_at_its_rows_return_record_or_no_record(monkeypatch):
    """(71) Z1B96: the refused save left the drop unsent -- both 3080s kept 22 GiB pinned, "No space left on device" for the next episode's buffer."""
    host = _buf(n=4, episode=61)
    try:
        pb, why = EB._peer_attach(host.token, "at the record")
        assert pb is not None and EB._PEER["buf"] is pb
        ended = []
        monkeypatch.setitem(PR._XPUT, "end", lambda: ended.append(EB.peer_drop()))
        monkeypatch.setitem(PR._ST, "lib", None)                                   # the RETURN itself is refused here (no pool in this test) -- the drop still ran
        cells = PR.rows_cells(1, {3: 0}, layerbound=True)
        PR.apply(cells, PR.OP_RETURN | (9 << 2), None, 1)
        assert ended == [True] and EB._PEER["buf"] is None
        assert EB.peer_drop() is False                                              # nothing left: nothing happens
    finally:
        host.release()


def test_the_end_tells_every_stage_card_to_drop_also_one_whose_save_was_refused():
    g = _rig(refuse=[(1, "save"), (2, "save")])
    try:
        g.sw.place()
        assert g.sw.saved == {} and g.eb.cards == {}
        g.sw.request_end()
        assert XT._live_same(g)
        assert sorted(x[0] for x in g.seen if x[1] == "drop") == [1, 2] and g.released == [1]
    finally:
        g.eb.release()


def test_a_3080_without_exact_sidecars_saves_its_fields_and_the_host_writes_the_exact_pair(monkeypatch, tmp_path):
    """(72) Z1B96 / Z1B97: "save: a block of this card does not fit the buffer's record layout (fields / widths / exact sidecars)" -- 0 rows saved in four
    episodes. A 3080's arena block has NO exact sidecar; the pair is the expert's and comes from the form file's table, read once per boot."""
    jobs = _emulate(monkeypatch)
    fs = SD._fields()
    offsets = {f: (i * 16, 16) for i, f in enumerate(fs)}
    ex = len(fs) * 16
    L_, E_ = 3, 6
    # a form file: every record's exact pair = (layer + 1, expert + 0.5)
    form = tmp_path / "form.bin"
    data_off = 4096
    raw = bytearray(data_off + L_ * E_ * STRIDE)
    for l in range(L_):
        for e in range(E_):
            o = data_off + (l * E_ + e) * STRIDE + ex
            raw[o:o + 8] = np.asarray([l + 1.0, e + 0.5], np.float32).tobytes()
    form.write_bytes(bytes(raw))
    tab = EB.exact_table(str(form), data_off, STRIDE, L_, E_, ex)
    assert tab.shape == (L_, E_, 2) and tab[2, 4].tolist() == [3.0, 4.5]
    assert EB.exact_table(str(form), data_off, STRIDE, L_, E_, ex) is tab                    # once per boot
    host = EB.EpBuf(8, STRIDE, ex + 8, offsets, ex, episode=71, exact=tab)
    try:
        blocks = _blocks(3, False)                                                           # the 3080: fields only
        want = {l: {k: v.clone() for k, v in vars(b).items()} for l, b in blocks.items()}
        rows = host.assign(1, [(0, 1, 4), (2, 3, 5)])                                        # (layer, row, expert)
        moved, why = EB.peer_runs([(0, 0, 1, EB.SEAT_META, 0, host.token)] + [(l, r, 1, EB.SEAT_SAVE, 0, rec) for l, r, rec in rows], lambda: blocks, 1)
        assert why == "" and moved == 2 * len(fs) * 16 and jobs[-1][0] == "epbuf_save"
        assert host.record(0, 4) is None                                                     # not published yet
        host.publish(1)
        assert host.stats["exact_written"] == 2
        r = host.record(2, 5)
        assert r is not None and r[ex:ex + 8].view(torch.float32).tolist() == [3.0, 5.5]     # the pair of expert (2, 5), from the table
        for f in fs:
            assert r[offsets[f][0]: offsets[f][0] + 16].tolist() == want[2][f][3].tolist()   # the fields, from the card
        for b in blocks.values():
            for v in vars(b).values():
                v.zero_()
        moved, why = EB.peer_runs([(l, r_, 1, EB.SEAT_LOAD, 0, rec) for l, r_, rec in rows], lambda: blocks, 2)
        assert why == "" and all(torch.equal(vars(blocks[l])[f][r_], want[l][f][r_]) for l, r_, _rec in rows for f in fs)
    finally:
        host.release()


# -- (73) the shared form ring before the file reader -------------------------------------------------------------------------------------------------------

class _Ring:
    """formhp_formstore.FormStore as the stream's store sees it: lru / inflight / lock, get_many of a hit, the releases, prefetch + keep."""

    def __init__(self, have=(), slots=8, known=None):
        import threading as _th

        self.lock = _th.Lock()
        self.lru = {k: i for i, k in enumerate(have)}
        self.inflight = {}
        self.n_slots = slots
        self.keep = frozenset()
        self.known = known
        self.got, self.after, self.now, self.started = [], [], [], []

    def has(self, l, e):
        return self.known is None or (l, e) in self.known

    def get_many(self, keys):
        self.got.append(list(keys))
        return [torch.full((REC,), 200 + e, dtype=torch.uint8) for _l, e in keys]

    def release_after(self, l, e, ev):
        self.after.append((l, e))

    def release_now(self, l, e):
        self.now.append((l, e))

    def prefetch(self, keys, limit=None):
        free = self.n_slots - len(self.lru)
        take = list(keys)[:max(0, free)]
        for k in take:
            self.lru[k] = len(self.lru)
        self.started += take
        return len(take)

    def set_keep(self, keys):
        self.keep = frozenset(keys)


def test_what_lies_in_the_ring_now_comes_from_the_ring_before_the_file_reader_is_asked():
    """(73) Z1B98: 17.0 s of a 33.7 s episode were the file reader's get (50.5 GiB at 3.0 GiB/s) -- while the CPU tier's experts lay in the pinned ring."""
    ring = _Ring(have=[(2, 7), (2, 8)])
    ring.inflight[(2, 8)] = object()                                     # still being read in the background: not taken (the reader serves it)
    asked = []
    inner = SimpleNamespace(get_many=lambda keys: (asked.append(list(keys)) or [torch.full((REC,), 100 + e, dtype=torch.uint8) for _l, e in keys]),
                            release_after=lambda l, e, ev: asked.append(("after", l, e)), release_now=lambda l, e: asked.append(("now", l, e)))
    b = _buf()
    try:
        b.assign(1, [(2, 0, 4)])
        b.publish(1)
        b.blk.t[0:REC] = 4
        st = EB.EpBufStore(inner, lambda: b, ring=ring)
        recs = st.get_many([(2, 9), (2, 7), (2, 4), (2, 8)])
        assert [int(r[0]) for r in recs] == [109, 207, 4, 108]           # reader, ring, buffer, reader -- in the order asked
        assert ring.got == [[(2, 7)]] and asked == [[(2, 9), (2, 8)]]
        for k in [(2, 9), (2, 7), (2, 4), (2, 8)]:
            st.release_after(k[0], k[1], "ev")
        assert ring.after == [(2, 7)] and asked[1:] == [("after", 2, 9), ("after", 2, 8)]   # each record released where it came from
        assert st.counts == {"buffer": 1, "ring": 1, "inner": 2} and "form ring 1 (25 %)" in st.sources_line()
        assert st._rest([(2, 7), (2, 9), (2, 4)]) == [(2, 9)]             # no hint is asked for what the buffer or the ring holds
    finally:
        b.release()
    plain = EB.EpBufStore(inner, lambda: None)                           # no ring given (the stream reads the shared ring itself): as before
    assert int(plain.get_many([(2, 7)])[0][0]) == 107


def test_the_rings_free_slots_take_what_no_marlin_card_holds_of_the_5090s_layers():
    T = np.zeros((4, 6), np.int64)                                       # tiers: 0 = 5090, 1 / 2 = 3080s, 3 = a V100, 9 = CPU
    T[:, 1], T[:, 2], T[:, 3], T[:, 4], T[:, 5] = 1, 2, 3, 3, 9
    ring = _Ring(have=[(0, 5)], slots=6)                                 # 5 slots free; (0, 5) is in the ring already
    keys = EB.ring_prefetch(ring, T, [0, 1, 3], [0, 1, 2], skip_layers=[0])
    assert keys == [(1, 3), (1, 4), (1, 5), (3, 3), (3, 4)]              # the layers the reader does not warm first; never a Marlin card's expert
    assert ring.started == keys and (0, 3) not in ring.lru               # the warmed layer comes last and found no slot
    assert EB.ring_prefetch(_Ring(slots=0), T, [0], [0, 1, 2]) == []     # a full ring: nothing started, nothing claimed


# -- formhp-pf2b-fillahead-1124 (115): the stage cards' ring fills are read into the ring before the LEND ------------------------------------------------
class _EvictRing(_Ring):
    """A ring whose prefetch takes free slots, then the oldest record that is not kept (FormStore.prefetch); the keep it saw at each call is noted."""

    def __init__(self, have=(), slots=8):
        super().__init__(have, slots)
        self.keep_at_prefetch = []

    def prefetch(self, keys, limit=None):
        self.keep_at_prefetch.append(self.keep)
        n = 0
        for k in list(keys)[: (len(keys) if limit is None else int(limit))]:
            if k in self.lru:
                continue
            if len(self.lru) >= self.n_slots:
                victim = next((v for v in self.lru if v not in self.keep and v not in self.started), None)     # a slot being read is no victim
                if victim is None:
                    break
                del self.lru[victim]
            self.lru[k] = len(self.lru) + 1000 + n
            self.started.append(k)
            n += 1
        return n


def _fill_tiers():
    import numpy as np

    # 4 layers x 6 experts; layers 0-1 are the 5090's (tier 0 = host), layers 2-3 the stage cards' (tiers 1, 2); tiers 4 / 5 = a V100 / the CPU tier
    T = np.array([[0, 0, 1, 2, 4, 5],
                  [0, 1, 1, 4, 5, 5],
                  [1, 1, 2, 4, 5, 0],
                  [2, 2, 1, 5, 4, 4]])
    return T


def test_115_the_fill_records_are_read_ahead_and_the_5090s_records_are_never_the_victims():
    T = _fill_tiers()
    stream = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]          # the 5090's layers: everything not on the 5090
    fill = [(2, 3), (2, 4), (3, 3), (3, 4), (3, 5)]                                              # the stage layers: on no card of the episode
    assert EB.ring_candidates(T, [2, 3], [0, 1, 2]) == fill and EB.ring_candidates(T, [0, 1], [0]) == stream
    # a ring with room for both: every fill record is read, nothing of the stream leaves
    ring = _EvictRing(have=stream[:6] + [(3, 0), (2, 0)], slots=14)
    ring.keep = frozenset({(3, 0)})
    assert EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (5, 5, 5)
    assert all(k in ring.lru for k in fill + stream[:6]) and ring.keep == frozenset({(3, 0)})   # the keep is the lend's again after the call
    assert ring.keep_at_prefetch == [frozenset({(3, 0)}) | frozenset(stream[:6])]
    # a second episode: they lie in the ring -- no read, no keep change
    assert EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (0, 5, 0) and len(ring.keep_at_prefetch) == 1
    # a ring too small for both, the rule of (115) (the switch off): only what is neither kept nor the stream's goes -- the rest of the fill
    # stays with the file
    small = _EvictRing(have=stream[:6] + [(3, 0), (2, 0)], slots=8)
    small.keep = frozenset({(3, 0)})
    started, want, missing = EB.fill_ahead(small, T, [2, 3], [0, 1, 2], [0, 1], [0], give=False)
    assert (started, want, missing) == (1, 5, 5)                                                  # one slot: (2, 0), a record nobody needs
    assert all(k in small.lru for k in stream[:6]) and (3, 0) in small.lru and (2, 0) not in small.lru
    assert EB.FILL_LAST == {"given": 0, "free": 0, "others": 1}


def test_164_the_streams_last_needed_records_make_room_for_the_fill(monkeypatch):
    """Z1C60: "FILL ahead: 3243 record(s) ..., 2205 of them not in the ring -- 407 read(s) started" -- the other 1798 were read from the
    file at the placement, over the ring's OLDEST records: the stream records of the first layers. Now every missing fill record is read ahead,
    and the stream records the pass needs last make room (the warmed layers, then the highest ones)."""
    T = _fill_tiers()
    stream = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]
    fill = [(2, 3), (2, 4), (3, 3), (3, 4), (3, 5)]
    monkeypatch.delenv(EB.FILL_GIVE_ENV, raising=False)
    small = _EvictRing(have=stream[:6] + [(3, 0), (2, 0)], slots=8)      # 6 stream records, one kept record of a lend, one nobody needs
    small.keep = frozenset({(3, 0)})
    assert EB.fill_ahead(small, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (5, 5, 5), "every missing fill record is read ahead"
    assert EB.FILL_LAST == {"given": 4, "free": 0, "others": 1}
    assert all(k in small.lru for k in fill) and (3, 0) in small.lru and small.keep == frozenset({(3, 0)})
    assert [k for k in stream[:6] if k in small.lru] == stream[:2], "the stream's FIRST-needed records stay; its last-needed ones made room"
    assert small.keep_at_prefetch == [frozenset({(3, 0)}) | frozenset(stream[:2])]
    # the layers the stream's own reader warms are read last by it -- they go first
    warm = _EvictRing(have=stream[:6] + [(3, 0), (2, 0)], slots=8)
    warm.keep = frozenset({(3, 0)})
    assert EB.ring_candidates(T, [0, 1], [0], skip_layers=[0]) == stream[4:] + stream[:4]
    EB.fill_ahead(warm, T, [2, 3], [0, 1, 2], [0, 1], [0], skip_layers=[0])
    assert [k for k in stream[:6] if k in warm.lru] == stream[4:6], "layer 0 is warmed (served from the page cache): its records made room"
    # a fill record that lies in the ring is never the victim of another one's read
    part = _EvictRing(have=stream[:5] + [fill[0], (3, 0)], slots=7)
    part.keep = frozenset({(3, 0)})
    assert EB.fill_ahead(part, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (4, 5, 4) and fill[0] in part.lru and all(k in part.lru for k in fill)
    assert EB.FILL_LAST["given"] == 4 and [k for k in stream[:5] if k in part.lru] == stream[:1]
    # the switch: 0 = the rule of (115)
    monkeypatch.setenv(EB.FILL_GIVE_ENV, "0")
    off = _EvictRing(have=stream[:6] + [(3, 0), (2, 0)], slots=8)
    off.keep = frozenset({(3, 0)})
    assert EB.fill_ahead(off, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (1, 5, 5) and all(k in off.lru for k in stream[:6])


def test_115b_fill_records_already_in_the_ring_become_its_newest():
    """Z1C39: few fill records were missing at the swap's build, yet the fill ran at the file's rate -- a lend between the build and the LEND
    had read its victims over the ring's oldest records: the fill records of the episode before."""
    import collections

    T = _fill_tiers()
    fill = [(2, 3), (2, 4), (3, 3), (3, 4), (3, 5)]
    ring = _EvictRing(slots=12)
    ring.lru = collections.OrderedDict((k, i) for i, k in enumerate(fill + [(0, 2), (0, 3), (9, 9)]))     # the fill records are the OLDEST
    assert EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0]) == (0, 5, 0)
    assert list(ring.lru)[:3] == [(0, 2), (0, 3), (9, 9)] and list(ring.lru)[3:] == fill                    # ... now the newest
    # a lend's prefetch of three victims' records takes the oldest that are not kept: none of the fill records
    ring.n_slots = len(ring.lru)
    ring.prefetch([(7, 1), (7, 2), (7, 3)])
    assert all(k in ring.lru for k in fill)


def test_220_fill_ahead_asks_for_the_marlin_stage_cards_only(monkeypatch):
    """Z1D24, five cards: "FILL ahead: 785 record(s) ... 0 of them not in the ring" and then "FILL card=rank1 ... rows=1749 ...
    gib_s=2.19", "SWITCH place ... ring 2112.7" -- the caller named the V100 stage cards among the holders, so the 2252 records of the experts
    the V100 hold (in THEIR form) were never read ahead and came from the file in the seam. The WHERE line's figures of that episode, card 1:
    own=1221 peer2=1222 peer4=654 cpu=643 peer3=452 host=416."""
    st = [SimpleNamespace(card="5090", l0=0, l1=26), SimpleNamespace(card="v100b", l0=26, l1=27), SimpleNamespace(card="3080a", l0=27, l1=36),
          SimpleNamespace(card="v100a", l0=36, l1=39), SimpleNamespace(card="3080b", l0=39, l1=48)]
    stage = [s for s in st if s.card != "5090"]
    v100 = frozenset({"v100a", "v100b"})
    marlin, other = EB.fill_ahead_cards(stage, v100)
    assert [s.card for s in marlin] == ["3080a", "3080b"] and [s.card for s in other] == ["v100b", "v100a"]
    # the three-card form is what it was: nothing to leave out
    assert [s.card for s in EB.fill_ahead_cards([s for s in stage if s.card not in v100], v100)[0]] == ["3080a", "3080b"]
    # one layer of card 1 with the device's holders: tiers host 0, 3080a 1, 3080b 2, v100a 4, v100b 5, the CPU 9
    row = np.array([1] * 1221 + [2] * 1222 + [5] * 654 + [9] * 643 + [4] * 452 + [0] * 416, dtype=np.int64)
    T = np.stack([row, row])
    assert len(EB.ring_candidates(T, [0], [0, 1, 2, 4, 5])) == 643            # before: the V100 counted as holders -- only the CPU tier's were read ahead
    want = EB.ring_candidates(T, [0], [0, 1, 2])                              # (220): the holders are the cards that can GIVE a Marlin record
    assert len(want) == 654 + 643 + 452 == 1749                               # = "FILL card=rank1 ... rows=1749" of that episode
    # the switch: 0 = every stage card is a holder again
    monkeypatch.setenv(EB.FILL_MARLIN_ENV, "0")
    assert EB.fill_marlin_on() is False and len(EB.fill_ahead_cards(stage, v100)[0]) == 4 and EB.fill_ahead_cards(stage, v100)[1] == []


# -- formhp-ring-again-1129 (356): the episode's users name what they ask for again; its end makes those records the ring's newest -----------------------
class _AgainRing(_EvictRing):
    def __init__(self, have=(), slots=8):
        super().__init__(have, slots)
        self.noted, self.touched = {}, 0

    def remember(self, part, keys):
        self.noted[part] = list(keys)
        return len(self.noted[part])

    def touch_again(self):
        self.touched += 1
        n = sum(len(v) for v in self.noted.values())
        return n, sum(1 for v in self.noted.values() for k in v if k in self.lru)


def test_356_the_fill_and_the_stream_name_their_records_and_the_give_back_touches_them():
    T = _fill_tiers()
    stream = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]
    fill = [(2, 3), (2, 4), (3, 3), (3, 4), (3, 5)]
    ring = _AgainRing(have=stream[:4], slots=16)
    EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0])
    assert ring.noted["fill"] == fill
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [0])
    assert ring.noted["stream"] == stream and ring.touched == 0
    assert EB.ring_give_back(ring, keys, dropped) == 0
    assert ring.touched == 1
    assert EB.AGAIN_LAST == {"remembered": len(fill) + len(stream), "in_ring": len(fill) + len(stream)}


def test_356_a_ring_without_the_two_methods_is_served_as_before():
    T = _fill_tiers()
    ring = _EvictRing(have=[(0, 2)], slots=16)
    EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0])
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [0])
    assert EB.ring_give_back(ring, keys, dropped) == 0
    assert EB.AGAIN_LAST == {"remembered": 0, "in_ring": 0}


def test_356_a_failing_note_or_touch_never_reaches_the_episode():
    T = _fill_tiers()

    class _Bad(_EvictRing):
        def remember(self, part, keys):
            raise RuntimeError("x")

        def touch_again(self):
            raise RuntimeError("y")

    ring = _Bad(have=[(0, 2)], slots=16)
    EB.fill_ahead(ring, T, [2, 3], [0, 1, 2], [0, 1], [0])
    keys, dropped = EB.ring_take_over(ring, T, [0, 1], [0])
    assert EB.ring_give_back(ring, keys, dropped) == 0


def test_356_the_put_backs_read_ahead_names_its_records():
    noted = {}

    class _Store:
        lock = None                      # no lru / lock: the read-ahead itself is left out, the note is made before it

        def remember(self, part, keys):
            noted[part] = list(keys)

    sw = SimpleNamespace(back_keys=lambda: [(4, 1), (5, 2)], _ring=lambda: (None, _Store()), clock={})
    assert LS.LayerSwap.back_ahead(sw) == (2, 0, 0)
    assert noted == {"back": [(4, 1), (5, 2)]}
