# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND), the card's side on real EXL3 rows: a partner's cold share stages in the last rows of a few layers of its own arena and computes the same as from fresh memory;
who lives there is known by the card's own commits. CPU, small one-matrix experts of the 422B's form."""

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch
from test_formhp_exl3_onematrix_1222 import H, I, ckpt  # noqa: F401  (the synthetic checkpoint: the format and its one-matrix kind)
from test_formhp_peer_ring_line_1225 import L, MIB, RING, executor, one_pass, world  # noqa: F401  (RAM rows of real experts, a card's executor, a prefill round over it)

from flliper.srt import formhp_peer_vram as PV
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_lent_stage as LS
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

OWN, TIER, SEAT = 5, 1, 0                               # the card's own experts a layer


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    monkeypatch.setattr(PV, "_P", dict(PV._P))
    monkeypatch.delenv("FLLIPER_FORMHP_PARTNER_LEND_RING", raising=False)
    monkeypatch.delenv(PV.RING_AIR_ENV, raising=False)


def _arena(tails, seed=100):
    """{layer: the module stand-in of a card, its fields born in one allocation}: OWN rows of its own and the lent ones behind, all of them full of somebody's bytes."""
    keep = []

    def alloc(size):
        t = torch.zeros(size, dtype=torch.uint8)
        keep.append(t)
        return (int(t.data_ptr()), 0, size), t

    mods = CP.born_library(range(L), lambda l: [(f, (OWN + (tails[l][1] if l in tails else 0), *s), dt) for f, (s, dt) in XA.field_shapes(H, I, 3, 3).items()], world=5, alloc=alloc)
    g = torch.Generator().manual_seed(seed)
    for m in mods.values():
        m._formhp_direct_arena.buf.copy_(torch.randint(0, 256, m._formhp_direct_arena.buf.shape, generator=g, dtype=torch.uint8))
    return mods


def _card(w, v100=False, tails=None):
    """(executor, its lent stage, the arena, control): a 3080, or a V100 with its own converter -> three buffers."""
    ex = executor(w, v100, seat=SEAT)
    tails = ({l: (OWN, RING + 1) for l in ((0, 1, 3) if v100 else (0, 2))}) if tails is None else tails
    mods, ctl, data = _arena(tails), NS(commit_note=None), NS(_shadow={})
    tm = NS(tier_of=torch.full((L, 32), 3), slot_of=torch.full((L, 32), -1))
    st = LS.attach(ex, data, ctl, TIER, mods, tails, tm)
    return ex, st, mods, ctl


def _rows(mods, l, a, b):
    """[(from, to)] the addresses of rows a to b - 1 of layer l, a pair a field."""
    ar = mods[l]._formhp_direct_arena
    return [(int(ar.buf.data_ptr()) + off + a * per, int(ar.buf.data_ptr()) + off + b * per) for off, per, _n in (ar.layout.fields[f] for f in XA.FIELDS)]


def _bytes(mods, tails, lent):
    """The arena's bytes inside (``lent``) or outside the lent rows."""
    out = []
    for l, m in mods.items():
        a = m._formhp_direct_arena
        mark = torch.zeros(a.buf.shape[0], dtype=torch.bool)
        for off, per, n in a.layout.fields.values():
            if l in tails:
                mark[off + tails[l][0] * per: off + n * per] = True
        out.append(a.buf[mark if lent else ~mark].clone())
    return out


@pytest.mark.parametrize("v100", [False, True])
def test_a_window_computes_the_same_from_the_lent_rows(world, v100):
    plain, _none, _m, _c = _card(world, v100, tails={})
    ex, st, mods, _ctl = _card(world, v100)
    tails = {a.layer: (a.first, a.rows) for a in st.areas}
    assert _none is None and plain.lent is None and ex.lent is st and st.cap == RING and st.bufs == ex.blobs == (3 if v100 else 2)
    before, lent0 = _bytes(mods, tails, False), _bytes(mods, tails, True)
    ex._third_buf = lambda layer, n: pytest.fail("a third buffer in the free memory")
    for seed in (1, 2):
        (a, _), (b, at) = one_pass(plain, seed), one_pass(ex, seed)
        assert all(torch.equal(x, y) for x, y in zip(a, b)) and float(a[0].abs().max()) > 0
        mine = [r for l, (f, n) in tails.items() for r in _rows(mods, l, f, f + n)]
        for l in range(L):                                      # every staged field of every layer lies in lent rows; a V100's always in the third layer's, one piece a field
            assert all(any(lo <= p < hi for lo, hi in mine) for p in at[l].values())
            if v100:
                assert at[l] == at[0] == {f: lo for f, (lo, _hi) in zip(XA.FIELDS, _rows(mods, 3, OWN, OWN + RING + 1))}
    assert st.n == {"rounds": 2, "small": 0, "held": 0, "guard": 0} and getattr(ex, "_bufs", None) in (None, [None, None])      # nothing out of the free memory
    assert all(torch.equal(x, y) for x, y in zip(before, _bytes(mods, tails, False)))                                # and not a byte beside the lent rows
    assert not all(torch.equal(x, y) for x, y in zip(lent0, _bytes(mods, tails, True)))
    assert ex.clock.stage_mib == 0.0 and plain.clock.stage_mib > 0.0                                                  # the round's price has no staging in it


def _live(ex, st, ctl, l, e, row, tier=TIER):
    ctl.commit_note(np.array([[l, e, tier, row, 0]], np.int32))


def test_somebody_in_the_rows_means_a_small_ring_in_the_free_memory(world, caplog):
    a, _ = one_pass(_card(world, tails={})[0], 3, PC.SMALL_RING)
    ex, st, mods, ctl = _card(world)
    tails = {a.layer: (a.first, a.rows) for a in st.areas}
    row = world.share.stats[1 + SEAT]
    mib = sum(sum(hi - lo for lo, hi in _rows(mods, l, f, f + n)) for l, (f, n) in tails.items()) / MIB
    assert row[PC.ST_CAP] == RING and row[PC.ST_PV_POOL] == pytest.approx(mib) == PV.lent_mib() and row[PC.ST_PV_LENT_N] == 0
    assert PV._staging_ahead_bytes(row, PC) == 0                             # the next round takes nothing out of the free memory: its cache is no reason to trim
    PV._P.update(last_free=600, last_ret=0)
    _live(ex, st, ctl, 2, 7, OWN + 3)                                       # the commit itself says so on the board
    assert not st.vacant() and row[PC.ST_CAP] == PC.SMALL_RING and row[PC.ST_PV_POOL] == 0.0 == PV.lent_mib()
    assert PV._staging_ahead_bytes(row, PC) == int(PC.SMALL_RING * PV._P["sblob"] * MIB)
    lent0 = _bytes(mods, tails, True)
    with caplog.at_level("INFO"):
        b, _ = one_pass(ex, 3, PC.SMALL_RING)
    assert "1 experts live there" in caplog.text and st.n["small"] == 1 and row[PC.ST_PV_LENT_N] == 0
    assert all(torch.equal(x, y) for x, y in zip(a, b)) and all(torch.equal(x, y) for x, y in zip(lent0, _bytes(mods, tails, True)))
    per = 2 * world.share.expert_bytes_max / MIB
    assert ex.clock.stage_mib == pytest.approx(PC.SMALL_RING * per)            # two buffers of four, not of a full ring
    _live(ex, st, ctl, 2, 7, 9, tier=3)                                       # home again
    assert st.vacant() and row[PC.ST_CAP] == RING and row[PC.ST_PV_POOL] == pytest.approx(mib)
    one_pass(ex, 4)
    assert st.n["rounds"] == 1 == row[PC.ST_PV_LENT_N]


def test_the_small_ring_is_what_the_memory_above_the_hard_line_carries(world):
    ex, st, _mods, ctl = _card(world)
    _live(ex, st, ctl, 0, 7, OWN)
    row, sblob, (a, b, _src) = world.share.stats[1 + SEAT], PV._P["sblob"], PV.room_line()
    for spare, want in ((10.0, PC.SMALL_RING), (2.5, 2), (0.2, 1), (-50.0, 1)):
        PV._P.update(last_free=PV.hard_line_mib() + a + b * PV._P["sub"] + spare * sblob, last_ret=0)
        ex.publish_room()
        assert row[PC.ST_CAP] == want


def test_a_running_server_can_be_told_a_smaller_ring(world, monkeypatch):
    ex, st, _mods, _ctl = _card(world)
    row = world.share.stats[1 + SEAT]
    for asked, want in (("peer:3,v100:1", 3), ("peer:0", 1), ("peer:50", RING), ("v100:2", RING), ("", RING)):
        monkeypatch.setenv("FLLIPER_FORMHP_PARTNER_LEND_RING", asked)
        ex.publish_room()                                              # (every round start)
        assert row[PC.ST_CAP] == want == st.cap and st.built == RING and row[PC.ST_PV_POOL] > 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PARTNER_LEND_RING", "peer:3,v100:1")
    v, sv, *_ = _card(world, v100=True)
    assert sv.cap == 1 and sv.built == RING and world.share.stats[1 + SEAT, PC.ST_CAP] == 1


def test_the_ring_is_on_the_board_before_the_room(world):
    """The host takes the room's column for "the rows are the card's own" and reads the ring then."""
    ex, st, _mods, ctl = _card(world)
    seen = []

    class Row:
        def __setitem__(self, i, v):
            seen.append(i)

    ex.share = NS(stats={1 + SEAT: Row()}, expert_bytes_max=1)
    ex.publish_room()
    assert seen.index(PC.ST_CAP) < seen.index(PC.ST_PV_LENT_N) < seen.index(PC.ST_PV_POOL)


def test_more_than_the_ring_on_the_board_goes_to_a_buffer_of_its_own(world):
    ex, st, _mods, _ctl = _card(world, tails={0: (OWN, 5), 2: (OWN, 5)})
    assert st.cap < RING
    ex.stage_copy(0, list(range(RING)))
    assert any(b is not None for b in ex._bufs) and st.n["rounds"] == 1


def test_a_record_of_the_host_reaches_the_card_s_book_before_its_ack(world):
    """The real control channel: note_cells stands behind the map and in front of the ack the host reads."""
    from test_formhp_einecode_r3b_commit_1112 import _digest_after, _world

    from flliper.srt.layers.moe import formhp_control as ctl
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    ex, st, _mods, _ctl = _card(world)
    tabs = np.full((L, 16), 3, np.uint8), np.full((L, 16), -1, np.int16), np.zeros((L, 16), np.int32)
    tm = ExpertTierMap(*(torch.from_numpy(t.copy()) for t in tabs), device="cpu")
    host, pc = _world(*tabs, tier_map=tm)
    order = []
    ack = pc._ack
    pc._ack = lambda *a, **k: (order.append(("ack", len(st.occ))), ack(*a, **k))[1]
    pc.commit_note = lambda cells: (order.append(("note", int(tm.tier_of[2, 7]))), st.note_cells(cells))
    cells = np.array([[2, 7, TIER, OWN + 1, -1]], np.int32)
    host.send(cells, _digest_after(tabs, cells), kind=ctl.KIND_COMMIT, job=7)
    assert pc.apply_pending() == 1
    assert order == [("note", TIER), ("ack", 1)] and st.occ == {(2, OWN + 1): 7} and world.share.stats[1 + SEAT, PC.ST_PV_POOL] == 0.0


def test_the_first_staged_byte_waits_for_the_rounds_that_read_the_experts(world, monkeypatch):
    """On a card: an event behind the last round before the flip, waited for once by the stream the staged bytes come on; the loads wait for the pass's last launch."""
    ex, st, _mods, ctl = _card(world)
    made = []

    def event(behind=None):
        made.append(NS(behind=behind, done=False, query=lambda i=len(made): made[i].done))
        return made[-1]

    monkeypatch.setattr(st, "_event", event)
    _live(ex, st, ctl, 0, 7, OWN)
    assert not made                                                    # somebody came: nobody read the rows before
    _live(ex, st, ctl, 0, 7, 1, tier=3)
    waited = []
    copies = NS(wait_event=waited.append)
    assert st.gone is made[0] and st.enter()
    st.order(copies)
    st.order(copies)
    assert waited == [made[0]]
    st.leave(copies)
    assert st.left is made[1] and made[1].behind is copies
    load = NS(layer=0, dst_row=OWN + 2)
    assert st.hold(load) and not st.hold(NS(layer=0, dst_row=1))
    made[1].done = True
    assert not st.hold(load)


def test_the_lane_is_tied_to_the_rows_by_the_first_round_that_asks(world, monkeypatch):
    """The lane attaches at some round boundary of its own (formhp_bufswap_peer), before or behind the stage. MUTANT (tied at the attach only): the loads never ask."""
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP

    ex, st, _mods, _ctl = _card(world)
    lane = NS(inflight=[], next_seq=1, seat=0, hold=None, board=NS(head=lambda seat: 1, read=lambda seat, q: NS(layer=0, dst_row=OWN + 1)))
    monkeypatch.setitem(BP._PEER, id(st.data), False)                   # a card whose lane could not attach
    assert st.enter() and st.loader is None
    st.leave()
    monkeypatch.setitem(BP._PEER, id(st.data), NS(loader=lane))
    assert not st.enter() and "ordered" in st.why and lane.hold == st.hold
    st.leave()
    lane.next_seq = 2
    assert st.enter() and lane.hold(NS(layer=0, dst_row=OWN)) and not lane.hold(NS(layer=1, dst_row=OWN))
    st.leave()
    st.data._shadow[(2, 9)] = OWN + 4                                   # landed, not switched
    assert not st.enter() and "waits there for his switch" in st.why
    st.leave()
    st.data._shadow[(2, 9)] = OWN - 1
    assert st.enter()


def test_whenever_a_load_and_a_pass_meet_the_card_says_so(world, caplog):
    """What the proof on the device counts. An expert that lives there is no such case (a short prompt leaves him)."""
    ex, st, _mods, ctl = _card(world)
    st.data._shadow[(2, 9)] = OWN + 4
    with caplog.at_level("INFO"):
        st.enter(), st.enter(), st.leave()
        st.data._shadow.clear()
        st.enter()
        for _ in range(3):                                                 # (the lane asks at every poll)
            assert st.hold(NS(layer=0, dst_row=OWN, seq=4)) and st.hold(NS(layer=0, dst_row=OWN + 1, seq=5))
        st.leave()
        _live(ex, st, ctl, 0, 7, OWN)
        st.enter(), st.leave()
    said = [r.getMessage() for r in caplog.records if " GUARD tier=1 #" in r.getMessage()]
    assert len(said) == 2 == st.n["guard"] and st.n["held"] == 2 and "waits there for his switch" in said[0] and "2 load(s) waited for the pass" in said[1]


def test_a_card_that_cannot_stage_there_says_so_and_stays_as_it_was(world, caplog):
    ex = PC.PeerColdExecutor(world.share, SEAT, device="cpu", wave=RING, ring_max=RING, emit=lambda line: None)
    ctl, tails = NS(commit_note=None), {0: (OWN, RING + 1), 2: (OWN, RING + 1)}
    with caplog.at_level("ERROR"):
        for bad in ({0: (OWN, RING + 1)}, {0: (OWN, RING + 1), 2: (OWN + 1, RING + 1)}):      # one buffer only; rows the arena does not have
            assert LS.attach(ex, NS(), ctl, TIER, _arena(tails), bad) is None
        ex.two_bufs = False
        assert LS.attach(ex, NS(), ctl, TIER, _arena(tails), tails) is None
    assert ex.lent is None and ctl.commit_note is None and PV.lent_mib() == 0.0 and caplog.text.count("it stages in the free memory") == 3
    assert LS.attach(ex, NS(), ctl, TIER, {}, {}) is None                      # nothing lent on this card: not a word


@pytest.mark.parametrize("v100", [False, True])
def test_the_construction_hands_every_card_its_own_rows(world, monkeypatch, v100, caplog):
    """The seam of the boot (formhp_construct._attach_lent_stage): a 3080's rows lie in its modules, a V100's in its library; both by the plan every rank has solved."""
    from flliper.srt import formhp_construct as FC

    role, tier = ("peer3", 4) if v100 else ("peer1", 1)
    tails = {l: (OWN, RING + 1) for l in ((0, 1, 3) if v100 else (0, 2))}
    mods = _arena(tails)
    boot = NS(arena_rows={tier: [OWN + (RING + 1) * (l in tails) for l in range(L)], 2: [77] * L}, lent_rows={tier: [(RING + 1) * (l in tails) for l in range(L)], 2: [9, 9, 0, 0]})
    ex = executor(world, v100, seat=2 if v100 else 0)
    rt = NS(cold=ex, control=NS(data=NS(_shadow={}), commit_note=None), tier_map=NS(tier_of=torch.full((L, 32), 3), slot_of=torch.full((L, 32), -1)))
    peer = object()
    monkeypatch.setattr(FC._fl, "prefill_runtime", lambda p: rt if p is peer else None)
    monkeypatch.setattr(FC, "_ONECAT", {"lib": NS(born=mods)} if v100 else {})
    blocks = [(3 * l + 1, NS(experts=NS() if v100 else mods[l])) for l in range(L)]
    st = FC._attach_lent_stage(NS(peer=peer), boot, role, blocks)
    assert st is ex.lent and (st.tier, st.bufs, st.built) == (tier, 3 if v100 else 2, RING) and st.data is rt.control.data and rt.control.commit_note == st.note_cells
    assert world.share.stats[ex.card, PC.ST_CAP] == RING and world.share.stats[ex.card, PC.ST_PV_POOL] == pytest.approx(st.mib)
    ex.lent = None
    boot.arena_rows[tier][0] += 1                                         # an arena that was not built as the plan says: nothing is lent on that card, and it says so
    with caplog.at_level("ERROR"):
        assert FC._attach_lent_stage(NS(peer=peer), boot, role, blocks) is None and ex.lent is None
        assert "other rows than the plan" in caplog.text
        assert FC._attach_lent_stage(NS(peer=None), boot, role, blocks) is None       # (whatever goes wrong here: the card stages as before)
    assert FC._attach_lent_stage(NS(peer=peer), NS(arena_rows={}, lent_rows={}), role, blocks) is None


def test_the_map_the_card_was_built_with_counts(world):
    ex = PC.PeerColdExecutor(world.share, SEAT, device="cpu", wave=RING, ring_max=RING, emit=lambda line: None)
    tails = {0: (OWN, RING + 1), 2: (OWN, RING + 1)}
    tm = NS(tier_of=torch.full((L, 32), 3), slot_of=torch.full((L, 32), -1))
    tm.tier_of[0, 4], tm.slot_of[0, 4] = TIER, OWN - 1                       # its last own row
    st = LS.attach(ex, NS(), NS(commit_note=None), TIER, _arena(tails), tails, tm)
    assert st.vacant()
    tm.slot_of[0, 4] = OWN
    st = LS.attach(ex, NS(), NS(commit_note=None), TIER, _arena(tails), tails, tm)
    assert st.occ == {(0, OWN): 4}
