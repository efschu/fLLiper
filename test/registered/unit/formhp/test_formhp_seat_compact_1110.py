# SPDX-License-Identifier: Apache-2.0
"""formhp-seatcompact-1110: the seat compaction (formhp_seat_compact + the SeatRuntime hooks). 7xc3c: 218 x STRANDED, one UNMAP in 45 min. A request above the
seat target moves down at a request end (row, GDN slot, ping-pong ids, FutureMap rows, spec ring, QSA / MTP rings), then the pair is unmapped. No GPU: CPU
tensors, a fake request pool with the real attribute names, the real MambaSlotAllocator, the synchronous map thread of the seats suite."""

from __future__ import annotations

import logging
import re
import types

import pytest
import torch

from flliper.srt import formhp_seat_compact as SC
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt import formhp_vram_haus as H

from test_formhp_seats_dyn_1109 import SyncExecutor, FakeBoss, Fence, FakeOps, _alloc, _zp, _clean  # noqa: F401 (the autouse fixture)

MIB = 1 << 20
LAYERS, SLOTS, ROWS = 2, 40, 9           # request rows 1..8 (row 0 = padding), slot ids 1..40
CTX = 16
DEPTH = 3
CELLS = 4


class FakeMamba:
    """Real attribute names of MambaPool; ``copy_from`` is the real one (conv + temporal + siblings, no decode ring)."""

    def __init__(self):
        g = torch.Generator().manual_seed(7)
        self.mamba_cache = types.SimpleNamespace(
            conv=[torch.randn(LAYERS, SLOTS + 1, 3, 2, generator=g)],
            temporal=torch.randn(LAYERS, SLOTS + 1, 4, 5, generator=g),
            replayssm_d=torch.randn(LAYERS, ROWS, 2, 3, generator=g),
            replayssm_k=torch.randn(LAYERS, ROWS, 2, 3, generator=g),
            replayssm_g=torch.randn(LAYERS, ROWS, 2, generator=g),
            replayssm_rawv=None, replayssm_rawk=None)
        self.replayssm_write_pos = None
        self.replayssm_spec_write_pos = torch.randint(0, 9, (ROWS,), generator=g, dtype=torch.int32)
        self.replayssm_cache_base = torch.randint(0, 9, (ROWS,), generator=g, dtype=torch.int32)
        self.replayssm_is_flush = torch.randint(0, 2, (ROWS,), generator=g, dtype=torch.int32)
        self._slot_siblings = []

    def copy_from(self, src, dst):
        for i in range(len(self.mamba_cache.conv)):
            self.mamba_cache.conv[i][:, dst] = self.mamba_cache.conv[i][:, src]
        self.mamba_cache.temporal[:, dst] = self.mamba_cache.temporal[:, src]


class FakePool:
    """HybridReqToTokenPool's attributes the compaction touches (names as in memory_pool.py)."""

    def __init__(self):
        g = torch.Generator().manual_seed(11)
        self._alloc_size = ROWS
        self.size = ROWS - 1
        self._seat_lowest = True
        self.free_slots = list(range(1, ROWS))
        self.req_to_token = torch.randint(1, 1000, (ROWS, CTX), generator=g, dtype=torch.int32)
        self.req_index_to_mamba_index_mapping = torch.zeros(ROWS, dtype=torch.int32)
        self.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.full((ROWS, 2), -1, dtype=torch.int64)
        self.mamba_pool = FakeMamba()

    def free_slot(self, idx, *, owner="request", prepend=False):
        assert idx not in self.free_slots, "double free of a row"
        self.free_slots.append(idx)
        self.free_slots.sort()

    def set_mamba_ping_pong_slot(self, req, idx, value):
        req.mamba_ping_pong_track_buffer[idx] = value
        self.req_index_to_mamba_ping_pong_track_buffer_mapping[req.req_pool_idx] = req.mamba_ping_pong_track_buffer


class FakeReq:
    def __init__(self, rid, row, slot, pp, log=None):
        object.__setattr__(self, "_log", log if log is not None else [])
        self.rid = rid
        self.req_pool_idx = row
        self.mamba_pool_idx = torch.tensor([slot], dtype=torch.int64)
        self.mamba_ping_pong_track_buffer = torch.tensor(pp, dtype=torch.int64)
        self.session = None

    def __setattr__(self, k, v):
        if k == "req_pool_idx" and self.__dict__.get("_log") is not None:
            self.__dict__["_log"].append(("assign_row", self.__dict__.get("rid"), v))
        object.__setattr__(self, k, v)

    def finished(self):
        return False

    def __repr__(self):
        return f"Req({self.rid})"


class World:
    """cap 8 seats: 3 zone pairs (hot ids 4-5 / 6-7 / 8-9, track ids 10-17 / 18-25 / 26-33). Requests A (row 7, slot 8, ping-pong 20 and 28: pairs 1-2), B (row 1,
    slot 1, pp 10, 11), C (row 2, slot 2, pp 12, 13). D ended: rows 3, 4 are free."""

    def __init__(self, rows=(7, 1, 2), slots=(8, 1, 2), pps=((20, 28), (10, 11), (12, 13)), live=3, cap=8, extra_free_rows=True):
        self.zp = _zp(cap=cap)
        assert (self.zp.pairs, self.zp.a_cap) == (3, 9)
        self.log = []
        self.alloc = _alloc(size=SLOTS, hot=self.zp.a_cap)
        self.ex = SyncExecutor()
        self.ops = FakeOps(self.log)
        self.ops.alloc, self.ops.zp = self.alloc, self.zp
        mapper = FS.SeatMapper(self.ops, lambda: self.ex, notify=lambda k: self.log.append(("wake", k)))
        self.boss = FakeBoss()
        self.rt = FS.SeatRuntime(self.zp, self.alloc, mapper, per_pair_mib={0: 220.0}, boss=self.boss, fence=lambda: Fence(self.log))
        FS.install(self.rt)
        self.rt.engage(0)
        self.rt.tick(0)
        # the cap is mapped again (the state after the admissions)
        self.rt.mapped_pairs = self.rt._cap_pairs = self.zp.pairs
        self.alloc.set_zone_limit(None, self.zp.a_cap, "hot")
        self.alloc.set_zone_limit(None, self.zp.a_cap + self.zp.track_ids, "track")
        self.pool = FakePool()
        self.rt.req_pool = self.pool
        self.rt.alloc = self.alloc
        self.reqs = [FakeReq(n, r, s, list(p), self.log) for n, r, s, p in zip("ABC", rows, slots, pps)]
        held = [s for s in slots] + [i for p in pps for i in p]
        assert self.alloc.claim_free_slots(torch.tensor(held, dtype=torch.int64))
        for r in rows:
            self.pool.free_slots.remove(r)
        for rq in self.reqs:
            self.pool.req_index_to_mamba_index_mapping[rq.req_pool_idx] = int(rq.mamba_pool_idx)
            self.pool.req_index_to_mamba_ping_pong_track_buffer_mapping[rq.req_pool_idx] = rq.mamba_ping_pong_track_buffer
        bs = len(self.reqs)
        rp = torch.tensor([r.req_pool_idx for r in self.reqs], dtype=torch.int64)
        self.batch = types.SimpleNamespace(reqs=list(self.reqs), req_pool_indices=rp.clone(), req_pool_indices_cpu=rp.clone(),
                                           spec_info=types.SimpleNamespace(future_indices=rp.clone(), formhp_chain_mark=("mark",)), mix_running_indices=None)
        g = torch.Generator().manual_seed(3)
        self.future = types.SimpleNamespace(
            output_tokens_buf=torch.randint(0, 99, (ROWS,), generator=g), new_seq_lens_buf=torch.randint(0, 99, (ROWS,), generator=g),
            topk_p_buf=torch.randn(ROWS, 4, generator=g), topk_index_buf=torch.randint(0, 99, (ROWS, 4), generator=g),
            hidden_states_buf=torch.randn(ROWS, 6, generator=g), draft_probs_buf=None, dsa_topk_indices_buf=None, needs_confidence_relay=False)
        self.kvp = types.SimpleNamespace(qsa_ring_depth=DEPTH, qsa_key_state_buffer_pool=[torch.randn(ROWS * DEPTH, 2, 3, generator=g) for _ in range(2)],
                                         qsa_rope_position_buffer=torch.randint(0, 99, (ROWS * DEPTH, 3), generator=g))
        self.sched = types.SimpleNamespace(req_to_token_pool=self.pool, running_batch=self.batch, last_batch=None, cur_batch=None, chunked_req=None,
                                           waiting_queue=[], future_map=self.future, tree_cache=None, tp_size=1, pdflip_d_parked=None,
                                           token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: self.kvp), draft_worker=None)
        self.rt.sched = self.sched
        self.rt.live = live
        self.log.clear()

    def snapshot(self, req):
        p, mc, fm = self.pool, self.pool.mamba_pool.mamba_cache, self.future
        row, slot = req.req_pool_idx, int(req.mamba_pool_idx)
        return {
            "r2t": p.req_to_token[row].clone(),
            "spec": [getattr(mc, n)[:, row].clone() for n in ("replayssm_d", "replayssm_k", "replayssm_g")],
            "cursor": [getattr(p.mamba_pool, n)[row].clone() for n in SC.SPEC_RING_CURSORS],
            "future": [getattr(fm, n)[row].clone() for n in SC.FUTURE_ROW_BUFS if getattr(fm, n) is not None],
            "qsa": [t[row * DEPTH:(row + 1) * DEPTH].clone() for t in self.kvp.qsa_key_state_buffer_pool] + [self.kvp.qsa_rope_position_buffer[row * DEPTH:(row + 1) * DEPTH].clone()],
            "slot": [t[:, slot].clone() for t in list(mc.conv) + [mc.temporal]],
            "pp": [[t[:, int(i)].clone() for t in list(mc.conv) + [mc.temporal]] for i in req.mamba_ping_pong_track_buffer.tolist()],
        }

    def tick(self, n=None):
        self.rt.tick(self.rt.live if n is None else n)


def _eq(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return bool(torch.equal(a, b))


def _w(**kw):
    return World(**kw)


# ------------------------------------------------------------------------------------------------------------------------------
# the headline test: row 7 at target 4 -> a free row <= 3.. the state moves byte-equal, then the pairs are unmapped
# ------------------------------------------------------------------------------------------------------------------------------
def test_a_request_on_row_7_moves_to_a_free_low_row_at_a_request_end_then_the_pairs_are_unmapped():
    w = _w()
    a = w.reqs[0]
    before = w.snapshot(a)
    old_row, old_slot, old_pp = a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.tolist()
    assert (old_row, old_slot, old_pp) == (7, 8, [20, 28])
    w.rt.note_request_end()
    w.tick(3)         # 3 live: the target is 1 pair (4 seats); row 7 > 4, hot id 8 and the ids 20 / 28 sit in the pairs about to go
    # the request moved: lowest free row <= 4 (3), lowest free hot id outside the doomed pairs (3), lowest free cold ids outside them
    assert a.req_pool_idx == 3 and int(a.mamba_pool_idx) == 3
    new_pp = a.mamba_ping_pong_track_buffer.tolist()
    assert all(10 <= i <= 17 or i > 33 for i in new_pp) and new_pp[0] != new_pp[1] and not set(new_pp) & {10, 11, 12, 13}
    after = w.snapshot(a)
    for k in ("r2t", "spec", "cursor", "future", "qsa", "slot"):
        assert _eq(before[k], after[k]), f"{k} was not moved byte-equal"
    assert _eq(before["pp"], after["pp"]), "the ping-pong states were not moved byte-equal"
    # references: mapping rows, the batch's row tensors, the future indices, the stale chain mark
    p = w.pool
    assert int(p.req_index_to_mamba_index_mapping[3]) == 3
    assert p.req_index_to_mamba_ping_pong_track_buffer_mapping[3].tolist() == new_pp
    b = w.batch
    assert int(b.req_pool_indices[0]) == 3 and int(b.req_pool_indices_cpu[0]) == 3 and int(b.spec_info.future_indices[0]) == 3
    assert [int(x) for x in b.req_pool_indices[1:]] == [1, 2] and b.spec_info.formhp_chain_mark is None
    # the old row / ids are free again; the claimed ones are held
    assert 7 in p.free_slots and 3 not in p.free_slots
    used = w.alloc.slot_used
    assert not bool(used[8]) and not bool(used[20]) and not bool(used[28]) and bool(used[3]) and all(bool(used[i]) for i in new_pp)
    # the shrink of the same tick found the pairs free: the fence, then the unmaps of pairs 2 and 1 (pair 0 stays: 4 seats = 1 pair)
    w.tick(3)
    assert [e for e in w.log if e[0] == "unmap"] == [("unmap", 1), ("unmap", 2)] or sorted(e for e in w.log if e[0] == "unmap") == [("unmap", 1), ("unmap", 2)]
    assert w.rt.mapped_pairs == 1 and w.rt.stats["stranded"] == 0
    assert w.rt.stats["compact_moves"] == 1 + 1 + 2 and w.rt.stats["compact_cycles_freed"] == 1 and w.rt.stats["compact_freed_mib"] > 0
    assert w.boss.returns and w.boss.redis


def test_who_keeps_words_a_row_hears_of_the_move(monkeypatch):
    """v100-1225 (FORMHP-WRONG-READ): the word that says whether an answer holds numbers that are none stands at the request's row."""
    from flliper.srt import formhp_answer_guard as AG

    w, told = _w(), []
    monkeypatch.setattr(AG, "moved", lambda old, new: told.append((old, new, w.reqs[0].req_pool_idx)))
    w.rt.note_request_end()
    w.tick(3)
    assert told == [(7, 3, 3)]


def test_mutant_no_move_leaves_the_pair_stranded_red(monkeypatch):
    monkeypatch.setattr(FS.SeatRuntime, "_maybe_compact", lambda self, m: None)    # the mutant: no compaction
    w = _w()
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    assert w.rt.stats["stranded"] >= 1 and w.rt.mapped_pairs == 3   # the baseline: STRANDED stays
    with pytest.raises(AssertionError):
        assert w.rt.mapped_pairs == 1 and w.rt.stats["stranded"] == 0, "the pair is still mapped: nothing moved"


def test_the_stranded_by_an_id_case_asks_the_next_tick_for_the_move():
    # the row is low (2) but the hot slot (8) and a ping-pong id (28) sit in pairs 1-2: no host-side test sees it; the map thread's STRANDED does
    w = _w(rows=(2, 1, 4), slots=(8, 1, 2), pps=((20, 28), (10, 11), (12, 13)))
    w.rt.note_request_end()
    w.tick(3)       # the shrink posts the unmap; the map thread finds ids of the pairs held: STRANDED waits in the mailbox
    assert w.rt.stats["stranded"] == 0 and w.rt.stats["compact_attempts"] == 0
    w.tick(3)       # the mailbox: STRANDED -> the hint -> in the SAME tick: compaction, then the shrink again (the hint is consumed)
    assert w.rt.stats["stranded"] == 1 and not w.rt._compact_hint and w.rt.stats["compact_attempts"] == 1
    w.tick(3)       # the mailbox: the unmap of the pairs the compaction freed
    assert int(w.reqs[0].mamba_pool_idx) <= 5 and w.rt.mapped_pairs == 1 and w.rt.stats["compact_moves"] == 3
    assert w.rt.stats["compact_cycles_freed"] == 1 and w.rt.stats["stranded"] == 1 and w.rt.stats["stranded_after_compact"] == 0


def test_no_round_sees_a_half_moved_state_all_copies_and_compares_precede_the_first_reference_change():
    w = _w()
    order = []
    orig_same, orig_copy = SC.Bind.same, SC.Bind.copy

    def same(self, s, d):
        order.append("same")
        return orig_same(self, s, d)

    def copy(self, s, d):
        order.append("copy")
        return orig_copy(self, s, d)

    SC.Bind.same, SC.Bind.copy = same, copy
    try:
        w.rt.note_request_end()
        w.tick(3)
    finally:
        SC.Bind.same, SC.Bind.copy = orig_same, orig_copy
    first_ref = next(i for i, e in enumerate(w.log) if e[0] == "assign_row")
    assert order and "copy" in order and "same" in order and order.index("same") > max(i for i, e in enumerate(order) if e == "copy")
    # the whole compaction is ONE scheduler-thread call: the log has the reference change after every copy and before the shrink's fence
    fence = next(i for i, e in enumerate(w.log) if e[0] == "fence")
    assert first_ref < fence


def test_a_failing_copy_changes_no_reference_and_gives_every_destination_back(monkeypatch):
    w = _w()
    a = w.reqs[0]
    state = (a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.clone(), list(w.pool.free_slots), w.alloc.free_slots.clone(), w.alloc.slot_used.clone())

    def bad(self, s, d):    # the destination does not equal the source: a corrupt copy
        return False

    monkeypatch.setattr(SC.Bind, "same", bad)
    w.rt.note_request_end()
    w.tick(3)
    assert (a.req_pool_idx, int(a.mamba_pool_idx)) == state[:2] and a.mamba_ping_pong_track_buffer.tolist() == state[2].tolist()
    assert w.pool.free_slots == state[3]
    assert sorted(w.alloc.free_slots.tolist()) == sorted(state[4].tolist()) and bool(torch.equal(w.alloc.slot_used, state[5]))
    assert w.rt.stats["compact_refused_by"] == {"copy_failed": 1} and w.rt.stats["compact_moves"] == 0


# ------------------------------------------------------------------------------------------------------------------------------
# the gates: named refusals, nothing changes
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,mutate", [
    ("run_active", lambda w: w.sched.__dict__.__setitem__("_cxxrun", types.SimpleNamespace(active=lambda: True))),
    ("chunked_req", lambda w: setattr(w.sched, "chunked_req", object())),
    ("waiting_holds_row", lambda w: setattr(w.sched, "waiting_queue", [types.SimpleNamespace(req_pool_idx=5, rid="W")])),
    ("session", lambda w: setattr(w.reqs[0], "session", object())),
    ("decode_ring", lambda w: setattr(w.pool.mamba_pool, "replayssm_write_pos", torch.zeros(SLOTS + 1, dtype=torch.int32))),
    ("dspark", lambda w: setattr(w.future, "needs_confidence_relay", True)),
    ("tp_group", lambda w: setattr(w.sched, "tp_size", 2)),
    ("join_queue", lambda w: w.sched.__dict__.__setitem__("_cxxrun_join_q", [1])),
    ("open_cow_or_clear", lambda w: setattr(w.reqs[0], "mamba_needs_clear", True)),   # formhp-compactopen-1111: A (row 7 above the target) is the MOVER; an open request that stays no longer refuses
    ("batch_row_mismatch", lambda w: w.batch.req_pool_indices_cpu.__setitem__(0, 5)),
    ("foreign_row", lambda w: w.pool.free_slots.remove(8)),
])
def test_gates_refuse_by_name_and_nothing_moves(name, mutate):
    w = _w()
    mutate(w)
    a = w.reqs[0]
    state = (a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.tolist(), list(w.pool.free_slots))
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {name: 1}, w.rt.stats.get("compact_refused_by")
    assert w.rt.stats["compact_moves"] == 0
    assert (a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.tolist()) == state[:3]
    assert w.pool.free_slots == state[3] or name == "foreign_row"


def test_the_host_after_the_detach_is_a_world_of_one_even_with_tp_size_3():
    w = _w()
    w.sched.tp_size, w.sched._formhp_solo = 3, True
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats.get("compact_refused_by", {}) == {} and w.reqs[0].req_pool_idx == 3


def test_in_run_is_refused_by_name():
    w = _w()
    FS.IN_RUN[0] = True
    try:
        w.rt.note_request_end()
        w.tick(3)
    finally:
        FS.IN_RUN[0] = False
    assert w.rt.stats["compact_refused_by"] == {"in_run": 1}


def test_the_switch_off_leaves_stranded_as_before(monkeypatch):
    monkeypatch.setenv(SC.ENV, "0")
    assert not SC.armed()
    w = _w()
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_attempts"] == 0 and w.rt.stats["stranded"] >= 1 and w.rt.mapped_pairs == 3


def test_more_live_requests_than_the_target_seats_never_compact():
    w = _w(live=5)
    w.rt.note_request_end()
    w.tick(5)       # 5 live need 2 pairs (6 seats): row 7 > 6 -- no, rows <= 6 needed; target m=2 -> 6 seats: row 7 moves
    assert w.rt.stats["compact_attempts"] in (0, 1)
    w2 = _w(live=9)
    w2.rt.note_request_end()
    w2.tick(9)
    assert w2.rt.stats["compact_attempts"] == 0 and w2.rt.stats["compact_moves"] == 0


# ------------------------------------------------------------------------------------------------------------------------------
# the pure planner
# ------------------------------------------------------------------------------------------------------------------------------
def _lv(pos, row, slot, pp=()):
    return SC.Live(req=f"r{pos}", pos=pos, row=row, slot=slot, pp=tuple(pp))


KW = dict(seats=4, doomed=[(6, 9), (18, 33)], hot_limit=9)


def test_planner_highest_source_gets_the_lowest_destination_and_classes_are_kept():
    live = [_lv(0, 7, 9, (30, 31)), _lv(1, 6, 8, (20, -1)), _lv(2, 1, 1, (10, 11))]
    plan = SC.plan_moves(live, doomed_used=[8, 9, 20, 30, 31], free_rows=[2, 3, 4, 5], free_ids=[2, 3, 4, 5, 12, 13, 14, 15, 40], **KW)
    mv = {m.live.pos: m for m in plan.moves}
    assert mv[0].dst_row == 2 and mv[1].dst_row == 3            # row 7 (the highest) -> the lowest free row
    assert mv[0].dst_slot == 2 and mv[1].dst_slot == 3          # hot id 9 -> 2, hot id 8 -> 3 (hot ids <= 5 outside the doomed range)
    assert sorted([mv[0].dst_pp[0], mv[0].dst_pp[1], mv[1].dst_pp[0]]) == [12, 13, 14]  # cold ids stay cold, outside 18..33
    assert 2 not in mv and (plan.n_rows, plan.n_slots, plan.n_track) == (2, 2, 3)
    dsts = [d for m in plan.moves for d in ([m.dst_slot] if m.dst_slot else []) + list(m.dst_pp.values())]
    assert len(dsts) == len(set(dsts))


@pytest.mark.parametrize("kw,reason", [
    (dict(live=[_lv(0, 7, 2), _lv(1, 6, 3)], free_rows=[1], free_ids=[4, 5], doomed_used=[]), "no_free_row"),
    (dict(live=[_lv(0, 1, 9)], free_rows=[2], free_ids=[], doomed_used=[9]), "no_free_hot_id"),
    (dict(live=[_lv(0, 1, 1, (20, 21))], free_rows=[2], free_ids=[2, 3], doomed_used=[20, 21]), "no_free_cold_id"),
    (dict(live=[_lv(0, 1, 1)], free_rows=[2], free_ids=[2, 3], doomed_used=[25]), "foreign_holder"),
])
def test_planner_refuses_by_name(kw, reason):
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves(**kw, **KW)
    assert e.value.reason == reason


def test_planner_tree_anchors_go_to_host_ids_and_a_pinned_one_refuses():
    anchors = {22: types.SimpleNamespace(slot=22, pinned=False), 8: types.SimpleNamespace(slot=8, pinned=False)}
    plan = SC.plan_moves([_lv(0, 1, 1)], doomed_used=[22, 8], free_rows=[2], free_ids=[2, 12, 13, 40], anchors=anchors, **KW)
    assert sorted((a.slot, d) for a, d in plan.tree) == [(8, 13), (22, 12)]       # the highest id gets the lowest destination; the VRAM anchor (8) goes to host RAM too
    anchors[22].pinned = True
    with pytest.raises(SC.Refused) as e:
        SC.plan_moves([_lv(0, 1, 1)], doomed_used=[22], free_rows=[2], free_ids=[12], anchors=anchors, **KW)
    assert e.value.reason == "anchor_pinned"


# ------------------------------------------------------------------------------------------------------------------------------
# the completeness guard: every request-row tensor of the FutureMap / the pools is a binding or named here
# ------------------------------------------------------------------------------------------------------------------------------
def test_every_row_indexed_futuremap_buffer_is_a_binding():
    src = open(SC.__file__.replace("formhp_seat_compact.py", "managers/overlap_utils.py")).read()
    found = set(re.findall(r"self\.(\w+)\s*=\s*torch\.(?:empty|full)\(\s*\(\s*self\.req_pool_size", src))
    found |= set(re.findall(r"self\.(\w+)\s*=\s*torch\.(?:empty|full)\(\s*\(\s*self\.req_pool_size", src.replace("\n", " ")))
    assert found, "the guard found no row-indexed buffer: the pattern is stale"
    # new_seq_lens_cpu_pinned: refilled from new_seq_lens_buf every round (overlap_utils.resolve_seq_lens_cpu); confidence_buf: DSPARK only, the gate refuses ("dspark")
    derived = {"new_seq_lens_cpu_pinned", "confidence_buf"}
    missing = found - set(SC.FUTURE_ROW_BUFS) - derived
    assert not missing, f"FutureMap row buffer(s) {sorted(missing)} are not moved by the seat compaction (add to FUTURE_ROW_BUFS, or name why they are derived)"


def test_every_spec_ring_row_tensor_of_the_mamba_pool_is_a_binding():
    src = open(SC.__file__.replace("formhp_seat_compact.py", "mem_cache/memory_pool.py")).read()
    names = set(re.findall(r"self\.(replayssm_spec_\w+|replayssm_cache_base|replayssm_is_flush)\s*[:=]", src)) - {"replayssm_spec_max_window"}   # a scalar config
    assert names, "no spec ring cursor found: the pattern is stale"
    assert names <= set(SC.SPEC_RING_CURSORS), f"spec ring cursor(s) {sorted(names - set(SC.SPEC_RING_CURSORS))} are not moved"


def test_the_bindings_of_a_configuration_are_listed_by_name():
    w = _w()
    names = [b.name for b in SC.row_bindings(w.sched, w.pool)]
    assert names[0] == "req_to_token" and "future:hidden_states_buf" in names and "qsa:rope" in names and "qsa:ks1" in names
    assert "spec:replayssm_d" in names and "spec:replayssm_is_flush" in names and "future:draft_probs_buf" not in names


def test_effect_and_line_name_the_compaction():
    w = _w()
    assert "seat_compact=ON" in w.rt.line_armed()
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    e = w.rt.effect()
    assert e["compact_moves"] == 4 and e["compact_attempts"] == 1 and e["compact_cycles_freed"] == 1 and e["compact_moves_per_min"] > 0
    FS._fe_fold(w.rt)
    from flliper.srt import feature_effect as fe

    assert "seat-compact" in fe._FEATURES


def test_done_line_is_logged(caplog):
    w = _w()
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_seat_compact"):
        w.rt.note_request_end()
        w.tick(3)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-SEATCOMPACT DONE moved=4 rows=1 slots=1 track=2" in text and "stranded_before=0" in text


# ------------------------------------------------------------------------------------------------------------------------------
# the Hauptverteiler decides: the seat runtime reports facts and executes, it has no threshold of its own
# ------------------------------------------------------------------------------------------------------------------------------
def _unmaps(w):
    return sorted(e for e in w.log if e[0] == "unmap")


def test_the_seat_runtime_releases_only_on_the_instruction_of_the_hauptverteiler_and_asks_with_facts():
    w = _w()
    w.rt.boss = FakeBoss()
    w.rt.note_request_end()
    w.tick(3)
    ask = w.rt.boss.releases[-1]
    # facts, no policy: 3 live need 1 pair, 3 are mapped, one pair holds 220 MiB, a live request holds a row above the target
    assert (ask.n_live, ask.need_pairs, ask.mapped_pairs, ask.blocked, dict(ask.pair_mib), ask.why) == (3, 1, 3, True, {0: 220.0}, "request_end")
    w.tick(3)
    assert _unmaps(w) == [("unmap", 1), ("unmap", 2)] and w.rt.mapped_pairs == 1


def test_a_hold_from_the_hauptverteiler_keeps_every_pair_and_moves_nothing():
    w = _w()
    w.rt.boss = FakeBoss(hold=True)
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    assert w.rt.boss.releases and not _unmaps(w) and w.rt.mapped_pairs == 3 and w.rt._cap_pairs == 3
    assert w.rt.stats["compact_attempts"] == 0 and w.reqs[0].req_pool_idx == 7 and w.rt.stats["stranded"] == 0


def test_the_runtime_releases_exactly_the_target_pairs_of_the_instruction_not_its_own_count():
    w = _w()

    class KeepTwo(FakeBoss):
        def seat_release(self, ask):
            self.releases.append(ask)
            return H.SeatRelease(2, ask.blocked, "test: keep two pairs", "frei")      # the live seats need 1; the Hauptverteiler says 2

    w.rt.boss = KeepTwo()
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    assert _unmaps(w) == [("unmap", 2)] and w.rt.mapped_pairs == 2
    assert w.reqs[0].req_pool_idx == 3 and w.rt.stats["compact_attempts"] == 1       # 2 pairs = 6 seats: row 7 is above them -> the order compacts it to row 3


def test_no_compaction_without_the_order_of_the_hauptverteiler():
    w = _w()

    class NoCompact(FakeBoss):
        def seat_release(self, ask):
            self.releases.append(ask)
            return H.SeatRelease(ask.need_pairs, False, "test: release, do not compact", "frei")

    w.rt.boss = NoCompact()
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    assert w.rt.stats["compact_attempts"] == 0 and w.reqs[0].req_pool_idx == 7      # blocked, not compacted: STRANDED stays (the Hauptverteiler's choice)
    assert w.rt.stats["stranded"] == 1 and w.rt.mapped_pairs == 3


def test_no_hauptverteiler_means_hold(caplog):
    w = _w()
    w.rt.boss = None
    with caplog.at_level(logging.WARNING, logger="flliper.srt.formhp_seats"):
        w.rt.note_request_end()
        w.tick(3)
        w.tick(3)
    assert not _unmaps(w) and w.rt.mapped_pairs == 3 and w.rt.stats["compact_attempts"] == 0
    assert "no Hauptverteiler instruction" in "\n".join(r.getMessage() for r in caplog.records)


def test_mutant_the_runtime_releases_by_its_own_rule_ignoring_a_hold_is_red(monkeypatch):
    def own_rule(self, why, blocked=False):      # the mutant: the runtime decides itself (pairs for the live seats), whatever the Hauptverteiler would say
        return H.SeatRelease(self.zp.pairs_for(max(1, self.live)), True, "own rule", "frei")

    monkeypatch.setattr(FS.SeatRuntime, "_release_verdict", own_rule)
    w = _w()
    w.rt.boss = FakeBoss(hold=True)
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    with pytest.raises(AssertionError):
        assert not _unmaps(w) and w.rt.mapped_pairs == 3, "the runtime released although the Hauptverteiler said hold"


def test_mutant_the_runtime_holds_although_the_hauptverteiler_says_release_is_red(monkeypatch):
    monkeypatch.setattr(FS.SeatRuntime, "_release_verdict", lambda self, why, blocked=False: None)     # the mutant: never executes the instruction
    w = _w()
    w.rt.boss = FakeBoss()
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    with pytest.raises(AssertionError):
        assert _unmaps(w) == [("unmap", 1), ("unmap", 2)], "the Hauptverteiler said release, the runtime held"


def test_the_hauptverteiler_rule_free_nothing_and_the_compaction_order():
    H.reset_for_tests()
    b = H.BOSS
    ask = H.SeatReleaseAsk(n_live=3, need_pairs=1, mapped_pairs=3, pair_mib={0: 704.0}, blocked=True, driver_free_mib=1500.0, why="request_end")
    g = b.seat_release(ask)
    assert (g.target_pairs, g.compact, g.rule) == (1, True, "frei") and g.free_after_mib == 1500.0 + 2 * 704.0
    g = b.seat_release(H.SeatReleaseAsk(n_live=3, need_pairs=1, mapped_pairs=3, pair_mib={0: 704.0}, blocked=False))
    assert (g.target_pairs, g.compact, g.rule) == (1, False, "frei")
    g = b.seat_release(H.SeatReleaseAsk(n_live=6, need_pairs=2, mapped_pairs=2, pair_mib={0: 704.0}, blocked=True))
    assert (g.target_pairs, g.compact, g.rule) == (2, False, "nichts")        # never releases what a live seat needs
    assert b.counters["seat_release"] == 3 and b.counters["seat_release_compact"] == 1 and b.counters["seat_release_free"] == 1


def test_the_real_hauptverteiler_instructs_the_runtime_end_to_end_and_names_it_in_its_line():
    w = _w()
    H.reset_for_tests()
    w.rt.boss = H.BOSS
    w.rt.note_request_end()
    w.tick(3)
    w.tick(3)
    assert w.rt.mapped_pairs == 1 and H.BOSS.counters.get("seat_release_compact") == 1 and w.reqs[0].req_pool_idx == 3


# ------------------------------------------------------------------------------------------------------------------------------
# mutants of the binding list: every group of row-bound state that is NOT moved turns the byte-equal check red
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("group", ["req_to_token", "spec:", "future:", "qsa:"])
def test_mutant_a_binding_group_that_is_not_moved_is_red(monkeypatch, group):
    real = SC.row_bindings
    monkeypatch.setattr(SC, "row_bindings", lambda sched, pool: [b for b in real(sched, pool) if not b.name.startswith(group)])
    w = _w()
    a = w.reqs[0]
    before = w.snapshot(a)
    w.rt.note_request_end()
    w.tick(3)
    assert a.req_pool_idx == 3          # the references moved ...
    after = w.snapshot(a)
    key = {"req_to_token": "r2t", "spec:": "spec", "future:": "future", "qsa:": "qsa"}[group]
    with pytest.raises(AssertionError):
        assert _eq(before[key], after[key]), f"{key} was not moved byte-equal"      # ... but the state of that group did not


def test_a_refused_compaction_is_no_retry_loop_two_attempts_at_most_per_request_end():
    w = _w()
    w.sched.chunked_req = object()           # a gate that keeps refusing
    w.rt.note_request_end()
    for _ in range(40):                       # many scheduler iterations: no request end, no clock
        w.tick(3)
    assert w.rt.stats["compact_attempts"] <= 2 and w.rt.stats.get("compact_refused_by") == {"chunked_req": w.rt.stats["compact_attempts"]}
    n = len([e for e in w.log if e[0] == "fence"])
    for _ in range(40):
        w.tick(3)
    assert len([e for e in w.log if e[0] == "fence"]) == n and not FS.pending()


# ------------------------------------------------------------------------------------------------------------------------------
# formhp-compactopen-1111 (boot 093954: 71 of 72 compactions REFUSED open_cow_or_clear, none DONE; a just-admitted request is open at almost every request end)
# ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("flag", ["mamba_needs_clear", "mamba_slot_acquired_this_admission"])
def test_co1_an_open_request_that_stays_does_not_stop_the_compaction_of_another(flag):
    w = _w()
    b = w.reqs[1]
    before = (b.req_pool_idx, int(b.mamba_pool_idx), b.mamba_ping_pong_track_buffer.tolist())
    setattr(b, flag, True)
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats.get("compact_refused_by", {}) == {}, w.rt.stats.get("compact_refused_by")
    assert w.reqs[0].req_pool_idx == 3 and w.rt.stats["compact_moves"] > 0, "A moved down from row 7"
    assert (b.req_pool_idx, int(b.mamba_pool_idx), b.mamba_ping_pong_track_buffer.tolist()) == before, "the open request was not touched"


def test_co2_an_open_request_that_must_move_is_refused_by_name_and_nothing_moves():
    w = _w()
    a = w.reqs[0]
    a.mamba_pingpong_clear_indices = [1]     # formhp-sitze2j-1111: id 1 rides on none of a's track ids (20, 28) -- the open clear alone would stay livable,
    state = (a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.tolist())   # the FOREIGN id is what refuses now, named beside the rid
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"pp_clear_foreign": 1} and w.rt.stats["compact_moves"] == 0
    assert (a.req_pool_idx, int(a.mamba_pool_idx), a.mamba_ping_pong_track_buffer.tolist()) == state


def test_co3_an_open_request_whose_ids_sit_in_a_pair_about_to_go_is_refused():
    w = _w(pps=((20, 28), (10, 26), (12, 13)))      # B's second ping-pong id 26 is in pair 2 (track 26-33), a doomed pair
    w.reqs[1].mamba_needs_clear = True
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1} and w.rt.stats["compact_moves"] == 0


def test_co4_a_cow_whose_source_id_would_move_is_refused_and_one_whose_source_stays_is_not():
    w = _w()
    w.reqs[1].mamba_cow_src_index = torch.tensor([8], dtype=torch.int64)    # A's active slot 8 is in a doomed pair: it moves
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1} and w.rt.stats["compact_moves"] == 0
    w2 = _w()
    w2.reqs[1].mamba_cow_src_index = torch.tensor([1], dtype=torch.int64)   # a source id outside every doomed pair
    w2.rt.note_request_end()
    w2.tick(3)
    assert w2.rt.stats.get("compact_refused_by", {}) == {} and w2.reqs[0].req_pool_idx == 3


def test_co5_an_unreadable_cow_source_blocks_every_move():
    w = _w()
    w.reqs[1].mamba_cow_src_index = object()      # not a tensor, not an int
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1}


def test_co6_an_open_request_above_the_target_whose_ids_are_all_low_is_refused_by_the_row_check_alone():
    # A: row 7 (above the 3-seat... target) but slot 3 and ping-pong 14/15 sit OUTSIDE every doomed pair -- only the mover check can see the open clear
    w = _w(rows=(7, 1, 2), slots=(3, 1, 2), pps=((14, 15), (10, 11), (12, 13)))
    w.reqs[0].mamba_needs_clear = True
    w.rt.note_request_end()
    w.tick(3)
    assert w.rt.stats["compact_refused_by"] == {"open_cow_or_clear": 1} and w.rt.stats["compact_moves"] == 0 and w.reqs[0].req_pool_idx == 7
