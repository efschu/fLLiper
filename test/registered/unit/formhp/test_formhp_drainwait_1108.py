# SPDX-License-Identifier: Apache-2.0
"""formhp-drainwait-1108: the eviction tail does not wait for open write-backs on the scheduler thread. CPU only, plain pytest,
never -n.

Befund (NF boot f2579097c 1108_043624 D, pass 283): prep_ms 396, of it ``#1465 WRITE-BACK DRAIN n=3 ms=380 waited=3 own=all`` --
``prepare_for_extend <- alloc_req_slots <- mamba _strict_make_room <- formhp_statecache evict <- UnifiedRadixCache.evict`` tail
``writing_check(write_back=True) -> finish_event.synchronize()``. The waited ops were the K15 anchor saves the same walk had
issued and HELD (``hold_k15``); no slot the walk freed had an open copy.

THE FORM (Form B solo host, FLLIPER_FORMHP_DRAIN_GPU_WAIT, Vorgabe AN; review edd19ebc9 B1-B7): an open op stays
write-through-locked until its ack at the ordinary poll (no host wait, and no card edge -- B2: the pin is the order, an edge
would only move the stall to the card); a later walk of the same pass that ends short joins those ops first (B1 deferred join)
and walks once more. Switch 0 = the old host barrier.

DANGER DIRECTIONS: (a) a slot an open D2H reads handed out before the copy landed (silent corruption of the L2/L3 copy) -- pinned
on a "later walk" that frees only unlocked nodes; (b) a later walk that cannot reach a node only the tail kept locked
(PrefillOutOfPages / strict_short) -- pinned on two real evict() calls; (c) an exception that loses the ack queue (B3).
Mutants: pin removed (a) and deferred join removed (b) run in the file; all three were also run in the source (commit message).
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_detach as fd  # noqa: E402
from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt.managers import pdflip_p_overlap as po  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as lbb  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc_mod  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC, _OngoingWriteThrough  # noqa: E402
from flliper.srt.pdflip import d_turn_end_l2 as te  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MAMBA = ComponentType.MAMBA


class _Ev:
    """A D2H's finish event: open until ``land()``; ``synchronize()`` is the HOST barrier (counted, lands the copy)."""

    def __init__(self, done=False):
        self.done = done
        self.synced = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True

    def land(self):
        self.done = True


def _tree(entries=()):
    """``entries``: (ack_id, ev, locked). A write_back-mode entry is tracked WITHOUT a lock (``lock_params`` None). ``lock`` counts
    the write-through locks per node (the ack's ``dec_lock_ref`` takes one off)."""
    t = types.SimpleNamespace()
    t.cache_controller = types.SimpleNamespace(ack_write_queue=[], write_policy="write_back")
    t.ongoing_write_through = {}
    t.nodes = {}
    t.lock = {}
    t.acked = []
    t._drain_depth_every = 0

    def _inc(node):
        t.lock[node.id] = t.lock.get(node.id, 0) + 1
        return types.SimpleNamespace(to_dec_params=lambda: ("pin", node.id))

    t.inc_lock_ref = _inc
    for ack_id, ev, locked in entries:
        _issue(t, ack_id, ev, locked)
    t.writing_check = types.MethodType(URC.writing_check, t)
    t._count_ready_acks = types.MethodType(URC._count_ready_acks, t)
    return t


def _issue(t, ack_id, ev, locked):
    node = t.nodes.get(ack_id) or types.SimpleNamespace(id=ack_id, freed=False)
    t.nodes[ack_id] = node
    lp = None
    if locked:
        t.lock[ack_id] = t.lock.get(ack_id, 0) + 1
        lp = ("lp", ack_id)
    t.ongoing_write_through[ack_id] = _OngoingWriteThrough(node, lp, [node])
    t.cache_controller.ack_write_queue.append((None, ev, [ack_id]))
    return node


def _ack_stub(t):
    """The ack's lock accounting (``_finish_write_through_ack``: pop the entry, ``dec_lock_ref`` with its params once) behind the
    REAL ``_s108_ack`` hook (pin age)."""

    def _fin(ack_id):
        entry = t.ongoing_write_through.pop(ack_id)
        t.acked.append(ack_id)
        if entry.lock_params is not None:
            t.lock[entry.node.id] -= 1

    t._finish_write_through_ack = _fin


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_JOIN_BUDGET_MS", "0")
    monkeypatch.setattr(fd, "host_is_detached", lambda: True)
    monkeypatch.setattr(URC, "_drain_gw_said", None, raising=False)
    monkeypatch.setattr(URC, "_drain_gw_stats", None, raising=False)
    monkeypatch.setattr(URC, "_join_on_said", True, raising=False)
    yield


def _spans():
    return dict(G._P["spans"])


def _freeable(t, nid):
    """What a later walk may free: an unlocked node (a locked one is no device leaf, not on the no-lock LRU, #904 refuses it)."""
    return t.lock.get(nid, 0) == 0


# ------------------------------------------------------------------------------------------------ the form
def test_open_write_is_not_waited_but_locked_until_its_ack(monkeypatch):
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    G.begin()
    URC._evict_tail_pinned(t)
    assert ev.synced == 0, "the scheduler thread must not wait for the D2H"
    assert t.lock[7] == 1 and t.ongoing_write_through[7].lock_params == ("pin", 7)
    assert t.acked == [] and [e[1] for e in t.cache_controller.ack_write_queue] == [ev], "the ack is left to the poll"
    sp = _spans()
    assert sp.get("drain_pinned") == 1.0 and not sp.get("drain_host_wait")


def test_no_slot_of_an_open_copy_is_freeable_before_the_copy_landed():
    """Danger (a): the order is the lock -- before the land no later walk may free the node, after the land + ordinary poll it may."""
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    t.writing_check()                       # the ordinary poll while the copy is open: nothing changes
    assert not _freeable(t, 7) and t.acked == [] and ev.synced == 0
    ev.land()
    t.writing_check()
    assert _freeable(t, 7) and t.acked == [7]


def test_mutant_pin_removed_frees_mid_copy(monkeypatch):
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    monkeypatch.setattr(URC, "_drain_pin_acks", lambda self, acks: True)   # mutant: says pinned, takes no lock
    URC._evict_tail_pinned(t)
    assert _freeable(t, 7) and not ev.done, "the mutant hands out a slot the open D2H still reads"


def test_ack_at_the_ordinary_poll_releases_the_pin_exactly_once_and_records_its_age():
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    ev.land()
    t.writing_check()
    t.writing_check()
    assert t.acked == [7] and t.lock[7] == 0
    assert not t.cache_controller.ack_write_queue and not t.ongoing_write_through
    assert len(URC._drain_stats()["ages"]) == 1 and not t._drain_deferred_acks


def test_a_locked_write_keeps_its_own_lock_no_second_pin():
    ev = _Ev()
    t = _tree([(7, ev, True)])            # the K15 save / write-through: already locked
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    assert t.lock[7] == 1 and t.ongoing_write_through[7].lock_params == ("lp", 7) and ev.synced == 0


def test_landed_write_is_acked_as_before():
    ev = _Ev(done=True)
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    G.begin()
    URC._evict_tail_pinned(t)
    assert t.acked == [7] and ev.synced == 1          # parity seam: through synchronize(), which returns at once
    assert not t.cache_controller.ack_write_queue and not _spans().get("drain_pinned")


def test_turn_end_copies_are_polled_never_waited():
    done = te.DoneEvent(tag="x")
    t = _tree([(7, done, True)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    assert t.acked == [] and len(t.cache_controller.ack_write_queue) == 1


def test_mixed_queue_keeps_issue_order_and_acks_only_the_landed():
    a, b, c = _Ev(), _Ev(done=True), _Ev()
    t = _tree([(1, a, False), (2, b, False), (3, c, True)])
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    assert t.acked == [2]
    assert [e[1] for e in t.cache_controller.ack_write_queue] == [a, c]
    assert a.synced == c.synced == 0


def test_unpinnable_write_keeps_the_host_barrier_and_is_counted():
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)

    def _boom(node):
        raise RuntimeError("lock refused")

    t.inc_lock_ref = _boom
    G.begin()
    URC._evict_tail_pinned(t)
    assert ev.synced == 1 and t.acked == [7]
    assert "drain_host_wait" in _spans()


def test_untracked_ack_keeps_the_host_barrier():
    ev = _Ev()
    t = _tree([(7, ev, False)])
    t.cache_controller.ack_write_queue[0] = (None, ev, [7, 99])   # 99: no tracked entry -> the poll could not ack it safely
    _ack_stub(t)
    URC._evict_tail_pinned(t)
    assert ev.synced == 1 and t.acked == [7] and t.lock[7] == 0


# ------------------------------------------------------------------------------------------------ B4 / B6 / B7
def test_second_tail_does_not_count_or_pin_again(caplog):
    ev = _Ev()
    t = _tree([(7, ev, False)])
    _ack_stub(t)
    G.begin()
    URC._evict_tail_pinned(t)
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)
    assert t.lock[7] == 1 and _spans().get("drain_pinned") == 1.0 and URC._drain_stats()["pinned"] == 1
    line = [r.getMessage() for r in caplog.records if "#1465" in r.getMessage()][-1]
    assert "pinned=0 left_pinned=1" in line and "pins_held=1 pins_held_max=1" in line, line


def test_drain_line_always_written_and_span_kept(monkeypatch, caplog):
    seen = []
    real = po.span

    def _span(name):
        seen.append(name)
        return real(name)

    monkeypatch.setattr(po, "span", _span)
    t = _tree([(7, _Ev(done=True), False)])
    _ack_stub(t)
    with caplog.at_level(logging.INFO):
        URC._evict_tail_pinned(t)
    assert "evict_drain" in seen
    assert any("#1465 WRITE-BACK DRAIN n=1" in r.getMessage() and "waited=0" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------------------------------------------ B3
def test_exception_mid_tail_loses_no_entry():
    a, b, c = _Ev(done=True), _Ev(), _Ev(done=True)
    t = _tree([(1, a, False), (2, b, False), (3, c, False)])

    def _fin(ack_id):
        if ack_id == 3:
            raise RuntimeError("ack raised")
        entry = t.ongoing_write_through.pop(ack_id)
        t.acked.append(ack_id)

    t._finish_write_through_ack = _fin
    with pytest.raises(RuntimeError):
        URC._evict_tail_pinned(t)
    q = t.cache_controller.ack_write_queue
    assert t.acked == [1] and [e[1] for e in q] == [b, c] and [e[2] for e in q] == [[2], [3]]


# ------------------------------------------------------------------------------------------------ B1: two walks in one pass
def _evict_tree(monkeypatch):
    """A real ``evict()`` over one stub mamba component: the walk frees unlocked nodes in order; a node marked ``hold`` gets its K15
    save issued on the first visit (a LOCKED write, open) and is held, not freed."""
    t = _tree()
    _ack_stub(t)
    t.disable = False
    t.tree_components = [urc_mod.BASE_COMPONENT_TYPE, MAMBA]
    t.eviction_strategy = types.SimpleNamespace(note_eviction_run=lambda: None)
    t.update_eviction_metrics = lambda n, s: None
    t.order = []
    t.evs = {}

    def _drive(params, tracker):
        for n in list(t.order):
            if tracker[MAMBA] >= params.mamba_num:
                return
            if n.freed or t.lock.get(n.id, 0) > 0:
                continue
            if getattr(n, "hold", False) and n.id not in t.evs:
                t.evs[n.id] = _Ev()
                _issue(t, n.id, t.evs[n.id], locked=True)   # K15 save + hold: locked, open
                continue
            n.freed = True
            tracker[MAMBA] += 1

    t._components_tuple = (types.SimpleNamespace(drive_eviction=_drive),)
    monkeypatch.setattr(URC, "_pdflip_l3_drain_budget_reset", lambda self: None)
    monkeypatch.setattr(lbb, "tail_poll", lambda cache: False)
    for nid, hold in ((10, True), (11, False)):
        n = types.SimpleNamespace(id=nid, freed=False, hold=hold)
        t.nodes[nid] = n
        t.order.append(n)
    return t


def _ev_params(n=1):
    return urc_mod.EvictParams(num_tokens=0, mamba_num=n)


def test_two_walks_the_second_reaches_the_node_the_first_held(monkeypatch, caplog):
    t = _evict_tree(monkeypatch)
    r1 = URC.evict(t, _ev_params())
    assert r1.mamba_num_evicted == 1 and t.nodes[11].freed and not t.nodes[10].freed
    assert t.lock[10] == 1 and t.evs[10].synced == 0, "walk 1's tail leaves the held save open (no host wait)"
    with caplog.at_level(logging.INFO):
        r2 = URC.evict(t, _ev_params())                    # same pass, no poll in between
    assert r2.mamba_num_evicted == 1 and t.nodes[10].freed, "walk 2 is paid: the deferred join unlocked node 10"
    assert t.evs[10].synced == 1 and t.acked == [10] and t.lock[10] == 0
    assert any("DEFERRED-JOIN" in r.getMessage() for r in caplog.records)


def test_mutant_without_deferred_join_walk_two_ends_short(monkeypatch):
    t = _evict_tree(monkeypatch)
    monkeypatch.setattr(URC, "_drain_deferred_join_due", lambda self, params, tracker: False)
    URC.evict(t, _ev_params())
    r2 = URC.evict(t, _ev_params())
    assert r2.mamba_num_evicted == 0 and not t.nodes[10].freed   # PrefillOutOfPages / strict_short in the real scheduler


def test_switch_0_two_walks_pay_as_before(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", "0")
    t = _evict_tree(monkeypatch)
    URC.evict(t, _ev_params())
    assert t.evs[10].synced == 1 and t.lock[10] == 0      # the old tail waited and acked
    assert URC.evict(t, _ev_params()).mamba_num_evicted == 1


def test_no_deferred_join_when_the_walk_is_paid(monkeypatch):
    t = _evict_tree(monkeypatch)
    URC.evict(t, _ev_params())
    t.order.append(types.SimpleNamespace(id=12, freed=False, hold=False))
    URC.evict(t, _ev_params())
    assert t.evs[10].synced == 0 and t.lock[10] == 1     # paid from node 12: the held save stays open


def test_no_deferred_join_inside_a_load_back_budget_walk(monkeypatch):
    t = _evict_tree(monkeypatch)
    URC.evict(t, _ev_params())
    monkeypatch.setattr(lbb, "_walk_of", lambda cache: object())
    assert URC._drain_deferred_join_due(t, _ev_params(), {urc_mod.BASE_COMPONENT_TYPE: 0, MAMBA: 0}) is False
    assert t.evs[10].synced == 0


# ------------------------------------------------------------------------------------------------ the switch / the scope
def test_switch_0_restores_the_host_barrier(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_DRAIN_GPU_WAIT", "0")
    t = _evict_tree(monkeypatch)
    _issue(t, 7, _Ev(), locked=False)
    G.begin()
    with caplog.at_level(logging.INFO):
        URC.evict(t, urc_mod.EvictParams(num_tokens=0, mamba_num=0))
    assert 7 in t.acked and t.lock.get(7, 0) == 0
    assert any("FORMHP-DRAIN-GPU-WAIT OFF why=switch_0" in r.getMessage() for r in caplog.records)
    assert "drain_host_wait" in _spans()


def test_form_a_group_keeps_the_host_barrier(monkeypatch):
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    t = _evict_tree(monkeypatch)
    ev = _Ev()
    _issue(t, 7, ev, locked=False)
    URC.evict(t, urc_mod.EvictParams(num_tokens=0, mamba_num=0))
    assert ev.synced == 1 and t.lock.get(7, 0) == 0


def test_on_line_at_first_decision_and_at_every_change(monkeypatch, caplog):
    """B5: an evict before the peer detach says OFF; the detach flips it -- the ON line follows, once."""
    monkeypatch.setattr(fd, "host_is_detached", lambda: False)
    with caplog.at_level(logging.INFO):
        URC._drain_gpu_wait_on()
        URC._drain_gpu_wait_on()
        monkeypatch.setattr(fd, "host_is_detached", lambda: True)
        URC._drain_gpu_wait_on()
        URC._drain_gpu_wait_on()
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-DRAIN-GPU-WAIT" in r.getMessage()]
    assert len(msgs) == 2 and "OFF why=not_form_b_solo_host" in msgs[0] and "ON why=form_b_solo_host" in msgs[1]


# ------------------------------------------------------------------------------------------------ the instrument
def test_pfgap_line_names_drain_host_wait_and_pinned(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGAP", raising=False)
    fm = types.SimpleNamespace(is_extend=lambda: True)
    batch = types.SimpleNamespace(forward_mode=fm, reqs=[], extend_num_tokens=735)
    G.begin()
    G.add("prep", 20.0)
    URC._drain_pfgap_note(0.0, 3)
    line = G.emit(types.SimpleNamespace(chunked_req=None), batch, 30.0)
    assert "drain_host_wait_ms=0.0 drain_pinned_n=3" in line
    assert "other_ms=10.0" in line   # the drain fields are no spans: ``other`` unchanged
    G.begin()
    URC._drain_pfgap_note(380.0, 0)
    line = G.emit(types.SimpleNamespace(chunked_req=None), batch, 400.0)
    assert "drain_host_wait_ms=380.0 drain_pinned_n=0" in line
