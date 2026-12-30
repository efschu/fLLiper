# SPDX-License-Identifier: Apache-2.0
"""keeper-owners-1111 (review 1111): the keeper checks its Bedarfs-BESITZER against the waiting queue.

BEFORE: ``formhp_preload.step`` returns before ``_clear_wait`` when the queue empties -- the keeper entry (owner ``preload``,
or a refused head's ``gate:<rid>``) stood in ``NEEDS_ATTR``, and ``kvfree.step`` kept draining the prefix cache up to the OLD
need although nobody waited any more (re-counts on every later pass). NOW: ``need_max`` takes dead owners back BEFORE the
maximum (``target_tokens`` and every keeper step read through it), ``need_set`` refuses an owner that does not live, unknown
owner names and unreadable readings live (conservative). CPU only, plain pytest, never -n.

Pinned:
  (1) empty queue + entries ``preload``/``gate:x`` -> ``need_max`` == 0, the entries are OUT of the dict, the target is the
      BASE (chunked_prefill_size + margin) and a keeper step tops the free rows up to the BASE only -- not past it;
  (2) a waiting head keeps its ``gate:<rid>`` ask, a stale one is taken back; the running ``chunked_req`` counts as waiting;
  (3) a ``preload`` whose watched head (the preload's books ``wait``) left the queue is dead; a waiting named head lives;
  (4) ``need_set`` of a dead owner returns 0 and stores nothing; unreadable books / a live head store as before.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_kvfree_1110 as K10  # noqa: E402
from flliper.srt import formhp_kvfree as KF  # noqa: E402
from flliper.srt.mem_cache import lb_evict_budget as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TARGET = 16384 + 8192                      # chunked_prefill_size + margin (the base the keeper aims at with no live ask)


@pytest.fixture(autouse=True)
def _budgeted(monkeypatch):
    monkeypatch.setattr(P, "eligible", lambda tree: True)      # the Form B solo form (as in test_formhp_kvfree_1110.py)
    P.reset_for_tests()
    yield


def _world(queue, books=..., leaf=1000, leaves=60):
    """The keeper pair of test_formhp_kvfree_1110.py on a sched with a real waiting queue; ``books`` = the preload's
    ``_fp_books`` (``...`` = not up at all, the conservative reading). Leaves at 0 ms: one budgeted walk reaches the target."""
    t = K10._Tree(free=0, leaves=[leaf] * leaves, leaf_ms=0.0)
    s = K10._sched(t, cps=16384)
    s.waiting_queue = list(queue)
    if books is not ...:
        s.__dict__["_fp_books"] = dict(books)
    return t, s


def test_dead_owners_are_taken_back_and_the_keeper_fills_the_base_only():
    """(1) empty queue: both asks are dead -- the target falls back to the BASE and the walk stops there, not at the old need."""
    t, s = _world([], books={"wait": None})
    s.__dict__[KF.NEEDS_ATTR] = {"preload": 50000, "gate:x": 40000}
    assert KF.need_max(s) == 0                                  # nobody waits: both owners are dead
    assert s.__dict__[KF.NEEDS_ATTR] == {}                      # ... and out of the dict (the Rucknahme)
    assert KF.target_tokens(s) == TARGET                        # base only: chunked_prefill_size + margin
    assert KF.step(s, now=100.0) == "walk"
    assert len(t.evicts) == 1 and TARGET <= t.free <= TARGET + 1000, (t.evicts, t.free)   # topped to the BASE, no further drain
    assert KF.step(s, now=100.2) == "ok"                        # the room is there: quiet again


def test_a_waiting_head_keeps_its_ask_a_stale_one_is_taken_back():
    """(2) 'gate:<rid>' lives with its head in the queue; the running chunked_req counts as waiting too."""
    t, s = _world([types.SimpleNamespace(rid="x")], books={"wait": None})
    s.__dict__[KF.NEEDS_ATTR] = {"gate:x": 40000, "gate:y": 30000}
    assert KF.need_max(s) == 40000                              # 'x' waits; 'y''s ask is taken back
    assert s.__dict__[KF.NEEDS_ATTR] == {"gate:x": 40000}
    t2, s2 = _world([], books={"wait": None})
    s2.chunked_req = types.SimpleNamespace(rid="z")             # admitted mid-pass: left the queue, still waits for its room
    s2.__dict__[KF.NEEDS_ATTR] = {"gate:z": 30000, "gate:w": 20000}
    assert KF.need_max(s2) == 30000
    assert s2.__dict__[KF.NEEDS_ATTR] == {"gate:z": 30000}


def test_nobody_makes_room_for_a_head_whose_picture_waits():
    """It stays in the queue and is not read next (formhp_scheduler_hooks.reads_next): resting conversations stay on the card for as long as that takes. Whoever goes on past it keeps his ask."""
    for asks in ({"preload": 50000}, {"gate:picture": 50000}):
        t, s = _world([types.SimpleNamespace(rid="picture")], books={"wait": {"rid": "picture"}})
        s.__dict__[KF.NEEDS_ATTR] = dict(asks)
        assert KF.need_max(s) == 50000
        s._formhp_vision_air_wait = {"picture": {}}
        assert KF.need_max(s) == 0 and s.__dict__[KF.NEEDS_ATTR] == {} and KF.target_tokens(s) == TARGET
        s.waiting_queue.append(types.SimpleNamespace(rid="text"))
        assert KF.need_set(s, "gate:text", 40000) == 40000 and KF.need_set(s, "gate:picture", 50000) == 0 and KF.need_max(s) == 40000


def test_a_preload_ask_for_a_head_that_left_dies():
    """(3) the preload's watched head left the queue -> its ask is dead; a named head that waits keeps it alive."""
    t, s = _world([types.SimpleNamespace(rid="new")], books={"wait": {"rid": "old"}})
    s.__dict__[KF.NEEDS_ATTR] = {"preload": 50000}
    assert KF.need_max(s) == 0 and s.__dict__[KF.NEEDS_ATTR] == {}
    t2, s2 = _world([types.SimpleNamespace(rid="new")], books={"wait": {"rid": "new"}})
    s2.__dict__[KF.NEEDS_ATTR] = {"preload": 50000}
    assert KF.need_max(s2) == 50000 and s2.__dict__[KF.NEEDS_ATTR] == {"preload": 50000}


def test_need_set_of_a_dead_owner_is_refused_a_live_one_stores():
    """(4) need_set rejects an owner that does not live (returns 0, no entry); unknown names and unreadable readings store."""
    t, s = _world([], books={"wait": None})
    assert KF.need_set(s, "preload", 5000) == 0                 # nobody waits: refused
    assert KF.need_set(s, "gate:x", 5000) == 0                  # no head 'x' in the queue: refused
    assert s.__dict__[KF.NEEDS_ATTR] == {}
    t2, s2 = _world([types.SimpleNamespace(rid="x")])           # the preload's books are NOT up: unreadable -> lives anyway
    assert KF.need_set(s2, "preload", 5000) == 5000
    assert KF.need_set(s2, "gate:y", 4000) == 0                 # another head waits, not 'y'
    assert KF.need_set(s2, "gate:x", 4000) == 4000              # this one does: stored as before
    assert KF.need_max(s2) == 5000                              # the maximum over the LIVE asks (both under the base -> base aims)
    assert KF.target_tokens(s2) == max(TARGET, KF.need_max(s2)) == TARGET
    assert KF.need_set(s2, "gate:x", 30000) == 30000            # a living ask over the base lifts the target
    assert KF.target_tokens(s2) == 30000                         # the dead 'gate:y' never lifted it higher, the live 'x' now aims
