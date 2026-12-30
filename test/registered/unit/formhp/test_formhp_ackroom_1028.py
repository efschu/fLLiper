# SPDX-License-Identifier: Apache-2.0
"""formhp-ackroom-1028: a long prompt's chunk room is never refused "the last table record is not acked by both peers yet"
because a fill or a stage grow published a record just before it. CPU only.

formb155 (``boot_..._c771eb0a5c_1028_181556``): 4 such refusals, each right after a published record -- after
a fill landed (a give-back's fill "promoted=699" while a 16676-row prompt waited; the room then demoted them again) and
after "grow kv_tokens=75776->131072" (the chunk ran at 512 rows, the room came one pass later as a second grow).
A COMMIT is acked at the peers' NEXT round start -- exactly the chunk that then ran narrow.

Pinned (one file, plain pytest, never -n):
  * a pending room (KV-AHEAD target from the queue) holds the fill: none starts, a job in flight stops without a flip
    (no record); bounded by FILL_ROOM_HOLD_S; the standing room never holds it; with no target the fill runs as before;
  * a stage grow in the tick a room is pending books the room too (one change, one record); the standing room is not booked;
    a refused stage grow leaves the room as it was.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ar_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "FILL_MAX_MS", 1e9)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _lent_world():
    w = KV._card_world()
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.t = t
    w.ex.set_transient(600)  # 3 rows per layer lent
    assert w.ex.k == 3
    return w


def _given_back():
    """A lend given back for the decode with the fill still owed (the scheduler's next tick fills)."""
    w = _lent_world()
    ex = w.ex
    ex.handback_start("prefill-done")
    real = ex.fill_free
    ex.fill_free = lambda *a, **k: None
    ex.set_transient(0)
    ex.fill_free = real
    assert ex.k == 6 and ex._want_fill
    return w


def test_repro_formb155_a_pending_room_holds_the_fill_no_record_before_its_lend():
    """RED on c771eb0a5: the give-back's fill promotes the lent experts back (a COMMIT record) while the next long prompt's
    room is already predicted -- its lend then finds the record unacked and the expert promoted is demoted again."""
    w = _given_back()
    ex = w.ex
    ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True)  # the next long prompt is queued (ahead_tick)
    n0 = len(w.store.mover.calls)
    assert ex.fill_free() is None
    assert len(w.store.mover.calls) == n0  # no fill batch issued, no record
    assert ex._want_fill and ex.counters.get("fill_held_for_room", 0) == 1
    ch = ex.set_transient(600)  # the room's lend: the slots are still free
    assert ch.direction == "grow" and ex.k == 3


def test_the_hold_is_bounded_and_the_standing_room_never_holds():
    w = _given_back()
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True)
    w.t["now"] += ke.FILL_ROOM_HOLD_S + 1.0  # the prompt did not reach its chunk within the bound: the decode gets its experts
    n0 = len(w.store.mover.calls)
    w.ex.fill_free()
    assert len(w.store.mover.calls) > n0
    w2 = _given_back()
    w2.ex.ahead_target(3, why="stage 1000 standing room 600 MiB", standing=True)
    n0 = len(w2.store.mover.calls)
    w2.ex.fill_free()
    assert len(w2.store.mover.calls) > n0  # the standing room only keeps copies, it never holds a fill
    w3 = _given_back()
    n0 = len(w3.store.mover.calls)
    w3.ex.fill_free()  # no target: the fill runs as before
    assert len(w3.store.mover.calls) > n0


def _tick(monkeypatch, room, standing=False):
    w = KV._world()
    ke.install(w.ex)
    caps = []
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: caps.append(tokens) or tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 4000, 7000))
    monkeypatch.setattr(ke, "ahead_on", lambda: False)  # the stage branch alone (no copy-down in this fake)
    monkeypatch.setattr(ke, "predict_room", lambda sched, ex, now=None: (room, standing))
    published = []
    base_pub = w.ex.publish
    w.ex.publish = lambda cells: (published.append(len(cells)), base_pub(cells))
    return w, caps, published


def test_repro_formb155_a_stage_grow_books_the_pending_room_in_one_record(monkeypatch):
    """RED on c771eb0a5: the stage grow published alone, the room stayed unbooked -- its own grow was the second record."""
    w, caps, published = _tick(monkeypatch, room=100)
    s = KV._sched(waiting_tokens=(3500,))
    ke.scheduler_tick(s)
    assert w.ex.tokens == 4000 and caps == [4000]
    assert w.ex.transient == 100 and not w.ex.room_owed and ke.room_in_use(w.ex)
    assert w.ex.counters["grow"] == 1 and len(published) == 1  # stage + room: one change, one record


def test_the_standing_room_is_not_booked_by_a_stage_grow(monkeypatch):
    w, caps, published = _tick(monkeypatch, room=100, standing=True)
    ke.scheduler_tick(KV._sched(waiting_tokens=(3500,)))
    assert w.ex.tokens == 4000 and w.ex.transient == 0


def test_a_refused_stage_grow_leaves_the_room_as_it_was(monkeypatch):
    w, caps, published = _tick(monkeypatch, room=100)
    w.state["busy"] = "the last table record is not acked by both peers yet"
    ke.scheduler_tick(KV._sched(waiting_tokens=(3500,)))
    assert w.ex.tokens == 1000 and w.ex.transient == 0


# ---------------------------------------------------------------------------------------------------------------------------
# review of 0b31e235f (qwen_last_nf_1028_8.md) + qwen_last_nf_1028_10.md (b)/(c): the owed room's booking into a stage grow
# ---------------------------------------------------------------------------------------------------------------------------
def _owed_world():
    """600 lent, the prefill done: the rest is OWED (the card could not pay it at the last chunk)."""
    w = _lent_world()
    w.ex.room_owed = True
    return w


def test_review1_a_refused_stage_grow_keeps_the_owed_mark_and_counts_nothing():
    """RED on c771eb0a5: the except path restored the transient but not ``room_owed`` (set False when the take repaid it whole)
    nor ``room_to_kv_mib`` -- the rest then read as a room IN USE (room_in_use True: the DEADBAND holds it again, the swap
    repair beside the decode stays shut)."""
    w = _owed_world()
    ex = w.ex
    w.state["busy"] = "the last table record is not acked by both peers yet"
    with pytest.raises(ke.ElasticRefused):
        ex.grow(7000, why="stage")
    assert ex.transient == 600 and ex.room_owed is True and not ke.room_in_use(ex)
    assert "room_to_kv_mib" not in ex.counters


def test_a_failing_stage_grow_rolls_back_and_re_raises(monkeypatch):
    """qwen_last_nf_1028_10.md (b): any exception inside ``_grow`` (not only a refusal) restores x_owed0 and re-raises."""
    w = _owed_world()
    ex = w.ex
    ex.counters["room_to_kv_mib"] = 7

    def boom(*a, **k):
        assert ex.transient < 600  # the owed room was booked into this grow before it failed
        raise RuntimeError("tms_set_spans rc=2")

    monkeypatch.setattr(ex, "_grow", boom)
    with pytest.raises(RuntimeError, match="rc=2"):
        ex.grow(7000, why="stage")
    assert ex.transient == 600 and ex.room_owed is True and ex.counters["room_to_kv_mib"] == 7


def test_owed_room_to_kv_full_repayment_partial_and_the_take_guard(monkeypatch):
    """qwen_last_nf_1028_10.md (c): a stage that needs at least the rest repays it whole (room_owed False); one that needs
    less takes that part (still owed); a stage needing no byte more, a lower stage, or a room not owed take nothing."""
    w = _owed_world()
    ex = w.ex
    need = {"t": {ex.tokens: 1000}}
    monkeypatch.setattr(ex, "kv", types.SimpleNamespace(need=lambda t, boot: need["t"].get(int(t), 1000)))
    monkeypatch.setattr(ex, "gdn", None)
    t0 = int(ex.tokens)
    need["t"][t0 + 64] = 1000  # no byte more: take <= 0
    assert ex._owed_room_to_kv(t0 + 64) is None and ex.transient == 600 and ex.room_owed
    assert ex._owed_room_to_kv(t0) is None and ex._owed_room_to_kv(t0 - 64) is None  # not a grow
    need["t"][t0 + 128] = 1250  # 250 of the 600
    assert ex._owed_room_to_kv(t0 + 128) == 600 and ex.transient == 350 and ex.room_owed is True
    need["t"][t0 + 4096] = 99999  # more than the rest: repaid whole
    assert ex._owed_room_to_kv(t0 + 4096) == 350 and ex.transient == 0 and ex.room_owed is False
    ex.transient, ex.room_owed = 600, False  # a room IN USE is never booked into the KV
    assert ex._owed_room_to_kv(t0 + 4096) is None and ex.transient == 600


def test_review2_a_refused_lend_leaves_the_open_hand_back_open(monkeypatch):
    """RED on c771eb0a5: set_transient closed the open hand-back line (INTERRUPTED by a new lend) BEFORE the grow; the grow
    was refused, the line stayed closed and the next one counted the same rows again."""
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    w = _lent_world()
    ex = w.ex
    ex.handback_start("prefill-done")
    w.state["busy"] = "the last table record is not acked by both peers yet"
    with pytest.raises(ke.ElasticRefused):
        ex.set_transient(800)
    assert ex._handback is not None and getattr(ex, "last_handback", None) is None and ex.transient == 600
    w.state["busy"] = None
    ex.set_transient(800)  # the lend stands: now the line ends, named, with the rest lent before it
    assert ex._handback is None and ex.last_handback["interrupted"] == "a new chunk-room lend"
    assert ex.last_handback["residue_mib"] == 600 / 2**20


def test_review3_a_new_long_prefill_closes_a_repaid_hand_back_whose_fill_is_pending():
    """RED on c771eb0a5: with the transient repaid (0) and lent rows still waiting for their fill, ``handback_reuse`` returned
    None -- the line closed only via the refill ask and timed the next request."""
    w = _given_back()
    ex = w.ex
    assert ex.transient == 0 and ex._handback is not None and ex.lent_pending()[0] > 0
    rec = ex.handback_reuse()
    assert rec and rec["interrupted"] and ex._handback is None


def test_review3_nothing_pending_nothing_closed_by_reuse():
    w = _given_back()
    ex = w.ex
    ex.fill_free()  # the fill lands every lent row
    ex.handback_check()
    assert ex._handback is None
    assert ex.handback_reuse() is None
