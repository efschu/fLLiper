# SPDX-License-Identifier: Apache-2.0
"""formhp-overbook-1107: the chunk room's give-back keeps the price of the extend batch it is taken for free; the CHUNK-FIT hold is booked at the rows
that run and released when the room it was paid from goes back unused; the OOM steps the overbooked prefill raised go back at once. CPU only.

Evidence: boot 230v7d (image rev 36c5913ee, ``boot_weg2_dkrnfnvfp4bbar1sw311071643_36c5913ee9_1107_164333.D.log``), card 0 = RTX 5090 (NVML 32607 MiB):
  * a 199-row pass (6a691760) launched; ``handback_pre_run`` ran the room's give-back step with the batch in hand and chunk_need 0 (rows_next = 0):
    "give 52 MiB (was 6470) for a 0-row chunk (fits 16384, remaining 0) -> ok (partial: card free 7509 MiB pays 6418 ...; keeps 1024)" -> the pass
    took the card to 309 MiB free (NEAR-OOM) while the ledger read booked=36928 {room 52, CHUNK-FIT need 5031} (the hold of the 6848-row DECISION, the
    pass that ran carried 199 rows);
  * a 1057-row pass (0a86a48f) launched: CHUNK-FIT rows=1216 need=2321 avail=3361 (free 3467, the room lent 2719), then "give 288 MiB (was 2719) ...
    card free 3517 MiB pays 2431" -> torch OOM 44 MiB with 1 MiB free in the cold stream, booked=33983 {room 288, CHUNK-FIT need 2322}; OOM-RESERVE 256 -> 384
    (the boot before, 0 -> 256 with booked=33897 {room 196, CHUNK-FIT need 1803});
  * FORMHP-ROOM-PAIR "9060 -> 166 MiB with no prefill forward in between" with the hold of the 8192-row decision (8662 MiB) still booked: 40446 MiB.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_ob_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RF = _sibling("test_formhp_roomflap_1028")     # _Card / _Ex / _fit: the give-back's fake card and executor
VT = _sibling("test_formhp_vramledger_1029")   # FakeMem / _booking / _store


def _room_230v7d(monkeypatch, free_mib=3517, lent_mib=2719, need_mib=2322):
    """Card free 3517 MiB, 2719 MiB lent, the 1057-row pass priced 2322 MiB, the give-back keeps 1024 MiB (line 400 + side 624)."""
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    card = RF._Card(free_mib=free_mib)
    ex = RF._Ex(transient_mib=lent_mib)
    f = RF._fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1024 * MIB, 400 * MIB, 0))
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (need_mib if rows >= 1000 else 0) * MIB)
    f._lend_avail0 = 1100 * MIB
    return f, ex, card


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the give-back with the batch in hand
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_230v7d_1704_44_without_the_batch_the_card_is_mapped_back_to_the_keep(monkeypatch):
    """The pre-fix behaviour (the round tick's call, no batch in hand): pays free - keep = 2493 MiB, the pass finds 1024 MiB. The reference for the next test."""
    f, ex, card = _room_230v7d(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient <= 300 * MIB, ex.transient // MIB  # 2719 - (3517 - 1024) = 226


def test_the_give_back_with_the_launching_batch_keeps_its_price_free(monkeypatch):
    f, ex, card = _room_230v7d(monkeypatch)
    f._launch_rows = 1057
    f.room(16384, 0, decode_live=False, long_queued=False)
    paid = 2719 - ex.transient // MIB
    # free 3517 - keep 1024 - the pass's 2322 = 171 MiB may go back; the rest stays lent until the pass is over
    assert paid <= 171 + 1, paid
    assert (card.free // MIB) - paid >= 1024 + 2322 - 1, "after the step the card still has keep + the pass's price free"


def test_the_199_row_pass_of_17_04_17_keeps_its_price_free_too(monkeypatch):
    f, ex, card = _room_230v7d(monkeypatch, free_mib=7509, lent_mib=6470, need_mib=1258)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (1258 if rows > 0 else 0) * MIB)
    f._launch_rows = 199
    f.room(16384, 0, decode_live=False, long_queued=False)
    paid = 6470 - ex.transient // MIB
    assert paid <= 7509 - 1024 - 1258 + 1, paid  # 5227 MiB, not the 6418 the log paid (309 MiB left free at the peak)
    assert paid > 4000, paid  # and the card still gets its experts back: the guard is not a wall


def _pending(monkeypatch):
    f, ex, card = _room_230v7d(monkeypatch)
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (2321 if rows >= 1000 else 0) * MIB)
    f._pend = 1216                 # decide() of this iteration: rows=1216 need=2321
    return f, ex, card


def test_a_width_decided_in_this_iteration_keeps_its_price_free_for_any_caller(monkeypatch):
    """handback_serve at the RUN boundary / the round tick have no batch in hand: the iteration's decision is the pass about to launch."""
    f, ex, card = _pending(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert 2719 - ex.transient // MIB <= 3517 - 1024 - 2321 + 1


def test_review_a1_a_refused_decision_does_not_hold_the_rows_whatever_forwards_ran(monkeypatch):
    """Review A1: no clock -- a decode forward between decisions must not keep a refused request's price. clear_pending ends it."""
    f, ex, card = _pending(monkeypatch)
    f._ran = None                  # only decode forwards since: note_forward (extend) never ran
    f.clear_pending("adder refused")
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient <= 300 * MIB


def test_review_a1_pre_run_clears_the_pending_decision_of_a_non_extend_iteration(monkeypatch):
    sched, fit, seen = _pre_run_world(monkeypatch)
    fit._pend = 5000
    fit.clear_pending = lambda why="": setattr(fit, "_pend", None)
    hooks.handback_pre_run(sched, _batch(0, extend=False))
    assert fit._pend is None
    fit._pend = 5000
    hooks.handback_pre_run(sched, None)                 # the adder refused every request: no batch at all
    assert fit._pend is None
    fit._pend = 5000
    hooks.handback_pre_run(sched, _batch(1057))         # an extend launches: its decision stays until note_forward counts the launch
    assert fit._pend == 5000


def test_the_launch_ends_the_pending_decision(monkeypatch):
    f, ex, card = _pending(monkeypatch)
    f.note_forward(11, 1057)
    assert f._pend is None


def test_review_a1_a_pair_state_is_no_pending_pass(monkeypatch):
    """Grown for the decision, no extend forward since, no batch in hand: the pair branch releases that hold, so it cannot also be a pass to protect."""
    f, ex, card = _pending(monkeypatch)
    f._grow_ct = 10
    f._ran = (9, 100)
    assert f._pending_decision_rows() == 0
    f._ran = (11, 100)
    assert f._pending_decision_rows() == 1216


def test_review_h2_the_batch_in_hand_wins_over_the_pending_decision(monkeypatch):
    f, ex, card = _pending(monkeypatch)
    f._pend = 6848                 # a wide decision of this iteration ...
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (2321 if rows >= 1000 else 100 if rows > 0 else 0) * MIB)
    f._launch_rows = 64            # ... but the batch in hand carries 64 rows
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert 2719 - ex.transient // MIB >= 3517 - 1024 - 100 - 2, 2719 - ex.transient // MIB


def test_the_switch_off_is_the_old_behaviour(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_PASS_NEED", "0")
    f, ex, card = _room_230v7d(monkeypatch)
    f._launch_rows = 1057
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient <= 300 * MIB


# ---------------------------------------------------------------------------------------------------------------------------
# 2. handback_pre_run hands the batch's rows to the room, only around the step
# ---------------------------------------------------------------------------------------------------------------------------
def _batch(rows, extend=True, verify=False):
    fm = types.SimpleNamespace(is_extend=lambda: extend, is_target_verify=lambda: verify, is_decode=lambda: not extend)
    return types.SimpleNamespace(forward_mode=fm, extend_num_tokens=rows, reqs=())


def _pre_run_world(monkeypatch):
    seen = []
    fit = types.SimpleNamespace(_launch_rows=0)

    class Ex:
        _handback = {"x": 1}

        def handback_advance(self, wait_ms=0.0, room_step=None):
            seen.append(int(fit._launch_rows))
            return "advanced"

    ex = Ex()
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(ke, "handback_eager_on", lambda: True)
    monkeypatch.setattr(ke, "handback_eager_wait_ms", lambda: 0.0)
    monkeypatch.setattr(hooks, "_side_pause", lambda what: False)
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit)
    return sched, fit, seen


def test_pre_run_hands_the_extend_rows_to_the_room_and_clears_them_after(monkeypatch):
    sched, fit, seen = _pre_run_world(monkeypatch)
    assert hooks._handback_pre_run_body(sched, _batch(1057)) == "advanced"
    assert seen == [1057] and fit._launch_rows == 0


def test_pre_run_decode_and_verify_batches_hand_over_nothing(monkeypatch):
    sched, fit, seen = _pre_run_world(monkeypatch)
    hooks._handback_pre_run_body(sched, _batch(0, extend=False))
    hooks._handback_pre_run_body(sched, _batch(9, extend=True, verify=True))
    assert seen == [0, 0]


def test_pre_run_clears_the_rows_when_the_advance_raises(monkeypatch):
    sched, fit, seen = _pre_run_world(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("x")

    ke.installed().handback_advance = boom
    assert hooks._handback_pre_run_body(sched, _batch(500)) is None
    assert fit._launch_rows == 0


def test_pre_run_switch_off_hands_nothing_over(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GIVEBACK_PASS_NEED", "0")
    sched, fit, seen = _pre_run_world(monkeypatch)
    hooks._handback_pre_run_body(sched, _batch(1057))
    assert seen == [0]


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the booking: the hold names the rows that run; a room given back unused takes the hold of the chunk it was lent for
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def led(_store):
    mem = VT.FakeMem(total_mib=32111)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(), key="k", boot="t1", mem=mem)
    led.book("experts", 31949, "load")
    old = vl._CARD["ledger"]
    vl._CARD["ledger"] = led
    yield led
    vl._CARD["ledger"] = old


_store = VT._store


def test_repro_230v7d_1704_17_the_hold_is_booked_at_the_rows_that_run(led, monkeypatch):
    """CHUNK-FIT decided 6848 rows (need 5030) with 6470 MiB lent; the pass that launched carries 199 rows."""
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (5030 if rows >= 6848 else 1258) * MIB)
    f = cf.ChunkFit(16384, 64)
    f._pend = 6848                                            # decide() of this iteration
    vl.hold("chunk room lent (held)", 6470, lent=True)
    vl.hold(cf.CHUNK_HOLD_NAME, 5030, lent=True)
    vl.hold("chunk room lent (held)", 52, lent=True)         # the give-back
    assert led.booked_mib("serve") > 32607                    # the log's 36928: the hold is unpaid once the room is gone
    vl.hold("chunk room lent (held)", 1243, lent=True)       # with the fix the step pays 7509 - 1024 - 1258 = 5227 of 6470 and the rest stays lent
    f.note_forward(11, 199)
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 1258
    assert led.booked_mib("serve") < 32607                    # 31949 + 1258 - 1243: the pass's price is paid by rows still lent
    f._pend = 6848
    f.note_forward(12, 6848)                                  # a pass of the decided width keeps what it was decided at (never raised, never cut)
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 1258


def test_a_pass_of_the_decided_width_keeps_its_hold(led, monkeypatch):
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: 5030 * MIB)
    f = cf.ChunkFit(16384, 64)
    f._pend = 6848
    vl.hold(cf.CHUNK_HOLD_NAME, 5030, lent=True)
    f.note_forward(3, 6848)
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 5030


def test_repro_230v7d_1704_42_a_room_given_back_unused_releases_its_chunk_hold(led, monkeypatch, caplog):
    """grow at forward 460, give-back with no forward in between (ROOM-PAIR): the 8192-row decision's 8662 MiB are not booked over the card."""
    f = cf.ChunkFit(16384, 64)
    f._decide_ct = 460
    f._note_room_grow()
    vl.hold("chunk room lent (held)", 9060, lent=True)
    vl.hold(cf.CHUNK_HOLD_NAME, 8662, lent=True)
    vl.hold("chunk room lent (held)", 166, lent=True)
    assert led.booked_mib("serve") > 40000
    with caplog.at_level(logging.WARNING):
        f._note_room_shrink(9060 * MIB, 166 * MIB, "prefill-done")
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) is None and f.room_pairs == 1
    assert led.booked_mib("serve") < 32607


def test_a_give_back_with_the_batch_in_hand_is_no_pair_and_keeps_the_hold(led):
    f = cf.ChunkFit(16384, 64)
    f._decide_ct = 460
    f._note_room_grow()
    vl.hold(cf.CHUNK_HOLD_NAME, 2322, lent=True)
    f._launch_rows = 1057
    f._note_room_shrink(2719 * MIB, 288 * MIB, "prefill-done")
    assert f.room_pairs == 0 and vl.held_mib(cf.CHUNK_HOLD_NAME) == 2322
    f._launch_rows = 0
    f._note_room_shrink(288 * MIB, 0, "prefill-done")   # the grow's mark survived: now (no forward ran) it IS a pair
    assert f.room_pairs == 1 and vl.held_mib(cf.CHUNK_HOLD_NAME) is None


def test_the_hold_stays_when_the_pass_ran_between_grow_and_give_back(led):
    f = cf.ChunkFit(16384, 64)
    f._decide_ct = 460
    f._note_room_grow()
    f._ran = (461, 6848)
    vl.hold(cf.CHUNK_HOLD_NAME, 5030, lent=True)
    f._note_room_shrink(6470 * MIB, 52 * MIB, "prefill-done")
    assert f.room_pairs == 0 and vl.held_mib(cf.CHUNK_HOLD_NAME) == 5030   # the pass's own end drops it (formhp_pfpool._ledger_pass_end)


# ---------------------------------------------------------------------------------------------------------------------------
# 4. the OOM steps the overbooked prefill raised go back at once
# ---------------------------------------------------------------------------------------------------------------------------
def _up(old, new, boot, scopes, fix=None, t=1.0):
    e = {"kind": "up", "boot": boot, "t": t, "old": old, "new": new, "need_mib": 44.0, "free_mib": 1.0, "scopes": scopes}
    if fix:
        e["fix"] = fix
    return e


_SC1 = {"chunk room lent (held)": 196.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 1803.0}
_SC2 = {"chunk room lent (held)": 288.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 2322.0}


def test_since_the_user_removed_the_lowering_a_stored_step_stays(monkeypatch):
    """Nothing is raised or lowered by itself; what stands in the store stays until somebody takes it away."""
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", raising=False)
    ent = {"oom_step_mib": 384, "events": [_up(0, 256, "auto-1107_160224", _SC1), _up(256, 384, "auto-1107_164424", _SC2)]}
    step, note = vl.oom_step_for_plan(ent, "auto-1107_190000", card=0, totals_mib=(32607, 20480, 20480))
    assert step == 384 and "until the user removes it" in note


@pytest.fixture
def lowering(monkeypatch):
    """The rule of 07.11. as the A/B reference (default off since 14.11.)."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


def test_repro_230v7d_card_0_goes_from_384_back_to_0_at_once(lowering):
    ent = {"oom_step_mib": 384, "events": [_up(0, 256, "auto-1107_160224", _SC1), _up(256, 384, "auto-1107_164424", _SC2)]}
    step, note = vl.oom_step_for_plan(ent, "auto-1107_190000", card=0, totals_mib=(32607, 20480, 20480))
    assert step == 0 and "at once" in note and vl.OOM_FIX_ID in note and "2 raise(s)" in note


def test_the_reset_is_an_event_of_its_own_and_happens_once():
    ent = {"oom_step_mib": 384, "events": [_up(0, 256, "b1", _SC1), _up(256, 384, "b2", _SC2)]}
    assert vl.oom_fix_reset(ent) == (0, 2, ent["events"][0])
    ent["oom_step_mib"] = 0
    ent["events"].append({"kind": "down", "boot": "b3", "t": 2.0, "old": 384, "new": 0, "fix_reset": vl.OOM_FIX_ID})
    assert vl.oom_fix_reset(ent) is None
    # an OOM of the fixed image is a new finding: its step stays (the event carries the fix id)
    ent["oom_step_mib"] = 128
    ent["events"].append(_up(0, 128, "b4", _SC2, fix=vl.OOM_FIX_ID))
    step, note = vl.oom_step_for_plan(ent, "b5", card=0, totals_mib=(32607, 20480, 20480))
    assert step == 128 and "at once" not in note


def test_only_the_overbooked_prefill_class_and_never_a_hand_set_step_is_reset():
    other = {"oom_step_mib": 256, "events": [_up(0, 256, "b1", {"kv-ahead": 355.0})]}          # another cause: no prefill-chunk hold
    assert vl.oom_fix_reset(other) is None
    seeded = {"oom_step_mib": 640, "events": [{"kind": "seed", "date": "26.10.", "old": 0, "new": 640}]}
    assert vl.oom_fix_reset(seeded) is None
    none = {"oom_step_mib": 256}
    assert vl.oom_fix_reset(none) is None
    # a later non-up event ends the run: only the raises after it count
    mixed = {"oom_step_mib": 384, "events": [_up(0, 128, "b0", _SC1), {"kind": "down", "old": 128, "new": 0}, _up(128, 384, "b1", _SC2)]}
    assert vl.oom_fix_reset(mixed)[0] == 128


def test_the_reset_switch_off_keeps_the_stepwise_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET", "0")
    ent = {"oom_step_mib": 384, "events": [_up(0, 256, "b1", _SC1), _up(256, 384, "b2", _SC2)]}
    assert vl.oom_fix_reset(ent) is None
    step, _ = vl.oom_step_for_plan(ent, "b3", card=0, totals_mib=(32607, 20480, 20480))
    assert step == 384


def test_first_serve_records_the_reset_in_the_store(_store, lowering):
    key = "02908efafd81d0b2/32607-20480-20480-14500-14500MiB/6seats"
    ent = {"oom_step_mib": 384, "events": [_up(0, 256, "b1", _SC1), _up(256, 384, "b2", _SC2)]}
    vl.update_card(key, 0, lambda e: e.update(ent), _store)
    pl = vl.plan_ledger(key=key, totals_mib=(32607, 20480, 20480), user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    assert pl.cards[0].oom_step_mib == 0 and "at once" in pl.cards[0].oom_note
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=pl.cards[0], key=key, boot="b3",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=(32607, 20480, 20480))
    led._first_serve()
    stored = vl.card_entry(key, 0, _store)
    assert stored["oom_step_mib"] == 0
    assert stored["events"][-1]["kind"] == "down" and stored["events"][-1]["fix_reset"] == vl.OOM_FIX_ID
    assert vl.oom_fix_reset(stored) is None
    pl2 = vl.plan_ledger(key=key, totals_mib=(32607, 20480, 20480), user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b4")
    assert pl2.cards[0].oom_step_mib == 0


def test_a_new_oom_event_carries_the_fix_id(_store):
    key = "k-fix"
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(), key=key, boot="b9",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=(32607, 20480, 20480))
    led.on_oom(alloc=44 * MIB, device_allocated=30000 * MIB, device_free=MIB)
    ev = vl.card_entry(key, 0, _store)["events"][-1]
    assert ev["kind"] == "up" and ev["fix"] == vl.OOM_FIX_ID


def test_review_h1_the_rebook_compares_rows_not_prices(led, monkeypatch):
    """A pass of the decided width keeps its hold even when the price function now answers lower (pool credit moved)."""
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: 3000 * MIB)
    f = cf.ChunkFit(16384, 64)
    f._pend = 6848
    vl.hold(cf.CHUNK_HOLD_NAME, 5030, lent=True)
    f.note_forward(5, 6848)
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 5030
    f._pend = 6848
    f.note_forward(6, 199)
    assert vl.held_mib(cf.CHUNK_HOLD_NAME) == 3000


def test_review_h3_a_pair_does_not_release_a_newer_decisions_hold(led):
    f = cf.ChunkFit(16384, 64)
    f._decide_ct = 460
    f._decide_seq = 3
    f._note_room_grow()                 # grown under decision 3 ...
    f._decide_seq = 4                   # ... a newer decision made its own hold
    vl.hold(cf.CHUNK_HOLD_NAME, 2322, lent=True)
    f._note_room_shrink(2719 * MIB, 0, "prefill-done")
    assert f.room_pairs == 1 and vl.held_mib(cf.CHUNK_HOLD_NAME) == 2322


def test_review_a2_the_reset_needs_the_signature_of_this_fault():
    only_hold = {"oom_step_mib": 128, "events": [_up(0, 128, "b1", {"prefill chunk (FORMHP-CHUNK-FIT need)": 900.0})]}   # a prefill OOM, no room
    assert vl.oom_fix_reset(only_hold) is None
    hold_below_room = {"oom_step_mib": 128, "events": [_up(0, 128, "b1", {"chunk room lent (held)": 3000.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 900.0})]}
    assert vl.oom_fix_reset(hold_below_room) is None            # the room pays the hold: not the unpaid-hold fault
    assert vl.oom_fix_reset({"oom_step_mib": 384, "events": [_up(0, 256, "b1", _SC1), _up(256, 384, "b2", _SC2)]})[0] == 0
    # eligibility is "no fix field" (or a listed older id), not "differs from the current id"
    other = {"oom_step_mib": 128, "events": [_up(0, 128, "b1", _SC2, fix="some-other-fix")]}
    assert vl.oom_fix_reset(other) is None


def test_review_h4_the_pass_hold_is_named_apart_from_the_return(monkeypatch):
    f, ex, card = _room_230v7d(monkeypatch)
    ex._handback = {}
    f._launch_rows = 1057
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex._handback.get("pass_held_open") is True and "t_pass_held0" in ex._handback
    f._launch_rows = 0
    f._pend = None
    f.room(16384, 0, decode_live=False, long_queued=False)     # the next step after the pass: not held for it any more
    assert ex._handback["pass_held_open"] is False and ex._handback["pass_held_ms"] >= 0.0


# ---------------------------------------------------------------------------------------------------------------------------
# 5. the event: "admission refuses" releases the pass price in the same pass; the 2 s clock is only the emergency brake
# ---------------------------------------------------------------------------------------------------------------------------
def _refusal_world(monkeypatch):
    from flliper.srt import formhp_room_gate as RG

    monkeypatch.setattr(RG, "note_refused", lambda *a, **k: None)
    f, ex, card = _pending(monkeypatch)
    t = {"v": 100.0}
    f.clock = lambda: t["v"]
    f._pend_t = t["v"]
    asked = []
    ex.request_safe_point = lambda why: asked.append(why)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    sched = types.SimpleNamespace(_formhp_chunk_fit=f)
    return sched, f, ex, card, t, asked


def test_event_admission_refused_releases_the_price_in_the_same_pass(monkeypatch):
    sched, f, ex, card, t, asked = _refusal_world(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)
    held_for_pass = ex.transient // MIB
    assert 2719 - held_for_pass <= 3517 - 1024 - 2321 + 1          # before the event the pass price stands in front of the give-back
    hooks.note_admit_refused(sched, req=object(), res=None, adder=types.SimpleNamespace(can_run_list=[]))
    assert f._pend is None and f.pend_refusal_releases == 1 and len(asked) == 1 and "admission refused" in asked[0]
    f.room(16384, 0, decode_live=False, long_queued=False)           # SAME pass, the clock has not moved
    assert t["v"] == 100.0 and ex.transient <= 300 * MIB, ex.transient // MIB


def test_mutant_timer_only_stays_held_until_the_clock(monkeypatch):
    """Without the event (what the timer-only version does) the price stands in the same pass; only the brake frees it, with its own line."""
    sched, f, ex, card, t, asked = _refusal_world(monkeypatch)
    f.room(16384, 0, decode_live=False, long_queued=False)
    assert ex.transient // MIB > 300 and f._pend == 1216 and asked == []
    t["v"] += cf.PENDING_BRAKE_S + 0.1
    assert f._pending_decision_rows() == 0 and f.pend_brakes == 1 and f._pend is None


def test_the_brake_names_itself(monkeypatch, caplog):
    sched, f, ex, card, t, asked = _refusal_world(monkeypatch)
    t["v"] += cf.PENDING_BRAKE_S + 0.5
    with caplog.at_level(logging.WARNING):
        f._pending_decision_rows()
    assert any("FORMHP-GIVEBACK-PASS BRAKE" in r.getMessage() for r in caplog.records)


def test_a_refusal_beside_an_added_request_keeps_the_price(monkeypatch):
    sched, f, ex, card, t, asked = _refusal_world(monkeypatch)
    hooks.note_admit_refused(sched, req=object(), res=None, adder=types.SimpleNamespace(can_run_list=[object()]))
    assert f._pend == 1216 and asked == []


def test_a_refusal_with_nothing_pending_asks_for_nothing(monkeypatch):
    sched, f, ex, card, t, asked = _refusal_world(monkeypatch)
    f._pend = None
    hooks.note_admit_refused(sched, req=object(), res=None, adder=types.SimpleNamespace(can_run_list=[]))
    assert asked == []


def test_the_refusal_releases_the_chunk_hold_of_the_decision_that_will_not_run(led, monkeypatch):
    f = cf.ChunkFit(16384, 64)
    f._pend = 6848
    vl.hold(cf.CHUNK_HOLD_NAME, 5030, lent=True)
    assert f.release_refused("x") is True and vl.held_mib(cf.CHUNK_HOLD_NAME) is None
    assert f.release_refused("x") is False


# ---------------------------------------------------------------------------------------------------------------------------
# 6. 230v7e (a53682ab0, image WITHOUT this fix), the death: the same class with the numbers of the log
# ---------------------------------------------------------------------------------------------------------------------------
def _death_230v7e(monkeypatch, led, launch_rows):
    """PFGAP pass=193 rows=14230 -> "give 332 MiB (was 10655) for a 0-row chunk ... card free 11669 MiB pays 10323; keeps 1152" -> OOM 84/96 MiB with
    5-19 MiB free, booked=38276 {room 332, CHUNK-FIT need 6701}. Entries here: 38276 - 6701 + 332 = 31907."""
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    card = RF._Card(free_mib=11669)
    ex = RF._Ex(transient_mib=10655)
    f = RF._fit(monkeypatch, card, ex)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1152 * MIB, 400 * MIB, 0))
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: (6701 if rows >= 1000 else 0) * MIB)
    f._lend_avail0 = 1200 * MIB
    vl.hold("chunk room lent (held)", 10655, lent=True)
    vl.hold(cf.CHUNK_HOLD_NAME, 6701, lent=True)
    f._launch_rows = launch_rows
    f.room(16384, 0, decode_live=False, long_queued=False)
    return f, ex, card


def test_repro_230v7e_death_without_the_batch_the_ledger_is_booked_over_the_card(led, monkeypatch):
    led.release("experts")
    led.book("experts", 31907, "load")
    # formhp-overbook-1109: the reference of what a53682ab0 did -- nothing marks the chunk as pending here (no decide ran), so the 1109 release of a FINISHED pass's need
    # (``_release_done_hold``: no rows left, no batch, no pending decision, no pass in flight) would take the hold; switched off, the 1107 reference stands
    monkeypatch.setattr(cf.ChunkFit, "_release_done_hold", lambda self, remaining, cause: None)
    f, ex, card = _death_230v7e(monkeypatch, led, launch_rows=0)      # what a53682ab0 did
    assert led.booked_mib("serve") > 38000                             # the log's 38276 > 32607
    assert ex.transient <= 400 * MIB


def test_230v7e_death_with_the_batch_in_hand_booked_stays_within_the_card_and_the_chunk_is_paid(led, monkeypatch):
    led.release("experts")
    led.book("experts", 31907, "load")
    f, ex, card = _death_230v7e(monkeypatch, led, launch_rows=14230)
    paid = 10655 - ex.transient // MIB
    assert paid <= 11669 - 1152 - 6701 + 1, paid                        # 3816 MiB may go back; 6839 MiB stay lent for the 14230-row pass
    assert (11669 - paid) >= 1152 + 6701 - 1                            # the card keeps the line + the chunk's price free
    assert led.booked_mib("serve") <= 32607, led.booked_mib("serve")    # booked <= the card's total: the pass is paid by rows still lent


# ---------------------------------------------------------------------------------------------------------------------------
# 7. 230v7f: a NEAR-OOM line printed the booking of the window closed beside the scopes of 8 s later
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_230v7f_the_carried_booking_prints_its_own_scopes(led):
    mem = led.mem
    mem.free = 300                                             # the pass window's peak: 300 MiB free
    vl.hold("chunk room lent (held)", 196, lent=True)
    vl.hold(cf.CHUNK_HOLD_NAME, 1100, lent=True)
    led.close_window("map-up (test)")                         # the window closes with THIS booking
    mem.free = 6000                                           # 8 s later: the card has room, a new lend and a kept pool are booked
    vl.hold(cf.CHUNK_HOLD_NAME, 0)
    vl.hold("chunk room lent (held)", 9660, lent=True)
    vl.hold("kept pass pool (FORMHP-PFPOOL)", 4054, lent=True)
    led.watch("prefill", force=True)
    near = [ln for ln in led.lines if "NEAR-OOM" in ln]
    assert near, led.lines
    ln = near[-1]
    assert "chunk room lent (held) 196" in ln and "prefill chunk (FORMHP-CHUNK-FIT need) 1100" in ln and "as booked when the window closed" in ln
    head = ln.split("|")[0]
    assert "9660" not in head and "kept pass pool" not in head
