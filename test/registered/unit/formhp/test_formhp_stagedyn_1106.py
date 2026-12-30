# SPDX-License-Identifier: Apache-2.0
"""formhp-stagedyn-1106 (plan-1106 item 2, builder (a)): the swap staging's booked room and the swap's hard line above near-OOM are
held in the give-back's keep / the room's floor only while the staging can need them. CPU only, one file, plain pytest, never -n.

Evidence: 230ee (49577cff8, boot_weg2_dkrnfnvfp4bbar1sw311061527_49577cff85_1106_152743.D.log, TP0) "keeps 2560 = line 400 +
decode cache 512 MiB + side 1648" (floor = SWAP_HARD 512 + booked staging 256 + OOM step 1792) with "no swap job in flight"; the plan's
floor without them is 2192 (near-OOM 400 + user reserve 0 + OOM step 1792). The predecessor's "side 1136" was keep - line - cache, not a
sum of side books: the staging book is 256 MiB (swap_stage_book_mib, env default), the sampling verify 136 MiB.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


def _driver(**kw):
    d = dict(state="idle", backlog=0, _plan_fut=None, _urgent_until=0.0, _stage_start_t=0.0, _stage_done_t=0.0)
    d.update(kw)
    return types.SimpleNamespace(**d)


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    for k in ("FLLIPER_FORMHP_STAGE_DYNAMIC", "FLLIPER_FORMHP_STAGE_HOLD_S", "FLLIPER_FORMHP_HANDBACK_KEEP_STAGE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "LEND_KEEP_OOM_STEP_MIB", 0)
    monkeypatch.setattr(cf, "ROOM_OWED_STEP_MIB", 0, raising=False)  # the floor alone (the owed step has its own tests)
    monkeypatch.setattr(cf, "_stage_book_mib", lambda: 256)
    monkeypatch.setattr(cf, "_swap_hard_mib", lambda: 512)
    monkeypatch.setattr(cf, "decode_verify_bytes", lambda: 136 * MIB)
    monkeypatch.setattr(SC, "_INSTALLED", _driver())
    cf.stage_reset()
    cf._STAGE["t0"] = time.monotonic() - 10_000.0  # the boot is old: past any hold
    yield
    cf.stage_reset()


def _floor():
    return cf.ChunkFit.lend_keep_floor_bytes()


# ---------------------------------------------------------------------------------------------------------------------------
# 1. predicates: the staging room is free only with no sign of a swap job and no prefill
# ---------------------------------------------------------------------------------------------------------------------------

def test_no_cascade_driver_is_the_old_unconditional_booking(monkeypatch):
    monkeypatch.setattr(SC, "_INSTALLED", None)
    assert cf.stage_demand() == "no driver"
    assert cf.handback_stage_bytes() == 256 * MIB
    assert _floor() == (512 + 256) * MIB  # hard line 512 + booked staging, exactly the pre-1106 floor


def test_idle_driver_past_the_hold_releases_the_staging_room_and_the_hard_line():
    assert cf.stage_demand() == ""
    assert cf.handback_stage_bytes() == 0
    assert _floor() == 400 * MIB  # near-OOM alone: 368 MiB lower than the booked floor (512 + 256)
    p = cf.handback_keep_parts(0)
    assert p["stage"] == 0 and p["keep"] == (400 + 136) * MIB


@pytest.mark.parametrize("sign,why", [
    ("job", "job"), ("planning", "planning"), ("backlog", "backlog"), ("urgent", "urgent"), ("ahead", "ahead"),
])
def test_every_swap_sign_books_the_staging_room(monkeypatch, sign, why):
    d = _driver()
    if sign == "job":
        d.state = "staging_down"
    elif sign == "planning":
        d._plan_fut = object()
    elif sign == "backlog":
        d.backlog = 3
    elif sign == "urgent":
        d._urgent_until = time.monotonic() + 5.0
    else:
        d._ahead_due = (time.monotonic(), True)
    monkeypatch.setattr(SC, "_INSTALLED", d)
    assert cf.stage_demand() == why
    assert cf.handback_stage_bytes() == 256 * MIB
    assert _floor() == (512 + 256) * MIB
    assert cf.handback_keep_parts(0)["stage"] == 256 * MIB


def test_a_prefill_waiting_books_the_staging_room():
    cf.note_prefill_waiting(True)
    assert cf.stage_demand() == "prefill waits"
    assert cf.handback_stage_bytes() == 256 * MIB
    cf.note_prefill_waiting(False)
    assert cf.handback_stage_bytes() == 0


def test_the_hold_after_the_last_swap_activity_books_it(monkeypatch):
    now = time.monotonic()
    monkeypatch.setattr(SC, "_INSTALLED", _driver(_stage_done_t=now - 3.0))
    cf._STAGE["hold_s"] = 20.0
    assert cf.stage_demand(now).startswith("hold 3/20")
    assert cf.handback_stage_bytes() == 256 * MIB
    monkeypatch.setattr(SC, "_INSTALLED", _driver(_stage_done_t=now - 30.0))
    assert cf.stage_demand(now) == "" and cf.handback_stage_bytes() == 0


def test_the_boot_start_holds_before_any_job_ran(monkeypatch):
    cf._STAGE["t0"] = None  # first decision of the boot: the hold counts from here
    assert cf.stage_demand().startswith("hold ")
    assert cf.handback_stage_bytes() == 256 * MIB


def test_a_pass_being_sized_books_the_staging_whatever_the_keep_released(monkeypatch):
    """CHUNK-FIT's side book (side_transient_bytes): a job may start in the middle of any pass."""
    assert cf.handback_stage_bytes() == 0
    assert cf.side_transient_bytes()[1] == 256 * MIB


def test_switch_off_is_the_booked_room_always(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_DYNAMIC", "0")
    assert cf.handback_stage_bytes() == 256 * MIB
    assert _floor() == (512 + 256) * MIB
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_KEEP_STAGE", "0")  # the older switch still wins: no staging book at all
    assert cf.handback_stage_bytes() == 0


def test_staging_pending_reads_only_host_attributes(monkeypatch):
    monkeypatch.setattr(SC, "_INSTALLED", None)
    assert SC.staging_pending()[0] == "no driver"
    monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace())  # a driver without any field: idle, no history
    assert SC.staging_pending() == ("", 0.0)
    monkeypatch.setattr(SC, "_INSTALLED", types.SimpleNamespace(state=object(), __getattr__=None))  # unreadable -> booked
    assert SC.staging_pending()[0] in ("job", "unreadable")


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the effect: more expert rows come back when no swap job can start; the booking returns with the job (the recall)
# ---------------------------------------------------------------------------------------------------------------------------

class _Card:
    def __init__(self, free_mib):
        self.free = free_mib * MIB

    def torch_stub(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                     mem_get_info=lambda *a, **k: (self.free, 32111 * MIB), current_device=lambda: 0,
                                     current_stream=lambda: types.SimpleNamespace(cuda_stream=0))
        return types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib):
        self.transient = transient_mib * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.last_handback = None

    def set_transient(self, n):
        old, self.transient = self.transient, int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=120.0 if n > old else 60.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _giveback(monkeypatch, free_mib=3500, held_mib=4000):
    """The 230ee shape: a 4000 MiB room lent, the card has 3500 MiB driver-free, the pre-lend card had 4000 MiB avail, the OOM step is
    1792 MiB (floor 512 + 256 + 1792 = 2560 booked, 400 + 1792 = 2192 released), the give-back runs at the prefill's end with a decode
    running (the real handback_keep_bytes decides the plan keep)."""
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 1792)
    card, ex = _Card(free_mib), _Ex(held_mib)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    f = cf.ChunkFit(16384, 64)
    f._lend_avail0 = 4000 * MIB
    f.room(16384, 0, decode_live=True, long_queued=False)
    return f, ex


def test_released_stage_gives_368_MiB_more_rows_back(monkeypatch, caplog):
    """RED before 1106: the floor 2560 kept 2560 of the card's 3500 -> 3060 MiB stayed lent; released: floor 2192 -> 2692 stay lent."""
    caplog.set_level(logging.INFO)
    f, ex = _giveback(monkeypatch)
    assert ex.transient == 2692 * MIB, ex.transient // MIB
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-STAGE-ROOM" in r.getMessage()]
    assert msgs and "RELEASED" in msgs[0] and "368 MiB" in msgs[0]


def test_released_stage_pays_more_than_the_booked_floor(monkeypatch):
    f, ex = _giveback(monkeypatch, free_mib=3500, held_mib=4000)
    released_paid = 4000 - ex.transient // MIB
    monkeypatch.setattr(SC, "_INSTALLED", _driver(backlog=2))  # a plan with pairs left: the staging may start any boundary
    f2, ex2 = _giveback(monkeypatch, free_mib=3500, held_mib=4000)
    booked_paid = 4000 - ex2.transient // MIB
    assert released_paid - booked_paid == 368, (released_paid, booked_paid)  # 256 booked staging + 112 hard line above near-OOM


def test_swap_start_recalls_the_booking_for_the_next_giveback(monkeypatch):
    f, ex = _giveback(monkeypatch, free_mib=3500, held_mib=4000)
    assert cf._STAGE["released"] is True
    # a job starts: the demand is back at once (the floor, the keep parts and the fill line read it)
    monkeypatch.setattr(SC, "_INSTALLED", _driver(state="staging_down"))
    assert cf.handback_stage_bytes() == 256 * MIB and _floor() == (512 + 256 + 1792) * MIB
    ex.transient = 1000 * MIB
    f._room_wait_held = None
    f._room_retry_t = 0.0
    cf._STAGE["released"] = True
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert cf._STAGE["released"] is False and cf._STAGE["holds"] >= 1  # the give-back's keep is held again


def test_recall_mutant_is_caught(monkeypatch):
    """A staging_pending that never reports a job (the mutant 'no recall') leaves the stage released while a job stages: the test
    above fails on it -- here the statement itself."""
    monkeypatch.setattr(SC, "_INSTALLED", _driver(state="staging_down"))
    assert cf.handback_stage_bytes() == 256 * MIB
    monkeypatch.setattr(SC, "staging_pending", lambda: ("", 0.0))
    assert cf.handback_stage_bytes() == 0  # what the mutant would do: the booked room gone under a running job


# ---------------------------------------------------------------------------------------------------------------------------
# 3. learning: a job that meets the released stage short of room is named, counted, and lengthens the hold
# ---------------------------------------------------------------------------------------------------------------------------

def test_a_shortfall_is_named_counted_and_doubles_the_hold(caplog):
    caplog.set_level(logging.INFO)
    cf._STAGE["released"] = True
    cf._STAGE["hold_s"] = 5.0
    cf.note_swap_start(time.monotonic(), time.monotonic() - 40.0)
    cf.note_stage_room(free=600 * MIB, hard=512 * MIB, room=0, book=256 * MIB)  # 88 MiB beside the hard line against 256 booked
    assert cf._STAGE["short_jobs"] == 1 and cf._STAGE["short_mib_max"] == 168
    assert cf.stage_hold_s() >= 50.0  # max(2 x 5, 1.25 x the 40 s gap the surprise came after)
    assert any("FORMHP-STAGE-ROOM SHORTFALL" in r.getMessage() for r in caplog.records)
    cf.note_stage_room(free=600 * MIB, hard=512 * MIB, room=0, book=256 * MIB)  # once per job
    assert cf._STAGE["short_jobs"] == 1


def test_a_job_that_finds_its_room_is_no_shortfall():
    cf._STAGE["released"] = True
    cf.note_swap_start(time.monotonic(), time.monotonic() - 40.0)
    cf.note_stage_room(free=2300 * MIB, hard=512 * MIB, room=1500 * MIB, book=256 * MIB)
    assert cf._STAGE["short_jobs"] == 0
    cf._STAGE["released"] = False  # a start on a held stage is no surprise whatever the room
    cf.note_swap_start(time.monotonic(), 0.0)
    cf.note_stage_room(free=600 * MIB, hard=512 * MIB, room=0, book=256 * MIB)
    assert cf._STAGE["short_jobs"] == 0


def test_clean_starts_shorten_the_hold_again():
    cf._STAGE["hold_s"] = 40.0
    for _ in range(cf.STAGE_CLEAN_STARTS):
        cf._STAGE["released"] = True
        cf.note_swap_start(time.monotonic(), time.monotonic() - 50.0)
        cf.note_stage_room(free=2300 * MIB, hard=512 * MIB, room=1500 * MIB, book=256 * MIB)
        cf._stage_commit(0, 400)  # the next give-back sees a released stage and a job that found its room
    assert cf.stage_hold_s() == 20.0 and cf._STAGE["short_jobs"] == 0


def test_swap_launch_and_commit_stamp_the_driver(monkeypatch):
    d = _driver()
    SC._stage_note_start(d)
    assert d._stage_start_t > 0.0 and cf._STAGE["starts"] == 1
    src = open(SC.__file__).read()
    assert "self._stage_done_t = time.monotonic()" in src and "_stage_note_start(self)" in src


# ---------------------------------------------------------------------------------------------------------------------------
# 4. the scheduler's fact: a prefill waits -- the round tick hands it to the booking
# ---------------------------------------------------------------------------------------------------------------------------

def test_the_round_tick_hands_the_waiting_prefill_to_the_booking():
    fit = types.SimpleNamespace(cap=16384)
    ex = types.SimpleNamespace(transient=0, _handback=None)
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, waiting_queue=[object()], chunked_req=None)
    hooks.handback_tick(sched, ex)
    assert cf._STAGE["pf_wait"] is True
    sched.waiting_queue = []
    hooks.handback_tick(sched, ex)
    assert cf._STAGE["pf_wait"] is False
    sched.chunked_req = object()
    hooks.handback_tick(sched, ex)
    assert cf._STAGE["pf_wait"] is True


def test_chunk_fit_width_marks_a_pass_being_sized():
    src = open(hooks.__file__).read()
    i = src.index("def chunk_fit_width")
    assert "_fit_note_pf_waiting(True)" in src[i:i + 3000]
