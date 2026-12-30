# SPDX-License-Identifier: Apache-2.0
"""formhp-rcstop2-1102 review 60 MUST + review 61 (1)(2)(4): land() / fill_free() never JOIN a copy job on the scheduler thread; a
non-finite scale is refused per expert, the row it left open is released, the expert is quarantined. CPU only, plain pytest.

Review 60: ``ahead_stop`` -> ``RoomRamCopy.stop`` joins up to ``AHEAD_JOIN_S`` (2 s); in land() / fill_free() (every tick) that is a
scheduler-thread stall of up to 2 s -- today's crash class (peers die at 10 s without a host request). Here: the stop flag is set, a
finished job is adopted, a job still inside an expert REFUSES the edit (named + counted) and the edit retries at the next boundary.
grow() / shrink() / the shrink caller (``ex.ahead_stop()``) still join up to AHEAD_JOIN_S on the scheduler thread -- unchanged,
named in the module report.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_rcstop_race_1102 as q3  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe.formhp_control import FormhpControlError  # noqa: E402

NAN = float("nan")


def _running(w, slow=0.4):
    """A room RAM copy whose first expert sits inside the (slow) source."""
    w2 = q3._mkrc(background=True, slow_first=slow)
    assert w2.rc.pump() == "started"
    assert w2.src.entered.wait(5)  # formhp-h3-1105: the job runs on the persistent worker -- wait until it holds an expert
    return w2


def test_fill_free_does_not_block_while_a_copy_is_inside_an_expert_and_counts_the_deferral():
    """RED before: ``ahead_stop`` joined the copy (>= the slow expert's 0.4 s here, up to AHEAD_JOIN_S = 2 s in production)."""
    w = _running(None, slow=0.4)
    ex, rc = w.ex, w.rc
    ex.want_fill("test")
    t0 = time.perf_counter()
    got = ex.fill_free()
    dt = time.perf_counter() - t0
    assert got is None and dt < 0.05, dt                                  # scheduler-side: a few ms, never the expert's 400 ms
    assert ex.counters["edit_deferred"] == 1 and rc.edit_pending is True
    assert not rc.job["finished"].is_set(), "the test must have caught the copy inside the expert"


def test_the_blocking_form_still_waits_for_the_expert_the_contrast():
    """What land / fill_free did through ``ahead_stop`` before: the join waits for the expert inside the slow source."""
    w = _running(None, slow=0.4)
    t0 = time.perf_counter()
    assert w.ex.ahead_stop() is None
    assert time.perf_counter() - t0 >= 0.25


def test_land_does_not_block_either_and_retries_after_the_job_finished():
    w = q3._mkrc(background=True, slow_first=0.4)
    ex, rc = w.ex, w.rc
    assert rc.pump() == "started"                                           # the copy is inside its slow first expert ...
    ex.room_copy = None                                                     # ... while the staged refill is made (grow / shrink stop it by join)
    ex.grow(7000)
    assert ex.shrink(1000) is not None and ex._refill is not None
    ex.room_copy = rc
    t0 = time.perf_counter()
    assert ex.land() is None
    assert time.perf_counter() - t0 < 0.05
    assert ex.counters["edit_deferred"] == 1
    rc.job["thread"].join(5.0)                                              # the copy ends after its current expert
    assert rc.job["finished"].is_set()
    ch = ex.land()                                                          # the next boundary: adopted, the edit goes
    assert ch is not None and ch.promoted > 0
    assert rc.job is None and rc.edit_pending is False                      # the finished job was taken over at this boundary


def test_a_finished_copy_is_adopted_at_once_without_a_deferral():
    w = q3._mkrc(background=True, slow_first=0.0)
    assert w.rc.pump() == "started"
    w.rc.job["thread"].join(5.0)
    assert w.ex.ahead_stop_nowait("test") is None
    assert w.rc.job is None and w.store.adopted
    assert not w.ex.counters.get("edit_deferred")


def test_no_new_copy_job_starts_while_a_refused_edit_waits():
    w = _running(None, slow=0.2)
    assert w.ex.ahead_stop_nowait("t") is not None and w.rc.edit_pending
    w.rc.job["thread"].join(5.0)
    w.t["now"] += 1000.0
    assert w.rc.pump() == "edit pending" or w.rc.job is None               # adopted by the pump, then no scan / no start
    assert w.rc.job is None
    assert w.ex.ahead_stop_nowait("t") is None and w.rc.edit_pending is False
    w.t["now"] += 1000.0
    assert w.rc.pump() == "started"                                          # the edit ran: copies resume


def test_the_kv_ahead_copy_down_is_stopped_without_a_join_too():
    w = q3._mkrc()
    ex = w.ex
    ex.room_copy = None
    job = {"stop": threading.Event(), "finished": threading.Event(), "thread": types.SimpleNamespace(
        join=lambda t=None: (_ for _ in ()).throw(AssertionError("a join on the scheduler thread"))), "items": [], "done": []}
    ex._ahead_job = job
    why = ex.ahead_stop_nowait("fill_free")
    assert why and "finishing a batch" in why and job["stop"].is_set()
    assert ex._edit_pending is True and ex.counters["edit_deferred"] == 1
    adopted = []
    ex._ahead_adopt = lambda: adopted.append(1) or setattr(ex, "_ahead_job", None)
    job["finished"].set()
    assert ex.ahead_stop_nowait("fill_free") is None and adopted == [1] and ex._edit_pending is False


def test_the_deferral_is_named_first_eight_then_powers_of_two(caplog):
    import logging

    w = _running(None, slow=0.3)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        for _ in range(12):
            w.ex.ahead_stop_nowait("land")
    lines = [r.message for r in caplog.records if "EDIT-DEFERRED" in r.message]
    assert len(lines) == 8 and "site=land n=1:" in lines[0] and "no join on the scheduler thread" in lines[0], lines   # n = 1..8; 9..12 are not named (powers of two after)
    w.rc.job["thread"].join(5.0)


# --------------------------------------------------------------------------------------- review 61 (1): the setter gate
@pytest.mark.parametrize("name", ["sg", "su", "sd"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_an_expert_object_never_carries_a_non_finite_scale(name, bad):
    gu = torch.zeros((4, 1, 36), dtype=torch.uint8)
    dn = torch.zeros((4, 1, 36), dtype=torch.uint8)
    kw = {"sg": 1.0, "su": 1.0, "sd": 1.0}
    kw[name] = bad
    with pytest.raises(FormhpControlError, match="non-finite global scale") as ei:
        k.ExpertGGML(gu, dn, kw["sg"], kw["su"], kw["sd"])
    assert ei.value.nonfinite[0] == name
    e = k.ExpertGGML(gu, dn, 1.0, 1.0, 1.0)
    with pytest.raises(FormhpControlError):
        setattr(e, name, bad)
    assert (e.sg, e.su, e.sd) == (1.0, 1.0, 1.0), "a refused assignment changed the scale"
    e.sg = 0.0   # finite, whatever its value
    assert e.sg == 0.0


def test_the_dataclass_still_behaves():
    import dataclasses

    gu = torch.zeros((4, 1, 36), dtype=torch.uint8)
    e = k.ExpertGGML(gu, gu.clone(), 2.0, 2.5, 3.0)
    e2 = dataclasses.replace(e, su=e.sg)
    assert (e2.sg, e2.su, e2.sd) == (2.0, 2.0, 3.0) and e.n_embd == 64


# ------------------------------------------------------------ review 61 (2)(4): per-expert refusal, release, quarantine
def _unadopted_world():
    w = q3._mkrc()
    ex = w.ex
    rows = ex.store.cpu[0]
    closed = []
    ex.store._row_seq_close = lambda keys: closed.extend(keys)
    w.closed = closed
    return w, ex, rows


def test_a_refused_row_is_released_and_its_expert_quarantined_named_once(caplog):
    import logging

    w, ex, rows = _unadopted_world()
    rows[4]._reserve, rows[4]._filled = True, True
    ex.holder[0][4] = 8
    exc = FormhpControlError("non-finite")
    with caplog.at_level(logging.ERROR, logger=ke.logger.name):
        ex.note_unadopted(0, 4, 8, exc, "room-copy")
        ex.note_unadopted(0, 4, 8, exc, "room-copy")
    assert w.closed == [(0, 4), (0, 4)]                       # the window is closed: the row is not lost
    assert rows[4]._filled is False and 4 not in ex.holder[0]  # a free reserve row again, no claim
    assert ex.quarantine == {(0, 8): "room-copy: non-finite"}
    assert ex.counters["rows_unadopted"] == 2
    assert len([r for r in caplog.records if "rows_unadopted=" in r.message]) == 1, "named more than once"


def test_the_room_copy_adopts_the_good_rows_and_refuses_only_the_bad_expert():
    w = q3._mkrc()
    ex, rc = w.ex, w.rc
    rows = ex.store.cpu[0]
    ex.store._row_seq_close = lambda keys: None
    seen = []

    def adopt_row(l, r, scales):
        seen.append((l, r))
        if r == 5:
            raise FormhpControlError("non-finite")

    ex.store.adopt_row = adopt_row
    rc.job = {"done": [(0, 3, 4, (1.0, 1.0, 1.0)), (0, 2, 5, (NAN, NAN, 1.0)), (0, 1, 6, (1.0, 1.0, 1.0))], "written": [],
              "error": None, "ms": 1.0, "bytes": 0, "stop": threading.Event(), "finished": threading.Event()}
    rc.job["finished"].set()
    rc._adopt()
    assert seen == [(0, 4), (0, 5), (0, 6)], seen              # the rest of the job is adopted after the refused one
    assert (0, 2) in ex.quarantine and (0, 3) not in ex.quarantine and (0, 1) not in ex.quarantine
    assert rc.counters["nonfinite"] == 1


def test_the_quarantined_expert_is_not_planned_and_leaves_on_a_finite_fresh_read():
    w = q3._mkrc()
    ex, rc = w.ex, w.rc
    band = rc._scan()
    assert band, "the fixture's band is empty"
    l, e = band[0]
    ex.quarantine[(l, e)] = "x"
    assert (l, e) not in rc._scan()                             # no job plans it
    fresh = {"v": None}
    rc.source.peek_scales = lambda a, b: fresh["v"] if (a, b) == (l, e) else None
    assert (l, e) not in rc._scan() and (l, e) in ex.quarantine  # no fresh read: stays
    fresh["v"] = (NAN, NAN, 1.0)
    assert (l, e) not in rc._scan() and (l, e) in ex.quarantine  # a fresh read that is still non-finite: stays
    fresh["v"] = (1.0, 1.0, 2.0)
    assert (l, e) in rc._scan() and (l, e) not in ex.quarantine  # finite: released and planned again


def test_the_kv_ahead_victims_skip_a_quarantined_expert():
    import inspect

    src = inspect.getsource(ke.HostKvElastic.ahead_pump)
    assert "not in self.quarantine" in src


def test_kv_ahead_adoption_refuses_only_the_bad_row_and_releases_it():
    w, ex, rows = _unadopted_world()
    ex.store.adopt_row = None
    st = ex.store
    seen = []

    def write(tier, l, r, v):
        seen.append(r)
        if r == 2:
            raise FormhpControlError("non-finite")

    st.write = write
    del st.adopt_row
    tier_row, slot_row, cpu_row_row = ex._rows(0)
    e1 = [int(e) for e in range(12) if int(tier_row[e]) == ke.TIER_HOST][:2]
    job = {"error": None, "ms": 1.0, "bytes": 0, "dropped": 0, "stop": threading.Event(), "k": 1, "items": [], "written": [],
           "done": [(0, e1[0], int(slot_row[e1[0]]), 7, (1.0, 1.0, 1.0)), (0, e1[1], int(slot_row[e1[1]]), 8, (NAN, NAN, 1.0))]}
    for rr in (7, 8):
        ex.store.cpu[0][rr].gu = torch.zeros(2, dtype=torch.uint8)
        ex.store.cpu[0][rr].down = torch.zeros(2, dtype=torch.uint8)
    ex._ahead_job = job
    ex._ahead_reserved = {}
    st.write = lambda tier, l, r, v: (seen.append(r), (_ for _ in ()).throw(FormhpControlError("non-finite")) if r == 8 else None)[1]
    ex._ahead_adopt()
    assert seen == [7, 8]
    assert (0, e1[1]) in ex.quarantine and (0, e1[0]) not in ex.quarantine
    assert ex.holder[0].get(7) == e1[0] and 8 not in ex.holder[0]
    assert (0, 8) in w.closed
