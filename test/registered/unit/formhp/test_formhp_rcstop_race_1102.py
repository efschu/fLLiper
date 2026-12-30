# SPDX-License-Identifier: Apache-2.0
"""formhp-rcstop2-1102 + formhp-rcsnap-1102 (CPU only): the map edits stop the room RAM copy first.

Shape from boot_weg2_dkrnfnvfp4bbar1sw311021451_26a8d41081_1102_145213.D.log (TP0): the CHUNK-ROOM
give-back / the KV-elastic shrink run beside the room RAM copy; a conversion of the same moment reads a CPU row whose
write window is still open and raises "CPU expert has gate/up global scales nan != nan". Boot 1101_214405 (TP0)
shows the segfault side of the same sequence: worker inside os.preadv while the scheduler edited the arena behind it.
The module rule (formhp_kv_elastic.py header): ahead_stop BEFORE any map / arena edit -- land() and fill_free() did not
honour it; the RESERVE release gate did not name the running room copy; claimed() handed out the live dict.
"""

from __future__ import annotations

import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")

import pytest

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_room_copy as rcm


@pytest.fixture(autouse=True)
def _one_lane(monkeypatch):
    # formhp-rc2-1104: these tests pin the single-lane order / timing of one running fill; the default is 2 lanes (test_formhp_rc_1104)
    monkeypatch.setenv(rcm.LANES_ENV, "1")


class _Src:
    def __init__(self, slow_first=0.0):
        self.calls = []
        self.slow_first = slow_first
        self.entered = threading.Event()  # formhp-h3-1105: the job starts asynchronously -- tests wait for its first expert

    def fill(self, row, l, e):
        self.entered.set()
        if self.slow_first and not self.calls:
            time.sleep(self.slow_first)
        row.v = float(e)
        self.calls.append((int(l), int(e)))
        return (1.0, 1.0, 1.0)

    def flush(self):
        pass


def _mkrc(background=False, slow_first=0.0):
    w = kt._world()
    for l in range(w.L):  # no standby at boot (LAZY RESERVE): every band expert is missing its copy -> the job has items
        w.ex.holder[l].clear()
    st = w.store
    st.adopted = []
    st.adopt_row = lambda l, r, scales: st.adopted.append((l, r))
    t = {"now": 100.0}
    w.ex.clock = lambda: t["now"]
    w.t = t
    w.n_commits = [0]
    w.ex.commits = lambda: w.n_commits[0]
    w.src = _Src(slow_first)
    w.rc = rcm.RoomRamCopy(w.ex, w.src, background=background, band_bytes=600)
    w.ex.room_copy = w.rc
    return w


class _RcTrace:
    def __init__(self, trace, running=True):
        self.trace = trace
        self.job = {"done": []} if running else None

    def stop(self):
        self.trace.append("stop")
        return None

    def stop_nowait(self):   # formhp-rcstop2-1102: land / fill_free ask the non-blocking form (review 60 MUST)
        self.trace.append("stop")
        return None

    def protected(self):
        return set()


def test_land_stops_the_running_room_copy_before_the_flip():
    w = kt._world()
    ex = w.ex
    ex.grow(7000)
    assert ex.shrink(1000) is not None and ex._refill is not None  # a staged refill waits to land
    trace = []
    base_write = ex.store.write

    def write(tier, l, s, v):
        trace.append("write")
        return base_write(tier, l, s, v)

    ex.store.write = write
    ex.room_copy = _RcTrace(trace)
    ch = ex.land()
    assert ch is not None and ch.promoted > 0
    assert trace[0] == "stop", trace  # RED on HEAD: the first entry there is "write"


def test_fill_free_stops_the_running_room_copy_before_the_flip():
    w = kt._world()
    ex = w.ex
    trace = []
    ex.room_copy = _RcTrace(trace)
    ex.want_fill("test")
    ex.fill_free()
    assert trace and trace[0] == "stop", trace


def test_release_skip_names_a_running_room_copy():
    w = kt._world()
    ex = w.ex
    ex.quiet = lambda: True
    ex._refill = None
    ex._ahead_job = None
    assert ex._release_skip() == ""  # idle executor: the release may run
    ex.room_copy = _RcTrace([])
    assert ex._release_skip() == "a room RAM copy writes CPU rows"
    ex.room_copy = _RcTrace([], running=False)
    assert ex._release_skip() == ""  # an ended job does not hold the release


def test_claimed_is_a_snapshot_not_the_live_dict():
    w = _mkrc()
    rc = w.rc
    rc.reserved = {0: {1, 2}}
    snap = rc.claimed()
    snap[0].add(9)
    assert rc.reserved == {0: {1, 2}}, rc.reserved  # mutating the returned view must not leak into the ledger
    assert rc.claimed() == {0: {1, 2}}


def test_stop_waits_for_the_running_fill_and_the_adopted_scales_stay_finite():
    # the sequence from the log: fill running -> give-back's stop comes first -> the affected rows keep finite scales
    w = _mkrc(background=True, slow_first=0.05)
    assert w.rc.pump() == "started"
    assert w.src.entered.wait(5)  # formhp-h3-1105: the job runs on the persistent worker -- wait until it holds an expert
    assert not w.rc.job["finished"].is_set() or w.src.calls  # the fill is inside the slow source (or already past it)
    why = w.rc.stop()
    assert why is None and w.rc.job is None, why
    assert w.store.adopted, w.store.adopted  # the finished expert was adopted by the stop, window closed with its scales
