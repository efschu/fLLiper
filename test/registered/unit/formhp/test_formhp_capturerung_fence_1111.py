"""formhp-zerofence-1111 (A1, int13): the RUNG window's unwind fences its zero kernels before it unmaps, exactly like ``formhp_seats.capture_window`` does.

Boot int12b died with Xid 13 (MMU fault): ``cuMemUnmap`` is NOT stream-ordered, so a pair whose ``_zero_range`` fills were still queued on the map stream could have its pages
released under the running fill. In ``rung_scope`` the failing map of one pair releases the pairs THIS rung already mapped -- that unwind now fences first: fence True = the fills
ran, unmap; fence False (sticky error) = the pages stay mapped and the rung's error is raised anyway. No GPU: the zone state, the map/unmap and the fence are fakes, the same
World/Runner the rung tests already use (test_formhp_capturerung_1111)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_capture_rung as CR  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_capturerung_1111 as T  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

world = T.world                                                # the shared fixture: fake zone state + a hot-pair budget + the map/unmap log


def _log_marks(w):
    """(positions of ``"fence"``, positions of the ``("unmap", ...)`` entries) in the world's log."""
    fences = [i for i, e in enumerate(w.log) if e == "fence"]
    unmaps = [i for i, e in enumerate(w.log) if isinstance(e, tuple) and e[0] == "unmap"]
    return fences, unmaps


def test_the_rung_unwind_fences_before_it_unmaps(world, monkeypatch):
    w = world(budget_pairs=2)                                   # room for TWO hot pairs; the rung needs four (pairs 0..3) -> the map fails after two
    r = T.Runner(w, rows=[0, 5, 6, 9, 11], mapping_shift=0)     # ids 5,6,9,11 -> pairs 0,1,2,3, like test_4

    def fence():
        w.log.append("fence")
        return True

    monkeypatch.setattr(FS, "_fence_zero_stream", fence)
    with pytest.raises(S.StateCacheError):
        with CR.rung_scope(r, 5):
            pass
    fences, unmaps = _log_marks(w)
    assert fences and unmaps, "the unwind fenced and then released its pairs"
    assert all(any(f < i for f in fences) for i in unmaps), (w.log, fences, unmaps)      # every unmap sits behind a fence
    assert w.hot_mapped() == 0


def test_a_failed_fence_leaves_the_rung_pairs_mapped(world, monkeypatch):
    w = world(budget_pairs=2)
    r = T.Runner(w, rows=[0, 5, 6, 9, 11], mapping_shift=0)
    monkeypatch.setattr(FS, "_fence_zero_stream", lambda: False)   # sticky error: the fills may still be queued
    with pytest.raises(S.StateCacheError):
        with CR.rung_scope(r, 5):
            pass
    assert not [e for e in w.log if isinstance(e, tuple) and e[0] == "unmap"], w.log
    assert w.hot_mapped() > 0, "with a failed fence the pages stay mapped (an unmap under queued fills is the Xid)"


def test_a_successful_rung_does_not_use_the_fence_in_the_except_path(world, monkeypatch):
    w = world(budget_pairs=T.PAIRS)                             # enough room for every pair the rung indexes
    r = T.Runner(w, rows=[0, 5, 6, 9, 11], mapping_shift=0)
    calls = []
    monkeypatch.setattr(FS, "_fence_zero_stream", lambda: calls.append("fence") or True)
    with CR.rung_scope(r, 5):
        assert w.hot_mapped() == 4                              # pairs 0..3 mapped for this rung only
    assert calls == [] and w.hot_mapped() == 0                  # the success path gives back through the sync in ``finally``, never through the fence
