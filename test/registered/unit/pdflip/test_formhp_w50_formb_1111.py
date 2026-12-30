# SPDX-License-Identifier: Apache-2.0
"""formhp-qmadmit-1111: the three W50 exits (D-WALL-HEAD, D-WEDGE-HEAD, D-NOFUND-HEAD) are a Form A path -- the front re-routes the
answered head through P. The Form B SOLO host has no front and no P: boot hf6w answered rid d83aed5a (PW-F, 64 passes) and
rid 046c6d2b (PW-R, backup wall) with W50 -> abort -> HTTP 503. On Form B every picker answers None (the head waits by
event) and names it once per (rid, picker); Form A stays as before. Hermetic, no CUDA."""
import inspect
import logging
import types

from flliper.srt.managers import scheduler as _sch  # noqa: F401  (import check only)
from flliper.srt.pdflip import d_wall_head as dw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HEAD = "pdflip-10-51"


def _q():
    return [types.SimpleNamespace(rid=HEAD, full_untruncated_fill_ids=list(range(88705)), prefix_indices=list(range(2944))),
            types.SimpleNamespace(rid="other", full_untruncated_fill_ids=[], prefix_indices=[])]


class _Tree:
    def evictable_size(self):
        return 483200

    def payable_evictable_size(self):
        return 0


def _unservable(sched=None, **kw):
    gm_calls = []

    def gm(flags):
        gm_calls.append(list(flags))
        return flags

    got = dw.pick_unservable_head(head_rid=HEAD, waiting=_q(), tree=_Tree(), available=1408, group_min=gm,
                                  **({} if sched is None else {"sched": sched}))
    return got, gm_calls


def _wedge(s, limit=2):
    return dw.pick_structural_wedge_head(sched=s, head_rid=HEAD, waiting=_q(), verdict=(HEAD, "NO_TOKEN", 167776, 33536),
                                         running_empty=True, limit=limit)


def _nofund(s, limit=2):
    return dw.pick_nofund_head(sched=s, head_rid=HEAD, waiting=_q(), running_empty=True, admitted_n=0, limit=limit)


# --- Form A: byte-for-byte as before ----------------------------------------------------------------------------------
def test_form_a_unservable_still_answers(monkeypatch):
    monkeypatch.setattr(dw, "backup_wall_up", lambda tree: True, raising=False)
    import flliper.srt.pdflip.d_park_runtime as dpr
    monkeypatch.setattr(dpr, "backup_wall_up", lambda tree: True)
    for sched in (None, types.SimpleNamespace(), types.SimpleNamespace(_formhp_solo=False)):
        got, calls = _unservable(sched)
        assert got is not None and got.rid == HEAD and calls == [[True]]


def test_form_a_wedge_and_nofund_still_answer():
    s = types.SimpleNamespace()
    assert _wedge(s) is None and _wedge(s).rid == HEAD
    s = types.SimpleNamespace(_formhp_solo=False)
    assert _nofund(s) is None and _nofund(s).rid == HEAD


# --- Form B: no picker answers, one named line per (rid, picker) -------------------------------------------------------
def test_form_b_unservable_waits(monkeypatch, caplog):
    import flliper.srt.pdflip.d_park_runtime as dpr
    monkeypatch.setattr(dpr, "backup_wall_up", lambda tree: True)
    s = types.SimpleNamespace(_formhp_solo=True)
    with caplog.at_level(logging.INFO, logger=dw.logger.name):
        for _ in range(3):
            got, calls = _unservable(s)
            assert got is None and calls == []             # no vote entered, no answer
    lines = [r for r in caplog.records if "W50-SKIP" in r.getMessage() and "picker=unservable" in r.getMessage()]
    assert len(lines) == 1 and f"rid={HEAD}" in lines[0].getMessage() and "need_rows=85761" in lines[0].getMessage()


def test_form_b_wedge_waits_and_keeps_no_counter(caplog):
    s = types.SimpleNamespace(_formhp_solo=True)
    with caplog.at_level(logging.INFO, logger=dw.logger.name):
        for _ in range(5):
            assert _wedge(s) is None
    assert getattr(s, dw._STATE_ATTR, None) is None
    assert len([r for r in caplog.records if "picker=wedge" in r.getMessage()]) == 1


def test_form_b_nofund_waits_and_keeps_no_counter(caplog):
    s = types.SimpleNamespace(_formhp_solo=True)
    with caplog.at_level(logging.INFO, logger=dw.logger.name):
        for _ in range(130):                                # twice the default 64
            assert dw.pick_nofund_head(sched=s, head_rid=HEAD, waiting=_q(), running_empty=False, admitted_n=3, limit=None) is None
    assert getattr(s, dw._NOFUND_ATTR, None) is None
    assert len([r for r in caplog.records if "picker=nofund" in r.getMessage()]) == 1


def test_skip_set_is_pruned_to_the_waiting_rids(caplog):
    s = types.SimpleNamespace(_formhp_solo=True)
    _nofund(s)
    assert (HEAD, "nofund") in s._w50_skip_said
    dw._skip_said(s, "nofund", "late", [types.SimpleNamespace(rid="late")], 5)   # HEAD left the queue
    assert (HEAD, "nofund") not in s._w50_skip_said and ("late", "nofund") in s._w50_skip_said


def test_scheduler_passes_sched_to_the_unservable_picker():
    src = inspect.getsource(_sch.Scheduler._get_new_batch_prefill_raw)
    i = src.index("pick_unservable_head(")
    assert "sched=self" in src[i:i + 500]
