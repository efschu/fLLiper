"""formhp-slotq-1111 B4: the fresh-slot branch resets the consecutive-drop counter (_nonfinite_run), so a placement that drops again and again
WITHOUT a COMMIT would be silent. ``_note_drop_no_commit`` counts the drops in a row (skips['drops_no_commit']) and shouts a DEFECT line every 8th;
it never disables. A finished commit (``_commit_finish``, every form) breaks the streak. Both drop paths feed it: the host DOWN-gate slot
quarantine and the peer's LAND-SCALE-NACK. Mutants: no call in the slot branch -> no count; no reset in _commit_finish -> the streak survives a commit.
"""
from __future__ import annotations

import inspect
import logging
import types

import numpy as np

from flliper.srt import formhp_quarantine as fq
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _drv():
    sc._srcq_reset_for_tests()
    sc._mb_slotq_reset_for_tests()
    fq.QUARANTINE.clear()
    d = object.__new__(D)
    d.next_job = 10
    d.disabled = None
    d.state = getattr(D, "IDLE", "idle")
    d.job = None
    d.skips = {}
    d._in_commit = False
    d._cancel = False
    tt = types.SimpleNamespace(tier_of=np.full((16, 64), sc.TIER_CPU, np.int8), slot_of=np.full((16, 64), 2, np.int8),
                               cpu_row=np.full((16, 64), 2, np.int8))
    d.executor = types.SimpleNamespace(tables=tt)
    return d


def _drop(d, k):
    e = sc.ZeroGlobalsError(f"DOWN mailbox job 3 seat0:{k}: 2 mailbox row word(s) non-finite / zero -- not landed: layer=5 expert={k} gs13")
    e.bad_pairs = ((5, k),)
    e.gate_what = f"DOWN mailbox job 3 seat0:{k}"
    return D._nonfinite_drop(d, types.SimpleNamespace(id=3, moves=[], down=[]), e, diagnose=False)


def test_eight_drops_in_a_row_shout_a_defect_and_never_disable(caplog):
    d = _drv()
    caplog.set_level(logging.ERROR, logger=sc.logger.name)
    for i in range(7):
        assert _drop(d, i) is True
    assert not any("DEFECT stall" in r.getMessage() for r in caplog.records)   # quiet below 8
    assert _drop(d, 7) is True
    stalls = [r.getMessage() for r in caplog.records if "DEFECT stall" in r.getMessage()]
    assert len(stalls) == 1 and "8 drops in a row without a COMMIT" in stalls[0]
    assert d.skips["drops_no_commit"] == 8 and d.disabled is None and d._nonfinite_run == 0
    for i in range(8, 16):
        _drop(d, i)
    assert len([r for r in caplog.records if "DEFECT stall" in r.getMessage()]) == 2   # every 8th, again
    assert d.disabled is None


def test_a_finished_commit_breaks_the_streak():
    d = _drv()
    for i in range(5):
        _drop(d, i)
    assert d._drops_no_commit == 5
    try:
        D._commit_finish(d, types.SimpleNamespace(id=4, moves=[]))
    except Exception:  # noqa: BLE001 -- a lean driver: only the first statement matters here
        pass
    assert d._drops_no_commit == 0
    src = inspect.getsource(D._commit_finish)
    assert src.index("_drops_no_commit = 0") < src.index("_stage_cap_dyn")               # before anything of the job's own books


def test_a_refused_land_counts_in_the_same_streak():
    ctl = types.SimpleNamespace(nacks=[], verify=lambda block=True: None)
    ctl.take_nacks = lambda job=None: [{"seq": 1, "job": 7, "kind": 2, "seat": 0, "peer": 1, "layer": 5, "expert": 9, "capacity": 3,
                                         "held": sc.LAND_SCALE_NACK}]
    d = _drv()
    d.control = ctl
    d._nonfinite_run = 0
    d.job = types.SimpleNamespace(id=7)
    assert D._scale_nack_drop(d, d.job, "LAND") is True
    assert d._drops_no_commit == 1 and d.skips["drops_no_commit"] == 1
