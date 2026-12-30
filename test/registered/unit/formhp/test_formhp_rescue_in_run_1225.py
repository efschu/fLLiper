# SPDX-License-Identifier: Apache-2.0
"""v100-1225: an expert found damaged while a decode RUN is under way is re-homed at the RUN's round boundary, not beside its rounds.

The response to a damaged expert sent its switch from whatever tick found him confirmed -- a RUN's consumed round among them: the 5090's table changed under rounds that were on the cards, the partners took the record over
before rounds the 5090 still computed by the old one. Every other switch without a round of its own waits for the RUN's pause (``_run_hold_commit``); this one does now, too. The driver, the rescue and its record are
test_formhp_e1fix_1103's, the boundary is the RUN's own (formhp_df_run)."""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_e1fix_1103 as E1  # noqa: E402
from test_formhp_e1fix_1103 import nr  # noqa: E402, F401
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.speculative import formhp_df_run as DR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _found(nr):  # noqa: F811
    drv, ref, ref_sc, sent = E1._nan_driver()
    sc.set_rescue_source(E1._StoreSource(ref, ref_sc))
    nr._halt = lambda why: (_ for _ in ()).throw(AssertionError(why))
    nr.arm(drv)
    return drv, sent, lambda: (int(drv.executor.tables.tier_of[0, 12]), int(drv.executor.tables.cpu_row[0, 12]))


def test_a_rescue_waits_for_the_runs_boundary_and_goes_out_there(nr, caplog):  # noqa: F811
    drv, sent, home = _found(nr)
    before = home()
    drv._run_hold_commit, drv._run_commit_wanted = True, False               # (as formhp_df_run starts a RUN)
    nr.note_hit(0, "mlp_out")
    clock = iter(range(1000, 2000))
    drv.tick = lambda: nr.tick(drv, now=1000.0 + 0.01 * (next(clock) - 1000))
    with caplog.at_level("WARNING"):
        for _ in range(2):                                                   # two consumed rounds: others are on the cards
            drv.tick()
            assert not sent and home() == before and drv._nan_incident_busy and drv._run_commit_wanted is True
    assert len([m for m in caplog.records if "round boundary, not beside its rounds" in m.getMessage()]) == 1
    run = types.SimpleNamespace(cur=types.SimpleNamespace(mapper_asked=False, swap=drv, swap_asked=True), counts={"run_boundary_commits": 10 ** 6})
    DR.DfRun.boundary(run, None, 17)                            # the pause it asked for
    assert home() == (sc.TIER_CPU, 4) and len(sent) == 1
    assert drv._nan_incident is None and drv._run_hold_commit is True and drv._run_commit_wanted is False


def test_without_a_run_nothing_waits(nr):  # noqa: F811
    drv, sent, home = _found(nr)
    nr.note_hit(0, "mlp_out")
    nr.tick(drv, now=5.0)
    assert home() == (sc.TIER_CPU, 4) and len(sent) == 1 and not getattr(drv, "_run_commit_wanted", False)
