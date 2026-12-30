# SPDX-License-Identifier: Apache-2.0
"""formhp-sidepool-1102 v2 (review 4): a WIDEN books the dropped pool out of the ledger at the pass START. CPU only, plain pytest.

230w: "FORMHP-PFPOOL WIDEN dropped the kept pass pool: wholly free 2436 MiB" at the start of the 3584-row pass, but the ledger's 'kept pass
pool' scope was rewritten only at the pass END -- for the whole pass it stood at the dropped pool's size (2506) beside the chunk's need (878) and the
lent room (539): booked 33260 > the card's 32607, and OOM at layer 42. Pinned: ``_ledger_kept(kept_bytes())`` runs right after the WIDEN drop (0 kept
at that moment), before the pass body; a pass without a WIDEN does not call it early.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_pfpool_fix_1030 import MIB, _pass, env  # noqa: E402,F401 -- fixtures
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _arm(env, monkeypatch):
    fake, _log = env
    res = {"v": 40000 * MIB}
    fake.cuda.memory_reserved = lambda *a, **k: res["v"]
    fake.cuda.memory_allocated = lambda *a, **k: 30000 * MIB
    calls = []
    monkeypatch.setattr(pp, "_ledger_kept", lambda n: calls.append(int(n)))
    return calls


def test_repro_230w_the_widen_books_the_dropped_pool_out_at_the_pass_start(env, monkeypatch):
    calls = _arm(env, monkeypatch)
    _pass(3479, 2506)  # the lend's pool, wholly free after the pass
    assert calls[-1] == 2506 * MIB
    seen = []
    with pp.pass_scope(3584, True) as used:  # wider than the lend's widest: WIDEN
        assert used
        seen.append(list(calls))  # inside the pass body: what the ledger holds NOW
        pp._KEPT["pass"].set(3300, 3300)
    assert pp.STATS["widened"] >= 1
    assert seen[0][-1] == 0, seen[0]  # RED on the old code: the last booking was still the dropped pool's 2506 MiB
    assert calls[-1] == 3300 * MIB  # and the pass end books the new pool as before


def test_a_pass_inside_the_lends_width_books_nothing_early(env, monkeypatch):
    calls = _arm(env, monkeypatch)
    _pass(3479, 2506)
    n0 = len(calls)
    seen = []
    with pp.pass_scope(3000, True):
        seen.append(len(calls))
        pp._KEPT["pass"].set(2506, 2506)
    assert seen[0] == n0  # no WIDEN: the ledger is untouched until the pass end
