# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q2): what was built "once a round" since 19.12. for a decode launched round by round from Python, asked in the C++ decode RUN.

Qwen3.8-Flash-Next decodes in the RUN (speculative/formhp_df_run): one Python round, then hundreds of rounds the engine launches by itself. For a consumed
round the host runs ``FormhpGraphRuntime.run_lagged`` and ``CascadeSwapDriver.tick_run`` -- never ``before_replay`` / ``after_replay`` / ``after_launch``.

Pinned here, each at a consumed round of the RUN:
  * the garbage collector's refreeze behind a long generation-2 pass (v20; before q2 only ``after_launch`` asked: the RUN kept paying the long pass);
  * the prompt's routing moves experts at the RUN's own scans (32640a1b9e), no Python round needed;
  * the card <-> card items of a scan leave as one job a seat and direction (k46e) and are committed while the RUN goes on.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.pdflip import gc_instrument as GI  # noqa: E402
from test_formhp_gc_refreeze_1220 import _pass, clock  # noqa: E402,F401 -- the fixture
from test_formhp_qwen_run_exchange_1223 import _run_round  # noqa: E402


def _driver(seen, fail=False):
    """A driver whose tick only writes down what it saw; ``tick_run`` is the real one."""
    d = types.SimpleNamespace(_run_tick=False, _bufswap=None, skips={})

    def tick(grant=True):
        seen.append((bool(d._run_tick), bool(grant)))
        if fail:
            raise RuntimeError("the tick failed")

    d.tick = tick
    return d


def test_a_long_collection_inside_a_run_is_followed_by_one_refreeze(monkeypatch, clock):  # noqa: F811
    seen = []
    d = _driver(seen)
    SC.CascadeSwapDriver.tick_run(d)
    assert clock == [], "nothing was due"
    _pass(monkeypatch, 630.0)                                    # 18.12.2026, Qwen: generation-2 passes of 0.63 and 1.6 s while it decoded
    SC.CascadeSwapDriver.tick_run(d)
    assert clock == ["freeze"] and GI._CLOCK["refreezes"] == 1
    for _ in range(5):
        SC.CascadeSwapDriver.tick_run(d)
    assert clock == ["freeze"], "one refreeze a long pass"
    assert seen == [(True, True)] * 7 and d._run_tick is False


def test_a_tick_that_fails_leaves_the_run_mark_clean(monkeypatch, clock):  # noqa: F811
    seen = []
    d = _driver(seen, fail=True)
    with pytest.raises(RuntimeError):
        SC.CascadeSwapDriver.tick_run(d)
    assert d._run_tick is False


def test_mutant_only_after_launch_asks(monkeypatch, clock):  # noqa: F811
    def before(self):                                            # the code before q2, word for word
        self._run_tick = True
        try:
            self.tick(grant=True)
        finally:
            self._run_tick = False

    monkeypatch.setattr(SC.CascadeSwapDriver, "tick_run", before)
    d = _driver([])
    _pass(monkeypatch, 630.0)
    for _ in range(300):
        SC.CascadeSwapDriver.tick_run(d)
    assert clock == [] and GI._CLOCK["refreeze_due_ms"] > 0.0, "the mutant carries the long pass through the RUN"


def test_the_prompts_routing_moves_experts_inside_a_run(monkeypatch):
    from test_formhp_prompt_seed_95b_1223 import _rig

    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_PROMPT_SEED", "1")
    BI, rig = _rig(monkeypatch)
    try:
        rig.bx.promo = True
        ex = rig.d.executor
        ex.L, ex.E = rig.L, rig.E
        T = np.asarray(rig.w.mirror.tier_of)
        e = int(np.flatnonzero(T[0] == BI.P1)[0])
        ex.__dict__["_promo"] = PM.Counters(rig.L, rig.E, top_k=1, settings=PM.Settings())
        rig.heat[:, e] = 0.0                                     # the long heat says: stay
        PM.note_prompt_state(ex, False, 1)
        row = np.zeros(rig.E)
        row[e] = 3000.0
        for l_ in range(rig.L):
            PM.note_prompt(ex, l_, row)
        for _ in range(60):                                      # consumed rounds of the RUN alone: no replay tick, no after_launch
            rig.heat += 1e-6
            _run_round(rig)
        assert int(np.asarray(rig.w.mirror.tier_of)[0, e]) == BI.H, "the prompt's expert did not come up inside the RUN"
        assert "_prompt_hist" not in ex.__dict__
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_card_to_card_items_leave_and_land_inside_a_run(monkeypatch):
    import test_formhp_k46e_xchg_fast_1221 as K

    monkeypatch.setenv("FLLIPER_FORMHP_XCHG_P2P", "1")
    BI, rig = K._rig(monkeypatch)
    try:
        K._fake_engine(monkeypatch)
        lanes = K._FakeLanes(rig)
        rig.d.mailbox.bar = lanes
        K._booking_peers(BI, rig)
        T = np.asarray(rig.w.mirror.tier_of)
        hot = [int(e) for e in range(rig.E) if (T[:, e] == BI.P1).all()][0]
        rig.heat[:, hot] = 50.0
        for _ in range(80):
            rig.heat += 1e-6
            _run_round(rig)
        assert lanes.jobs, "no card <-> card job left inside the RUN"
        per_scan = {}
        for now, seat, down, _its in lanes.jobs:
            per_scan[(now, seat, down)] = per_scan.get((now, seat, down), 0) + 1
        assert max(per_scan.values()) == 1, "more than ONE job a seat and direction in one round"
        assert (np.asarray(rig.w.mirror.tier_of)[:, hot] == BI.H).all(), "the hot 3080 expert did not reach the 5090 inside the RUN"
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
