# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-bpfix-1106: the swap cascade's pair plan with external V100 partners (5 cards, V100 swaps=1) off the GIL-held Python path.

230v5i (boot ..._a475dc5e87_1106_214156): FEATURE-EFFECT swap-plan inline=round:880 per 60 s, inline_mean_ms 63, taken 0 -- a full pair plan
at every idle round boundary on the scheduler thread, which is the C++ round engine's ring consumer (FORMHP-HOSTIDLE bp_ms 40-48 against
0.01-0.12 with swaps=0). Three causes, three fixes, every plan the same as on a475dc5e8:

  * the batched C++ rule was gated to partner tiers 1 / 2 -- with tiers 4 / 5 swapping the whole plan ran on the Python rule. The C++ rule
    walks N partners since 026c078eb; it now takes the S7 per-partner margin (``peer_margin_scale``) as a margin per tier code;
  * every V100 candidate after the mail-only seats' 96 lane slots was BUILT and then refused (gated mailbox +2.4 M a minute) -- the take
    loop now asks the admission's lane test on the tiers first (``refuses_t``, exact, memoised per lane state);
  * (removed in F10, formhp-v100-directlane-1107: the NOFLIP rule, its retry wait and the F8 partial flip are gone with the mail-only seats;)
  * the RUN path's tick (formhp_df_run, the C++ round engine) hands the plan to the plan thread like the captured decode's tick.

Pinned here (CPU only): plan hashes of seven scenarios frozen on a475dc5e8 (``GOLDEN_A475``), the C++ rule with a margin per tier bit for
bit the Python rule, the pre-build refusal on / off the same plan, the RUN handoff, and the FE line (mutant: line missing).
"""

from __future__ import annotations

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import dataclasses
import hashlib
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table
from flliper.srt.layers.moe.formhp_swaps import TierTables

T4, T5 = 4, 5
RATES = {TIER_PEER1: 20.45, TIER_PEER2: 20.45, T4: 11.1, T5: 3.3}  # 230v5i "FORMHP-SWAP v100 seats [2, 3]: ... link rates"

#: scenario -> (L, E, capacities, n partners, static seats, mailbox slots, BAR1 slots, v100 hot, ladder, flip, hold)
SCENARIOS = {
    "full_v100_gamma": (48, 512, {0: 107, 1: 132, 2: 132, T4: 89, T5: 40, 3: 12}, 4, (), 96, 96, False, False, False, False),
    "full_v100_hot": (48, 512, {0: 107, 1: 132, 2: 132, T4: 89, T5: 40, 3: 12}, 4, (), 96, 96, True, False, False, False),
    "small_lanes_ladder_hold": (16, 128, {0: 28, 1: 30, 2: 30, T4: 20, T5: 12, 3: 8}, 4, (), 5, 3, True, True, False, True),
    "small_cpu_tier_big": (16, 128, {0: 24, 1: 20, 2: 20, T4: 12, T5: 8, 3: 44}, 4, (), 7, 4, False, True, False, False),
    "static_v100": (48, 512, {0: 107, 1: 132, 2: 132, T4: 89, T5: 40, 3: 12}, 4, (2, 3), 96, 96, True, False, False, False),
    "v2_three_cards": (48, 512, {0: 117, 1: 130, 2: 130, 3: 135}, 2, (), 96, 32, False, True, False, False),
    "small_flip": (16, 128, {0: 28, 1: 30, 2: 30, T4: 20, T5: 12, 3: 8}, 4, (), 6, 3, True, False, True, False),
}

#: _scenario_hash(name) on a475dc5e8 (the 230v5i boot's tree, without this branch): python3 test_formhp_v100_bpfix_1106.py --golden
GOLDEN_A475 = {
    "full_v100_gamma": "653f43f4f888cd2de20ffa2e", "full_v100_hot": "513ebd75fb01794bba254c1e",
    "small_cpu_tier_big": "1202225cf618457b9d719d48", "small_flip": "7b01e657d9c5fef4d3dcee5b",
    "small_lanes_ladder_hold": "03853ed3ff4517ffc8843ce0", "static_v100": "4971f9a04f6f793d4ee01da3",
    "v2_three_cards": "bfccefcf063d914ddc27fb98",
}


def _world(name: str, seed: int = 0):
    L, E, cap, n_p, static, _slots, _bar, hot, ladder, _flip, hold = SCENARIOS[name]
    rng = np.random.default_rng(seed + 1106)
    order = np.stack([rng.permutation(E) for _ in range(L)])
    tabs = TierTables.initial(L, E, cap, order=order)
    s = dataclasses.replace(sc.CascadeSettings(), background=False, summary_every_s=0.0, tune_every_s=0.0)
    tc = tier_class_table(n_p, static_seats=static)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs(), tier_class=tc), s, top_k=8)
    ex.heat[:] = np.round(rng.gamma(0.6, 4.0, size=ex.heat.shape), 2)
    tier = np.asarray(tabs.tier_of)
    if hot:
        ex.heat[np.isin(tier, (T4, T5))] *= 4.0
    ex._busy_layers = lambda *a: (np.ones(L, bool), np.ones(L, bool))
    ex.saturated, ex.peer_saturated = True, False
    if n_p > 2:
        rates = {t: RATES[t] for t in sc.peer_tiers_of(tc)}
        ex.peer_bw = dict(rates)
        if rates and len(set(rates.values())) > 1:
            ex.peer_margin_scale = {t: v / max(rates.values()) for t, v in rates.items()}
        ex.ladder_tiers = tuple(sc.peer_tiers_of(tc))
    if ladder:
        vic = {}
        for l in range(L):
            host = np.nonzero(tier[l] == TIER_HOST)[0]
            vic[l] = sorted(host.tolist(), key=lambda e: (ex.heat[l, e], e))[: max(2, cap[0] // 8)]
        ex.kv_ahead = lambda vic=vic: vic
    if hold:
        ex.v100_hold = {(3, T4): time.monotonic() + 1e6, (5, T5): time.monotonic() + 1e6}
    return ex


def _driver(name: str, ex):
    _L, _E, cap, n_p, _static, slots, bar_slots, _hot, _ladder, flip, _hold = SCENARIOS[name]
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.executor = ex
    seats = {TIER_PEER1: 0, TIER_PEER2: 1, T4: 2, T5: 3} if n_p > 2 else {TIER_PEER1: 0, TIER_PEER2: 1}
    d.seat_of_tier = seats
    if n_p > 2:
        d.external_seats = frozenset({2, 3})
        # formhp-v100-directlane-1107: the pair admission of an external tier needs a free home of that tier in the layer (the V100 converts into
        # a FREE local slot at its LAND); these worlds give them plenty so the plans stay those of a475dc5e8 -- the rule itself is pinned in
        # test_formhp_v100_directlane_1107.py
        d._caps = {(l, t): int(cap[t]) + 10_000 for l in range(_L) for t in (T4, T5)}
        d.slot_bound, d._slotq = None, {}
    d.mailbox = types.SimpleNamespace(slots=slots, bar=types.SimpleNamespace(slots=bar_slots, disabled=""))
    d.store = types.SimpleNamespace(cpu={})
    d.settings = types.SimpleNamespace(flip=flip, idle_push=False)
    d.skips = {}
    d._lookups_at_commit = (0, 0)
    d.urgent_now = lambda: False
    d.room_now = lambda: False
    d._flip_hint = bool(flip)
    if flip:
        d._spare_counts = lambda tier, cap=None: np.full(len(ex.tables.tier_of), 3, np.int64)
    return d


def _plan(name: str, seed: int = 0):
    ex = _world(name, seed)
    d = _driver(name, ex)
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    return res, ex, d


def _digest(res, ex, d) -> str:
    chosen, planned, link, deferred = res[0], res[1], res[2], res[3]
    rows = [(int(p.layer), int(p.swap.promote), int(p.swap.demote), int(p.swap.promote_from), int(p.swap.demote_from),
             repr(float(p.swap.gain)), str(p.path), tuple(int(x) for x in p.new_promote), tuple(int(x) for x in p.new_demote),
             int(p.link_bytes)) for p in chosen]
    body = repr((rows, sorted((int(k), int(v)) for k, v in planned.items()), int(link), int(deferred),
                 sorted((str(k), int(v)) for k, v in ex.gated.items()), int(getattr(chosen, "deferred_admission", 0) or 0),
                 int(getattr(ex, "last_ladder", 0) or 0), int(getattr(ex, "last_chains", 0) or 0), sorted(d.skips.items())))
    return hashlib.sha256(body.encode()).hexdigest()[:24]


def _scenario_hash(name: str) -> str:
    res, ex, d = _plan(name)
    return _digest(res, ex, d)


# ---------------------------------------------------------------------------------------------------------------- the plans
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_plans_equal_the_a475dc5e8_goldens(name):
    assert GOLDEN_A475, "goldens not frozen"
    assert _scenario_hash(name) == GOLDEN_A475[name]


def test_the_v100_plan_runs_on_the_cpp_rule_with_the_margin_per_tier(monkeypatch):
    from flliper.srt.layers.moe import formhp_plan_cpp as pc

    if not pc.enabled():
        pytest.skip("plan library not buildable here")
    seen = []
    orig = pc.plan_layers_cpp

    def spy(*a, **k):
        seen.append((k.get("step"), k.get("margin_scale")))
        return orig(*a, **k)

    monkeypatch.setattr(pc, "plan_layers_cpp", spy)
    res, ex, d = _plan("full_v100_hot")
    assert [s for s, _ in seen] == ["host", "peers"]
    ms = seen[0][1]
    assert ms is not None and ms[T5] == pytest.approx(3.3 / 20.45) and ms[TIER_PEER1] == 1.0
    assert ex.plan_cpp_ms > 0.0
    # the mail-only lanes fill: the refusals are decided before the build, counted as the admission's
    assert ex.refused_prebuild > 0 and ex.gated["mailbox"] >= ex.refused_prebuild
    assert _digest(res, ex, d) == GOLDEN_A475["full_v100_hot"]


def _rows(rng, L, E, cap):
    order = np.stack([rng.permutation(E) for _ in range(L)])
    return np.asarray(TierTables.initial(L, E, cap, order=order).tier_of).astype(np.int64)


@pytest.mark.parametrize("seed", range(6))
def test_cpp_rule_with_a_margin_per_tier_is_the_python_rule_bit_for_bit(seed):
    from flliper.srt.layers.moe import formhp_plan_cpp as pc

    if not pc.enabled():
        pytest.skip("plan library not buildable here")
    rng = np.random.default_rng(seed)
    L, E = 8, 96
    cap = {0: 20, 1: 18, 2: 18, T4: 14, T5: 10, 3: 16}
    rows = _rows(rng, L, E, cap)
    H = np.round(rng.gamma(0.7, 5.0, size=(L, E)), 2)
    H[np.isin(rows, (T4, T5))] *= float(rng.choice([1.0, 3.0]))
    tc = tier_class_table(4)
    pts = sc.peer_tiers_of(tc)
    rates = {t: RATES[t] for t in pts}
    ms = {t: v / max(rates.values()) for t, v in rates.items()}
    s = dataclasses.replace(sc.CascadeSettings(), peer_margin=float(rng.choice([0.5, 2.0, 7.25])))
    keep = np.ones((L, E), np.uint8)
    keep[rng.random((L, E)) < 0.05] = 0
    rup = np.zeros((L, E), np.uint8)
    rdn = (rng.random((L, E)) < 0.1).astype(np.uint8)
    for step in ("host", "peers"):
        touched = np.zeros((L, E), np.uint8)
        if step == "peers":
            touched[rng.random((L, E)) < 0.1] = 1
        g_c: dict = {}
        b = pc.plan_layers_cpp(H, rows, s, busy=np.ones(L, bool), keep=keep, touched=touched, rev_up=rup, rev_dn=rdn,
                               tier_class=tc, class_pairs=sc.ALL_CLASS_PAIRS, gap_boost=1.5, gated=g_c, peer_bw=rates, step=step,
                               margin_scale=ms)
        cpp = [(int(b.layer[i]), repr(b.item(i))) for i in range(b.n)]
        g_p: dict = {}
        py = []
        for l in range(L):
            pinned = frozenset(np.flatnonzero(keep[l] == 0).tolist())
            rv = lambda e, d, l=l: bool(rdn[l][e]) if d < 0 else bool(rup[l][e])  # noqa: E731
            for it in sc.plan_lfu_layer(H[l], rows[l], s, tier_class=tc, class_pairs=sc.ALL_CLASS_PAIRS, pinned=pinned, reversing=rv,
                                        gap_boost=1.5, gated=g_p, peer_tiers=pts, peer_bw=rates, step=step,
                                        exclude=touched[l].astype(bool), margin_scale=ms):
                py.append((l, repr(it)))
        assert cpp == py, step
        assert {k: v for k, v in g_c.items() if v} == {k: v for k, v in g_p.items() if v}, step
    assert pc.margin_by_tier(tc, 2.0, None) is None and pc.margin_by_tier(tc, 2.0, {}) is None
    assert pc.margin_by_tier(tc, 2.0, {T5: 0.5, 9: 3.0}).tolist() == [0.0, 2.0, 2.0, 0.0, 2.0, 1.0]


@pytest.mark.parametrize("name", ["small_lanes_ladder_hold", "small_cpu_tier_big", "full_v100_hot", "small_flip", "v2_three_cards"])
def test_prebuild_refusal_off_gives_the_same_plan(monkeypatch, name):
    on = _plan(name)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PREBUILD_REFUSE", "0")
    off = _plan(name)
    assert _digest(*on) == _digest(*off) == GOLDEN_A475[name]
    assert off[1].refused_prebuild == 0
    if name == "small_flip":
        assert on[1].refused_prebuild == 0  # the flip admission counts its own refusals: never pre-decided
    elif name != "v2_three_cards":
        assert on[1].refused_prebuild > 0


@pytest.mark.parametrize("seed", range(1, 7))
def test_prebuild_refusal_is_exact_on_random_worlds(monkeypatch, seed):
    for name in ("small_lanes_ladder_hold", "small_cpu_tier_big"):
        on = _plan(name, seed)
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PREBUILD_REFUSE", "0")
        off = _plan(name, seed)
        monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PREBUILD_REFUSE")
        assert _digest(*on) == _digest(*off)


# ---------------------------------------------------------------------------------------------------------------- RUN tick
def _handoff_driver():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.prewait_stats = {}
    d.ticks = 7
    d._tick_plan_miss = 0
    d._pre_key = lambda: (False, False, ())
    d._tables_fp = lambda: 1
    d._plan_view_make = lambda unb: {}
    sub = []
    d._plan_pool_get = lambda: types.SimpleNamespace(submit=lambda *a: sub.append(a) or object())
    return d, sub


def test_the_run_tick_hands_the_plan_to_the_plan_thread(monkeypatch):
    for k in ("FLLIPER_FORMHP_PLAN_ASYNC", "FLLIPER_FORMHP_TICK_PLAN_ASYNC", "FLLIPER_FORMHP_RUN_PLAN_ASYNC"):
        monkeypatch.delenv(k, raising=False)
    d, sub = _handoff_driver()
    assert sc.CascadeSwapDriver._tick_plan_handoff(d, False) is False and not sub  # a plain tick (no replay, no RUN): the test harness (settings.background unset) computes in place
    d._run_tick = True
    assert sc.CascadeSwapDriver._tick_plan_handoff(d, False) is False and not sub  # 3 cards: the RUN plan stays in place in the harness
    d.external_seats = frozenset({2, 3})
    assert sc.CascadeSwapDriver._tick_plan_handoff(d, False) is True and len(sub) == 1 and d.prewait_stats["tick_async"] == 1
    # formhp-noinline-1107: the PRODUCTION driver (background True) hands EVERY non-idle tick over
    d2, sub2 = _handoff_driver()
    d2.settings = types.SimpleNamespace(background=True)
    assert sc.CascadeSwapDriver._tick_plan_handoff(d2, False) is True and len(sub2) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_RUN_PLAN_ASYNC", "0")
    assert sc.CascadeSwapDriver._tick_plan_handoff(d, False) is False and len(sub) == 1
    seen = []
    d2 = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d2.tick = lambda grant=True: seen.append((grant, getattr(d2, "_run_tick", None)))
    sc.CascadeSwapDriver.tick_run(d2)
    assert seen == [(True, True)] and d2._run_tick is False


def test_the_df_run_round_ticks_through_tick_run():
    import inspect

    from flliper.srt.speculative import formhp_df_run as dfr

    src = inspect.getsource(dfr)
    i = src.index('getattr(cur.swap, "tick_run", None)')
    assert src.index("_tr()", i) < src.index("cur.swap.tick(grant=True)", i)


# ---------------------------------------------------------------------------------------------------------------- §3b lines
@pytest.fixture
def _fe(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt.layers.moe import formhp_cascade_gil_effect as cge

    monkeypatch.setenv(cge.ENV, "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    yield fe, cge, t
    fe.reset_for_tests()


def _gil_lines(fe, cge, t):
    t["now"] += fe.window_s() + 1.0
    return [ln for ln in fe.tick() if f"name={cge.NAME} " in ln]


def _gil_line(fe, cge, t):
    lines = _gil_lines(fe, cge, t)
    assert len(lines) == 1, lines
    return lines[0]


def test_the_plan_writes_the_cascade_plan_gil_line(_fe):
    fe, cge, t = _fe
    _plan("small_lanes_ladder_hold")
    cge.room(1.5)
    ln = _gil_line(fe, cge, t)
    assert "metric=gil_ms_per_plan" in ln and "target=5" in ln and "inline=1 bg=0" in ln and "plans_per_s=" in ln
    assert "gil_ms_per_s=" in ln and "sched_gil_ms_per_s=" in ln and "room_n=1" in ln
    assert "prebuild_refused=0" not in ln  # the small lanes refuse before the build


def test_mutant_line_missing_when_the_plan_hook_is_gone(_fe, monkeypatch):
    fe, cge, t = _fe
    monkeypatch.setattr(sc._cge, "plan", lambda *a, **k: None)  # the mutant: _plan_compute no longer reports
    _plan("small_lanes_ladder_hold")
    assert _gil_lines(fe, cge, t) == []
    with pytest.raises(AssertionError):
        _gil_line(fe, cge, t)


def test_switch_off_records_nothing(_fe, monkeypatch):
    fe, cge, t = _fe
    monkeypatch.setenv(cge.ENV, "0")
    cge.plan(10.0, 2.0, "inline", 5)
    assert _gil_lines(fe, cge, t) == []


def test_on_line_once(caplog):
    import logging

    from flliper.srt.layers.moe import formhp_cascade_gil_effect as cge

    cge.reset_for_tests()
    with caplog.at_level(logging.INFO):
        cge.on_line(True, True, True, 4)
        cge.on_line(True, True, True, 4)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-BPFIX ON" in r.getMessage()]
    assert len(lines) == 1 and "plan rule=C++ for 4" in lines[0] and "NOFLIP" not in lines[0]

# ---------------------------------------------------------------------------------------------------------------- F10: no NOFLIP / flip-partial
# formhp-v100-directlane-1107: the V100 NOFLIP rule (a V100 seat took swaps in flip form only, the layers touching its tier left the job), the
# F8 partial flip that rescued them and the retry wait after a dropped plan are REMOVED -- an external seat's incoming experts are LANDED
# before the COMMIT in the pair form too (test_formhp_v100_directlane_1107.py pins the new rules).
def test_the_noflip_and_flip_partial_special_paths_are_gone():
    for name in ("_flip_partial", "_noflip_key", "_noflip_arm", "_noflip_waits"):
        assert not hasattr(sc.CascadeSwapDriver, name), name
    for name in ("_flip_partial_on", "_noflip_retry_s"):
        assert not hasattr(sc, name), name
    assert "mail_only_seats" not in open(sc.__file__).read()


if __name__ == "__main__" and "--golden" in sys.argv:
    print({n: _scenario_hash(n) for n in sorted(SCENARIOS)})
