# SPDX-License-Identifier: Apache-2.0
"""k46e point 4 (py-spy of ace55ab8ff): the swap tuner's prices once per dependency key instead of once a
settled exchange / plan / heat-gate candidate -- ``settle_exchange_moves -> _settle_moves -> gaps -> gap / _resolved_gap / t_quantile``,
``tier_costs -> tier_cost_marginal -> marginals / solve / stderr_b / measured_slope`` and ``swap_cost -> staging_overhead ->
np.median(_snap(_busy_dt / _idle_dt))``. The rolling medians come from a sorted mirror (exact: np.median's number), the prices are memoised
against everything they read (the tuner's sums and switches, the tier-cost recorder's data version). THE SAME NUMBERS: every memoised value
against its computation as before (no memo, np.median) after every feed and every recorder change. MUTANTS caught: a tuner key without
its sums, a recorder key without its data version, the even-count median off by one, a mirror that does not follow the trims,
the cascade's gaps keyed without the tuner; a fit that does not report its points to its recorder. CPU only."""
from __future__ import annotations

import collections
import dataclasses
import importlib.util
import inspect
import math
import os
import sys
import textwrap
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_tune as st  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_classcost_lookup_1107 import CARDS, X4, X16, _drive_lk  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

DT = (0.015625, 0.03125, 0.046875)   # binary fractions: exact sums, real ties in the histories


@pytest.fixture(autouse=True)
def _every_round_counts(monkeypatch):
    monkeypatch.setattr(tc, "LK_STRIDE", 1)
    yield
    tc.disarm()


def _recorder(mod=tc, Lyr=6):
    if mod is not tc:
        mod.LK_STRIDE = 1
    return mod.TierCostRecorder("k", layers=Lyr, top_k=1, max_decode_rows=200, every=1, previous=None, path="/nonexistent/tc.json",
                                peer_classes=tc.peer_classes_of(CARDS))


def _same(a, b) -> bool:
    """Equal, NaN equal to NaN (a seed gap is NaN), through tuples / lists / dicts / dataclasses."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return type(a) is type(b) and _same(dataclasses.asdict(a), dataclasses.asdict(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


class _Before:
    """The tuner and the recorder as before k46e: no memo anywhere, np.median of the histories (the feeds call the same functions)."""

    def __init__(self, t, rec=None):
        self.t, self.rec = t, rec

    def __enter__(self):
        t, mod = self.t, sys.modules[type(self.t).__module__]
        self.saved = (t._med, t.marginal_fn, t.partner_fn)
        t._med = None
        t.marginal_fn = lambda: mod._TIER_COST_MARGINAL()
        t.partner_fn = lambda: mod._PARTNER_MARGINALS()
        if self.rec is not None:
            self.rec._memo = lambda name, fn: fn()
        return self

    def __exit__(self, *exc):
        self.t._med, self.t.marginal_fn, self.t.partner_fn = self.saved
        if self.rec is not None:
            del self.rec._memo
        return False


def _prices(t, rec, ex, gaps_fn=None):
    out = {f"gap:{r}": t.gap(r) for r in st.ROUTES}
    out.update(tier_costs=t.tier_costs(), swap_cost=t.swap_cost(), staging=t.staging_overhead(), medians=t.round_medians(),
               t_round=t.t_round(), partner_gaps=t.partner_gaps(),
               pair=[t.partner_pair_gap(a, b) for a in (1, 2, 4, 5) for b in (1, 2, 4, 5) if a != b],
               cascade_gaps=(gaps_fn or sc.CascadeExecutor.gaps)(ex))
    if rec is not None:
        out.update(marginals=rec.marginals(), lookup=rec.lookup_marginals(), slope={k: rec.measured_slope(k) for k in rec.keys})
    return out


def _drift(t, rec, steps, rng, gaps_fn=None, monkeypatch=None) -> int:
    """Feeds and recorder changes in turn; after each the memoised prices against the ones computed as before (twice each: the
    second read is the memo's). -> the number of steps whose prices differ (0 = the same numbers)."""
    now = [0.0]

    def tick(busy):
        now[0] += DT[int(rng.integers(0, 3))]
        t.on_tick(now[0], busy=busy)

    def new_table():
        cache = dict(rec._lk_cache)
        if X16 in cache:
            cache[X16] = dict(cache[X16], per_lookup_us=float(cache[X16]["per_lookup_us"]) * float(rng.uniform(0.5, 1.5)))
        rec._lk_cache = cache

    def env(v):
        if monkeypatch is not None:
            monkeypatch.setenv("FLLIPER_FORMHP_TIER_COST_MIN_LINES", v)

    feeds = [lambda: tick(True), lambda: tick(False), lambda: t.on_commit(int(rng.integers(1, 4)), float(rng.uniform(1e-3, 5e-3))),
             lambda: t.on_clock({"span_ms": float(rng.uniform(15.0, 30.0))}), lambda: tick(True),
             lambda: t.on_block(rng.poisson(3.0, size=(4, 16)).astype(np.float64), 3), lambda: tick(False)]
    changes = [lambda: _drive_lk(rec, rng, lines=1, cens_level=20.0),
               lambda: rec.fits["host"].add(1.0, float(rng.integers(5, 30)), float(rng.uniform(30.0, 90.0))),
               new_table, lambda: rec._lk_cache.pop(X4, None), lambda: rec.regime.__setitem__("peer", True),
               lambda: env("3"), lambda: env("8"), lambda: rec.lk_host.add(1.0, float(rng.integers(5, 30)), float(rng.uniform(1.0, 9.0)))]
    bad = 0
    seen = set()
    ex = types.SimpleNamespace(tuner=t, settings=t.s)   # ONE executor: the cascade's memo lives on it
    for i in range(steps):
        feeds[i % len(feeds)]()
        if rec is not None and i % 3 == 2:
            changes[(i // 3) % len(changes)]()
        got, again = _prices(t, rec, ex, gaps_fn), _prices(t, rec, ex, gaps_fn)
        with _Before(t, rec):
            ref = _prices(t, rec, ex, gaps_fn)
        bad += int(not (_same(got, ref) and _same(again, ref)))
        seen.add((round(float(ref["gap:host_cpu"].value), 9), round(float(ref["swap_cost"].value), 12)))
    assert len(seen) > 3, seen   # the prices did move: the comparison means something
    return bad


def test_every_memoised_price_is_the_one_computed_as_before_after_every_feed_and_recorder_change(monkeypatch):
    rng = np.random.default_rng(3)
    rec = _drive_lk(_recorder(), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    t = st.SwapTuner(st_settings(), layers=4)
    assert _drift(t, rec, 63, rng, monkeypatch=monkeypatch) == 0
    tc.disarm()                                                   # no recorder: the means / seeds, still the same numbers
    assert _drift(t, None, 21, rng) == 0


def st_settings():
    return sc.CascadeSettings()


def test_a_round_prices_once_however_often_the_settle_the_plan_and_the_gate_read(monkeypatch):
    rng = np.random.default_rng(5)
    rec = _drive_lk(_recorder(), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    t = st.SwapTuner(st_settings(), layers=4)
    now = 0.0
    for i in range(40):
        now += DT[i % 3]
        t.on_tick(now, busy=bool(i % 2))
    t.on_commit(3, 3e-3)
    n = collections.Counter()

    def count(obj, name):
        real = getattr(obj, name)

        def run(*a, **k):
            n[name] += 1
            return real(*a, **k)
        monkeypatch.setattr(obj, name, run)

    for name in ("_marginals", "_lookup_marginals", "_measured_slope"):
        count(rec, name)
    for name in ("_gap", "_tier_costs", "_partner_gaps"):
        count(t, name)
    ex = types.SimpleNamespace(tuner=t, settings=t.s)
    for _ in range(200):
        sc.CascadeExecutor.gaps(ex)
        t.tier_costs()
        t.partner_gaps()
        rec.measured_slope("host")
    assert n["_gap"] == len(st.ROUTES) and n["_tier_costs"] == 1 and n["_partner_gaps"] == 1, n
    # at most once: the recorder's prices may already be memoised from the drive (its log lines read them) -- same data, same key
    assert n["_marginals"] <= 1 and n["_lookup_marginals"] <= 1 and n["_measured_slope"] == 1, n
    t.on_tick(now + DT[0], busy=False)                            # the next round: the tuner's prices once more
    for _ in range(200):
        sc.CascadeExecutor.gaps(ex)
    assert n["_gap"] == 2 * len(st.ROUTES), n
    assert n["_marginals"] <= 1 and n["_lookup_marginals"] <= 1, n  # the recorder's data did not move: its prices stay
    m0 = n["_marginals"]
    _drive_lk(rec, rng, lines=1, cens_level=20.0)                  # a GRAPHCLOCK line: new points
    sc.CascadeExecutor.gaps(ex)
    assert n["_marginals"] > m0 and n["_gap"] == 3 * len(st.ROUTES), n


@pytest.mark.parametrize("keep", [5, 37])
def test_the_rolling_medians_are_np_median_of_the_histories_through_the_trims(monkeypatch, keep):
    assert _median_drift(st, monkeypatch, keep) == 0


def _median_drift(mod, monkeypatch, keep) -> int:
    monkeypatch.setattr(mod, "HISTORY_KEEP", keep)
    t = mod.SwapTuner(st_settings(), layers=4)
    t.commit_pairs, t.commit_s, t.commit_jobs = 5, 0.01, 2
    rng = np.random.default_rng(keep)
    now, bad, trims, last = 0.0, 0, 0, 0
    for i in range(30 * keep):
        now += DT[int(rng.integers(0, 3))] if rng.random() < 0.7 else float(rng.uniform(0.01, 0.05))
        t.on_tick(now, busy=bool(rng.random() < 0.4))
        if rng.random() < 0.5:
            t.on_clock({"span_ms": float(rng.choice([20.0, 25.0, float(rng.uniform(10.0, 30.0))]))})
        trims += int(len(t._tick_dt) < last)
        last = len(t._tick_dt)
        got = (t.round_medians(), t.staging_overhead(), t.t_round(), t.swap_cost())
        with _Before(t):
            ref = (t.round_medians(), t.staging_overhead(), t.t_round(), t.swap_cost())
        bad += int(not _same(got, ref))
    assert trims >= 5, trims
    t._busy_dt.append(0.5)                                         # a history filled directly: the mirror follows it
    with _Before(t):
        ref = t.round_medians()
    bad += int(not _same(t.round_medians(), ref))
    return bad


def test_a_reader_thread_during_the_schedulers_appends_keeps_the_mirror_equal_to_the_history(monkeypatch):
    monkeypatch.setattr(st, "HISTORY_KEEP", 50)
    t = st.SwapTuner(st_settings(), layers=4)
    t.commit_pairs = 3
    stop, errs = threading.Event(), []

    def reader():
        try:
            while not stop.is_set():
                t.staging_overhead()
                t.round_medians()
                t.t_round()
        except Exception as e:  # noqa: BLE001 -- the test's verdict
            errs.append(e)

    th = threading.Thread(target=reader)
    th.start()
    now = 0.0
    try:
        for i in range(20000):
            now += DT[i % 3] * (1.0 + (i % 7) / 8.0)
            t.on_tick(now, busy=bool(i % 3 == 0))
            t.on_clock({"span_ms": 10.0 + (i % 11)})
    finally:
        stop.set()
        th.join()
    assert not errs, errs
    for which, arr in (("tick", t._tick_dt), ("busy", t._busy_dt), ("idle", t._idle_dt), ("spans", t._spans)):
        t._median(which, arr)
        assert t._med[which].vals == sorted(arr), which


# -- mutants ------------------------------------------------------------------------------------------------------------------------
def _mutant(mod, old, new, more=()):
    src = open(mod.__file__).read()
    for o, n in ((old, new), *more):
        assert src.count(o) == 1, o
        src = src.replace(o, n)
    name = f"{mod.__name__}_k46e_mutant"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = mod.__file__
    sys.modules[name] = m
    exec(compile(src, mod.__file__, "exec"), m.__dict__)
    return m


@pytest.fixture
def mutant():
    made = []

    def make(mod, old, new, more=()):
        m = _mutant(mod, old, new, more)
        made.append(m.__name__)
        return m
    yield make
    for name in made:
        sys.modules.pop(name, None)


def test_mutant_a_tuner_key_without_its_sums_is_caught(mutant, monkeypatch):
    m = mutant(st, "        return (tuple(self.fix.items()), self.commit_pairs, self.commit_s, self.commit_jobs, self.busy_rounds,\n"
                   "                self.idle_rounds, self.rounds, len(self._busy_dt), len(self._idle_dt), len(self._spans), len(self._tick_dt),\n"
                   "                tuple(self.c_sum.values()), tuple(self.n_sum.values()), self.rho1_sum, self.rho2_sum, self.rho_n, self.blocks_n,\n"
                   "                self.block_rounds_sum, self.s, ext)\n",
               "        return (tuple(self.fix.items()), ext)\n")
    rng = np.random.default_rng(3)
    rec = _drive_lk(_recorder(), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    assert _drift(m.SwapTuner(st_settings(), layers=4), rec, 21, rng, monkeypatch=monkeypatch) > 0


def test_mutant_a_recorder_key_without_its_data_version_is_caught(mutant, monkeypatch):
    m = mutant(tc, "        return (self._verbox[0], lk, len(lk), self.previous, min_lines(), tuple(self.regime.values()))\n",
               "        return (lk, len(lk), self.previous, min_lines(), tuple(self.regime.values()))\n")
    rng = np.random.default_rng(3)
    rec = _drive_lk(_recorder(m), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    assert _drift(st.SwapTuner(st_settings(), layers=4), rec, 21, rng, monkeypatch=monkeypatch) > 0


def test_mutant_the_even_count_median_off_by_one_is_caught(mutant, monkeypatch):
    m = mutant(st, "        return float((v[n // 2 - 1] + v[n // 2]) / 2.0)\n", "        return float(v[n // 2])\n")
    assert _median_drift(m, monkeypatch, 37) > 0


def test_mutant_a_mirror_that_does_not_follow_the_trims_is_caught(mutant, monkeypatch):
    m = mutant(st, "        if len(m) + 1 == len(arr):\n            m.add(x)\n        else:\n            m.rebuild(arr)\n", "        m.add(x)\n",
               (("            if len(m) != len(arr):\n                m.rebuild(arr)\n", ""),))
    assert _median_drift(m, monkeypatch, 37) > 0


def test_mutant_the_cascade_gaps_keyed_without_the_tuner_is_caught(monkeypatch):
    src = textwrap.dedent(inspect.getsource(sc.CascadeExecutor.gaps))
    old = "key = None if mk is None else (tn, mk, _route_on())"
    assert src.count(old) == 1
    ns = dict(sc.__dict__)
    exec(src.replace(old, "key = None if mk is None else (tn, _route_on())"), ns)
    rng = np.random.default_rng(3)
    rec = _drive_lk(_recorder(), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    assert _drift(st.SwapTuner(st_settings(), layers=4), rec, 21, rng, gaps_fn=ns["gaps"], monkeypatch=monkeypatch) > 0


def test_mutant_a_fit_that_does_not_report_its_points_to_its_recorder_is_caught(mutant, monkeypatch):
    bump = "        vb = self._vbox\n        if vb is not None:\n            vb[0] += 1\n"
    src = open(tc.__file__).read()
    assert src.count(bump) == 2                                     # add and merge
    i = src.index(bump)
    m = mutant(tc, src[i - 400:i + len(bump)], src[i - 400:i])      # the one in ``add``
    rng = np.random.default_rng(3)
    rec = _drive_lk(_recorder(m), rng, lines=14, cens_level=20.0)
    tc.arm(rec)
    assert _drift(st.SwapTuner(st_settings(), layers=4), rec, 21, rng, monkeypatch=monkeypatch) > 0


def test_the_clock_side_threads_snapshot_moves_the_originals_version():
    """Production: ``on_clock`` hands the side thread a SHALLOW copy of the recorder (``copy.copy``) -- the fits are shared, the points and a
    regime change land through the copy. The original (the armed one, the one the tuner reads) must see both, also for the points that go
    to the fits a regime change put in through the copy."""
    import copy

    rec = _drive_lk(_recorder(), np.random.default_rng(4), lines=3, cens_level=20.0)
    k0 = rec.data_key()
    iv = copy.copy(rec)
    iv.fits["host"].add(1.0, 5.0, 40.0)
    k1 = rec.data_key()
    assert k1 != k0
    iv.fits["host"], iv.fresh["host"] = tc.Fit2(), tc.Fit2()       # what _regime_check does on the snapshot
    iv._own()
    iv._verbox[0] += 1
    k2 = rec.data_key()
    assert k2 != k1
    iv.fits["host"].add(1.0, 6.0, 41.0)                            # a later point to the replaced fit
    assert rec.data_key() != k2


def test_a_deep_copy_of_the_tuner_has_its_own_lock_and_prices_afresh():
    """test_formhp_plancpp_1027 deep-copies a whole executor (its tuner with it): the histories' lock cannot be copied -- the copy gets its own,
    the same histories and mirrors (copied), no memo (its keys hold the armed recorder)."""
    import copy

    t = st.SwapTuner(st_settings(), layers=4)
    now = 0.0
    for i in range(50):
        now += DT[i % 3]
        t.on_tick(now, busy=bool(i % 2))
    t.on_commit(2, 2e-3)
    t.gap("host_cpu")
    c = copy.deepcopy(t)
    assert c._med_lock is not t._med_lock and "_memo_d" not in c.__dict__ and "_memo_d" in t.__dict__
    assert c._med["busy"].vals == t._med["busy"].vals and c._med["busy"] is not t._med["busy"]
    assert _same(c.round_medians(), t.round_medians()) and _same(c.gap("host_cpu"), t.gap("host_cpu"))
    c.on_tick(now + 1.0, busy=False)                                # the copy's own history: the original's does not move
    assert len(c._tick_dt) == len(t._tick_dt) + 1
