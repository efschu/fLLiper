"""residency-1109: FORMHP-RESIDENCY (formhp_residency.py) -- does the 5090 hold the right experts?

(1) Decode-only heat: ``HeatRecorder.decode_counts()`` = the heat file's counts minus the prefill windows (``mark_prefill``, fed by
    ``ExecutorObserver.prefill_counts``). MUTANT: "prefill counted into the decode heat" must fail the check.
(2) The line: cover per layer (residents among the top-K by decode heat, K = host slots), p50/min, resident_pct vs obergrenze_pct, window values,
    moves since the last line; every N committed jobs; quiet without decode lookups.
(3) Event-driven, never in the round path: AST -- the only call site is ``CascadeSwapDriver._commit_finish``; the drain / graph window / tick do not
    mention it. MUTANT: "line in the round path" (a call planted in ``counts_all``) must be caught.
(4) The env switch is registered, default ON (16).
"""

from __future__ import annotations

import ast
import logging
import os
import re

import numpy as np
import pytest

from flliper.srt import formhp_residency as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PY = os.path.join(ROOT, "python", "flliper")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class Tables:
    def __init__(self, tier_of):
        self.tier_of = np.asarray(tier_of, dtype=np.uint8)


class Ex:
    def __init__(self, tier_of, tl=None):
        self.tables = Tables(tier_of)
        self.tier_lookups = dict(tl or {0: 0, 1: 0, 2: 0, 3: 0})


class FakeRec:
    """The recorder's decode view only."""

    def __init__(self, L, E):
        self.D = np.zeros((L, E))

    def decode_counts(self):
        return self.D.copy()


def _setup(L=3, E=8):
    # host (tier 0) holds experts {0,1} in every layer; K = 2
    tier = np.full((L, E), 3, np.uint8)
    tier[:, :2] = 0
    ex, rec, out = Ex(tier), FakeRec(L, E), []
    return ex, rec, out, R.Residency(ex, rec, every=2, emit=out.append)


def _kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line.split(" (cover")[0]))


# ----------------------------------------------------------------------------------------------------------------------------------
# (1) decode-only heat
# ----------------------------------------------------------------------------------------------------------------------------------
def _check_decode_excludes_prefill(rec_cls):
    rec = rec_cls(2, 4)
    rec.add(0, np.array([5.0, 0, 0, 0]))              # decode window
    rec.add(0, np.array([0, 100.0, 0, 0]))            # prefill window: add() (the heat file) + mark_prefill()
    rec.mark_prefill(0, np.array([0, 100.0, 0, 0]))
    rec.add(1, np.array([0, 0, 7.0, 0]))
    assert rec.counts[0, 1] == 100.0                  # the heat file still counts the prefill (unchanged)
    d = rec.decode_counts()
    assert d[0, 0] == 5.0 and d[0, 1] == 0.0 and d[1, 2] == 7.0, d


def test_decode_counts_leave_prefill_out_and_the_heat_file_is_unchanged():
    pytest.importorskip("torch")  # the cascade module imports torch
    from flliper.srt.layers.moe.formhp_swap_cascade import HeatRecorder

    _check_decode_excludes_prefill(lambda L, E: HeatRecorder(L, E))
    rec = HeatRecorder(1, 4)
    rec.add(0, np.array([1.0, 2.0, 3.0, 4.0]))
    assert rec.payload()["0"] == [1.0, 2.0, 3.0, 4.0]  # the dump schema / values: untouched by the new accumulator


def test_mutant_prefill_counted_as_decode_is_caught():
    pytest.importorskip("torch")
    from flliper.srt.layers.moe.formhp_swap_cascade import HeatRecorder

    class Mutant(HeatRecorder):
        def mark_prefill(self, layer, counts):        # the mutant: the prefill row is NOT separated
            return None

    with pytest.raises(AssertionError):
        _check_decode_excludes_prefill(lambda L, E: Mutant(L, E))


def test_observer_prefill_counts_are_marked_and_decode_drain_is_not():
    torch = pytest.importorskip("torch")
    from flliper.srt.formhp_construct import ExecutorObserver
    from flliper.srt.layers.moe.formhp_swap_cascade import HeatRecorder

    class E2(Ex):
        def observe_prefill_row(self, layer, row):
            pass

        def observe_rows(self, mn):
            pass

    rec = HeatRecorder(3, 8)
    obs = ExecutorObserver(E2(np.zeros((3, 8))), 8, rec)
    obs.counts_all(torch.ones(3, 8), rnd=1)                                  # decode drain
    obs.prefill_counts(1, torch.tensor([0, 0, 50, 0, 0, 0, 0, 0]))           # prefill window, layer 1
    assert float(rec.counts.sum()) == 24 + 50 and float(rec.prefill_acc.sum()) == 50
    d = rec.decode_counts()
    assert float(d.sum()) == 24 and float(d[1, 2]) == 1.0
    # an executor WITHOUT observe_prefill_row: the prefill goes through ``counts`` -- still booked as prefill
    rec2 = HeatRecorder(3, 8)
    class E3(Ex):
        def observe_row(self, layer, row):
            pass

    obs2 = ExecutorObserver(E3(np.zeros((3, 8))), 8, rec2)
    obs2.prefill_counts(0, torch.tensor([9, 0, 0, 0, 0, 0, 0, 0]))
    assert float(rec2.counts.sum()) == 9 and float(rec2.decode_counts().sum()) == 0


# ----------------------------------------------------------------------------------------------------------------------------------
# (2) the line
# ----------------------------------------------------------------------------------------------------------------------------------
def test_cover_resident_and_obergrenze_from_known_tables():
    ex, rec, out, r = _setup()
    # layer 0: residents {0,1} are exactly the top-2 -> cover 1.0; layer 1: top-2 = {5,6} -> cover 0; layer 2: top-2 = {0,5} -> cover 0.5
    rec.D[0, :4] = [50, 30, 10, 10]
    rec.D[1, :8] = [0, 0, 0, 0, 0, 40, 30, 5]
    rec.D[2, :8] = [60, 0, 0, 0, 0, 40, 0, 0]
    ex.tier_lookups = {0: 180, 1: 0, 2: 0, 3: 20}
    assert r.on_commit(4, 1) is None                                       # first job of two
    line = r.on_commit(6, 2)
    assert line and out == [line]
    kv = _kv(line)
    assert kv["job"] == "2" and kv["jobs"] == "2" and kv["moves"] == "10" and kv["layers"] == "3/3" and kv["k_mean"] == "2.0"
    assert kv["cover_pct"] == "100,0,50"
    assert kv["cover_p50_pct"] == "50.0" and kv["cover_min_pct"].startswith("0.0@L1")
    total = 100 + 75 + 100                                                  # 275
    res = (50 + 30) + 0 + 60                                                # cells 0,1 per layer
    ober = 80 + 70 + 100
    assert float(kv["resident_pct"]) == pytest.approx(100 * res / total, abs=0.06)
    assert float(kv["obergrenze_pct"]) == pytest.approx(100 * ober / total, abs=0.06)
    assert float(kv["gap_pts"]) == pytest.approx(100 * (ober - res) / total, abs=0.11)
    assert kv["hit_cum_pct"] == "90.0" and kv["decode_lookups"] == "275"


def test_window_values_use_the_diff_since_the_last_line_and_moves_reset():
    ex, rec, out, r = _setup()
    rec.D[:, :4] = [[50, 30, 10, 10]] * 3
    r.on_commit(5, 1)
    r.on_commit(5, 2)
    assert _kv(out[-1])["moves"] == "10"
    rec.D[0, 2] += 100                                                      # the window: lookups on a cold cell (tier 3) only
    r.on_commit(1, 3)
    line = r.on_commit(2, 4)
    kv = _kv(line)
    assert kv["moves"] == "3" and kv["win_lookups"] == "100" and float(kv["resident_win_pct"]) == 0.0
    # the cumulative top-K sets stay: layer 0 now ranks {2,0}; the window's 100 sit on cell 2, inside the sets
    assert float(kv["ober_win_pct"]) == 100.0


def test_quiet_without_decode_heat_and_a_layer_with_fewer_experts_than_slots():
    ex, rec, out, r = _setup()
    assert r.on_commit(1, 1) is None and r.on_commit(1, 2) is None and out == []      # no decode lookups yet: no line
    rec.D[0, 0] = 10                                                         # only one expert with heat: K' = min(2, 1) = 1
    rec.D[1, 5] = 10                                                         # a hot cold cell, no resident hit
    r.on_commit(0, 3)
    kv = _kv(r.on_commit(0, 4))
    assert kv["layers"] == "2/3" and kv["cover_pct"] == "100,0,-"           # layer 2 has no heat: '-', not a fake 0 / 100


def test_a_broken_executor_or_recorder_never_raises():
    r = R.Residency(object(), object(), every=1)
    assert r.on_commit(1, 1) is None

    class Boom:
        def decode_counts(self):
            raise RuntimeError("boom")

    r2 = R.Residency(Ex(np.zeros((1, 2))), Boom(), every=1)
    assert r2.on_commit(1, 1) is None and r2.skipped == 1


# ----------------------------------------------------------------------------------------------------------------------------------
# (2b) residency2-1110 M0: cover against the heat the PLACEMENT follows (executor.heat), the window's own upper bound
# ----------------------------------------------------------------------------------------------------------------------------------
def _warm_vs_load(live_src=None):
    """Warm-up profile (cumulative decode heat) is the experts {4,5}; the load heat (decayed, executor.heat) is {0,1}; the residents are {0,1} =
    top-K of the LIVE heat. Returns the Residency line's kv after a window whose lookups all sit on {0,1}."""
    L, E = 3, 8
    ex, rec, out, r = _setup(L, E)
    ex.heat = np.zeros((L, E))
    ex.heat[:, 0], ex.heat[:, 1] = 90.0, 70.0                 # the decayed heat the cascade plans by: residents {0,1}
    ex.heat[:, 2] = 5.0
    rec.D[:, 4], rec.D[:, 5] = 1000.0, 800.0                  # boot-cumulative decode heat: the warm-up profile, dominated by {4,5}
    r.on_commit(1, 1)
    r.on_commit(1, 2)                                         # first line (window = everything since boot)
    rec.D[:, 0] += 60.0                                       # the load window: all lookups on the residents
    rec.D[:, 1] += 40.0
    r.on_commit(1, 3)
    return r, _kv(r.on_commit(1, 4))


def test_cover_live_is_high_when_cover_cumulative_is_low():
    r, kv = _warm_vs_load()
    # residents {0,1} are exactly the top-2 of executor.heat -> live 100; against the cumulative warm-up profile {4,5} they are no hit at all -> 0
    assert kv["cover_live_p50_pct"] == "100.0" and kv["cover_live_min_pct"] == "100.0"
    assert kv["cover_p50_pct"] == "0.0"
    # the window: 300 lookups, all on the residents; the window's own top-2 is {0,1} too: bound 100 %, rel_win 1.00
    assert kv["win_lookups"] == "300" and float(kv["resident_win_pct"]) == 100.0
    assert float(kv["ober_own_win_pct"]) == 100.0 and kv["rel_win"] == "1.00"
    assert float(kv["ober_win_pct"]) == 0.0            # the cumulative top-K sets {4,5} hold none of it: the OLD reference is off by the whole window
    assert R.LAST["cover_live_p50_pct"] == 100.0 and R.LAST["rel_win"] == 1.0      # published for FEATURE-EFFECT back-by-heat (its benefit figure)


def test_cover_live_is_low_when_the_residents_are_not_the_live_top_k():
    """review A6 (the failure direction): residents {0,1}, executor.heat top {6,7} -> cover_live 0, not 100."""
    L, E = 3, 8
    ex, rec, out, r = _setup(L, E)
    ex.heat = np.zeros((L, E))
    ex.heat[:, 6], ex.heat[:, 7] = 90.0, 70.0
    rec.D[:, 0], rec.D[:, 1] = 50.0, 30.0                    # (the cumulative profile favours the residents: cover_p50 is high, cover_live must not be)
    r.on_commit(1, 1)
    kv = _kv(r.on_commit(1, 2))
    assert kv["cover_live_p50_pct"] == "0.0" and kv["cover_live_min_pct"].startswith("0.0") and kv["cover_p50_pct"] == "100.0"
    ex.heat[:, 6:8] = 0.0
    ex.heat[:, 0], ex.heat[:, 1] = 95.0, 80.0                # the live top-2 is now {0, 1}: 100
    r.on_commit(1, 3)
    kv = _kv(r.on_commit(1, 4))
    assert kv["cover_live_p50_pct"] == "100.0"


def test_mutant_cover_live_always_100_is_caught():
    """MUTANT 'immer 100' (review A6): every layer's live cover forced to 1.0 -> the failure-direction test goes red."""
    src = _read("srt/formhp_residency.py")
    needle = "out.append(float(host[l, order].sum()) / kk)"
    assert src.count(needle) == 1
    ns = {"__name__": "formhp_residency_mutant100"}
    exec(compile(src.replace(needle, "out.append(1.0)"), "formhp_residency_mutant100.py", "exec"), ns)
    orig = R.Residency
    try:
        R.Residency = ns["Residency"]
        with pytest.raises(AssertionError):
            test_cover_live_is_low_when_the_residents_are_not_the_live_top_k()
    finally:
        R.Residency = orig
    test_cover_live_is_low_when_the_residents_are_not_the_live_top_k()


def test_ober_own_win_is_the_windows_upper_bound_and_rel_win_the_ratio():
    L, E = 1, 8
    ex, rec, out, r = _setup(L, E)                        # residents {0,1}
    ex.heat = np.zeros((L, E))
    ex.heat[0, :2] = [10, 9]
    rec.D[0, :] = [1, 1, 1, 1, 1, 1, 1, 1]
    r.on_commit(0, 1)
    r.on_commit(0, 2)
    rec.D[0, :] += [30, 10, 60, 0, 0, 0, 0, 0]            # window 100: resident cells hold 40; its own top-2 {2,0} holds 90
    r.on_commit(0, 3)
    kv = _kv(r.on_commit(0, 4))
    assert float(kv["resident_win_pct"]) == 40.0 and float(kv["ober_own_win_pct"]) == 90.0
    assert kv["rel_win"] == "0.44"
    assert float(kv["ober_own_win_pct"]) >= float(kv["resident_win_pct"])     # the own bound can never lie below the residents


def test_live_fields_are_dashes_without_executor_heat_and_old_fields_stay():
    ex, rec, out, r = _setup()                              # the Ex of these tests has no .heat
    rec.D[:, :4] = [[50, 30, 10, 10]] * 3
    r.on_commit(1, 1)
    kv = _kv(r.on_commit(1, 2))
    assert kv["cover_live_p50_pct"] == "-" and kv["cover_live_min_pct"] == "-"
    for key in ("cover_p50_pct", "cover_min_pct", "resident_pct", "obergrenze_pct", "gap_pts", "resident_win_pct", "ober_win_pct", "hit_cum_pct"):
        assert key in kv, key


def test_mutant_live_cover_from_the_boot_heat_is_caught():
    """MUTANT 'live = boot-heat': the live reference taken from the cumulative decode heat instead of executor.heat must fail the check."""
    src = _read("srt/formhp_residency.py")
    needle = 'H = getattr(self.executor, "heat", None)'
    assert src.count(needle) == 1
    mutant = src.replace(needle, "H = self.recorder.decode_counts()")
    ns = {"__name__": "formhp_residency_mutant"}
    exec(compile(mutant, "formhp_residency_mutant.py", "exec"), ns)

    orig = R.Residency
    try:
        R.Residency = ns["Residency"]
        with pytest.raises(AssertionError):
            test_cover_live_is_high_when_cover_cumulative_is_low()
    finally:
        R.Residency = orig
    test_cover_live_is_high_when_cover_cumulative_is_low()      # and the real module passes


# ----------------------------------------------------------------------------------------------------------------------------------
# (4) switch / arm
# ----------------------------------------------------------------------------------------------------------------------------------
def test_env_is_registered_default_on_and_arm_attaches_or_stays_off(monkeypatch, caplog):
    from flliper.srt.environ import envs

    assert int(envs.FLLIPER_FORMHP_RESIDENCY.get()) == 16
    caplog.set_level(logging.INFO)

    class Drv:
        executor = Ex(np.zeros((1, 2)))

    d = Drv()
    assert R.arm(d, FakeRec(1, 2)) is d._residency and d._residency.every == 16
    assert any("FORMHP-RESIDENCY ON:" in m.getMessage() for m in caplog.records)
    d2 = Drv()
    assert R.arm(d2, None) is None and not hasattr(d2, "_residency")      # no recorder: named OFF, nothing attached
    monkeypatch.setenv("FLLIPER_FORMHP_RESIDENCY", "0")
    d3 = Drv()
    assert R.arm(d3, FakeRec(1, 2)) is None and not hasattr(d3, "_residency")
    monkeypatch.setenv("FLLIPER_FORMHP_RESIDENCY", "4")
    assert R.arm(Drv(), FakeRec(1, 2)).every == 4


def test_host_tier_literal_matches_the_placement():
    from flliper.srt.formhp_placement import TIER_HOST

    assert R.HOST_TIER == TIER_HOST


# ----------------------------------------------------------------------------------------------------------------------------------
# (3) event-driven, never in the round path (AST)
# ----------------------------------------------------------------------------------------------------------------------------------
def _funcs_mentioning(src, needles):
    """Names of the functions whose body mentions one of the needles (attribute names, names or string constants)."""
    tree = ast.parse(src)
    hits = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for n in ast.walk(fn):
            nm = (n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name)
                  else n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else "")
            if any(k in nm for k in needles):
                hits.add(fn.name)
    return hits


NEEDLES = ("_residency", "on_commit", "formhp_residency")
ROUND_PATH = {"counts_all", "counts", "observe_rows", "observe_row", "tick", "tick_deferred", "poll", "on_round", "run_lagged", "drain"}


def _round_path_violations(files):
    """Round-path functions that mention the line: the drain, the graph window's drain, every tick."""
    bad = []
    for path, src in files.items():
        for name in _funcs_mentioning(src, NEEDLES):
            if name in ROUND_PATH or name.startswith("_observe_rows"):
                bad.append((os.path.basename(path), name))
    return bad


def _read(rel):
    with open(os.path.join(PY, rel)) as fh:
        return fh.read()


def test_the_only_call_site_is_the_commit_finish_and_nothing_sits_in_the_round_path():
    files = {rel: _read(rel) for rel in ("srt/formhp_construct.py", "srt/formhp_graph_window.py", "srt/layers/moe/formhp_swap_cascade.py")}
    assert _round_path_violations(files) == []
    assert _funcs_mentioning(files["srt/layers/moe/formhp_swap_cascade.py"], ("_residency",)) == {"_commit_finish", "_batch_books"}      # (nemochonk-1223: the exchange's batches, a line every 10 s)


def test_mutant_line_in_the_round_path_is_caught():
    src = _read("srt/formhp_construct.py")
    i = src.index("    def counts_all(self, heat: Any, rnd: Optional[int] = None, rounds: int = 1) -> None:")
    j = src.index("\n", src.index('"""', src.index('"""', i) + 3))      # end of the docstring line
    mutant = src[:j] + "\n        getattr(self.executor, '_residency').on_commit(0, rnd)" + src[j:]
    ast.parse(mutant)
    assert ("formhp_construct.py", "counts_all") in _round_path_violations({"srt/formhp_construct.py": mutant})
    assert _round_path_violations({"srt/formhp_construct.py": src}) == []


def test_module_has_no_device_access_no_thread_no_timer():
    src = _read("srt/formhp_residency.py")
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert not mods & {"torch", "triton", "ctypes", "threading", "time"}, mods     # no thread, no timer: event-driven only
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"cuda", "synchronize", "cpu", "item", "numpy", "record_event", "wait_stream", "tolist", "sleep", "Timer"}, attrs
