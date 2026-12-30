# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1106 §24 (230dk ecc2544ad): (1) the RUN pause's price split -- pause_ms is the engine's wait at the paused round and
also holds the rounds in flight the card computes meanwhile (bs1 p50 44.5 ms against a measured card loss of 7.3 p50 / 10.5 mean ms over
the 7 rounds around a pause); FORMHP-SWAP-RUNCAD now names card_ms (that loss), lat_ms (the predecessor consumed -> the boundary's start)
and bnd_ms (the boundary's work); (2) the plateau fallback: bs1 inversions_rule stayed at 1575-1850 for 450 commits at k_debt=3 -- no
inversions removed over W jobs -> k_conv until they rise, a repair opens or deferred pairs appear; (3) the masked accept's candidates with a
scalar where (one kernel less)."""

from __future__ import annotations

import logging
import time
import types
from collections import deque

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

PL_ENV = ("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", "FLLIPER_FORMHP_SWAP_RUN_K_DEBT", "FLLIPER_FORMHP_SWAP_RUN_K_CONV",
          "FLLIPER_FORMHP_SWAP_RUN_INV_LO", "FLLIPER_FORMHP_SWAP_RUN_INV_HI", "FLLIPER_FORMHP_SWAP_RUN_PLATEAU",
          "FLLIPER_FORMHP_SWAP_RUN_PLATEAU_W", "FLLIPER_FORMHP_SWAP_RUN_PLATEAU_DROP", "FLLIPER_FORMHP_SWAP_RUN_PLATEAU_RISE")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for v in PL_ENV:
        monkeypatch.delenv(v, raising=False)


def _deb(inv=None, deferred=0, urgent=False):
    import test_formhp_bs1_postwait_1027 as pw

    d, _cpu, _reg = pw._bare(3)
    d.job.deferred = deferred
    d.urgent_now = lambda: urgent
    d.executor = types.SimpleNamespace(rule_inversions=lambda: inv, settings=types.SimpleNamespace(lfu=inv is not None))
    return d


def _job_k(d, inv, deferred=0, urgent=False):
    """The next job (no cached k) with these debt signals -> its k."""
    d.job = types.SimpleNamespace(**{k: v for k, v in vars(d.job).items() if k != "_run_every"})
    d.job.deferred = deferred
    d.urgent_now = lambda: urgent
    d.executor.rule_inversions = lambda: inv
    return d._run_every()


# 230dk bs1, one value per job: flat within 5 % of the window's first value
FLAT = [1700, 1680, 1750, 1660, 1800, 1690, 1720, 1710]


def test_a_flat_debt_over_w_jobs_falls_back_to_the_converged_cadence():
    d = _deb(inv=FLAT[0])
    ks = [_job_k(d, v) for v in FLAT]
    assert ks == [3] * 7 + [16]
    assert d._run_debt_last["plateau"].startswith("on@")
    assert _job_k(d, 1750) == 16                 # still on the plateau
    assert _job_k(d, 2300) == 3                  # rose > 25 % above it: the debt cadence again
    assert d._run_debt_last["plateau"].startswith("left@")


def test_a_falling_debt_keeps_the_debt_cadence():
    d = _deb(inv=1700)
    ks = [_job_k(d, v) for v in range(1700, 900, -80)]   # 10 jobs, each removes ~5 %
    assert ks == [3] * len(ks)
    assert not d._run_debt_last["plateau"].startswith("on@")


def test_a_repair_or_deferred_pairs_leave_the_plateau_at_once():
    d = _deb(inv=FLAT[0])
    for v in FLAT:
        _job_k(d, v)
    assert _job_k(d, 1700) == 16
    assert _job_k(d, 1700, deferred=200) == 3     # above one job's cap (96): a backlog
    assert _job_k(d, 1700) == 3                  # the watch starts again
    for v in FLAT:
        _job_k(d, v)
    assert _job_k(d, 1700, urgent=True) == 3


def test_the_plateau_switch_off_is_the_section_21_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RUN_PLATEAU", "0")
    d = _deb(inv=FLAT[0])
    assert [_job_k(d, v) for v in FLAT + FLAT] == [3] * 16
    assert d._run_debt_last["plateau"] == "off"


def _rd():
    from flliper.srt.speculative import formhp_round_run as rr

    d = rr.RunDriver.__new__(rr.RunDriver)
    d.pause_card_ms, d.pause_lat_ms, d.pause_bnd_ms = [], [], []
    d._t_ready = None
    d._cl_rows = deque(maxlen=32)
    d._cl_pending = []
    return d


def test_the_card_loss_of_a_pause_is_the_seven_round_span_against_the_median_period():
    d = _rd()
    p = 20
    per = {r: 20.0 for r in range(0, 30)}
    per[p + 1], per[p + 2] = 50.0, 1.0           # the issue period that holds the wait, then the engine catches up
    d._cl_pending.append(p)
    for r in range(0, p + 7):                    # review s24 L4: a cluster closes when round last + 6 is in
        d._cl_rows.append((r, per[r]))
        d._card_loss(r)
    assert d.pause_card_ms == [pytest.approx(11.0)]   # (5 x 20 + 50 + 1) - 7 x 20
    assert not d._cl_pending


def test_a_round_missing_from_the_window_gives_no_sample():
    d = _rd()
    p = 20
    d._cl_pending.append(p)
    for r in [x for x in range(0, p + 7) if x != p + 1]:
        d._cl_rows.append((r, 20.0))
        d._card_loss(r)
    assert d.pause_card_ms == [] and not d._cl_pending


def test_the_boundary_note_splits_latency_and_work():
    d = _rd()
    t = time.perf_counter()
    d._t_ready = t - 0.004
    d.note_boundary(t, t + 0.002)
    assert d.pause_lat_ms == [pytest.approx(4.0, abs=0.01)] and d.pause_bnd_ms == [pytest.approx(2.0, abs=0.01)]
    assert d._t_ready is None
    d.note_boundary(t, t + 0.001)                # no predecessor time seen: work only
    assert len(d.pause_lat_ms) == 1 and len(d.pause_bnd_ms) == 2


def test_poll_stamps_the_predecessor_of_the_paused_round():
    from flliper.srt.speculative import formhp_round_run as rr

    class _T:
        def clone(self):
            return self

    class _Ring:
        ring = 4

        def seq(self, r):
            return r + 1 if r < 3 else 0

        def tokens(self, r, rows):
            return _T()

        commit = bonus = nsl = tokens

    d = _rd()
    d.ring, d.rows, d.running, d._lag_max = _Ring(), 1, None, 0
    import ctypes

    d.consumed, d._bp_word = ctypes.c_uint64(0), ctypes.c_uint64(0)
    d.pause = types.SimpleNamespace(at=3)          # the engine waits at round 2 (at = round + 1)
    seen = []
    d.on_round = lambda out: seen.append(d._t_ready)
    assert d.poll() == 3
    assert seen[0] is None and seen[1] is not None   # stamped when round 1 (the predecessor of the paused round 2) was consumed


def test_loop_step_notes_the_boundary(monkeypatch):
    from flliper.srt.speculative import formhp_round_run_sched as rs

    calls = []

    class Drv:
        consumed = types.SimpleNamespace(value=5)

        def request(self, ev):
            pass

        def step(self):
            return None

        def paused_round(self):
            return 5

        def resume_pause(self, p):
            calls.append(("resume", p))

        def note_boundary(self, t_b, t_e):
            calls.append(("note", t_e >= t_b))

    st = rs.SchedRun(types.SimpleNamespace(cxxrun_boundary=lambda batch, p: calls.append(("bnd", p))))
    st.driver, st.batch = Drv(), object()
    sched = types.SimpleNamespace(waiting_queue=[])
    sched.__dict__["_cxxrun"] = st
    assert rs.loop_step(sched) is True
    assert calls == [("bnd", 5), ("resume", 5), ("note", True)]


def test_the_runcad_line_names_the_price_split_and_the_plateau(caplog):
    from flliper.srt.speculative import formhp_df_run as dfr

    caplog.set_level(logging.INFO)
    st = dfr.DfRun.__new__(dfr.DfRun)
    st.counts, st._said, st.lag = {}, set(), 2

    class Sw:
        _run_commit_wanted = True
        _run_hold_commit = True
        _run_debt_last = {"k": 16, "inv": 1700, "urgent": False, "deferred": 0, "plateau": "on@1705"}

        def tick(self):
            self._last_commit_moves = 6

    drv = types.SimpleNamespace(pause_ms=[44.0, 45.0], pause_card_ms=[7.0, 9.0, 15.0], pause_lat_ms=[3.0, 4.0], pause_bnd_ms=[5.0, 6.0])
    st.cur = types.SimpleNamespace(mapper_asked=False, swap=Sw(), swap_asked=True, ent=types.SimpleNamespace(driver=drv))
    st.boundary(None, 77)
    line = [m for m in caplog.messages if "FORMHP-SWAP-RUNCAD commits=1 " in m]
    assert line
    ln = line[0]
    assert "plateau=on@1705" in ln and "card_ms=9.0/15.0(n=3)" in ln and "card_mean_ms=10.3" in ln
    assert "lat_ms=4.0/4.0(n=2)" in ln and "bnd_ms=6.0/6.0(n=2)" in ln and "pause_ms=44.5/" in ln


def test_the_masked_candidates_use_a_scalar_where():
    import torch

    from flliper.srt.speculative import formhp_adaptive_k_rt as akrt

    rt = akrt.AdaptiveKRuntime.__new__(akrt.AdaptiveKRuntime)
    live = torch.tensor([[True, True, False, False], [True, False, False, False]])
    rt.arm = types.SimpleNamespace(live=lambda bs: live)
    cand = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.int64)
    out = rt.accept_candidates(cand, 2)
    assert out.dtype == torch.int64
    assert out.tolist() == [[5, 6, -1, -1], [9, -1, -1, -1]]


def test_the_plateau_is_on_by_default():
    d = _deb(inv=FLAT[0])
    for v in FLAT:
        _job_k(d, v)
    assert d._run_debt_last["plateau"].startswith("on@")


# -- review s21/s23 ---------------------------------------------------------------------------
def test_deferred_pairs_are_debt_only_above_one_jobs_cap():
    d = _deb(inv=100, deferred=96)
    assert d._run_every() == 16                  # the plan's own cut (adapt_swaps = 96): no debt
    d = _deb(inv=100, deferred=97)
    assert d._run_every() == 3


def test_a_fixed_cadence_is_named_in_the_debt_record(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY_RUN", "5")
    d = _deb(inv=800)
    assert d._run_every() == 5
    assert d._run_debt_last["k"] == 5 and d._run_debt_last["plateau"] == "fixed"


def test_a_part_refused_by_its_preflight_lands_no_moves(monkeypatch):
    import test_formhp_bs1_postwait_1027 as pw
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    d, _cpu, _reg = pw._bare(30)
    d._prerow = None
    d._last_commit_moves = None
    d.job.programs, d.job.commit_parts, d.job.commit_pos = [], [], 0
    d._select_part = lambda job, everything, min_pos=None, rounds=1, cell_cap=None: ([], [(0, 1, 2, 3, 4, 5)] * 3, 0)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_part_preflight", lambda *a, **k: False)
    d._commit_part()
    assert d._last_commit_moves is None


def test_a_key_with_switches_never_takes_the_stale_spec_info():
    import test_formhp_cxxrun_s23_1106 as s23

    w2 = s23._w2()
    from flliper.srt.speculative import formhp_round_loop as rl

    w = w2.World(rl.lib())                       # no sampling part in the key (tkey[4] None)
    try:
        w2._armed(w)
        seen = []
        w.ct.switch_selacc = lambda te, si, di: seen.append(di) or ""
        for e in w.ct.entries.values():          # but switchable launches (the fake tail keeps no recording)
            e.rec = types.SimpleNamespace(switches=[object()])
        for r in w.reqs:
            r.sampling_params.top_k = None
        assert w.run.offer(w.batch) == "selacc_capture" and not seen
    finally:
        w.close()


# -- review s24 -----------------------------------------------------------------------------------
def test_boundaries_without_a_job_take_no_plateau_sample():
    d = _deb(inv=1700)
    d.job = None
    for _ in range(12):                          # 12 boundaries after the last job committed, the inversions unchanged
        d._run_every()
    assert d._run_pl["hist"] == [] and not d._run_pl["on"]
    assert d._run_debt_last["plateau"] == "nojob"


def test_a_ramp_is_no_plateau():
    d = _deb(inv=1700)
    ks = [_job_k(d, int(1700 * 1.03 ** i)) for i in range(10)]   # +3 % per job: the debt cadence does not keep up, it buys nothing yet
    assert ks == [3] * 10
    assert not d._run_pl["on"]


def test_every_plateau_transition_names_itself(caplog):
    caplog.set_level(logging.INFO)
    d = _deb(inv=FLAT[0])
    for v in FLAT:
        _job_k(d, v)
    _job_k(d, 2300)
    msgs = [m for m in caplog.messages if m.startswith("FORMHP-SWAP-RUNCAD-PLATEAU")]
    assert len(msgs) == 2 and msgs[0].startswith("FORMHP-SWAP-RUNCAD-PLATEAU on inv=1710 k 3->16")
    assert msgs[1].startswith("FORMHP-SWAP-RUNCAD-PLATEAU left inv=2300 k 16->3")


def test_overlapping_pause_windows_share_one_cluster_loss():
    d = _rd()
    per = {r: 20.0 for r in range(0, 40)}
    per[21], per[22] = 50.0, 1.0                 # the wait of the pause at 20
    per[24], per[25] = 50.0, 1.0                 # and of the pause at 23 (k_debt = 3)
    d._cl_pending += [20, 23]
    for r in range(0, 30):
        d._cl_rows.append((r, per[r]))
        d._card_loss(r)
    # one window 18..27 (10 rounds): 2 x (50 + 1) + 6 x 20 = 222 against 10 x 20 -> 22 ms, shared: 11 each (not 2 x 11 + neighbours' waits)
    assert d.pause_card_ms == [pytest.approx(11.0), pytest.approx(11.0)]


def test_a_cleared_pause_leaves_no_latency_stamp():
    from flliper.srt.speculative import formhp_round_run as rr

    d = _rd()
    d.pause = types.SimpleNamespace(req=1, resume=0, at=5)
    d._t_ready = time.perf_counter() - 100.0
    rr.RunDriver._pause_clear(d)
    assert d._t_ready is None


def test_two_first_callers_start_one_side_thread(monkeypatch):
    import threading

    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "1")
    go = threading.Event()
    ths = [threading.Thread(target=lambda: (go.wait(), fe.start_side())) for _ in range(4)]
    for t in ths:
        t.start()
    go.set()
    for t in ths:
        t.join()
    try:
        assert sum(1 for t in threading.enumerate() if t.name == "feature-effect-side") == 1
    finally:
        fe.reset_for_tests()
