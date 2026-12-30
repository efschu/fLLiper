# SPDX-License-Identifier: Apache-2.0
"""formhp-pyshare-1109 (P1 of entkopplung-stand-7xb2-1109.md): FEATURE-EFFECT ``cxxloop-python`` counts the C++ RUN rounds (share = py_live /
(py_live + eng_tail + run)), keeps the CXXWARM boot rounds apart (``py_warm``, no DEFECT) and prints a NO_DATA line in an empty window; FEATURE-EFFECT
``card-wait-python`` (ms/min) folds RUNGAP / HOSTIDLE / PFGAP into merge_tor's buckets. CPU only, plain pytest, never -n.

7xb2 (``boot_weg2_dkrnfnvfp4bbar1sw311091838_357242430f_1109_183844.D.log``): ``cxxloop-python python_share=1,00`` came only from the CXXWARM warm-up
rounds before READY; after READY 0 Python rounds against 10 304 RUN rounds, the line stayed silent and its last verdict (IMPL_GAP) stood.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import time
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_pfgap as G  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_pyshare as ps  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MS = 1_000_000
BLOCK = 8


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fe.reset_for_tests()
    ct.reset_defect_for_tests()
    ps.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_PYSHARE", raising=False)
    clock = {"t": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: clock["t"])
    yield clock
    fe.reset_for_tests()
    ct.reset_defect_for_tests()
    ps.reset_for_tests()


def _fields(line: str) -> dict:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out.setdefault(k, v)
    return out


def _close_window(name: str, clock) -> dict:
    """tick(0) starts the window (already started by the first booking), tick(60) closes it; the line of ``name``."""
    clock["t"] = 60.0
    lines = [ln for ln in fe.tick(now=60.0) if f"name={name} " in ln]
    assert len(lines) == 1, lines
    return _fields(lines[0])


def _tail(batch_rids):
    t = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    t.disabled = "test"          # _round names the round "disabled" at once: a Python round without any engine work
    c = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=r) for r in batch_rids]), bs=len(batch_rids))
    return t, c


# ---------------------------------------------------------------------------------------------------------------------------------
# (a) a CXXWARM boot round is no DEFECT: py_warm, one INFO line per reason
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_warm_batch_round_is_py_warm_not_a_defect(caplog, _clean):
    fe.tick(now=0.0)
    t, c = _tail(["formhp-cxxwarm-g1-0", "formhp-cxxwarm-g1-1"])
    caplog.set_level(logging.INFO)
    assert t.round(c, None) is None
    t.round(c, None)
    assert not [m for m in caplog.messages if "DEFECT python_round" in m]
    warm_lines = [m for m in caplog.messages if "python_round warm reason=disabled" in m]
    assert len(warm_lines) == 1 and "n=1 total=1" in warm_lines[0]                      # one INFO line per reason and boot
    assert t.python_warm == 2 and ct._PY_DEFECT["n"] == 0 and ct._PY_DEFECT["warm"] == 2
    f = _close_window(ct.PY_FE, _clean)
    assert f["py_warm"] == "2" and f["py_live"] == "0" and f["run"] == "0" and f["verdict"] == "NO_DATA"   # only boot rounds: no share, said so


def test_a_foreign_batch_round_is_a_live_defect(caplog, _clean):
    fe.tick(now=0.0)
    t2, c2 = _tail(["agent-1"])
    caplog.set_level(logging.INFO)
    t2.round(c2, None)
    assert len([m for m in caplog.messages if "DEFECT python_round reason=disabled" in m]) == 1
    ps.note_run_round(99)
    f = _close_window(ct.PY_FE, _clean)
    assert f["py_live"] == "1" and f["py_warm"] == "0" and f["verdict"] == "IMPL_GAP" and f["share"] == "0.0100"


# ---------------------------------------------------------------------------------------------------------------------------------
# (b) 100 RUN rounds, 0 Python: share 0, verdict OK, the line is printed
# ---------------------------------------------------------------------------------------------------------------------------------
def test_run_rounds_only_print_share_zero_ok(_clean):
    fe.tick(now=0.0)
    for _ in range(100):
        ps.note_run_round()
    f = _close_window(ct.PY_FE, _clean)
    assert f["run"] == "100" and f["py_live"] == "0" and f["eng_tail"] == "0" and f["share"] == "0.0000" and f["verdict"] == "OK"


def test_an_empty_window_prints_no_data_instead_of_leaving_the_old_verdict(_clean):
    fe.tick(now=0.0)
    ct.python_round_defect("chain_not_armed")                 # window 1: a live Python round -> IMPL_GAP
    f1 = _close_window(ct.PY_FE, _clean)
    assert f1["verdict"] == "IMPL_GAP"
    _clean["t"] = 120.0                                        # window 2: no round at all
    lines = [ln for ln in fe.tick(now=120.0) if f"name={ct.PY_FE} " in ln]
    assert len(lines) == 1, "the line is gone: the old verdict would stand"
    f2 = _fields(lines[0])
    assert f2["verdict"] == "NO_DATA" and f2["rounds"] == "0"


# ---------------------------------------------------------------------------------------------------------------------------------
# (c) 1 live Python round on 99 RUN rounds: share 0.01, IMPL_GAP
# ---------------------------------------------------------------------------------------------------------------------------------
def test_one_python_round_on_99_run_rounds_is_share_001_impl_gap(_clean):
    fe.tick(now=0.0)
    ct.python_round_defect("selacc_capture")
    for _ in range(99):
        ps.note_run_round()
    f = _close_window(ct.PY_FE, _clean)
    assert f["share"] == "0.0100" and f["verdict"] == "IMPL_GAP" and f["py_live"] == "1" and f["run"] == "99"


def test_the_engine_tail_rounds_are_in_the_denominator(_clean):
    fe.tick(now=0.0)
    ct.python_round_defect("warmup")
    for _ in range(3):
        ps.note_engine_tail_round()
    ps.note_run_round(6)
    f = _close_window(ct.PY_FE, _clean)
    assert f["share"] == "0.1000" and f["eng_tail"] == "3" and f["rounds"] == "10"


def test_the_consumer_books_one_add_per_consumed_round():
    import inspect

    src = inspect.getsource(rs.SchedRun._consume)
    i = src.index("self.rounds += 1")
    assert "_pys.note_run_round()" in src[i:i + 200]
    assert "python_round_defect(why, self.rank, warm=warm, what=" in inspect.getsource(ct.CxxTail._no)
    assert "self._cur_c = c" in inspect.getsource(ct.CxxTail.round)       # one store; the rids are read only when a Python round is named


def test_switch_off_registers_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PYSHARE", "0")
    ps.note_run_round()
    ps.note_card_wait("pf", 5.0)
    assert ct.PY_FE not in fe._FEATURES and ps.CW_FE not in fe._FEATURES


# ---------------------------------------------------------------------------------------------------------------------------------
# (d) card-wait-python adds three fake sources exactly
# ---------------------------------------------------------------------------------------------------------------------------------
def test_card_wait_sums_the_three_sources_exactly(_clean):
    fe.tick(now=0.0)
    # RUNGAP window: 3 x new_request (idle 10/20/30 -> p50 20, pass 4/6/8 -> p50 6), 1 x grant (idle 8, pass 2)
    ps.note_rungap({"new_request": [10.0, 20.0, 30.0], "grant": [8.0]}, {"new_request": [4.0, 6.0, 8.0], "grant": [2.0]})
    ps.note_card_wait("decode", 128.0)           # HOSTIDLE (idle_ms - rungap_ms) x n
    ps.note_card_wait("pf", 77.0)                # PFGAP sched_ms
    f = _close_window(ps.CW_FE, _clean)
    # end_new_request = 3 x (20 - 6) = 42, pass = 3 x 6 + 2 = 20, end_grant = 8 - 2 = 6, decode 128, pf 77 -> 273
    assert float(f["ms_per_min"]) == 273.0
    comps = dict(kv.split("=") for kv in f["components_ms_per_min"].split(","))
    assert comps == {"decode": "128", "pf": "77", "end_new_request": "42", "pass": "20", "end_grant": "6"}
    assert f["verdict"] == "IMPL_GAP" and "largest:_decode" in f["why"]


def test_card_wait_window_without_a_source_is_no_data(_clean):
    fe.tick(now=0.0)
    ps.note_run_round()
    clock = _clean
    clock["t"] = 60.0
    fe.tick(now=60.0)
    clock["t"] = 120.0
    lines = [ln for ln in fe.tick(now=120.0) if f"name={ps.CW_FE} " in ln]
    assert len(lines) == 1 and _fields(lines[0])["verdict"] == "NO_DATA"


def test_the_sources_book_where_they_emit(caplog):
    caplog.set_level(logging.INFO)
    h = rr.HostIdle()
    h.gap(6, 64.0)
    for i in range(rr.HostIdle.EVERY):
        h.round(6, 52.0 if i else None, (48.0, 50.0, 52.0)[i % 3] if i % 2 == 0 else None, 0.5, 0.2)
    assert ps._S["cw"]["decode"] == pytest.approx((3.00 - 1.00) * 64)                      # (idle_ms - rungap_ms) x n of the printed line
    now = time.perf_counter()
    G.begin()
    G.emit(types.SimpleNamespace(chunked_req=None),
           types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True), reqs=[], extend_num_tokens=4096), 77.0)
    assert ps._S["cw"]["pf"] == pytest.approx(77.0) and time.perf_counter() >= now
    g = rs.RunGap()
    for _ in range(rs.RunGap.EVERY):
        g.close({"why": "grant", "t0": 0, "t1": 40 * MS, "t2": 41 * MS, "t3": 42 * MS, "fct": 7}, 45 * MS, 47 * MS, 7)
    assert ps._S["cw"]["pass"] == pytest.approx(64 * 3.0) and ps._S["cw"]["end_grant"] == pytest.approx(64 * (7.0 - 3.0))


# ---------------------------------------------------------------------------------------------------------------------------------
# congruence with merge_tor.py: the real emitters' lines through merge_tor == the FE's window total
# ---------------------------------------------------------------------------------------------------------------------------------
def _merge_tor():
    for p in (os.environ.get("MERGE_TOR_PY"), "/srv/flliper/gpu-arb/devtools/merge_tor.py", os.path.expanduser("~/rigtest/merge_tor.py")):
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("merge_tor_for_pyshare", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    return None


def test_card_wait_matches_merge_tor_idle_per_min(tmp_path, caplog, _clean):
    mt = _merge_tor()
    if mt is None:
        pytest.skip("merge_tor.py not found (MERGE_TOR_PY, /srv/flliper/gpu-arb/devtools, ~/rigtest)")
    caplog.set_level(logging.INFO)
    fe.tick(now=0.0)
    # RUNGAP: 64 switches of three end reasons with different idle / pass
    g = rs.RunGap()
    whys = ["new_request", "grant", "finish", "new_request"]
    for i in range(rs.RunGap.EVERY):
        a = 3 + (i % 5)
        g.close({"why": whys[i % 4], "t0": 0, "t1": 40 * MS, "t2": (41 + i % 3) * MS, "t3": (43 + i % 7) * MS, "fct": 7},
                (50 + i % 11) * MS, (52 + (i % 11) + a) * MS, 7)
    # HOSTIDLE: the estimating line and the exact line (two bs)
    h = rr.HostIdle()
    h.gap(6, 64.0)
    for i in range(rr.HostIdle.EVERY):
        h.round(6, 52.0 if i else None, (48.0, 50.0, 52.0)[i % 3] if i % 2 == 0 else None, 0.5, 0.2)
    for i in range(rr.HostIdle.EVERY):
        h.exact(4, 30.0, 1.0 + (i % 3), "pause" if i % 2 else "rest")
        h.round(4, 31.0, 30.0, 0.0, 0.0)
    # PFGAP: three prefill passes
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True), reqs=[], extend_num_tokens=4096)
    for ms in (77.3, 51.2, 130.9):
        G.begin()
        G.emit(types.SimpleNamespace(chunked_req=None), batch, ms)
    log = tmp_path / "boot.D.log"
    log.write_text("".join(f"[2026-11-09 19:00:10 TP0] {m}\n" for m in caplog.messages
                           if m.startswith(("FORMHP-CXXRUN RUNGAP ", "FORMHP-HOSTIDLE ", "FORMHP-PFGAP "))))
    boot = mt.Boot()
    boot.feed(str(log))
    cells = boot.idle_cells("2026-11-09 19:00")
    assert cells and {"pass", "decode", "pf"} <= set(cells), cells
    f = _close_window(ps.CW_FE, _clean)
    live = float(f["ms_per_min"])
    ref = sum(cells.values())
    assert ref > 0 and abs(live - ref) / ref <= 0.01, (live, ref, cells, f["components_ms_per_min"])   # the acceptance asks +-5 %
    comps = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in f["components_ms_per_min"].split(",")}
    for k, v in cells.items():
        assert comps.get(k, 0.0) == pytest.approx(v, rel=0.02, abs=2.0), (k, comps, cells)
