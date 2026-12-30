"""formhp-pf2b-runner-1108: the stage runner's gate (formhp_pf2b_gate) -- default ON, ACTIVE only when the selftest passes.

* today: REAL_RUNNER is built (default ON) and the three seams + effect lines are present -- inactive only for the missing device smoke
  (named reason); the CPU coherence of the device driver passes;
* the seam check is real: a copy of the tree with a seam removed (or the target renamed) names exactly that seam (mutants);
* every check met (runner, sites, smoke log with DONE rc=0) -> active; then episode_begin returns an Episode at once whose plan comes from
  the gate's worker thread (the scheduler thread never plans);
* inactive / pending -> episode_begin returns None at once and starts the selftest off the caller's thread;
* the scheduler's hook sits in formhp_chunk_fit._longrest_begin; the planner's line names the gate state.
"""

from __future__ import annotations

import os
import time

import pytest

from flliper.srt import formhp_pf2b_gate as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = os.path.dirname(G.__file__)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.SMOKE_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_RUNNER", raising=False)
    G.reset_for_tests()
    yield
    G.reset_for_tests()


def test_today_inactive_with_named_reasons():
    st = G.selftest()
    assert st.switch and st.done and not st.active
    assert st.checks["cpu_coherence"] is True
    assert G.REAL_RUNNER is True and st.checks["real_runner"] is True
    assert all(v is True for v in st.checks["seams"].values()), st.checks["seams"]
    assert set(st.checks["seams"]) == {s[0] for s in G.SEAMS} and len(G.SEAMS) == 5
    assert all(v is True for v in st.checks["effect_lines"].values()), st.checks["effect_lines"]
    assert st.reasons == ["device_smoke not given"], st.reasons
    assert not any(r.startswith("build_sites missing") for r in st.reasons)   # GDN, QSA (qkv/o_proj/attn/indexer), HC, PLE carry their build
    sites = G.build_sites()
    assert all(sites[k][1] == sites[k][0] >= 1 for k in G.REQUIRED_KINDS), sites
    assert st.summary().startswith("inactive(")


def test_all_checks_met_is_active_and_episode_begin_plans(tmp_path, monkeypatch):
    log = tmp_path / "smoke.log"
    log.write_text("PF2B-STAGESMOKE coherence ... ok=1\nPF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv(G.SMOKE_ENV, str(log))
    monkeypatch.setattr(G, "REAL_RUNNER", True)
    monkeypatch.setattr(G, "build_sites", lambda srt_dir=None: {k: (2, 2) for k in G.REQUIRED_KINDS})
    G.ensure_selftest(sync=True)
    assert G.state().active and G.state().summary() == "active"
    ep = G.episode_begin(13440 * 5, 0, sync=True)
    assert ep is not None and ep.ready and ep.plan.verdict == "stages" and ep.plan_ms > 0
    short = G.episode_begin(2048, 0, sync=True)                          # a short rest: below the planner's threshold -> today's path
    assert short is not None and not short.ready and short.verdict == "pf2a"
    t0 = time.perf_counter()
    bg = G.episode_begin(13440 * 5, 0)                                   # the scheduler thread only queues: the plan comes by event
    assert (time.perf_counter() - t0) < 0.05 and bg is not None
    for _ in range(600):
        if bg.verdict != "planning":
            break
        time.sleep(0.01)
    assert bg.ready
    G.episode_end(bg)
    assert not bg.ready


def _tree_copy(tmp_path):
    import shutil

    dst = tmp_path / "srt"
    for rel in {s[1] for s in G.SEAMS} | {"formhp_pf2b_exec.py", "formhp_pf2b_sender.py", "formhp_pf2b_stagesvc.py"}:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(os.path.join(SRT, rel), dst / rel)
    return dst


@pytest.mark.parametrize("seam,rel,old,new", [
    ("eager_runner->exec.host_forward", "model_executor/runner/eager_runner.py", "_pf2b_host_forward(model_runner", "_no_seam(model_runner"),
    ("formhp_host_mlp->current_stage_sender", "formhp_worker_forward.py", "_pf2b_sender.current_stage_sender()", "_pf2b_sender.other()"),
    ("formhp_worker_route->stagesvc", "formhp_worker_forward.py", "_pf2b_svc.worker_route(", "_pf2b_svc.other_route("),
    ("formhp_worker_route->stagesvc", "formhp_pf2b_stagesvc.py", "def worker_route(", "def worker_route_gone("),
    ("serve_round->detached_round", "formhp_worker_forward.py", "st_rows = _pf2b_detached_round(self)", "st_rows = None"),
    ("_pf2b_detached_round->stagesvc", "formhp_worker_forward.py", "return _svc.detached_round(rt)", "return None"),
])
def test_seam_mutants_name_the_seam(tmp_path, seam, rel, old, new):
    dst = _tree_copy(tmp_path)
    assert all(v is True for v in G.seams(str(dst)).values())
    src = (dst / rel).read_text()
    assert old in src, (rel, old)
    (dst / rel).write_text(src.replace(old, new))
    got = G.seams(str(dst))
    assert got[seam] is not True and all(v is True for k, v in got.items() if k != seam), got


def test_effect_line_mutant_and_selftest_reason(tmp_path, monkeypatch):
    dst = _tree_copy(tmp_path)
    assert all(v is True for v in G.effect_lines(str(dst)).values())
    p = dst / "formhp_pf2b_exec.py"
    p.write_text(p.read_text().replace('FE_NAME = "pf2b-run"', 'FE_NAME = "pf2b-xx"'))
    assert G.effect_lines(str(dst))["FE_NAME"] is not True
    monkeypatch.setattr(G, "seams", lambda srt_dir=None: {"eager_runner->exec.host_forward": "gone"})
    st = G.selftest()
    assert not st.active and any(r.startswith("seams missing: eager_runner->exec.host_forward") for r in st.reasons)


def test_inactive_returns_at_once_and_switch_off():
    assert G.episode_begin(13440 * 5) is None                           # pending: None, selftest started on its own thread
    os.environ["FLLIPER_FORMHP_PF2B_RUNNER"] = "0"
    try:
        assert G.episode_begin(13440 * 5) is None and G.state().summary() == "off"
    finally:
        del os.environ["FLLIPER_FORMHP_PF2B_RUNNER"]


def test_wiring():
    cf = open(os.path.join(SRT, "formhp_chunk_fit.py")).read()
    assert "_pf2bg.episode_begin(" in cf and 'LONGREST_EP["pf2b"]' in cf and "_pf2b_haus_episode(" in cf
    st = open(os.path.join(SRT, "formhp_pf2b_stages.py")).read()
    assert "_g.state().summary()" in st and "_g.ensure_selftest(sync=True)" in st
