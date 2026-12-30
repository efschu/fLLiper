# SPDX-License-Identifier: Apache-2.0
"""Z3 -- can the V100 member's stage boot capture overlap the PEERGRAPH loop? NO. This file pins WHY (CPU, fakes, no device, no boot).

The member's boot capture (``formhp_pf2b_stagesvc._member_seat`` -> ``formhp_pf2b_compute_1cat.boot_capture``, run with ``CP.no_quiet``) lives inside
``formhp_pf2b_stagesvc.install(rt)``, which ``formhp_worker_forward.install_formhp_peer_runtime`` calls from ``formhp_construct.construct_for_model_runner``
AFTER ``construct_rank`` (whose peer branch ran ``attach_peer_graph``). Four facts keep the two from overlapping:

  1. same function, same thread, in sequence: ``construct_rank(...)`` precedes ``install_formhp_peer_runtime(...)`` in ``construct_for_model_runner``, and the function
     starts no thread; ``serve_forever`` / ``serve_detached_peer`` are not called anywhere in ``formhp_construct`` except the in-process test world's ``start_peers``
     (the real peer serves from ``formhp_detach.DetachOutcome.serve``, after the scheduler's init: ``managers/scheduler.py`` ``detach_after_scheduler_init``);
  2. the only armed spin ``attach_peer_graph`` ever launches is the boot self-test, released and synchronized (``prearm_selftest``; pinned by
     ``test_formhp_peerpipe_1026.py::test_selftest_releases_the_idle_spin_and_consumes_nothing``; ``formhp_worker_forward.serve_forever`` says so in its own comment);
  3. the capture runs INSIDE ``install`` on the installing thread, before the stage service's ARM handler is registered (``formhp_pf2b_order.register_peer_handler`` is
     the last step of ``install``): no ARM / GO / END can reach the stage while it captures;
  4. a ``cu_mem_create`` OOM is not an exception (torch_memory_saver C++ aborts), so it is refused BEFORE the allocation: ``boot_capture_vram_check`` (pinned by
     ``test_formhp_pf2b_bootvram_pf5l3_1113.py``).
"""

from __future__ import annotations

import ast
import os
import pathlib
import sys
import threading
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SRT = pathlib.Path(SS.__file__).parent


def _calls_in(fn: ast.AST):
    """(line, dotted-name-tail) of every call inside ``fn``, in source order."""
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            out.append((n.lineno, name))
    return sorted(out)


def _func(tree: ast.AST, name: str) -> ast.FunctionDef:
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


# ----------------------------------------------------------------------------------------------------------------------- (1) order + no serving in construct
def test_construct_rank_comes_before_the_runtime_install_in_one_function_without_threads():
    tree = ast.parse((SRT / "formhp_construct.py").read_text(encoding="utf-8"))
    fn = _func(tree, "construct_for_model_runner")
    calls = _calls_in(fn)
    rank_lines = [ln for ln, nm in calls if nm == "construct_rank"]
    install_lines = [ln for ln, nm in calls if nm == "install_formhp_peer_runtime"]
    assert rank_lines and install_lines and max(rank_lines) < min(install_lines)      # the peer graph (inside construct_rank) is attached BEFORE install(rt) runs the capture
    assert not [nm for _, nm in calls if nm in ("Thread", "start_new_thread", "submit")]   # nothing here moves either step onto another thread


def test_the_peer_graph_is_attached_inside_construct_rank_before_the_boot_agreement():
    tree = ast.parse((SRT / "formhp_construct.py").read_text(encoding="utf-8"))
    calls = _calls_in(_func(tree, "construct_rank"))
    att = [ln for ln, nm in calls if nm == "attach_peer_graph"]
    agree = [ln for ln, nm in calls if nm == "boot_agreement"]
    assert att and agree and max(att) < min(agree)


def test_no_serving_loop_is_started_by_the_construction():
    tree = ast.parse((SRT / "formhp_construct.py").read_text(encoding="utf-8"))
    serving = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for ln, nm in _calls_in(fn):
            if nm in ("serve_forever", "serve_detached_peer", "serve_round"):
                serving.append((fn.name, nm))
    assert {f for f, _ in serving} <= {"start_peers", "run"}, serving         # only the in-process test world's start_peers (+ its closure run) serves; no construction path


def test_the_detached_peer_serves_only_from_the_detach_outcome():
    tree = ast.parse((SRT / "formhp_detach.py").read_text(encoding="utf-8"))
    owners = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef) for _, nm in _calls_in(fn) if nm == "serve_detached_peer"}
    assert owners == {"serve"}                                                  # DetachOutcome.serve, run by the scheduler after init (detach_after_scheduler_init)


# ----------------------------------------------------------------------------------------------------------------------- (3) the capture inside install
def test_boot_capture_runs_on_the_installing_thread_before_the_arm_handler_is_registered(monkeypatch, tmp_path):
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100a,v100b,5090")      # Z3 / LA14d: the seat is built only when PF2b names the card
    monkeypatch.setitem(OR._PEER, "handler", None)
    monkeypatch.setitem(SS._SVC, "svc", None)
    seen = {}
    prof = NS(kernel_lib="1cat", graph_required=True, stage_builder=lambda: "sm70-builder")
    monkeypatch.setattr(SS, "enabled", lambda: True)
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: prof)
    monkeypatch.setattr(SS, "_read_compute_infos", lambda svc: None)
    monkeypatch.setattr(SS, "_member_boot_spec", lambda rt, rank: {"layers": (20, 30)})
    monkeypatch.setattr(SS, "_member_expert_tier", lambda: None)
    monkeypatch.setattr(SS, "write_member_reply", lambda svc, error="": seen.setdefault("reply_at_handler", OR._PEER["handler"]))

    def capture(svc):
        seen["thread"] = threading.get_ident()
        seen["handler_during"] = OR._PEER["handler"]
        seen["svc_during"] = SS._SVC["svc"]
        seen["live_threads_named_pf2b"] = [t.name for t in threading.enumerate() if t.name.startswith("pf2b-") and t not in before]

    monkeypatch.setattr(C1, "boot_capture", capture)
    # the pool threads of earlier tests of the run (``pf2b-region-close`` of stagesvc, ``pf2b-v100w`` of exec: process-wide ThreadPoolExecutor singletons that stay alive) are not
    # this install's: only a pf2b- thread that did NOT exist before the install counts
    before = {t for t in threading.enumerate() if t.name.startswith("pf2b-")}          # the thread OBJECTS, not their names
    svc = SS.install(NS(exchange=NS(rank=3, geometry=NS(host_rank=0)), device="cpu"))
    assert svc is not None and seen["thread"] == threading.get_ident()          # synchronous: the caller's thread, install returns only after the capture
    assert seen["handler_during"] is None and seen["svc_during"] is None        # no ARM / GO / END can be handled, no service is registered, while it captures
    assert seen["live_threads_named_pf2b"] == []                                # no stage / arm / lend thread exists yet
    assert seen["reply_at_handler"] is None                                     # the reply to the host is written before the registration too: the host plans on a finished capture
    assert OR._PEER["handler"] is not None and SS._SVC["svc"] is svc            # registered only now, as the LAST step


def test_a_capture_that_raises_is_refused_by_name_and_install_still_registers(monkeypatch, tmp_path):
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ORDER", "v100a,v100b,5090")      # Z3 / LA14d: the seat is built only when PF2b names the card
    monkeypatch.setitem(OR._PEER, "handler", None)
    monkeypatch.setitem(SS._SVC, "svc", None)
    replies = []
    prof = NS(kernel_lib="1cat", graph_required=True, stage_builder=lambda: "sm70-builder")
    monkeypatch.setattr(SS, "enabled", lambda: True)
    monkeypatch.setattr(SS, "_member_profile", lambda rank, dev: prof)
    monkeypatch.setattr(SS, "_read_compute_infos", lambda svc: None)
    monkeypatch.setattr(SS, "_member_boot_spec", lambda rt, rank: {"layers": (20, 30)})
    monkeypatch.setattr(SS, "_member_expert_tier", lambda: None)
    monkeypatch.setattr(SS, "write_member_reply", lambda svc, error="": replies.append(error))

    def boom(svc):
        raise RuntimeError("capture exploded")

    monkeypatch.setattr(C1, "boot_capture", boom)
    svc = SS.install(NS(exchange=NS(rank=3, geometry=NS(host_rank=0)), device="cpu"))
    assert svc is not None and replies and "capture exploded" in replies[0]    # named in the member's reply; the decode rounds are not the stage's
    assert SS._SVC["svc"] is svc


# (4) the refusal BEFORE the allocation is pinned (with a mutant) by test_formhp_pf2b_bootvram_pf5l3_1113.py; (2) by test_formhp_peerpipe_1026.py::test_selftest_releases_the_idle_spin_and_consumes_nothing -- not duplicated here.
