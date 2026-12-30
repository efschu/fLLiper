# SPDX-License-Identifier: Apache-2.0
"""formhp-legacy-1026, category 2: per-round leftovers in the Form B host's world of one.

After the detach the host scheduler is a world of one (formhp_detach), yet per round it still ran:
  * the collective census + its "one-shot" capture census, re-dumped and re-logged every 50 iterations (formb14: 18x in
    35 decode rounds; the comparison never latched in a world of one) -- skipped on the solo host;
  * the S42 head-vote hold around the uniform pool budget, D-TRANSIENT-LEND, the DUAL KV stage and the resume-warm tick
    -- skipped on the solo host (``Scheduler._formhp_solo``, set by ``formhp_detach.mark_scheduler_solo``);
  * the barlink peer watchdog (peer probe + BAR1 abort-word D2H poll guarding TP/WORLD collectives that never run
    again) -- stopped on every rank at the detach.
The draft-token broadcast to shadow ranks and the HiCache/RPC/grammar collectives were already collapsed by the detach
rebind (SpecTpSync rebuilt, sites off at world_size 1). Form A: the class default ``_formhp_solo = False``.
"""

from __future__ import annotations

import ast
import inspect
import os
import textwrap
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_detach as fd
from flliper.srt.managers import scheduler as sched_mod
from flliper.srt.managers.scheduler_components import decode_round_log as drl_mod
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_detach_marks_the_host_scheduler_solo_and_samples_the_round_line():
    drl = types.SimpleNamespace(log_every=1)
    s = types.SimpleNamespace(metrics_reporter=types.SimpleNamespace(decode_round_log=drl))
    sites = fd.mark_scheduler_solo(s)
    assert s._formhp_solo is True and drl.log_every == drl_mod.FORMHP_SOLO_LOG_EVERY
    assert any("_formhp_solo" in x for x in sites)
    assert sched_mod.Scheduler._formhp_solo is False  # Form A: class default


def test_census_tick_skipped_on_the_solo_host():
    class _Boom:
        def __getattr__(self, name):
            raise AssertionError(f"census touched on the solo host ({name})")

    with mock.patch.object(sched_mod, "_CENSUS_ON", True), mock.patch.object(sched_mod, "_CENSUS", _Boom()):
        sched_mod.Scheduler._census_tick(types.SimpleNamespace(_formhp_solo=True))
        with pytest.raises(AssertionError, match="census touched"):  # red side: a non-solo scheduler runs it
            sched_mod.Scheduler._census_tick(types.SimpleNamespace(_formhp_solo=False))


def _calls_under_solo_guard(func, call_attrs):
    """Every call ``X.<attr>(...)`` / ``self.<attr>(...)`` named in ``call_attrs`` inside ``func`` sits in an ``if``
    whose test reads ``_solo`` / ``_formhp_solo`` (negated or as the else-branch's guard)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    found = {a: [] for a in call_attrs}

    def guarded_by_solo(test):
        return "_solo" in ast.unparse(test)

    def walk(node, guarded):
        for child in ast.iter_child_nodes(node):
            g = guarded
            if isinstance(child, ast.If) and guarded_by_solo(child.test):
                for c in child.body + child.orelse:
                    walk_stmt(c, True)
                continue
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in found:
                found[child.func.attr].append(g)
            walk(child, g)

    def walk_stmt(stmt, guarded):
        fake = ast.Module(body=[stmt], type_ignores=[])
        walk(fake, guarded)

    walk(tree, False)
    return found


def test_flip_round_hooks_sit_behind_the_solo_guard():
    found = _calls_under_solo_guard(sched_mod.Scheduler.get_next_batch_to_run,
                                    ("round_start", "on_batch", "tick", "arm", "disarm"))
    for name in ("round_start", "on_batch", "arm", "disarm"):
        assert found[name] and all(found[name]), (name, found[name])
    assert found["tick"] and all(found["tick"])  # _ddk.tick


def test_detach_stops_the_barlink_watchdog_after_the_last_old_group_collective():
    src = inspect.getsource(fd.detach_after_scheduler_init)
    i_twin = src.index('rv.gather("twin-built")')
    i_stop = src.index("stop_watchdog()")
    i_role = src.index('if role == "host":')
    assert i_twin < i_stop < i_role
