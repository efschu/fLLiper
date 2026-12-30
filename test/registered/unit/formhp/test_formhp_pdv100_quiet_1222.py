"""An idle server keeps its scheduler rounds while the V100 group has a job of it (Scheduler._idle_quiet_why asks
formhp_pdv100_adopt.round_needed).

a1f1ae8c18, three equal cold 59k prompts on an otherwise empty server: both stages took 17.5 s every time, but the adoption came 18.1, 19.9 and
21.0 s after the divert. The finished packages are looked for by a round only (get_next_batch_to_run -> poll), a parked request is in no queue, so the
idle loop went quiet (on_idle alone) and the packages waited for whatever event woke it next.

The REAL skip gate, sleeper and adopt module (the fixtures of the z4e and the adopt tests). Mutant: the question not asked (the state before)."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import _fx, _req, _sched, group  # noqa: E402,F401  (the fixture)
from test_formhp_pdv100_ledger_1222 import _finish  # noqa: E402
from test_formhp_z4e_idle_review_1114 import _bare_sched, _sleeper  # noqa: E402

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _quiet_loop(monkeypatch):
    """A scheduler whose loop has gone quiet, as after ~1.5 s without work."""
    s = _bare_sched(monkeypatch)
    s.idle_sleeper = _sleeper()
    s.on_idle = lambda: None
    assert s.idle_sleeper.settle() and s.idle_sleeper.quiet_enter() and s.idle_sleeper.quiet_active()
    return s


def test_the_rounds_go_on_while_the_group_works_and_stop_when_it_is_done(group, monkeypatch):
    m, fx = _fx(True)
    loop, eng = _quiet_loop(monkeypatch), _sched(fx)
    assert loop._idle_quiet_why() is None and loop._idle_quiet_skip([]) is True      # no job: quiet as before
    assert AD.maybe_divert(eng, _req(range(500, 560), "a"))
    assert loop._idle_quiet_why() == "v100_group_job"
    assert loop._idle_quiet_skip([]) is False and not loop.idle_sleeper.quiet_active()   # the quiet state ends: this iteration is a full one (poll runs)
    for _ in range(5):
        assert loop._idle_quiet_skip([]) is False                                    # and so is every one after it
    keep = _finish(group, fx, monkeypatch, eng, "a", 60)
    assert not AD._PARKED and loop._idle_quiet_why() is None                         # taken in: the loop may go quiet again
    assert loop.idle_sleeper.quiet_enter() and loop._idle_quiet_skip([]) is True
    del keep


def test_mutant_without_the_question_the_packages_wait(group, monkeypatch):
    """The state of a1f1ae8c18: the job is out, the loop stays quiet, no round looks for the packages."""
    m, fx = _fx(True)
    loop = _quiet_loop(monkeypatch)
    assert AD.maybe_divert(_sched(fx), _req(range(500, 560), "a"))
    monkeypatch.setattr(AD, "round_needed", lambda: False)
    assert loop._idle_quiet_why() is None and all(loop._idle_quiet_skip([]) for _ in range(20))


def test_a_given_back_jobs_rows_need_rounds_too(group, monkeypatch):
    """Its rows come back only when a round sees both stages' end marks."""
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.round_needed() is False
    assert AD.maybe_divert(s, _req(range(600, 621), "b"))
    AD._PARKED["b"].t_post -= 10_000                                                 # long overdue: given back to D
    AD.poll(s)
    assert not AD._PARKED and "b" in AD._HELD and AD.round_needed() is True
    for x in AD.STAGES:
        open(AD.end_path(group, "b", x), "w").close()
    AD._release_held(s, force=True)
    assert AD.round_needed() is False


@pytest.mark.parametrize("name", ["_PARKED", "_HELD"])
def test_an_unreadable_module_keeps_the_loop_awake(monkeypatch, name):
    """_idle_quiet_why: an unreadable state is a reason too (the loop stays full)."""
    loop = _bare_sched(monkeypatch)

    class Bad(dict):
        def __bool__(self):
            raise RuntimeError("gone")
    monkeypatch.setattr(AD, name, Bad())
    assert str(loop._idle_quiet_why()).startswith("error:RuntimeError")
