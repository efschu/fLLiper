# SPDX-License-Identifier: Apache-2.0
"""formhp-tritoncache-1108: every rank process gets its own TRITON_CACHE_DIR sub-directory.

Boot death 08.11. ("function takes exactly 49 arguments (30 given)"): all ranks shared one Triton cache dir,
a warm load bound another kernel's launcher (upstream triton #12429 / #11512). The fix: early in run_scheduler_process,
``arm_per_rank_triton_cache`` splits TRITON_CACHE_DIR into base/r<tp_rank>. CPU only, no GPU, no Triton import needed:
Triton reads the env lazily at the first cache access (knobs.py descriptor), so the env value is what counts.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_triton_cache as tc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class LogCap:
    """Minimal logger stand-in: collects (level, rendered) lines."""

    def __init__(self):
        self.lines = []

    def info(self, msg, *args):
        self.lines.append(("info", msg % args if args else msg))

    def warning(self, msg, *args):
        self.lines.append(("warning", msg % args if args else msg))


def _clean_env(monkeypatch):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv(tc.ENV_SWITCH, raising=False)
    monkeypatch.setattr(tc, "_ARMED_LINES", [])


def test_per_rank_split_after_rank_init(monkeypatch):
    """Rank initialisation points TRITON_CACHE_DIR at base/r<rang> -- for every rank."""
    _clean_env(monkeypatch)
    for rank in (0, 1, 2, 3):
        monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton")
        log = LogCap()
        verdict = tc.arm_per_rank_triton_cache(rank, log=log)
        assert verdict == "set"
        assert os.environ["TRITON_CACHE_DIR"] == os.path.join("/share/triton", f"r{rank}")
        monkeypatch.delenv("TRITON_CACHE_DIR")


def test_on_line_in_log(monkeypatch):
    """ON logs exactly one FORMHP-TRITON-CACHE line naming the per-rank dir."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton")
    log = LogCap()
    tc.arm_per_rank_triton_cache(2, log=log)
    ons = [line for level, line in log.lines if line.startswith("FORMHP-TRITON-CACHE on:")]
    assert ons == ["FORMHP-TRITON-CACHE on: per-rank dir=%s" % os.path.join("/share/triton", "r2")]


def test_switch_off_keeps_dir(monkeypatch):
    """FLLIPER_TRITON_CACHE_PER_RANK=0 leaves the shared dir unchanged."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton")
    monkeypatch.setenv(tc.ENV_SWITCH, "0")
    log = LogCap()
    verdict = tc.arm_per_rank_triton_cache(1, log=log)
    assert verdict == "off"
    assert os.environ["TRITON_CACHE_DIR"] == "/share/triton"


def test_double_set_does_not_stack(monkeypatch):
    """A second arm keeps base/r0 -- it never appends a second suffix."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton")
    log = LogCap()
    assert tc.arm_per_rank_triton_cache(0, log=log) == "set"
    assert tc.arm_per_rank_triton_cache(0, log=log) == "already"
    assert os.environ["TRITON_CACHE_DIR"] == os.path.join("/share/triton", "r0")


def test_inherited_rank_tail_is_kept(monkeypatch):
    """A base that already ends on a rank suffix (inherited dir) is not re-suffixed."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton/r0")
    log = LogCap()
    assert tc.arm_per_rank_triton_cache(0, log=log) == "already"
    assert os.environ["TRITON_CACHE_DIR"] == "/share/triton/r0"


def test_unset_stays_unset(monkeypatch):
    """Without TRITON_CACHE_DIR nothing is invented; Triton's own default applies."""
    _clean_env(monkeypatch)
    log = LogCap()
    assert tc.arm_per_rank_triton_cache(0, log=log) == "unset"
    assert "TRITON_CACHE_DIR" not in os.environ


def test_trailing_slash_joins_once(monkeypatch):
    """base/' joins cleanly: one separator, no '//r1'."""
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton/")
    log = LogCap()
    assert tc.arm_per_rank_triton_cache(1, log=log) == "set"
    assert os.environ["TRITON_CACHE_DIR"] == "/share/triton/r1"


def test_wired_into_run_scheduler_process():
    """The arm runs inside run_scheduler_process BEFORE configure_scheduler_process
    (that is where the rank starts importing and first touching Triton)."""
    src = inspect.getsource(tc)
    assert "def arm_per_rank_triton_cache" in src
    sched = os.path.join(os.path.dirname(os.path.abspath(tc.__file__)), "managers", "scheduler.py")
    with open(sched, encoding="utf-8") as fh:
        text = fh.read()
    entry = text.index("def run_scheduler_process(")
    body = text[entry:]
    arm = body.index("arm_per_rank_triton_cache(tp_rank, log=logger)")
    cfg = body.index("configure_scheduler_process(")
    plugins = body.index("load_plugins()")
    assert arm < cfg and arm < plugins


# formhp-tritoncache-log-1108: 230v7l boot 08.11. -- r0..r2 were created, but no FORMHP-TRITON-CACHE line: the arm runs
# before configure_scheduler_process, where an INFO line goes nowhere. report_armed() re-emits it after the logger stands.

def test_report_armed_reemits_the_on_line(monkeypatch):
    _clean_env(monkeypatch)
    monkeypatch.setenv("TRITON_CACHE_DIR", "/share/triton")
    tc.arm_per_rank_triton_cache(1, log=LogCap())          # the early arm: its log goes nowhere in production
    late = LogCap()
    assert tc.report_armed(late) == 1
    assert late.lines == [("info", "FORMHP-TRITON-CACHE on: per-rank dir=%s" % os.path.join("/share/triton", "r1"))]


def test_report_armed_names_unset_and_off(monkeypatch):
    _clean_env(monkeypatch)
    tc.arm_per_rank_triton_cache(0, log=LogCap())
    late = LogCap()
    assert tc.report_armed(late) == 1 and late.lines[0][1].startswith("FORMHP-TRITON-CACHE unset")
    _clean_env(monkeypatch)
    monkeypatch.setenv(tc.ENV_SWITCH, "0")
    tc.arm_per_rank_triton_cache(0, log=LogCap())
    late = LogCap()
    tc.report_armed(late)
    assert [l for _, l in late.lines] and late.lines[0][1].startswith("FORMHP-TRITON-CACHE off")


def test_report_armed_is_wired_after_configure_scheduler_process():
    sched = os.path.join(os.path.dirname(os.path.abspath(tc.__file__)), "managers", "scheduler.py")
    with open(sched, encoding="utf-8") as fh:
        body = fh.read()
    body = body[body.index("def run_scheduler_process("):]
    arm = body.index("arm_per_rank_triton_cache(tp_rank, log=logger)")
    cfg = body.index("configure_scheduler_process(")
    rep = body.index("report_armed(logger)")
    assert arm < cfg < rep
