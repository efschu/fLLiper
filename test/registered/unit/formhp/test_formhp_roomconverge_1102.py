# SPDX-License-Identifier: Apache-2.0
"""formhp-roomconverge-1102: a chunk-room lend priced against the card BEFORE it is topped up against the card as it is now
until the re-decided width reaches what the lend was for.

230z3 restart (boot_..._1102_091943 line ~2279): "give 1519 MiB for a 512-row chunk (fits 64, remaining 490)" ->
the re-decide gave 192 rows (need 520, avail 1552): every pass of an agent turn ran narrow (56 tok/s)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Fit:
    """A fit whose width follows the bytes lent so far (the decide's own price: 0.5 MiB/row + 424 MiB fixed, plan line 1024)."""

    def __init__(self, avail0_mib, cap=16384, grow_ok=True):
        self.avail = avail0_mib
        self.cap = cap
        self.last_room_grow = True
        self.room_calls = 0
        self.grow_ok = grow_ok

    def width(self):
        afford = self.avail - 1024
        rows = int(max(0, afford - 424) / 0.5)
        return max(64, (rows // 64) * 64)

    def room(self, width, rem, **kw):
        self.room_calls += 1
        if not self.grow_ok:
            self.last_room_grow = False
            return
        need = 0.5 * min(rem, self.cap) + 424 + 1024
        lack = max(0.0, need - self.avail)
        self.last_room_grow = lack > 0
        self.avail += lack

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        return self.width()


class _Sched:
    forward_ct = 7
    running_batch = None


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_CONVERGE_STEPS", raising=False)
    monkeypatch.setattr(H, "live_decode", lambda s: True)
    monkeypatch.setattr(H, "_after_room", lambda s, f: None)


def test_repro_230z3_the_width_reaches_the_rest_after_the_top_up():
    fit = _Fit(avail0_mib=1552)  # after the first lend: 192 rows
    assert fit.width() == 192
    w = H._room_converge(_Sched(), fit, 192, 490, False, 0, 490, False)
    assert w >= 448 and fit.room_calls >= 1  # page-rounded rest reached


def test_no_more_top_up_once_the_width_is_reached():
    fit = _Fit(avail0_mib=5000)
    w = H._room_converge(_Sched(), fit, fit.width(), 490, False, 0, 490, False)
    assert fit.room_calls == 0 and w == fit.width()


def test_a_refused_top_up_stops_the_loop():
    fit = _Fit(avail0_mib=1552, grow_ok=False)
    w = H._room_converge(_Sched(), fit, 192, 490, False, 0, 490, False)
    assert w == 192 and fit.room_calls == 1


def test_notaus_zero_steps_keeps_the_old_single_lend(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_CONVERGE_STEPS", "0")
    fit = _Fit(avail0_mib=1552)
    assert H._room_converge(_Sched(), fit, 192, 490, False, 0, 490, False) == 192 and fit.room_calls == 0
