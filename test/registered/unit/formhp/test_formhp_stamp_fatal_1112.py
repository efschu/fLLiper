# SPDX-License-Identifier: Apache-2.0
"""formhp-round-stamp-1111 A3 re-check (review): FormhpStampRefused is FATAL past the cascade -- _disable raises it past itself (CRITICAL, like the torn COMMIT) and
scheduler_idle_tick lets it through. The ranks diverge (some applied the stamped record, some did not): a WARNING and a disabled cascade would keep serving."""

from __future__ import annotations

import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.layers.moe import formhp_control as ctl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

from test_formhp_k4_flipguard_1102 import _disable_ready, _part_driver, fake, part_cells  # noqa: E402,F401

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _clean_driver(fake):
    d, job, tables, cells, slot_bytes, row_bytes = _part_driver(fake, preflight=None)
    _disable_ready(d)
    d._commit_dirty = False                                            # nothing written in place: not the torn path, the stamp class alone
    d._prerow = None
    d._in_commit = False
    return d


def test_disable_raises_the_stamp_refusal_past_itself(fake, part_cells, caplog):
    d = _clean_driver(fake)
    with caplog.at_level("CRITICAL"):
        with pytest.raises(ctl.FormhpStampRefused):
            d._disable(ctl.FormhpStampRefused("stamped COMMIT 3 refused by peer 1"))
    assert d.disabled and "FormhpStampRefused" in d.disabled          # the cascade is off AND the error reached the caller
    assert any("STAMP-REFUSED" in r.getMessage() for r in caplog.records)


def test_a_plain_control_error_is_still_only_disabled(fake, part_cells):
    d = _clean_driver(fake)
    d._disable(ctl.FormhpControlError("an ordinary refusal"))          # no raise: the old handling
    assert d.disabled and "ordinary refusal" in d.disabled


def test_the_idle_hook_lets_the_stamp_refusal_through(monkeypatch):
    class _D:
        def idle_tick(self, running=False):
            raise ctl.FormhpStampRefused("stamped COMMIT 3 refused by peer 1")

    monkeypatch.setattr(sc, "_INSTALLED", _D())
    with pytest.raises(ctl.FormhpStampRefused):
        sc.scheduler_idle_tick(SimpleNamespace(running_batch=None))


def test_the_idle_path_end_to_end_raises_the_stamp_refusal(fake, part_cells, monkeypatch):
    d = _clean_driver(fake)
    d.executor.tuner = None
    d.settings = SimpleNamespace(seed_round_s=0.0)
    d._last_round_t = 0.0
    d.host = SimpleNamespace(next_layer=0)
    d.idle_ticks = d.ticks = 0
    d._tick_ev = threading.Event()
    d.device = "cpu"
    d.backlog, d._last_took = 0, 0

    def _boom():
        raise ctl.FormhpStampRefused("stamped COMMIT 3 refused by peer 1")

    d._advance = _boom
    monkeypatch.setattr(sc, "_INSTALLED", d)
    with pytest.raises(ctl.FormhpStampRefused):
        sc.scheduler_idle_tick(SimpleNamespace(running_batch=None))
    assert d.disabled
