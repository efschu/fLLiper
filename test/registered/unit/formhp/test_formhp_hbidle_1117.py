# SPDX-License-Identifier: Apache-2.0
"""formhp-hbidle-1117: an OPEN hand-back of the KV elastic (the prefill room's return) keeps the scheduler loop out of the idle quiet state.

P2B4 5d8808cb70: ``ROOM-HANDBACK ms=92773 first_issue_ms=92368 why=prefill-done`` -- the return waited in an idle gap for the next request, its first
50 decode rounds then ran with 17449 cold lookups. Pinned: an open ``_handback`` -> ``round_tick_pending`` names ``kv_handback``; none -> None; the switch off -> None
(MUTANT: the check dropped -> the open case returns None -> red)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402


@pytest.fixture
def world(monkeypatch):
    from flliper.srt import formhp_alloc_sentinel as asn
    from flliper.srt import formhp_hostkv as hkv
    from flliper.srt import formhp_seats as seats
    from flliper.srt.layers.moe import formhp_nan_purge as nanp

    sched = SimpleNamespace(_formhp_kvelastic_broken=None, _formhp_mem_sched=SimpleNamespace(pending=None))
    ex = SimpleNamespace()
    kvm = SimpleNamespace(installed=lambda: ex)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", kvm)
    monkeypatch.setattr(seats, "pending", lambda: False)
    monkeypatch.setattr(nanp, "pending", lambda: False)
    monkeypatch.setattr(asn, "pending", lambda s: False)
    monkeypatch.setattr(hkv, "event_due", lambda s=None: False)
    sc_mod = sys.modules.get("flliper.srt.formhp_statecache")
    if sc_mod is not None:
        monkeypatch.setattr(sc_mod, "_STATE", {}, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_IDLE_HOLD", raising=False)
    return sched, ex


def test_an_open_handback_holds_the_quiet_state_out(world):
    sched, ex = world
    assert hooks.round_tick_pending(sched) is None
    ex.__dict__["_handback"] = {"why": "prefill-done"}
    assert hooks.round_tick_pending(sched) == "kv_handback"


def test_a_closed_handback_lets_the_loop_be_quiet(world):
    sched, ex = world
    ex.__dict__["_handback"] = None
    assert hooks.round_tick_pending(sched) is None


def test_switch_off_is_the_old_quiet(world, monkeypatch):
    sched, ex = world
    ex.__dict__["_handback"] = {"why": "prefill-done"}
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_IDLE_HOLD", "0")
    assert hooks.round_tick_pending(sched) is None


def test_the_older_sources_keep_their_order(world):
    sched, ex = world
    ex.__dict__["_handback"] = {"why": "prefill-done"}
    ex.__dict__["_fill_job"] = {"x": 1}
    assert hooks.round_tick_pending(sched) == "kv_fill"
