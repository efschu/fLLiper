# SPDX-License-Identifier: Apache-2.0
"""§100 (Fix 2): torch's expandable_segments switched on AFTER the boot's allocations, with a boot self-test; named off on a failed probe; off
around every later saver region; the census counts the free pages of expandable segments as returnable.

Pinned (CPU only, plain pytest, never -n, injected setter / probes / torch): all probes ok -> on, ON line with the probes, FEATURE-EFFECT 1; a failing probe -> the setting goes back
to False at once, the OFF line names probe and reason, later probes do not run; switch 0 / no CUDA / a second call -> nothing; ``suspended`` toggles once for nested use, restores,
is a no-op while off, goes off named when the restore fails; the saver adapter's wrapper suspends only while active; the ledger's split read carries the virtual-extent note and
only a real device ledger (not the unit fake) activates it; the census: free bytes of an expandable segment with a live block are ``whole`` (returnable), a fixed one stays ``split``.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_expandable as FX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    FX.reset_for_tests()
    monkeypatch.delenv(FX.ENV, raising=False)
    yield
    FX.reset_for_tests()


def _torch(cuda=True):
    return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda, current_device=lambda: 0), device=lambda *a: "dev")


def _ok(name, log):
    def fn(t, d):
        log.append(name)
        return None
    return name, fn


def test_all_probes_ok_switches_on_and_names_the_probes(caplog):
    sets, ran = [], []
    probes = [_ok("takes_effect", ran), _ok("graph_private_pool", ran), ("saver_region", lambda t, d: "not tested: hook not preloaded")]
    with caplog.at_level(logging.INFO):
        assert FX.activate_after_boot("dev", set_fn=sets.append, probes=probes, torch_mod=_torch()) is True
    assert sets == [True] and ran == ["takes_effect", "graph_private_pool"] and FX.active()
    on = [m for m in caplog.messages if m.startswith(FX.MARK + " ON")]
    assert len(on) == 1 and "takes_effect=ok" in on[0] and "saver_region=not tested" in on[0]
    from flliper.srt import feature_effect as fe

    assert fe._FEATURES["expandable"].samples["metric"][-1] == 1.0


def test_a_failing_probe_switches_back_off_named_and_stops(caplog):
    sets, ran = [], []

    def bad(t, d):
        raise RuntimeError("capture invalidated")

    probes = [_ok("takes_effect", ran), ("graph_private_pool", bad), _ok("ipc", ran)]
    with caplog.at_level(logging.WARNING):
        assert FX.activate_after_boot("dev", set_fn=sets.append, probes=probes, torch_mod=_torch()) is False
    assert sets == [True, False] and not FX.active() and ran == ["takes_effect"]       # back off at once, the ipc probe never ran
    msg = [m for m in caplog.messages if "OFF probe=graph_private_pool" in m]
    assert msg and "capture invalidated" in msg[0] and "graph_private_pool" in FX.STATE["off_reason"]
    assert FX.STATE["probes"]["graph_private_pool"] == "FAIL"


def test_switch_off_no_cuda_and_once(monkeypatch):
    sets = []
    monkeypatch.setenv(FX.ENV, "0")
    assert FX.activate_after_boot("dev", set_fn=sets.append, probes=[], torch_mod=_torch()) is False and sets == []
    FX.reset_for_tests()
    monkeypatch.delenv(FX.ENV)
    assert FX.activate_after_boot("dev", set_fn=sets.append, probes=[], torch_mod=_torch(cuda=False)) is False and sets == [] and FX.STATE["off_reason"] == "no cuda"
    FX.reset_for_tests()
    assert FX.activate_after_boot("dev", set_fn=sets.append, probes=[], torch_mod=_torch()) is True
    assert FX.activate_after_boot("dev", set_fn=sets.append, probes=[], torch_mod=_torch()) is True and sets == [True]


def test_suspended_toggles_once_restores_and_is_a_noop_while_off():
    sets = []
    with FX.suspended(sets.append):
        pass
    assert sets == []                                             # not active: nothing
    FX.STATE["active"] = True
    with FX.suspended(sets.append):
        with FX.suspended(sets.append):
            assert sets == [False]                                # nested: one switch off
    assert sets == [False, True] and FX.active()


def test_a_failed_restore_goes_off_named(caplog):
    FX.STATE["active"] = True

    def sf(on):
        if on:
            raise RuntimeError("cannot re-enable")

    with caplog.at_level(logging.WARNING):
        with FX.suspended(sf):
            pass
    assert not FX.active() and "re-enable after a saver region failed" in FX.STATE["off_reason"]
    assert any("OFF" in m for m in caplog.messages)


def test_the_saver_adapter_wrapper_suspends_only_while_active(monkeypatch):
    import contextlib

    from flliper.srt.utils import torch_memory_saver_adapter as A

    calls = []
    monkeypatch.setattr(FX, "_set", lambda on: calls.append(on))

    @contextlib.contextmanager
    def region():
        calls.append("enter")
        yield "v"
        calls.append("exit")

    with A._expandable_off(region()) as v:
        assert v == "v"
    assert calls == ["enter", "exit"]                             # off: untouched
    FX.STATE["active"] = True
    calls.clear()
    with A._expandable_off(region()) as v:
        pass
    assert calls == [False, "enter", "exit", True]


def test_the_ledger_split_carries_the_note_and_only_a_device_ledger_activates(monkeypatch):
    import test_formhp_vramledger_1029 as T
    from test_formhp_vramledger_1029 import Clock, FakeMem, _booking
    from flliper.srt import formhp_vram_ledger as vl

    seen = []
    monkeypatch.setattr(FX, "activate_after_boot", lambda *a, **k: seen.append(1))
    mem = FakeMem(total_mib=32111, free_mib=1200, alloc_mib=1000, reserved_mib=2000)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(rem=1408, reserve=0), key="k", boot="t1", mem=mem, clock=Clock())
    led.selftest("serve")
    assert seen == []                                              # the unit fake memory is no device: no activation
    s = led._sample()
    assert "NOTE expandable_segments" not in led._split(s, None)
    FX.STATE["active"] = True
    assert "NOTE expandable_segments on" in led._split(s, None)


def test_the_census_counts_expandable_free_pages_as_returnable():
    from flliper.srt import formhp_pool_census as pc

    MiB = 1 << 20
    segs = [
        {"segment_pool_id": (0, 0), "total_size": 100 * MiB, "allocated_size": 10 * MiB, "active_size": 10 * MiB, "is_expandable": True, "stream": 0, "blocks": []},
        {"segment_pool_id": (0, 0), "total_size": 100 * MiB, "allocated_size": 10 * MiB, "active_size": 10 * MiB, "is_expandable": False, "stream": 0, "blocks": []},
    ]
    r = pc.pool_rows(segs)[0]
    assert r["whole"] == 90 * MiB and r["split"] == 90 * MiB and r["expandable_free"] == 90 * MiB
