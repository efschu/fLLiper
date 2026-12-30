# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112 B2-2: the H2D of the device attach (S90b / S109R) is issued on the load stream; the request is held (the flow stays open) and the commit follows at a later drain once the event says the copy
has finished -- the scheduler thread never waits for the copy. Rides the S109R fixture (the real UnifiedRadixCache over stub nodes, a device-KV node whose anchor is only in the store); the CUDA stream and event are fakes
(the test box has no card): ``_Ev.query()`` is the knob."""
from __future__ import annotations

import contextlib
import logging
import threading
import time
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.environ import envs
from flliper.srt.mem_cache import anchor_async_read as aar
from flliper.srt.mem_cache.hicache_storage import PoolName
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.pdflip import host_only_spill as HOS

import test_nf_rc29_s109c_anchor_reread_s109r_1021 as S109R

MAMBA = ComponentType.MAMBA


class _Ev:
    def __init__(self):
        self.done, self.synced = False, 0

    def record(self, *a, **k):
        pass

    def query(self):
        return self.done

    def synchronize(self):
        self.synced += 1
        self.done = True


class _FakeStream:
    def wait_stream(self, other):
        pass


@pytest.fixture
def fake_cuda(monkeypatch):
    evs = []

    def _mk():
        e = _Ev()
        evs.append(e)
        return e

    monkeypatch.setattr(torch.cuda, "Event", _mk)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: "cur-stream")
    from flliper.srt.mem_cache.pool_host import arena_pool as _ap

    monkeypatch.setattr(_ap, "load_index_async", lambda: True)
    monkeypatch.setattr(aar, "_HUNG", [False])
    monkeypatch.setattr(aar, "STATS", {"submitted": 0, "ok": 0, "miss": 0, "abandoned": 0, "ms_sum": 0.0, "ms_max": 0.0})
    return evs


def _armed(monkeypatch, *, async_attach=True):
    t, n1, be, hp, dev = S109R._world(monkeypatch)
    monkeypatch.setattr(HOS, "form_a_host", lambda cache: True)
    t.ongoing_prefetch = {}
    t.__dict__["_aor_async_armed"] = True
    t._pdflip_mamba_pool = lambda: type("P", (), {"anchor_held": lambda s, h: True})()
    t.cache_controller.load_stream = _FakeStream()
    t.cache_controller._load_fence_streams = lambda: ()
    monkeypatch.setattr(UnifiedRadixCache, "_aor_attach_async_ok", staticmethod(lambda self, cc, site: async_attach))
    return t, n1, be, hp, dev


def _pass(t, req):
    t.pdflip_aor_begin_pass()
    got = t.pdflip_aor_prestart(req)
    return got, (t.check_prefetch_progress(req.rid) is False)


def _drain_until_issued(t, req, evs, timeout=5.0):
    """Passes until the blob read landed and the attach was issued (the read thread runs meanwhile)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        got, held = _pass(t, req)
        if evs:
            return got, held
        time.sleep(0.01)
    raise AssertionError("the attach was never issued")


def test_the_copy_is_issued_on_the_load_stream_the_request_is_held_and_the_commit_follows_on_the_event(monkeypatch, fake_cuda, caplog):
    t, n1, be, hp, dev = _armed(monkeypatch)
    req = S109R._req()
    sync_calls = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(synchronize=lambda: sync_calls.append(1)))
    with caplog.at_level(logging.INFO), envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        assert t.pdflip_anchor_only_read(req) == 0
        got, held = _drain_until_issued(t, req, fake_cuda)
        assert (got, held) == (0, True), "issued, the copy has not finished: held by the flow, nothing attached"
        assert hp.loads == [0, 1] and n1.component_data[MAMBA].value is None
        assert sync_calls == [], "the scheduler thread did not wait for the copy (no current_stream().synchronize())"
        assert _pass(t, req) == (0, True) and n1.component_data[MAMBA].value is None, "event not done: still held"
        fake_cuda[0].done = True
        got, held = _pass(t, req)
    assert got == S109R.S90B.D_TOLD and held is False
    assert int(n1.component_data[MAMBA].value[0]) == 7 and hp.freed == [5], "committed: the device value, the read row given back"
    assert "_aor_flow" not in req.__dict__ and "_aor_attach" not in req.__dict__ and not t.__dict__.get("_aor_attach_all")
    assert any("ANCHOR-ATTACH-ASYNC" in m and "issue_ms=" in m and "commit_ms=" in m for m in caplog.messages), caplog.messages
    assert aar.STATS["attach_n"] == 1


def test_a_request_that_leaves_while_the_copy_is_in_flight_gives_slot_and_row_back_only_after_the_event(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch)
    req = S109R._req()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        _drain_until_issued(t, req, fake_cuda)
    alloc = t.req_to_token_pool.mamba_allocator
    assert t.pdflip_aor_reap(set()) == 0 and alloc.freed == [] and hp.freed == [], "in flight: the copy reads the row and writes the slot -- nothing given back"
    fake_cuda[0].done = True
    assert t.pdflip_aor_reap(set()) == 1
    assert alloc.freed == [7] and hp.freed == [5], "finished: slot and row back, once"
    assert t.pdflip_aor_reap(set()) == 0 and alloc.freed == [7] and hp.freed == [5]
    assert "_aor_attach" not in req.__dict__ and n1.component_data[MAMBA].value is None


def test_a_node_that_lost_its_kv_meanwhile_is_not_committed_slot_and_row_come_back(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch)
    req = S109R._req()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        _drain_until_issued(t, req, fake_cuda)
    pa = req.__dict__["_aor_attach"]
    n1.component_data[ComponentType.FULL].value = None          # the KV left the device while the copy ran
    fake_cuda[0].done = True
    notes = []
    got = UnifiedRadixCache._aor_attach_commit(t, req, pa, lambda r, told, how, g=0: notes.append(how) or g)
    assert got == 0 and notes == ["node_changed"] and n1.component_data[MAMBA].value is None
    assert t.req_to_token_pool.mamba_allocator.freed == [7] and hp.freed == [5]
    assert "_aor_attach" not in req.__dict__ and not t.__dict__.get("_aor_attach_all")


def test_a_flow_that_ends_without_reaching_the_attach_abandons_it_and_the_reap_gives_it_back(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch)
    req = S109R._req()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        _drain_until_issued(t, req, fake_cuda)
        n1.component_data[ComponentType.FULL].value = None      # the flow can no longer find the node: it ends
        fake_cuda[0].done = True
        got, held = _pass(t, req)
    assert got == 0 and held is False and "_aor_flow" not in req.__dict__ and "_aor_attach" not in req.__dict__
    assert t.pdflip_aor_reap({req.rid}) == 1, "the abandoned attach is given back by the reap (the copy had finished), not leaked"
    assert t.req_to_token_pool.mamba_allocator.freed == [7] and hp.freed == [5]


def test_a_tree_reset_waits_out_a_pending_attach_and_gives_it_back(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch)
    req = S109R._req()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        _drain_until_issued(t, req, fake_cuda)
    UnifiedRadixCache._aor_attach_flush(t)
    assert fake_cuda[0].synced == 1 and t.req_to_token_pool.mamba_allocator.freed == [7] and hp.freed == [5]
    assert not t.__dict__.get("_aor_attach_all") and "_aor_attach" not in req.__dict__


def test_where_the_async_gates_do_not_hold_the_copy_stays_synchronous(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch, async_attach=False)
    req = S109R._req()
    synced = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(synchronize=lambda: synced.append(1)))
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        for _ in range(300):
            got, held = _pass(t, req)
            if got or "_aor_flow" not in req.__dict__:
                break
            time.sleep(0.01)
    assert got == S109R.S90B.D_TOLD and synced == [1], "the old synchronous copy, waited out on the current stream"
    assert fake_cuda == [] and int(n1.component_data[MAMBA].value[0]) == 7


def test_the_switch_and_the_gates_of_the_attach(monkeypatch):
    assert aar.attach_async({}) is True
    assert aar.attach_async({"FLLIPER_PDFLIP_ANCHOR_ATTACH_ASYNC": "0"}) is False
    assert aar.attach_async({"FLLIPER_PDFLIP_ANCHOR_READ_ASYNC": "0"}) is False
    t = object.__new__(UnifiedRadixCache)
    cc = types.SimpleNamespace(load_stream=object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    from flliper.srt.mem_cache.pool_host import arena_pool as _ap

    monkeypatch.setattr(_ap, "load_index_async", lambda: True)
    t.__dict__["_aor_async_armed"] = True
    assert UnifiedRadixCache._aor_attach_async_ok(t, cc, "match") is True
    assert UnifiedRadixCache._aor_attach_async_ok(t, cc, "follower_told") is False          # not a match-time site
    t.tp_world_size = 2
    assert UnifiedRadixCache._aor_attach_async_ok(t, cc, "match") is False
    t.tp_world_size, t.pp_size = 1, 2
    assert UnifiedRadixCache._aor_attach_async_ok(t, cc, "match") is False
    t.pp_size = 1
    assert UnifiedRadixCache._aor_attach_async_ok(t, types.SimpleNamespace(), "match") is False   # no load stream


def test_review_c1_the_load_stream_is_fenced_behind_the_current_and_the_forward_streams_before_the_copy(monkeypatch, fake_cuda):
    t, n1, be, hp, dev = _armed(monkeypatch)
    log = []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            log.append(("fence", self.name, other))

    cur, fwd = "scheduler-stream", "forward-stream"
    t.cache_controller.load_stream = _Stream("load")
    t.cache_controller._load_fence_streams = lambda: (fwd,)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cur)
    orig = hp.load_to_device_per_layer
    hp.load_to_device_per_layer = lambda *a, **k: (log.append(("copy",)), orig(*a, **k))[1]
    req = S109R._req()
    with envs.FLLIPER_PDFLIP_ANCHOR_ONLY_READ.override(True):
        t.pdflip_anchor_only_read(req)
        _drain_until_issued(t, req, fake_cuda)
    assert log[:3] == [("fence", "load", cur), ("fence", "load", fwd), ("copy",)], "both fences stand BEFORE the first copy, no host wait"
    assert log.count(("copy",)) == 2


def test_review_c2_without_the_async_index_switch_the_attach_stays_synchronous_and_says_so(monkeypatch, caplog):
    from flliper.srt.mem_cache.pool_host import arena_pool as _ap

    t = object.__new__(UnifiedRadixCache)
    t.__dict__["_aor_async_armed"] = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_ap, "load_index_async", lambda: False)
    monkeypatch.setattr(UnifiedRadixCache, "_aor_attach_idx_said", False, raising=False)
    with caplog.at_level(logging.INFO):
        assert UnifiedRadixCache._aor_attach_async_ok(t, types.SimpleNamespace(load_stream=object()), "match") is False
    assert any("ANCHOR-ATTACH-ASYNC off" in m and "LOAD_ASYNC_INDEX" in m for m in caplog.messages)
