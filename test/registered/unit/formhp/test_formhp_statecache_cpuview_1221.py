# SPDX-License-Identifier: Apache-2.0
"""line l3 (G2): the state cache's host ids get a CPU view -- ``cuMemSetAccess`` with a second entry for the host (``VmmDriver.
set_access_host``), 0 bytes, AFTER the device view; ``cpu_view_ok`` answers per id: host runs only (never a VRAM byte), a zone pair only while
it is mapped with the view. The disk tier (formhp_l3d) copies an anchor's state between the NVMe and its host id through it; the ORDER of
that copy (after the turn's event, under the tree's lock) is test_formhp_l3d_1221's G2 test. No GPU: the CUDA driver is a fake."""

from __future__ import annotations

import pytest
import torch

from flliper.srt import formhp_statecache as S
from test_formhp_statecache_1029 import FakeDriver

KIB = 1 << 10
G = 32 * KIB
SHAPE = (3, 64, 64)    # fp32: 48 KiB per slot and layer


class ViewDriver(FakeDriver):
    def __init__(self, refuse=False, **kw):
        super().__init__(**kw)
        self.refuse = refuse

    def set_access_host(self, ptr, size, dev, numa):
        if self.refuse:
            raise S.StateCacheError("cuMemSetAccess refused the host entry (fake)")
        self.calls.append(("access_host", ptr - int(self.buf.data_ptr()), size, dev, numa))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV_ANCHOR_ELASTIC, S.ENV_ANCHOR_GROUP, S.ENV_ANCHOR_BOOT, S.ENV_ANCHOR_HEADROOM, S.ENV_CPU_VIEW):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_L3D", raising=False)
    monkeypatch.setattr(S, "konto_host", lambda post, n, why: None)
    S._STATE.clear()
    S._DECLARED.clear()
    yield
    S._STATE.clear()
    S._DECLARED.clear()


def _born(drv, slots=24, hot=7, layers=2, **kw):
    return S.born_temporal(layers, slots, SHAPE, torch.float32, "cuda:0", hot, driver=drv, as_tensor=drv.as_tensor, planned_granule=G,
                           anchor=False, **kw)


def test_the_host_runs_get_the_cpu_view_after_the_device_view():
    drv = ViewDriver(gran=G)
    _born(drv)
    host = [c for c in drv.calls if c[0] == "access_host"]
    runs = [r for r in S._STATE["runs"] if not r.device]
    assert [(c[1], c[2]) for c in host] == [(r.offset, r.length) for r in runs]
    last_dev = max(i for i, c in enumerate(drv.calls) if c[0] == "access")
    assert all(i > last_dev for i, c in enumerate(drv.calls) if c[0] == "access_host")
    assert S._STATE["cpu_view"] is True
    assert [S.cpu_view_ok(i) for i in range(24)] == [False] * 8 + [True] * 16      # ids 0..7 VRAM (hot 7), 8..23 host RAM
    assert not S.cpu_view_ok(24) and not S.cpu_view_ok(-1)


def test_the_switch_off_keeps_the_device_view_only(monkeypatch):
    monkeypatch.setenv(S.ENV_CPU_VIEW, "0")
    drv = ViewDriver(gran=G)
    _born(drv)
    assert not [c for c in drv.calls if c[0] == "access_host"]
    assert not S._STATE["cpu_view"] and not any(S.cpu_view_ok(i) for i in range(24))


def test_the_disk_tier_off_asks_for_no_view(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_L3D", "0")
    drv = ViewDriver(gran=G)
    _born(drv)
    assert not [c for c in drv.calls if c[0] == "access_host"] and not S._STATE["cpu_view"]


def test_a_refused_view_leaves_the_device_view_and_says_no():
    drv = ViewDriver(gran=G, refuse=True)
    _born(drv)
    assert [c for c in drv.calls if c[0] == "access"]
    assert not S._STATE["cpu_view"] and not S.cpu_view_ok(20)


def test_a_zone_pair_has_the_view_only_while_it_is_mapped():
    drv = ViewDriver(gran=G)
    _born(drv, slots=40, hot=9, zone_floor=3, track_ids=12, zone_mapped=False)
    zn = S._STATE["zone"]["zones"]["track"]
    first, n, pairs = zn["first"], zn["ids"], len(zn["pairs"])
    width = n // pairs
    assert not any(S.cpu_view_ok(i) for i in range(first, first + n))           # born unmapped: no page, no view
    assert S.cpu_view_ok(first + n)                                             # a plain host id above the zone
    before = len([c for c in drv.calls if c[0] == "access_host"])
    S.zone_map("track", 0, driver=drv)
    host = [c for c in drv.calls if c[0] == "access_host"][before:]
    assert [(c[1], c[2]) for c in host] == list(zn["pairs"][0])
    assert all(S.cpu_view_ok(i) for i in range(first, first + width)) and not S.cpu_view_ok(first + width)
    S.zone_unmap("track", 0, driver=drv)
    assert not any(S.cpu_view_ok(i) for i in range(first, first + width))
    # the hot zone is VRAM: never a CPU view, mapped or not
    hz = S._STATE["zone"]["zones"]["hot"]
    assert not any(S.cpu_view_ok(i) for i in range(hz["first"], hz["first"] + hz["ids"]))


def test_mutant_a_view_check_without_the_vram_boundary_is_caught(monkeypatch):
    """The ids of the hot range are VRAM: a check that answered by the switch alone would let the CPU dereference VRAM (a segfault of the
    server process). The real check refuses every id with a VRAM byte."""
    drv = ViewDriver(gran=G)
    _born(drv)
    assert not S.cpu_view_ok(7) and not S.cpu_view_ok(0)
    monkeypatch.setattr(S, "cpu_view_ok", lambda sid: bool(S._STATE.get("cpu_view")))       # the mutant
    assert S.cpu_view_ok(7)                                                              # ... says yes for a VRAM id
