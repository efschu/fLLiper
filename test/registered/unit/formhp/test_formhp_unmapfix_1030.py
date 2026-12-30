"""formhp-unmapfix-1030: no 5090 expert row loses its pages while the device map can still point at it -- closed at every door.

formb207 (ff3dbd98b), gpucore.935 (cuda-gdb): the Marlin MoE decode faulted again (Device Unknown Exception,
errorpc = LDGSTS from global), 25 blocks reading row 113 of a w13 arena (B=0x3_d600_0000) -- below the lend bound 121 of the
grow two seconds before. The UNMAP-GUARD inside ``_grow`` said nothing (device == mirror, mirror under the bound at the unmap),
and the FORMHP-DEADLINE-DUMP said nothing (the peers raised from ``formhp_peer_graph._verdict``, a site the exchange-level hook
never saw). Pinned here, no CUDA:

  * ``FormhpPeerDeadline`` itself dumps the silent counterpart through the process-wide resolver -> every raise site
    (mutant: hook out of ``__init__`` -> red);
  * MAP-BOUND: ``apply_cells`` refuses a record that points a host-tier expert at an arena row without pages, before any map
    byte is written (mutant: check out of ``apply_cells`` -> red);
  * ``ArenaRows.set_rows`` fences and checks the device map before it takes rows, whoever calls it (mutant: hook call out of
    ``set_rows`` -> red);
  * ``mapped_rows`` = the rows with pages now; Notaus switches.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_control as fc
from flliper.srt.layers.moe import formhp_deadline_dump as dd
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt import formhp_kv_elastic as ke

_spec = importlib.util.spec_from_file_location(
    "kv_elastic_1026_helpers_unmapfix", os.path.join(os.path.dirname(__file__), "test_formhp_kv_elastic_1026.py"))
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
H, C = ke.TIER_HOST, ke.TIER_CPU


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for n in ("FLLIPER_FORMHP_MAP_BOUND", "FLLIPER_FORMHP_KV_UNMAP_GUARD", "FLLIPER_FORMHP_DEADLINE_DUMP"):
        monkeypatch.delenv(n, raising=False)
    yield
    dd.set_default_pid_of(None)


# -- deadline dump at every raise site --------------------------------------------------------------------------------
def test_every_peer_deadline_dumps_through_the_default_resolver(monkeypatch):
    seen = []
    monkeypatch.setattr(dd, "dump_counterparty",
                        lambda c, kind, exp, w, *, pid_of, **kw: seen.append((c, kind, exp, w, pid_of(c))) or ["gpu_core"])
    dd.set_default_pid_of(lambda r: 935)
    # the formb207 site: formhp_peer_graph._verdict builds the exception directly
    exc = fx.FormhpPeerDeadline(0, "arrival", "request of seq 221285 (layer 5 of round 4610) on slot 0 in the device window",
                                10.000002)
    assert seen == [(0, "arrival", "request of seq 221285 (layer 5 of round 4610) on slot 0 in the device window", 10.000002,
                     935)]
    assert exc.counterparty == 0


def test_no_resolver_no_dump_and_never_raises(monkeypatch):
    seen = []
    monkeypatch.setattr(dd, "dump_counterparty", lambda *a, **k: seen.append(1))
    fx.FormhpPeerDeadline(0, "arrival", "x", 1.0)
    assert not seen

    def boom(*a, **k):
        raise RuntimeError("dump exploded")

    monkeypatch.setattr(dd, "dump_counterparty", boom)
    dd.set_default_pid_of(lambda r: 1)
    assert fx.FormhpPeerDeadline(0, "arrival", "x", 1.0).kind == "arrival"


# -- MAP-BOUND --------------------------------------------------------------------------------------------------------
def test_map_bound_refuses_a_host_cell_on_an_unmapped_row():
    w = _h._world()
    w.ex.grow(7000)  # 6 -> 3 rows per layer: rows 3..5 have no pages
    assert w.ex.arena.mapped_rows(0) == 3
    before = (int(w.live.tier_of[0][9]), int(w.live.slot_of[0][9]))
    with pytest.raises(fc.FormhpControlError, match="FORMHP-MAP-BOUND"):
        fc.apply_cells(w.live, np.array([[0, 9, H, 4, -1]], np.int32))
    assert (int(w.live.tier_of[0][9]), int(w.live.slot_of[0][9])) == before  # nothing written
    # a cell under the bound passes (a free row below 3 does not exist here: the CPU tier is always fine)
    fc.apply_cells(w.live, np.array([[0, 9, C, -1, 0]], np.int32))


def test_map_bound_notaus(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAP_BOUND", "0")
    w = _h._world()
    w.ex.grow(7000)
    fc.apply_cells(w.live, np.array([[0, 9, H, 4, -1]], np.int32))
    assert int(w.live.slot_of[0][9]) == 4


def test_map_bound_ignores_unregistered_maps():
    w = _h._world()
    other = _h._world().live
    fc.register_row_bound(other, None)
    fc.apply_cells(other, np.array([[0, 9, H, 5, -1]], np.int32))  # no bound registered for it: unchecked (peers, tests)
    assert int(other.slot_of[0][9]) == 5
    assert w is not None


# -- fence + device check at EVERY set_rows that takes rows ---------------------------------------------------------
def _demote_tail(w):
    """experts 3..5 of every layer to their standby CPU rows 6..8 in mirror AND device (a clean map for 3 rows)."""
    for l in range(w.L):
        for e in (3, 4, 5):
            for m in (w.mirror, None):
                if m is None:
                    w.live.tier_of[l][e], w.live.slot_of[l][e], w.live.cpu_row[l][e] = C, -1, 3 + e
                else:
                    m.tier_of[l][e], m.slot_of[l][e], m.cpu_row[l][e] = C, -1, 3 + e


def test_set_rows_from_any_caller_refuses_over_the_bound():
    w = _h._world()  # the mirror holds host experts on rows 3..5
    n0 = len(w.spans.calls)
    with pytest.raises(RuntimeError, match="UNMAP-GUARD refuses the unmap to k=3"):
        w.ex.arena.set_rows(3)  # NOT through _grow
    assert len(w.spans.calls) == n0  # no page went


def test_set_rows_from_any_caller_fences_and_repairs_the_device_map():
    w = _h._world()
    _demote_tail(w)
    fences = []
    w.ex.sync = lambda: fences.append(1)
    w.live.tier_of[0][9] = H  # the device points expert 9 at row 5; the mirror says CPU row 0
    w.live.slot_of[0][9] = 5
    assert w.ex.arena.set_rows(3) == 0  # NOT through _grow
    assert fences, "no fence before the unmap"
    for l in range(w.L):
        host = w.live.tier_of[l] == H
        assert int(w.live.slot_of[l][host].max()) < 3, "the device map points into the unmapped tail"


def test_set_rows_up_needs_no_fence():
    w = _h._world()
    w.ex.grow(7000)
    fences = []
    w.ex.sync = lambda: fences.append(1)
    assert w.ex.arena.set_rows(6) == 0  # mapping rows back takes nothing
    assert not fences and w.ex.arena.mapped_rows(1) == 6


def test_unmap_guard_notaus_skips_the_hook(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_UNMAP_GUARD", "0")
    w = _h._world()
    fences = []
    w.ex.sync = lambda: fences.append(1)
    w.live.tier_of[0][9], w.live.slot_of[0][9] = H, 5
    assert w.ex.arena.set_rows(3) == 0  # off: no fence, no check, no refusal (the pre-1030 behaviour)
    assert not fences and int(w.live.slot_of[0][9]) == 5


# -- k follows the unmap even when the KV map fails after it --------------------------------------------------------
def test_k_follows_the_unmap_when_the_kv_map_fails():
    w = _h._world()
    w.ex.kv.map = lambda tokens: 2  # cuMemCreate OOM on the KV pages AFTER the arena tail went
    # formhp-hotfix-1111: a refused KV map is an ElasticRefused (the stage machine rolls back and retries), never the BROKEN RuntimeError
    with pytest.raises(ke.ElasticRefused, match="mapping the KV pages"):
        w.ex.grow(7000)
    assert w.ex.arena.mapped_rows(0) == 3
    assert w.ex.k == 3, "k still offers rows that have no pages"
    assert all(int(w.ex.arena.rows_of(l, w.ex.k)) <= w.ex.arena.mapped_rows(l) for l in range(w.L))
