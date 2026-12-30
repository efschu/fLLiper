# SPDX-License-Identifier: Apache-2.0
"""formhp-tiermap-1109 (CPU, plain pytest, never -n): a record whose host edit is POSTED must not make the next record's fingerprint diverge.

Incident (7xb4): ``publish_after`` announced COMMIT #174 (3 cells CPU -> 5090 slot, the map AFTER
the cells) to the peers; the host's own tables take those cells only at the round-head post's confirm, 1-3 rounds later. In that gap the cascade sent LAND #175
with ``tier_map_digest(live_map)`` = the map WITHOUT #174. Both peers held #174 applied and died at the compare (FormhpTierMapDivergence, rank death).

Pinned:
  T1  the incident replayed: the posted COMMIT, then a cascade LAND with ``tier_map_digest(live)`` -- no divergence, the host's verify agrees; with the
      switch off (the Notaus) the old behaviour is back, by name (red on the code before the fix: ``post_open`` did not exist; the switch-off run shows the
      message); a V100 seat stub (numpy mirror, ``tier_map_digest_np``) holds the same map as the overlay digest
  T2  the check is as strict as before: a REAL unannounced host change of ANOTHER cell while the post is open still kills (FormhpTierMapDivergence) and the
      shadow names exactly that cell, never the posted ones
  T3  order: with the post open and unconfirmed a COMMIT is refused by ``preflight`` (kind "ack") and ``send`` (FormhpPublishBusy) BEFORE the first put (the
      peers' inbox flag unchanged, n_sent unchanged); ``cascade_ready`` asks too; PREPARE / LAND / ROWS / STAGE go
  T4  closing: the confirm closure (``Route.cells_edit._host``) writes the host tables and closes the overlay; the python-apply way closes too; a FLUSHED
      confirm (stream order, event not complete) leaves it open until the event (real ``formhp_handback_nopause.confirm``); an event-gated confirm waits
  T5  idempotence: the device already holds the cells while the overlay is open = the digest after the close
  T6  the shadow: a posted record is no UNANNOUNCED line; a real unannounced change is
  T7  (7xc) the peer's early ack from the waiter thread (PEER-ACKNOW, cached digest) of a LAND sent while the post is open: a hit; without the overlay the
      early ack skips and the boundary raises the divergence
  T8  wiring: the real ``build_for_host`` publish_after opens the overlay BEFORE send and closes it when send raises; ``digest_after`` = the old algorithm
  T9  FEATURE-EFFECT ``tiermap-posted`` counts posts / neutral records / refused COMMITs; a post unconfirmed for POSTED_STALE_S stops holding COMMITs
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_handback_nopause as NP  # noqa: E402
from flliper.srt import formhp_pf2b_order as PO  # noqa: E402
from flliper.srt.layers.moe import formhp_control as ctl  # noqa: E402
from flliper.srt.layers.moe import formhp_control_shadow as SH  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

H, P1, CPU = 0, 1, 3     # TIER_HOST, TIER_PEER1, TIER_CPU
L, E = 2, 8

#: the fill land of the incident, shrunk: three cells CPU -> host (layer, expert, tier, slot, cpu_row)
FILL = np.array([[0, 5, H, 5, -1], [0, 6, H, 6, -1], [1, 7, H, 7, -1]], np.int32)
LAND_CELLS = np.array([[0, 1, H, 4, 2], [1, 2, H, 4, 3]], np.int32)   # a cascade LAND's cells (the stub data plane ignores them)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(ctl.POSTED_SWITCH, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CONTROL_SHADOW", raising=False)
    ctl.reset_posted_for_tests()
    NP.reset_for_tests()
    PO.reset_for_tests()
    yield
    NP.reset_for_tests()
    PO.reset_for_tests()


def _tmap():
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tier = torch.zeros((L, E), dtype=torch.uint8)
    slot = torch.arange(E, dtype=torch.int16).repeat(L, 1)
    row = torch.full((L, E), -1, dtype=torch.int32)
    for l in range(L):
        for e in (5, 6, 7):                    # experts 5..7 live on the CPU tier
            tier[l, e], slot[l, e], row[l, e] = CPU, -1, 10 + e
    return ExpertTierMap(tier, slot, row, device="cpu")


class Data:
    """The peer's swap data plane, synchronous and without effect (the cascade's byte moves are not under test; the map is)."""

    def __init__(self):
        self.calls = []

    def land(self, cells, job):
        self.calls.append(("land", job))

    def prepare(self, cells, job):
        self.calls.append(("prepare", job))

    def commit(self, cells, job):
        self.calls.append(("commit", job))


class World:
    def __init__(self, n_peers=2, data=None):
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
        from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

        peers = tuple(range(1, n_peers + 1))
        base = dict(host_rank=0, peers=peers, hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=4,
                    prefill_sub_chunk_rows=4, buffer_depth=2, layers_per_round=L, window_bytes=1)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        geo = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
        fabric = InProcessFabric()
        ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0,) + peers}
        self.host_map = _tmap()
        self.host = ctl.HostControl(ex[0], 64)
        self.host.attach_map(self.host_map)
        self.data = data or Data()
        self.peers = {r: ctl.PeerControl(ex[r], _tmap(), 64, data=self.data) for r in peers}

    def apply_peers(self):
        return sum(p.apply_pending() for p in self.peers.values())

    def peer_digests(self):
        return {r: ctl.tier_map_digest(p.tier_map) for r, p in self.peers.items()}

    def post_fill(self, cells=FILL):
        """publish_after's order: digest of the map AFTER the cells, the overlay opened, THEN send."""
        dg = NP.digest_after(self.host_map, cells)
        assert dg is not None
        assert ctl.post_open(self.host_map, self.host.n_sent + 1, cells)
        seq = self.host.send(cells, dg)
        return seq

    def confirm_fill(self, cells=FILL):
        """The post's confirm: the device edit landed (apply_cells), the books' host side ran (note_cells), the overlay closes."""
        ctl.apply_cells(self.host_map, cells)
        return ctl.post_close(self.host_map)


def _land(w, job=73):
    """The cascade's ``_send_land``: the fingerprint of the LIVE map."""
    return w.host.send(LAND_CELLS, ctl.tier_map_digest(w.host_map), kind=ctl.KIND_LAND, job=job)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T1 the incident
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t1_a_land_while_the_fill_is_posted_carries_the_announced_map():
    w = World()
    live0 = ctl.tier_map_digest(w.host_map)
    w.post_fill()
    assert w.apply_peers() == 2 and w.host.verify()                      # #1 acked, the peers hold the fill
    assert int(w.host_map.tier_of[0, 5]) == CPU                          # the host's own tables do not: the post is still out
    announced = set(w.peer_digests().values())
    assert len(announced) == 1 and announced != {live0}
    assert ctl.tier_map_digest(w.host_map) == announced.pop()            # F1: the host digests the map it announced
    _land(w)                                                             # the cascade's record in the gap
    assert w.apply_peers() == 2                                          # no FormhpTierMapDivergence on either peer
    assert w.host.verify() and w.data.calls.count(("land", 73)) == 2
    assert w.confirm_fill() and ctl.posted_record(w.host_map) is None    # the confirm: the same map, nothing moves
    assert ctl.tier_map_digest(w.host_map) == w.peer_digests()[1]


def test_t1b_the_notaus_is_the_old_behaviour_and_dies_by_name(monkeypatch):
    """FLLIPER_FORMHP_TIERMAP_POSTED_OVERLAY=0: ``post_open`` opens nothing, the LAND digests the live map -- the incident, message and all."""
    monkeypatch.setenv(ctl.POSTED_SWITCH, "0")
    w = World()
    dg = NP.digest_after(w.host_map, FILL)                                # (not gated by the switch: the COMMIT's own announcement)
    assert ctl.post_open(w.host_map, 1, FILL) is False
    w.host.send(FILL, dg)
    w.apply_peers()
    _land(w)
    with pytest.raises(ctl.FormhpTierMapDivergence, match=r"after table record 2 this peer's map fingerprint is .* the host announced"):
        w.apply_peers()


def test_t1c_a_v100_seat_holds_the_overlay_digest():
    """The V100 seat is a numpy mirror hashing ``tier_map_digest_np`` after the applied record: its map after #1 is the host's overlay digest."""
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    w = World()
    tabs = [t.numpy().copy() for t in w.host_map.host_tables()]           # the seat's boot tables = the host's
    dg = NP.digest_after(w.host_map, FILL)
    ctl.post_open(w.host_map, 1, FILL)
    w.host.send(FILL, dg)
    for col, t in zip((2, 3, 4), tabs):                                   # the seat applies #1 the way apply_cells does
        t[FILL[:, 0], FILL[:, 1]] = FILL[:, col].astype(t.dtype)
    seat = vp.tier_map_digest_np(tabs[0].astype(np.uint8), tabs[1].astype(np.int16), tabs[2].astype(np.int32))
    assert seat == dg, "the seat's applied map is the one the COMMIT announced"
    assert ctl.tier_map_digest(w.host_map) == seat, "a LAND / PREPARE digest in the gap is what the seat holds"
    assert ctl.tier_map_digest(w.host_map, prefer_host=True) == seat    # and so is the host-copy form (ROWS)
    w.confirm_fill()
    assert ctl.tier_map_digest(w.host_map) == seat


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T2 the check stays as strict
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t2_a_real_unannounced_change_still_kills_and_the_shadow_names_it(caplog):
    caplog.set_level(logging.ERROR, logger=SH.logger.name)
    w = World()
    w.post_fill()
    w.apply_peers()
    assert w.host.verify()
    # a host edit no record carried, ANOTHER cell: layer 1 expert 2 moves to the peer-1 tier (apply_cells = the device + the host copy)
    ctl.apply_cells(w.host_map, np.array([[1, 2, P1, 3, -1]], np.int32))
    _land(w)
    assert "UNANNOUNCED" in caplog.text and "L1/e2" in caplog.text
    unann = [r.getMessage() for r in caplog.records if "UNANNOUNCED" in r.getMessage()]
    assert all("L0/e5" not in m and "L0/e6" not in m and "L1/e7" not in m for m in unann), "the posted cells are announced, not named"
    with pytest.raises(ctl.FormhpTierMapDivergence, match="after table record 2"):
        w.apply_peers()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T3 order: no COMMIT behind the post
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t3_a_commit_is_held_behind_the_post_before_the_first_put_and_the_neutral_kinds_go():
    from flliper.srt import formhp_kv_elastic as ke

    w = World()
    w.post_fill()
    w.apply_peers()
    assert w.host.verify()
    n0 = w.host.n_sent
    why = w.host.preflight(2)
    assert why and "posted" in why and "not on the host card yet" in why and ctl.preflight_kind(why) == "ack"
    assert w.host.preflight_neutral(2) is None
    with pytest.raises(ctl.FormhpPublishBusy, match="posted"):
        w.host.send(LAND_CELLS, ctl.tier_map_digest(w.host_map))          # a COMMIT
    assert w.host.n_sent == n0 and not any(p.pending() for p in w.peers.values()), "nothing was put, no flag raised"
    drv = types.SimpleNamespace(state="idle", IDLE="idle")
    rt = types.SimpleNamespace(next_layer=0)
    assert "posted" in ke.cascade_ready(drv, w.host, rt, ack=True)
    assert ke.cascade_ready(drv, w.host, rt, ack=False) is None
    # the neutral kinds go (their digest is the announced map)
    fp = ctl.tier_map_digest(w.host_map)
    w.host.send(LAND_CELLS, fp, kind=ctl.KIND_PREPARE, job=74)
    assert w.apply_peers() == 2 and w.host.verify()
    w.host.send(LAND_CELLS, fp, kind=ctl.KIND_LAND, job=74)
    assert w.apply_peers() == 2 and w.host.verify()
    w.host.send(np.array([[0, -1, 1, 3, 0]], np.int32), ctl.tier_map_digest(w.host_map, prefer_host=True), kind=ctl.KIND_ROWS, job=1 | (1 << 2))
    assert w.apply_peers() == 2 and w.host.verify()
    w.host.send(PO.go_cells(0, 1, False), fp, kind=ctl.KIND_STAGE, job=PO.job_word(PO.OP_GO, 1))
    assert w.apply_peers() == 2 and w.host.verify()
    # the confirm lifts the hold: the COMMIT goes, and the maps agree
    assert w.confirm_fill() and w.host.preflight(2) is None and ke.cascade_ready(drv, w.host, rt, ack=True) is None
    cells = np.array([[1, 1, H, 3, -1]], np.int32)
    ctl.apply_cells(w.host_map, cells)
    w.host.send(cells, ctl.tier_map_digest(w.host_map), kind=ctl.KIND_COMMIT)
    assert w.apply_peers() == 2 and w.host.verify()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T4 closing
# ---------------------------------------------------------------------------------------------------------------------------------------------
class FakeDrv:
    """The RUN driver as ``confirm`` / ``Route`` use it: the post words and ``post_landed``."""

    def __init__(self, landed=True):
        self.post = types.SimpleNamespace(seq=1, done=1, errors=0, last_rc=0, round=7, ns_max=0, event=0)
        self.landed = landed
        self.running = None
        self.flushes = []

    def post_landed(self):
        return self.landed

    def paused_round(self):
        return None

    def post_flush(self, why):
        self.flushes.append(why)
        return True

    def post_submit(self, items):
        return 1


class FakeCellSink:
    def stage(self, cells):
        return (0, 0, 8, 0)


def _route(drv):
    NP._SINKS["cells"] = FakeCellSink()
    NP._SINKS["cap"] = 64
    return NP.Route(drv)


def _device_edit(tm, cells):
    """The post's graph on the card: the three index_put of ``apply_cells`` on the DEVICE tables only (the host copy follows at the confirm)."""
    a = np.asarray(cells, np.int64).reshape(-1, 5)
    li, ei = torch.from_numpy(a[:, 0].copy()), torch.from_numpy(a[:, 1].copy())
    tm.tier_of[li, ei] = torch.from_numpy(a[:, 2]).to(tm.tier_of.dtype)
    tm.slot_of[li, ei] = torch.from_numpy(a[:, 3]).to(tm.slot_of.dtype)
    tm.cpu_row[li, ei] = torch.from_numpy(a[:, 4]).to(tm.cpu_row.dtype)


def _stage_fill(w, drv):
    """What ``_fill_land`` does with a route: the staged edit, then the announcement (publish_after's order); returns the route and the confirm closure."""
    route = _route(drv)
    host_fn = route.cells_edit(w.host_map, FILL)
    dg = NP.digest_after(w.host_map, FILL)
    ctl.post_open(w.host_map, w.host.n_sent + 1, FILL)
    w.host.send(FILL, dg)
    route.confirms.append(host_fn)
    return route, host_fn


def test_t4_the_confirm_closure_writes_the_host_tables_and_closes_the_overlay():
    w = World()
    drv = FakeDrv(landed=True)
    route, host_fn = _stage_fill(w, drv)
    w.apply_peers()
    assert ctl.posted_record(w.host_map) is not None and int(w.host_map.host_tables()[0][0, 5]) == CPU
    _device_edit(w.host_map, FILL)                    # the post landed on the card
    host_fn()
    assert ctl.posted_record(w.host_map) is None and int(w.host_map.host_tables()[0][0, 5]) == H, "host tables hold the cells, the overlay is gone"
    assert w.host.preflight(2) is None
    # the next LAND has the same fingerprint as before the close
    _land(w)
    assert w.apply_peers() == 2 and w.host.verify()


def test_t4b_the_python_apply_way_closes_at_once():
    w = World()
    drv = FakeDrv(landed=False)                       # the post never reached the card: Python applied the edit at the boundary
    route, host_fn = _stage_fill(w, drv)
    ctl.apply_cells(w.host_map, FILL)                 # _python_apply: apply_cells of the way out
    route.state["python"] = True
    host_fn()
    assert ctl.posted_record(w.host_map) is None


def test_t4c_a_flushed_confirm_before_the_event_leaves_the_overlay_open_until_the_event():
    """The REAL ``confirm``: at a boundary the books follow after stream order, not the event -- the overlay waits for the event."""
    w = World()
    drv = FakeDrv(landed=False)
    route, host_fn = _stage_fill(w, drv)
    w.apply_peers()
    ex = types.SimpleNamespace()
    ex.__dict__["_land_post"] = {"seq": 1, "drv": drv, "confirms": list(route.confirms), "t_submit": time.perf_counter(), "round_submit": 3, "serve_ms": 0.1,
                                 "what": "cells", "cells": 3, "h2d_bytes": 8, "fill_bytes": 0, "items": 1, "items_list": [], "orphan": False, "edits": [],
                                 "state": route.state, "errors0": 0}
    _device_edit(w.host_map, FILL)                                      # (stream order: the card edit is behind the flush)
    assert NP.confirm(ex, flushed=True) is True                         # the books ran ...
    rec = ctl.posted_record(w.host_map)
    assert rec is not None and rec.confirmed, "... but the post's event is not complete: the overlay stays open"
    assert int(w.host_map.host_tables()[0][0, 5]) == H
    assert ctl.tier_map_digest(w.host_map) == w.peer_digests()[1]
    assert w.host.preflight(2) is None, "stream order (the flush design) orders the next edit: the books have run, nothing is held"
    drv.landed = True                                                   # the event completes
    assert ctl.posted_record(w.host_map) is None, "closed on the next look"


def test_t4e_a_later_edit_of_a_posted_cell_stands_over_the_confirmed_overlay():
    """The confirmed-but-event-pending overlay must not put the posted value back over a LATER edit of the same cell (a COMMIT at the same pause)."""
    w = World()
    drv = FakeDrv(landed=False)
    route, host_fn = _stage_fill(w, drv)
    w.apply_peers()
    ex = types.SimpleNamespace()
    ex.__dict__["_land_post"] = {"seq": 1, "drv": drv, "confirms": list(route.confirms), "t_submit": time.perf_counter(), "round_submit": 3, "serve_ms": 0.1,
                                 "what": "cells", "cells": 3, "h2d_bytes": 8, "fill_bytes": 0, "items": 1, "items_list": [], "orphan": False, "edits": [],
                                 "state": route.state, "errors0": 0}
    _device_edit(w.host_map, FILL)
    assert NP.confirm(ex, flushed=True) is True and ctl.posted_record(w.host_map) is not None
    later = np.array([[0, 5, P1, 2, -1]], np.int32)               # a COMMIT of the cascade rewrites one of the posted cells
    ctl.apply_cells(w.host_map, later)
    ref = _tmap()
    ctl.apply_cells(ref, FILL)
    ctl.apply_cells(ref, later)
    assert ctl.tier_map_digest(w.host_map) == ctl.tier_map_digest(ref), "the later value stands (device read)"
    assert ctl.tier_map_digest(w.host_map, prefer_host=True) == ctl.tier_map_digest(ref), "and in the host-copy form"


def test_t4d_an_event_gated_confirm_waits_for_the_event():
    w = World()
    drv = FakeDrv(landed=False)
    route, host_fn = _stage_fill(w, drv)
    ex = types.SimpleNamespace()
    ex.__dict__["_land_post"] = {"seq": 1, "drv": drv, "confirms": list(route.confirms), "t_submit": time.perf_counter(), "round_submit": 3, "serve_ms": 0.1,
                                 "what": "cells", "cells": 3, "h2d_bytes": 8, "fill_bytes": 0, "items": 1, "items_list": [], "orphan": False, "edits": [],
                                 "state": route.state, "errors0": 0}
    assert NP.confirm(ex) is False                                      # inside a RUN: the event first
    rec = ctl.posted_record(w.host_map)
    assert rec is not None and not rec.confirmed
    assert "posted" in w.host.preflight(2), "unconfirmed: a COMMIT is held"
    drv.landed = True
    _device_edit(w.host_map, FILL)
    assert NP.confirm(ex) is True and ctl.posted_record(w.host_map) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T5 idempotence
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t5_the_digest_does_not_change_when_the_device_already_holds_the_cells():
    w = World()
    w.post_fill()
    open_dev, open_host = ctl.tier_map_digest(w.host_map), ctl.tier_map_digest(w.host_map, prefer_host=True)
    assert open_dev == open_host
    ctl.apply_cells(w.host_map, FILL)                                   # the card is at the new map, the overlay still open
    assert ctl.posted_record(w.host_map) is not None
    assert ctl.tier_map_digest(w.host_map) == open_dev and ctl.tier_map_digest(w.host_map, prefer_host=True) == open_dev
    ctl.post_close(w.host_map)
    assert ctl.tier_map_digest(w.host_map) == open_dev


def test_t5a_a_copy_that_lags_behind_an_open_post_is_not_out_of_step(caplog):
    """The device has the posted cells, the host's copy gets them at the confirm: a check in between finds nothing. A cell that nobody announced is found beside it, as ever."""
    w = World()
    ctl.post_open(w.host_map, 1, FILL)
    before = [t.clone() for t in w.host_map.host_tables()]
    _device_edit(w.host_map, FILL)
    assert not all(torch.equal(a, b) for a, b in zip(before, (w.host_map.tier_of, w.host_map.slot_of, w.host_map.cpu_row)))
    with caplog.at_level("ERROR"):
        assert w.host_map.verify_host_tables() == 0
        assert all(torch.equal(a, b) for a, b in zip(before, w.host_map.host_tables())), "the confirm writes them, not the check"
        assert ctl.tier_map_digest(w.host_map, prefer_host=True) == ctl.tier_map_digest(w.host_map)
        w.host_map.slot_of[-1, -1] += 1                                          # past every writer
        assert w.host_map.verify_host_tables() > 0
        assert all(torch.equal(a, b) for a, b in zip(w.host_map.host_tables(), (w.host_map.tier_of, w.host_map.slot_of, w.host_map.cpu_row)))


def test_t5b_a_second_post_while_one_is_open_is_a_named_error():
    w = World()
    w.post_fill()
    with pytest.raises(ctl.FormhpControlError, match="one post at a time"):
        ctl.post_open(w.host_map, 5, FILL)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T6 the shadow
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t6_the_shadow_does_not_call_a_posted_record_unannounced(caplog):
    caplog.set_level(logging.INFO, logger=SH.logger.name)
    w = World()
    w.post_fill()
    w.apply_peers()
    _land(w)
    w.apply_peers()
    assert "UNANNOUNCED" not in caplog.text
    w.confirm_fill()
    w.host.send(LAND_CELLS, ctl.tier_map_digest(w.host_map), kind=ctl.KIND_PREPARE, job=75)
    w.apply_peers()
    assert "UNANNOUNCED" not in caplog.text and w.host.shadow.diff() == []


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T7 (7xc) PEER-ACKNOW
# ---------------------------------------------------------------------------------------------------------------------------------------------
class AsyncData(Data):
    """An asynchronous data plane: ``land_async`` returns a handle the test finishes."""

    def __init__(self):
        super().__init__()
        self.handles = []

    def land_async(self, cells, job):
        h = types.SimpleNamespace(done=threading.Event(), error=None, kind="LAND", job=job, done_t=0.0, nack_reason=None)
        self.handles.append(h)
        return h


def _wait(pred, what, timeout=10.0):
    t_end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < t_end, what
        time.sleep(0.002)


def test_t7_the_early_ack_of_a_land_in_the_gap_is_a_hit_with_the_overlay_digest():
    data = AsyncData()
    w = World(data=data)
    w.post_fill()
    assert w.apply_peers() == 2 and w.host.verify()
    _land(w)
    assert w.apply_peers() == 2 and len(data.handles) == 2           # both peers took the LAND (in flight, not acked)
    for h in data.handles:
        h.done_t = time.monotonic()
        h.done.set()                                                  # the copies end: the waiter thread acks (PEER-ACKNOW) with the cached digest
    _wait(w.host.acked, "the early acks of the LAND never came")
    assert w.host.verify()
    assert w.apply_peers() == 0, "nothing left to apply: the early acks were the acks"


def test_t7b_without_the_overlay_the_early_ack_skips_and_the_boundary_raises(monkeypatch):
    monkeypatch.setenv(ctl.POSTED_SWITCH, "0")
    data = AsyncData()
    w = World(data=data)
    dg = NP.digest_after(w.host_map, FILL)
    w.host.send(FILL, dg)
    w.apply_peers()
    _land(w)
    w.apply_peers()
    for h in data.handles:
        h.done_t = time.monotonic()
        h.done.set()
    time.sleep(0.2)
    assert not w.host.acked(), "the waiter thread skipped (digest != announced): the boundary acks and raises"
    with pytest.raises(ctl.FormhpTierMapDivergence, match="after table record 2"):
        w.apply_peers()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T8 wiring
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_tmp_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _built_ex(w, send=None):
    """The real ``build_for_host`` over the host control of ``w`` (its publish_after is the one under test)."""
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.pdflip import d_seat_vram as V

    kvt = _sibling("test_formhp_kv_elastic_1026")
    kw = kvt._world()
    ke.set_boot_tokens(1000)
    kv = types.SimpleNamespace
    orig = (V.stage_form, V._KV_BORN)
    V.stage_form = lambda env=None: V.StageForm(tokens=(1000, 7000), by_demand=True)
    V._KV_BORN = []
    try:
        drv = kv(state="idle", IDLE="idle", store=kw.store)
        exe = kv(tables=kw.mirror, heat=kw.heat)
        parts = kv(driver=drv, executor=exe, control=w.host, tier_map=w.host_map, runtime=kv(next_layer=0))
        ex = ke.build_for_host(parts, kw.ex.arena, {l: {3 + e: e for e in range(6)} for l in range(kw.L)}, use_cuda=False)
    finally:
        V.stage_form, V._KV_BORN = orig
    assert ex is not None and getattr(ex, "publish_after", None) is not None
    return ex


def test_t8_publish_after_opens_the_overlay_before_send_and_closes_it_when_send_raises(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke

    w = World()
    ex = _built_ex(w)
    monkeypatch.setenv("FLLIPER_FORMHP_MAP_BOUND", "0")      # (the world's arena row bound is not under test)
    seen = []
    real_send = w.host.send

    def spy(cells, fp, **kw):
        seen.append(ctl.posted_record(w.host_map) is not None)       # the overlay is open when send runs (the shadow's on_send sees it)
        return real_send(cells, fp, **kw)

    monkeypatch.setattr(w.host, "send", spy)
    ex.publish_after(FILL)
    assert seen == [True] and ctl.posted_record(w.host_map).seq == 1
    assert w.apply_peers() == 2 and w.host.verify()
    w.confirm_fill()
    # a refused send (the last record is not acked) leaves nothing open
    w.host.send(LAND_CELLS, ctl.tier_map_digest(w.host_map), kind=ctl.KIND_PREPARE, job=9)     # outstanding: the peers have not applied it
    with pytest.raises(ctl.FormhpPublishBusy):
        ex.publish_after(np.array([[1, 6, H, 6, -1]], np.int32))
    assert ctl.posted_record(w.host_map) is None, "send raised: nothing was announced, nothing stays open"
    ke.set_boot_tokens(None)


def test_t8b_digest_after_is_the_old_algorithm_byte_for_byte():
    import hashlib

    w = World()
    cells = np.concatenate([FILL, np.array([[0, 5, P1, 2, -1]], np.int32)])      # a repeated cell: the last write wins

    def old(tm, cells):
        tabs = [t.clone() for t in tm._host_tabs]
        a = np.asarray(cells, np.int64).reshape(-1, 5)
        li, ei = torch.from_numpy(a[:, 0].copy()), torch.from_numpy(a[:, 1].copy())
        tabs[0][li, ei] = torch.from_numpy(a[:, 2].astype(np.uint8)).to(tabs[0].dtype)
        tabs[1][li, ei] = torch.from_numpy(a[:, 3].astype(np.int16)).to(tabs[1].dtype)
        tabs[2][li, ei] = torch.from_numpy(a[:, 4].astype(np.int32)).to(tabs[2].dtype)
        h = hashlib.sha256()
        for t in tabs:
            h.update(str(tuple(t.shape)).encode())
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.digest()[:8]

    assert NP.digest_after(w.host_map, cells) == old(w.host_map, cells)
    assert NP.digest_after(w.host_map, FILL) == old(w.host_map, FILL)
    # the live map is untouched by either
    assert int(w.host_map.tier_of[0, 5]) == CPU and ctl.tier_map_digest(w.host_map) == ctl.tier_map_digest(_tmap())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# T9 the instrument + the stale guard
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_t9_the_feature_effect_counts_and_a_stale_post_stops_holding(monkeypatch, caplog):
    from flliper.srt import feature_effect as fe

    caplog.set_level(logging.INFO)
    w = World()
    w.post_fill()
    w.apply_peers()
    assert w.host.preflight(1) is not None
    with pytest.raises(ctl.FormhpPublishBusy):
        w.host.send(LAND_CELLS, ctl.tier_map_digest(w.host_map))
    _land(w)
    w.apply_peers()
    assert ctl.POSTED_STATS["posts"] == 1 and ctl.POSTED_STATS["commit_refused"] == 2 and ctl.POSTED_STATS["neutral_while_open"] == 1
    assert "FORMHP-CONTROL POSTED record=2 kind=LAND while record 1's host edit is posted" in caplog.text
    f = fe._FEATURES[ctl.POSTED_FE]
    assert f.counters.get("posts") == 1 and f.counters.get("commit_refused") == 2 and f.counters.get("neutral_while_open") == 1
    rec = ctl.posted_record(w.host_map)
    rec.t0 -= ctl.POSTED_STALE_S + 1.0                                  # a post that never confirms
    with caplog.at_level(logging.ERROR):
        assert w.host.preflight(1) is None
    assert "POSTED STALE record=1" in caplog.text and ctl.POSTED_STATS["stale"] == 1
    assert ctl.tier_map_digest(w.host_map) == w.peer_digests()[1], "the digest still names the announced map"
