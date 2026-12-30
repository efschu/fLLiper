"""formhp-pdconc1b-fixlane-1030 -- the lane / peer findings of the Q1 review. CPU only.

Pinned here:
  MUSS 1  a pending PREPARE no longer holds a lane-P round start behind a pre-armed lane-D round (which never releases on a
          PREPARE): the review's model test (all three parametrizations green) and the same scenario on the REAL PeerControl /
          PeerLanes / FormhpPeerRuntime over the in-process fabric, COMMIT / LAND still wait (and are released by ``ack_due``);
          ``ack_due`` and ``PeerLanes.begin`` share ONE type rule (``formhp_control.kind_holds_rounds``); the PREPARE is applied
          later at a boundary with the other lane closed and acked.
  S10     R-L5: the cascade's commit fences on the last lane-P round's event BEFORE it rewrites a slot (``fence_p``).
  S2      ``FLLIPER_FORMHP_PDCONC=0`` turns the lane off too: no lane, geometry / plan booking / readiness of before.
  S11     LANE=0 is bit-identical: ``exchange_geometry(pdconc_lane=False)`` == the base formula key for key, the self-test scratch
          windows start at 0 (``_scratch_lo == 0``) on lane-P offsets.
  S5      the lane events are recorded on the RUNTIME's device (tier map), not only for a device window.
  S6      ``finish_open_round`` completes an open lane-D round too (through lane D's graph runtime).
  S7      ``abort`` with lane P broken / mid-round = named end (``FormhpLaneFatal`` at the next round start), at the boundary = clean.
  S8      ordering events are waited once per stream (and dropped when complete); ``_LockedObserver`` wraps a method once.
  S9      the peer cold ring's idle tick runs only while the other lane is closed (either lane's boundary).
"""

from __future__ import annotations

import dataclasses
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_PEER1
from flliper.srt.layers.moe import formhp_control as fc
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe.formhp_control import (
    KIND_COMMIT,
    KIND_LAND,
    KIND_PREPARE,
    HostControl,
    PeerControl,
    geometry_with_control,
    tier_map_digest,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

HOST, P1, P2 = kit.HOST, kit.P1, kit.P2
MAXC = 64


@pytest.fixture(autouse=True)
def _clean_lanes():
    fl.clear()
    yield
    fl.clear()


# ---------------------------------------------------------------------------------------------------------------------
# MUSS 1 -- the review's model test (Anhang), with the shared type rule
# ---------------------------------------------------------------------------------------------------------------------
class Ctl:
    """The review's model control; ``ack_due`` and ``pending_holds_rounds`` both use ``kind_holds_rounds`` (as PeerControl)."""

    def __init__(self):
        self.flag, self.applied, self.kind = 0, 0, KIND_PREPARE

    def pending(self):
        return self.flag > self.applied

    def pending_holds_rounds(self):
        return self.pending() and fc.kind_holds_rounds(self.kind)

    def ack_due(self):
        return self.pending_holds_rounds()

    def apply_pending(self):
        n = self.flag - self.applied
        self.applied = self.flag
        return n


class Rt:
    def __init__(self, ctl):
        self.control, self.exchange = ctl, type("X", (), {"window": None, "liveness": None})()


def _armed_d_round(lanes, d, ctl, idle_release_s, stop):  # serve_round -> _lane_serve(serve_round_prearmed)
    """The pre-armed lane-D round: open until the ack release (``formhp_peer_graph._ack_release_due`` = ``ctl.ack_due()``), the
    idle release (``idle_release_s``, 0 = off) or the test stop."""
    assert lanes.begin(d)
    t0 = time.monotonic()
    try:
        while not stop.is_set():
            if ctl.ack_due():
                return "ack-release"
            if idle_release_s > 0.0 and time.monotonic() - t0 > idle_release_s:
                return "idle"
            time.sleep(0.0005)
        return "stop"
    finally:
        lanes.end(d)


def _p_begin_lateness(lanes, d, p, ctl, idle_s, publish):
    stop = threading.Event()
    out = {}
    td = threading.Thread(target=lambda: out.setdefault("d", _armed_d_round(lanes, d, ctl, idle_s, stop)))
    td.start()
    time.sleep(0.02)
    publish()  # host: cascade record at the P round start
    t0 = time.monotonic()
    begun = threading.Event()
    tp = threading.Thread(target=lambda: (out.setdefault("p", lanes.begin(p, stop=lambda: stop.is_set())), begun.set()))
    tp.start()
    begun.wait(2.0)
    late = time.monotonic() - t0
    p_open_with_d = lanes.is_open(fl.LANE_P) and lanes.is_open(fl.LANE_D)
    stop.set()
    td.join(5)
    tp.join(5)
    return late, out, p_open_with_d


@pytest.mark.parametrize("kind,idle_s", [(KIND_PREPARE, 0.5), (KIND_COMMIT, 0.5), (KIND_PREPARE, 0.0)])
def test_lane_p_begin_after_a_prepare_while_lane_d_is_armed(kind, idle_s):
    ctl = Ctl()
    ctl.kind = kind
    d, p = Rt(ctl), Rt(ctl)
    lanes = fl.PeerLanes(d, p, wait_s=0.001)
    late, out, beside = _p_begin_lateness(lanes, d, p, ctl, idle_s, lambda: setattr(ctl, "flag", 1))
    assert late < 0.05, f"lane P waited {late * 1e3:.0f} ms"  # 711e3e41f: PREPARE/0.5 -> 480 ms, PREPARE/0 -> 2000 ms; COMMIT ok
    assert out.get("p") is True
    if kind == KIND_PREPARE:
        # the PREPARE did not hold the round and was NOT applied beside the open lane D (R-L3 for the apply is unchanged)
        assert beside and out.get("d") == "stop" and lanes.stats["passed_pending"] == 1
    else:
        assert out.get("d") == "ack-release" and ctl.applied == 1  # COMMIT: released by ack_due, applied before P opened


def test_ack_due_and_lane_begin_share_one_type_rule():
    assert fc.kind_holds_rounds(KIND_COMMIT) and fc.kind_holds_rounds(KIND_LAND) and not fc.kind_holds_rounds(KIND_PREPARE)
    import inspect

    assert "kind_holds_rounds" in inspect.getsource(fc.PeerControl.pending_holds_rounds)
    assert "pending_holds_rounds" in inspect.getsource(fc.PeerControl.ack_due)
    assert "pending_holds_rounds" in inspect.getsource(fl.PeerLanes.begin)
    assert "KIND_PREPARE" not in inspect.getsource(fc.PeerControl.ack_due)  # no second copy of the rule


# ---------------------------------------------------------------------------------------------------------------------
# MUSS 1 -- the same scenario on the REAL peer runtime pieces (PeerControl over the fabric, PeerLanes, FormhpPeerRuntime)
# ---------------------------------------------------------------------------------------------------------------------
class _FakeData:
    """The peer's swap data plane, synchronous (no prepare_async / land_async): records what the control asked for."""

    def __init__(self):
        self.calls = []

    def prepare(self, cells, job):
        self.calls.append(("prepare", job))

    def commit(self, cells, job):
        self.calls.append(("commit", job))

    def land(self, cells, job):
        self.calls.append(("land", job))


class _PeerRig:
    def __init__(self):
        g = fl.geometry_with_lane(geometry_with_control(kit.geometry(sub_chunk_rows=8, max_decode_rows=4, depth=2), MAXC), MAXC)
        fabric = InProcessFabric()
        mk = lambda r: FabricTransport(fabric, r)  # noqa: E731
        ex = {r: FormhpExchangeV2(mk(r), g, r, dtype=kit.DT) for r in (HOST, P1, P2)}
        exd = {r: fl.make_lane_exchange(ex[r], mk, max_cells=MAXC) for r in (HOST, P1, P2)}
        ctl_ex = {r: fl.clone_exchange(ex[r], mk) for r in (HOST, P1, P2)}
        self.tmaps = {r: kit.make_tier_map(0) for r in (HOST, P1, P2)}
        self.host = HostControl(ctl_ex[HOST], MAXC)
        self.data = {r: _FakeData() for r in (P1, P2)}
        self.pc = {r: PeerControl(ctl_ex[r], self.tmaps[r], MAXC, data=self.data[r]) for r in (P1, P2)}
        W = kit.make_weights("exact")
        arena = kit.Arena(TIER_PEER1, self.tmaps[HOST], W)
        experts = fw.ReferenceTierExperts(arena.apply)
        self.rt_d = fw.FormhpPeerRuntime(exd[P1], self.tmaps[P1], TIER_PEER1, experts, deadline_s=20.0, control=self.pc[P1])
        self.rt_p = fw.FormhpPeerRuntime(ex[P1], self.tmaps[P1], TIER_PEER1, experts, deadline_s=20.0, control=self.pc[P1])
        self.lanes = fl.PeerLanes(self.rt_d, self.rt_p, wait_s=0.001)

    def publish(self, kind, job=5):
        tm = self.tmaps[HOST]  # one cell that re-assigns expert (0, 0) to where it is: the map does not change, every kind acks
        cells = np.array([[0, 0, int(tm.tier_of[0, 0]), int(tm.slot_of[0, 0]), int(tm.cpu_row[0, 0])]], np.int32)
        self.host.send(cells, tier_map_digest(self.tmaps[HOST]), kind=kind, job=job)


@pytest.mark.parametrize("kind,idle_s", [(KIND_PREPARE, 0.5), (KIND_COMMIT, 0.5), (KIND_PREPARE, 0.0), (KIND_LAND, 0.5)])
def test_real_peer_lanes_a_prepare_does_not_hold_lane_p_behind_an_armed_lane_d(kind, idle_s):
    rig = _PeerRig()
    ctl = rig.pc[P1]
    late, out, beside = _p_begin_lateness(rig.lanes, rig.rt_d, rig.rt_p, ctl, idle_s, lambda: rig.publish(kind))
    assert late < 0.05, f"lane P waited {late * 1e3:.0f} ms behind the armed lane-D round"
    assert out.get("p") is True
    data = rig.data[P1]
    if kind == KIND_PREPARE:
        assert beside and out.get("d") == "stop" and ctl.pending() and data.calls == []  # not applied beside lane D
        assert rig.lanes.stats["passed_pending"] == 1 and rig.lanes.stats["begin_waits"] == 0
        # lane P's round ends; the next boundary with the other lane closed applies + acks it (R-L3 unchanged)
        rig.lanes.end(rig.rt_p)
        assert rig.rt_d.apply_control() == 1 and data.calls == [("prepare", 5)] and not ctl.pending()
    else:
        assert out.get("d") == "ack-release" and not ctl.pending()  # released by the real ack_due, applied before P opened
        assert data.calls == [("commit" if kind == KIND_COMMIT else "land", 5)]
        rig.lanes.end(rig.rt_p)
    # the second peer applies at its own boundary; then the host sees both acks with equal fingerprints
    assert rig.pc[P2].apply_pending() == 1
    assert rig.host.acked() and rig.host.verify(deadline_s=5.0) is True


def test_real_peer_lane_d_begin_does_not_wait_on_a_prepare_while_lane_p_is_open():
    """The symmetric case: a lane-P round is open, a PREPARE arrives -- the next lane-D round starts at once (before: it waited for
    the whole prefill round)."""
    rig = _PeerRig()
    assert rig.lanes.begin(rig.rt_p)
    rig.publish(KIND_PREPARE)
    t0 = time.monotonic()
    assert rig.lanes.begin(rig.rt_d, stop=lambda: time.monotonic() - t0 > 2.0)
    assert time.monotonic() - t0 < 0.05 and rig.pc[P1].pending()
    rig.lanes.end(rig.rt_d)
    rig.lanes.end(rig.rt_p)


def test_real_peer_lanes_a_commit_still_never_applies_beside_an_open_lane():
    rig = _PeerRig()
    assert rig.lanes.begin(rig.rt_d)
    rig.publish(KIND_COMMIT)
    started = threading.Event()
    t = threading.Thread(target=lambda: (rig.lanes.begin(rig.rt_p), started.set()))
    t.start()
    time.sleep(0.05)
    assert not started.is_set() and rig.data[P1].calls == []  # waits: the COMMIT must not be applied mid lane-D round
    rig.lanes.end(rig.rt_d)
    t.join(5)
    assert started.is_set() and rig.data[P1].calls == [("commit", 5)] and rig.lanes.stats["begin_waits"] == 1
    rig.lanes.end(rig.rt_p)


# ---------------------------------------------------------------------------------------------------------------------
# S10 -- R-L5: the cascade commit fences on the last lane-P round's event
# ---------------------------------------------------------------------------------------------------------------------
from test_formhp_hostrunde2_1027 import _commit_driver, fake_cuda  # noqa: E402,F401  (fixture + driver of the commit tests)


def _host_lanes_with_cuda_map(dev=("cuda", 0)):
    """Two host lane runtimes whose tier map lives on ``dev`` (default cuda:0 -- only under faked CUDA calls) and whose window is CPU
    memory (the host-staged / routed case)."""

    def rt():
        return SimpleNamespace(_cursor=SimpleNamespace(next_layer=0, round=0, broken=None),
                               tier_map=SimpleNamespace(tier_of=SimpleNamespace(device=torch.device(*dev))),
                               exchange=SimpleNamespace(window=torch.zeros(4, dtype=torch.uint8),
                                                        geometry=SimpleNamespace(max_decode_rows=4)))

    return fl.HostLanes(rt(), rt())


def _fake_event_here(monkeypatch):
    """``_cuda_event_here`` under the hostrunde2 fake CUDA (its events take no stream argument)."""

    def here(dev=None):
        if dev is None or torch.device(dev).type != "cuda":
            return None
        ev = torch.cuda.Event()
        ev.record()
        return ev

    monkeypatch.setattr(fl, "_cuda_event_here", here)


def test_fence_p_waits_for_the_last_lane_p_round_and_is_a_no_op_without_one(fake_cuda, monkeypatch):
    rec, _Ev = fake_cuda
    _fake_event_here(monkeypatch)
    assert fl.fence_p() is False  # no lanes in the process
    lanes = _host_lanes_with_cuda_map()
    fl.install_host(lanes)
    assert fl.fence_p() is False  # no lane-P round yet
    lanes.begin(fl.LANE_D)
    lanes.end(fl.LANE_D)
    assert fl.fence_p() is False and lanes.p_end_event is None  # a lane-D round records no fence event
    lanes.begin(fl.LANE_P)
    lanes.end(fl.LANE_P)
    rec.calls.clear()
    assert fl.fence_p() is True
    assert rec.calls == [f"event{lanes.p_end_event.id}.synchronize"] and lanes.stats["fence_p"] == 1


def test_cascade_commit_fences_on_the_lane_p_round_before_it_rewrites_a_slot(fake_cuda, monkeypatch):
    rec, _Ev = fake_cuda
    _fake_event_here(monkeypatch)
    d, _job = _commit_driver(rec)  # event1 = the last replay's event
    lanes = _host_lanes_with_cuda_map()
    fl.install_host(lanes)
    lanes.begin(fl.LANE_P)
    lanes.end(fl.LANE_P)  # event2 = the lane-P round's end
    p_ev = lanes.p_end_event.id
    rec.calls.clear()
    d._replay_tick = True
    d._commit_part()
    d._replay_tick = False
    # R-L5: the lane-P fence comes first, then the replay fence, then the first slot write
    assert rec.calls[:3] == [f"event{p_ev}.synchronize", "event1.synchronize", "store.write:0:10"], rec.calls
    assert d.commit_ev_stats.get("fence_p") == 1 and lanes.stats["fence_p"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# S2 + S11 -- PDCONC=0 is the emergency off of the lane too; LANE=0 / PDCONC=0 geometry == the base formula
# ---------------------------------------------------------------------------------------------------------------------
def _boot(hidden=2560, top_k=10, layers=48):
    return SimpleNamespace(inputs=SimpleNamespace(hidden_size=hidden, top_k=top_k), num_layers=layers)


def _base_geometry(boot, *, sub_chunk_rows=2048, max_decode_rows=8, buffer_depth=2, max_cells=fc.DEFAULT_MAX_CELLS,
                   window_bytes=1, prefill_partial_bytes=4, decode_partial_bytes=4):
    """``formhp_construct.exchange_geometry`` at 715a537d2 (before the lane), verbatim."""
    base = dict(host_rank=0, peers=(1, 2), hidden_size=boot.inputs.hidden_size, top_k=boot.inputs.top_k,
                dtype_bytes=2, max_decode_rows=max_decode_rows, prefill_sub_chunk_rows=sub_chunk_rows,
                buffer_depth=buffer_depth, layers_per_round=boot.num_layers, window_bytes=window_bytes,
                prefill_partial_bytes=prefill_partial_bytes, decode_partial_bytes=decode_partial_bytes)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return geometry_with_control(FormhpExchangeGeometry(**base), max_cells)


SHAPES = [dict(), dict(sub_chunk_rows=512, max_decode_rows=48), dict(max_decode_rows=64, buffer_depth=3, decode_partial_bytes=2)]


def _ring_notaus(monkeypatch):
    """formhp-restore-1030: the base formula is the 2-deep fp32 ring of 715a537d2; formhp-collect-1029's 4-deep wire-slot ring
    (default since the restore) has its Notaus DEPTH=2 + WIRE_SLOTS=0 = that geometry byte for byte (test_formhp_xchgring_1029).
    The lane contract here is lane-off == the ring's own geometry, so the ring is pinned to its Notaus."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF_XCHG_DEPTH", "2")
    monkeypatch.setenv("FLLIPER_FORMHP_XCHG_WIRE_SLOTS", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_WINDOWS", "0")      # (and every window as long as the host's)


@pytest.mark.parametrize("kw", SHAPES)
def test_lane_off_geometry_is_the_base_formula_key_for_key(kw, monkeypatch):
    from flliper.srt import formhp_construct as fcon

    _ring_notaus(monkeypatch)
    boot = _boot()
    got = fcon.exchange_geometry(boot, pdconc_lane=False, **kw)
    want = _base_geometry(boot, **kw)
    assert type(got) is FormhpExchangeGeometry and got == want
    monkeypatch.setenv(fl.ENV, "0")
    assert fcon.exchange_geometry(boot, **kw) == want  # the switch (default None) reads LANE=0
    monkeypatch.setenv(fl.ENV, "1")
    assert fcon.exchange_geometry(boot, **kw).window_bytes > want.window_bytes  # and the lane really grows it when on


@pytest.mark.parametrize("kw", SHAPES)
def test_lane_off_geometry_with_the_default_ring_has_no_lane(kw, monkeypatch):
    """formhp-restore-1030: with the collect ring at its defaults (4 deep, wire slots) lane off adds nothing either -- lane-off ==
    the ring's own geometry (the ring computed without any lane), and the lane grows only the window."""
    from flliper.srt import formhp_construct as fcon

    monkeypatch.delenv("FLLIPER_FORMHP_PF_XCHG_DEPTH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_XCHG_WIRE_SLOTS", raising=False)
    boot = _boot()
    off = fcon.exchange_geometry(boot, pdconc_lane=False, **kw)
    on = fcon.exchange_geometry(boot, pdconc_lane=True, **kw)
    assert type(off) is FormhpExchangeGeometry and off.layout_violation() is None
    assert off.buffer_depth == kw.get("buffer_depth", 4)
    # with the lane every window is whole; without it the partners' end behind their control inbox
    assert on.short_windows == () and off.short_windows == (1, 2) and off.window_bytes_of(1) < off.window_bytes == off.window_bytes_of(0)
    assert dataclasses.replace(on, window_bytes=off.window_bytes, short_windows=off.short_windows, short_bytes=off.short_bytes) == off and on.window_bytes > off.window_bytes


def test_lane_p_scratch_windows_start_at_zero():
    """S11: the boot self-tests' scratch windows (put+door, tail) of a lane-P / one-lane endpoint have ``lo == 0`` on both sides --
    the scratch of before (the lane-D shift applies only to lane D's offsets)."""
    from flliper.srt.layers.moe import formhp_door as door
    from flliper.srt.layers.moe import formhp_graph_ops as go

    class PtrFabric(FabricTransport):
        def graph_window_ptr(self, dst):
            return int(self.fabric.windows[dst].data_ptr())

    for lane in (False, True):
        g = geometry_with_control(kit.geometry(sub_chunk_rows=8, max_decode_rows=4, depth=2), MAXC)
        if lane:
            g = fl.geometry_with_lane(g, MAXC)
        fabric = InProcessFabric()
        exs = {r: FormhpExchangeV2(PtrFabric(fabric, r), g, r, dtype=kit.DT) for r in (HOST, P1, P2)}
        xe = go.xchg_endpoint(exs[HOST], 0)
        lay = door.MailboxLayout(max_rows=4, hidden=kit.H, topk=kit.K)
        dep = go.DoorEndpointC()
        dep.geom = go.GeomC(4, kit.H, kit.K, lay.nslot)
        dep.layers_per_round = kit.L
        a = go._PutDoorScratch(xe, dep, lambda n: torch.zeros(int(n), dtype=torch.uint8), 4, round_no=3)
        assert a.peer_lo == 0 and a.host_lo == 0, (lane, a.peer_lo, a.host_lo)
        t = go._TailScratch(xe, dep, "cpu", rows=4, layer=0, want=(1, 1), cpu=False, gen=torch.Generator().manual_seed(1))
        assert t.peer_lo == 0 and t.host_lo == 0, (lane, t.peer_lo, t.host_lo)
        assert go._scratch_lo(xe.peer_req_flag_off, xe.peer_consumed_flag_off, xe.peer_req_slot_off) == 0


def test_pdconc_master_switch_off_turns_the_lane_off(monkeypatch):
    from flliper.srt import formhp_construct as fcon

    _ring_notaus(monkeypatch)
    monkeypatch.setenv(fl.ENV, "1")
    monkeypatch.delenv(fl.PDCONC_ENV, raising=False)
    assert fl.enabled() is True and fl.booked_bytes() > 0
    monkeypatch.setenv(fl.PDCONC_ENV, "0")
    assert fl.enabled() is False and fl.booked_bytes() == 0
    ok, why = fl.ready()
    assert ok is False and why == f"{fl.PDCONC_ENV}=0"
    boot = _boot()
    for kw in SHAPES:
        assert fcon.exchange_geometry(boot, **kw) == _base_geometry(boot, **kw)  # the geometry of before
    # the declaration of a PDCONC=0 rank carries no lane key (construct_rank passes lane_on=formhp_lane.enabled())
    g0 = geometry_with_control(kit.geometry(), MAXC)
    ex = FormhpExchangeV2(FabricTransport(InProcessFabric(), HOST), g0, HOST, dtype=kit.DT)
    assert "pdconc_lane" not in fw.formhp_declaration(kit.make_tier_map(0), ex, lane_on=fl.enabled())
    for off in ("off", "false", "no", "n", " 0 "):
        monkeypatch.setenv(fl.PDCONC_ENV, off)
        assert fl.enabled() is False, off
    monkeypatch.setenv(fl.PDCONC_ENV, "1")
    assert fl.enabled() is True


# ---------------------------------------------------------------------------------------------------------------------
# S5 -- the lane events on the runtime's device
# ---------------------------------------------------------------------------------------------------------------------
class _StreamEvent:
    made = []

    def __init__(self):
        self.recorded_on = None
        _StreamEvent.made.append(self)

    def record(self, stream=None):
        self.recorded_on = stream


def test_lane_events_are_recorded_on_the_runtime_device_also_for_a_cpu_window(monkeypatch):
    _StreamEvent.made = []
    monkeypatch.setattr(torch.cuda, "Event", _StreamEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: ("stream", str(dev)))
    lanes = _host_lanes_with_cuda_map()  # host-staged / routed: the window is CPU memory, the map (and the rounds) on cuda:0
    rt_p = lanes.rt[fl.LANE_P]
    assert rt_p.exchange.window.device.type == "cpu" and fl._rt_device(rt_p) == torch.device("cuda", 0)
    lanes.begin(fl.LANE_P)
    lanes.end(fl.LANE_P)
    assert isinstance(lanes.p_end_event, _StreamEvent) and lanes.p_end_event.recorded_on == ("stream", "cuda:0")
    lanes.note_control_sent()
    assert isinstance(lanes.ctrl_event, _StreamEvent)
    # a CPU runtime (CPU map, CPU window) has no stream to order: no event, no CUDA call
    cpu_rt = SimpleNamespace(tier_map=SimpleNamespace(tier_of=SimpleNamespace(device=torch.device("cpu"))))
    n = len(_StreamEvent.made)
    assert fl._cuda_event_here(fl._rt_device(cpu_rt)) is None and len(_StreamEvent.made) == n
    # the peer runtime's device too
    peer = SimpleNamespace(device=torch.device("cuda", 0), exchange=SimpleNamespace(window=torch.zeros(1)))
    assert fl._rt_device(peer) == torch.device("cuda", 0)


# ---------------------------------------------------------------------------------------------------------------------
# S6 -- finish_open_round looks at lane D too
# ---------------------------------------------------------------------------------------------------------------------
class _Rec:
    def __init__(self):
        self.calls = []

    def moe_forward(self, layer, h, ids, w, **k):
        self.calls.append((layer, int(h.shape[0])))
        return h


class _LaneRt(_Rec):
    def __init__(self, rows, graph=None):
        super().__init__()
        self._cursor = SimpleNamespace(round=7, next_layer=0, broken=None)
        self.exchange = SimpleNamespace(geometry=SimpleNamespace(layers_per_round=4, hidden_size=8, max_decode_rows=rows))
        self.graph = graph


def test_finish_open_round_completes_an_open_lane_d_round_through_its_graph(monkeypatch):
    from flliper.srt import formhp_pfgraph as pf

    g_d, g_p = _Rec(), _Rec()
    rt_p, rt_d = _LaneRt(8, graph=g_p), _LaneRt(4, graph=g_d)
    rt_p.lanes = SimpleNamespace(rt={"P": rt_p, "D": rt_d})
    monkeypatch.setattr(pf, "_host_rt", lambda: rt_p)  # the installed host runtime is lane P's
    assert pf.finish_open_round(3, "cpu", "x") == "no open round"
    rt_d._cursor.next_layer = 2
    line = pf.finish_open_round(3, "cpu", "replay raised")
    assert g_d.calls == [(2, 3), (3, 3)] and rt_d.calls == [] and rt_p.calls == [] and g_p.calls == []
    assert "round-complete round=7 lane=D dummy windows 2..3 rows=3" in line
    g_d.calls.clear()
    rt_d._cursor.next_layer = 3
    pf.finish_open_round(9, "cpu", "x")
    assert g_d.calls == [(3, 4)]  # clamped to lane D's rows: stays a lane-D window
    # both lanes open: lane P straight to its runtime (never the decode graph), lane D through its graph
    g_d.calls.clear()
    rt_p._cursor.next_layer, rt_d._cursor.next_layer = 1, 2
    line = pf.finish_open_round(3, "cpu", "x")
    assert rt_p.calls == [(1, 3), (2, 3), (3, 3)] and g_d.calls == [(2, 3), (3, 3)] and g_p.calls == []
    assert "lane=P" in line and "lane=D" in line
    rt_d._cursor.broken = RuntimeError("door")
    rt_p._cursor.next_layer = 0
    assert "lane=D open at layer 2 but the window protocol broke" in pf.finish_open_round(3, "cpu", "x")


# ---------------------------------------------------------------------------------------------------------------------
# S7 -- abort with a broken / mid-round lane P ends named, at the boundary it closes cleanly
# ---------------------------------------------------------------------------------------------------------------------
def test_abort_with_lane_p_mid_round_ends_named_at_the_next_round_start():
    lanes = _host_lanes_with_cuda_map(("cpu",))  # no CUDA call at all
    fl.install_host(lanes)
    lanes.begin(fl.LANE_P)
    lanes.rt[fl.LANE_P]._cursor.next_layer = 5  # thread B failed inside its round
    fl.abort("side read failed (test)")
    assert lanes.fatal is not None and "layer 5" in lanes.fatal and "side read failed (test)" in lanes.fatal
    assert fl.ready()[0] is False
    with pytest.raises(fl.FormhpLaneFatal, match="lane P round 0 broke at layer 5"):
        lanes.begin(fl.LANE_D)
    assert "lanes fatal" in lanes.publish_block()
    fl.abort("again")  # idempotent, never raises


def test_abort_with_a_broken_lane_p_cursor_ends_named():
    lanes = _host_lanes_with_cuda_map(("cpu",))  # no CUDA call at all
    fl.install_host(lanes)
    lanes.rt[fl.LANE_P]._cursor.broken = RuntimeError("window")
    fl.abort("x")
    with pytest.raises(fl.FormhpLaneFatal, match="cursor broken: RuntimeError"):
        lanes.begin(fl.LANE_P)


def test_abort_at_the_boundary_closes_lane_p_and_decode_goes_on():
    lanes = _host_lanes_with_cuda_map(("cpu",))  # no CUDA call at all
    fl.install_host(lanes)
    lanes.begin(fl.LANE_P)  # opened, no window went out yet
    fl.abort("x")
    assert lanes.fatal is None and not lanes.is_open(fl.LANE_P) and lanes.publish_block() is None
    lanes.begin(fl.LANE_D)  # decode goes on
    lanes.end(fl.LANE_D)
    assert fl.ready()[0] is False


# ---------------------------------------------------------------------------------------------------------------------
# S8 -- events waited once per stream, dropped when complete; the observer wraps a method once
# ---------------------------------------------------------------------------------------------------------------------
class _Ev:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done


def test_ordering_event_is_waited_once_per_stream_and_dropped_when_complete(monkeypatch):
    stream = ["A"]
    waits = []
    monkeypatch.setattr(fl, "_stream_key", lambda: stream[0])
    monkeypatch.setattr(fl, "_wait_event", lambda ev: waits.append((stream[0], ev)))
    lanes = _host_lanes_with_cuda_map()
    ev = _Ev()
    monkeypatch.setattr(fl, "_cuda_event_here", lambda dev=None: ev)
    stream[0] = "S"  # the sending thread's stream: ordered already
    lanes.note_control_sent()
    for s in ("A", "A", "B", "A", "B", "S"):
        stream[0] = s
        lanes.begin(fl.LANE_D)
        lanes.end(fl.LANE_D)
    assert [w[0] for w in waits] == ["A", "B"] and lanes.stats["ctrl_orders"] == 2
    ev.done = True
    stream[0] = "C"
    lanes.begin(fl.LANE_D)
    lanes.end(fl.LANE_D)
    assert lanes.ctrl_event is None and len(waits) == 2  # complete: dropped, no wait
    # a new record resets the streams that waited
    ev2 = _Ev()
    monkeypatch.setattr(fl, "_cuda_event_here", lambda dev=None: ev2)
    stream[0] = "S"
    lanes.note_control_sent()
    stream[0] = "A"
    lanes.begin(fl.LANE_P)
    assert waits[-1] == ("A", ev2) and lanes.stats["ctrl_orders"] == 3


def test_peer_apply_event_is_waited_once_per_stream(monkeypatch):
    stream = ["D"]
    waits = []
    monkeypatch.setattr(fl, "_stream_key", lambda: stream[0])
    monkeypatch.setattr(fl, "_wait_event", lambda ev: waits.append(stream[0]) if ev is not None else None)
    ev = _Ev()
    monkeypatch.setattr(fl, "_cuda_event_here", lambda dev=None: ev)
    ctl = Ctl()
    ctl.kind = KIND_COMMIT
    d, p = Rt(ctl), Rt(ctl)
    lanes = fl.PeerLanes(d, p, wait_s=0.001)
    ctl.flag = 1
    assert lanes.begin(d)  # lane D applies on its stream "D": its own event, no wait
    lanes.end(d)
    assert waits == [] and lanes.apply_event is ev
    for _ in range(3):
        stream[0] = "P"
        assert lanes.begin(p)
        lanes.end(p)
    assert waits == ["P"]  # once, not per round


def test_locked_observer_wraps_a_method_once_and_holds_the_lock():
    lock = threading.RLock()
    seen = []

    class Obs:
        counts = np.zeros(3)

        def __call__(self, layer, ids):
            seen.append(("call", lock._is_owned()))

        def flush(self):
            seen.append(("flush", lock._is_owned()))

    inner = Obs()
    o = fl._LockedObserver(inner, lock)
    f1 = o.flush
    assert o.flush is f1  # no new closure per access
    f1()
    o(0, None)
    assert seen == [("flush", True), ("call", True)] and o.counts is inner.counts
    inner.flush = lambda: seen.append(("rebound", lock._is_owned()))
    assert o.flush is not f1
    o.flush()
    assert seen[-1] == ("rebound", True)


# ---------------------------------------------------------------------------------------------------------------------
# S9 -- the peer cold ring's idle tick only while the other lane is closed
# ---------------------------------------------------------------------------------------------------------------------
class _Cold:
    def __init__(self, lanes=None):
        self.ticks = []
        self.lanes = lanes

    def idle_tick(self):
        self.ticks.append(dict(self.lanes._open) if self.lanes is not None else None)


def test_peer_cold_idle_tick_runs_only_while_the_other_lane_is_closed():
    rig = _PeerRig()
    lanes = rig.lanes
    cold = _Cold(lanes)
    rig.rt_p.cold = cold
    stop = lambda: True  # noqa: E731 -- one boundary pass, no request
    assert lanes.begin(rig.rt_d)  # lane D mid-round (or pre-armed)
    assert rig.rt_p.serve_round(stop=stop) is None
    assert cold.ticks == [] and lanes.stats["tick_deferred"] == 1  # the lane-P thread does not tick beside lane D
    lanes.end(rig.rt_d)
    assert rig.rt_p.serve_round(stop=stop) is None
    assert cold.ticks == [{fl.LANE_D: False, fl.LANE_P: False}]
    # lane D's boundary ticks lane P's ring too, but never beside an open lane-P round
    assert lanes.begin(rig.rt_p)
    assert rig.rt_d.serve_round(stop=stop) is None and len(cold.ticks) == 1
    lanes.end(rig.rt_p)
    assert rig.rt_d.serve_round(stop=stop) is None and len(cold.ticks) == 2


def test_cold_tick_blocks_a_lane_start_while_it_runs():
    rig = _PeerRig()
    lanes = rig.lanes
    inside, release, started = threading.Event(), threading.Event(), threading.Event()

    def slow_tick():
        inside.set()
        release.wait(5)

    t = threading.Thread(target=lambda: lanes.boundary_tick(rig.rt_p, slow_tick))
    t.start()
    assert inside.wait(5)
    tb = threading.Thread(target=lambda: (lanes.begin(rig.rt_d), started.set()))
    tb.start()
    time.sleep(0.05)
    assert not started.is_set()  # no lane round starts inside the tick (give-back -> empty_cache)
    release.set()
    t.join(5)
    tb.join(5)
    assert started.is_set()
    lanes.end(rig.rt_d)
