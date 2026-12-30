# SPDX-License-Identifier: Apache-2.0
"""formhp-ackfrist-1107: a table record is acked on ITS arrival event by every peer family, not at the next round start.

Boot 230v5m 07.11.: record 501 (COMMIT of swap job 192) went out, the 3080s acked it at once (their idle armed wait
is released by ``formhp_peer_graph._ack_release_due``), the V100 seat 2 waited armed for the next request -- the first round
raised ``FormhpControlError: table record 501 not acked by every peer 10.0 s after it was sent`` and the host died (also).

(1) the V100 peer releases its idle armed wait for a pending COMMIT / LAND (the same rule as the 3080s), not for a PREPARE, not while a
    swap job is in flight, not with FLLIPER_FORMHP_PEER_ACK_RELEASE=0
(2) the rule of the standalone V100 process equals ``formhp_control.kind_holds_rounds`` and the switch has the 3080s' name
(3) send -> idle longer than the deadline -> first round: no error when the peers acked inside the pause; the ``table-ack`` line books
    the record as acked_in_idle with its latency from sending (the peers' own CLOCK_MONOTONIC stamp, ACK-TS)
(4) a dead peer is still named: rounds keep coming, the ack never does -> FormhpControlError ("of rounds")
(5) the ACK-TS word both peer families write is the one the host reads (3080 PeerControl._ack and V100Peer._ack)
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import struct
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402

MOE = os.path.dirname(os.path.abspath(fc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_ackfrist", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()
FP = b"\x01\x02\x03\x04\x05\x06\x07\x08"


def _fresh():
    """The table-ack feature of this test alone: registered, its window emptied, nothing pending in the booking mailbox."""
    fc._ack_fe()
    f = fe._FEATURES[fc.ACK_FE]
    with fe._LOCK:
        fe._merge_locked()
        f.clear()
    return f


def _booked():
    with fe._LOCK:
        fe._merge_locked()
    return fe._FEATURES[fc.ACK_FE]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)


# ---------------------------------------------------------------------------------------------------------------- V100 peer wait
class _Win:
    def __init__(self):
        self.b = bytearray(1 << 14)

    def read_u32(self, off):
        return struct.unpack_from("<I", self.b, off)[0]

    def put(self, off, data):
        self.b[off:off + len(data)] = data


CTL = {"inbox_flag": 0, "inbox_header": 64, "inbox_cells": 96, "max_cells": 64, "ack_flag": 4096, "ack_fp": 8192}


class _Ev:
    """The round's event: done once the armed wait left (the soft word was written into the mirror) or after ``limit_s``."""

    def __init__(self, peer, limit_s=0.4):
        self.peer, self.t0, self.limit = peer, time.monotonic(), limit_s

    def query(self):
        return int(self.peer.words_np[0]) != 0 or time.monotonic() - self.t0 > self.limit

    def synchronize(self):
        """formhp-v100-t2events-1107 (deliberate contract change): ``V100Peer._wait_round`` no longer polls ``query()``; its waiter thread blocks in
        ``synchronize()`` (cudaEventSynchronize on the blocking-sync round event) and wakes the driver. This fake is the DEVICE: the event completes when the
        armed wait leaves (the soft word in the mirror) or after ``limit_s``; the polling lives here, on the simulated device, not in the peer."""
        while not self.query():
            time.sleep(0.0005)


def _v100(kind=None, inflight=None):
    p = P.V100Peer.__new__(P.V100Peer)
    p.ctl, p.cb, p.n_applied, p.win = CTL, 0, 0, _Win()
    p.g = types.SimpleNamespace(layers_per_round=4)
    p.K = types.SimpleNamespace(soft_reason=7, soft_ctrl=3, soft_stop=4, K={"FORMHP_ABORT_PEER_GONE": 9}, idle_ctrl_event=None)  # no kernel event: the tick fallback
    p.words_np = np.zeros(2, np.uint64)
    p._inflight = inflight
    p.stats = {"records": 0, "swap": {"nacks": 0}}
    p._stop_reason = lambda: None
    p.tier, p.rank = 4, 3
    if kind is not None:  # a record is pending: flag = the next wanted seq, header word 2 = its kind
        p.win.put(CTL["inbox_header"], struct.pack("<4I", 1, 0, kind, 0))
        p.win.put(CTL["inbox_flag"], struct.pack("<I", 1))
    return p


def _released(p):
    p._wait_round(0, _Ev(p))
    return int(p.words_np[0]) != 0


@pytest.mark.parametrize("kind", [P.KIND_COMMIT, P.KIND_LAND])
def test_v100_idle_armed_wait_is_released_for_a_pending_commit_or_land(kind):
    p = _v100(kind)
    t0 = time.monotonic()
    assert _released(p), "the V100 waited armed for the next request (230v5m: record 501, 3 minutes)"
    assert time.monotonic() - t0 < 0.2, "released on the first liveness tick, not after the event's limit"
    w = int(p.words_np[0])
    assert (w >> 56) == p.K.soft_reason and ((w >> 48) & 0xFF) == p.K.soft_ctrl
    assert p.stats["ack_release"] == 1


def test_v100_prepare_nothing_pending_inflight_and_switch_do_not_release(monkeypatch):
    assert not _released(_v100(P.KIND_PREPARE)), "a PREPARE changes no map: the armed kernel serves the request with it pending"
    assert not _released(_v100(None)), "nothing pending"
    busy = _v100(P.KIND_COMMIT, inflight=(1, FP, types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: False))))
    assert not _released(busy), "a swap job still runs: the record outstanding is that job's"
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    assert not _released(_v100(P.KIND_COMMIT)), "the 3080s' switch of the same name turns it off"


def test_v100_started_layer_zero_is_never_released():
    p = _v100(P.KIND_COMMIT)
    p.words_np[1] = 1  # the armed kernel passed layer 0 (started word == round + 1): the round is in flight
    assert not _released(p)


def test_one_rule_for_both_peer_families():
    for k in range(4):
        assert P.kind_holds_rounds(k) == fc.kind_holds_rounds(k)
    from flliper.srt import formhp_peer_graph as pg

    assert pg.ack_release_on() is True and P.ack_release_on() is True


# ---------------------------------------------------------------------------------------------------------------- host + peers
class _Ex:
    def __init__(self):
        self.is_host, self.exchange_mode, self.rank, self._counter_base = True, "put", 0, 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2),
                                              window_bytes=1 << 16, host_rank=0)
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    # the window is the HOST's: only puts addressed to the host (dst 0 = a peer's ack) land in it; the host's own records go to the peers
    def _put_payload(self, dst, payload, off):
        if dst == 0:
            self.window[off:off + payload.numel()] = payload

    def _write_flag(self, dst, off, value):
        if dst == 0:
            self.window[off:off + 4] = torch.tensor([value], dtype=torch.uint32).view(torch.uint8)

    def _spin(self, ready, **kw):
        if not ready():
            raise fc.FormhpPeerDeadline(1, "table-ack", "test", 0.0)


class _Clock:
    def __init__(self):
        self.t = 5000.0

    def __call__(self):
        return self.t


def _cells():
    return np.zeros((1, fc.CELL_WORDS), np.int32)


def _ack_3080(ex, ctl, seat, clock, monkeypatch):
    """The real PeerControl._ack of a 3080 seat writing into the host's window (its put target)."""
    pc = fc.PeerControl.__new__(fc.PeerControl)
    pc.ex, pc.seat, pc.layout = types.SimpleNamespace(
        geometry=ex.geometry, _put_payload=ex._put_payload, _write_flag=ex._write_flag), seat, ctl.layout
    pc.tier_map = None
    monkeypatch.setattr(fc, "tier_map_digest", lambda tm, prefer_host=False: FP)
    pc._ack(ctl.n_sent + ctl.counter_base, FP)


def _ack_v100(ex, ctl, seat, monkeypatch):
    """The real V100Peer._ack, its host window write redirected into the host's window."""
    p = _v100()
    lay = ctl.layout
    p.ctl = {"ack_fp": lay.ack_fp(seat), "ack_flag": lay.ack_flag(seat)}
    p.host = types.SimpleNamespace(t=ex.window)
    p.dev = torch.device("cpu")
    p.stream = types.SimpleNamespace(synchronize=lambda: None)
    p.tier_of = np.zeros((2, 4), np.uint8)
    p.slot_of = np.full((2, 4), -1, np.int16)
    p.cpu_row = np.full((2, 4), -1, np.int32)
    monkeypatch.setattr(P, "tier_map_digest_np", lambda *a: FP)
    p._ack(ctl.n_sent + ctl.counter_base, FP, "test")


@pytest.mark.parametrize("v100_seat2", [False, True])
def test_record_idle_longer_than_the_deadline_then_a_round_raises_nothing(monkeypatch, v100_seat2):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    _fresh()
    ctl.send(_cells(), FP)
    t_send = ctl.t_sent
    # the peers ack on the arrival event, ms after the send -- inside the pause, with their own CLOCK_MONOTONIC stamp
    clock = _Clock()
    t_ack = t_send + 0.004
    monkeypatch.setattr(time, "monotonic_ns", lambda: int(t_ack * 1e9))
    _ack_3080(ex, ctl, 0, clock, monkeypatch)
    if v100_seat2:
        _ack_v100(ex, ctl, 1, monkeypatch)
    else:
        _ack_3080(ex, ctl, 1, clock, monkeypatch)
    # the pause: no round for 150 s (far over deadline_s = 10 s), then the first round's layer-0 check
    monkeypatch.setattr(fc.time, "monotonic", lambda: t_send + 150.0)
    assert ctl.verify(deadline_s=10.0, block=False) is True
    assert ctl.expected_fp is None
    f = _booked()
    snap = f.counters
    assert snap.get("records") == 1 and snap.get("across_idle") == 1 and snap.get("acked_in_idle") == 1
    assert not snap.get("late_after_idle") and not snap.get("ts_unusable")
    lat = f.samples["metric"]
    assert len(lat) == 2 and all(abs(x - 4.0) < 0.5 for x in lat), lat


def test_unacked_across_the_pause_is_named_late_after_idle_and_survives(monkeypatch):
    """The host clock restart (formhp-hotack-1107) still carries a peer that acks only at the round: booked HARM-class, no raise."""
    ex = _Ex()
    ctl = fc.HostControl(ex)
    _fresh()
    ctl.send(_cells(), FP)
    t_send = ctl.t_sent
    now = [t_send + 150.0]
    monkeypatch.setattr(fc.time, "monotonic", lambda: now[0])
    assert ctl.verify(deadline_s=10.0, block=False) is False  # round 1 after the pause: peers not acked yet, no raise
    now[0] += 0.02
    t_ack = now[0]
    monkeypatch.setattr(time, "monotonic_ns", lambda: int(t_ack * 1e9))
    clock = _Clock()
    _ack_3080(ex, ctl, 0, clock, monkeypatch)
    _ack_3080(ex, ctl, 1, clock, monkeypatch)
    assert ctl.verify(deadline_s=10.0, block=False) is True
    assert _booked().counters.get("late_after_idle") == 1


def test_dead_peer_is_still_named_under_running_rounds(monkeypatch):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    ctl.send(_cells(), FP)
    now = [ctl.t_sent + 150.0]  # the idle pause first
    monkeypatch.setattr(fc.time, "monotonic", lambda: now[0])
    assert ctl.verify(deadline_s=10.0, block=False) is False
    with pytest.raises(fc.FormhpControlError, match="of rounds after it was sent"):
        for _ in range(100):  # rounds 0.5 s apart; the seat never acks
            now[0] += 0.5
            ctl.verify(deadline_s=10.0, block=False)


def test_old_peer_without_a_stamp_is_unusable_not_an_error(monkeypatch):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    _fresh()
    ctl.send(_cells(), FP)
    for seat in (0, 1):  # an 8-byte ack: flag + fingerprint only
        ex._write_flag(0, ctl.layout.ack_flag(seat), ctl.want)
        ex._put_payload(0, torch.from_numpy(np.frombuffer(FP, np.uint8).copy()), ctl.layout.ack_fp(seat))
    assert ctl.verify(deadline_s=10.0, block=False) is True
    assert _booked().counters.get("ts_unusable") == 2


def test_the_line_says_how_long_the_host_did_not_know_of_the_last_answer(monkeypatch):
    """qwen-1224: what a ring behind an answer is worth is the time between the LAST card's answer and the first look at the host that finds it (``host_lag_ms``), beside the whole way from the send
    (``seen_ms``). A record whose answers carry no usable time books neither. MUTANT: measured from the first answer; the time of an older record's look."""
    f, t = _fresh(), [100.0]
    monkeypatch.setattr(fc, "time", types.SimpleNamespace(monotonic=lambda: t[0], perf_counter=time.perf_counter))
    h = fc.HostControl.__new__(fc.HostControl)
    h.n_sent, h.t_sent, h.last_kind = 5, 100.0, fc.KIND_COMMIT
    t[0] = 100.050
    h._ring_acked()                       # the first look that finds every answer, 50 ms after the send
    t[0] = 100.300
    h._ring_acked()                       # a later look of the same record changes nothing
    h._ack_book({0: 100.002, 1: 100.020, 2: 100.010})
    f = _booked()
    assert f.samples["seen_ms"] == pytest.approx([50.0]) and f.samples["host_lag_ms"] == pytest.approx([30.0])
    h.n_sent, h.t_sent = 6, 100.4         # nobody has looked at record 6 yet: record 5's look is not its
    h._ack_book({0: 100.41, 1: 100.42, 2: 100.41})
    h._seen_t = (6, 100.5)
    h._ack_book({0: 100.41, 1: None, 2: 100.41})
    assert len(_booked().samples["seen_ms"]) == 1
    assert "host_lag_ms_p50=30" in fe._FEATURES[fc.ACK_FE].verdict_fn(_booked(), 60.0)[2]
