# SPDX-License-Identifier: Apache-2.0
"""formhp-round-stamp-1111: the round stamp in the record header (bytes 24-31) -- a table flip that
becomes due at ONE round on the host and on every peer.

A stamped COMMIT acts so that the host stops counting an expert from round R and the peer starts
counting it at exactly round R -- never twice, never not at all. The stamp rides the existing 32-byte
inbox header (words 6-7, uint64 LE, CURSOR units); stamp 0 keeps today's behaviour byte for byte.

Pinned here (CPU only, fabric windows):
  * header roundtrip: stamp 0 leaves bytes 24-31 zero exactly as today; stamp R is little endian and
    reads back identically; a stamp on a non-COMMIT kind raises; switch off -> stamp refused, record
    applies immediately (named fallback);
  * stamp_due: the full table (stamp 0 / == round / < round / > round / no round count);
  * the 3080 PeerControl: held below R (not applied, not acked, holds no round), applied before layer
    0 of round R together with its ack; a passed stamp applies AND counts stamp_late; a control
    without a round count applies immediately and names it once;
  * the V100 _apply_control/_ctl_ack_due gate on the loop-local round: held below R, applied after a
    _skipped_rounds catch-up that jumps over R (never held silent);
  * SIMULATION: d rounds in flight (d = 1, 4, 9) between submit and flip round R; one host stub + two
    peer stubs count owners per round -- EVERY round EVERY expert exactly ONE computer. MUTANTS (each
    turns this file red; M1 stamp_due ignores stamps, M2 the 3080 does not hold, M3 the V100 does not
    hold, M4 send stamps a non-COMMIT anyway, M5 late stays unnamed, M6 a held record reads due to
    the lane/idle gate).
"""

from __future__ import annotations

import os
import struct
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe import formhp_v100_peer as vp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")



@pytest.fixture(autouse=True)
def _no_ack_bell(monkeypatch):
    """This file wants the 1-ms poll (no bell page). It used to say so with a module-level ``os.environ.setdefault`` -- executed at COLLECTION, so every other test of a
    wide run (test_formhp_pf2b_end2_1109: 9 red, 13.11.) ran with the bell off. Per test now, restored at the end of each."""
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")


H_VAL, P1_VAL, P2_VAL = 0, 1, 2
LAYERS, EXPERTS = 1, 4
INIT = [[H_VAL, P1_VAL, H_VAL, P1_VAL]]


@pytest.fixture(autouse=True)
def _ack_bell_off_for_this_file(monkeypatch):
    """This file's tests run with the ack bell off (FLLIPER_FORMHP_ACK_BELL=0). It used to be an os.environ.setdefault AT IMPORT: pytest imports
    every collected file before the first test runs, so in a multi-file run the switch stood at 0 for ALL files and test_formhp_pf2b_end2_1109
    (9 tests, 'no ack-bell page on this board') failed although each file is green alone. monkeypatch scopes it to this file's tests."""
    monkeypatch.setenv("FLLIPER_FORMHP_ACK_BELL", "0")
    yield


def _tm():
    tm = types.SimpleNamespace()
    tm.num_layers, tm.num_experts = LAYERS, EXPERTS
    tm.tier_of = torch.tensor(INIT, dtype=torch.uint8)
    tm.slot_of = torch.zeros(LAYERS, EXPERTS, dtype=torch.int16)
    tm.cpu_row = torch.full((LAYERS, EXPERTS), -1, dtype=torch.int32)
    return tm


def _cells():
    return np.array([[0, 2, P2_VAL, 0, -1]], np.int32)  # expert 2: HOST -> peer2 at the stamped round


def _fp_after():
    tm = _tm()
    ctl.apply_cells(tm, _cells())
    return ctl.tier_map_digest(tm)


class _Fabric:
    """Host buffer + one inbox buffer per peer; puts route by destination rank."""

    def __init__(self):
        self.lay = ctl.ControlLayout(base=0, max_cells=16, n_peers=2)
        self.host_buf = torch.zeros(self.lay.end + 64, dtype=torch.uint8)
        self.peer_bufs = {p: torch.zeros(self.lay.end + 64, dtype=torch.uint8) for p in (1, 2)}

    def put(self, dst, payload, off):
        buf = self.host_buf if int(dst) == 0 else self.peer_bufs[int(dst)]
        buf[off:off + payload.numel()] = payload.view(torch.uint8).reshape(-1)

    def flag(self, dst, off, value):
        buf = self.host_buf if int(dst) == 0 else self.peer_bufs[int(dst)]
        buf[off:off + 4] = torch.tensor([value], dtype=torch.uint32).view(torch.uint8)

    def host_ex(self):
        f = self
        return types.SimpleNamespace(
            window=f.host_buf, rank=0, is_host=True, exchange_mode="put", _counter_base=0,
            geometry=types.SimpleNamespace(peers=frozenset({1, 2}), host_rank=0, window_bytes=f.lay.end + 64),
            _read_u32=lambda off: int(f.host_buf[off:off + 4].view(torch.int32)[0]),
            _spin=lambda fn, **k: bool(fn()),      # fabric copies land at once: the spin is the condition itself
            _put_payload=f.put, _write_flag=f.flag)

    def peer_ex(self, p):
        f, buf = self, self.peer_bufs[p]
        return types.SimpleNamespace(
            window=buf, rank=p, is_host=False, exchange_mode="put", _counter_base=0,
            geometry=types.SimpleNamespace(peers=frozenset({1, 2}), host_rank=0, window_bytes=f.lay.end + 64),
            _read_u32=lambda off: int(buf[off:off + 4].view(torch.int32)[0]),
            _put_payload=f.put, _write_flag=f.flag)


def _world(stamp: int):
    fab = _Fabric()
    hc = ctl.HostControl.__new__(ctl.HostControl)
    hc.ex, hc.layout, hc.counter_base = fab.host_ex(), fab.lay, 0
    hc.n_sent, hc.expected_fp, hc.last_kind, hc.t_sent = 0, None, ctl.KIND_COMMIT, 0.0
    hc.gate, hc.shadow, hc.after_send, hc.round_fn = None, None, None, None
    peers = {}
    for p in (1, 2):
        pc = ctl.PeerControl.__new__(ctl.PeerControl)
        pc.ex, pc.tier_map, pc.layout, pc.seat, pc.counter_base = fab.peer_ex(p), _tm(), fab.lay, p - 1, 0
        pc.n_applied, pc.n_prepared, pc.data = 0, 0, None
        pc.round_fn = lambda p=p: peers[p][1]
        peers[p] = [pc, 0]
    return hc, peers, fab


def _send(hc, stamp):
    return hc.send(_cells(), _fp_after(), stamp=stamp)


# --------------------------------------------------------------------------- header rules
def test_stamp_roundtrip_and_zero_is_today(monkeypatch):
    monkeypatch.setenv(ctl.TABLE_ROUND_ENV, "0")         # (with it on the kind word also asks for the card's round: test_formhp_table_round_1225)
    assert ctl.write_stamp(7) == struct.pack("<Q", 7)
    hdr = b"\x01\x00\x00\x00" + b"\x00" * 20 + ctl.write_stamp(42)
    assert ctl.read_stamp(hdr) == 42
    hc, _, fab = _world(5)
    _send(hc, stamp=5)
    for p in (1, 2):
        h = fab.peer_bufs[p][hc.layout.inbox_header:hc.layout.inbox_header + 32].numpy().tobytes()
        assert h[24:32] == struct.pack("<Q", 5)          # little endian, lo word first
        assert ctl.read_stamp(h) == 5
        assert struct.unpack("<4I", h[:16]) == (1, 1, ctl.KIND_COMMIT, 0)  # words 0-3 unchanged


def test_stamp_zero_keeps_bytes_24_31():
    hc, _, fab = _world(0)
    _send(hc, stamp=0)
    h = fab.peer_bufs[1][hc.layout.inbox_header:hc.layout.inbox_header + 32].numpy().tobytes()
    assert h[24:32] == b"\x00" * 8  # byte-identical to today's header


def test_send_stamp_requires_commit():
    hc, *_ = _world(3)
    with pytest.raises(ctl.FormhpControlError, match="needs kind=COMMIT"):
        hc.send(_cells(), _fp_after(), kind=ctl.KIND_PREPARE, stamp=3)


def test_switch_off_refuses_the_stamp_named(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")
    hc, *_ = _world(9)
    _send(hc, stamp=9)
    h = hc.ex.window[hc.layout.inbox_header:hc.layout.inbox_header + 32].numpy().tobytes()
    assert h[24:32] == b"\x00" * 8           # refused: the tail stays zero (today's bytes)
    assert hc._stamp_off_said is True         # ... named once
    assert ctl.round_stamp_on() is False
    hc, peers, _ = _world_off()
    peers[1][1] = peers[2][1] = 0             # switch off: apply arrives immediately, stamps play no role
    assert peers[1][0].apply_pending() == 1 and peers[2][0].apply_pending() == 1
    assert hc.acked() is True
    hc.__dict__["_acked_ok_n"] = hc.n_sent   # the bounded-poll bookkeeping: acks were seen, the spin is skipped
    assert hc.send(_cells(), _fp_after(), stamp=9) == 2  # one record outstanding: acked -> next goes out
    h = hc.ex.window[hc.layout.inbox_header:hc.layout.inbox_header + 32].numpy().tobytes()
    assert h[24:32] == b"\x00" * 8


def _world_off():
    hc, peers, _fab = _world(0)
    _send(hc, stamp=9)                        # the record that opens the switch-off scenario
    return hc, peers, _fab


# --------------------------------------------------------------------------- stamp_due table
def test_stamp_due_table():
    assert ctl.stamp_due(0, 4) == (True, False)      # stamp 0: immediate, never late
    assert ctl.stamp_due(0, None) == (True, False)
    assert ctl.stamp_due(3, 3) == (True, False)      # due exactly AT the stamped round
    assert ctl.stamp_due(3, 2) == (False, False)     # held below it
    assert ctl.stamp_due(3, 9) == (True, True)       # passed: apply AND late
    assert ctl.stamp_due(2, None) == (True, False)   # no round count: immediate


# --------------------------------------------------------------------------- 3080 PeerControl
def test_peer_holds_until_round_then_applies_with_ack():
    hc, peers, fab = _world(3)
    assert _send(hc, stamp=3) == 1
    pc = peers[1][0]
    for r in range(3):  # rounds 0..2: held -- not applied, not acked, holds no round
        peers[1][1] = r
        assert pc.pending() is False
        assert pc.pending_kind() is None
        assert pc.apply_pending() == 0
        assert pc.pending_holds_rounds() is False
        assert pc.ack_due() is False
        assert pc.n_applied == 0
    assert int(fab.host_buf[hc.layout.ack_flag(0):hc.layout.ack_flag(0) + 4].view(torch.int32)[0]) == 0
    peers[1][1] = peers[2][1] = 3  # round 3 -- the boundary BEFORE layer 0 of round R applies + acks
    assert pc.pending() is True
    assert pc.apply_pending() == 1 and peers[2][0].apply_pending() == 1
    assert ctl.tier_map_digest(pc.tier_map) == hc.expected_fp
    assert int(fab.host_buf[hc.layout.ack_flag(0):hc.layout.ack_flag(0) + 4].view(torch.int32)[0]) == 1
    assert hc.acked() is True


def test_peer_late_applies_and_counts():
    hc, peers, _ = _world(1)
    _send(hc, stamp=1)
    pc = peers[1][0]
    peers[1][1] = 2  # the round agreement was missed -- the stamp already passed
    assert pc.pending() is True       # late records are NOT held
    assert pc.apply_pending() == 1
    assert pc.stamp_late == 1


def test_peer_without_round_count_answers_with_nack():
    hc, peers, fab = _world(9)
    _send(hc, stamp=9)
    pc = peers[1][0]
    pc.round_fn = None  # review A3: no counter -> never a silent immediate apply
    assert pc.pending() is True                      # the record is visible (due without dating)
    # HARD LIMIT for the boundary loop: a NACKed record must COUNT AS ANSWERED (next_want advances). Without it the
    # apply_pending while-loop never ends -- that was the build machine hang. Bound the calls instead of hanging.
    calls = {"n": 0}
    real = ctl.PeerControl._apply_one

    def counted():
        calls["n"] += 1
        assert calls["n"] < 5, "apply_pending never consumed the NACKed record (next_want stalled)"
        return real(pc)

    pc._apply_one = counted
    assert pc.apply_pending() == 1                   # answered -- over the existing NACK way
    assert calls["n"] == 1                           # exactly ONE pass: the loop terminated by consumption
    assert pc.pending() is False                     # consumed: next_want moved past the flagged record
    assert pc._stamp_noround_said is True and pc.stamp_noround == 1
    assert ctl.tier_map_digest(pc.tier_map) != hc.expected_fp        # NOT applied: no mixed map
    assert int(fab.host_buf[hc.layout.ack_flag(0):hc.layout.ack_flag(0) + 4].view(torch.int32)[0]) == 1  # acked as answered


def test_a3_capability_gates_the_stamp_on_the_host():
    hc, *_ = _world(2)
    hc.note_peer_capability(False)                                   # a shape without round counts on a peer
    with pytest.raises(ctl.FormhpControlError, match="stamp without peer capability"):
        hc.send(_cells(), _fp_after(), stamp=2)
    hc.note_peer_capability(True)
    assert hc.send(_cells(), _fp_after(), stamp=2) == 1              # capable again -> the stamp rides


def test_b_forbid_stamp_refuses_only_stamped_sends():
    hc, *_ = _world(0)
    hc.forbid_stamp("lockstep: verify blocks in layer 0")
    assert hc.stamp_forbidden.startswith("lockstep")
    with pytest.raises(ctl.FormhpControlError, match="forbidden on this control"):
        hc.send(_cells(), _fp_after(), stamp=3)
    assert hc.send(_cells(), _fp_after()) == 1                       # unstamped: byte-identical to today


def test_b_wiring_is_pinned_in_the_two_pauseways():
    """Both blocking shapes forbid their stamps where they are wired (source pins, review (b))."""
    import pathlib

    q = pathlib.Path(__file__).resolve().parent
    while q != q.parent and not (q / "python/flliper").is_dir():
        q = q.parent
    con = (q / "python/flliper/srt/formhp_construct.py").read_text()
    kv = (q / "python/flliper/srt/formhp_kv_elastic.py").read_text()
    assert 'control.forbid_stamp("lockstep: verify blocks in layer 0")' in con
    assert '"hand-back publish: the gate waits for this ack before the decode"' in kv


def test_e_header_is_read_once_per_pending_check():
    """Review (e): one full-header read per pending question -- not one device read per word."""
    lay = ctl.ControlLayout(base=0, max_cells=16, n_peers=2)
    raw = bytearray(lay.end + 64)
    struct.pack_into("<I", raw, lay.inbox_flag, 1)                                   # record 1 flagged
    struct.pack_into("<4I", raw, lay.inbox_header, 1, 1, ctl.KIND_COMMIT, 0)         # one COMMIT cell, no stamp
    buf = torch.frombuffer(bytes(raw), dtype=torch.uint8).clone()
    reads: list = []

    def rd(off):
        reads.append(off)
        return int.from_bytes(buf[off:off + 4].numpy().tobytes(), "little")

    ex = types.SimpleNamespace(
        window=buf, rank=1, geometry=types.SimpleNamespace(host_rank=0, peers=frozenset({1, 2})),
        _read_u32=rd, _put_payload=lambda *a, **k: None, _write_flag=lambda *a, **k: None)
    pc = ctl.PeerControl.__new__(ctl.PeerControl)
    pc.ex, pc.tier_map, pc.layout, pc.seat, pc.counter_base = ex, _tm(), lay, 0, 0
    pc.n_applied, pc.n_prepared, pc.data = 0, 0, None
    pc.round_fn = lambda: 0
    assert pc.pending() is True
    assert len(reads) == 1                                   # ONE word read (the flag) -- header via ONE slice
    assert pc.pending_kind() == ctl.KIND_COMMIT
    assert len(reads) == 2                                   # again: flag + shared header slice, no per-word reads
    struct.pack_into("<Q", raw, lay.inbox_header + 24, 5)    # hold: stamp 5 ahead of round 0
    buf.copy_(torch.frombuffer(bytes(raw), dtype=torch.uint8))
    reads.clear()
    assert pc.pending() is False
    assert len(reads) == 1                                   # held records read the SAME single header too


def test_acked_gate_holds_the_next_publish_until_round():
    hc, peers, _ = _world(3)
    _send(hc, stamp=3)
    peers[1][1] = peers[2][1] = 2
    assert (pc_done := hc.acked()) is False  # one outstanding record until BOTH acked
    peers[1][1] = peers[2][1] = 3
    assert peers[1][0].apply_pending() == 1 and peers[2][0].apply_pending() == 1
    assert hc.acked() is True


# --------------------------------------------------------------------------- V100 gate
class _VWin:
    def __init__(self, buf):
        self.b = bytearray(buf)

    def read(self, off, n):
        return bytes(self.b[off:off + n])

    def read_u32(self, off):
        return int.from_bytes(self.b[off:off + 4], "little")


def _v_shim(stamp):
    lay = ctl.ControlLayout(base=0, max_cells=16, n_peers=2)
    buf = bytearray(lay.end + 64)
    buf[0:4] = struct.pack("<I", 1)                                    # flag: record 1 in the inbox
    buf[lay.inbox_header + 8:lay.inbox_header + 12] = struct.pack("<I", ctl.KIND_COMMIT)
    buf[lay.inbox_header + 24:lay.inbox_header + 32] = ctl.write_stamp(stamp)
    applied = []
    shim = types.SimpleNamespace(
        win=_VWin(buf), cb=0, n_applied=0, stats={}, _inflight=None, _ctl_round=0, applies=applied,
        ctl={"inbox_flag": lay.inbox_flag, "inbox_header": lay.inbox_header,
             "inbox_cells": lay.inbox_cells, "max_cells": lay.max_cells},
        _finish_inflight=lambda: 0)
    shim._apply_one = lambda rnd=None: (applied.append(rnd), setattr(shim, "n_applied", shim.n_applied + 1), 1)[-1]
    shim._ctl_record_due = lambda rnd=None: vp.V100Peer._ctl_record_due(shim, rnd)
    return shim


def test_v100_holds_until_round_including_a_skip_jump():
    shim = _v_shim(4)
    for r in range(4):  # rounds 0..3: held -- not applied, not acked
        assert vp.V100Peer._apply_control(shim, r) == 0
        assert shim.applies == []
    shim._ctl_round = 3
    assert vp.V100Peer._ctl_ack_due(shim) is False     # a held record releases nothing
    shim._ctl_round = 4
    assert vp.V100Peer._ctl_ack_due(shim) is True      # due at its round: release like today
    # the host skipped this seat's rounds: round_no jumps past R -> the catch-up applies at once
    assert vp.V100Peer._apply_control(shim, 6) == 1
    assert shim.applies == [6]


# --------------------------------------------------------------------------- simulation
def _simulate(d: int):
    R = d                       # submit at round 0, flip stamped for the first not-yet-started round
    hc, peers, _fab = _world(R)
    assert _send(hc, stamp=R) == 1
    host_map = np.array(INIT, np.int32)
    flip_at = []
    for r in range(R + 3):
        if not flip_at and r >= R:  # host stub: its own edit lands at the head of round R
            host_map[0, 2] = P2_VAL
            flip_at.append(r)
        for p in (1, 2):            # peers: boundary BEFORE layer 0, then the round computes owners
            peers[p][1] = r
            peers[p][0].apply_pending()
        for e in range(EXPERTS):
            own = [bool(host_map[0, e] == H_VAL),
                   int(peers[1][0].tier_map.tier_of[0, e]) == P1_VAL,
                   int(peers[2][0].tier_map.tier_of[0, e]) == P2_VAL]
            assert sum(own) == 1, f"d={d} round={r} expert={e} owners={own}"
    assert flip_at == [R]
    return hc, peers


@pytest.mark.parametrize("d", [1, 4, 9])
def test_d_rounds_in_flight_every_expert_exactly_once(d):
    hc, peers = _simulate(d)
    assert hc.acked() is True                       # acks came exactly with the applications
    assert peers[1][0].stamp_late == 0 and peers[2][0].stamp_late == 0


# --------------------------------------------------------------------------- A1: kernel arm words
def peer_arm_request_decision(arm0, arm1, seq_ok, chunk_ok, rows_ok, cf_not_older_want, kind_is_prepare):
    """Python reference of the armed REQUEST path in ``layers/moe/formhp_csrc/formhp_xchg_kernels.cu`` (the layer-0 arm wait of
    ``formhp_xchg_peer_arm_wait_kernel``; positions are lines BELOW the kernel's definition line ``formhp_xchg_peer_arm_wait_kernel(``):
    header seq +54, chunk +58, rows +60, the control branch behind ``arm[0] >= 0ll`` +62..+73 -- ``prepare`` from header word 2 (+71)
    decides, SOFT_CTRL is set ONLY for a non-PREPARE record (+73). A blind arm (``arm[0] == -1``, the kernel's own "-1 = no control"
    convention) takes the whole control branch out. ``formhp_peer_ctrl_due`` (idle exit, +21/+32..+42) follows the SAME shape: watch only
    when ``arm[0] >= 0``."""
    if not seq_ok:
        return "PROTOCOL"
    if not chunk_ok:
        return "SOFT_CHUNKS"
    if not rows_ok:
        return "SOFT_ROWS"
    if arm0 >= 0 and cf_not_older_want and not kind_is_prepare:
        return "SOFT_CTRL"
    return "accept"


def _cu_lines():
    import pathlib

    q = pathlib.Path(__file__).resolve().parent
    while q != q.parent and not (q / "python/flliper").is_dir():
        q = q.parent
    cu = q / "python/flliper/srt/layers/moe/formhp_csrc/formhp_xchg_kernels.cu"
    return cu.read_text().splitlines()


def test_kernel_reference_is_pinned_to_the_cu():
    """The decision table must mirror the CURRENT kernel lines (the review demanded the pin; a drift makes this red)."""
    txt = _cu_lines()

    # nemochonk-1220 (dflash b13t): the pin is the kernel's OWN text -- lines counted from the kernel's definition line, not from the file's
    # top. Before, every edit ABOVE the kernel moved the absolute numbers (+1 LA12g A3, +14 m1x, +14 dflash b13 formhp_boot_floor) and turned
    # this red although the kernel text was unchanged; a drift INSIDE the kernel still turns it red (the review's demand).
    defs = [i for i, line in enumerate(txt) if line.startswith("formhp_xchg_peer_arm_wait_kernel(")]
    assert len(defs) == 1, f"the kernel's definition line must be there exactly once, found {len(defs)}"
    k0 = defs[0]

    def at(off, needle):
        n = k0 + off
        assert needle in txt[n], f"kernel line +{off} (file line {n + 1}): {txt[n]!r} lacks {needle!r}"

    at(22, "ctl_off >= 0ll")                            # the idle watch arms blind behind -1
    at(64, "arm != nullptr && arm[0] >= 0ll")           # the request-path control branch
    at(73, "kind == FORMHP_CTRL_KIND_PREPARE")
    at(75, "soft = FORMHP_PEER_SOFT_CTRL")
    # the table itself: a blind arm takes the held COMMIT out of the decline path, a flag arm declines it (mutant direction)
    assert peer_arm_request_decision(-1, 0, True, True, True, True, False) == "accept"
    assert peer_arm_request_decision(0, 0, True, True, True, True, False) == "SOFT_CTRL"
    assert peer_arm_request_decision(0, 0, True, True, True, True, True) == "accept"


def test_a1_3080_ctl_off_blinds_while_held():
    hc, peers, _ = _world(3)
    _send(hc, stamp=3)
    pc = peers[1][0]
    for r in range(3):
        peers[1][1] = r
        assert pc.ctl_off() == -1                       # held: arm blind, the rounds below R run
    peers[1][1] = 3
    assert pc.ctl_off() == pc.layout.inbox_flag         # due at R: the flag arming stands again
    assert pc.apply_pending() == 1                      # the boundary applied BEFORE the next arming
    assert pc.ctl_off() == pc.layout.inbox_flag         # applied -> nothing pending -> flag


def test_a2_decode_lane_wins_the_round_fn():
    pc = ctl.PeerControl.__new__(ctl.PeerControl)
    pc.round_fn = None
    rt_d = types.SimpleNamespace(_cursor=types.SimpleNamespace(round=4))
    rt_p = types.SimpleNamespace(_cursor=types.SimpleNamespace(round=9))
    fw.bind_round_fn(pc, rt_d)                       # both lane runtimes bind in their __init__ ...
    fw.bind_round_fn(pc, rt_p)
    assert pc.round_fn() == 9                        # ... without a rule the LAST binder (lane P) would win
    fw.bind_round_fn(pc, rt_d)                       # formhp_construct re-binds the decode lane after PeerLanes (:2671 ff.)
    assert pc.round_fn() == 4
    rt_d._cursor.round += 1                          # the decode rounds advance on D's cursor
    assert pc.round_fn() == 5                        # without the re-bind this reads 9/10 -- the mutant direction (red)


def test_a1_v100_arming_loop_never_stalls_below_round():
    shim = _v_shim(3)
    accepted, applied = [], []
    for r in range(6):                                  # round budget: 6 rounds for a stamp at R = 3
        vp.V100Peer._apply_control(shim, r)             # the boundary BEFORE the arm (loop head, :3147)
        off = vp.V100Peer._ctl_arm_off(shim, r)         # the arm line of _serve_loop (:3160)
        if off < 0:                                     # blind arm: the kernel only checks the request itself
            verdict = "accept"
        else:
            cf = shim.win.read_u32(shim.ctl["inbox_flag"])
            want = (shim.cb + shim.n_applied + 1) % (1 << 32)
            kind = shim.win.read_u32(shim.ctl["inbox_header"] + 8)
            verdict = peer_arm_request_decision(off, 0, True, True, True, cf >= want, kind == ctl.KIND_PREPARE)
        if verdict == "accept":
            accepted.append(r)
        if shim.applies and shim.applies[-1] not in applied:
            applied.append(shim.applies[-1])
    assert accepted == [0, 1, 2, 3, 4, 5]               # NO round declined: a flag-armed decline every round (mutant: keep the flag)
    # ... would stop this loop at the budget long before the stamp -> red here
    assert applied == [3]                               # applied exactly once, at round R, before that round's layer 0


# --------------------------------------------------------------------------- A4: skip is not late
def _v_full_shim(stamp):
    """A shim rich enough for the REAL ``V100Peer._apply_one`` COMMIT path (same window shape as _v_shim)."""
    lay = ctl.ControlLayout(base=0, max_cells=16, n_peers=2)
    buf = bytearray(lay.end + 64)
    hdr = struct.pack("<4I", 1, 1, ctl.KIND_COMMIT, 0) + b"\x00" * 8 + ctl.write_stamp(stamp)
    buf[0:4] = struct.pack("<I", 1)
    buf[lay.inbox_header:lay.inbox_header + 32] = hdr
    buf[lay.inbox_cells:lay.inbox_cells + 5 * 4] = struct.pack("<5i", 0, 2, 2, 3, -1)   # expert 2 -> tier 2, slot 3
    acks = []
    shim = types.SimpleNamespace(
        win=_VWin(buf), cb=0, n_applied=0, stats={}, _inflight=None, rank=1, acks=acks,
        ctl={"inbox_flag": lay.inbox_flag, "inbox_header": lay.inbox_header,
             "inbox_cells": lay.inbox_cells, "max_cells": lay.max_cells},
        tier=2, pf_tiers=(), g=types.SimpleNamespace(layers_per_round=1), n_experts=4,
        tier_of=np.zeros((1, 4), np.int64), slot_of=np.zeros((1, 4), np.int64), cpu_row=np.full((1, 4), -1, np.int64),
        _landed_by={}, ing=None, lib=types.SimpleNamespace(experts={0: [2]}), stream=None,
        _release_orphans=lambda job, keep=None: 0, _sync_g2l=lambda layers: None,
        _ack=lambda seq, fp_after, what, **kw: acks.append((seq, fp_after)))
    # einecode R3b: the COMMIT is two methods of the peer now (the ONE body of the old path and of the PeerControl hooks) -- the shim binds the real ones
    shim._commit_plan = lambda seq, cells, job: vp.V100Peer._commit_plan(shim, seq, cells, job)
    shim._commit_after = lambda plan: vp.V100Peer._commit_after(shim, plan)
    shim._map_moved = lambda: vp.V100Peer._map_moved(shim)
    return shim


def test_a4_skipped_rounds_count_skip_not_late():
    shim = _v_full_shim(4)
    shim._ctl_jumped_since_apply = True                      # the catch-up jumped from round 2 over R = 4 to round 6
    assert vp.V100Peer._apply_one(shim, 6) == 1
    assert shim.stats.get("stamp_skip") == 1 and shim.stats.get("stamp_late", 0) == 0
    assert shim._ctl_jumped_since_apply is False             # the marker belongs to ONE application
    assert shim.acks and shim.tier_of[0, 2] == 2             # applied + acked like any due record
    shim2 = _v_full_shim(3)                                  # no jump: round 5 RAN here without the record
    assert vp.V100Peer._apply_one(shim2, 5) == 1
    assert shim2.stats.get("stamp_late") == 1 and shim2.stats.get("stamp_skip", 0) == 0


# --------------------------------------------------------------------------- A3 follow-up: named renack (no republish)
def test_a3_renack_names_the_refusal_and_never_republishes(caplog):
    hc, peers, fab = _world(0)
    peers[1][0].round_fn = None                      # seat 0 has no round count -> refuses the stamped record
    assert hc.send(_cells(), _fp_after(), stamp=7) == 1
    pc1, pc2 = peers[1][0], peers[2][0]
    assert pc1.apply_pending() == 1                  # answered with the NACK word (ONE consumed pass); the map stays
    assert pc2.pending() is False                    # seat 1 still HOLDS the stamped record (round 0 < stamp 7)
    hc.__dict__["_acked_ok_n"] = hc.n_sent           # BOTH ack words are in (a NACK writes its flag too)
    caplog.set_level("INFO")
    with pytest.raises(ctl.FormhpControlError, match="refused by peer"):
        hc.verify()
    assert hc.n_sent == 1                            # NO republish: the stamped record stays the one outstanding
    assert hc.stamp_renack == 1                      # counted -- and the refusal is named, never silent
    assert "FORMHP-ROUND-STAMP renack" in caplog.text
    assert pc2.pending() is False                    # the other peer still holds the SAME stamped record 1
    peers[2][1] = 7                                  # its round arrives: that very record is due, unchanged
    assert pc2.pending() is True and pc2.pending_kind() == ctl.KIND_COMMIT
    assert ctl.tier_map_digest(pc1.tier_map) != hc.expected_fp   # the refusing peer never applied the cells


def test_a3_renack_is_not_a_divergence():
    hc, peers, _fab = _world(0)
    peers[1][0].round_fn = None                      # seat 0: no round count -> refuses the stamped COMMIT
    assert hc.send(_cells(), _fp_after(), stamp=7) == 1
    assert peers[1][0].apply_pending() == 1          # seat 0 answers with the NACK word
    hc.__dict__["_acked_ok_n"] = hc.n_sent
    with pytest.raises(ctl.FormhpControlError, match="refused by peer") as exc:
        hc.verify()
    assert isinstance(exc.value, ctl.FormhpControlError)
    assert not isinstance(exc.value, ctl.FormhpTierMapDivergence)   # named refusal -- NOT a fingerprint divergence


def test_a3_late_seat_renack_path():
    hc, peers, _fab = _world(0)
    hc.lazy_seats = frozenset({0})                   # seat 0 = pc1 = the peer WITHOUT round count (refuses)
    hc._late = {}                                    # _world skips HostControl.__init__: the late book starts empty
    peers[1][0].round_fn = None
    assert hc.send(_cells(), _fp_after(), stamp=7) == 1
    peers[2][1] = 7                                  # the non-lazy seat (pc2) is due at round 7: apply + ack
    assert peers[2][0].apply_pending() == 1
    assert hc.verify() is True                       # pc2 matched; pc1 (lazy, ack still out) is noted late
    assert 0 in hc._late and hc.__dict__["_stamp_slot"] is not None
    assert peers[1][0].apply_pending() == 1          # the late seat answers NOW -- with the NACK word
    hc.__dict__["_acked_ok_n"] = hc.n_sent           # both ack flags are in (the NACK wrote its flag too)
    with pytest.raises(ctl.FormhpControlError, match="refused by peer"):
        hc._check_late()                             # the late NACK: the SAME named refusal
    assert hc.n_sent == 1                            # STILL one record in flight: the refusal does not republish
    assert hc.stamp_renack == 1


def test_a3_unstamped_commit_nack_keeps_the_old_handling():
    hc, peers, _fab = _world(0)
    pc1 = peers[1][0]
    assert hc.send(_cells(), _fp_after()) == 1       # stamp=0: today's immediate record (header tail stays zero)
    assert hc.__dict__.get("_stamp_slot") is None    # unstamped: nothing for the renack path to name from
    assert hc._stamp_nack_refused(1, hc.n_sent) is False   # the helper does not engage without a stamped slot
    pc1._nack(1)                                     # seat 0 refuses the unstamped COMMIT (the V100-seat way)
    hc.__dict__["_acked_ok_n"] = hc.n_sent
    with pytest.raises(ctl.FormhpTierMapDivergence, match="REFUSED a COMMIT"):
        hc.verify()                                  # today's handling stands: the named divergence with the NACK note
    assert getattr(hc, "stamp_renack", 0) == 0       # ... and the renack counter stayed untouched


# --------------------------------------------------------------------------- A3: what the review asked for
def _a3_refused_world(stamp):
    """Host + the refusing seat 0 (round_fn None) + seat 1 that applies at the stamped round."""
    hc, peers, _fab = _world(0)
    peers[1][0].round_fn = None                      # seat 0 has no round count -> it refuses the stamped COMMIT
    assert hc.send(_cells(), _fp_after(), stamp=stamp) == 1
    return hc, peers


def test_a3_refusal_message_names_applied_and_missing_peers():
    class _Shadow:                                    # Auflage 4: the SHADOW evidence is written BEFORE the raise
        def __init__(self):
            self.calls = []

        def on_divergence(self, n, peer, got, expected):
            self.calls.append((n, peer, got, expected))

    hc, peers = _a3_refused_world(7)
    stub = _Shadow()
    hc.shadow = stub
    assert peers[1][0].apply_pending() == 1           # seat 0 answers with the NACK word (detail: stamp, 0, 0, 0)
    assert hc.verify(block=False) is False            # the REAL flow: pc2 has not acked yet -> False, no verdict, no shortcut
    peers[2][1] = 7
    assert peers[2][0].apply_pending() == 1           # pc2 applies the stamped record and acks -- now the acks are all in
    with pytest.raises(ctl.FormhpStampRefused,
                       match=r"peer\(s\) 2 applied the stamped record, peer\(s\) 1 did not") as exc:
        hc.verify(block=False)
    assert "no round count" in str(exc.value)         # Auflage 2: the message names WHAT diverged, truthfully
    assert len(stub.calls) == 1                       # Auflage 4: FORMHP-CONTROL SHADOW wrote its evidence before the raise
    assert hc.stamp_renack == 1


def test_a3_refusal_is_named_once_not_every_round():
    hc, peers = _a3_refused_world(7)
    assert peers[1][0].apply_pending() == 1
    peers[2][1] = 7
    assert peers[2][0].apply_pending() == 1
    with pytest.raises(ctl.FormhpStampRefused):
        hc.verify()
    assert hc.verify() is True                        # Auflage 1: the refusal was named ONCE -- later rounds stand again (M1)
    assert hc.stamp_renack == 1                       # counted once, not once per round


def test_a3_no_round_detail_gives_the_fatal_stamp_class():
    hc, peers, _fab = _world(0)
    assert hc.send(_cells(), _fp_after(), stamp=5) == 1
    peers[2][1] = 5
    assert peers[2][0].apply_pending() == 1            # pc2 applies + acks
    peers[1][0]._nack(1, (5 & 0xFFFF, 0, 0, 0))        # Auflage 3: the no-round-count shape (stamp's low 16 bits, then zeros)
    hc.__dict__["_acked_ok_n"] = hc.n_sent
    with pytest.raises(ctl.FormhpStampRefused, match="no round count") as exc:
        hc.verify()
    assert isinstance(exc.value, ctl.FormhpControlError)
    assert hc.stamp_renack == 1


def test_a3_room_nack_on_stamped_commit_keeps_old_handling_with_hint():
    hc, peers, _fab = _world(0)
    assert hc.send(_cells(), _fp_after(), stamp=5) == 1
    peers[2][1] = 5
    assert peers[2][0].apply_pending() == 1
    peers[1][0]._nack(1, (0, 2, 4, 3))                 # the V100 refused for ROOM: detail = layer/expert/cap/held
    hc.__dict__["_acked_ok_n"] = hc.n_sent
    with pytest.raises(ctl.FormhpTierMapDivergence) as exc:
        hc.verify()
    msg = str(exc.value)
    assert "REFUSED a COMMIT" in msg                                   # today's handling stands (M4 red: it would name the stamp class)
    assert "NACK of a stamped COMMIT, detail=0/2/4/3" in msg           # plus the stamped hint ONLY
    assert getattr(hc, "stamp_renack", 0) == 0                         # the refusal counter stayed untouched here
    nack = hc.take_nacks()[-1]
    assert nack["capacity"] == 4 and nack["held"] == 3                 # noted the way _note_nack notes a room refusal


def test_a3_slot_and_compare_share_the_n_sent_unit():
    hc, peers, _fab = _world(0)
    hc.counter_base = 7                                # Auflage 6: production runs counter_base=0 -- the unit bug hides there
    peers[1][0].counter_base = 7
    peers[2][0].counter_base = 7
    peers[1][0].round_fn = None
    assert hc.send(_cells(), _fp_after(), stamp=7) == 1                # header + flags ride want = counter_base + n_sent = 8
    assert hc.__dict__["_stamp_slot"]["seq"] == hc.n_sent              # the slot stores n_sent, not counter_base + n_sent
    assert peers[1][0].apply_pending() == 1                            # seat 0 answers with the NACK word
    peers[2][1] = 7
    assert peers[2][0].apply_pending() == 1
    hc.__dict__["_acked_ok_n"] = hc.n_sent
    with pytest.raises(ctl.FormhpStampRefused, match="refused by peer 1"):
        hc.verify()                                                    # OLD unit mismatch: helper saw 8 vs 1 -> silent fall-through


def test_a3_late_refusal_books_then_raises_and_clears_the_seat():
    hc, peers, _fab = _world(0)
    hc.lazy_seats = frozenset({0})
    hc._late = {}
    peers[1][0].round_fn = None
    assert hc.send(_cells(), _fp_after(), stamp=7) == 1
    peers[2][1] = 7
    assert peers[2][0].apply_pending() == 1
    assert hc.verify() is True
    assert 0 in hc._late
    assert peers[1][0].apply_pending() == 1                            # the late seat answers NOW -- with the NACK word
    with pytest.raises(ctl.FormhpStampRefused, match="no round count"):
        hc._check_late()
    assert hc._late == {}                                              # Auflage 5: the seat is cleared AFTER booking + raise
    assert hc.stamp_renack == 1
    hc._check_late()                                                   # named ONCE: the next check stays quiet
    assert hc.stamp_renack == 1


def test_pf2b_host_send_passes_the_fatal_refusal_through():
    """Auflage 5: host_send turns refusals into 'not now' -- the FATAL classes go through instead."""
    from flliper.srt import formhp_pf2b_order as po

    class _Ctl:
        def __init__(self, exc):
            self.exc, self.sent = exc, 0

        def preflight(self, n_cells, kind=ctl.KIND_COMMIT):
            return None

        def send(self, cells, fp, *, kind=0, job=0, stamp=0):
            self.sent += 1
            raise self.exc

    with pytest.raises(ctl.FormhpStampRefused):
        po.host_send(_Ctl(ctl.FormhpStampRefused("stamped COMMIT 1 refused")), _tm(), po.OP_ARM, 0, _cells())
    why, job = po.host_send(_Ctl(ctl.FormhpControlError("table record not acked")), _tm(), po.OP_LEND, 0, _cells())
    assert why.startswith("FormhpControlError:") and job == -1         # the ordinary refusal stays "not now"


# --------------------------------------------------------------------------- mutants (named)
def test_mutants_are_named_and_red_or_green():
    # M1 stamp_due ignoring the stamp -> the simulation above double-counts rounds [1, R):
    assert ctl.stamp_due(5, 1) == (False, False)
    # M2/M3 a peer that does not hold -> same double-count; checked by the simulation.
    # M6 a held record reading due to the lane / idle gate:
    hc, peers, _ = _world(4)
    _send(hc, stamp=4)
    peers[1][1] = 2
    assert peers[1][0].pending_holds_rounds() is False   # held: holds NO round and is not due
    peers[1][1] = 4
    assert peers[1][0].pending_holds_rounds() is True    # due at R again: the old rule stands
    # M4 non-COMMIT stamps refused anyway:
    hc4, *_ = _world(2)
    with pytest.raises(ctl.FormhpControlError):
        hc4.send(_cells(), _fp_after(), kind=ctl.KIND_LAND, stamp=2)
    # M5 the late case counted:
    hc5, peers5, _ = _world(1)
    _send(hc5, stamp=1)
    peers5[1][1] = 5
    assert peers5[1][0].apply_pending() == 1
    assert peers5[1][0].stamp_late == 1


# --------------------------------------------------------------------------- A3 re-check (review): _check_late is separate ifs, not an elif chain
def test_a3_recheck_late_unstamped_commit_nack_keeps_the_old_divergence():
    hc, peers, _fab = _world(0)
    hc.lazy_seats = frozenset({0})
    hc._late = {}
    assert hc.send(_cells(), _fp_after()) == 1                     # stamp=0: today's immediate record
    peers[2][0].apply_pending()
    assert hc.verify() is True                                     # pc2 matched; the lazy seat 0 is noted late
    assert 0 in hc._late
    peers[1][0]._nack(1)                                           # the late seat refuses the UNSTAMPED COMMIT (V100 way)
    with pytest.raises(ctl.FormhpTierMapDivergence, match="late ack"):
        hc._check_late()                                           # the old verdict (the elif chain used to swallow it)
    assert hc._late == {} and getattr(hc, "stamp_renack", 0) == 0


def test_a3_recheck_late_room_nack_on_stamped_commit_keeps_the_old_divergence_with_the_hint():
    hc, peers, _fab = _world(0)
    hc.lazy_seats = frozenset({0})
    hc._late = {}
    peers[1][0].round_fn = None
    assert hc.send(_cells(), _fp_after(), stamp=5) == 1
    peers[2][1] = 5
    assert peers[2][0].apply_pending() == 1
    assert hc.verify() is True and 0 in hc._late
    peers[1][0]._nack(1, (0, 2, 4, 3))                             # the V100 refused for ROOM (detail = layer / expert / cap / held)
    with pytest.raises(ctl.FormhpTierMapDivergence, match="NACK of a stamped COMMIT, detail=0/2/4/3"):
        hc._check_late()
    assert hc._late == {} and getattr(hc, "stamp_renack", 0) == 0  # not the fatal stamp class: nothing counted as a renack
