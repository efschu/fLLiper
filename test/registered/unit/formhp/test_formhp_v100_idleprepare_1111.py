# SPDX-License-Identifier: Apache-2.0
"""formhp-v100ack-1111: a PENDING PREPARE is an occasion of the idle armed spin itself (second opt-in bit of arm[1]).

Befund (boot 4, peer-r3-1111_010743.log): the Leihe for the prefill was refused because the cascade's PREPARE record was not acked; the two
V100 seats were open. Record 489 landed, record 490 (PREPARE, Job 84) was applied only ~4.5 s later, while the same jobs
before took 83-92 ms. Cause: the idle spin left only on COMMIT / LAND (``kind_holds_rounds``); a PREPARE waited for the NEXT REQUEST.

Fix: bit ``FORMHP_PEER_ARM_PREPARE_SHIFT`` (33) of arm[1], beside the event bit 32. With BOTH bits armed the idle spin takes ANY pending record
(incl_prepare); without bit 33 the old rule holds byte-for-byte. Only the V100 arms bit 33 -- when the capability is in the library, the switch
``FLLIPER_FORMHP_V100_IDLE_PREPARE`` is on, no job is in flight and the R2 brake did not suppress this record. The running round and the request
path are unchanged: there a PREPARE stays no reason to decline.

(1) KERNEL: with bit 33 armed, a published PREPARE leaves the idle spin by EVENT -- ack within 0.3 s, no request, the job starts on arrival
(2) WITHOUT bit 33 (old state: the 3080s, switch off, library without the symbol) the spin keeps waiting for the next request
(3) MUTANT (``-DFORMHP_PEER_ARM_PREPARE_MUTANT=1``: the kernel ignores bit 33): the same round goes red -- the bit itself is what releases
(4) PYTHON: ``_arm_want()`` carries bit 33 exactly when capability + switch + idle state hold; bit 32 stays independent
(5) PYTHON: the ACK-EVENT branch names a PREPARE exit with ``FORMHP-V100-PREPARE-EVENT`` (seen/applied around ``_apply_control``, the same CLOCK
    as the ACK-TS) and counts ``prepare_event``
(6) constants: bit 33 in the kernel source == the parsed constants; the peer loader reads ``formhp_peer_idle_prepare_bit``
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_ackfrist_1107 as af  # noqa: E402
import test_formhp_ackrel_1028 as ar  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from test_formhp_peerpipe_1026 import fabric_window_pointers, psim, world  # noqa: E402,F401

CSRC = os.path.join(af.MOE, "formhp_csrc")


def _build_sim(tmp_path_factory, tag, *defs):
    """One host-sim build of the exchange kernels -- the ``psim`` fixture's recipe plus mutant -D flags (SIM_DEFS)."""
    out = str(tmp_path_factory.mktemp(tag) / "libformhp_xchg_sim.so")
    cmd = ["make", "-C", CSRC, f"SIM_SO={out}"] + [f"SIM_DEFS={d}" for d in defs] + [out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    pg.check_abi(lib)
    vp = ctypes.c_void_p
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, ctypes.c_int32, ctypes.c_int32, vp, vp, ctypes.c_int32]
    lib._sim_path = out
    return lib


@pytest.fixture(scope="module")
def sim_mut(tmp_path_factory):
    return _build_sim(tmp_path_factory, "psim_mut", "-DFORMHP_PEER_ARM_PREPARE_MUTANT=1")


def _arm_both_bits(lib, grs):
    """Event bit via the runtime's own rule, bit 33 on top -- what V100Peer._arm_want() delivers when capability + switch + idle state hold."""
    ev = pg.idle_ctrl_event_of(lib)
    assert ev == (pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC)
    for gr in grs.values():
        gr.idle_ctrl_event = ev
        base = gr._arm_words

        def words(_b=base):
            off, want, hdr = _b()
            return off, want | (1 << 33), hdr

        gr._arm_words = words


def _prepare_event_round(lib, make_world):
    """Idle + armed, THEN a PREPARE published: the peers must leave their spins on the record itself (exit counted, ack < 0.3 s, job started)."""
    w = make_world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(lib, w)
    parts = w.world.host
    planes = {}
    for r, peer in w.world.peers.items():
        planes[r] = peer.control.data = pp._DonePrepare()
    _arm_both_bits(lib, grs)
    w.forward(3)
    w.forward(3)  # every peer is armed for the next round (both bits in the arm word)
    fp = fc.tier_map_digest(w.world.tier_maps["host"])
    parts.control.send(np.zeros((1, fc.CELL_WORDS), dtype=np.int32), fp, kind=fc.KIND_PREPARE, job=7)
    t0 = time.monotonic()
    ok = ar._acked_within(parts, 0.3)
    dt = time.monotonic() - t0
    exits = all(getattr(g, "idle_ctrl_events", 0) >= 1 for g in grs.values())
    jobs = all(planes[r].jobs for r in planes)
    assert dt < 0.3 and ok and exits and jobs, (dt, ok, exits, jobs)
    w.forward(3)  # the rounds after the event stay exact
    assert not w.world.errors
    w.close()


def test_a_pending_prepare_with_the_second_bit_leaves_the_idle_spin_by_event(psim, world, fabric_window_pointers):
    """Boot 4: record 490 waited ~4.5 s for the next request. With bit 33 armed the idle spin leaves on the PREPARE itself -- no request, no tick."""
    _prepare_event_round(psim, world)


def test_b_without_the_second_bit_a_pending_prepare_keeps_the_spin(psim, world, fabric_window_pointers):
    """Without bit 33 the old rule holds byte-for-byte (the 3080s never set the bit; neither a disabled switch nor a library without the symbol):
    the PREPARE waits for the next request -- the same shape ``test_formhp_ackevent_1107.test_a_prepare_pending_does_not_leave_the_idle_spin``
    pins for the plain event bit."""
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    ev = pg.idle_ctrl_event_of(psim)
    for gr in grs.values():
        gr.idle_ctrl_event = ev  # bit 32 only: exactly what pg._arm_words() delivers on its own
    parts = w.world.host
    for r, peer in w.world.peers.items():
        peer.control.data = pp._DonePrepare()
    w.forward(3)
    w.forward(3)
    fp = fc.tier_map_digest(w.world.tier_maps["host"])
    parts.control.send(np.zeros((1, fc.CELL_WORDS), dtype=np.int32), fp, kind=fc.KIND_PREPARE, job=7)
    time.sleep(0.2)  # many probe periods: a spin that left on the PREPARE would have acked by now
    assert not parts.control.acked(), "without bit 33 the PREPARE must wait for the next request (the old rule)"
    assert all(getattr(g, "idle_ctrl_events", 0) == 0 for g in grs.values())
    w.forward(3)  # the armed graphs serve the request WITH the PREPARE pending (unchanged request path)
    w.forward(3)
    assert parts.control.acked() and not w.world.errors
    w.close()


def test_c_the_mutant_that_ignores_the_bit_is_red(psim, sim_mut, world, fabric_window_pointers):
    """MUTANT "the kernel ignores bit 33" (-DFORMHP_PEER_ARM_PREPARE_MUTANT=1): the SAME round that passes on the real sim goes red on the mutant
    build -- the second bit itself is what releases the idle spin. (Checks list-style, in the manner of test_formhp_spinwait_1110.)"""
    bad = []
    for tag, lib in (("real", psim), ("mutant", sim_mut)):
        try:
            _prepare_event_round(lib, world)
        except AssertionError as exc:
            bad.append((tag, str(exc)))
    assert not [b for b in bad if b[0] == "real"], f"the real sim must ack the PREPARE while idle: {bad}"
    assert [b[0] for b in bad] == ["mutant"], "the mutant (kernel ignores bit 33) must NOT ack the PREPARE while idle"


# ---------------------------------------------------------------------------------------------------------------- V100 python side
def _peer(kernel_event=True, prep_cap=33, inflight=None):
    p = af._v100(inflight=inflight)
    p.K.idle_ctrl_event = (pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC) if kernel_event else None
    p.K.idle_prepare_bit = prep_cap
    return p


def test_d_arm_word_carries_both_bits_only_in_the_idle_state(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_V100_IDLE_PREPARE", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)
    assert _peer()._arm_want() == 1 | (1 << 32) | (1 << 33), "capability + switch + idle: both bits"
    assert _peer(prep_cap=None)._arm_want() == 1 | (1 << 32), "a library without the second bit: only the event bit"
    assert _peer(kernel_event=False)._arm_want() == 1, "no event capability: no bits at all"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_IDLE_PREPARE", "0")
    assert _peer()._arm_want() == 1 | (1 << 32), "the PREPARE switch only lowers bit 33"
    monkeypatch.setenv("FLLIPER_FORMHP_V100_IDLE_PREPARE", "1")
    busy = _peer(inflight=(1, af.FP, types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: False))))
    assert busy._arm_want() == 1, "a swap job in flight: its record is the outstanding one, nothing new can be pending"
    p = _peer()
    p._ev_suppress_want = 1  # the R2 brake: the same pending record twice without application
    assert p._arm_want() == 1, "the loop brake cuts BOTH bits for this record"
    p.n_applied += 1
    assert p._arm_want() == 2 | (1 << 32) | (1 << 33), "a new wanted record (2): the bits are back"


def test_e_the_ack_event_branch_names_a_prepare_exit(monkeypatch):
    import struct

    P = af.P
    lines = []
    monkeypatch.setattr(P, "log", lambda m: lines.append(m))
    p = af._v100()
    assert p._note_pending_prepare(1) is None, "nothing pending: no line"
    p.win.put(af.CTL["inbox_header"], struct.pack("<4I", 1, 0, P.KIND_PREPARE, 0))
    p.win.put(af.CTL["inbox_flag"], struct.pack("<I", 1))
    t_seen = p._note_pending_prepare(1)
    assert isinstance(t_seen, float)
    p._log_prepare_event(1, t_seen)                      # the line is written AFTER the boundary's apply (the branch calls _apply_control in between)
    assert p.stats["prepare_event"] == 1
    line = lines[-1]
    assert line.startswith("FORMHP-V100-PREPARE-EVENT rank=3 seat=? record=1")
    seen = float(line.split("seen=")[1].split()[0])
    applied_at = float(line.split("applied=")[1].split()[0])
    assert applied_at >= seen > 0.0 and "no host tick" in line and t_seen <= applied_at
    # COMMIT keeps the plain ACK-EVENT line: the PREPARE line fires only for a pending PREPARE
    q = af._v100(P.KIND_COMMIT)
    assert q._note_pending_prepare(1) is None and len(lines) == 1
    r = af._v100(P.KIND_PREPARE, inflight=(1, af.FP, types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: False))))
    assert r._note_pending_prepare(1) is None, "a job in flight: the completion releases, not the inbox"


def test_f_constants_and_the_loader_symbol_match_the_kernel_source():
    src = open(os.path.join(CSRC, "formhp_xchg_kernels.cu")).read()
    assert "#define FORMHP_PEER_ARM_PREPARE_SHIFT 33\n" in src
    assert "#define FORMHP_PEER_ARM_EVENT_SHIFT 32\n" in src
    K = af.P.protocol_constants()
    assert K["FORMHP_PEER_ARM_PREPARE_SHIFT"] == 33 and pg.ARM_EVENT_SHIFT == K["FORMHP_PEER_ARM_EVENT_SHIFT"] == 32
    pysrc = open(os.path.join(af.MOE, "formhp_v100_peer.py")).read()
    assert "formhp_peer_idle_prepare_bit" in pysrc and "idle_prepare_bit" in pysrc
    assert "FLLIPER_FORMHP_V100_IDLE_PREPARE" in pysrc


def test_g_the_ack_event_branch_stamps_seen_before_and_applied_after_the_boundary_apply():
    import inspect

    src = inspect.getsource(af.P.V100Peer._serve_loop) if hasattr(af.P.V100Peer, "_serve_loop") else inspect.getsource(af.P.V100Peer)
    i_note = src.index("self._note_pending_prepare(rec)")
    i_apply = src.index("self._apply_control(round_no)", i_note)
    i_log = src.index("self._log_prepare_event(rec, t_prep)", i_apply)
    assert i_note < i_apply < i_log
