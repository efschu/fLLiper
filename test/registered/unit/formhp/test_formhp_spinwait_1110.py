# SPDX-License-Identifier: Apache-2.0
"""formhp-spinwait-1110 (E2'): the peer's in-round wait for a request is a stream
MEMOP on one parity bit of the request flag, not a kernel that spins while the host computes its attention.

The graph cannot bake the wait value (round in VRAM) but can bake one bit of it: M = max_uses_per_window = 2^j * odd flips bit j of the flag per
window; with L (layers_per_round) even the round term vanishes and the bit depends on the layer only. The wait kernel behind the memop node keeps
its loop (fresh read, deadline, abort mirror, header) as the net, so a node that lets go early costs a spin and nothing else. The danger is a
node that never lets go (a dry replay, an abort): the host's PeerWaitRelease flips the bit.

Pinned here (CPU only, one file, plain pytest, never -n):
  * the bit arithmetic of the real C function (formhp_peerwait_memop_bit over the host simulation) against the protocol's own slot_use, for several
    M / L / counter bases, every layer, rounds 0..40: the node's condition is FALSE on the previous window's flag and TRUE on this window's;
  * the refusals by reason code (L odd, M 0, layer out of range); MUTANT "wrong bit" (build with -DFORMHP_PEERWAIT_BIT_MUTANT) is red;
  * the launcher switch and the named fallback lines (no CUDA, no entry, switch off, driver says no);
  * the source: both in-round wait launchers queue the node in front of the kernel, the arm wait and the V100 files do not; MUTANT "spin instead
    of memop" (the node call removed) is red;
  * PeerWaitRelease against a simulated memop (a thread that waits for the bit): without a release it hangs, begin() lets it go, end() puts the
    word back unless a newer one was written, a flip of the WRONG bit leaves it hanging; the _mirror_store hook begins / ends it;
  * the CUDA source compiles for sm_86 / sm_120 (nvcc, -Xptxas -Werror), no GPU.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import re
import shutil
import subprocess
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe import formhp_exchange as ex
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CSRC = ops.CSRC_DIR
XCHG_SRC = os.path.join(CSRC, "formhp_xchg_kernels.cu")
MOE = os.path.dirname(CSRC)
M32 = (1 << 32) - 1


def _build(tmp_path_factory, name, defs=""):
    out = str(tmp_path_factory.mktemp(name) / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", CSRC, f"SIM_SO={out}", f"SIM_DEFS={defs}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_peerwait_memop_bit.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32),
                                              ctypes.POINTER(ctypes.c_uint32)]
    lib.formhp_peerwait_memop_bit.restype = ctypes.c_int
    return lib


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _build(tmp_path_factory, "spinwait_sim")


@pytest.fixture(scope="module")
def sim_mutant(tmp_path_factory):
    return _build(tmp_path_factory, "spinwait_mut", "-DFORMHP_PEERWAIT_BIT_MUTANT=1")


def bit_of(lib, base, L, M, layer):
    v, m = ctypes.c_uint32(), ctypes.c_uint32()
    rc = lib.formhp_peerwait_memop_bit(base, L, M, layer, ctypes.byref(v), ctypes.byref(m))
    return rc, v.value, m.value


def satisfied(flag, value, mode):
    """The driver's condition: AND = (flag & value) != 0, NOR = ~(flag | value) != 0 (32 bit)."""
    flag &= M32
    if mode == 2:
        return (flag & value) != 0
    assert mode == 3
    return ((~(flag | value)) & M32) != 0


def geometry(L, M, base_unused=0):
    return ex.FormhpExchangeGeometry(host_rank=0, peers=(1, 2), layers_per_round=L, max_uses_per_window=M, window_bytes=1 << 24)


CASES = [(64, 48), (64, 64), (32, 48), (192, 48), (2, 2), (64, 2), (1, 64)]  # (M, L)
BASES = [0, 1, 777, 0x7FFFFFC0, 0xFFFFFF00, 0xDEADBEEF]


def _check_all(lib):
    bad = []
    for M, L in CASES:
        g = geometry(L, M)
        for base in BASES:
            for layer in range(L):
                rc, v, m = bit_of(lib, base, L, M, layer)
                if rc != 0:
                    bad.append(("rc", M, L, base, layer, rc))
                    continue
                for r in range(0, 41):
                    use = (base + g.slot_use(r, layer, 0)) & M32
                    prev_w = r * L + layer - 1
                    prev = (base + prev_w * M + 1) & M32 if prev_w >= 0 else (base + 0) & M32  # the flag before the very first window
                    if not satisfied(use, v, m):
                        bad.append(("this window not satisfied", M, L, base, layer, r))
                    if prev_w >= 0 and satisfied(prev, v, m):
                        bad.append(("previous window satisfies", M, L, base, layer, r))
    return bad


def test_bit_arithmetic_matches_the_protocol_for_every_layer_and_round(sim):
    bad = _check_all(sim)
    assert not bad, bad[:5]


def test_mutant_wrong_bit_is_red(sim_mutant):
    """MUTANT "Bit falsch": the neighbouring bit does not flip per window -- the property check must catch it."""
    assert _check_all(sim_mutant)


def test_reason_codes(sim):
    assert bit_of(sim, 0, 48, 0, 0)[0] == 1          # M = 0
    assert bit_of(sim, 0, 47, 64, 0)[0] == 2         # L odd: the round decides the bit
    assert bit_of(sim, 0, 0, 64, 0)[0] == 3          # L = 0
    assert bit_of(sim, 0, 48, 64, 48)[0] == 4        # layer out of range
    assert bit_of(sim, 0, 48, 64, -1)[0] == 4
    assert bit_of(sim, 0, 48, 64, 47)[0] == 0
    assert bit_of(sim, 0, 48, 64, 0)[2] == 3 and bit_of(sim, 0, 48, 64, 0)[1] == (~(1 << 6)) & M32
    assert bit_of(sim, 0, 48, 64, 1)[2] == 2 and bit_of(sim, 0, 48, 64, 1)[1] == (1 << 6)  # layer 1: use0 = 65 -> bit 6 set -> AND


# -- the launcher switch and its named fallbacks ----------------------------------------------------------------------------------------
def _ep(L=48, M=64, base=5):
    ep = pg.PeerEndpointC()
    ep.counter_base, ep.layers_per_round, ep.max_uses_per_window = base, L, M
    return ep


def _fake_lib(rc, why):
    calls = []

    def enable(dev, win, base, L, M, on, buf, n):
        calls.append((dev, base, L, M, on))
        buf.value = why.encode()
        return rc

    return types.SimpleNamespace(formhp_xchg_peerwait_memop_enable=enable), calls


def test_setup_names_every_fallback(monkeypatch):
    k_none = types.SimpleNamespace()
    assert pg.peerwait_memop_setup(k_none, _ep(), torch.device("cpu")) == (False, "no CUDA device (host simulation)")
    dev = types.SimpleNamespace(type="cuda", index=0)
    on, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=types.SimpleNamespace()), _ep(), dev)
    assert not on and "without formhp_xchg_peerwait_memop_enable" in why
    lib, calls = _fake_lib(2, "layers_per_round is odd: the round would decide the parity bit")
    on, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=lib), _ep(L=47), dev)
    assert not on and "odd" in why and calls[-1][:4] == (0, 5, 47, 64) and calls[-1][4] == 1
    lib, calls = _fake_lib(6, "CAN_USE_STREAM_WAIT_VALUE_NOR = 0 on this device")
    on, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=lib), _ep(), dev)
    assert not on and "NOR = 0" in why
    lib, calls = _fake_lib(0, "CAN_USE_STREAM_WAIT_VALUE_NOR = 1, L even")
    on, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=lib), _ep(), dev)
    assert on and calls[-1][4] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", "0")
    lib, calls = _fake_lib(0x100, "switched off (FLLIPER_FORMHP_PEERWAIT_MEMOP=0)")
    on, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=lib), _ep(), dev)
    assert not on and calls[-1][4] == 0  # the library is told "off", and it names it


def test_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", raising=False)
    assert pg.peerwait_memop_switch() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", "0")
    assert pg.peerwait_memop_switch() is False


def test_state_reader_names_a_driver_refusal():
    def state(out, n):
        out[0], out[1], out[2] = 0, 3, ctypes.c_uint64(-719 & ((1 << 64) - 1)).value
        return 3

    lib = types.SimpleNamespace(formhp_xchg_peerwait_memop_state=state)
    assert pg.peerwait_memop_state(types.SimpleNamespace(lib=lib)) == (0, 3, -719)
    assert pg.peerwait_memop_state(types.SimpleNamespace(lib=types.SimpleNamespace())) is None


def test_release_values_are_older_than_the_next_use_and_satisfy_either_parity():
    """The two words the release alternates (U and U - M) never reach the next use (so no wait loop takes them for a request) and cover both
    parities of the bit the node waits for -- for M = 2^j * odd, every layer, a window of rounds, wrapping counters."""
    for M, L in CASES:
        j = (M & -M).bit_length() - 1
        for base in BASES:
            for w in range(0, 3 * L):
                U = (base + w * M + 1) & M32
                nxt = (U + M) & M32
                for v in (U, (U - M) & M32):
                    assert ((v - nxt) & M32) >= 0x80000000, (M, L, base, w)  # serial: older than the next use
                assert ((U >> j) & 1) != (((U - M) & M32) >> j) & 1         # both parities are offered


# -- the source: where the node sits ---------------------------------------------------------------------------------------------------
def _launcher_body(src, name):
    m = re.search(r"cudaError_t " + name + r"\(.*?\n\}\n", src, re.S)
    assert m, name
    return m.group(0)


def _source_ok(src):
    """True when the plain and the classify-folded wait launchers queue the node BEFORE their kernel and the arm wait / puts do not."""
    for name, kern in (("formhp_xchg_launch_peer_wait", "formhp_xchg_peer_wait_kernel"), ("formhp_xchg_launch_peer_wait_cls", "formhp_xchg_peer_wait_cls_kernel")):
        b = _launcher_body(src, name)
        i, k = b.find("peerwait_memop_node(ep, layer, stream, 0)"), b.find(kern + "<<<")
        if i < 0 or k < 0 or i > k:
            return False
    if "peerwait_memop_node" in _launcher_body(src, "formhp_xchg_launch_peer_put"):
        return False
    b = _launcher_body(src, "formhp_xchg_launch_peer_arm_wait")   # the pre-armed idle wait: the node too (the loop that burned between the rounds)
    i, k = b.find("peerwait_memop_node(ep, layer, stream, 1)"), b.find("formhp_xchg_peer_arm_wait_kernel<<<")
    if i < 0 or k < 0 or i > k:
        return False
    return True


def test_launchers_queue_the_node_in_front_of_the_wait_kernels():
    assert _source_ok(open(XCHG_SRC).read())


def test_mutant_spin_instead_of_memop_is_red():
    """MUTANT "Spin statt Memop": the node call removed from the plain wait launcher."""
    src = open(XCHG_SRC).read()
    assert not _source_ok(src.replace("    peerwait_memop_node(ep, layer, stream, 0);  // formhp-spinwait-1110 (E2'): the event wait, then the kernel's loop as the net\n", ""))
    assert not _source_ok(src.replace("    peerwait_memop_node(ep, layer, stream, 0);  // formhp-spinwait-1110 (E2')\n", ""))
    assert not _source_ok(src.replace("    peerwait_memop_node(ep, layer, stream, 1);\n    formhp_xchg_peer_arm_wait_kernel<<<", "    formhp_xchg_peer_arm_wait_kernel<<<"))   # the idle arm wait


def test_wait_kernels_keep_their_loops_as_the_net():
    src = open(XCHG_SRC).read()
    core = src[src.index("formhp_peer_wait_core("):src.index("formhp_xchg_peer_wait_kernel(")]
    assert "formhp_flag_reached(flag, use, &v)" in core and "ep.deadline_ns" in core and "formhp_peer_mirror_hard" in core


def test_no_wait_kernel_copy_is_left_in_a_v100_file():
    """The rule 10.11.: the V100 peers run the common launchers + the common memop module and the common piece wait --
    git grep wait_pf over the formhp_v100_* files is 0, and nothing of the phase / FLUSH node is restated there."""
    for f in os.listdir(MOE):
        if f.startswith("formhp_v100_") and f.endswith(".py"):
            src = open(os.path.join(MOE, f)).read()
            assert "wait_pf" not in src, f
    v = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    for gone in ("def pf_phase_choice", "def _pf_flush_memop", "def _pf_can_flush", "PF_PHASES = {", "CU_STREAM_WAIT_VALUE_FLUSH ="):
        assert gone not in v, gone
    assert "self.pfk.wait_piece(" in v and "load_peermemop_lib()" in v and "HookedWords" in v


def test_memop_node_failure_switches_off_by_name_in_source():
    src = open(XCHG_SRC).read()
    body = src[src.index("static void peerwait_memop_node("):]
    body = body[:body.index("\n}\n")]
    assert "g_peerwait_memop_err = r;" in body and "g_peerwait_memop_on = 0;" in body


# -- PeerWaitRelease against a simulated memop ----------------------------------------------------------------------------------------
class Word:
    """A u32 request flag with an ATOMIC cas (what formhp_xchg_peerwait_cas gives on the card), a plain ``rd`` (a CAS of 0 over 0) and ``put`` = the host's
    unconditional store. ``before_cas`` = a hook run just BEFORE each cas (the interloper: the host's put landing between the release's look and its write)."""

    def __init__(self, v=0):
        self.v = v & M32
        self.lock = threading.Lock()
        self.before_cas = None
        self.cas_calls = 0

    def cas(self, expect, desired, timeout_s=None):
        if self.before_cas is not None:
            self.before_cas()
        with self.lock:
            self.cas_calls += 1
            old = self.v
            if old == (expect & M32):
                self.v = desired & M32
            return old

    def rd(self):
        return self.cas(0, 0)

    def put(self, v):
        with self.lock:
            self.v = v & M32


def _memop_waiter(word, bit, target, passed, stop):
    """What the driver does: poll until the bit has the target value (or the test ends)."""
    while not stop.is_set():
        if ((word.v >> bit) & 1) == target:
            passed.set()
            return
        time.sleep(0.0005)


def _run_waiter(word, bit, target):
    passed, stop = threading.Event(), threading.Event()
    th = threading.Thread(target=_memop_waiter, args=(word, bit, target, passed, stop), daemon=True)
    th.start()
    return passed, stop, th


def test_without_release_the_memop_hangs_and_begin_lets_it_go():
    w = Word(198)           # U = 198 (bit 6 set); the next window U + 64 = 262 has bit 6 CLEAR: the memop waits for target 0
    rel = pg.PeerWaitRelease(w.cas, 64, name="t")
    passed, stop, th = _run_waiter(w, 6, 0)
    assert not passed.wait(0.15)   # no sender, no release: it hangs
    rel.begin()
    assert passed.wait(2.0)        # ONE compare-and-swap flip (U -> U - M) lets it go
    assert rel.flips == 1 and not hasattr(rel, "_th")     # no thread, no loop
    rel.end()
    stop.set()
    th.join(1)
    assert w.v == 198              # put back as it was
    assert rel.begins == 1
    rel.close()


def test_a_request_between_the_look_and_the_write_is_never_overwritten():
    """7xc5c4: the old read-then-write release lost the host's request (the window was milliseconds). With CAS the host's put between the release's
    look and its write makes the swap FAIL: the request stays, the release stops with the 'moved on' line. MUTANT 'Store statt CAS' (below) is red."""
    msgs = []
    w = Word(0)
    w.before_cas = lambda: (setattr(w, "before_cas", None), w.put(1))[0] if w.cas_calls == 1 else None   # the host's put lands before the flip (2nd cas)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t", emit=msgs.append)
    rel.begin()
    assert w.v == 1                                        # the request stands
    assert any("the flag moved on" in m for m in msgs) and rel._cur is None
    rel.end()
    assert w.v == 1                                        # end() writes nothing over it either
    rel.close()


def test_mutant_store_instead_of_cas_loses_the_request():
    w = Word(0)
    state = {"n": 0}

    class StoreWord(Word):
        def cas(self, expect, desired, timeout_s=None):    # a 'cas' that is a blind store after the look
            state["n"] += 1
            if state["n"] == 2:
                self.put(1)                                # the host's put lands between look and write
                with self.lock:
                    self.v = desired & M32
                    return expect                          # claims success
            return super().cas(expect, desired)

    sw = StoreWord(0)
    rel = pg.PeerWaitRelease(sw.cas, 64, name="t", emit=lambda m: None)
    rel.begin()
    assert sw.v != 1                                       # the request is GONE -- exactly what the CAS test above must not allow
    rel.close()


def test_a_flip_of_the_wrong_step_leaves_the_memop_hanging():
    """MUTANT 'Bit falsch' on the release side: the host steps by 128 (bit 7) while the node waits for bit 6."""
    w = Word(198)
    rel = pg.PeerWaitRelease(w.cas, 128, name="t")
    passed, stop, th = _run_waiter(w, 6, 0)
    rel.begin()
    assert not passed.wait(0.3)
    rel.end()
    stop.set()
    th.join(1)
    rel.close()


def test_begin_is_idempotent_and_closed_release_does_nothing():
    w = Word(1)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t")
    rel.begin()
    rel.begin()
    assert rel.begins == 1
    rel.end()
    rel.end()
    rel.close()
    rel.begin()
    assert rel.begins == 1


def test_a_failed_restore_is_named():
    """review: end()'s restore that meets a foreign word goes through the 'moved on' line like every other failed CAS."""
    msgs = []
    w = Word(198)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t", emit=msgs.append)
    rel.begin()
    w.put(262)           # the host's request
    rel.end()
    assert w.v == 262 and any("the flag moved on" in m for m in msgs)
    rel.close()


def test_no_lock_is_held_while_a_cas_waits():
    """review: the lock guards the state only. A CAS that blocks (up to its deadline) must not stop a concurrent end()/begin() from taking the lock."""
    gate = threading.Event()
    seen = []

    def slow_cas(expect, desired, timeout_s=None):
        if expect == 0 and desired == 0:
            return 198
        seen.append(("cas", expect, desired))
        gate.wait(2.0)
        return expect

    rel = pg.PeerWaitRelease(slow_cas, 64, name="t", emit=lambda m: None)
    th = threading.Thread(target=rel.begin, daemon=True)
    th.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    assert rel._lock.acquire(timeout=1.0)           # free although begin() is inside a waiting CAS
    rel._lock.release()
    assert time.monotonic() - t0 < 0.5
    gate.set()
    th.join(3)
    rel.close()


def test_a_timeout_or_cuda_error_in_the_cas_is_named_and_the_release_is_dead_for_the_round():
    msgs = []

    def dead(expect, desired, timeout_s=None):
        raise TimeoutError("no answer")

    rel = pg.PeerWaitRelease(dead, 64, name="t", emit=msgs.append)
    rel.begin()
    assert rel._cur is None and any("the compare-and-swap failed (TimeoutError" in m for m in msgs)
    rel.end()                       # nothing to restore, nothing raised
    rel.close()


def test_device_drain_chain_in_the_cpu_build(sim):
    """The wait kernels drain on the DEVICE (review: no host spin): a skipped wait (the sticky ABORT) flips the request flag U -> U - M when the next layer's
    memop node would not pass, layer after layer, down to the last layer; a real request that is already there is never written over; and with the memop
    switch off (g_formhp_peerwait_on = 0) the kernels write NOTHING into the flag."""
    sim.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    sim.formhp_sim_peerwait_drain_enable.argtypes = [ctypes.c_int]
    L, M, base = 48, 64, 5
    win = torch.zeros(4096, dtype=torch.uint8)
    host_win = torch.zeros(4096, dtype=torch.uint8)
    st = torch.zeros(16, dtype=torch.int64)
    h, ids, w = torch.zeros(8, dtype=torch.uint8), torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.float32)

    def flag():
        return int(win[:4].view(torch.int32).item()) & M32

    def setflag(v):
        win[:4].view(torch.int32)[0] = v if v < (1 << 31) else v - (1 << 32)

    def run(layer):
        ep = pg.PeerEndpointC()
        ep.own_win, ep.host_win, ep.d_state = win.data_ptr(), host_win.data_ptr(), st.data_ptr()
        ep.layers_per_round, ep.max_uses_per_window, ep.counter_base = L, M, base
        ep.req_flag_off, ep.req_slot_off = 0, 64
        ep.hidden, ep.topk, ep.deadline_ns = 8, 1, 10**9
        ep.part_bytes = 4
        sim.formhp_sim_peer_wait(ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), 1, layer, 32)

    st[1] = 1                                   # the sticky ABORT: every wait skips
    first = (base + 1 - M) & M32                # STALE: one window OLDER than use(0, 0) -- no request stands (a request is never touched, see the next test)
    setflag(first)
    sim.formhp_sim_peerwait_drain_enable(0)
    for layer in range(L):
        run(layer)
    assert flag() == first                      # switch off: the old behaviour, no write at all
    sim.formhp_sim_peerwait_drain_enable(1)
    parities = []
    for layer in range(L):
        run(layer)
        rc, value, mode = bit_of(sim, base, L, M, layer + 1) if layer + 1 < L else (1, 0, 0)
        if rc == 0:
            assert satisfied(flag(), value, mode), layer   # the NEXT layer's node passes after this layer's skipped wait
        parities.append((flag() >> 6) & 1)
    assert flag() != first and ((first - flag()) & M32) % M == 0                            # only multiples of M below the start: always OLDER
    assert ((flag() - ((base + 1 + M * L) & M32)) & M32) >= 0x80000000                       # and older than the next round's first use
    last = flag()
    run(L - 1)
    assert flag() == last                       # after the LAST layer nothing is written (its successor is the next graph launch)
    setflag((first + 3 * M) & M32)             # a newer word (a request) with the WRONG parity for layer 1 would be flipped by a drain...
    sim.formhp_sim_peerwait_drain_enable(0)
    run(0)
    assert flag() == (first + 3 * M) & M32      # ...and with the switch off it is left alone
    sim.formhp_sim_peerwait_drain_enable(0)


def _drain_world(sim):
    """A CPU peer: window / host window / d_state (16 words) / row buffers, `run(layer)` = the plain wait kernel, `arm(layer)` = the arm kernel."""
    sim.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    sim.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.c_int32]
    sim.formhp_sim_peerwait_drain_enable.argtypes = [ctypes.c_int]
    L, M, base = 48, 64, 5
    w_ = types.SimpleNamespace(L=L, M=M, base=base, win=torch.zeros(4096, dtype=torch.uint8), host_win=torch.zeros(4096, dtype=torch.uint8),
                               st=torch.zeros(16, dtype=torch.int64), h=torch.zeros(8, dtype=torch.uint8), ids=torch.zeros(4, dtype=torch.int32),
                               w=torch.zeros(4, dtype=torch.float32), arm_w=torch.tensor([-1, 0, -1], dtype=torch.int64), started=torch.zeros(2, dtype=torch.int64))

    def ep():
        e = pg.PeerEndpointC()
        e.own_win, e.host_win, e.d_state = w_.win.data_ptr(), w_.host_win.data_ptr(), w_.st.data_ptr()
        e.layers_per_round, e.max_uses_per_window, e.counter_base = L, M, base
        e.req_flag_off, e.req_slot_off = 0, 64
        e.hidden, e.topk, e.deadline_ns, e.part_bytes, e.probe_mask = 8, 1, 10**9, 4, 255
        return e

    w_.flag = lambda: int(w_.win[:4].view(torch.int32).item()) & M32
    w_.setflag = lambda v: w_.win[:4].view(torch.int32).__setitem__(0, v if v < (1 << 31) else v - (1 << 32))
    w_.run = lambda layer: sim.formhp_sim_peer_wait(ep(), w_.h.data_ptr(), w_.ids.data_ptr(), w_.w.data_ptr(), 1, layer, 32)
    w_.arm = lambda layer: sim.formhp_sim_peer_arm_wait(ep(), w_.h.data_ptr(), w_.ids.data_ptr(), w_.w.data_ptr(), 1, layer, w_.arm_w.data_ptr(), w_.started.data_ptr(), 32)
    w_.ep = ep
    w_.header = lambda seq, chunk, n_chunks, rows: w_.win[64:80].view(torch.int32).copy_(torch.tensor([seq, chunk, n_chunks, rows], dtype=torch.int32))
    return w_


def test_a_standing_request_is_lowered_for_the_next_node_and_put_back_at_the_last_layer(sim):
    """Review A1 on 55e90bbbf2: EVERY non-consuming exit takes ONE path -- Merken, Absenken, Zurücksetzen (not only the arm kernel's soft decline).
    A plain skipped wait whose flag holds a request (not older than ITS use) lowers it ONCE so the next layer's node passes, remembers the original in
    d_state[7] (first record wins) and the last layer's kernel puts it back. A word whose parity already matches the NEXT node passes untouched."""
    W = _drain_world(sim)
    sim.formhp_sim_peerwait_drain_enable(1)
    try:
        W.st[1] = 1                                              # sticky ABORT: every wait skips
        use = (W.base + 1) & M32                                 # the request of window 0 / layer 0
        W.setflag(use)
        W.run(0)
        assert int(W.st[7].item()) == ((1 << 32) | use)          # remembered -- the record makes the lowering reversible
        assert W.flag() == (use - W.M) & M32                     # lowered exactly one step: the next node's parity
        rc, value, mode = bit_of(sim, W.base, W.L, W.M, 1)
        assert satisfied(W.flag(), value, mode)                  # node 1 passes
        rc, value, mode = bit_of(sim, W.base, W.L, W.M, 2)
        assert not satisfied(W.flag(), value, mode)              # ... and the step is one, not two: node 2 still waits
        for layer in range(1, W.L):                              # every further skipping exit lets ITS next node go (chain down to the last layer)
            W.run(layer)
            rc, value, mode = bit_of(sim, W.base, W.L, W.M, layer + 1) if layer + 1 < W.L else (1, 0, 0)
            if rc == 0:
                assert satisfied(W.flag(), value, mode), layer   # node k+1 passes right after layer k's skipped exit
        assert W.flag() == use                                   # after the round the ORIGINAL stands in the flag again (restore)
        assert int(W.st[7].item()) == 0                          # the record is consumed by the restore
        for v in ((use + W.M) & M32, (use + 5 * W.M) & M32):     # requests whose parity already matches this layer's node: untouched
            W.setflag(v)
            W.run(0)
            assert W.flag() == v, hex(v)
    finally:
        sim.formhp_sim_peerwait_drain_enable(0)


def test_mutant_early_return_parks_the_next_node(tmp_path_factory):
    """MUTANT 'Frühes return': the plain skipped wait walks back to the 55e90bbbf2 behaviour -- it leaves a standing request UNlowered, so the NEXT layer's node parks.
    The previous test's lowering + passing is exactly what this build must not produce."""
    lib = _build(tmp_path_factory, "spinwait_early", "-DFORMHP_PEERWAIT_EARLY_MUTANT=1")
    W = _drain_world(lib)
    lib.formhp_sim_peerwait_drain_enable(1)
    try:
        W.st[1] = 1
        use = W.base + 1                                          # the layer-0 request of window 0
        W.setflag(use)
        W.run(0)
        rc, value, mode = bit_of(lib, W.base, W.L, W.M, 1)
        assert W.flag() == use and int(W.st[7].item()) == 0      # untouched, nothing remembered ...
        assert not satisfied(W.flag(), value, mode)              # ... and node 1 still parks -- the defect the fix removes
    finally:
        lib.formhp_sim_peerwait_drain_enable(0)


def test_soft_decline_with_a_visible_request_leaves_the_flag_at_u0_after_the_graph(sim):
    """Re-review (a), the deterministic case: the arm kernel sees the prefill request (SOFT_CHUNKS) -- the request stays visible on purpose. The drain lowers U_0 so the parked
    nodes of the later layers go, REMEMBERS U_0 in d_state[7] and the LAST layer puts it back: after the graph the flag is U_0 again (the eager loop waits for use >= U_0)."""
    W = _drain_world(sim)
    sim.formhp_sim_peerwait_drain_enable(1)
    try:
        u0 = (W.base + 1) & M32
        W.setflag(u0)
        W.header(0, 1, 3, 1)                       # chunk 1 of 3: a prefill window -> SOFT_CHUNKS
        W.arm(0)
        assert int(W.st[1].item()) != 0 and (int(W.st[7].item()) >> 32) == 1 and (int(W.st[7].item()) & M32) == u0     # declined, U_0 remembered
        assert W.flag() == (u0 - W.M) & M32        # lowered so the NEXT node (layer 1) passes
        rc, value, mode = bit_of(sim, W.base, W.L, W.M, 1)
        assert satisfied(W.flag(), value, mode)
        for layer in range(1, W.L):
            W.run(layer)
            if layer < W.L - 1:
                rc, value, mode = bit_of(sim, W.base, W.L, W.M, layer + 1)
                assert satisfied(W.flag(), value, mode), layer
        assert W.flag() == u0                      # the last layer put the request back
        assert int(W.st[7].item()) == 0
    finally:
        sim.formhp_sim_peerwait_drain_enable(0)


def test_mutant_no_restore_leaves_the_declined_request_lowered(tmp_path_factory):
    """MUTANT 'Restore fehlt': the last layer does not put U_0 back -> the previous test's end state is wrong (the eager loop would run into its deadline)."""
    lib = _build(tmp_path_factory, "spinwait_norestore", "-DFORMHP_PEERWAIT_NORESTORE_MUTANT=1")
    W = _drain_world(lib)
    lib.formhp_sim_peerwait_drain_enable(1)
    try:
        u0 = (W.base + 1) & M32
        W.setflag(u0)
        W.header(0, 1, 3, 1)
        W.arm(0)
        for layer in range(1, W.L):
            W.run(layer)
        assert W.flag() != u0                      # the mutant leaves it lowered ...
    finally:
        lib.formhp_sim_peerwait_drain_enable(0)
    assert True


def test_python_restore_puts_u0_back_when_no_body_follows_the_arm(monkeypatch):
    """The C++ loop runs the arm as its OWN graph: the body (and its last layer) never runs, so the verdict restores U_0 from the snapshot -- only a word that is U_0 minus a
    multiple of M (at most L of them); a newer word stays."""
    L, M, u0 = 48, 64, 7
    me = types.SimpleNamespace(memop_on=True, layers=L, ep=types.SimpleNamespace(max_uses_per_window=M), exchange=types.SimpleNamespace(rank=1))
    w = Word((u0 - M) & M32)
    me._flag_cas = w.cas
    st = [0] * 8
    st[7] = (1 << 32) | u0
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me, st)
    assert w.v == u0
    w.put((u0 - 3 * M) & M32)
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me, st)
    assert w.v == u0
    w.put((u0 + M) & M32)                                    # a newer request: stays
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me, st)
    assert w.v == (u0 + M) & M32
    w.put((u0 - (L + 5) * M) & M32)                          # not a multiple <= L: not ours
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me, st)
    assert w.v == (u0 - (L + 5) * M) & M32
    st[7] = 0
    w.put((u0 - M) & M32)
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me, st)   # no record: nothing
    assert w.v == (u0 - M) & M32


def test_verdict_restores_before_it_names_the_decline_in_source():
    src = open(pg.__file__).read()
    v = src[src.index("    def _verdict(self"):]
    v = v[:v.index("        if abort == 0 and not served:")]
    assert "self._restore_declined_flag(st)" in v


def test_poison_is_one_error_line_and_switches_the_memop_off(monkeypatch):
    msgs, calls = [], []
    me = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=2), device=types.SimpleNamespace(index=0), memop_on=True,
                               kernels=types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_memop_enable=lambda *a: calls.append(a) or 0x100)))
    monkeypatch.setattr(pg.logger, "error", lambda fmt, *a: msgs.append(fmt % a))
    pg.FormhpPeerGraphRuntime._memop_poisoned(me, TimeoutError("no answer"))
    pg.FormhpPeerGraphRuntime._memop_poisoned(me, TimeoutError("again"))
    assert len(msgs) == 1 and "POISON rank=2" in msgs[0] and "switched OFF" in msgs[0] and len(calls) == 1 and calls[0][5] == 0 and me.memop_on is False
    rel_msgs, dead = [], []

    def boom(expect, desired, timeout_s=None):
        raise TimeoutError("no answer")

    rel = pg.PeerWaitRelease(boom, 64, name="t", emit=rel_msgs.append, on_dead=dead.append)
    rel.begin()
    rel.end()
    assert len(dead) == 1                                    # once, however many calls die
    # B1: the ERROR line and the off flag must NOT depend on the CUDA call behind them (the switch may skip the device-side write while graphs hold nodes -- and its own call may die on a wedged queue).
    def dying_enable(*a):
        raise RuntimeError("cuda is wedged")

    me2 = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=3), device=types.SimpleNamespace(index=0), memop_on=True,
                                kernels=types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_memop_enable=dying_enable)))
    pg.FormhpPeerGraphRuntime._memop_poisoned(me2, TimeoutError("no answer"))    # MUTANT 'Poison hängt an der CUDA-Abschaltung': an unguarded call would propagate and swallow the named line
    assert sum(1 for m in msgs if m.startswith("FORMHP-PEERWAIT POISON rank=3")) == 1 and me2.memop_on is False


def test_begin_lets_a_standing_request_through_and_flips_only_older_words(sim):
    """A2: begin() carries the device rule to the host -- peerwait_expect's (bit, want) says whether the word already IS the landed request (every use of
    this or a later window carries exactly that parity): then begin() does not touch it. An older word (parity wrong, the idle flag) is flipped, once, and
    end() puts it back. The python parity must agree with the real C node condition for every geometry."""
    L, M, base = 48, 64, 5
    rc, value, mode = bit_of(sim, base, L, M, 0)
    assert rc == 0
    j, want = pg.peerwait_expect(base, L, M)
    for r in (0, 3, 7, 40):
        use = (base + geometry(L, M).slot_use(r, 0, 0)) % (1 << 32)
        assert (((use >> j) & 1) == want) == satisfied(use, value, mode), (r, hex(use))     # python twin == the C node's condition
        w = Word(use)
        rel = pg.PeerWaitRelease(w.cas, M, name="t", expect=(j, want))
        rel.begin()
        assert w.v == use and rel.flips == 0                    # the standing request is never lowered (the 7xc5c4 B class)
        rel.end()
        assert w.v == use
        rel.close()
        prev = (use - M) & M32                                  # the flag an idle round leaves: older, parity against the node
        assert not satisfied(prev, value, mode)
        w2 = Word(prev)
        rel2 = pg.PeerWaitRelease(w2.cas, M, name="t", expect=(j, want))
        rel2.begin()
        assert w2.v == (prev - M) & M32 and rel2.flips == 1     # ONE flip lets the parked node go
        rel2.end()
        assert w2.v == prev                                     # ... and the word goes back
        rel2.close()
    assert pg.peerwait_expect(base, 47, M) is None and pg.peerwait_expect(base, L, 0) is None      # refusals: flip unconditionally, the old behaviour
    u = (base + geometry(L, M).slot_use(3, 0, 0)) % (1 << 32)
    w3 = Word(u)
    rel3 = pg.PeerWaitRelease(w3.cas, M, name="t")              # MUTANT 'kein Paritäts-Check' (expect=None): the SAME begin() lowers the standing request
    rel3.begin()
    assert w3.v == (u - M) & M32                                # red here the moment the parity guard is dropped -- the loss this check exists for
    rel3.close()


def test_expect_for_is_the_c_twin_for_every_layer_and_refuses_what_pw_want_refuses(sim):
    """peerwait_expect_for is the python twin of formhp_pw_want (.cu:234): its (bit, want) must equal what the REAL C node condition computes for that
    layer (mode 2 AND waits bit == 1, mode 3 NOR waits bit == 0). Refusals match too: L odd / L 0 / M 0 / layer outside 0..L-1."""
    for M, L in CASES:
        for base in BASES:
            for layer in range(L):
                rc, v, m = bit_of(sim, base, L, M, layer)
                assert rc == 0, (M, L, base, layer, rc)
                if m == 3:                                       # NOR on ~(1 << j): the node waits bit j == 0
                    j, want = ((~v) & M32).bit_length() - 1, 0
                else:                                            # AND on (1 << j): the node waits bit j == 1
                    assert m == 2
                    j, want = v.bit_length() - 1, 1
                assert pg.peerwait_expect_for(base, L, M, layer) == (j, want), (M, L, base, layer)
    assert pg.peerwait_expect_for(5, 47, 64, 0) is None and pg.peerwait_expect_for(5, 0, 64, 0) is None    # refusals like pw_want: L odd, L = 0
    assert pg.peerwait_expect_for(5, 48, 0, 0) is None and pg.peerwait_expect_for(5, 48, 64, 48) is None   # M = 0, layer out of range (upper edge)
    assert pg.peerwait_expect_for(5, 48, 64, -1) is None                                                  # layer out of range (lower edge)
    # consecutive layers alternate in want (M flips bit j per window); layer 0 is what peerwait_expect keeps for the armed idle node
    assert pg.peerwait_expect_for(5, 48, 64, 1)[1] == pg.peerwait_expect(5, 48, 64)[1] ^ 1
    assert pg.peerwait_expect(5, 48, 64) == pg.peerwait_expect_for(5, 48, 64, 0)


def test_begin_checks_the_parked_layers_own_parity_for_even_and_odd_layers():
    """A2: the parity the PARKED node waits for belongs to ITS layer -- consecutive layers alternate (use = counter_base + window * M + 1, M flips bit j per
    window). begin()'s hint re-derives (bit, want) for that layer; both directions must hold at even AND odd layers: a consumed word gets its ONE flip (the
    parked node goes free), a landed request is never lowered."""
    L, M, base = 48, 64, 5                                       # j = bit 6
    expect0 = pg.peerwait_expect(base, L, M)
    for k in (0, 1, 2, 3):                                       # even and odd layer indices
        jk, wk = pg.peerwait_expect_for(base, L, M, k)
        landed = (base + k * M + 1) & M32                        # chunk-0 use of round 0, layer k: what the host's put writes when the request arrives
        idle = (base + (k - 1) * M + 1) & M32                    # the word the last consumed window leaves (layer k is NOT yet served)
        assert ((landed >> jk) & 1) == wk and ((idle >> jk) & 1) != wk
        w = Word(idle)                                           # (a) consumed word -> the flip frees the parked node
        rel = pg.PeerWaitRelease(w.cas, M, name="t", expect=expect0, geom=(base, L, M))
        rel.begin(k)
        assert w.v == (idle - M) & M32 and rel.flips == 1, k
        rel.end()
        assert w.v == idle                                       # ... and the word goes back
        rel.close()
        w2 = Word(landed)                                        # (b) landed request -> untouched, at even and odd layers alike
        rel2 = pg.PeerWaitRelease(w2.cas, M, name="t", expect=expect0, geom=(base, L, M))
        rel2.begin(k)
        assert w2.v == landed and rel2.flips == 0, k
        rel2.close()


def test_mutant_fixed_layer0_parity_is_wrong_for_odd_layers():
    """MUTANT: with the FIXED layer-0 pair the two directions INVERT at every odd layer -- the consumed word
    (parity = layer-0 want) is skipped so the parked node stays parked until the deadline, the landed word (parity != layer-0 want) is lowered and lost.
    Red the moment begin() ignores the layer hint; the hint-aware release in the test above is the green side."""
    L, M, base = 48, 64, 5
    j0, want0 = pg.peerwait_expect(base, L, M)
    k = 1                                                        # odd layer: its own parity is want0 ^ 1
    idle = (base + (k - 1) * M + 1) & M32
    landed = (base + k * M + 1) & M32
    w = Word(idle)
    rel = pg.PeerWaitRelease(w.cas, M, name="m", expect=(j0, want0))     # geom=None: hint cannot be resolved -> fixed layer-0 pair (the old behaviour)
    rel.begin(k)
    assert w.v == idle and rel.flips == 0                        # WRONG side visible: odd-k parked node NOT freed -- the fix's hint path flips it (test above)
    rel.close()
    w2 = Word(landed)
    rel2 = pg.PeerWaitRelease(w2.cas, M, name="m", expect=(j0, want0))
    rel2.begin(k)
    assert w2.v == (landed - M) & M32                            # WRONG side visible: the landed request IS lowered here -- the hint path leaves it standing
    rel2.close()


def test_mirror_hooks_classify_hard_and_soft_words_for_the_parked_layer():
    """Round-dead mirror words (PEER_GONE / DEADLINE_REQ / HOST_RELEASE -- reason byte != SOFT_REASON) release a node that parked MID-round at some layer k:
    'parked' already means the parity differs from THAT layer's want, so the hooks must flip unconditionally -- for even AND odd k. Soft words (idle / ctrl /
    stop) park at the armed layer-0 node and keep the skip-if-matched rule (a request landing in the same moment stands, the 7xc5c4-B class). Both entry
    points run the SAME classifier: _mirror_store (3080) and HookedWords.__setitem__ (V100)."""
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    L, M, base = 48, 64, 5
    j0, want0 = pg.peerwait_expect(base, L, M)
    hard = pg.D.abort_word(pg.C["FORMHP_ABORT_HOST_RELEASE"], pg.C["FORMHP_WHO_WATCHDOG"], 1)
    soft = pg.soft_word(pg.SOFT_IDLE, 1)
    assert mm.mirror_is_mid_round(hard)
    assert mm.mirror_is_mid_round(pg.D.abort_word(pg.C["FORMHP_ABORT_PEER_GONE"], pg.C["FORMHP_PARTICIPANT_HOST"], 1))
    assert mm.mirror_is_mid_round(pg.D.abort_word(pg.C["FORMHP_ABORT_DEADLINE_REQ"], pg.C["FORMHP_PARTICIPANT_HOST"], 1))
    assert mm.mirror_is_mid_round(pg.D.abort_word(0x7E, 0, 1))                 # the DRY sentinel: not a soft word -> mid-round class as well
    assert not mm.mirror_is_mid_round(soft)
    # one classifier feeds BOTH hooks (no second copy of the rule in either call site)
    seg = open(pg.__file__).read()
    seg = seg[seg.index("def _mirror_store("):][:400]
    assert "rel.begin(mid_round=mirror_is_mid_round(value))" in seg
    mv = open(os.path.join(MOE, "formhp_peer_memop.py")).read()
    hw = mv[mv.index("def __setitem__("):]
    hw = hw[:hw.index("\n\n")]
    assert "self.release.begin(mid_round=mirror_is_mid_round(v))" in hw

    for hook in ("mirror_store", "hooked_words"):
        for k in (1, 0):                                                       # odd AND even parked layer
            idle = (base + (k - 1) * M + 1) & M32                              # layer k not served yet: the word the last consumed window leaves
            w = Word(idle)
            rel = pg.PeerWaitRelease(w.cas, M, name="t", expect=(j0, want0), geom=(base, L, M))
            if hook == "mirror_store":
                cell = ctypes.c_uint64(0)
                ptr = ctypes.addressof(cell)
                pg._RELEASES[ptr] = rel
                pg._mirror_store(ptr, hard)
            else:
                words = mm.HookedWords([0, 0, 0, 0], rel)
                words[0] = hard
            assert w.v == (idle - M) & M32 and rel.flips == 1, (hook, k)       # exactly ONE flip: the parked node of layer k goes free
            if hook == "mirror_store":
                pg._mirror_store(ptr, 0)
                pg._RELEASES.pop(ptr)
            else:
                words[0] = 0
            assert w.v == idle                                                 # the round's end puts the word back
            rel.close()
        landed0 = (base + 1) & M32                                             # layer-0 request that landed in the same moment: soft words must leave it
        w2 = Word(landed0)
        rel2 = pg.PeerWaitRelease(w2.cas, M, name="t", expect=(j0, want0), geom=(base, L, M))
        if hook == "mirror_store":
            cell = ctypes.c_uint64(0)
            ptr = ctypes.addressof(cell)
            pg._RELEASES[ptr] = rel2
            pg._mirror_store(ptr, soft)
            pg._mirror_store(ptr, 0)
            pg._RELEASES.pop(ptr)
        else:
            words = mm.HookedWords([0, 0, 0, 0], rel2)
            words[0] = soft
            words[0] = 0
        assert w2.v == landed0 and rel2.flips == 0, hook
        rel2.close()


def test_mutant_unclassified_mirror_begin_is_red_for_odd_layers():
    """MUTANT '_mirror_store ruft wieder begin() ohne Klassifizierung': at an odd parked layer the idle word carries the layer-0 want, so the bare begin()
    SKIPs the flip and the node stays parked until the deadline -- red the moment a hook drops the mid_round classification. With the classifier (the hooks'
    current call) the same word flips once and the node goes free."""
    L, M, base = 48, 64, 5
    j0, want0 = pg.peerwait_expect(base, L, M)
    idle = (base + 1) & M32                                                    # parked at layer 1 (odd): parity = want0, the skip rule catches it
    w = Word(idle)
    rel = pg.PeerWaitRelease(w.cas, M, name="m", expect=(j0, want0), geom=(base, L, M))
    rel.begin()
    assert w.v == idle and rel.flips == 0                                      # OLD shape WITHOUT the classification: node stays parked
    rel.close()
    w2 = Word(idle)
    rel2 = pg.PeerWaitRelease(w2.cas, M, name="m", expect=(j0, want0), geom=(base, L, M))
    rel2.begin(mid_round=True)
    assert w2.v == (idle - M) & M32 and rel2.flips == 1                        # classified: one flip, node free
    rel2.close()


def test_restore_declined_flag_is_gated_only_by_the_record():
    """formhp-spinwait-1110 review: the device drain keeps lowering U while g_formhp_peerwait_on stands; a poison (B1) may clear the HOST flag memop_on
    WITHOUT that device write -- the recorded decline still must be put back. Only the record gates; no record, nothing; a newer word stays."""
    U0, M = 198, 64

    def me_for(word, on):
        return types.SimpleNamespace(ep=types.SimpleNamespace(max_uses_per_window=M), layers=2, memop_on=on, _flag_cas=word.cas)

    st = [0] * 8
    st[pg.FORMHP_PEERWAIT_DRAIN] = (1 << 32) | U0
    w = Word(U0 - 2 * M)                                         # the drain lowered twice; U0 - 2*M is U0 minus a multiple of M (at most L) -> restore
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me_for(w, False), st)
    assert w.v == U0                                             # memop_on=False must NOT skip the restore
    calls = w.cas_calls
    st2 = [0] * 8                                                # no record -> nothing to do, not even a read
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me_for(w, False), st2)
    assert w.v == U0 and w.cas_calls == calls
    w3 = Word((U0 + M) & M32)                                    # a newer word stays: it is not U0 minus a multiple of M
    pg.FormhpPeerGraphRuntime._restore_declined_flag(me_for(w3, True), st)
    assert w3.v == (U0 + M) & M32


def test_prearmed_round_without_a_started_word_is_bounded_after_every_release():
    """B2: after a SOFT release (STOP / CTRL / IDLE) or a gone verdict, an armed round that never sets its started word must still END by name --
    the t_mirror stamps of _run_cpp_wait, now in _run_prearmed too. MUTANT 'nur guarded/t_guard': the same call would wait without end."""
    import ctypes as ct

    mirror, started = ct.c_uint64(0), ct.c_uint64(0)
    fin = threading.Event()

    def launch(rows, *, side, failed):
        return fin, None

    me = types.SimpleNamespace(clock_fn=time.perf_counter, guard_s=0.3, liveness_every_s=0.02, idle_release_s=0.0, layers=2, seat=1,
                               mirror=types.SimpleNamespace(ptr=ct.addressof(mirror)), started_ptr=ct.addressof(started),
                               exchange=types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(host_rank=0), liveness=lambda host: None),
                               _idle_watchdog=lambda: None, _release_if_inflight_done=lambda wd: None,
                               _soft_release=lambda wd, word: True, _ack_release_due=lambda: False, _launch=launch)
    t0 = time.perf_counter()
    with pytest.raises(pg.FormhpPeerDeadline):                  # stop() releases (SOFT_STOP); the started word never comes
        pg.FormhpPeerGraphRuntime._run_prearmed(me, 1, 0, t0, lambda: True)
    assert time.perf_counter() - t0 < 2.0
    fin2 = threading.Event()
    me.exchange.liveness = lambda host: "host gone"             # the gone verdict stamps too: bounded without any stop()
    me._launch = lambda rows, *, side, failed: (fin2, None)
    t0 = time.perf_counter()
    with pytest.raises(pg.FormhpPeerDeadline):
        pg.FormhpPeerGraphRuntime._run_prearmed(me, 1, 0, t0, None)
    assert time.perf_counter() - t0 < 2.0
    started.value = 1                                           # the classic chain still counts from the START of the round (guard word written)
    fin3 = threading.Event()
    me.exchange.liveness = lambda host: None
    me._launch = lambda rows, *, side, failed: (fin3, None)
    t0 = time.perf_counter()
    with pytest.raises(pg.FormhpPeerDeadline):
        pg.FormhpPeerGraphRuntime._run_prearmed(me, 1, 0, t0, None)
    assert mirror.value != 0 and time.perf_counter() - t0 < 2.5


def test_a_begin_overlapping_an_end_restores_the_word():
    w = Word(198)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t", emit=lambda m: None)
    state = {"n": 0}

    def hook():
        state["n"] += 1
        if state["n"] == 2:                                  # during the flip's CAS another thread runs end()
            rel._active = False

    w.before_cas = hook
    rel.begin()
    assert w.v == 198 and rel._cur is None                   # flipped, then put back by begin() itself
    rel.close()


def test_the_guard_waits_in_both_python_round_drivers_are_bounded_in_source():
    src = open(pg.__file__).read()
    assert src.count("did not end within") >= 2 and src.count("t_mirror = t_mirror or now") >= 6
    for name in ("    def _run_prearmed(self, rows: int", "    def _run_cpp_wait(self,"):
        body = src[src.index(name):]
        body = body[:body.index("        return gone")]
        assert "if t_mirror is not None and now - t_mirror > self.guard_s:" in body and "raise FormhpPeerDeadline" in body, name
    body = src[src.index("    def _run(self, rows: int, round_no: int, t0: float)"):]
    body = body[:body.index("        return gone")]
    assert "guarded" in body and "raise FormhpPeerDeadline" in body      # the classic driver counts from t0 (no parking without a start there)


def test_the_cas_kernel_is_warmed_up_by_the_switch_in_source():
    src = open(XCHG_SRC).read()
    enable = src[src.index("int formhp_xchg_peerwait_memop_enable("):src.index("int formhp_xchg_peerwait_memop_state(")]
    assert "formhp_xchg_peerwait_cas(cuda_device" in enable and "warmed up" in enable
    assert "peerwait_drain_off_if_safe(cuda_device)" in enable        # B1: the setup goes through the guard too
    assert "peerwait_ctx_setup(cuda_device)" in enable and "peerwait_win_map(cuda_device, own_win, &detail)" in enable   # ctx 2 + the declared-way map run BEFORE the warm-up CAS (B3)
    helper = src[src.index("static void peerwait_drain_off_if_safe("):]
    helper = helper[:helper.index("\n}\n")]
    assert "g_peerwait_memop_nodes != 0ull" in helper and "cudaStreamIsCapturing" in helper and "cudaMemcpyToSymbol(g_formhp_peerwait_on" in helper
    # MITTEL-B1 follow-up: cudaStreamIsCapturing(nullptr) checks the LEGACY stream only -- after it the helper drains a possibly stale error, so a later
    # call on the real stream does not inherit it.
    assert helper.index("cudaStreamIsCapturing") < helper.index("cudaGetLastError()")
    node = src[src.index("static void peerwait_memop_node("):]
    node = node[:node.index("\n}\n")]
    assert "g_peerwait_memop_err = r;" in node and "cudaGetLastError()" in node   # a refusing driver inside the capture: HOST flags + error drain, nothing else
    assert "cudaMemcpyToSymbol" not in node                                       # the device word is written OUTSIDE the capture only (peerwait_drain_off_if_safe runs from the switch)
    assert "peerwait_drain_off_if_safe(" not in node                              # the guard belongs to the switch, not to a mid-capture refusal


def test_device_drain_is_wired_into_both_wait_kernels_in_source():
    src = open(XCHG_SRC).read()
    core = src[src.index("formhp_peer_wait_core("):src.index("formhp_xchg_peer_wait_kernel(")]
    assert "if (s_skip) formhp_peerwait_drain_next(ep, layer, use);" in core
    arm = src[src.index("formhp_xchg_peer_arm_wait_kernel(FormhpPeerEndpoint ep"):]
    arm = arm[:arm.index("formhp_peer_copy_request(")]
    assert "if (s_skip) formhp_peerwait_drain_next(ep, layer, use, solo != 0);" in arm   # nemochonk-1219 (m1x): the arm names whether it is its graph's only wait
    body = src[src.index("__device__ __forceinline__ void formhp_peerwait_drain_next"):]
    body = body[:body.index("\n}\n")]
    assert "formhp_peerwait_cas32(p, v, v - M)" in body and "formhp_peerwait_on_now()" in body and "layer + 1" in body and "formhp_serial_not_older(v, use)" in body
    assert "atomicCAS_system(p, expect, desired)" in src and "g_formhp_peerwait_on" in src


def test_the_cas_call_is_bounded_and_set_up_by_the_switch_in_source():
    """formhp-ctxcas-1111: the CAS pieces live on the OWN context now (the old primary-context stream shared its hardware queue with parked nodes). Pins: the bounded, event-driven
    call stays; the SETUP creates ctx 2 with the caller-context restore and the ctx-2 stream / PORTABLE host words through the DRIVER -- no cudaMallocHost, no runtime stream."""
    src = open(XCHG_SRC).read()
    call = src[src.index("int formhp_xchg_peerwait_cas(int cuda_device, void* addr, uint32_t expect, uint32_t desired, uint32_t* old_out, int timeout_ms)\n{"):]
    call = call[:call.index("\n}\n")]
    assert "cudaStreamSynchronize" not in call and "wait_for(" in call and "poisoned" in call and "cudaMallocHost" not in call      # bounded + event driven stays
    setup = src[src.index("static int peerwait_ctx_setup(int dev)\n{"):]
    setup = setup[:setup.index("\n}\n")]
    assert "cuCtxCreate_v2" in setup and "cuCtxGetCurrent" in setup and "cuCtxSetCurrent(prev)" in setup                             # ctx 2 with the caller-context restore
    assert "cuStreamCreateWithPriority" in setup and "cuMemHostAlloc" in setup and "CU_STREAM_NON_BLOCKING" in setup                 # own queue + PORTABLE words, at the switch
    enable = src[src.index("int formhp_xchg_peerwait_memop_enable("):src.index("int formhp_xchg_peerwait_memop_state(")]
    assert "peerwait_ctx_setup(cuda_device)" in enable and "g_formhp_peerwait_on" in enable


def test_cas_io_raises_named_errors_for_a_timeout_and_a_dead_device():
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    for rc, exc in ((-1, TimeoutError), (-2, RuntimeError), (700, RuntimeError)):
        cas = mm.cas_io(types.SimpleNamespace(formhp_xchg_peerwait_cas=lambda *a, rc=rc: rc), 0, 0x1000)
        with pytest.raises(exc):
            cas(1, 2)


def test_mirror_store_begins_on_a_nonzero_word_and_ends_on_zero():
    w = Word(198)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t")
    mir = torch.zeros(8, dtype=torch.int64)
    ptr = int(mir.data_ptr())
    pg._RELEASES[ptr] = rel
    try:
        passed, stop, th = _run_waiter(w, 6, 0)
        pg._mirror_store(ptr, 0xABC)             # an abort word: the node lets go
        assert passed.wait(2.0) and rel.begins == 1
        pg._mirror_store(ptr, 0)                 # the next round's reset
        assert w.v == 198 and not rel._active
        stop.set()
        th.join(1)
        pg._mirror_store(ptr, 0)                 # a second zero is harmless
    finally:
        pg._RELEASES.pop(ptr, None)
        rel.close()


def test_the_cas_kernel_and_the_python_binding_in_source():
    src = open(XCHG_SRC).read()
    assert "atomicCAS_system(p, expect, desired)" in src and "int formhp_xchg_peerwait_cas(" in src
    assert "CU_STREAM_NON_BLOCKING" in src and "cuCtxPopCurrent_v2" in src                # formhp-ctxcas-1111: a queue of its own on ctx 2, the caller's CONTEXT restored
    assert "cudaStreamCreateWithPriority" not in src                                      # the old runtime-stream twin on the PRIMARY context is removed, not kept as a fallback
    py = open(PEERMEMOP).read()
    assert "def cas_io(" in py and "formhp_xchg_peerwait_cas" in py
    cls = py[py.index("class PeerWaitRelease:"):py.index("class HookedWords:")]
    assert "torch" not in cls and "_write(" not in cls and "cuda.stream" not in cls and "Thread(" not in cls     # no torch stream, no plain write, no thread


def test_cas_io_binds_the_library_call(monkeypatch):
    seen = {}

    def fake(dev, addr, expect, desired, outp, ms):
        seen["a"] = (dev, addr.value, expect.value, desired.value, ms.value)
        outp._obj.value = 7
        return 0

    lib = types.SimpleNamespace(formhp_xchg_peerwait_cas=fake)
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    cas = mm.cas_io(lib, 2, 0x1000)
    assert cas(5, 9) == 7 and seen["a"] == (2, 0x1000, 5, 9, 2000) and cas(5, 9, 0.5) == 7 and seen["a"][4] == 500

    def bad(dev, addr, expect, desired, outp, ms):
        return 700

    with pytest.raises(RuntimeError):
        mm.cas_io(types.SimpleNamespace(formhp_xchg_peerwait_cas=bad), 0, 0x1000)(1, 2)


def test_the_sim_cas_is_atomic_under_hammering_threads(sim):
    """The CPU twin of the kernel's contract (the found word is returned, a swap only on a match): N threads increment one word by CAS loops; no update is
    lost, and a CAS whose expectation is stale never writes."""
    f = sim.formhp_sim_cas_u32
    f.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32]
    f.restype = ctypes.c_uint32
    word = ctypes.c_uint32(0)
    N, K = 6, 1500

    def work():
        for _ in range(K):
            while True:
                cur = word.value
                if f(ctypes.byref(word), cur, (cur + 1) & M32) == cur:
                    break

    ths = [threading.Thread(target=work) for _ in range(N)]
    [t.start() for t in ths]
    [t.join(60) for t in ths]
    assert word.value == N * K
    assert f(ctypes.byref(word), 12345, 1) == N * K and word.value == N * K        # a stale expectation: found returned, nothing written


def test_runtime_wiring_in_source():
    src = open(pg.__file__).read()
    assert "self.memop_on, self.memop_why = peerwait_memop_setup(self.kernels, self.ep, self.device)" in src
    assert '"%s MEMOP %s rank=%s seat=%s why=%s' in src            # the named line, on or off
    assert "with memop_gate_off(self.kernels):" in src             # the dry warm-ups queue no node (formb 7xc5b2: the lean self-test's host sync)
    assert "_RELEASES[int(self.mirror.ptr)] = self.memop_release" in src


# -- the card's compiler -------------------------------------------------------------------------------------------------------------
# -- formhp-spinwait-1110 part 2: every card, the pre-armed wait, the control record's wake, the shared piece wait -------------------------------
import ast  # noqa: E402
import numpy as np  # noqa: E402

PEERMEMOP = os.path.join(MOE, "formhp_peer_memop.py")
PFKERN = os.path.join(MOE, "formhp_peer_pfkern.py")


def _imports(path):
    t = ast.parse(open(path).read())
    out = []
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            out += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out.append(n.module or "")
    return out


def test_shared_modules_import_nothing_of_flliper():
    """The V100 peer runs ``python -I`` and loads these by path: stdlib + ctypes + torch only."""
    for path in (PEERMEMOP, PFKERN):
        bad = [m for m in _imports(path) if m.split(".")[0] == "flliper"]
        assert not bad, (path, bad)


def test_the_3080_runtime_uses_the_shared_memop_module():
    src = open(pg.__file__).read()
    assert "from flliper.srt.layers.moe.formhp_peer_memop import" in src
    assert "class PeerWaitRelease" not in src and "def peerwait_memop_setup" not in src   # one code, no copy left in the 3080 file
    assert pg.PeerWaitRelease.__module__.endswith("formhp_peer_memop")


def test_hooked_words_begin_on_a_nonzero_store_and_end_on_zero():
    w = Word(198)
    rel = pg.PeerWaitRelease(w.cas, 64, name="t")
    words = pg.HookedWords(np.zeros(4, dtype=np.int64), rel)
    passed, stop, th = _run_waiter(w, 6, 0)
    words[1] = 5                                   # another word: nothing
    assert not passed.wait(0.15) and rel.begins == 0
    words[0] = 0xABC                               # a soft release / abort word: the node lets go
    assert passed.wait(2.0) and rel.begins == 1 and int(words[0]) == 0xABC
    words[0] = 0                                   # the next round's reset
    assert w.v == 198 and not rel._active
    stop.set()
    th.join(1)
    rel.close()


class _Geo:
    def __init__(self, L, M):
        self.max_uses_per_window, self.peers = M, (1, 2)
        self.g = geometry(L, M)

    def peer_req_arrive_flag(self, slot):
        return 4 * slot


class _FakeEx:
    def __init__(self, L=48, M=64, base=777):
        self.g = geometry(L, M)
        self.geometry = self.g
        self._counter_base = base
        self.writes = []

    def _use(self, r, layer, k):
        return (self._counter_base + self.g.slot_use(r, layer, k)) % (1 << 32)

    def _write_flag(self, peer, off, v):
        self.writes.append((peer, off, v))


def _control_stub(L=48, M=64, base=777, round_fn=lambda: 10):
    from flliper.srt.layers.moe import formhp_control as fc

    stub = types.SimpleNamespace(ex=_FakeEx(L, M, base), round_fn=round_fn, peer_wakes=0, _wake_named=False)
    return fc, stub


def test_control_wake_writes_an_older_flag_with_the_layer0_parity(sim):
    from flliper.srt.layers.moe import formhp_control as fc

    for M, L in ((64, 48), (32, 48), (64, 2)):
        for base in (0, 777, 0xFFFFFF00, 0xDEADBEEF):
            for r in (0, 1, 10, 40000):
                fc_, stub = _control_stub(L, M, base, lambda r=r: r)
                fc.HostControl._wake_idle_peers(stub)
                assert [w[:2] for w in stub.ex.writes] == [(1, 0), (2, 0)] and stub.peer_wakes == 1
                v = stub.ex.writes[0][2]
                rc, value, mode = bit_of(sim, base, L, M, 0)
                assert rc == 0 and satisfied(v, value, mode), (M, L, base, r)          # the memop of layer 0 lets go
                for rr in (max(0, r - 5), r, r + 1, r + 30, r + 1000):                 # and it is never the request of any plausible window
                    use = stub.ex._use(rr, 0, 0)
                    assert ((use - v) & M32) < 0x80000000 and use != v, (M, L, base, r, rr)


def test_control_wake_writes_nothing_with_the_memop_switch_off(monkeypatch):
    """FLLIPER_FORMHP_PEERWAIT_MEMOP=0 is the old behaviour ENTIRELY: no wake write into a peer's request flag (7xc5c4: the wake is an overwrite class)."""
    from flliper.srt.layers.moe import formhp_control as fc

    _, stub = _control_stub()
    monkeypatch.setenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", "0")
    fc.HostControl._wake_idle_peers(stub)
    assert stub.ex.writes == [] and stub.peer_wakes == 0
    monkeypatch.delenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", raising=False)     # MUTANT check: with the switch on (default) the wake does write
    fc.HostControl._wake_idle_peers(stub)
    assert len(stub.ex.writes) == 2 and stub.peer_wakes == 1


def test_control_wake_is_off_by_name_without_a_round_source():
    from flliper.srt.layers.moe import formhp_control as fc

    _, stub = _control_stub(round_fn=None)
    fc.HostControl._wake_idle_peers(stub)
    assert stub.ex.writes == [] and stub._wake_named


def test_send_wakes_for_every_kind_but_prepare_in_source():
    from flliper.srt.layers.moe import formhp_control as fc

    src = open(fc.__file__).read()
    send = src[src.index("    def send(self, cells"):src.index("    #: formhp-spinwait-1110 (E2')")]
    i = send.index("self._wake_idle_peers()")
    # formhp-nohalt-1120: a STAMPED record needs no wake (applied at the boundary of round R); FORMHP-TABLE-ROUND: one that only ``send`` gave a round is one without a stamp, it is woken for
    assert "own_round = bool(named and not int(stamp))" in send and "if int(kind) != KIND_PREPARE and (own_round or not int(stamp)):" in send[i - 600:i]
    assert send.index("self.ex._write_flag(peer, lay.inbox_flag, want)") < i           # AFTER the record's flag, never before it
    assert "round_fn = lambda: int(rt.round_no)" in open(os.path.join(os.path.dirname(pg.__file__), "formhp_construct.py")).read()


def test_idle_control_record_is_taken_without_a_tick(sim):
    """An event, not a poll. A memop-waiting armed peer (the node on layer 0's parity bit) and a control record: the sender's wake lets the
    node go with NO periodic thread in between; without the wake (MUTANT) it hangs."""
    from flliper.srt.layers.moe import formhp_control as fc

    M, L, base = 64, 48, 777
    rc, value, mode = bit_of(sim, base, L, M, 0)
    use0 = (base + geometry(L, M).slot_use(9, 0, 0)) % (1 << 32)
    prev = (use0 - M) % (1 << 32)               # the flag after round 8's last layer ... one window older: the node is BLOCKED on it
    assert not satisfied(prev, value, mode)

    def waiter(wake):
        w = Word(prev)
        passed, stop = threading.Event(), threading.Event()

        def run():
            while not stop.is_set():
                if satisfied(w.v, value, mode):
                    passed.set()
                    return
                time.sleep(0.0005)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        if wake:
            _, stub = _control_stub(L, M, base, lambda: 9)
            fc.HostControl._wake_idle_peers(stub)
            w.put(stub.ex.writes[0][2])           # the BAR1 write the transport makes
        ok = passed.wait(1.0)
        stop.set()
        th.join(1)
        return ok

    assert waiter(True)
    assert not waiter(False)                     # MUTANT: no release on send -> the armed wait hangs


def test_pfkern_phase_choice_and_piece_wait_are_the_shared_code(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("pfk_t", PFKERN)
    pfk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pfk)
    monkeypatch.delenv(pfk.PF_PHASE_ENV, raising=False)
    monkeypatch.delenv(pfk.PF_PHASE_ENV_ALIAS, raising=False)
    assert pfk.phase_choice(None, True)[0] == "spin" and pfk.phase_choice(None, False)[0] == "full" and pfk.phase_choice(None, None)[0] == "full"
    monkeypatch.setenv(pfk.PF_PHASE_ENV_ALIAS, "spin")                           # the old V100 name still forces
    assert pfk.phase_choice(None, False)[0] == "spin"
    log = []

    class Pf:
        K = {"FORMHP_PF_RDY": 3}

        def wait_pf(self, ep, layer, h, ids, w, n_dev, B, phase, stream):
            log.append(("wait", phase))

    monkeypatch.setattr(pfk, "flush_memop", lambda handle, addr: log.append(("memop", addr)))
    ep = types.SimpleNamespace(pf_state=1000)
    st = types.SimpleNamespace(cuda_stream=5)
    pfk.wait_piece(Pf(), ep, 0, None, None, None, None, 8, st, "spin")
    assert log == [("wait", pfk.PF_PHASES["spin"]), ("memop", 1000 + 24), ("wait", pfk.PF_PHASES["copy"])]
    log.clear()
    pfk.wait_piece(Pf(), ep, 0, None, None, None, None, 8, st, "full")
    assert log == [("wait", pfk.PF_PHASES["full"])]


def test_3080_piece_graph_takes_the_same_variant_choice():
    src = open(os.path.join(os.path.dirname(pg.__file__), "formhp_peer_pfgraph.py")).read()
    assert "pfk.phase_choice(can_flush=pfk.can_flush_remote_writes(" in src and "pfk.wait_piece(" in src


def test_v100_peer_wires_the_memop(monkeypatch):
    from flliper.srt.layers.moe import formhp_v100_peer as P

    src = open(P.__file__).read()
    cap = src[src.index("    def _capture(self, buckets"):src.index("    def _capture(self, buckets") + 1400]
    assert "self._memop_setup()" in cap
    assert "self.memop_release.begin()" not in cap       # no dry release: the eager dry runs queue no node (gate), the dry replay is skipped
    # the setup itself, on a stand-in: an on-line with rank/seat (alloc, the DECIDED default of U6), the release over the window's CPU view, the hook on the mirror words
    seen = {}

    def enable(dev, win, base, L, M, on, buf, n):
        seen["args"] = (dev, base, L, M, on)
        seen["win"] = win
        seen["calls"] = seen.get("calls", 0) + 1
        buf.value = b"CAN_USE_STREAM_WAIT_VALUE_NOR = 1, L even ctx2=310 MiB"
        return 0

    flag = {"v": 130}

    def fake_cas(dev, addr, expect, desired, outp, ms):
        seen["cas_addr"] = (dev, addr.value)
        outp._obj.value = flag["v"]
        if flag["v"] == expect.value:
            flag["v"] = desired.value
        return 0

    lib = types.SimpleNamespace(formhp_xchg_peerwait_memop_enable=enable, formhp_xchg_peerwait_cas=fake_cas)
    ep = P.PeerEndpointC()
    ep.counter_base, ep.layers_per_round, ep.max_uses_per_window, ep.req_flag_off = 5, 48, 64, 0
    ep.own_win = 0x1000
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    monkeypatch.delenv("FLLIPER_FORMHP_PEERWAIT_MEMOP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_MEMOP_CTX_V100_PATH", raising=False)
    me = types.SimpleNamespace(K=types.SimpleNamespace(lib=lib), ep=ep, dev=types.SimpleNamespace(type="cuda", index=1), rank=2, seat=0,
                               win=types.SimpleNamespace(dptr=0x2000), words_np=pg.HookedWords(np.zeros(4, dtype=np.int64), None))
    me._memop_poisoned = P.V100Peer._memop_poisoned.__get__(me)     # the on_dead hook is a method on the peer class
    P.V100Peer._memop_setup(me)
    assert me.memop_on and seen["args"] == (1, 5, 48, 64, 1) and seen["win"] is not None
    assert me.words_np.release is me.memop_release is not None
    assert any(l.startswith("FORMHP-PEERWAIT MEMOP on rank=2 seat=0 why=CAN_USE_STREAM_WAIT_VALUE_NOR = 1") for l in logs)     # ctx2= rides along on the why text
    me.words_np[0] = 7     # a mirror store releases: begin() reads the flag through the CAS at win.dptr + req_flag_off (parity-checked flip)
    assert seen["cas_addr"] == (1, 0x2000) and flag["v"] in (130, 130 - 64)
    me.memop_release.close()
    # A4: EIN Code für alle Karten -- the V100 release carries the SAME poison logic: one named ERROR line, then the memop off for further captures
    assert callable(me.memop_release.on_dead)
    me.memop_release.on_dead(TimeoutError("no answer"))
    assert me.memop_on is False and sum(1 for l in logs if l.startswith("FORMHP-PEERWAIT POISON rank=2")) == 1
    me.memop_release.on_dead(TimeoutError("again"))              # MUTANT 'kein on_dead': these two lines would never appear
    assert sum(1 for l in logs if l.startswith("FORMHP-PEERWAIT POISON")) == 1
    # the gates by NAME (formhp-ctxcas-1111 U6): undecided keeps the loop WITHOUT calling the switch; vmm answers code 15; a bad value refuses. MUTANT
    # "bei undecided einschalten": the enable call would climb to 2 -- red.
    calls = seen["calls"]
    monkeypatch.setenv("FLLIPER_FORMHP_MEMOP_CTX_V100_PATH", "undecided")
    logs.clear()
    P.V100Peer._memop_setup(me)
    assert seen["calls"] == calls and logs and logs[0].startswith("FORMHP-PEERWAIT MEMOP off rank=2 seat=0 why=memop-ctx path undecided")
    monkeypatch.setenv("FLLIPER_FORMHP_MEMOP_CTX_V100_PATH", "vmm")
    logs.clear()
    P.V100Peer._memop_setup(me)
    assert logs and logs[0].startswith("FORMHP-PEERWAIT MEMOP off rank=2 seat=0 why=path 'vmm' not implemented (code 15)")
    monkeypatch.setenv("FLLIPER_FORMHP_MEMOP_CTX_V100_PATH", "hybrid")
    with pytest.raises(ValueError):
        P.V100Peer._memop_setup(me)


# -- the 7xc5b2 device finding: no node in front of work the host waits for; the word must be in the card's own VRAM ---------------------------------------
def test_memop_gate_context_closes_and_restores():
    state = {"gate": 1, "calls": []}

    def gate(on):
        prev = state["gate"]
        state["gate"] = 1 if on else 0
        state["calls"].append(on)
        return prev

    lib = types.SimpleNamespace(formhp_xchg_peerwait_memop_gate=gate)
    with pg.memop_gate_off(types.SimpleNamespace(lib=lib)):
        assert state["gate"] == 0
    assert state["gate"] == 1 and state["calls"] == [0, 1]
    with pytest.raises(RuntimeError):
        with pg.memop_gate_off(types.SimpleNamespace(lib=lib)):
            raise RuntimeError("x")
    assert state["gate"] == 1                                    # restored on an exception too
    with pg.memop_gate_off(types.SimpleNamespace()):             # a stand-in without the library: a no-op
        pass


def test_generalprobe_with_a_host_sync_cannot_hang():
    """The lean self-test's ``int(ids.max())`` syncs the host on the stream a node would sit on. Model: a queue of nodes that only a request can end; a host
    sync on it times out. Under the gate (the capture's eager warm-up) no node is queued, so the sync returns; WITHOUT the gate (MUTANT 'Freigabe fehlt') it hangs."""
    gate = {"on": 1}
    queue = []

    def enqueue_node():
        if gate["on"]:
            queue.append(threading.Event())     # a node: ends only when someone sets it (a request)

    def host_sync(timeout=0.3):
        return all(e.wait(timeout) for e in queue)

    def gate_fn(on):
        prev = gate["on"]
        gate["on"] = 1 if on else 0
        return prev

    lib = types.SimpleNamespace(formhp_xchg_peerwait_memop_gate=gate_fn)

    def warmup(use_gate):
        queue.clear()
        if use_gate:
            with pg.memop_gate_off(types.SimpleNamespace(lib=lib)):
                enqueue_node()
        else:
            enqueue_node()                      # MUTANT: the warm-up queues its node
        return host_sync()

    assert warmup(True)
    assert not warmup(False)


def test_capture_runs_the_eager_warmups_under_the_gate_in_source():
    src = open(pg.__file__).read()
    cap = src[src.index("    def capture(self) -> None:"):src.index("        # formhp-peercache-1028")]
    gate, graph = "with memop_gate_off(self.kernels):", "g = torch.cuda.CUDAGraph()"
    assert cap.count(gate) == cap.count(graph) == 3                                             # the rounds, the same rounds in the chain (v100-1224: FLLIPER_FORMHP_PEER_BOTH_ROWS), the arm graphs
    i = -1
    for _ in range(3):                                                                         # each warm-up inside the gate, its capture after it (gate on)
        i = cap.index(gate, i + 1)
        assert cap.index("p.run()" if "ap.run()" in cap[i: i + 120] else "prog.run()", i) < cap.index(graph, i) < (cap.index(gate, i + 1) if gate in cap[i + 1:] else len(cap))
    v = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    cv = v[v.index("    def _capture(self, buckets"):v.index("    def _capture(self, buckets") + 3200]
    assert "with mm.memop_gate_off(self.K):" in cv and "if self.memop_on:" in cv
    assert cv.index("with mm.memop_gate_off(self.K):") < cv.index("torch.cuda.CUDAGraph()")
    # MUTANT 'Freigabe fehlt' (the gate removed from the 3080 warm-up) is caught by the structural check above
    mut = cap.replace("with memop_gate_off(self.kernels):", "if True:")
    assert mut.count("with memop_gate_off(self.kernels):") != 3


def test_the_word_must_live_in_own_vram_in_source():
    """(2) of the device finding: the flag the node waits for is checked by cuPointerGetAttribute(MEMORY_TYPE) at the switch; host memory = the GPU would poll over
    PCIe = no memop, named ``loc=host``."""
    src = open(XCHG_SRC).read()
    body = src[src.index("int formhp_xchg_peerwait_memop_enable("):src.index("int formhp_xchg_peerwait_memop_gate(")]
    assert "cuPointerGetAttribute" in body and "CU_MEMORYTYPE_DEVICE" in body and "loc=host" in body and "loc=vram" in body
    assert "own_win" in body
    py = open(PEERMEMOP).read()
    assert "ctypes.c_void_p(int(ep.own_win or 0))" in py


def test_scope_switch_bisects_to_the_idle_arm_wait(monkeypatch):
    """7xc5c4 bisect: scope=arm keeps the node only in front of the pre-armed idle wait (the between-rounds burn); named in the setup line."""
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    monkeypatch.delenv("FLLIPER_FORMHP_PEERWAIT_MEMOP_SCOPE", raising=False)
    assert mm.peerwait_memop_scope() == "all"
    monkeypatch.setenv("FLLIPER_FORMHP_PEERWAIT_MEMOP_SCOPE", "arm")
    assert mm.peerwait_memop_scope() == "arm"
    got = []

    def enable(dev, win, base, L, M, on, buf, n):
        buf.value = b"loc=vram ok"
        return 0

    def scope(v):
        got.append(v)
        return 0

    lib = types.SimpleNamespace(formhp_xchg_peerwait_memop_enable=enable, formhp_xchg_peerwait_memop_scope=scope)
    ok, why = pg.peerwait_memop_setup(types.SimpleNamespace(lib=lib), _ep(), types.SimpleNamespace(type="cuda", index=0))
    assert ok and got == [1] and why.endswith("scope=arm")
    src = open(XCHG_SRC).read()
    body = src[src.index("static void peerwait_memop_node("):]
    body = body[:body.index("\n}\n")]
    assert "g_peerwait_memop_scope == 1 && !arm" in body


def test_memop_lines_carry_counter_base_and_geometry():
    """(4) of the 7xc5c4 order: the parity arithmetic depends on counter_base / L / M -- the boot line says them, on every card."""
    src = open(pg.__file__).read()
    seg = src[src.index('logger.info("%s MEMOP %s rank=%s seat=%s why=%s counter_base='):][:700]
    assert "counter_base=%#x L=%s M=%s req_flag_off=%s" in seg
    v = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    assert "counter_base={int(self.ep.counter_base):#x}" in v and "M={int(self.ep.max_uses_per_window)}" in v


def test_deadline_dump_dumps_only_the_signalled_thread():
    dd = open(os.path.join(MOE, "formhp_deadline_dump.py")).read()
    assert "all_threads=False" in dd and "all_threads=True" not in dd


def test_guard_message_names_layer_and_memop_state():
    src = open(pg.__file__).read()
    i = src.index('if reason == C["FORMHP_ABORT_HOST_RELEASE"]:')
    seg = src[i:i + 1400]
    assert "ended at layer" in seg and "request flag word now" in seg and "stood at layer" in seg


def test_cuda_source_compiles_for_sm86_and_sm120(tmp_path):
    nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
    if nvcc is None:
        pytest.skip("nvcc not found")
    obj = tmp_path / "x.o"
    cmd = [nvcc, "-std=c++17", "-gencode", "arch=compute_120,code=sm_120", "-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_70,code=sm_70", "-O2", "-Xptxas", "-Werror",
           "-Werror", "all-warnings", "-Xcompiler", "-fPIC", "-c", XCHG_SRC, "-o", str(obj)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if "Unsupported gpu architecture 'compute_70'" in r.stderr:       # the nvcc of CUDA 13 knows the V100 no more: hers is that of 12.8, and the other two are held here
        cmd = [a for i, a in enumerate(cmd) if "compute_70" not in a and not (a == "-gencode" and "compute_70" in cmd[i + 1])]
        r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    nm = shutil.which("nm")
    if nm:
        syms = subprocess.run([nm, "-g", str(obj)], capture_output=True, text=True).stdout
        for s in ("formhp_peerwait_memop_bit", "formhp_xchg_peerwait_memop_enable", "formhp_xchg_peerwait_memop_state"):
            assert s in syms, s


# -- nemochonk-1219 (m1x): the arm graph of the C++ round loop is a graph of its OWN -- a declined request is never lowered there ----------------------
ARM_ARGS = [pg.PeerEndpointC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
LV = int(pg.C["FORMHP_DSTATE_LAST_VALUE"])


def _solo_world(sim, L=28, M=64, base=0):
    """The geometry of the device of 19.12. (L 28, M 64, counter_base 0): window, d_state, the abort mirror + started word, `arm(rows, solo)` = the arm kernel."""
    sim.formhp_sim_peer_arm_wait.argtypes = ARM_ARGS
    sim.formhp_sim_peer_arm_wait_solo.argtypes = ARM_ARGS
    sim.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    sim.formhp_sim_peerwait_drain_enable.argtypes = [ctypes.c_int]
    z = lambda n: torch.zeros(n, dtype=torch.int64)  # noqa: E731
    W = types.SimpleNamespace(L=L, M=M, base=base, win=torch.zeros(4096, dtype=torch.uint8), host_win=torch.zeros(4096, dtype=torch.uint8), st=z(16), mirror=z(16),
                              h=torch.zeros(256, dtype=torch.uint8), ids=torch.zeros(16, dtype=torch.int32), w=torch.zeros(16, dtype=torch.float32),
                              arm_w=torch.tensor([-1, 0, -1], dtype=torch.int64))

    def ep():
        e = pg.PeerEndpointC()
        e.own_win, e.host_win, e.d_state, e.abort_mirror = W.win.data_ptr(), W.host_win.data_ptr(), W.st.data_ptr(), W.mirror.data_ptr()
        e.layers_per_round, e.max_uses_per_window, e.counter_base = L, M, base
        e.req_flag_off, e.req_slot_off = 0, 64
        e.hidden, e.topk, e.deadline_ns, e.part_bytes, e.probe_mask = 8, 1, 10**9, 4, 255
        return e

    W.ep = ep
    W.use = lambda rnd, layer: (base + (rnd * L + layer) * M + 1) & M32
    W.flag = lambda: int(W.win[:4].view(torch.int32).item()) & M32
    W.setflag = lambda v: W.win[:4].view(torch.int32).__setitem__(0, v if v < (1 << 31) else v - (1 << 32))
    W.header = lambda seq, chunk, n_chunks, rows: W.win[64:80].view(torch.int32).copy_(torch.tensor([seq, chunk, n_chunks, rows], dtype=torch.int32))
    W.started_ptr = W.mirror.data_ptr() + 64
    W.arm = lambda rows, solo=True: (sim.formhp_sim_peer_arm_wait_solo if solo else sim.formhp_sim_peer_arm_wait)(
        ep(), W.h.data_ptr(), W.ids.data_ptr(), W.w.data_ptr(), rows, 0, W.arm_w.data_ptr(), W.started_ptr, 32)
    W.body0 = lambda rows: sim.formhp_sim_peer_wait(ep(), W.h.data_ptr(), W.ids.data_ptr(), W.w.data_ptr(), rows, 0, 32)
    W.node0 = lambda: satisfied(W.flag(), *bit_of(sim, base, L, M, 0)[1:])     # would the layer-0 memop node of the NEXT launch pass on the word now in the flag?
    return W


@pytest.mark.parametrize("hdr, code", [((28, 0, 1, 4), pg.SOFT_ROWS), ((28, 1, 3, 1), pg.SOFT_CHUNKS), ((28, 0, 1, 1), pg.SOFT_CTRL)])
def test_a_solo_arm_leaves_a_declined_request_standing(sim, hdr, code):
    """The arm graph of the C++ loop holds the arm kernel and nothing behind it: the node that follows is the layer-0 node of the NEXT launch (the engine's re-arm with the
    header's rows, the classic arm, the body's plain wait), and it waits for the parity of the standing request. The solo arm declines softly and leaves the request word
    exactly where it is -- no record, nothing for Python to put back. The arm INSIDE a round graph (solo off) keeps rule A1: remembered and lowered for layer 1.
    All three declines that meet a request: another row count (the engine re-arms), a prefill window (the eager loop / the pieces serve it), a control record that came
    with the request (Python applies it, the classic arm takes the same request)."""
    W = _solo_world(sim)
    if code == pg.SOFT_CTRL:                              # a COMMIT is pending in the control inbox: flag at 2048 >= the wanted record 5, header at 2112, kind word (+8) = 2
        W.arm_w.copy_(torch.tensor([2048, 5, 2112], dtype=torch.int64))
        W.win[2048:2052].view(torch.int32)[0] = 5
        W.win[2120:2124].view(torch.int32)[0] = 2
    sim.formhp_sim_peerwait_drain_enable(1)
    try:
        u0 = W.use(1, 0)                                  # 0x701: the first decode round of boot bar1s (seq 28)
        for solo in (True, False):
            W.st.zero_()
            W.st[0] = 1                                   # round 1
            W.setflag(u0)
            W.header(*hdr)
            W.arm(1, solo)                                # armed with the GUESSED row count 1
            assert pg.soft_code(int(W.st[1].item())) == code and int(W.mirror[8].item()) == 0      # declined softly, nothing consumed / started
            if solo:
                assert W.flag() == u0 and int(W.st[7].item()) == 0                                  # untouched, nothing remembered
                assert W.node0()                                                                    # the re-arm's node passes
            else:
                assert W.flag() == (u0 - W.M) & M32 and int(W.st[7].item()) == ((1 << 32) | u0)     # A1: lowered for layer 1, remembered for the last layer
                assert not W.node0()                                                                # ... which is exactly what parks a layer-0 node launched next
    finally:
        sim.formhp_sim_peerwait_drain_enable(0)


def test_mutant_solo_arm_lowering_the_request_is_red(tmp_path_factory):
    """MUTANT 'Solo senkt die Anfrage' (-DFORMHP_PEERWAIT_SOLO_MUTANT): the solo arm walks back to the behaviour of 19.12. -- the request is lowered, the next launch's
    layer-0 node does not pass."""
    lib = _build(tmp_path_factory, "spinwait_solo_mut", "-DFORMHP_PEERWAIT_SOLO_MUTANT=1")
    W = _solo_world(lib)
    lib.formhp_sim_peerwait_drain_enable(1)
    try:
        u0 = W.use(1, 0)
        W.st[0] = 1
        W.setflag(u0)
        W.header(28, 0, 1, 4)
        W.arm(1, True)
        assert W.flag() == (u0 - W.M) & M32 and not W.node0()
    finally:
        lib.formhp_sim_peerwait_drain_enable(0)


def test_a_solo_arm_released_without_a_request_parks_the_next_arm_again(sim):
    """No request stands: the mirror ends the idle spin (the host's release flipped the word to layer 0's parity so the node let go, or the control wake wrote such a
    word). The solo arm steps that word down ONCE, so the next arm's node parks instead of spinning; a word that already parks is left alone; with the switch off nothing
    is written."""
    W = _solo_world(sim)
    prev = W.use(0, W.L - 1)                              # 0x6c1: the last request of the round before (parity of an odd layer: the layer-0 node parks on it)
    try:
        for on in (1, 0):
            sim.formhp_sim_peerwait_drain_enable(on)
            W.st.zero_()
            W.st[0] = 1
            flipped = (prev - W.M) & M32                  # PeerWaitRelease.begin(): U -> U - M, the node passes
            W.setflag(flipped)
            assert W.node0()
            W.mirror[0] = pg.soft_word(pg.SOFT_IDLE, 28)
            W.arm(1, True)
            assert pg.soft_code(int(W.st[1].item())) == pg.SOFT_IDLE and int(W.st[7].item()) == 0
            if on:
                assert W.flag() == (prev - 2 * W.M) & M32 and not W.node0()      # parked again, same parity as the original, still older than every use to come
            else:
                assert W.flag() == flipped
        sim.formhp_sim_peerwait_drain_enable(1)
        W.st.zero_()
        W.st[0] = 1
        W.setflag(prev)                                   # already parks the next node (a release whose flip never happened): untouched
        W.arm(1, True)
        assert W.flag() == prev
    finally:
        W.mirror[0] = 0
        sim.formhp_sim_peerwait_drain_enable(0)


class _LoopWorld:
    """The C++ round engine (formhp_peer_loop) on the host-simulated stream, with the REAL kernel bodies and the memop NODE in front of every wait: a node passes when the
    request flag carries its layer's parity (what cuStreamWaitValue32 does) and PARKS otherwise -- a parked node is counted and, after `park_s`, ended the way the host's
    abort ends it on the card (the mirror), so the test never hangs."""

    def __init__(self, sim, *, solo, park_s=1.0):
        self.W = W = _solo_world(sim)
        self.sim, self.solo, self.park_s = sim, solo, park_s
        self.drv = pg.HostSimDriver()
        z = lambda n: torch.zeros(n, dtype=torch.int64)  # noqa: E731
        self.snap, self.pre, self.arm_h = z(8), z(2), z(3)
        cfg = pg.LoopCfgC()
        cfg.stream, cfg.arm_event, cfg.body_event = self.drv.stream, self.drv.arm_event, self.drv.body_event
        cfg.started_addr = W.started_ptr
        cfg.snap_addr, cfg.pre_host, cfg.pre_dev = self.snap.data_ptr(), self.pre.data_ptr(), W.st.data_ptr()
        cfg.arm_host, cfg.arm_dev = self.arm_h.data_ptr(), W.arm_w.data_ptr()
        cfg.spin_ns = 30_000
        cfg.snap_abort_idx, cfg.snap_value_idx = pg.ST_ABORT, LV
        self.cfg = cfg
        self.loop = pg.PeerLoopCpp(pg.peer_loop_lib(), self.drv, cfg)
        self.log, self.parked = [], []
        for rows in (1, 4):
            self.loop.set_graph(rows, self.drv.register(lambda r=rows: self._arm(r)), self.drv.register(lambda r=rows: self._body(r)))

    def _node(self, what):
        t0 = time.perf_counter()
        while not self.W.node0():
            if time.perf_counter() - t0 > self.park_s:
                self.parked.append(what)
                self.W.mirror[0] = pg.soft_word(pg.SOFT_STOP, 0)     # the host's end releases the spin behind the node
                return
            time.sleep(0.0005)

    def _arm(self, rows):
        self._node(("arm", rows))
        self.W.arm(rows, self.solo)
        self.log.append(("arm", rows, pg.soft_code(int(self.W.st[1].item())), self.W.flag()))
        self.snap.copy_(self.W.st[:8])

    def _body(self, rows):
        self._node(("body", rows))
        self.W.body0(rows)                                           # the plain layer-0 wait re-reads the same unconsumed request
        self.log.append(("body", rows, int(self.W.st[1].item()), self.W.flag()))
        self.snap.copy_(self.W.st[:8])

    def close(self):
        self.loop.close()


def _first_decode_round(sim, *, solo):
    """Boot bar1s of 19.12., on the CPU: round 1 is armed with the guessed row count 1 while the flag still holds the prefill's last request (0x6c1, the layer-0
    node parks); the host's first decode request comes with 4 rows (seq 28, use 0x701)."""
    lw = _LoopWorld(sim, solo=solo)
    W = lw.W
    sim.formhp_sim_peerwait_drain_enable(1)
    try:
        W.setflag(W.use(0, W.L - 1))
        assert lw.loop.submit(1, 1, (-1, 0, -1)) == 0
        time.sleep(0.05)
        assert lw.log == [] and lw.parked == []                      # armed, the node waits: no kernel ran (no spin on the card)
        W.header(28, 0, 1, 4)
        W.setflag(W.use(1, 0))                                       # the host's put
        res = lw.loop.wait(10.0)
        assert res is not None
        return lw, res
    finally:
        sim.formhp_sim_peerwait_drain_enable(0)
        W.mirror[0] = 0


def test_engine_rearm_after_a_rows_decline_passes_its_node_and_serves_the_round(sim):
    """THE DEFECT of 19.12. as a round: the armed program has the wrong row count, the arm declines (soft ROWS), the ENGINE re-arms the right program at once -- with no
    Python in between. Its layer-0 node must pass on the standing request, the arm must start the round, the body must consume it: served, one row fix, the request word
    never moved."""
    lw, res = _first_decode_round(sim, solo=True)
    try:
        u0 = lw.W.use(1, 0)
        assert res.status == pg.LOOP_SERVED and res.rows == 4 and res.row_fixes == 1, (res.status, res.rows, res.row_fixes, lw.log, lw.parked)
        assert lw.parked == []
        assert lw.log == [("arm", 1, pg.SOFT_ROWS, u0), ("arm", 4, None, u0), ("body", 4, 0, u0)]
        assert int(lw.W.mirror[8].item()) == 2                       # the started word: round + 1
    finally:
        lw.close()


def test_mutant_arm_inside_a_round_graph_parks_the_engines_rearm(sim):
    """MUTANT (the launcher's solo switch not set = the tree before this fix): the declining arm lowers the request for a layer 1
    that is not in its graph, the engine's re-arm PARKS behind its own node (flag = U_0 - M, the host's request is in the slot) until the host's end -- the round is
    never served. On the card: 'deadline_done raised by participant 2 at seq 28' one second later."""
    lw, res = _first_decode_round(sim, solo=False)
    try:
        u0 = lw.W.use(1, 0)
        assert lw.parked == [("arm", 4)] and res.status == pg.LOOP_ARM_ENDED and res.row_fixes == 1
        assert lw.log[0] == ("arm", 1, pg.SOFT_ROWS, (u0 - lw.W.M) & M32)
    finally:
        lw.close()


def test_end_takes_the_devices_repark_for_what_it_is():
    """Boots of 19.12.: every idle release printed 'the flag moved on (0xffffcac0, was 0xffffcb40) -- the request stands' -- with no request anywhere. The released arm
    stepped OUR flipped word down once more (the next arm's node parks again); end() counts that and says nothing. A real request still stops the release by name."""
    msgs = []
    w = Word(0xffffcb40)
    rel = pg.PeerWaitRelease(w.cas, 64, name="rank1", emit=msgs.append, expect=(6, 0))
    rel.begin()
    assert w.v == 0xffffcb00 and rel.flips == 1
    w.put(0xffffcac0)                                                # the released arm kernel: one more step (formhp_peerwait_drain_next)
    rel.end()
    assert msgs == [] and rel.reparks == 1 and w.v == 0xffffcac0
    assert "reparks=1" in rel.state() and "found=0xffffcb40" in rel.state() and "flipped_to=0xffffcb00" in rel.state()
    rel.begin()                                                      # the next idle release starts from the stepped word
    assert w.v == 0xffffca80
    w.put(0x701)                                                     # the host's request lands
    rel.end()
    assert len(msgs) == 1 and "the flag moved on (0x701, was 0xffffcac0)" in msgs[0] and w.v == 0x701
    rel.close()


def test_arm_solo_switch_brackets_the_arm_graphs_launch(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_memop as mm

    calls = []

    def setter(on):
        calls.append(int(on))
        return 0

    with mm.memop_arm_solo(types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_arm_solo=setter))) as took:
        assert took is True and calls == [1]
    assert calls == [1, 0]                                           # the previous value is put back: an arm inside a round graph launched afterwards is NOT solo
    with mm.memop_arm_solo(types.SimpleNamespace(lib=types.SimpleNamespace())) as took:
        assert took is False                                         # a stand-in library without the entry: a no-op
    with mm.memop_arm_solo(object()) as took:
        assert took is False
    seen = []
    gr = types.SimpleNamespace(kernels=types.SimpleNamespace(lib=types.SimpleNamespace(formhp_xchg_peerwait_arm_solo=setter),
                                                             arm_wait=lambda *a: seen.append(list(calls))),
                               h_buf=torch.zeros(4, 8), ids_buf=torch.zeros(4, 1), w_buf=torch.zeros(4, 1), arm=None, started_dev=0, snapshot=lambda: seen.append("snap"))
    calls.clear()
    pg.PeerArmProgram(gr, 2).run()
    assert seen == [[1], "snap"] and calls == [1, 0]                 # the arm kernel is launched INSIDE the bracket, the snapshot after it


def test_solo_arm_is_wired_in_source():
    src = open(XCHG_SRC).read()
    b = _launcher_body(src, "formhp_xchg_launch_peer_arm_wait")
    assert "(formhp_u64*) started, (int32_t) g_peerwait_arm_solo);" in b            # baked into the kernel's parameters at capture
    assert "int formhp_xchg_peerwait_arm_solo(int on)" in src
    drain = src[src.index("__device__ __forceinline__ void formhp_peerwait_drain_next"):]
    drain = drain[:drain.index("\n}\n")]
    assert "if (is_request && solo) return;" in drain
    assert drain.index("if (is_request && solo) return;") < drain.index("st[FORMHP_PEERWAIT_DRAIN] = (1ull << 32)")      # BEFORE the record: nothing to put back
    core = src[src.index("formhp_peer_wait_core("):src.index("formhp_xchg_peer_wait_kernel(")]
    assert "if (s_skip) formhp_peerwait_drain_next(ep, layer, use);" in core         # the in-round waits keep rule A1 (their next layer IS in the graph)
    py = open(pg.__file__).read()
    arm = py[py.index("class PeerArmProgram:"):py.index("# instrument", py.index("class PeerArmProgram:"))]
    assert "with memop_arm_solo(gr.kernels):\n            gr.kernels.arm_wait(0, self.h, self.ids, self.w, gr.arm, gr.started_dev)" in arm
    rnd = py[py.index("class PeerRoundProgram:"):py.index("class PeerArmProgram:")]
    assert "memop_arm_solo" not in rnd                                               # the full-graph pre-arm (layers behind it) is not solo
    v = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    assert "arm_solo" not in v                                                       # the V100's graphs carry the round behind the arm (its cold split is off with the memop on)
    assert 'self.idle_split_on, self.idle_split_why = False, "memop on"' in v


def test_state_line_names_a_lowered_request(caplog):
    """The instrument for a round the HOST'S END cut off with the memop on: one line with the flag against this round's use, the header in the slot, the release's and the
    engine's state. The signature of 19.12. is named in words."""
    import logging as _logging

    L, M = 28, 64
    u0 = (28 * M + 1) & M32
    w = Word((u0 - M) & M32)                                         # 0x6c1: the request of seq 28 one step down -- what the re-armed node parked on
    rel = pg.PeerWaitRelease(w.cas, M, name="rank1", emit=lambda m: None)
    res = types.SimpleNamespace(rows=4, status=pg.LOOP_ARM_ENDED, row_fixes=1)
    mirror = torch.zeros(16, dtype=torch.int64)

    def me_for(header):
        ex = types.SimpleNamespace(rank=1, _use=lambda r, layer, k: (r * L + layer) * M + 1, _read_header=lambda slot: header,
                                   geometry=types.SimpleNamespace(peer_req_slot=lambda k: 64))
        return types.SimpleNamespace(exchange=ex, layers=L, _h_state=torch.zeros(8, dtype=torch.int64), _flag_now=lambda: w.v, memop_release=rel,
                                     ep=types.SimpleNamespace(counter_base=0, layers_per_round=L, max_uses_per_window=M), started_ptr=int(mirror.data_ptr()) + 64,
                                     mirror=types.SimpleNamespace(ptr=int(mirror.data_ptr())), loop=types.SimpleNamespace(stats=lambda: {"fixes": 1}))

    with caplog.at_level(_logging.WARNING, logger=pg.logger.name):
        pg.FormhpPeerGraphRuntime._memop_state_line(me_for((28, 0, 1, 4)), 1, 1, res, "host end (stop)")
        pg.FormhpPeerGraphRuntime._memop_state_line(me_for((27, 0, 1, 29)), 1, 1, res, "host end (stop)")
        w.put(u0)
        pg.FormhpPeerGraphRuntime._memop_state_line(me_for((28, 0, 1, 4)), 1, 1, res, "host end (eof)")
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PEERWAIT STATE" in r.getMessage()]
    assert len(lines) == 3
    assert "rows=1->4" in lines[0] and "row_fixes=1" in lines[0] and "flag=0x6c1 use0=0x701" in lines[0]
    assert "the request of THIS round is in the slot but the flag is OLDER than its use" in lines[0] and "layer-0 node parks" in lines[0]
    assert "no request of this round" in lines[1]
    assert "the request of this round stands" in lines[2] and "layer-0 node passes" in lines[2]
    src = open(pg.__file__).read()
    run = src[src.index("    def _run_cpp(self, rows: int"):src.index("    def _memop_state_line(self")]
    assert "if self.memop_on and (gone is not None or getattr(self, \"_wake_end\", None)):" in run     # only a round the host's end cut off: no line in normal rounds


def test_control_wake_spares_a_peer_whose_flag_lies_in_host_memory():
    """nemochonk-422b (boot13, tausch3): the wake of a V100 lands late and takes the layer-1 request away -- such a peer never parks on a memop, it gets none."""
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_control as fc

    _, stub = _control_stub()
    fc.HostControl._wake_idle_peers(stub)
    both = [w[0] for w in stub.ex.writes]
    assert both == [1, 2]                                                      # no route names (every other boot): as before
    stub.ex.writes.clear()
    stub.ex.transport = NS(route_names=lambda: {1: "bar1", 2: "host_staged"})
    fc.HostControl._wake_idle_peers(stub)
    assert [w[0] for w in stub.ex.writes] == [1] and stub.peer_wakes_skipped == 1


def test_a_late_wake_takes_the_next_request_away():
    """The order of the crash on one flag word: request of layer 1, then the delayed wake -- the peer's wait is not satisfied any more."""
    from flliper.srt.layers.moe import formhp_control as fc
    from flliper.srt.layers.moe.formhp_exchange import seq_not_older

    _, stub = _control_stub()
    fc.HostControl._wake_idle_peers(stub)
    late = stub.ex.writes[0][2]
    use1 = stub.ex._use(int(stub.round_fn()), 1, 0)
    assert seq_not_older(use1, use1) and not seq_not_older(late, use1)
