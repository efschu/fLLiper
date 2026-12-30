# SPDX-License-Identifier: Apache-2.0
"""formhp-d2d-1029 Q1 review: FORMHP-PEER-ORDER (the boot probe of payload -> flag order) + the per-seat read-back bits. CPU only.

The REAL kernel bodies (formhp_xchg_kernels.cu over the host simulation, formhp_host_sim.h). Pinned:
  * SOLL 4: which put reads back for which ``readback`` word -- the sim logs every relaxed sys-scope u32 load (in a put kernel that load IS
    the read-back): peer put / peer grid put 0/1/2/3 -> 0/1/0/1 loads; host put / host grid put 0/1/2/3 -> 0/2/0/2, FENCE_ONCE + SEAT0
    -> one load in seat 0's window, + SEAT1 -> one in seat 1's. MUTANT M2 (peer put ``if (ep.readback)``, Q1 section 6) is built from a
    patched copy of the source and caught by the same check;
  * the probe's pattern: every partial form (bf16 / fp32 source x bf16 / fp32 wire) and the request through the real puts arrive word for
    word as formhp_order_expect says; a stale 16-B word, a wrong header, a missing flag and a missing credit are each counted by name;
  * end to end, three ranks in threads on CPU windows: ``run_boot_probe`` (three gathers each, the grid puts, two row sizes) PASSES and
    restores every window byte; a broken seat-1 partial put FAILS exactly edge up1 (read-back back for that edge only, the other three
    stay without it), the line names round and word;
  * ``decide`` (UNTESTED keeps the read-back on all edges), the endpoint words (host seat bits, peer READBACK_ON, no verdict = unchanged),
    the named fields of the ON lines (SOLL 3), the DevCtl / RO reader (MUSS 2).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import itertools
import queue
import shutil
import subprocess
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_peer_order as po
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
HID, TOPK, THREADS = 64, 4, 8


def _build(tmp_path_factory, name, csrc=None):
    out = str(tmp_path_factory.mktemp(name) / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", csrc or ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    _argtypes(lib)
    lib._sim_path = out
    return lib


def _argtypes(lib):
    lib.formhp_sim_put.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_putgrid.argtypes = [ops.XchgEndpointC, ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32,
                                       i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    lib.formhp_sim_peer_putgrid.argtypes = [pg.PeerEndpointC, vp, i32, i32, vp, i32, i32, i32]
    lib.formhp_sim_order_prep.argtypes = [po.OrderTxC, u32, i32]
    lib.formhp_sim_order_verify.argtypes = [po.OrderRxC, u32, i32]
    lib.formhp_sim_relaxed_log.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.formhp_sim_relaxed_log.restype = ctypes.c_uint64
    lib.formhp_order_expect_host.argtypes = [u32] * 9
    lib.formhp_order_expect_host.restype = u32


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _build(tmp_path_factory, "order")


def _private(lib, tag):
    """A private copy of the sim library (own function statics and own blockIdx / gridDim globals: one per rank and stream)."""
    path = f"{lib._sim_path}.{tag}.{next(_SEQ)}.so"
    shutil.copy(lib._sim_path, path)
    p = ctypes.CDLL(path)
    _argtypes(p)
    return p


_SEQ = itertools.count()


# ---------------------------------------------------------------------------------------------------------------------------------------
# SOLL 4: read-back loads per put and readback word (kills M2)
# ---------------------------------------------------------------------------------------------------------------------------------------
def _relaxed(lib):
    buf = (ctypes.c_uint64 * 64)()
    n = int(lib.formhp_sim_relaxed_log(buf, 64))
    return n, [int(buf[i]) for i in range(min(n, 64))]


def _peer_ep(host_win, own_win, word, part_bytes=2, src_bf16=1):
    ep = pg.PeerEndpointC()
    ep.own_win, ep.host_win = own_win.data_ptr(), host_win.data_ptr()
    ep.d_state = None                                                # (the caller's, who holds it)
    ep.deadline_ns, ep.layers_per_round, ep.max_uses_per_window = 10**9, 4, 1
    ep.req_flag_off, ep.req_slot_off, ep.host_consumed_flag_off, ep.host_part_flag_off, ep.host_part_slot_off = 0, 64, 0, 16, 64
    ep.counter_base, ep.hidden, ep.topk, ep.readback, ep.probe_mask, ep.seat = 5, HID, TOPK, word, 255, 0
    ep.part_bytes, ep.src_bf16 = part_bytes, src_bf16
    return ep


def peer_readback_loads(lib, word, grid=False):
    host = torch.zeros(64 + 16 + 8 * HID * 4 + 256, dtype=torch.uint8)
    own = torch.zeros(4096, dtype=torch.uint8)
    state = torch.zeros(8, dtype=torch.int64)
    ep = _peer_ep(host, own, word)
    ep.d_state = state.data_ptr()
    part = torch.randn(8, HID).to(torch.bfloat16)
    lib.formhp_sim_relaxed_reset()
    if grid:
        gctl = torch.zeros(8, dtype=torch.int64)
        lib.formhp_sim_peer_putgrid(ep, part.data_ptr(), 8, 1, gctl.data_ptr(), 3, THREADS, 0)
    else:
        lib.formhp_sim_peer_put(ep, part.data_ptr(), 8, 1, THREADS)
    n, addrs = _relaxed(lib)
    slot = host.data_ptr() + 64
    assert all(a == slot for a in addrs), "a peer put's relaxed load is its read-back of its own partial slot"
    return n


def _host_eps(peers, host, word):
    x = ops.XchgEndpointC()
    x.peer_win[0], x.peer_win[1] = peers[0].data_ptr(), peers[1].data_ptr()
    x.host_win, x.d_state, x.trace = host.data_ptr(), None, None     # (d_state: the caller's, who holds it)
    x.deadline_ns, x.layers_per_round, x.max_uses_per_window = 10**9, 4, 1
    x.peer_req_flag_off, x.peer_consumed_flag_off, x.peer_req_slot_off = 0, 16, 64
    x.host_part_flag_off[0], x.host_part_flag_off[1] = 0, 16
    x.host_part_slot_off[0], x.host_part_slot_off[1] = 64, 64 + 16 + 8 * HID * 4
    x.counter_base, x.hidden, x.topk, x.readback, x.probe_mask, x.part_bytes = 5, HID, TOPK, word, 0, 2
    return x


def host_readback_loads(lib, word, grid=False):
    """(loads, loads in seat 0's window, loads in seat 1's window) of ONE host put."""
    peers = [torch.zeros(64 + 16 + 8 * (HID * 2 + TOPK * 8) + 256, dtype=torch.uint8) for _ in range(2)]
    host = torch.zeros(4096 * 4, dtype=torch.uint8)
    state = torch.zeros(8, dtype=torch.int64)
    x = _host_eps(peers, host, word)
    x.d_state = state.data_ptr()
    h = torch.randn(8, HID).to(torch.bfloat16)
    ids = torch.randint(0, 16, (8, TOPK), dtype=torch.int32)
    w = torch.rand(8, TOPK)
    lib.formhp_sim_relaxed_reset()
    if grid:
        d = ops.DoorEndpointC()
        from flliper.srt.layers.moe import formhp_door as D

        lay = D.MailboxLayout(max_rows=8, hidden=HID, topk=TOPK, nslot=2)
        door = torch.zeros(lay.total_bytes + 256, dtype=torch.uint8)
        d.door, d.d_state, d.trace = (door.data_ptr() + 127) // 128 * 128, state.data_ptr(), None
        d.geom = ops.GeomC(8, HID, TOPK, 2)
        d.deadline_ns, d.layers_per_round, d.self_, d.n_mirrors = 10**9, 4, 0, 0
        d.probe_mask, d.load_mode, d.claim_mode = int(ops.C["FORMHP_DOOR_PROBE_MASK"]), 0, 0
        tier = torch.zeros(16, dtype=torch.uint8)
        seat = torch.zeros(ops.SEAT_CTL_WORDS, dtype=torch.int64)
        dids = torch.full((8, TOPK), -1, dtype=torch.int32)
        dw = torch.zeros(8, TOPK)
        dctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
        gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64)
        lib.formhp_sim_putgrid(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), 8, 3, tier.data_ptr(), 16, seat.data_ptr(), dids.data_ptr(),
                               dw.data_ptr(), dctl.data_ptr(), gctl.data_ptr(), 2, 0, 3, THREADS, 0)
    else:
        lib.formhp_sim_put(x, h.data_ptr(), ids.data_ptr(), w.data_ptr(), 8, 3, THREADS)
    n, addrs = _relaxed(lib)
    s0 = sum(1 for a in addrs if a == peers[0].data_ptr() + 64)
    s1 = sum(1 for a in addrs if a == peers[1].data_ptr() + 64)
    assert s0 + s1 == n
    return n, s0, s1


def check_readback_counts(lib):
    """The SOLL 4 table; returns the list of mismatches (empty = every put reads back exactly where its word says)."""
    bad = []
    for grid in (False, True):
        for word, want in ((0, 0), (1, 1), (2, 0), (3, 1)):
            got = peer_readback_loads(lib, word, grid)
            if got != want:
                bad.append(f"peer {'grid' if grid else 'put'} readback={word}: {got} loads, want {want}")
        for word, want in ((0, (0, 0, 0)), (1, (2, 1, 1)), (2, (0, 0, 0)), (3, (2, 1, 1)), (2 | 4, (1, 1, 0)), (2 | 8, (1, 0, 1)),
                           (4 | 8, (2, 1, 1))):
            got = host_readback_loads(lib, word, grid)
            if got != want:
                bad.append(f"host {'grid' if grid else 'put'} readback={word}: (loads, seat0, seat1) {got}, want {want}")
    return bad


def test_readback_loads_per_word(sim):
    assert check_readback_counts(sim) == []
    assert ops.READBACK_SEAT0 == 4 and ops.READBACK_SEAT1 == 8


def test_mutant_m2_is_caught(tmp_path_factory):
    """Q1 section 6 M2: the peer put's ``ep.readback & FORMHP_READBACK_ON`` -> ``ep.readback`` (bit 1 alone re-enables the read-back)."""
    root = tmp_path_factory.mktemp("m2")
    moe = os.path.dirname(ops.CSRC_DIR)
    csrc = os.path.join(str(root), "moe", "formhp_csrc")
    shutil.copytree(ops.CSRC_DIR, csrc)
    shutil.copy(os.path.join(moe, "formhp_door_protocol.h"), os.path.join(str(root), "moe", "formhp_door_protocol.h"))
    p = os.path.join(csrc, "formhp_xchg_kernels.cu")
    src = open(p).read()
    old = "        if (ep.readback & FORMHP_READBACK_ON) (void) formhp_ld_relaxed_sys_u32((const uint32_t*) slot);  // non-posted read behind"
    assert src.count(old) == 1
    open(p, "w").write(src.replace(old, old.replace("ep.readback & FORMHP_READBACK_ON", "ep.readback")))
    mut = _build(tmp_path_factory, "m2lib", csrc)
    bad = check_readback_counts(mut)
    print("MUTANT M2:", bad)
    assert any(b.startswith("peer put readback=2") for b in bad)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the probe's pattern and counters (prep -> REAL put -> verify)
# ---------------------------------------------------------------------------------------------------------------------------------------
class Pair:
    """One edge on CPU buffers: the sender's tx + the receiver's rx, both windows, state words."""

    def __init__(self, kind, mode=0, rows=8, deadline_ns=2 * 10**9):
        self.kind, self.mode, self.rows = kind, mode, rows
        self.send_win = torch.zeros(8192, dtype=torch.uint8)  # holds the sender's credit word at 0
        self.recv_win = torch.zeros(64 + 16 + rows * (HID * 4 + TOPK * 8) + 256, dtype=torch.uint8)
        self.state_tx = torch.zeros(8, dtype=torch.int64)
        self.state_rx = torch.zeros(8, dtype=torch.int64)
        self.tx_stats = torch.zeros(po.STATS_WORDS, dtype=torch.int64)
        self.rx_stats = torch.zeros(2 * po.STATS_WORDS, dtype=torch.int64)
        self.src = torch.zeros(rows * HID * 4, dtype=torch.uint8)
        self.ids = torch.zeros(rows * TOPK, dtype=torch.int32)
        self.w = torch.zeros(rows * TOPK, dtype=torch.int32)
        tx = po.OrderTxC()
        tx.src = self.src.data_ptr()
        tx.ids, tx.w = (self.ids.data_ptr(), self.w.data_ptr()) if kind == po.KIND_REQUEST else (None, None)
        tx.credit[0], tx.n_credit = self.send_win.data_ptr(), 1
        tx.state, tx.stats, tx.deadline_ns = self.state_tx.data_ptr(), self.tx_stats.data_ptr(), deadline_ns
        tx.kind, tx.mode, tx.salt, tx.rows, tx.hidden, tx.topk, tx.n_experts = kind, mode, 77, rows, HID, TOPK, 16
        rx = po.OrderRxC()
        rx.slot[0], rx.flag[0], rx.credit[0] = self.recv_win.data_ptr() + 64, self.recv_win.data_ptr() + 16, self.send_win.data_ptr()
        rx.state, rx.stats, rx.deadline_ns = self.state_rx.data_ptr(), self.rx_stats.data_ptr(), deadline_ns
        rx.layers_per_round, rx.max_uses_per_window, rx.counter_base, rx.layer = 4, 1, 5, 3
        rx.kind, rx.mode, rx.rows, rx.hidden, rx.topk, rx.n_experts, rx.lanes = kind, mode, rows, HID, TOPK, 16, 1
        rx.salt[0] = 77
        self.tx, self.rx = tx, rx

    def put(self, lib, r):
        if self.kind == po.KIND_PARTIAL:
            self._own = torch.zeros(4096, dtype=torch.uint8)         # (held: the endpoint has only its address)
            ep = _peer_ep(self.recv_win, self._own, 2, 4 if self.mode & po.WIRE_F32 else 2,
                          1 if self.mode & po.SRC_BF16 else 0)
            ep.d_state, ep.host_part_flag_off, ep.host_consumed_flag_off = self.state_tx.data_ptr(), 16, 32
            lib.formhp_sim_peer_put(ep, self.src.data_ptr(), self.rows, 3, THREADS)
        else:
            other, self._own = torch.zeros_like(self.recv_win), torch.zeros(4096, dtype=torch.uint8)
            x = _host_eps([self.recv_win, other], self._own, 2)
            x.d_state, x.peer_req_flag_off = self.state_tx.data_ptr(), 16
            self._other = other
            lib.formhp_sim_put(x, self.src.data_ptr(), self.ids.data_ptr(), self.w.data_ptr(), self.rows, 3, THREADS)

    def round(self, lib, r, corrupt=None):
        lib.formhp_sim_order_prep(self.tx, r, THREADS)
        self.put(lib, r)
        if corrupt is not None:
            corrupt(self)
        lib.formhp_sim_order_verify(self.rx, r, THREADS)

    def stats(self, which="rx"):
        t = self.rx_stats if which == "rx" else self.tx_stats
        return dict(zip(po.STATS, [int(v) for v in t[: len(po.STATS)].tolist()]))

    def wire_words(self):
        return po_wire_words(self.kind, self.mode, self.rows)


def po_wire_words(kind, mode, rows):
    if kind == po.KIND_REQUEST:
        return rows * HID // 2 + 2 * rows * TOPK
    return rows * HID if mode & po.WIRE_F32 else rows * HID // 2


@pytest.mark.parametrize("mode", [0, po.SRC_BF16, po.WIRE_F32, po.SRC_BF16 | po.WIRE_F32])
def test_partial_pattern_every_form(sim, mode):
    e = Pair(po.KIND_PARTIAL, mode)
    for r in (1, 2, 3):
        e.round(sim, r)
    st = e.stats()
    assert st["ok"] == 3 and st["bad"] == 0 and st["timeout"] == 0 and st["last_round"] == 3
    assert int(e.send_win[:4].view(torch.int32)[0]) == 3  # the credit of the last round, in the sender's window
    # the wire bytes ARE formhp_order_expect(round 3) word for word (the receiver's check is not vacuous)
    n = e.wire_words()
    got = e.recv_win[80: 80 + 4 * n].view(torch.int32).tolist()
    want = [sim.formhp_order_expect_host(po.KIND_PARTIAL, mode, 77, 3, j, 8, HID, TOPK, 16) for j in range(n)]
    assert [v & 0xFFFFFFFF for v in got] == want
    assert len(set(want)) > n // 2


def test_request_pattern_and_round_dependence(sim):
    e = Pair(po.KIND_REQUEST)
    e.round(sim, 1)
    w1 = e.recv_win[80: 80 + 4 * e.wire_words()].clone()
    e.round(sim, 2)
    w2 = e.recv_win[80: 80 + 4 * e.wire_words()].clone()
    st = e.stats()
    assert st["ok"] == 2 and st["bad"] == 0
    # EVERY 16-B word changes from one round to the next (a stale word can never pass)
    assert bool((w1.view(-1, 16) != w2.view(-1, 16)).any(dim=1).all())


def test_stale_word_header_timeout_credit(sim):
    e = Pair(po.KIND_PARTIAL, po.SRC_BF16)
    e.round(sim, 1)
    old = e.recv_win[80 + 16 * 7: 80 + 16 * 8].clone()

    def stale(p):  # the 16-B word 7 still holds round 1 after the flag of round 2
        p.recv_win[80 + 16 * 7: 80 + 16 * 8] = old

    e.round(sim, 2, corrupt=stale)
    st = e.stats()
    assert st["bad"] == 1 and st["first_round"] == 2 and st["first_word"] == 7 and st["words_bad"] == 1
    assert st["persist"] == 1 and st["late"] == 0 and st["ok"] == 1
    assert int(e.send_win[:4].view(torch.int32)[0]) == 2  # a bad round still credits (the probe goes on counting)

    def hdr(p):
        p.recv_win[64: 68].view(torch.int32)[0] += 1

    e.round(sim, 3, corrupt=hdr)
    st = e.stats()
    assert st["bad"] == 2 and st["hdr_bad"] == 1 and st["first_round"] == 2

    t = Pair(po.KIND_PARTIAL, po.SRC_BF16, deadline_ns=2_000_000)
    sim.formhp_sim_order_verify(t.rx, 5, THREADS)  # no put: the flag never comes
    st = t.stats()
    assert st["timeout"] == 1 and st["ok"] == 0 and int(t.state_rx[1]) != 0
    sim.formhp_sim_order_verify(t.rx, 6, THREADS)
    assert t.stats()["skipped"] == 1  # ABORT drains every later probe kernel of the card

    c = Pair(po.KIND_PARTIAL, po.SRC_BF16, deadline_ns=2_000_000)
    sim.formhp_sim_order_prep(c.tx, 4, THREADS)  # credit 0 < 3: the receiver never checked round 3
    st = c.stats("tx")
    assert st["timeout"] == 1 and int(c.state_tx[1]) != 0 and int(c.state_tx[0]) == 0  # ROUND untouched: the put would drain


# ---------------------------------------------------------------------------------------------------------------------------------------
# end to end: three ranks, run_boot_probe, the sim launcher
# ---------------------------------------------------------------------------------------------------------------------------------------
#: the sim's blockIdx / gridDim are inline variables (one for all library copies unless SIM_DEFS says -fno-gnu-unique, conftest.py): grid launches of different
#: "cards" are serialised (a grid put never waits on another card); the probe's verify / prep and the one-block puts never read them
GRID_LOCK = threading.Lock()


class SimLauncher:
    """The CUDA launcher's contract on the sim: host_run / peer_run queue their rounds on a tx and an rx worker (one private library copy
    each: own function statics), sync() drains both."""

    def __init__(self, lib, tag, corrupt=None):
        self.ltx, self.lrx = _private(lib, f"{tag}tx"), _private(lib, f"{tag}rx")
        self.q = {"tx": queue.Queue(), "rx": queue.Queue()}
        self.err = []
        self.corrupt = corrupt
        self.threads = {k: threading.Thread(target=self._work, args=(k,), daemon=True) for k in self.q}
        for t in self.threads.values():
            t.start()

    def _work(self, k):
        while True:
            job = self.q[k].get()
            try:
                job()
            except BaseException as e:  # noqa: BLE001
                self.err.append(e)
            finally:
                self.q[k].task_done()

    def host_run(self, p, rows, r0, rounds):
        tx, rx = po.OrderTxC.from_buffer_copy(p.tx), po.OrderRxC.from_buffer_copy(p.rx)
        a = p.host_args
        lt, lr = self.ltx, self.lrx

        def txjob():
            for r in range(r0, r0 + rounds):
                lt.formhp_sim_order_prep(tx, r, THREADS)
                if a["grid_ctl"]:
                    with GRID_LOCK:
                        lt.formhp_sim_putgrid(p.xep, p.dep, tx.src, tx.ids, tx.w, rows, p.layer, a["tier"], po.PROBE_EXPERTS, a["seat_ctl"],
                                              a["door_ids"], a["door_w"], a["door_ctl"], a["grid_ctl"], a["unroll"], 0, 3, THREADS, r & 1)
                else:
                    lt.formhp_sim_put(p.xep, tx.src, tx.ids, tx.w, rows, p.layer, THREADS)

        def rxjob():
            for r in range(r0, r0 + rounds):
                lr.formhp_sim_order_verify(rx, r, THREADS)

        self.q["tx"].put(txjob)
        self.q["rx"].put(rxjob)

    def peer_run(self, p, rows, r0, rounds):
        tx, rx = po.OrderTxC.from_buffer_copy(p.tx), po.OrderRxC.from_buffer_copy(p.rx)
        a = dict(p.peer_args)
        lt, lr = self.ltx, self.lrx

        def txjob():
            for r in range(r0, r0 + rounds):
                lt.formhp_sim_order_prep(tx, r, THREADS)
                if self.corrupt is not None:
                    self.corrupt(p, r)
                if a["grid_blocks"]:
                    with GRID_LOCK:
                        lt.formhp_sim_peer_putgrid(p.pep, tx.src, rows, p.layer, a["grid_ctl"], a["grid_blocks"], THREADS, r & 1)
                else:
                    lt.formhp_sim_peer_put(p.pep, tx.src, rows, p.layer, THREADS)

        def rxjob():
            for r in range(r0, r0 + rounds):
                lr.formhp_sim_order_verify(rx, r, THREADS)

        self.q["tx"].put(txjob)
        self.q["rx"].put(rxjob)

    def sync(self):  # restartable, like stream synchronisation (the probe's warm-up syncs once before the run)
        for k in self.q:
            self.q[k].join()
        if self.err:
            raise self.err[0]


class ThreadGather:
    def __init__(self, n):
        self.n, self.b, self.slots, self.lock = n, threading.Barrier(n), {}, threading.Lock()
        self.calls = [0] * n

    def make(self, rank):
        def gather(obj):
            k = self.calls[rank]
            self.calls[rank] += 1
            with self.lock:
                self.slots.setdefault(k, [None] * self.n)[rank] = obj
            self.b.wait(120)
            out = list(self.slots[k])
            self.b.wait(120)
            return out

        return gather


class _T:
    def __init__(self, wins):
        self.wins = wins

    def graph_window_ptr(self, dst):
        return int(self.wins[dst].data_ptr())

    def route_names(self):
        return {1: "bar1", 2: "bar1"}


def _world(max_rows=12):
    g0 = FormhpExchangeGeometry(host_rank=0, peers=(1, 2), hidden_size=HID, top_k=TOPK, max_decode_rows=max_rows,
                                prefill_sub_chunk_rows=max_rows, buffer_depth=2, layers_per_round=4, window_bytes=1, decode_partial_bytes=2)
    nb = max(g0.required_host_window_bytes, g0.required_peer_window_bytes)
    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2), hidden_size=HID, top_k=TOPK, max_decode_rows=max_rows,
                               prefill_sub_chunk_rows=max_rows, buffer_depth=2, layers_per_round=4, window_bytes=nb, decode_partial_bytes=2)
    wins = {r: (torch.arange(nb + 64, dtype=torch.int64) % 251).to(torch.uint8)[64:] for r in range(3)}  # non-zero contents: restored?
    exs = {r: types.SimpleNamespace(geometry=g, rank=r, window=wins[r], is_host=r == 0, exchange_mode="put", _counter_base=0x7FFFFFF0,
                                    dtype=torch.bfloat16, transport=_T(wins)) for r in range(3)}
    return g, wins, exs


def _run_world(sim, monkeypatch, corrupt=None):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER_ROUNDS", "16")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER_DEADLINE_MS", "5000")
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "1")
    g, wins, exs = _world()
    before = {r: w.clone() for r, w in wins.items()}
    tg = ThreadGather(3)
    out, errs = {}, []
    facts = {r: {"name": "NVIDIA GeForce RTX 5090" if r == 0 else "NVIDIA GeForce RTX 3080", "bdf": f"0000:1{r}:00.0", "devctl": 0x293F,
                 "ro": 1, "nosnoop": 1, "wo": 100 if r == 0 else 0} for r in range(3)}
    applied = {}

    def rank(r):
        try:
            la = SimLauncher(sim, f"r{r}", corrupt=corrupt if r == 2 else None)
            out[r] = po.run_boot_probe(exs[r], gather=tg.make(r), device="cpu", src_bf16=True, lib=sim, launcher=la, facts=facts[r],
                                       host_grid=True, peer_grid=True)
            # what the endpoint builders of THIS rank read (the module state is per process: the threads share it, so read it here)
            applied[r] = (po.host_seat_readback(), po.peer_readback(0), po.peer_readback(1))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=rank, args=(r,)) for r in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(300)
    assert not errs, errs
    assert tg.calls == [3, 3, 3]
    for r in range(3):
        assert torch.equal(wins[r], before[r]), f"rank {r}: the probe did not restore its window"
    return out, applied


def test_end_to_end_passes_and_restores(sim, monkeypatch, caplog):
    caplog.set_level("INFO")
    out, applied = _run_world(sim, monkeypatch)
    v = out[0]
    assert v["status"] == "PASSED", v
    assert v["down"] == [False, False] and v["up"] == [False, False]
    assert out[1] == v and out[2] == v  # rank 0's verdict on every rank
    assert v["transfers_per_edge"] == 32  # 2 row sizes (8, 12) x 16 rounds
    for k in ("down0", "down1", "up0", "up1"):
        assert v["stats"][k]["ok"] == 32 and v["stats"][k]["bad"] == 0
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PEER-ORDER PASSED")]
    assert len(line) == 1
    assert "transfers_per_edge=32" in line[0] and "bound95_per_put=" in line[0] and "| down0 5090@10:00.0->3080@11:00.0 readback=0" in line[0]
    assert "ro=1" in line[0] and "wo=OWNER(100)" in line[0] and "wo=NONE(0)" in line[0] and "devctl=0x293f" in line[0]
    assert "put=r0:grid,r1:grid" in line[0] and "bus_load_gib=r0:0.0,r1:0.0,r2:0.0" in line[0]                   # (a card's bus only: there is none here)


def test_end_to_end_one_broken_edge(sim, monkeypatch, caplog):
    caplog.set_level("INFO")

    def corrupt(p, r):  # seat 1's partial of round 5 leaves with one wrong word (as if its payload had not arrived)
        if r == 5:
            p.partial.view(-1)[3] ^= 1

    out, applied = _run_world(sim, monkeypatch, corrupt=corrupt)
    v = out[0]
    assert v["status"] == "FAILED"
    assert v["down"] == [False, False] and v["up"] == [False, True]  # exactly edge up1
    assert "round 5" in v["why"]["up1"] and "word 0" in v["why"]["up1"]
    assert v["stats"]["up1"]["bad"] == 1 and v["stats"]["up1"]["persist"] == 1
    warn = [r.getMessage() for r in caplog.records if "FAILED edge up1" in r.getMessage()]
    assert len(warn) == 1 and "read-back ON for exactly this edge" in warn[0]
    assert not [r for r in caplog.records if "FAILED edge down" in r.getMessage() or "FAILED edge up0" in r.getMessage()]


# ---------------------------------------------------------------------------------------------------------------------------------------
# decide, verdict -> endpoint words, named fields, DevCtl reader
# ---------------------------------------------------------------------------------------------------------------------------------------
def _ok(n):
    return {"ok": n, "bad": 0, "timeout": 0, "skipped": 0}


def test_decide_untested_and_incomplete():
    ready = [{"rank": r, "ready": True, "facts": {}} for r in range(3)]
    res = [{"rank": 0, "ran": True, "expected": 10, "rx": [_ok(10), _ok(10)]}, {"rank": 1, "ran": True, "expected": 10, "rx": [_ok(10)]},
           {"rank": 2, "ran": True, "expected": 10, "rx": [_ok(10)]}]
    assert po.decide(ready, res, 0, (1, 2))["status"] == "PASSED"
    res[1]["rx"] = [{"ok": 7, "bad": 0, "timeout": 0, "skipped": 3}]
    v = po.decide(ready, res, 0, (1, 2))
    assert v["down"] == [True, False] and v["up"] == [False, False] and "incomplete" in v["why"]["down0"]
    ready[2] = {"rank": 2, "ready": False, "err": "RuntimeError: x", "facts": {}}
    v = po.decide(ready, [{"rank": r, "ran": False} for r in range(3)], 0, (1, 2))
    assert v["status"] == "UNTESTED" and v["down"] == [True, True] and v["up"] == [True, True] and "rank 2: RuntimeError: x" in v["why"]["up0"]


def _fake_ex(rank, wins, g):
    return types.SimpleNamespace(geometry=g, rank=rank, window=wins[rank], is_host=rank == 0, exchange_mode="put", _counter_base=7,
                                 dtype=torch.bfloat16, transport=_T(wins))


def test_verdict_sets_exactly_the_failed_edge(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_FENCE_ONCE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_BAR1_FENCE", "1")
    g, wins, _ = _world(8)
    try:
        po.set_verdict(None)  # no probe in this process: unchanged (FENCE_ONCE only)
        assert ops.xchg_endpoint(_fake_ex(0, wins, g), 1).readback == ops.FENCE_ONCE
        assert pg.peer_endpoint(_fake_ex(2, wins, g), 1, deadline_ns=1).readback == ops.FENCE_ONCE
        po.set_verdict({"status": "FAILED", "down": [True, False], "up": [False, True]})
        assert ops.xchg_endpoint(_fake_ex(0, wins, g), 1).readback == ops.FENCE_ONCE | ops.READBACK_SEAT0
        assert pg.peer_endpoint(_fake_ex(1, wins, g), 1, deadline_ns=1).readback == ops.FENCE_ONCE
        assert pg.peer_endpoint(_fake_ex(2, wins, g), 1, deadline_ns=1).readback == ops.FENCE_ONCE | ops.READBACK_ON
        assert ops.xchg_endpoint(_fake_ex(0, wins, g), 1, readback=False).readback == ops.FENCE_ONCE  # the probe's own endpoint
        monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "0")  # read-back everywhere: the seat bits are not needed
        assert ops.xchg_endpoint(_fake_ex(0, wins, g), 1).readback == ops.FENCE_ONCE | ops.READBACK_ON
    finally:
        po.set_verdict(None)


def test_probe_off_and_skipped_are_named(monkeypatch, caplog):
    caplog.set_level("INFO")
    g, wins, exs = _world(8)
    facts = {"name": "NVIDIA GeForce RTX 3080", "bdf": "0000:18:00.0", "devctl": None, "ro": 1, "nosnoop": None, "wo": 0}
    calls = []
    try:
        monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER", "0")
        v = po.run_boot_probe(exs[1], gather=lambda d: calls.append(d) or [d], device="cpu", facts=facts)
        assert v["status"] == "OFF" and v["up"] == [False, False] and not calls
        assert any("FORMHP-PEER-ORDER OFF rank 1" in r.getMessage() and "UNTESTED" in r.getMessage() and "ro=1" in r.getMessage()
                   and "wo=NONE(0)" in r.getMessage() for r in caplog.records)
        monkeypatch.setenv("FLLIPER_FORMHP_PEER_ORDER", "1")
        monkeypatch.setenv("FLLIPER_FORMHP_KERNEL_NO_READBACK", "0")
        v = po.run_boot_probe(exs[1], gather=lambda d: calls.append(d) or [d], device="cpu", facts=facts)
        assert v["status"] == "SKIPPED" and not calls
    finally:
        po.set_verdict(None)


def test_named_readback_fields():
    assert ops.readback_fields(2) == "readback=0 fence_once=1 readback_seat0=0 readback_seat1=0"
    assert ops.readback_fields(3 | 8) == "readback=1 fence_once=1 readback_seat0=0 readback_seat1=1"
    assert pg._readback_fields(1) == "readback=1 fence_once=0 readback_seat0=0 readback_seat1=0"
    assert pg.PeerGraphClock.readback_on == "?"


def test_devctl_reader():
    cfg = bytearray(256)
    cfg[0x06] = 0x10  # capabilities list
    cfg[0x34] = 0x60
    cfg[0x60], cfg[0x61] = 0x01, 0x68  # PM -> next 0x68
    cfg[0x68], cfg[0x69] = 0x10, 0x00  # PCI Express
    cfg[0x68 + 8: 0x68 + 10] = (0x293F).to_bytes(2, "little")
    assert po.devctl_from_config(bytes(cfg)) == 0x293F
    assert po.devctl_from_config(bytes(cfg[:64])) is None  # the unprivileged view
    assert po.ro_from_lspci("\tDevCtl:\tCorrErr- NonFatalErr-\n\t\tRlxdOrd+ ExtTag+ PhantFunc-") == 1
    assert po.ro_from_lspci("DevCap: ... RlxdOrd- \n") is None  # only the DevCtl block counts
    assert po.facts_text({"name": "NVIDIA GeForce RTX 5090", "bdf": "0000:15:00.0", "devctl": 0x293F, "ro": 1, "nosnoop": 1, "wo": 100}) == \
        "5090@15:00.0 devctl=0x293f ro=1 nosnoop=1 wo=OWNER(100)"
    assert 3.6e-4 < po.bound95(8192) < 3.7e-4


# -- the load on the bus beside the rounds ---------------------------------------------------------------------------------------------------------------------------
def test_the_load_runs_beside_the_rounds_and_ends_with_them(monkeypatch):
    seen = []
    with po.BusLoad("cpu", on=True) as load:
        assert load.copies >= 0 and [t.name for t in threading.enumerate()].count("formhp-peer-order-load") == 1
        for _ in range(3):
            n = load.copies
            t0 = time.monotonic()
            while load.copies == n and time.monotonic() - t0 < 10.0:
                time.sleep(0.001)
            seen.append(load.copies > n)
    assert seen == [True, True, True] and not load.why
    assert [t.name for t in threading.enumerate()].count("formhp-peer-order-load") == 0
    n = load.copies
    time.sleep(0.02)
    assert load.copies == n and load.mib == n * po.BusLoad.MIB


def test_without_a_card_there_is_no_load_and_one_that_cannot_be_made_is_named():
    with po.BusLoad("cpu") as load:
        pass
    assert load.on is False and load.mib == 0 and not load.why
    bad = po.BusLoad("cpu", on=True)
    bad._lane = lambda down: 1 / 0
    with bad:
        pass
    assert "ZeroDivisionError" in bad.why and bad.mib == 0


def test_the_rounds_run_inside_the_load():
    import inspect

    src = inspect.getsource(po.OrderProbe.run)
    assert src.index("with BusLoad(self.dev) as load:") < src.index("forms = self._launch(launcher, self.rows, self.rounds)") < src.index("launcher.sync()") < src.index("dur = time.perf_counter()")
