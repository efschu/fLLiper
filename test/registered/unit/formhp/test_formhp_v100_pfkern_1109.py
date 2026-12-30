# SPDX-License-Identifier: Apache-2.0
"""formhp-v100pfkern-1109: the V100 prefill piece kernels ``formhp_xchg_peer_wait_pf_kernel`` / ``formhp_xchg_peer_put_pf_kernel``.

The REAL kernel source (formhp_xchg_kernels.cu) over the host simulation of the CUDA primitives, one block of N std::threads; a host emulator (sender +
receiver thread) plays the 5090 against it, a pass thread plays the captured pieces (wait -> expert pass emulation -> put). CPU only, no GPU. This proves
the PROTOCOL logic (order, chunk index, slot / use arithmetic, credit, header checks, abort / deadline, phases); not PTX memory ordering or PCIe (the G6
device measurement) -- the sm_70 / sm_86 / sm_120 compile is a separate test (skipped without nvcc, as the other compile tests).

Pinned:
  * a whole prefill window (C chunks, D slots, L layers, several rounds) over the device chunk index: every partial is the pass of its own request
    (compact headers, last chunk short, n = 0 chunk, fp32 / bf16 wire, consume in wait / in put, FULL / SPIN + COPY phases, counter base near the 2**32 wrap);
  * the credit: a slow receiver never gets a slot overwritten before it read it (D = 2, C = 5);
  * abort / deadline: request deadline (DEADLINE_REQ, who HOST), hard mirror word (WAIT_ABORTED), a SOFT word is ignored in the window, a set ABORT drains
    both kernels (no spin, no read, no byte, RDY cleared), credit deadline (DEADLINE_DONE), the later pieces of an aborted window drain;
  * every header refusal by name (PF_ERR_*), the late header re-read, n_dev drift, COPY without SPIN, the launch contract codes;
  * the read-back of the put follows the endpoint's ``readback`` word;
  * MUTANTS (sim built with -DFORMHP_PF_MUTANT=n): 1 chunk index never advances, 2 use = use0 + k, 3 no fence / read-back, 4 abort ignored,
    5 no credit wait, 6 chunk tag unchecked, 7 SPIN leaves RDY at 0 on an abort, 8 chunk 0 not compared with the enqueued C (pf_state[PF_NCHUNKS]) -- each must make its named scenario FAIL.
"""

from __future__ import annotations

import ast
import ctypes
import os
import pathlib
import re
import shutil
import struct
import subprocess
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_peer_pfkern as pfk
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

K = pfk.constants()
DC = door.C
MOE = pathlib.Path(pfk.HERE)
KERNEL_SRC = pathlib.Path(pfk.KERNEL_SRC)
vp, i32 = ctypes.c_void_p, ctypes.c_int32
MOD = 2 ** 32
H, TOPK = 64, 4
ROUND_W, ABORT_W, CODE_W, VALUE_W, NS_W, SEQ_W, HDR_W = 0, 1, 2, 3, 4, 5, 6


# ----------------------------------------------------------------------------------------------------------------------------------
# the simulation library (clean + mutants)
# ----------------------------------------------------------------------------------------------------------------------------------
def _bind(lib):
    lib.formhp_sim_peer_wait_pf.argtypes = [pfk.PfEndpointC, i32, vp, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put_pf.argtypes = [pfk.PfEndpointC, i32, vp, vp, i32]
    lib.formhp_sim_pf_contract.argtypes = [pfk.PfEndpointC, i32, i32, i32]
    lib.formhp_sim_pf_contract.restype = ctypes.c_int
    lib.formhp_sim_relaxed_log.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.formhp_sim_relaxed_log.restype = ctypes.c_uint64
    return lib


def _build(tmp_dir, name, mutant=0):
    out = str(tmp_dir / name)
    cmd = ["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out]
    if mutant:
        cmd.insert(3, f"SIM_DEFS=-DFORMHP_PF_MUTANT={mutant}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return _bind(ctypes.CDLL(out))


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("pfsim"), "libformhp_xchg_sim.so")


# ----------------------------------------------------------------------------------------------------------------------------------
# the rig: two windows, the state words, the endpoint, a sender / receiver emulating the host (5090)
# ----------------------------------------------------------------------------------------------------------------------------------
def serial_ge(a, b):
    return (a - b) % MOD < MOD // 2


class Rig:
    def __init__(self, lib, *, D=2, S=8, mdr=4, L=3, part_bytes=4, compact=True, readback=1, cb=0, deadline_ms=1500, consume_in_put=0, hdr_rereads=0,
                 src_bf16=0, max_uses=64, mirror=False, seat=0, n_peers=1, threads=64):
        self.lib, self.D, self.S, self.L, self.cb, self.threads = lib, D, S, L, cb, threads
        self.part_bytes, self.compact, self.max_uses, self.seat = part_bytes, compact, max_uses, seat
        peers = tuple(range(1, 1 + n_peers))
        base = dict(host_rank=0, peers=peers, hidden_size=H, top_k=TOPK, max_decode_rows=mdr, prefill_sub_chunk_rows=S, buffer_depth=D, layers_per_round=L,
                    max_uses_per_window=max_uses, prefill_partial_bytes=part_bytes, decode_partial_bytes=part_bytes, partial_slot_bytes=4, window_bytes=1)
        probe = fx.FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        self.g = g = fx.FormhpExchangeGeometry(**base)
        n = max(g.required_host_window_bytes, g.required_peer_window_bytes) + 4096
        self.own = torch.zeros(n, dtype=torch.uint8)
        self.host = torch.zeros(n, dtype=torch.uint8)
        self.state = torch.zeros(DC["FORMHP_DSTATE_WORDS"], dtype=torch.int64)
        self.pf = torch.zeros(K["FORMHP_PF_STATE_WORDS"], dtype=torch.int64)
        self.mirror = torch.zeros(1, dtype=torch.int64)
        # flags start at counter_base (as the eager peer / host initialise their windows)
        for s in range(2 * D):  # request arrival flags + partial-consumed flags
            self.w32(self.own, 4 * s, cb)
        for s in range(D + n_peers * D):  # request-consumed flags + the seats' partial-arrival flags
            self.w32(self.host, 4 * s, cb)
        e = pfk.BaseEndpointC()
        e.own_win, e.host_win, e.d_state = self.own.data_ptr(), self.host.data_ptr(), self.state.data_ptr()
        e.abort_mirror = self.mirror.data_ptr() if mirror else None
        e.trace = None
        e.deadline_ns = int(deadline_ms * 1e6)
        e.layers_per_round, e.max_uses_per_window = L, max_uses
        e.req_flag_off, e.req_slot_off = g.peer_req_arrive_flag(0), g.peer_req_slot(0)
        e.host_consumed_flag_off = g.host_req_consumed_flag(0)
        e.host_part_flag_off, e.host_part_slot_off = g.host_part_arrive_flag(seat, 0), g.host_part_slot(seat, 0)
        e.counter_base, e.hidden, e.topk, e.readback, e.probe_mask, e.seat = cb, H, TOPK, readback, 15, seat
        e.part_bytes, e.src_bf16 = part_bytes, src_bf16
        self.base = e
        self.pfk = pfk.PfKernels(lib)
        self.ep = self.pfk.endpoint(e, pf_state_ptr=self.pf.data_ptr(), req_slot_stride=g.req_chunk_bytes, host_part_slot_stride=g.part_chunk_bytes,
                                    part_credit_flag_off=g.peer_part_consumed_flag(0), buffer_depth=D, sub_chunk_rows=S, max_rows=g.stride_rows,
                                    compact=compact, hdr_rereads=hdr_rereads, consume_in_put=bool(consume_in_put))
        # the static buffers of the pass
        self.h = torch.full((S, H), 7.0, dtype=torch.bfloat16)
        self.ids = torch.full((S, TOPK), 12345, dtype=torch.int32)
        self.w = torch.full((S, TOPK), 9e9)
        self.out32 = torch.full((S, H), float("nan"))
        self.n_dev = torch.full((1,), -77, dtype=torch.int32)
        self.dead = threading.Event()
        self.last_use = {}

    # -- word access ---------------------------------------------------------------------------------------------------------
    @staticmethod
    def w32(t, off, v):
        t[off: off + 4].copy_(torch.tensor(list(struct.pack("<I", v % MOD)), dtype=torch.uint8))

    @staticmethod
    def r32(t, off):
        return struct.unpack("<I", bytes(t[off: off + 4].tolist()))[0]

    def use(self, round_no, layer, k):
        return (self.cb + (round_no * self.L + layer) * self.max_uses + k // self.D + 1) % MOD

    def seq(self, round_no, layer):
        return (round_no * self.L + layer) % MOD

    # -- the host's side -----------------------------------------------------------------------------------------------------
    def request_payload(self, round_no, layer, k, n):
        gen = torch.Generator().manual_seed(1000 * round_no + 100 * layer + k)
        h = (torch.randn(n, H, generator=gen) * 3).to(torch.bfloat16)
        ids = torch.randint(0, 64, (n, TOPK), generator=gen, dtype=torch.int32)
        w = torch.rand(n, TOPK, generator=gen)
        return h, ids, w

    def word_of(self, dense, n):
        return (0x80000000 | (dense << 16) | n) if self.compact else dense

    def write_request(self, round_no, layer, k, n_chunks, dense, n, *, header=None, with_flag=True):
        slot = k % self.D
        off = self.g.peer_req_slot(slot)
        h, ids, w = self.request_payload(round_no, layer, k, n)
        hdr = header if header is not None else (self.seq(round_no, layer), k, n_chunks, self.word_of(dense, n))
        body = h.view(torch.uint8).reshape(-1)
        raw = torch.cat([torch.tensor(list(struct.pack("<4I", *hdr)), dtype=torch.uint8), body, ids.view(torch.uint8).reshape(-1), w.view(torch.uint8).reshape(-1)])
        self.own[off: off + raw.numel()].copy_(raw)
        if with_flag:
            self.w32(self.own, self.g.peer_req_arrive_flag(slot), self.use(round_no, layer, k))
        return h, ids, w

    def partial_of(self, h, ids, w, layer):
        """the expert pass emulation: a function of the request only (and the layer)"""
        return h.float() * 0.5 + w.sum(1, keepdim=True) + 0.25 * layer + ids.float().sum(1, keepdim=True) * 0.0625

    def read_partial(self, k, slot, n):
        off = self.g.host_part_slot(self.seat, slot)
        hdr = struct.unpack("<4I", bytes(self.host[off: off + 16].tolist()))
        dt, nb = (torch.float32, 4) if self.part_bytes == 4 else (torch.bfloat16, 2)
        body = self.host[off + 16: off + 16 + n * H * nb].clone().view(dt).reshape(n, H) if n else torch.zeros(0, H, dtype=dt)
        return hdr, body

    def host_flag(self, slot):
        return self.r32(self.host, self.g.host_part_arrive_flag(self.seat, slot))

    def consumed(self, slot):
        return self.r32(self.host, self.g.host_req_consumed_flag(slot))

    def spin_until(self, fn, what, timeout=10.0):
        t0 = time.perf_counter()
        while not fn():
            if self.dead.is_set() or time.perf_counter() - t0 > timeout:
                raise AssertionError(f"timeout / another thread failed: {what}")
            time.sleep(0.0002)

    # -- state words ---------------------------------------------------------------------------------------------------------
    def abort_word(self):
        return int(self.state[ABORT_W]) & (2 ** 64 - 1)

    def verdict(self):
        w = self.abort_word()
        return None if not w else (w >> 56, (w >> 48) & 0xFF, w & (2 ** 48 - 1))

    def pf_word(self, idx):
        return int(self.pf[idx]) & (2 ** 64 - 1)

    # -- kernels -------------------------------------------------------------------------------------------------------------
    def wait(self, layer, B=None, phase=0):
        self.lib.formhp_sim_peer_wait_pf(self.ep, layer, self.h.data_ptr(), self.ids.data_ptr(), self.w.data_ptr(), self.n_dev.data_ptr(),
                                         self.S if B is None else B, phase, self.threads)

    def put(self, layer):
        self.lib.formhp_sim_peer_put_pf(self.ep, layer, self.out32.data_ptr(), self.n_dev.data_ptr(), self.threads)

    # -- a whole round: pass thread (kernels), sender and receiver (the host) ------------------------------------------------
    def run_round(self, round_no, chunks, *, split=False, recv_delay=0.0, timeout=30.0):
        """chunks = [(dense, n), ...] (the same chunk list for every layer). Returns the per-piece records."""
        C, D, L = len(chunks), self.D, self.L
        self.state[ROUND_W] = round_no
        self.state[ABORT_W] = 0
        self.pf[K["FORMHP_PF_NCHUNKS"]] = C  # the host enqueued C chunks: chunk 0 of every layer must announce it
        layer_done = [threading.Event() for _ in range(L)]
        records, errs = [], []

        def guard(fn):
            def run():
                try:
                    fn()
                except BaseException as ex:  # noqa: BLE001
                    errs.append(ex)
                    self.dead.set()
                    for ev in layer_done:
                        ev.set()
            return run

        def sender():
            for layer in range(L):
                if layer:
                    assert layer_done[layer - 1].wait(timeout)
                for k, (dense, n) in enumerate(chunks):
                    slot = k % D
                    prev = self.last_use.get(slot)
                    if prev is not None:
                        self.spin_until(lambda: serial_ge(self.consumed(slot), prev), f"request slot {slot} consumed (round {round_no} layer {layer} chunk {k})")
                    self.write_request(round_no, layer, k, C, dense, n)
                    self.last_use[slot] = self.use(round_no, layer, k)

        def receiver():
            for layer in range(L):
                for k, (dense, n) in enumerate(chunks):
                    slot = k % D
                    use = self.use(round_no, layer, k)
                    self.spin_until(lambda: serial_ge(self.host_flag(slot), use), f"partial flag (round {round_no} layer {layer} chunk {k})")
                    if recv_delay:
                        time.sleep(recv_delay)
                    hdr, body = self.read_partial(k, slot, n)
                    h, ids, w = self.request_payload(round_no, layer, k, n)
                    want = self.partial_of(h, ids, w, layer)
                    want = want if self.part_bytes == 4 else want.to(torch.bfloat16)
                    assert hdr == (self.seq(round_no, layer), k, C, self.word_of(dense, n)), (round_no, layer, k, hdr)
                    assert torch.equal(body, want), (round_no, layer, k)
                    self.w32(self.own, self.g.peer_part_consumed_flag(slot), use)  # the host consumed this partial
                layer_done[layer].set()

        def pass_thread():
            B = self.S
            for layer in range(L):
                for k, (dense, n) in enumerate(chunks):
                    self.h.fill_(7.0)
                    self.out32.fill_(float("nan"))
                    if split:
                        self.wait(layer, B, K["FORMHP_PF_PHASE_SPIN"])
                        assert self.pf_word(K["FORMHP_PF_RDY"]) == 1, "SPIN must raise PF_RDY"
                        self.wait(layer, B, K["FORMHP_PF_PHASE_COPY"])
                        assert self.pf_word(K["FORMHP_PF_RDY"]) == 0, "COPY must clear PF_RDY"
                    else:
                        self.wait(layer, B, K["FORMHP_PF_PHASE_FULL"])
                    got_n = int(self.n_dev[0])
                    assert got_n == n, (round_no, layer, k, got_n, n)
                    h, ids, w = self.h[:got_n].clone(), self.ids[:got_n].clone(), self.w[:got_n].clone()
                    wh, wi, ww = self.request_payload(round_no, layer, k, n)
                    assert torch.equal(h, wh) and torch.equal(ids, wi) and torch.equal(w, ww), (round_no, layer, k, "request copy")
                    if got_n:
                        self.out32[:got_n] = self.partial_of(h, ids, w, layer)
                    self.put(layer)
                    records.append((layer, k, got_n))

        self.dead.clear()
        ts = [threading.Thread(target=guard(f)) for f in (sender, receiver, pass_thread)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout)
            assert not t.is_alive(), "a round thread hangs"
        if errs:
            raise errs[0]
        return records


def chunks_of(n_chunks, S, last=None, n_of=None):
    """dense rows: S for every chunk but the last (`last`, default S); hit rows n_of(k, dense)"""
    out = []
    for k in range(n_chunks):
        dense = S if k < n_chunks - 1 else (S if last is None else last)
        out.append((dense, dense if n_of is None else n_of(k, dense)))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# scenarios (shared by the tests and the mutant tests)
# ----------------------------------------------------------------------------------------------------------------------------------
def scenario_pipeline(lib, split=False, **kw):
    """D = 2, C = 5: chunks 2..4 reuse the slots; a short last chunk; a chunk of zero hit rows; two rounds"""
    chunks = [(8, 8), (8, 5), (8, 0), (8, 8), (3, 2)]
    rig = Rig(lib, D=2, L=3, **kw)
    for r in range(2):
        rig.run_round(r, chunks, split=split)
    assert rig.verdict() is None
    assert rig.pf_word(K["FORMHP_PF_K"]) == 0 and rig.pf_word(K["FORMHP_PF_ERR"]) == 0
    assert rig.pf_word(K["FORMHP_PF_PIECES"]) == 2 * 3 * 5 and rig.pf_word(K["FORMHP_PF_WINDOWS"]) == 2 * 3
    # PREV_USE: the last chunk of the last layer of round 1 is chunk 4 (slot 0) and chunk 3 (slot 1)
    for slot, k in ((0, 4), (1, 3)):
        want = (1 << 32) | rig.use(1, 2, k)
        assert rig.pf_word(K["FORMHP_PF_PREV_USE0"] + slot) == want, (slot, k)
    return rig


def scenario_slow_receiver(lib):
    rig = Rig(lib, D=2, L=2, deadline_ms=3000)
    rig.run_round(0, [(8, 8)] * 5, recv_delay=0.03)
    assert rig.verdict() is None


def scenario_readback(lib):
    """a fresh state (no previous use of the slot: no credit spin): the put's ONLY relaxed sys load is the non-posted read-back"""
    for readback, want in ((1, 1), (0, 0), (2, 0), (3, 1)):
        rig = Rig(lib, D=2, L=1, readback=readback)
        rig.write_request(0, 0, 0, 1, 8, 8)
        rig.wait(0)
        rig.out32.fill_(1.0)
        lib.formhp_sim_relaxed_reset()
        rig.put(0)
        buf = (ctypes.c_uint64 * 64)()
        n = int(lib.formhp_sim_relaxed_log(buf, 64))
        assert n == want, (readback, n)


def scenario_abort_preset(lib):
    rig = Rig(lib, D=2, L=1, deadline_ms=1500)
    rig.write_request(0, 0, 0, 1, 8, 8)
    rig.state[ABORT_W] = 0x1234
    rig.pf[K["FORMHP_PF_RDY"]] = 1
    t0 = time.perf_counter()
    rig.wait(0, phase=K["FORMHP_PF_PHASE_COPY"])
    rig.out32.fill_(1.0)
    rig.put(0)
    assert time.perf_counter() - t0 < 0.5, "a set ABORT must drain at once, never spin"
    assert int(rig.n_dev[0]) == 0
    assert rig.consumed(0) == rig.cb and rig.host_flag(0) == rig.cb, "no flag raised"
    assert not rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 64].any(), "no byte into the host window"
    assert rig.pf_word(K["FORMHP_PF_RDY"]) == 0, "COPY clears RDY on every path"
    assert rig.abort_word() == 0x1234


def scenario_hdr_chunk_tag(lib):
    """chunk 1's header carries chunk 0 (a stale slot): refused by name, not served"""
    rig = Rig(lib, D=2, L=1, deadline_ms=400)
    rig.write_request(0, 0, 0, 2, 8, 8)
    rig.wait(0)
    rig.out32.fill_(1.0)
    rig.put(0)
    rig.write_request(0, 0, 1, 2, 3, 3, header=(0, 0, 2, rig.word_of(3, 3)))  # chunk tag 0 instead of 1
    rig.wait(0)
    assert rig.verdict() is not None and rig.verdict()[0] == DC["FORMHP_ABORT_PROTOCOL"]
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_HDR_TAG"]
    assert int(rig.n_dev[0]) == 0


def scenario_nchunks_vs_enqueued(lib):
    """the window was enqueued for C = 2; layer 0 announces 2 (served), layer 1 announces 3: refused by name at chunk 0 of layer 1 (not at a later chunk)"""
    rig = Rig(lib, D=2, L=2, deadline_ms=400)
    rig.pf[K["FORMHP_PF_NCHUNKS"]] = 2
    for k in range(2):
        rig.write_request(0, 0, k, 2, 8, 8)
        rig.wait(0)
        rig.out32.fill_(1.0)
        rig.put(0)
    assert rig.verdict() is None and rig.pf_word(K["FORMHP_PF_K"]) == 0
    rig.write_request(0, 1, 0, 3, 8, 8)  # layer 1, chunk 0: n_chunks 3 against the enqueued 2
    rig.wait(1)
    assert rig.verdict() is not None and rig.verdict()[0] == DC["FORMHP_ABORT_PROTOCOL"]
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_NCHUNKS_DRIFT"]
    assert int(rig.n_dev[0]) == 0


def scenario_spin_abort_rdy(lib):
    rig = Rig(lib, D=2, L=1)
    rig.state[ABORT_W] = 0x77
    rig.wait(0, phase=K["FORMHP_PF_PHASE_SPIN"])
    assert rig.pf_word(K["FORMHP_PF_RDY"]) == 1, "an aborted SPIN must still raise RDY (the memop behind it must never hang)"


# ----------------------------------------------------------------------------------------------------------------------------------
# layout / ABI
# ----------------------------------------------------------------------------------------------------------------------------------
def test_abi_table_and_constants_agree_with_the_ctypes_mirror(sim):
    pf = pfk.PfKernels(sim)
    assert not pf.has_launchers  # the simulation carries the kernel bodies, not the CUDA launchers
    assert pf.state_words == 48 == K["FORMHP_PF_STATE_WORDS"]   # formhp-pfstueckzeit-1122: + the time words 32..44
    assert K["FORMHP_PF_PREV_USE0"] + K["FORMHP_PF_DEPTH_MAX"] <= K["FORMHP_PF_STATE_WORDS"]
    assert (K["FORMHP_PF_PHASE_FULL"], K["FORMHP_PF_PHASE_SPIN"], K["FORMHP_PF_PHASE_COPY"]) == (0, 1, 2)
    assert sorted(pf.err_names) == list(range(1, 12))
    assert sorted(pf.pfc_names) == list(range(1040, 1047))
    assert K["FORMHP_PF_MUTANT"] == 0, "the production source carries no mutant"


def test_a_drifting_mirror_is_refused(sim, monkeypatch):
    class Bad(pfk.PfEndpointC):  # one field more than the library's layout
        _fields_ = [("extra", ctypes.c_uint64)]

    monkeypatch.setattr(pfk, "PfEndpointC", Bad)
    with pytest.raises(pfk.PfKernError):
        pfk.PfKernels(sim)


def test_the_base_mirror_equals_the_peers_endpoint_and_the_decode_abi(sim):
    lib = sim
    lib.formhp_peer_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    buf = (ctypes.c_uint64 * 7)()
    assert lib.formhp_peer_abi(buf, 7) == 7
    assert tuple(buf)[:4] == (ctypes.sizeof(pfk.BaseEndpointC), pfk.BaseEndpointC.deadline_ns.offset, pfk.BaseEndpointC.counter_base.offset,
                              pfk.BaseEndpointC.seat.offset)
    # the one struct of both sides (formhp_peer_graph.PeerEndpointC, the V100's process takes it from there): same fields, same order
    from flliper.srt.formhp_peer_graph import PeerEndpointC

    assert "from flliper.srt.formhp_peer_graph import PeerEndpointC" in (MOE / "formhp_v100_peer.py").read_text()
    assert [f[0] for f in PeerEndpointC._fields_] == [f[0] for f in pfk.BaseEndpointC._fields_]
    assert ctypes.sizeof(pfk.PfEndpointC) <= 4096


def test_the_strides_are_the_eager_layout_and_the_hosts_geometry():
    class G:  # the production geometry of the V100 seat
        hidden_size, top_k, max_decode_rows, prefill_sub_chunk_rows, buffer_depth, partial_slot_bytes = 2560, 10, 64, 2048, 2, 4

    s = pfk.strides_from_geometry(G)
    geo = fx.FormhpExchangeGeometry(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, max_decode_rows=64, prefill_sub_chunk_rows=2048, buffer_depth=2,
                                    window_bytes=1)
    assert s["req_slot_stride"] == geo.req_chunk_bytes
    assert s["host_part_slot_stride"] == geo.part_chunk_bytes
    assert s["part_credit_flag_off"] == geo.peer_part_consumed_flag(0)
    assert s["max_rows"] == geo.stride_rows
    # and the per-slot offsets the kernel derives (slot * stride) are the geometry's
    for slot in range(2):
        assert geo.peer_req_slot(slot) - geo.peer_req_slot(0) == slot * s["req_slot_stride"]
        for seat in range(2):
            assert geo.host_part_slot(seat, slot) - geo.host_part_slot(seat, 0) == slot * s["host_part_slot_stride"]
            assert geo.host_part_arrive_flag(seat, slot) - geo.host_part_arrive_flag(seat, 0) == 4 * slot
        assert geo.peer_req_arrive_flag(slot) == 4 * slot and geo.host_req_consumed_flag(slot) == 4 * slot


def test_the_endpoint_takes_a_geometry_or_the_explicit_strides_and_refuses_a_gap(sim):
    rig = Rig(sim, D=3, S=8, mdr=4, L=2)
    pf = pfk.PfKernels(sim)
    geo = rig.g
    ep = pf.endpoint(rig.base, g=geo, pf_state_ptr=rig.pf.data_ptr(), compact=True)
    want = pfk.strides_from_geometry(geo)
    assert ep.req_slot_stride == want["req_slot_stride"] == geo.req_chunk_bytes and ep.host_part_slot_stride == geo.part_chunk_bytes
    assert (ep.buffer_depth, ep.sub_chunk_rows, ep.max_rows, ep.part_credit_flag_off) == (3, 8, geo.stride_rows, 12)
    assert (ep.compact, ep.hdr_rereads, ep.consume_in_put) == (1, 3, 0) and ep.pf_state == rig.pf.data_ptr()
    assert bytes(ep.base) == bytes(rig.base)
    assert pf.endpoint(rig.base, g=geo, pf_state_ptr=1, max_rows=4096).max_rows == 4096  # an explicit keyword wins
    with pytest.raises(pfk.PfKernError):
        pf.endpoint(rig.base, pf_state_ptr=1)


def test_use_arithmetic_of_the_test_equals_the_geometry():
    r = Rig.__new__(Rig)
    r.cb, r.L, r.max_uses, r.D = 5, 3, 64, 2
    geo = fx.FormhpExchangeGeometry(host_rank=0, peers=(1,), hidden_size=H, top_k=TOPK, max_decode_rows=4, prefill_sub_chunk_rows=8, buffer_depth=2,
                                    layers_per_round=3, window_bytes=1)
    for rd in range(3):
        for layer in range(3):
            for k in range(7):
                assert r.use(rd, layer, k) == (5 + geo.slot_use(rd, layer, k)) % MOD


# ----------------------------------------------------------------------------------------------------------------------------------
# the window over the device chunk index
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("split", [False, True], ids=["FULL", "SPIN+COPY"])
@pytest.mark.parametrize("part_bytes", [4, 2])
@pytest.mark.parametrize("consume_in_put", [0, 1])
def test_a_window_of_five_chunks_over_two_slots_is_served_in_order(sim, split, part_bytes, consume_in_put):
    scenario_pipeline(sim, split=split, part_bytes=part_bytes, consume_in_put=consume_in_put)


@pytest.mark.parametrize("cb", [0, MOD - 3, MOD - 130])
def test_the_counters_wrap_through_two_pow_32(sim, cb):
    scenario_pipeline(sim, cb=cb)


@pytest.mark.parametrize("D,n_chunks", [(1, 3), (2, 1), (3, 7), (4, 9)])
def test_other_depths_and_a_single_chunk_window(sim, D, n_chunks):
    chunks = chunks_of(n_chunks, 8, last=5)
    rig = Rig(sim, D=D, L=2)
    for r in range(2):
        rig.run_round(r, chunks)
    assert rig.verdict() is None and rig.pf_word(K["FORMHP_PF_K"]) == 0
    assert rig.pf_word(K["FORMHP_PF_PIECES"]) == 2 * 2 * n_chunks


def test_full_rows_headers_without_compaction(sim):
    chunks = chunks_of(3, 8, last=6)
    rig = Rig(sim, D=2, L=2, compact=False)
    rig.run_round(0, chunks)
    assert rig.verdict() is None


def test_a_second_seat_uses_its_own_slots_and_flags(sim):
    chunks = chunks_of(4, 8, last=4)
    rig = Rig(sim, D=2, L=2, seat=1, n_peers=2)
    rig.run_round(0, chunks)
    assert rig.verdict() is None
    assert not rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 64].any(), "seat 0's slot is untouched"


@pytest.mark.parametrize("threads", [1, 7, 256])
def test_block_sizes(sim, threads):
    rig = Rig(sim, D=2, L=1, threads=threads)
    rig.run_round(0, chunks_of(3, 8, last=5))
    assert rig.verdict() is None


def test_a_slow_receiver_never_loses_a_slot(sim):
    scenario_slow_receiver(sim)


def test_the_put_reads_back_as_the_readback_word_says(sim):
    scenario_readback(sim)


@pytest.mark.parametrize("part_bytes", [4, 2])
def test_a_bf16_pass_output_goes_out_widened_or_as_it_is(sim, part_bytes):
    rig = Rig(sim, D=2, L=1, part_bytes=part_bytes, src_bf16=1)
    rig.write_request(0, 0, 0, 1, 8, 8)
    rig.wait(0)
    rig.out32 = (torch.randn(8, H) * 5).to(torch.bfloat16)  # the pass output as it is (bf16 [rows, hidden])
    rig.put(0)
    hdr, body = rig.read_partial(0, 0, 8)
    assert body.dtype == (torch.float32 if part_bytes == 4 else torch.bfloat16)
    assert torch.equal(body.float(), rig.out32.float())


def test_the_bucket_is_the_launch_constant_rows_beyond_n_are_left_alone(sim):
    rig = Rig(sim, D=2, L=1)
    rig.h.fill_(7.0)
    rig.write_request(0, 0, 0, 1, 3, 3)
    rig.wait(0, B=8)
    assert int(rig.n_dev[0]) == 3
    assert torch.equal(rig.h[3:], torch.full((5, H), 7.0, dtype=torch.bfloat16)), "the rows [n, B) are not touched (the mask is n_dev)"
    assert torch.equal(rig.ids[3:], torch.full((5, TOPK), 12345, dtype=torch.int32))


# ----------------------------------------------------------------------------------------------------------------------------------
# abort / deadline
# ----------------------------------------------------------------------------------------------------------------------------------
def test_a_silent_host_ends_the_window_by_the_request_deadline_and_the_rest_drains(sim):
    rig = Rig(sim, D=2, L=2, deadline_ms=80)
    rig.write_request(0, 0, 0, 3, 8, 8)
    rig.wait(0)
    rig.out32.fill_(1.0)
    rig.put(0)  # chunk 0 served; chunks 1 and 2 never come
    t0 = time.perf_counter()
    rig.wait(0)
    waited = time.perf_counter() - t0
    assert 0.06 < waited < 1.5
    reason, who, seq = rig.verdict()
    assert (reason, who, seq) == (DC["FORMHP_ABORT_DEADLINE_REQ"], DC["FORMHP_PARTICIPANT_HOST"], 0)
    assert int(rig.state[CODE_W]) == DC["FORMHP_WAIT_TIMEOUT"] and int(rig.state[SEQ_W]) == 0
    assert int(rig.n_dev[0]) == 0
    before = rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 200].clone()
    flag0 = rig.host_flag(1)
    t0 = time.perf_counter()
    rig.put(0)
    rig.wait(1)
    rig.put(1)
    assert time.perf_counter() - t0 < 0.3, "the later pieces of an aborted window drain at once"
    assert torch.equal(before, rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 200]) and rig.host_flag(1) == flag0
    assert rig.pf_word(K["FORMHP_PF_PIECES"]) == 1


def test_a_hard_mirror_word_leaves_the_spin_and_a_soft_word_does_not(sim):
    rig = Rig(sim, D=2, L=1, mirror=True, deadline_ms=3000)
    rig.mirror[0] = (0x7D << 56) | (4 << 48)  # a SOFT word (FORMHP_PEER_SOFT_REASON 0x7D: stop / idle release): the in-window waits ignore it
    threading.Timer(0.15, lambda: rig.write_request(0, 0, 0, 1, 8, 8)).start()
    t0 = time.perf_counter()
    rig.wait(0)
    assert time.perf_counter() - t0 > 0.12 and rig.verdict() is None, "a soft word is ignored inside the window: the request is served"
    assert int(rig.n_dev[0]) == 8
    hard = (DC["FORMHP_ABORT_PEER_GONE"] << 56) | (DC["FORMHP_PARTICIPANT_HOST"] << 48) | 5
    rig2 = Rig(sim, D=2, L=1, mirror=True, deadline_ms=3000)
    rig2.mirror[0] = hard
    t0 = time.perf_counter()
    rig2.wait(0)
    assert time.perf_counter() - t0 < 1.0
    assert rig2.abort_word() == hard and int(rig2.state[CODE_W]) == DC["FORMHP_WAIT_ABORTED"] and int(rig2.n_dev[0]) == 0


def test_a_set_abort_drains_both_kernels_and_clears_rdy(sim):
    scenario_abort_preset(sim)


def test_chunk_count_is_compared_with_the_enqueued_c_at_chunk_zero_of_every_layer(sim):
    scenario_nchunks_vs_enqueued(sim)


def test_a_zero_pf_nchunks_word_means_no_check_and_the_split_phases_still_raise_rdy(sim):
    rig = Rig(sim, D=2, L=1)
    assert rig.pf_word(K["FORMHP_PF_NCHUNKS"]) == 0
    rig.write_request(0, 0, 0, 7, 8, 8)  # C = 7 with no enqueued count: served
    rig.wait(0, phase=K["FORMHP_PF_PHASE_SPIN"])
    assert rig.pf_word(K["FORMHP_PF_RDY"]) == 1
    rig.wait(0, phase=K["FORMHP_PF_PHASE_COPY"])
    assert rig.verdict() is None and int(rig.n_dev[0]) == 8
    # with the count set and wrong, the SPIN is not the refuser (RDY up, the memop passes), the COPY is: it names it and clears RDY
    rig2 = Rig(sim, D=2, L=1, deadline_ms=300)
    rig2.pf[K["FORMHP_PF_NCHUNKS"]] = 2
    rig2.write_request(0, 0, 0, 3, 8, 8)
    rig2.wait(0, phase=K["FORMHP_PF_PHASE_SPIN"])
    assert rig2.pf_word(K["FORMHP_PF_RDY"]) == 1 and rig2.verdict() is None
    rig2.wait(0, phase=K["FORMHP_PF_PHASE_COPY"])
    assert rig2.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_NCHUNKS_DRIFT"] and rig2.pf_word(K["FORMHP_PF_RDY"]) == 0


def test_split_wait_leaves_the_ready_word_up_even_on_an_abort(sim):
    scenario_spin_abort_rdy(sim)


def test_the_host_that_never_consumes_ends_the_window_by_the_credit_deadline(sim):
    rig = Rig(sim, D=2, L=2, deadline_ms=120)
    chunks = [(8, 8)] * 3
    # layer 0: chunks 0, 1 (slots 0, 1), then chunk 2 needs the credit of chunk 0's partial, which the host never consumes
    for k in range(3):
        if k < 2:
            rig.write_request(0, 0, k, 3, 8, 8)
            rig.wait(0)
            rig.out32.fill_(float(k))
            rig.put(0)
    rig.write_request(0, 0, 2, 3, 8, 8, with_flag=False)
    rig.w32(rig.own, rig.g.peer_req_arrive_flag(0), rig.use(0, 0, 2))
    rig.wait(0)
    rig.out32.fill_(9.0)
    slot_bytes = rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 16 + 8 * H * 4].clone()
    rig.put(0)
    reason, who, _ = rig.verdict()
    assert (reason, who) == (DC["FORMHP_ABORT_DEADLINE_DONE"], DC["FORMHP_PARTICIPANT_HOST"])
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_CREDIT"]
    assert torch.equal(slot_bytes, rig.host[rig.g.host_part_slot(0, 0): rig.g.host_part_slot(0, 0) + 16 + 8 * H * 4]), "the unconsumed partial is not overwritten"
    del chunks


# ----------------------------------------------------------------------------------------------------------------------------------
# header refusals, re-read, state, contract
# ----------------------------------------------------------------------------------------------------------------------------------
def _refusal(sim, *, header=None, dense=8, n=8, n_chunks=2, k=0, prior=None, compact=True, B=8, max_uses=64, rereads=0, name=None):
    rig = Rig(sim, D=2, L=1, deadline_ms=300, compact=compact, max_uses=max_uses, hdr_rereads=rereads)
    if prior:
        for kk in range(prior):
            rig.write_request(0, 0, kk, n_chunks, 8, 8)
            rig.wait(0, B=B)
            rig.out32.fill_(1.0)
            rig.put(0)
    hdr = header if header is not None else (rig.seq(0, 0), k, n_chunks, rig.word_of(dense, n) if compact else dense)
    rig.write_request(0, 0, k, n_chunks, dense, n, header=hdr)
    rig.wait(0, B=B)
    assert int(rig.n_dev[0]) == 0
    return rig


@pytest.mark.parametrize("case,err", [
    ("seq", "HDR_TAG"), ("chunk", "HDR_TAG"), ("nchunks_zero", "NCHUNKS_RANGE"), ("nchunks_range", "NCHUNKS_RANGE"), ("nchunks_drift", "NCHUNKS_DRIFT"),
    ("dense_zero", "DENSE_RANGE"), ("dense_gt_b", "DENSE_RANGE"), ("n_gt_dense", "N_GT_DENSE"), ("nonfinal", "NONFINAL_ROWS"),
    ("compact_unagreed", "COMPACT_UNAGREED")])
def test_every_header_refusal_by_name(sim, case, err):
    word = lambda d, n: 0x80000000 | (d << 16) | n  # noqa: E731
    if case == "seq":
        rig = _refusal(sim, header=(5, 0, 2, word(8, 8)))
    elif case == "chunk":
        rig = _refusal(sim, header=(0, 1, 2, word(8, 8)))
    elif case == "nchunks_zero":
        rig = _refusal(sim, header=(0, 0, 0, word(8, 8)))
    elif case == "nchunks_range":
        rig = _refusal(sim, n_chunks=5, max_uses=1)  # D = 2: 5 chunks need 3 uses, the window grants 1
    elif case == "nchunks_drift":
        rig = _refusal(sim, k=1, prior=1, header=(0, 1, 3, word(8, 8)))
    elif case == "dense_zero":
        rig = _refusal(sim, header=(0, 0, 1, word(0, 0)))
    elif case == "dense_gt_b":
        rig = _refusal(sim, dense=8, n=8, B=4, n_chunks=1)
    elif case == "n_gt_dense":
        rig = _refusal(sim, header=(0, 0, 1, word(4, 6)))
    elif case == "nonfinal":
        rig = _refusal(sim, dense=5, n=5, n_chunks=2)
    else:
        rig = _refusal(sim, compact=False, header=(0, 0, 1, word(8, 8)))
    reason, who, seq = rig.verdict()
    assert (reason, who) == (DC["FORMHP_ABORT_PROTOCOL"], DC["FORMHP_PARTICIPANT_HOST"])
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_" + err]
    assert rig.consumed(1 if case == "nchunks_drift" else 0) == rig.cb, "a refused request is not consumed"


def test_a_refusal_publishes_seq_value_and_the_chunk_words(sim):
    rig = _refusal(sim, header=(0, 0, 3, 0x80000000 | (8 << 16) | 9))
    assert int(rig.state[VALUE_W]) == (0 << 32) | (0x80000000 | (8 << 16) | 9)
    assert int(rig.state[HDR_W]) == (0 << 32) | 3


def test_a_late_header_is_found_by_the_reread_and_counted(sim):
    rig = Rig(sim, D=2, L=1, hdr_rereads=1000, deadline_ms=3000)
    rig.write_request(0, 0, 0, 1, 8, 8, header=(99, 0, 1, rig.word_of(8, 8)))  # the flag is up, the header is still the previous round's
    good = struct.pack("<4I", 0, 0, 1, rig.word_of(8, 8))
    off = rig.g.peer_req_slot(0)
    threading.Timer(0.02, lambda: rig.own[off: off + 16].copy_(torch.tensor(list(good), dtype=torch.uint8))).start()
    rig.wait(0)
    assert rig.verdict() is None and int(rig.n_dev[0]) == 8
    assert rig.pf_word(K["FORMHP_PF_REREADS"]) >= 1 and rig.pf_word(K["FORMHP_PF_REREAD_OK"]) == 1


def test_without_rereads_a_late_header_is_refused(sim):
    rig = _refusal(sim, header=(99, 0, 1, 0x80000000 | (8 << 16) | 8), rereads=0)
    assert rig.pf_word(K["FORMHP_PF_REREADS"]) == 0 and rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_HDR_TAG"]


def test_n_dev_drift_between_wait_and_put_is_an_error_not_a_silent_cut(sim):
    rig = Rig(sim, D=2, L=1)
    rig.write_request(0, 0, 0, 1, 8, 6)
    rig.wait(0)
    rig.n_dev[0] = 5  # something changed the row count behind the kernels' back
    rig.out32.fill_(1.0)
    rig.put(0)
    reason, who, _ = rig.verdict()
    assert reason == DC["FORMHP_ABORT_PROTOCOL"] and who == DC["FORMHP_PARTICIPANT_PEER0"] + rig.seat
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_NDEV"]
    assert rig.host_flag(0) == rig.cb


def test_copy_without_spin_is_a_named_state_error(sim):
    rig = Rig(sim, D=2, L=1)
    rig.write_request(0, 0, 0, 1, 8, 8)
    rig.wait(0, phase=K["FORMHP_PF_PHASE_COPY"])
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_STATE"] and int(rig.n_dev[0]) == 0
    assert rig.pf_word(K["FORMHP_PF_RDY"]) == 0


def test_a_chunk_beyond_the_use_budget_is_a_named_error(sim):
    rig = Rig(sim, D=2, L=1, max_uses=1)
    rig.pf[K["FORMHP_PF_K"]] = 2  # chunk 2 of a window that grants one use of 2 slots
    rig.wait(0)
    assert rig.pf_word(K["FORMHP_PF_ERR"]) == K["FORMHP_PF_ERR_K_RANGE"]


def test_the_launch_contract_codes(sim):
    rig = Rig(sim, D=2, L=3)
    def code(layer=0, B=8, phase=0, **kw):
        ep = pfk.PfEndpointC.from_buffer_copy(rig.ep)
        for key, val in kw.items():
            setattr(ep, key, val)
        return sim.formhp_sim_pf_contract(ep, layer, B, phase)
    assert code() == 0
    N = {v: k for k, v in pfk.contract_names(K).items()}
    assert code(pf_state=None) == N["NULL"]
    assert code(buffer_depth=0) == N["DEPTH"] and code(buffer_depth=17) == N["DEPTH"]
    assert code(sub_chunk_rows=0) == N["ROWS"] and code(max_rows=4) == N["ROWS"] and code(max_rows=0x8000) == N["ROWS"]
    assert code(req_slot_stride=rig.ep.req_slot_stride - 16) == N["STRIDE"] and code(req_slot_stride=rig.ep.req_slot_stride + 8) == N["STRIDE"]
    assert code(host_part_slot_stride=16) == N["STRIDE"]
    assert code(part_credit_flag_off=2) == N["ALIGN"] and code(pf_state=rig.pf.data_ptr() + 4) == N["ALIGN"]
    assert code(layer=3) == N["ARG"] and code(layer=-1) == N["ARG"] and code(B=0) == N["ARG"] and code(B=9) == N["ARG"] and code(phase=4) == N["ARG"]
    assert code(phase=3) == 0   # formhp-pfgridcopy-1122: HEAD (spin + header; the grid copy kernel follows)
    assert code(compact=2) == N["MISC"] and code(consume_in_put=2) == N["MISC"] and code(hdr_rereads=1001) == N["MISC"]


# ----------------------------------------------------------------------------------------------------------------------------------
# source rules: graph-capturable, no host, no mutant in production, the one build path
# ----------------------------------------------------------------------------------------------------------------------------------
def _pf_section():
    src = KERNEL_SRC.read_text()
    a = src.index("formhp-v100pfkern-1109 (V100 PREFILL GRAPH, kernel part")
    b = src.index("// formhp-d2d-1029 (FORMHP-PEER-ORDER): the boot probe of payload")
    return src[a:b]


def test_the_pf_kernels_have_no_host_call_no_dynamic_memory_no_dynamic_shared():
    sec = _pf_section()
    code = "\n".join(re.sub(r"//.*", "", ln) for ln in sec.splitlines())
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpy", "cudaMalloc", "malloc(", "new ", "extern __shared__", "printf", "cudaEvent",
                "cudaGetLastError", "cudaMemGetInfo"):
        assert bad not in code, bad
    assert "<<<" not in code
    assert code.count("__global__") == 3   # wait, put and (formhp-pfgridcopy-1122) the grid copy of a HEAD wait


def test_the_launchers_launch_one_block_with_no_dynamic_shared_memory():
    src = KERNEL_SRC.read_text()
    assert "formhp_xchg_peer_wait_pf_kernel<<<1, FORMHP_PEER_WAIT_THREADS, 0, stream>>>" in src
    assert "formhp_xchg_peer_put_pf_kernel<<<1, FORMHP_PEER_PUT_THREADS, 0, stream>>>" in src
    # formhp-pfgridcopy-1122: the request copy is the ONE grid of the piece (still no dynamic shared memory; spin and flags stay one-block kernels)
    assert "formhp_xchg_peer_copy_pf_kernel<<<(unsigned) blocks, FORMHP_PF_COPY_THREADS, 0, stream>>>" in src


def test_no_build_path_carries_a_mutant_and_the_peer_builds_this_file():
    from flliper.srt.layers.moe import formhp_graph_ops as go      # the one build of both sides: the V100's process loads formhp_peer_graph.peer_lib(SM70)

    assert any(str(p).endswith("formhp_xchg_kernels.cu") for p in go.GRAPH_SOURCES) and "peer_lib(" in (MOE / "formhp_v100_peer.py").read_text()
    for p in (MOE / "formhp_csrc" / "Makefile", MOE / "formhp_v100_peer.py", MOE / "formhp_graph_ops.py"):
        assert "FORMHP_PF_MUTANT" not in p.read_text(), p
    assert re.search(r"#ifndef FORMHP_PF_MUTANT\n#define FORMHP_PF_MUTANT 0\n#endif", KERNEL_SRC.read_text())


def test_the_binding_module_imports_no_flliper_and_only_the_stdlib():
    src = (MOE / "formhp_peer_pfkern.py").read_text()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert "flliper" not in mods
    assert mods <= {"__future__", "ctypes", "os", "re", "typing"}, mods


# ----------------------------------------------------------------------------------------------------------------------------------
# the compile test (sm_70 V100 peer build, sm_86 / sm_120 library build); needs nvcc, skipped without it (build machine has the CUDA headers, no nvcc)
# ----------------------------------------------------------------------------------------------------------------------------------
def _nvcc():
    for home in (os.environ.get("FLLIPER_V100_NVCC"), os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if home:
            cand = pathlib.Path(home) / "bin" / "nvcc" if not home.endswith("nvcc") else pathlib.Path(home)
            if cand.exists():
                return str(cand)
    return shutil.which("nvcc")


NVCC = _nvcc()


@pytest.mark.skipif(NVCC is None, reason="no nvcc")
@pytest.mark.parametrize("gencode", ["arch=compute_70,code=sm_70", "arch=compute_86,code=sm_86", "arch=compute_120,code=sm_120"], ids=["sm_70", "sm_86", "sm_120"])
def test_the_exchange_kernels_with_the_prefill_pieces_compile(tmp_path, gencode):
    """the peer's own build command (formhp_v100_peer.build_kernels: sm_70, -Xptxas -Werror -Werror all-warnings) for sm_70, the Makefile's ARCH for the others"""
    ver = subprocess.run([NVCC, "--version"], capture_output=True, text=True).stdout
    if "sm_70" in gencode and re.search(r"release 1[3-9]\.", ver):
        pytest.skip("this nvcc is CUDA >= 13: it builds no sm_70 (the V100 peer builds with its own CUDA 12.x: FLLIPER_V100_NVCC)")
    obj = tmp_path / "x.o"
    cmd = [NVCC, "-std=c++17", "-gencode", gencode, "-Wno-deprecated-gpu-targets", "-O2", "-Xptxas", "-Werror", "-Werror", "all-warnings", "-c", "formhp_xchg_kernels.cu",
           "-o", str(obj)]
    r = subprocess.run(["nice", "-n", "19"] + cmd, cwd=pfk.CSRC, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-3000:]
    nm = shutil.which("nm")
    if nm:
        syms = subprocess.run([nm, str(obj)], capture_output=True, text=True).stdout
        assert "formhp_xchg_launch_peer_wait_pf" in syms and "formhp_xchg_launch_peer_put_pf" in syms and "formhp_peer_pf_abi" in syms


# ----------------------------------------------------------------------------------------------------------------------------------
# MUTANTS: each named scenario must FAIL against the mutated kernel source
# ----------------------------------------------------------------------------------------------------------------------------------
MUTANTS = {
    # mutant: (what is broken, the scenario that must fail, a piece of the failure text that names WHY it failed there)
    1: ("the chunk index never advances", lambda lib: scenario_pipeline(lib, deadline_ms=250), "(0, 0, 1, "),  # piece 1 serves chunk 0 again (8 rows) or, once the sender reused the slot, aborts (0)
    2: ("use = use0 + k instead of use0 + k / D", lambda lib: scenario_pipeline(lib, deadline_ms=250), "(0, 0, 1, 0, 5)"),
    3: ("no payload fence / read-back", scenario_readback, "== 1"),
    4: ("a set ABORT is ignored", scenario_abort_preset, "8 == 0"),
    5: ("no credit wait: the slot is overwritten before the host read it", scenario_slow_receiver, "(0, 0, 0"),
    6: ("the header's chunk tag is not checked", scenario_hdr_chunk_tag, "None is not None"),
    7: ("an aborted SPIN leaves RDY at 0", scenario_spin_abort_rdy, "must still raise RDY"),
    8: ("n_chunks of chunk 0 is not compared with the enqueued C", scenario_nchunks_vs_enqueued, "None is not None"),
}


@pytest.fixture(scope="module")
def mutant_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("pfmut")


@pytest.mark.parametrize("m", sorted(MUTANTS))
def test_mutant_is_caught(mutant_dir, m):
    desc, scenario, why = MUTANTS[m]
    lib = _build(mutant_dir, f"libmut{m}.so", mutant=m)
    with pytest.raises(AssertionError) as ei:
        scenario(lib)
    assert why in str(ei.value), (desc, str(ei.value)[:600])
    # and the clean twin of the same scenario passes (the scenario is not the thing that is broken)
    clean = _build(mutant_dir, "libmut0.so", mutant=0)
    if m in (1, 2):
        scenario_pipeline(clean)
    else:
        scenario(clean)
