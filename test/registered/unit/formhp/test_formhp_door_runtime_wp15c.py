# SPDX-License-Identifier: Apache-2.0
"""WP15c: Python glue of the Form B spin-door runtime, CPU only, no GPU.

A Python "host card" (:class:`HostProducer`, plays side P of the WP6 protocol on the SAME memory) writes requests into a
mailbox; the REAL C++ poller thread (formhp_door_poller.cpp, built through its Makefile) serves them with the REAL AVX2 NVFP4
CPU tier (Basalt kernel, per-CCD pools, byte split) on cold experts of a REAL Qwen3.8-Flash-Next NVFP4 layer 0 (read through
``nvfp4_expert_layouts`` by the WP5 loader); the partial rows are compared with a float64 oracle at the WP5 cosine gate. Aborts
are raised on every side (poller deadline, producer abort, tier error, watchdog) and the runtime recovers by an epoch restart.

Run with CUDA_VISIBLE_DEVICES="" (the planner is about to use the GPUs), plain pytest, one file at a time, never -n.
This LXC's cpuset is CCD0 only: the two-CCD split is tested on a FAKE topology (two halves of CCD0).
"""

from __future__ import annotations

import ctypes
import logging
import os
import random
import threading
import time

import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_door as D
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64, load_expert_projection
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="stage-a-test-cpu")

CKPT = os.environ.get("FLLIPER_FORMHP_CKPT", "/models/Qwen3.8-Flash-Next-NVFP4-nvidia")
needs_ckpt = pytest.mark.skipif(not os.path.isdir(CKPT), reason=f"checkpoint not present at {CKPT}")
pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

COS_ACCEPT = 0.9999  # the WP5 gate
H, I, K = 2560, 640, 10
N_EXPERTS = 512
LPR = 3  # layers per round in the tests (the protocol constant is 48; the poller's seq arithmetic takes it as a parameter)
REAL_IDS = (0, 1, 2, 3, 4, 5)
LOG = "flliper.formhp.door"


# ---------------------------------------------------------------------------------------------- topology / experts
def fake_two_ccds():
    """Two 'CCDs' carved out of what this process may run on (the sandbox has CCD0 only): cpus 0-3 + SMT 16-19 and 4-7 + 20-23.
    Falls back to whatever is allowed, split in half, so the test also runs on a smaller cpuset."""
    allowed = sorted(os.sched_getaffinity(0))
    real = [c for c in T.detect_ccds() if any(x in allowed for x in c.cpus)]
    if len(real) >= 2:  # a real two-CCD cpuset: use it as is
        return real[:2]
    phys = [c for c in allowed if c in real[0].physical] if real else allowed[: len(allowed) // 2]
    if len(phys) < 4:
        pytest.skip("need >= 4 physical cpus to fake two CCDs")
    half = len(phys) // 2
    mk = lambda i, p: T.Ccd(i, tuple(sorted(p + [x for x in allowed if x not in phys and any(abs(x - y) == 16 for y in p)])), tuple(p))
    return [mk(0, phys[:half]), mk(1, phys[half : half * 2])]


@pytest.fixture(scope="module")
def raw_experts():
    if not os.path.isdir(CKPT):
        pytest.skip("checkpoint missing")
    out = {}
    for e in REAL_IDS:
        raw = {p: load_expert_projection(CKPT, 0, e, p) for p in ("gate_proj", "up_proj", "down_proj")}
        out[e] = tuple((r["weight"], r["weight_scale"], float(r["weight_scale_2"])) for r in raw.values())
    return out


@pytest.fixture(scope="module")
def ggml_experts(raw_experts):
    return {e: k.expert_from_native_projections(*raw_experts[e]) for e in REAL_IDS}


class Oracle:
    """float64 dequantised weights of the real experts (cached), forward on bf16-rounded activations."""

    def __init__(self, raw):
        self.raw, self.w = raw, {}

    def expert(self, e, x64):
        if e not in self.w:
            g, u, d = self.raw[e]
            self.w[e] = tuple(dequant_modelopt_float64(t[0], t[1], torch.tensor(t[2])) for t in (g, u, d))
        wg, wu, wd = self.w[e]
        gg, uu = x64 @ wg.T, x64 @ wu.T
        return ((gg * torch.sigmoid(gg)) * uu) @ wd.T

    def partial(self, x_bf16, ids, w, owner):
        """sum_j w[r,j] * expert(owner(ids[r,j]))(x[r]) for the unmasked ids; rows [n, H] float64."""
        n = x_bf16.shape[0]
        out = torch.zeros(n, H, dtype=torch.float64)
        x64 = x_bf16.to(torch.float64)
        for r in range(n):
            for j in range(K):
                i = int(ids[r, j])
                if i >= 0:
                    out[r] += float(w[r, j]) * self.expert(owner[i], x64[r : r + 1])[0]
        return out


@pytest.fixture(scope="module")
def oracle(raw_experts):
    return Oracle(raw_experts)


def cosine(a, b):
    a, b = a.to(torch.float64).reshape(-1), b.to(torch.float64).reshape(-1)
    return float((a @ b) / (a.norm() * b.norm()))


# layer l -> {mailbox id -> real expert id}: layer 0 identity, layer 1 permuted at other ids, layer 2 sparse high ids
LAYER_MAP = {
    0: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
    1: {100: 5, 101: 4, 102: 3, 103: 2, 104: 1, 105: 0},
    2: {500: 2, 507: 0, 511: 5},
}


def register_all(dtier, ggml, layer_map=LAYER_MAP):
    for layer, m in layer_map.items():
        for mid, real in m.items():
            dtier.register(layer, mid, ggml[real])


# ---------------------------------------------------------------------------------------------- the host card (producer P)
class HostProducer:
    def __init__(self, door: R.Door, deadline_s: float = 10.0):
        self.door, self.lay, self.lpr = door, door.layout, door.layers_per_round
        self.round = 0
        self.deadline_s = deadline_s

    def mirror0(self):
        return self.door.block.mirror(D.PARTICIPANT_HOST)

    def publish(self, layer, x_bf16, ids, w):
        d, lay = self.door, self.lay
        n = x_bf16.shape[0]
        seq = D.door_seq(self.round, layer, self.lpr)
        base = d.base + lay.req_slot_off(seq)
        xb = x_bf16.contiguous().view(torch.int16).numpy().tobytes()
        ctypes.memmove(base, xb, len(xb))
        ib = ids.to(torch.int32).contiguous().numpy().tobytes()
        wb = w.to(torch.float32).contiguous().numpy().tobytes()
        ctypes.memmove(base + lay.req_ids_off, ib, len(ib))
        ctypes.memmove(base + lay.req_w_off, wb, len(wb))
        R.store_u64(base + lay.req_trailer_off, n)
        R.store_u64(base + lay.req_trailer_off + 8, seq)  # stamp
        R.store_u64(d.base + D.OFF_REQ, seq)              # the flag LAST (x86 TSO stands for the release fence)
        return seq

    def wait_done(self, seq, deadline_s=None):
        code, v = D.spin_wait(self.door.done, seq, self.mirror0,
                              int((deadline_s or self.deadline_s) * 1e9), probe_mask=15, relax=lambda: time.sleep(0))
        return code, v

    def read_response(self, seq, n):
        d, lay = self.door, self.lay
        base = d.base + lay.resp_slot_off(seq)
        nrows = R.load_u64(base + lay.resp_trailer_off)
        stamp = R.load_u64(base + lay.resp_trailer_off + 8)
        assert (nrows, stamp) == (n, seq), f"response trailer {(nrows, stamp)} != {(n, seq)}"
        buf = (ctypes.c_float * (n * H)).from_address(base)
        return torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape(n, H).clone() if n else torch.zeros(0, H)

    def abort(self, reason, seq):
        """P's abort procedure = DoorModel.ops_for('P'): claim, mirror_other (CPU), mirror_self (HOST), release REQ, diag, published."""
        d = self.door
        aw = D.abort_word(reason, D.PARTICIPANT_HOST, seq)
        won = d.diag(D.DIAG_CLAIM) == 0
        if won:
            R.store_u64(d.base + D.OFF_DIAG + 8 * D.DIAG_CLAIM, aw)
        blk = d.block
        for m in (D.PARTICIPANT_CPU, D.PARTICIPANT_HOST):
            if blk.mirror(m) == 0:
                R.store_u64(blk.mirror_ptr(m), aw)
        R.store_u64(d.base + D.OFF_REQ, D.RELEASE_WORD)
        if won:
            for word, val in ((D.DIAG_BEAT, d.beat()), (D.DIAG_REQ_SEEN, d.req()), (D.DIAG_DONE_SEEN, d.done()), (D.DIAG_WANT, seq)):
                R.store_u64(d.base + D.OFF_DIAG + 8 * word, val)
            R.store_u64(d.base + D.OFF_DIAG + 8 * D.DIAG_PUBLISHED, aw)

    def end_round(self):
        self.round += 1


def make_request(rng, n_rows, mailbox_ids, mask_prob=0.35):
    """Random window: bf16 activations, ids drawn from the registered mailbox ids with some slots masked (-1 = not mine)."""
    x = torch.randn(n_rows, H, generator=torch.Generator().manual_seed(rng.randrange(1 << 30))).to(torch.bfloat16)
    ids = torch.full((n_rows, K), -1, dtype=torch.int32)
    w = torch.zeros(n_rows, K, dtype=torch.float32)
    for r in range(n_rows):
        pick = rng.sample(mailbox_ids, min(len(mailbox_ids), K))
        for j in range(K):
            if j < len(pick) and rng.random() > mask_prob:
                ids[r, j] = pick[j]
                w[r, j] = rng.uniform(0.05, 0.4)
    return x, ids, w


def make_runtime(topology="shared", ccds=None, ggml=None, **over):
    cfg_kw = dict(layout=D.MailboxLayout(max_rows=8, hidden=H, topk=K, nslot=1), layers_per_round=LPR, topology=topology,
                  deadline_req_ns=5_000_000_000, backend="mmap", smt=False, threads_per_ccd=2)
    cfg_kw.update(over)
    rt = R.DoorRuntime.create(R.DoorConfig(**cfg_kw), n_layers=LPR, n_experts=N_EXPERTS, ccds=ccds or fake_two_ccds())
    if ggml is not None:
        for t in rt.tiers:
            register_all(t, ggml)
    return rt


def run_round(rt, prod, rng, oracle, layer_map=LAYER_MAP, n_rows_choices=(1, 3, 8, 0, 5), check=True):
    """One round of LPR layers through ONE door. The requests are generated first and the answers verified after the round, so
    the gap between two layers of the round is only the emulator's own overhead (the in-round deadline of the poller is real).
    Returns the worst cosine of the rows that have an expert."""
    reqs = [make_request(rng, rng.choice(n_rows_choices), list(layer_map[layer])) for layer in range(LPR)]
    got = []
    for layer, (x, ids, w) in enumerate(reqs):
        seq = prod.publish(layer, x, ids, w)
        code, _ = prod.wait_done(seq)
        assert code == D.WAIT_OK, f"layer {layer} seq {seq}: wait code {code}"
        got.append(prod.read_response(seq, x.shape[0]))
    prod.end_round()
    worst = 1.0
    if check:
        for layer, ((x, ids, w), out) in enumerate(zip(reqs, got)):
            ref = oracle.partial(x, ids, w, layer_map[layer]) if x.shape[0] else None
            for r in range(x.shape[0]):
                if (ids[r] >= 0).any():
                    c = cosine(out[r], ref[r])
                    worst = min(worst, c)
                    assert c >= COS_ACCEPT, f"layer {layer} row {r}: cosine {c:.7f}"
                else:
                    assert torch.count_nonzero(out[r]) == 0, "row without an expert must be exact zero"
    return worst


def wait_exit(rt, timeout=5.0):
    assert rt.wait_until(rt.any_exited, timeout), "poller still running"
    return rt.statuses()


# ============================================================================================== build / ABI / memory
def test_poller_library_built_through_the_makefile_and_abi_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_LIB_DIR", str(tmp_path))
    monkeypatch.setattr(R, "_POLLER_LIB", None)
    so = R.build_poller_library()
    assert os.path.dirname(so) == str(tmp_path) and os.path.basename(so).startswith("libformhp_door_poller_")
    mt = os.path.getmtime(so)
    assert R.build_poller_library() == so and os.path.getmtime(so) == mt  # cached by source hash, not rebuilt
    L = R.poller_lib()
    assert L is not None
    # struct sizes the loader verified, once more by hand
    buf = (ctypes.c_uint64 * 5)()
    L.formhp_poller_abi(buf, 5)
    assert buf[0] == ctypes.sizeof(R.PollerCfg) and buf[1] == ctypes.sizeof(R.PollerStatusC) and buf[2] == ctypes.sizeof(R.TierCall)
    assert buf[4] == D.C["FORMHP_DOOR_PROTOCOL_VERSION"]
    monkeypatch.setattr(R, "_POLLER_LIB", None)  # leave the module cache clean for the other tests


def test_abi_drift_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_LIB_DIR", str(tmp_path))
    monkeypatch.setattr(R, "_POLLER_LIB", None)

    class Bigger(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint64 * 400)]

    monkeypatch.setattr(R, "PollerCfg", Bigger)
    with pytest.raises(RuntimeError, match="ABI drift"):
        R.poller_lib()
    monkeypatch.setattr(R, "_POLLER_LIB", None)


def test_tier_error_names_match_the_cpp_enum():
    L = k.lib()
    assert [L.formhp_tier_err_code(i) for i in range(len(R.TIER_ERRORS))] == list(range(len(R.TIER_ERRORS)))
    assert L.formhp_tier_err_code(len(R.TIER_ERRORS)) == -1


def test_door_block_layout_alignment_and_zero():
    lay = D.MailboxLayout(8, H, K, 1)
    blk = R.DoorBlock(lay, 2, LPR, backend="mmap")
    try:
        assert blk.mem.ptr % 4096 == 0
        for d in blk.doors:
            assert d.base % D.LINE_BYTES == 0 and d.base % 4096 == 0
        a, b = blk.doors
        assert b.base - a.base >= lay.total_bytes  # no overlap
        assert (a.base + lay.total_bytes <= b.base) and (blk.mem.ptr + 8 * D.MIRROR_BYTES <= a.base)
        assert all(blk.mirror(i) == 0 for i in range(8)) and a.req() == a.done() == 0
        R.store_u64(a.base + D.OFF_REQ, 7)
        R.store_u64(blk.mirror_ptr(1), 9)
        R.store_u64(b.base + lay.total_bytes - 8, 5)  # last word of the last door
        blk.zero()
        assert a.req() == 0 and blk.mirror(1) == 0 and R.load_u64(b.base + lay.total_bytes - 8) == 0
        ld = a.layer(2)
        assert ld.seq(0) == 3 and ld.seq(4) == 4 * LPR + 3
        assert ld.req_slot(5) == a.base + lay.req_slot_off(5) and ld.resp_slot(5) == a.base + lay.resp_slot_off(5)
        with pytest.raises(ValueError):
            a.layer(LPR)
        spec = ld.endpoint_spec(deadline_ns=123)
        assert spec["door"] == a.dev_base and spec["layer"] == 2 and spec["self"] == D.PARTICIPANT_HOST
        assert spec["geom"]["hidden"] == H and len(spec["mirrors"]) == 8 and spec["mirrors"][1] == blk.dev_mirror(1)
        rec = a.abort_record()
        assert not rec.aborted and rec.reason_name == "none" and not rec.complete
    finally:
        blk.close()


def test_cuda_host_alloc_path_with_a_fake_cudart():
    """The cuda backend asks for Portable|Mapped, never write-combined, takes the device pointer from cudaHostGetDevicePointer
    and frees through cudaFreeHost. (Real cudart behaviour is a window item.)"""
    import mmap

    class Fake:
        def __init__(self):
            self.calls = []

        def host_alloc(self, nbytes, flags):
            self.mm = mmap.mmap(-1, nbytes)
            self.anchor = ctypes.c_char.from_buffer(self.mm)
            self.calls.append(("alloc", nbytes, flags))
            return ctypes.addressof(self.anchor)

        def host_device_ptr(self, ptr):
            self.calls.append(("devptr", ptr))
            return ptr + 0x10000000

        def free_host(self, ptr):
            self.calls.append(("free", ptr))

    f = Fake()
    mem = R.HostMemory(5000, backend="cuda", cudart=f)
    assert f.calls[0] == ("alloc", 8192, R.CUDA_HOST_ALLOC_PORTABLE | R.CUDA_HOST_ALLOC_MAPPED)
    assert f.calls[0][2] == 3 and not (f.calls[0][2] & 0x04)  # 0x04 = cudaHostAllocWriteCombined
    assert mem.dev_ptr == mem.ptr + 0x10000000 and R.load_u64(mem.ptr) == 0
    ptr = mem.ptr
    mem.close()
    assert f.calls[-1] == ("free", ptr)
    with pytest.raises(ValueError):
        R.HostMemory(64, backend="nope")
    assert R.cuda_present() is False  # CUDA_VISIBLE_DEVICES=""


def test_choose_poller_cpus():
    ccds = [T.Ccd(0, (0, 1, 2, 3, 16, 17, 18, 19), (0, 1, 2, 3)), T.Ccd(1, (4, 5, 6, 7, 20, 21, 22, 23), (4, 5, 6, 7))]
    allowed = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
    assert R.choose_poller_cpus([0, 1, 2, 3], allowed, ccds) == [16]            # SMT sibling region of the same CCD, no worker cpu
    assert R.choose_poller_cpus([4, 5, 6, 7], allowed, ccds) == [20]            # CCD1's own
    assert R.choose_poller_cpus([0, 1, 2, 3, 16, 17, 18, 19], allowed, ccds)[0] in (4, 5, 6, 7, 20, 21, 22, 23)  # CCD full -> other CCD
    assert R.choose_poller_cpus([0, 1], [0, 1], None) == []                     # nothing free -> unpinned


def test_choose_poller_cpus_warns_when_unpinned(caplog):
    with caplog.at_level(logging.WARNING, logger=LOG):
        assert R.choose_poller_cpus([3], [3]) == []
    assert any("FORMHP-DOOR-POLLER-CPU" in r.message for r in caplog.records)


def test_assign_experts_to_doors_is_byte_balanced_and_deterministic():
    own = R.assign_experts_to_doors([100] * 8, 2)
    assert own == [0, 1, 0, 1, 0, 1, 0, 1]
    sizes = [90, 50, 50, 40, 30, 10]
    own = R.assign_experts_to_doors(sizes, 2)
    load = [sum(s for s, o in zip(sizes, own) if o == d) for d in (0, 1)]
    assert abs(load[0] - load[1]) <= max(sizes) and load == [140, 130]
    assert R.assign_experts_to_doors(sizes, 2) == own
    assert R.assign_experts_to_doors([5, 5, 5], 1) == [0, 0, 0]
    with pytest.raises(ValueError):
        R.assign_experts_to_doors([1], 0)


# ============================================================================================== the adapter alone (no poller)
def _direct_call(dtier, layer, x_bf16, ids, w, geom=None):
    """formhp_door_tier_fn called like the poller does, on plain host buffers."""
    n = x_bf16.shape[0]
    xb = x_bf16.contiguous()
    ids = ids.to(torch.int32).contiguous()
    w = w.to(torch.float32).contiguous()
    out = torch.full((max(n, 1), H), 123.0, dtype=torch.float32)
    call = R.TierCall(seq=1, layer=layer, n_rows=n, x=xb.data_ptr(), ids=ids.data_ptr(), w=w.data_ptr(), out=out.data_ptr(),
                      geom=geom or R.Geom(8, H, K, 1))
    fn = R.TIER_FN(dtier.fn_ptr)
    rc = fn(dtier.user_ptr, ctypes.byref(call))
    return rc, out[:n]


@needs_ckpt
def test_adapter_matches_float64_oracle_with_masking_duplicates_and_layers(ggml_experts, oracle):
    rt = make_runtime(ggml=ggml_experts)
    try:
        dt = rt.tiers[0]
        assert dt.registered() == sum(len(m) for m in LAYER_MAP.values())
        rng = random.Random(5)
        worst = 1.0
        for layer in range(LPR):
            x, ids, w = make_request(rng, 6, list(LAYER_MAP[layer]), mask_prob=0.5)
            ids[0, :] = -1                                  # a row with nothing for the CPU tier
            first = next(int(i) for i in ids.flatten() if i >= 0)
            ids[1, 0], ids[1, 1] = first, first             # the same expert twice in one row (weights add)
            w[1, 0], w[1, 1] = 0.1, 0.2
            rc, out = _direct_call(dt, layer, x, ids, w)
            assert rc == 0
            ref = oracle.partial(x, ids, w, LAYER_MAP[layer])
            assert torch.count_nonzero(out[0]) == 0
            for r in range(1, 6):
                if (ids[r] >= 0).any():
                    worst = min(worst, cosine(out[r], ref[r]))
        print(f"[adapter direct] worst cosine {worst:.7f}")
        assert worst >= COS_ACCEPT
        st = dt.stats()
        assert st["calls"] == LPR and st["errors"] == 0 and st["unique_experts"] > 0 and st["bytes"] > 0
    finally:
        rt.close()


@needs_ckpt
def test_adapter_summation_order_is_per_row_and_independent_of_the_other_rows(ggml_experts):
    """Row r's partial depends only on row r: the same row alone and inside a bigger batch is bit-identical (the f32 sum runs j
    ascending per row; the expert result of a row does not depend on its batch mates)."""
    rt = make_runtime(ggml=ggml_experts)
    try:
        dt = rt.tiers[0]
        rng = random.Random(11)
        x, ids, w = make_request(rng, 5, list(LAYER_MAP[0]), mask_prob=0.0)
        rc, full = _direct_call(dt, 0, x, ids, w)
        assert rc == 0
        for r in range(5):
            rc, one = _direct_call(dt, 0, x[r : r + 1], ids[r : r + 1], w[r : r + 1])
            assert rc == 0 and torch.equal(one[0], full[r]), f"row {r} depends on its batch"
    finally:
        rt.close()


@needs_ckpt
def test_adapter_errors_are_named_and_the_output_stays_defined(ggml_experts):
    rt = make_runtime(ggml=ggml_experts)
    try:
        dt = rt.tiers[0]
        rng = random.Random(3)
        x, ids, w = make_request(rng, 2, [0, 1], mask_prob=0.0)
        bad = ids.clone()
        bad[0, 0] = 7                                   # not registered on layer 0
        rc, out = _direct_call(dt, 0, x, bad, w)
        assert R.TIER_ERRORS[rc] == "no_expert"
        bad[0, 0] = N_EXPERTS                           # past the table
        assert R.TIER_ERRORS[_direct_call(dt, 0, x, bad, w)[0]] == "id_range"
        assert R.TIER_ERRORS[_direct_call(dt, LPR, x, ids, w)[0]] == "layer"
        assert R.TIER_ERRORS[_direct_call(dt, 0, x, ids, w, geom=R.Geom(8, 2432, K, 1))[0]] == "geometry"  # hidden != expert n_embd
        st = dt.stats()
        assert st["errors"] == 4 and R.TIER_ERRORS[st["last_err"]] == "geometry"
        # unregister under a live table
        dt.unregister(0, 1)
        assert R.TIER_ERRORS[_direct_call(dt, 0, x, ids, w)[0]] == "no_expert"
        dt.register(0, 1, ggml_experts[1])
        assert _direct_call(dt, 0, x, ids, w)[0] == 0
        with pytest.raises(ValueError):
            dt.register(LPR, 0, ggml_experts[0])        # layer outside the table
        with pytest.raises(ValueError):
            dt.register(0, N_EXPERTS, ggml_experts[0])
    finally:
        rt.close()


# ============================================================================================== end to end: shared door, real poller
@needs_ckpt
def test_e2e_shared_door_real_poller_real_cpu_tier_vs_float64_oracle(ggml_experts, oracle, caplog):
    ccds = fake_two_ccds()
    rt = make_runtime("shared", ccds, ggml_experts)
    try:
        assert len(rt.doors) == 1 and len(rt.tiers[0].tier.pools) == 2           # one door, one pool per (fake) CCD
        with caplog.at_level(logging.INFO, logger=LOG):
            rt.start()
        assert any("FORMHP-DOOR-EPOCH-START" in r.message and "topology=shared" in r.message for r in caplog.records)
        prod = HostProducer(rt.doors[0])
        rng = random.Random(1)
        worst = min(run_round(rt, prod, rng, oracle) for _ in range(4))          # 4 rounds x 3 layers, sizes 0..8
        print(f"[e2e shared] 4 rounds x {LPR} layers, worst row cosine {worst:.7f}")
        st = rt.status()
        assert st.running and st.served == 4 * LPR and st.last_done_seq == 4 * LPR and st.next_seq == 4 * LPR + 1
        assert rt.doors[0].done() == 4 * LPR and rt.doors[0].req() == 4 * LPR
        assert rt.next_round_layer() == (4, 0) and rt.epoch == 0
        ts = rt.stats()[0]
        assert ts["calls"] == 4 * LPR and ts["errors"] == 0
        # pools really pinned where the plan says, and the poller on its own non-worker cpu of the first pool's CCD
        pins = rt.tiers[0].tier.probe_pinning()
        assert pins == [list(c) for _, c in rt.tiers[0].tier.pool_cpus]
        workers = {c for _, cs in rt.tiers[0].tier.pool_cpus for c in cs}
        aff = os.sched_getaffinity(st.tid)
        assert len(aff) == 1 and not (aff & workers) and next(iter(aff)) in ccds[0].cpus
        assert os.getpriority(os.PRIO_PROCESS, st.tid) == rt.cfg.poller_nice
        assert not rt.block.doors[0].abort_record().aborted
        final = rt.stop()
        assert final[0].outcome == R.POLLER_EXIT_STOPPED
    finally:
        rt.close()


@needs_ckpt
def test_e2e_shrink_to_one_ccd_gives_bit_identical_partials(ggml_experts):
    """DONE is published after BOTH pools finished: the 2-pool result equals the 1-pool result bit for bit (a half-finished
    result would differ), also across the seat hook applied while the poller is running."""
    rt = make_runtime("shared", fake_two_ccds(), ggml_experts)
    try:
        rt.start()
        prod = HostProducer(rt.doors[0])
        x, ids, w = make_request(random.Random(2), 8, list(LAYER_MAP[0]), mask_prob=0.0)
        outs = []
        for seat in (False, True, False):
            rt.set_seat_state(seat)
            assert (rt.tiers[0].tier.active_ccds == (0,)) == seat
            for layer in range(LPR):
                seq = prod.publish(layer, x, ids, w) if layer == 0 else prod.publish(layer, x[:0], ids[:0], w[:0])
                assert prod.wait_done(seq)[0] == D.WAIT_OK
                if layer == 0:
                    outs.append(prod.read_response(seq, 8))
            prod.end_round()
        assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
        assert torch.count_nonzero(outs[0]) > 0
        assert rt.tiers[0].tier.capacity().total_bytes_per_s == 2 * T.DESIGN_CCD_BYTES_PER_S
    finally:
        rt.close()


@needs_ckpt
def test_e2e_per_pool_doors_each_ccd_one_door_producer_masks_by_owner_table(ggml_experts, oracle):
    ccds = fake_two_ccds()
    rt = make_runtime("per_pool", ccds, ggml_experts)
    try:
        assert len(rt.doors) == 2 and all(len(t.tier.pools) == 1 for t in rt.tiers)
        rt.start()
        # the mailbox ids of layer l and who owns them: byte-balanced static table (equal experts -> alternating)
        rng = random.Random(9)
        prods = [HostProducer(d) for d in rt.doors]
        worst = 1.0
        for rnd in range(3):
            for layer in range(LPR):
                ids_all = list(LAYER_MAP[layer])
                owner = R.assign_experts_to_doors([1] * (max(ids_all) + 1), 2)
                x, ids, w = make_request(rng, 4, ids_all, mask_prob=0.2)
                total = torch.zeros(4, H, dtype=torch.float32)
                seqs = []
                for di, p in enumerate(prods):
                    mids = torch.where(torch.tensor([[owner[int(i)] == di if i >= 0 else False for i in row] for row in ids]), ids,
                                       torch.full_like(ids, -1))
                    seqs.append((p, p.publish(layer, x, mids, w)))
                for p, seq in seqs:
                    assert p.wait_done(seq)[0] == D.WAIT_OK
                    total += p.read_response(seq, 4)
                ref = oracle.partial(x, ids, w, LAYER_MAP[layer])
                for r in range(4):
                    if (ids[r] >= 0).any():
                        worst = min(worst, cosine(total[r], ref[r]))
            for p in prods:
                p.end_round()
        print(f"[e2e per_pool] 3 rounds x {LPR} layers x 2 doors, worst cosine of the summed partials {worst:.7f}")
        assert worst >= COS_ACCEPT
        sts = rt.statuses()
        assert all(s.running and s.served == 3 * LPR for s in sts)
        # each poller sits on a non-worker cpu of ITS CCD, and the doors are independent memory
        for s, tier, ccd in zip(sts, rt.tiers, ccds):
            aff = os.sched_getaffinity(s.tid)
            workers = {c for _, cs in tier.tier.pool_cpus for c in cs}
            assert len(aff) == 1 and not (aff & workers) and next(iter(aff)) in ccd.cpus
        assert rt.doors[0].base != rt.doors[1].base
        # both doors share one abort-mirror group: an abort raised via door 0 stops door 1 as well
        rt.watchdog_abort(D.ABORT_PEER_GONE, 1)
        sts = wait_exit(rt)
        assert rt.wait_until(lambda: all(not s.running for s in rt.statuses()))
    finally:
        rt.close()


# ============================================================================================== aborts + epoch restart
def _clean_rounds_after_restart(rt, oracle, n=2, seed=77):
    prod = HostProducer(rt.doors[0])
    rng = random.Random(seed)
    for _ in range(n):
        run_round(rt, prod, rng, oracle)
    st = rt.status()
    assert st.running and st.served == n * LPR and st.next_seq == n * LPR + 1  # seq restarted at 1
    assert rt.next_round_layer() == (n, 0)
    return prod


@needs_ckpt
def test_epoch_restart_after_the_producer_dies_mid_round(ggml_experts, oracle, caplog):
    rt = make_runtime("shared", None, ggml_experts, deadline_req_ns=400_000_000)  # in-round REQ deadline 400 ms
    try:
        rt.start()
        prod = HostProducer(rt.doors[0])
        rng = random.Random(4)
        run_round(rt, prod, rng, oracle)                                   # round 0 whole
        x, ids, w = make_request(rng, 3, list(LAYER_MAP[0]))
        seq = prod.publish(0, x, ids, w)                                    # round 1 layer 0 ... then the producer goes silent
        assert prod.wait_done(seq)[0] == D.WAIT_OK
        sts = wait_exit(rt)                                                 # layer 1 never comes: DEADLINE_REQ
        assert sts[0].outcome == R.POLLER_EXIT_ABORTED_SELF and sts[0].abort_reason == D.ABORT_DEADLINE_REQ
        rec = rt.doors[0].abort_record()
        assert rec.complete and rec.reason_name == "deadline_req" and rec.who == D.PARTICIPANT_CPU and rec.seq == 5
        assert rec.mirrors[D.PARTICIPANT_CPU] and rec.mirrors[D.PARTICIPANT_HOST]
        assert rt.doors[0].done() == D.RELEASE_WORD                          # P's wait would pass and report ABORTED
        assert prod.wait_done(seq + 1)[0] == D.WAIT_ABORTED
        # a non-quiesced restart is refused, a quiesced one recovers
        with pytest.raises(R.DoorEpochError):
            rt.restart_epoch(producer_quiesced=False)
        seen = []
        with caplog.at_level(logging.INFO, logger=LOG):
            er = rt.restart_epoch(producer_quiesced=True, cause="test: producer died mid-round",
                                  on_reset=lambda e: seen.append((e, rt.doors[0].req(), rt.doors[0].done(), rt.block.mirror(1))))
        assert seen == [(1, 0, 0, 0)]                                       # hook ran on a zeroed mailbox, epoch already 1
        assert rt.epoch == 1 and (er.old_epoch, er.new_epoch) == (0, 1) and er.records[0].reason_name == "deadline_req"
        assert er.outcomes == ("aborted_self",) and er.served == (4,)
        lines = [r.message for r in caplog.records if "FORMHP-DOOR-EPOCH-RESTART" in r.message]
        assert len(lines) == 1 and "epoch=0->1" in lines[0] and "reason=deadline_req" in lines[0] and "who=1" in lines[0]
        assert "test: producer died mid-round" in lines[0]
        assert any("FORMHP-DOOR-EPOCH-START epoch=1" in r.message for r in caplog.records)
        assert not rt.doors[0].abort_record().aborted
        _clean_rounds_after_restart(rt, oracle)
    finally:
        rt.close()


@needs_ckpt
def test_epoch_restart_after_a_producer_side_abort(ggml_experts, oracle, caplog):
    """P gives up on DONE (a P-side deadline abort, the host card's graph path): REQ gets RELEASE_WORD, both mirrors are set,
    the poller leaves (precheck or released, never a DONE after the abort), the new epoch serves from seq 1."""
    rt = make_runtime("shared", None, ggml_experts)
    try:
        rt.start()
        prod = HostProducer(rt.doors[0])
        rng = random.Random(6)
        run_round(rt, prod, rng, oracle)
        x, ids, w = make_request(rng, 8, list(LAYER_MAP[0]), mask_prob=0.0)
        seq = prod.publish(0, x, ids, w)
        prod.abort(D.ABORT_DEADLINE_DONE, seq)                               # P loses patience right after publishing
        sts = wait_exit(rt)
        assert sts[0].outcome in (R.POLLER_EXIT_PRECHECK, R.POLLER_EXIT_RELEASED)
        rec = rt.doors[0].abort_record()
        assert rec.complete and rec.reason_name == "deadline_done" and rec.who == D.PARTICIPANT_HOST and rec.seq == seq
        assert rt.doors[0].req() == D.RELEASE_WORD
        with caplog.at_level(logging.WARNING, logger=LOG):
            rt.restart_epoch(producer_quiesced=True, cause="test: P deadline")
        assert any("reason=deadline_done" in r.message and "who=0" in r.message for r in caplog.records)
        _clean_rounds_after_restart(rt, oracle)
    finally:
        rt.close()


@needs_ckpt
def test_epoch_restart_after_a_cpu_tier_error_then_the_expert_is_registered(ggml_experts, oracle, caplog):
    rt = make_runtime("shared", None, ggml_experts)
    try:
        rt.start()
        dt = rt.tiers[0]
        dt.unregister(0, 2)                                                  # the cold set lost an expert the producer still asks for
        prod = HostProducer(rt.doors[0])
        x, ids, w = make_request(random.Random(8), 2, [2], mask_prob=0.0)
        seq = prod.publish(0, x, ids, w)
        sts = wait_exit(rt)
        assert sts[0].outcome == R.POLLER_EXIT_ABORTED_SELF and sts[0].abort_reason == D.ABORT_CPU_TIER
        rec = rt.doors[0].abort_record()
        assert rec.reason_name == "cpu_tier" and R.TIER_ERRORS[rec.last_value] == "no_expert" and rec.who == D.PARTICIPANT_CPU
        assert prod.wait_done(seq)[0] == D.WAIT_ABORTED
        dt.register(0, 2, ggml_experts[2])                                  # the table survives the restart; fix it, restart
        with caplog.at_level(logging.WARNING, logger=LOG):
            rt.restart_epoch(producer_quiesced=True, cause="test: cpu tier error")
        assert any("reason=cpu_tier" in r.message and "last_value=3" in r.message for r in caplog.records)
        _clean_rounds_after_restart(rt, oracle)
    finally:
        rt.close()


@needs_ckpt
def test_epoch_restart_after_watchdog_peer_gone_and_two_restarts_in_a_row(ggml_experts, oracle):
    rt = make_runtime("shared", None, ggml_experts)
    try:
        rt.start()
        prod = HostProducer(rt.doors[0])
        run_round(rt, prod, random.Random(1), oracle)
        rt.watchdog_abort(D.ABORT_PEER_GONE, 2)
        wait_exit(rt)
        rec = rt.doors[0].abort_record()
        assert rec.reason_name == "peer_gone" and rec.who == D.WHO_WATCHDOG
        assert rt.doors[0].req() == 3 and rt.doors[0].done() == 3            # the watchdog writes ONLY mirrors + diag
        rt.restart_epoch(producer_quiesced=True, cause="test: watchdog")
        _clean_rounds_after_restart(rt, oracle, n=1)
        # restart again while the poller is healthy and running: orderly HOST_RELEASE, then a fresh epoch
        er = rt.restart_epoch(producer_quiesced=True, cause="test: planned")
        assert rt.epoch == 2 and er.records[0].reason_name == "none" and er.outcomes == ("running",)
        _clean_rounds_after_restart(rt, oracle, n=1)
        assert [e.new_epoch for e in rt.epochs] == [1, 2]
    finally:
        rt.close()


@needs_ckpt
def test_overflow_and_protocol_aborts_are_reported_through_the_runtime(ggml_experts):
    rt = make_runtime("shared", None, ggml_experts)
    try:
        rt.start()
        prod = HostProducer(rt.doors[0])
        d = rt.doors[0]
        # a flag with a skipped value: layer 1's seq published while the poller waits for layer 0's -> PROTOCOL
        x, ids, w = make_request(random.Random(1), 2, [0, 1], mask_prob=0.0)
        prod.publish(1, x, ids, w)                                           # seq 2 but 1 is expected: ">=" passes, v != next
        wait_exit(rt)
        rec = d.abort_record()
        assert rec.reason_name == "protocol" and rec.want == 1 and rec.last_value == 2
        rt.restart_epoch(producer_quiesced=True, cause="test: skipped request")
        # row count past the slot -> OVERFLOW
        base = d.base + d.layout.req_slot_off(1)
        R.store_u64(base + d.layout.req_trailer_off, 99)
        R.store_u64(base + d.layout.req_trailer_off + 8, 1)
        R.store_u64(d.base + D.OFF_REQ, 1)
        wait_exit(rt)
        assert d.abort_record().reason_name == "overflow"
    finally:
        rt.close()


# ============================================================================================== env consumers
def test_door_config_from_env(monkeypatch):
    for n in ("TOPOLOGY", "MAX_ROWS", "DEADLINE_REQ_NS", "POLLER_SPIN_NS", "POLLER_SLEEP_NS", "POLLER_CPUS", "POLLER_NICE"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_DOOR_{n}", raising=False)
    for n in ("THREADS_PER_CCD", "SMT", "POOLS_PER_CCD", "CCD_GBPS", "SEAT"):
        monkeypatch.delenv(f"FLLIPER_FORMHP_CPU_{n}", raising=False)
    c = R.DoorConfig.from_env()                                                # defaults = the protocol constants
    assert (c.topology, c.deadline_req_ns, c.spin_ns, c.sleep_ns, c.poller_cpus, c.poller_nice) == (
        "shared", D.C["FORMHP_DOOR_DEADLINE_REQ_NS"], D.C["FORMHP_DOOR_POLLER_SPIN_NS"], D.C["FORMHP_DOOR_POLLER_SLEEP_NS"], None, 5)
    assert c.layout.max_rows == D.C["FORMHP_DOOR_MAX_ROWS"] and c.seat_running is None and c.ccd_bytes_per_s is None and not c.smt
    for k_, v in {"FLLIPER_FORMHP_DOOR_TOPOLOGY": "per_pool", "FLLIPER_FORMHP_DOOR_MAX_ROWS": "4",
                  "FLLIPER_FORMHP_DOOR_DEADLINE_REQ_NS": "1234567", "FLLIPER_FORMHP_DOOR_POLLER_SPIN_NS": "11",
                  "FLLIPER_FORMHP_DOOR_POLLER_SLEEP_NS": "22", "FLLIPER_FORMHP_DOOR_POLLER_CPUS": "2-3,9",
                  "FLLIPER_FORMHP_DOOR_POLLER_NICE": "0", "FLLIPER_FORMHP_CPU_THREADS_PER_CCD": "4",
                  "FLLIPER_FORMHP_CPU_SMT": "1", "FLLIPER_FORMHP_CPU_POOLS_PER_CCD": "2", "FLLIPER_FORMHP_CPU_CCD_GBPS": "19.5",
                  "FLLIPER_FORMHP_CPU_SEAT": "1"}.items():
        monkeypatch.setenv(k_, v)
    c = R.DoorConfig.from_env()
    assert (c.topology, c.layout.max_rows, c.deadline_req_ns, c.spin_ns, c.sleep_ns, list(c.poller_cpus), c.poller_nice) == (
        "per_pool", 4, 1234567, 11, 22, [2, 3, 9], 0)
    assert (c.threads_per_ccd, c.smt, c.pools_per_ccd, c.ccd_bytes_per_s, c.seat_running) == (4, True, 2, 19.5e9, True)
    assert R.DoorConfig.from_env(deadline_req_ns=9).deadline_req_ns == 9      # explicit arguments win
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_SEAT", "0")
    assert R.DoorConfig.from_env().seat_running is False


def test_install_from_env_builds_nothing_without_formhp(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    before = threading.active_count()
    assert R.install_from_env(LPR, N_EXPERTS) is None                          # the default path is untouched
    assert threading.active_count() == before


def test_install_from_env_with_formhp_builds_a_runtime_from_the_knobs(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_THREADS_PER_CCD", "2")
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_CCD_GBPS", "20")
    monkeypatch.setenv("FLLIPER_FORMHP_DOOR_LIB_DIR", os.environ.get("FLLIPER_FORMHP_DOOR_LIB_DIR", ""))
    rt = R.install_from_env(LPR, N_EXPERTS, backend="mmap", layers_per_round=LPR)
    try:
        assert rt is not None and rt.cfg.topology == "shared" and rt._pool is None   # built, not started
        cap = rt.tiers[0].tier.capacity()
        assert cap.source == "given" and cap.total_bytes_per_s == 20e9 * len(cap.active_ccds)
        assert rt.cfg.threads_per_ccd == 2
    finally:
        rt.close()


def test_runtime_close_stops_its_threads_and_refuses_reuse():
    base = threading.active_count()
    rt = make_runtime("shared")
    rt.start()
    assert rt.status().running
    rt.close()
    rt.close()  # idempotent
    with pytest.raises(R.DoorEpochError):
        rt.start()
    assert threading.active_count() <= base
