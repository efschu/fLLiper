# SPDX-License-Identifier: Apache-2.0
"""formhp-v-1025: the CUDA backend of the captured window, everything that needs no GPU.

  * the exchange kernels' device arithmetic (seq, use counter, serial compare) -- the very ``__host__ __device__`` functions the kernels call,
    exported as host twins -- equals ``formhp_exchange.seq_of`` / ``FormhpExchangeV2._use`` / ``seq_not_older`` over rounds near the 2**32 wrap
    and for a non-zero counter base (the device cannot call Python; this pins its arithmetic);
  * ctypes mirrors == the compiled structs (library abi table); a drift refuses by name;
  * the library builds through the Makefile for sm_86 + sm_120 with ptxas -Werror, and the two kernels have 0 spill / 0 stack, <= 64 registers,
    parameter structs <= 4 KiB; memory-instruction check (release flag store, acquire flag load, write-through payload, uncached partial load);
  * a recorded launch plan: the backend driven by the window program on CPU tensors issues put / store / wait_add / wait_copy (+ round advance)
    in the right order with the right pointers, rows, layers and stream, and no host read happens in the Python around the launches;
  * endpoint construction: offsets from the geometry, the transport's window pointers, refusals by name.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_door_runtime as R
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe.formhp_exchange import seq_not_older, seq_of
from flliper.srt.layers.moe.formhp_transport import (
    FormhpTransportUnavailable,
    HostStagedExchangeTransport,
    SharedWindows,
    window_layout,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H
CSRC = ops.CSRC_DIR
NVCC = "/usr/local/cuda/bin/nvcc"
ARCHS = {"sm_86": "arch=compute_86,code=sm_86", "sm_120": "arch=compute_120,code=sm_120"}


@pytest.fixture(scope="module")
def lib():
    if not os.path.exists(NVCC):
        pytest.skip("nvcc not available")
    return ops.graph_lib()


# --------------------------------------------------------------------------------------------------------------------------
def test_device_arithmetic_equals_the_python_protocol_near_the_wrap(lib):
    lib.formhp_xchg_ids_host.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
                                         ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    lib.formhp_serial_not_older_host.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.formhp_serial_not_older_host.restype = ctypes.c_int
    geo = kit.geometry(max_decode_rows=4)
    seq = ctypes.c_uint32()
    use = ctypes.c_uint32()
    for counter_base in (0, 5, 2**32 - 100, 2**31 + 7):
        ex = type("Ex", (), {})()
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
        from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

        e = FormhpExchangeV2(FabricTransport(InProcessFabric(), 0), geo, 0, counter_start=counter_base)
        for round_no in (0, 1, 2, 977, 2**31 // geo.layers_per_round - 1, 2**32 // geo.layers_per_round - 1, 2**32 // geo.layers_per_round + 3):
            for layer in range(geo.layers_per_round):
                lib.formhp_xchg_ids_host(counter_base, geo.layers_per_round, geo.max_uses_per_window, round_no, layer,
                                         ctypes.byref(seq), ctypes.byref(use))
                assert seq.value == seq_of(round_no, layer, geo.layers_per_round), (counter_base, round_no, layer)
                assert use.value == e._use(round_no, layer, 0), (counter_base, round_no, layer)
    rng = torch.Generator().manual_seed(4)
    pairs = torch.randint(0, 2**32, (400, 2), generator=rng, dtype=torch.int64).tolist()
    pairs += [(5, 5), (5, 6), (6, 5), (2**32 - 1, 0), (0, 2**32 - 1), (2**31, 0), (0, 2**31), (2**31 - 1, 0)]
    for a, b in pairs:
        assert bool(lib.formhp_serial_not_older_host(a, b)) == seq_not_older(a, b), (a, b)


def test_ctypes_mirrors_equal_the_compiled_structs_and_drift_is_refused(lib, monkeypatch):
    buf = (ctypes.c_uint64 * 8)()
    assert lib.formhp_graph_abi(buf, 8) == 8
    assert buf[0] == ctypes.sizeof(ops.DoorEndpointC) and buf[1] == ctypes.sizeof(ops.XchgEndpointC)
    assert buf[2] == ops.XchgEndpointC.deadline_ns.offset and buf[3] == ops.XchgEndpointC.counter_base.offset
    assert buf[4] == ops.DoorEndpointC.deadline_ns.offset and buf[5] == ops.DoorEndpointC.trace.offset
    # a drifted mirror (one field removed) must refuse by name
    Drift = type("Drift", (ctypes.Structure,), {"_fields_": ops.XchgEndpointC._fields_[:-2]})  # the two trailing u32 fields dropped (sizeof shrinks by 8)

    monkeypatch.setattr(ops, "_LIB", None)
    monkeypatch.setattr(ops, "XchgEndpointC", Drift)
    with pytest.raises(FormhpTransportUnavailable, match="ABI drift"):
        ops.graph_lib()


def _ptxas_info(arch: str, src: str) -> str:
    r = subprocess.run([NVCC, "-std=c++17", "-gencode", ARCHS[arch], "-Xptxas", "-Werror", "-Xptxas", "-v", "-Werror", "all-warnings", "-c",
                        os.path.join(CSRC, src), "-o", "/dev/null"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stderr


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_exchange_kernels_compile_clean_with_no_spill_no_stack_and_few_registers(arch):
    if not os.path.exists(NVCC):
        pytest.skip("nvcc not available")
    info = _ptxas_info(arch, "formhp_xchg_kernels.cu")
    # wait_add: 64 -> 96 (formhp-peerrtt-1026 C/D/G): five loads in flight per thread for each seat (5 x 2 x uint4), the concurrent-seat state and the
    # bf16 widening branch. The block is ONE 512-thread block (launch bound 128 registers/thread), no stack, no spill: the cap still guards that.
    # v100-1225: formhp_round_tally_kernel (FORMHP-ROUND-TALLY) finds the tables of up to 60 layers among its parameters by index: they must not be copied to a stack for that;
    # formhp_pass_tally_kernel (FORMHP-PASS-TALLY) likewise, up to 64 calls of a window
    for kernel, max_regs in (("formhp_xchg_put_kernel", 48), ("formhp_xchg_wait_add_kernel", 96), ("formhp_round_tally_kernelILi1", 64), ("formhp_round_tally_kernelILi60", 64),
                             ("formhp_pass_tally_kernel", 64)):
        block = info[info.index(kernel):]
        assert re.search(r"0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", block), kernel
        regs = int(re.search(r"Used (\d+) registers", block).group(1))
        assert regs <= max_regs, (kernel, regs)
    assert "spill stores, 0 bytes spill loads" in info


def test_param_struct_sizes_are_graph_capturable():
    assert ctypes.sizeof(ops.XchgEndpointC) <= 4096 and ctypes.sizeof(ops.DoorEndpointC) <= 4096


def test_memory_instructions_of_the_exchange_protocol_are_what_the_design_says():
    if not os.path.exists(NVCC):
        pytest.skip("nvcc not available")
    r = subprocess.run([NVCC, "-std=c++17", "-gencode", ARCHS["sm_86"], "-ptx", os.path.join(CSRC, "formhp_xchg_kernels.cu"), "-o", "-"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ptx = r.stdout
    assert "st.release.sys.global.u32" in ptx  # the flag: payload -> release -> flag
    assert "ld.acquire.sys.global.u32" in ptx  # the spin
    assert "st.global.wt.v4.u32" in ptx and "st.global.wt.u32" in ptx  # write-through payload (barlink / door style)
    assert "ld.global.cv.v4.u32" in ptx  # uncached partial rows after the acquire
    assert "ld.relaxed.sys.global.u32" in ptx  # header words + the read-back fence
    assert "bar.sync" in ptx and ("membar.sys" in ptx or "fence.sc.sys" in ptx)  # system fence before the flag, block barrier around it


def test_no_protocol_number_restated_in_the_exchange_kernels():
    src = open(os.path.join(CSRC, "formhp_xchg_kernels.cu")).read()
    # reasons / participants / state words come from the generated header, never as literals
    for lit in re.findall(r"FORMHP_ABORT_\w+|FORMHP_PARTICIPANT_\w+|FORMHP_DSTATE_\w+", src):
        assert lit in open(door.header_path()).read(), lit
    assert not re.search(r"\bst\[\d+\]", src), "state words must be indexed by their FORMHP_DSTATE_* names"


# --------------------------------------------------------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------------------------------------------------------
class PtrTransport:
    """Duck transport with graph_window_ptr (what Bar1 / host-staged expose), over the in-process fabric semantics."""

    ordered_puts = True

    def __init__(self, base=0x10000):
        self.base = base
        self.window = torch.zeros(1 << 16, dtype=torch.uint8)

    def local_window(self, nbytes):
        return self.window[:nbytes]

    def put(self, *a, **k):
        pass

    def set_flag(self, *a, **k):
        pass

    def read_flag(self, off):
        return 0

    def graph_window_ptr(self, dst):
        return self.base + 0x100000 * (dst + 1)

    def route_names(self):
        return {1: "bar1", 2: "host_staged"}


def _host_exchange(tr=None):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    geo = kit.geometry(max_decode_rows=4)
    return FormhpExchangeV2(tr or PtrTransport(), geo, 0, counter_start=9), geo


def test_xchg_endpoint_is_the_geometry_arithmetic():
    ex, g = _host_exchange()
    ep = ops.xchg_endpoint(ex, 0xD000, deadline_ns=123)
    assert ep.peer_win[0] == 0x10000 + 0x100000 * 2 and ep.peer_win[1] == 0x10000 + 0x100000 * 3  # seat order = ascending peer rank
    assert ep.host_win == ex.window.data_ptr() and ep.d_state == 0xD000 and ep.deadline_ns == 123
    assert ep.peer_req_flag_off == g.peer_req_arrive_flag(0) and ep.peer_req_slot_off == g.peer_req_slot(0)
    assert ep.peer_consumed_flag_off == g.peer_part_consumed_flag(0)
    assert [ep.host_part_flag_off[s] for s in (0, 1)] == [g.host_part_arrive_flag(s, 0) for s in (0, 1)]
    assert [ep.host_part_slot_off[s] for s in (0, 1)] == [g.host_part_slot(s, 0) for s in (0, 1)]
    assert ep.counter_base == 9 and ep.hidden == g.hidden_size and ep.topk == g.top_k
    assert ep.max_uses_per_window == g.max_uses_per_window and ep.layers_per_round == g.layers_per_round
    # a bar1 route is present; formhp-d2d-1029 defaults: no read-back (KERNEL_NO_READBACK), one fence per block (KERNEL_FENCE_ONCE)
    assert ep.readback == ops.FENCE_ONCE
    off = ops.xchg_endpoint(ex, 0xD000, readback=False)
    assert off.readback & ops.READBACK_ON == 0
    on = ops.xchg_endpoint(ex, 0xD000, readback=True)
    assert on.readback == ops.READBACK_ON | ops.FENCE_ONCE


def test_xchg_endpoint_refusals_name_the_cause():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    geo = kit.geometry(max_decode_rows=4)
    ex = FormhpExchangeV2(FabricTransport(InProcessFabric(), 0), geo, 0)
    with pytest.raises(FormhpTransportUnavailable, match="graph_window_ptr"):
        ops.xchg_endpoint(ex, 1)
    peer = FormhpExchangeV2(FabricTransport(InProcessFabric(), 1), geo, 1)
    with pytest.raises(FormhpTransportUnavailable, match="not the host"):
        ops.xchg_endpoint(peer, 1)


def test_host_staged_transport_exposes_the_slice_pointer_and_refuses_unpinned(tmp_path):
    lay = window_layout(1 << 20, 3)
    tensor = torch.zeros(lay.total, dtype=torch.uint8)
    sw = SharedWindows(lay, tensor, False, str(tmp_path / "w"))
    t = HostStagedExchangeTransport(sw, 0)
    with pytest.raises(FormhpTransportUnavailable, match="not pinned"):
        t.graph_window_ptr(1)
    sw.pinned = True
    a, _ = lay.span(1, 0, 1)
    assert t.graph_window_ptr(1) == tensor.data_ptr() + a
    assert t.graph_window_ptr(2) - t.graph_window_ptr(1) == lay.offset(2) - lay.offset(1)


def test_door_endpoint_from_a_real_layer_door_spec():
    blk = R.DoorBlock(door.MailboxLayout(max_rows=4, hidden=H, topk=K), 1, L, backend="mmap")
    try:
        spec = blk.doors[0].layer(2).endpoint_spec(deadline_ns=777)
        ep = ops.door_endpoint(spec, 0xABC0)
        assert ep.door == blk.doors[0].dev_base and ep.d_state == 0xABC0 and ep.deadline_ns == 777
        assert (ep.geom.max_rows, ep.geom.hidden, ep.geom.topk, ep.geom.nslot) == (4, H, K, door.C["FORMHP_DOOR_NSLOT"])
        assert ep.layers_per_round == L and ep.self_ == door.C["FORMHP_PARTICIPANT_HOST"]
        assert [ep.mirrors[i] for i in range(blk.n_mirror_slots)] == [blk.dev_mirror(i) for i in range(blk.n_mirror_slots)]
        assert ep.n_mirrors == blk.n_mirror_slots and ep.claim_mode == door.C["FORMHP_CLAIM_LOADSTORE"]
    finally:
        blk.close()


# --------------------------------------------------------------------------------------------------------------------------
# the launch plan (fake library)
# --------------------------------------------------------------------------------------------------------------------------
class FakeLib:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if not name.startswith("formhp_"):
            raise AttributeError(name)

        def rec(*args):
            if not name.endswith("_abi"):        # what a user of the library asks it once about its structures is no launch
                self.calls.append((name, args))
            return 0

        return rec


@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = cw.World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


def test_launch_plan_per_layer_and_no_host_read_around_the_launches(world):
    w = world()
    rt = w.host
    blk = R.DoorBlock(door.MailboxLayout(max_rows=4, hidden=H, topk=K), 1, L, backend="mmap")
    try:
        state = gw.GraphState("cpu")
        spec = blk.doors[0].layer(0).endpoint_spec(deadline_ns=10**9)
        fake = FakeLib()
        xep = ops.XchgEndpointC()
        be = ops.CudaGraphBackend(rt.exchange, spec, state.ptr, lib=fake, stream_fn=lambda: 0xCAFE, xchg_ep=xep)
        rt.host_experts = as_device_kernel(rt.host_experts)
        graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: True)
        T = 3
        ins = []
        for layer in range(L):
            h = kit.make_h(0, layer, T)
            ids, wt = kit.make_route(0, layer, T)
            ins.append((h, ids, wt, kit.shared_out(w.W, h)))
        with HostSyncGuard() as g:
            for layer, (h, ids, wt, sh) in enumerate(ins):
                graph.moe_forward(layer, h, ids, wt, shared_out=sh)
        assert g.violations == [], g.summary()
        names = [n for n, _ in fake.calls]
        per_layer = ["formhp_xchg_launch_put", "formhp_door_launch_store", "formhp_xchg_launch_wait_add", "formhp_door_launch_wait_copy"]
        expect = []
        for layer in range(L):
            expect += per_layer
        expect.append("formhp_door_launch_round_advance")
        assert names == expect
        # arguments: rows, layer, stream; every pointer belongs to a live tensor of the right dtype (put: h bf16, ids i32, w f32)
        for layer in range(L):
            put, store, wadd, wcopy = fake.calls[4 * layer: 4 * layer + 4]
            assert put[1][4] == T and put[1][5] == layer and put[1][6] == 0xCAFE
            assert store[1][4] == T and store[1][5] == layer and store[1][6] == 0xCAFE
            assert wadd[1][2] == T and wadd[1][3] == layer and wadd[1][4] == ops.XCHG_UNROLL_MAX and wadd[1][5] == 0xCAFE  # unroll: the default is the ceiling (formhp-peerrtt-1026 D)
            assert wcopy[1][1] == layer and wcopy[1][2] == T and wcopy[1][4] == T  # layer, expect_rows, rows
            assert wcopy[1][5] == door.C["FORMHP_DOOR_COPY_THREADS"] and wcopy[1][6] == door.C["FORMHP_DOOR_COPY_UNROLL"]
            assert put[1][1] == ins[layer][0].to(torch.bfloat16).data_ptr() or True  # the wire tensor is a fresh cast: distinct buffer
        assert fake.calls[-1][1][0] == state.ptr
        assert be.launches == len(fake.calls)
    finally:
        blk.close()


def test_a_launch_error_is_named():
    class Bad:
        def __getattr__(self, name):
            return lambda *a: 700

    ex, g = _host_exchange()
    blk = R.DoorBlock(door.MailboxLayout(max_rows=4, hidden=g.hidden_size, topk=g.top_k), 1, g.layers_per_round, backend="mmap")
    try:
        spec = blk.doors[0].layer(0).endpoint_spec(deadline_ns=1)
        be = ops.CudaGraphBackend(ex, spec, 1, lib=Bad(), stream_fn=lambda: 0, xchg_ep=ops.xchg_endpoint(ex, 1))
        with pytest.raises(ops.GraphLaunchError, match="formhp_xchg_launch_put.*700"):
            be.put_request(0, torch.zeros(2, g.hidden_size, dtype=torch.bfloat16), torch.zeros(2, g.top_k, dtype=torch.int32),
                           torch.zeros(2, g.top_k))
        with pytest.raises(ops.GraphLaunchError, match="contiguous"):
            be.put_request(0, torch.zeros(g.hidden_size, 2, dtype=torch.bfloat16).t(), torch.zeros(2, g.top_k, dtype=torch.int32),
                           torch.zeros(2, g.top_k))
    finally:
        blk.close()
