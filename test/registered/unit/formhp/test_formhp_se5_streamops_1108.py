# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108 (S-E5 stage 2): the shared stream ops -- the STREAM waits for / writes a flag word, the issuing thread does not.

CPU build (formhp_pf_sim.cpp): the "stream" is the calling thread -- the same contract (seq_not_older == CU_STREAM_WAIT_VALUE_GEQ, the
budget, the status word on timeout, the release store). The CUDA build's kernels / driver calls are checked by source (warm table, warm
launch, GEQ / FLUSH constants); their run on a card is a boot / smoke measurement."""

import ctypes
import os
import random
import re
import threading
import time

import pytest
import torch

from flliper.srt.layers.moe import formhp_pfcpp as P
from flliper.srt.layers.moe.formhp_exchange import seq_not_older

CSRC = os.path.join(os.path.dirname(P.__file__), "formhp_csrc")


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    P.prepare(("cpu",), wait=True)
    if P.lib("cpu") is None:
        pytest.skip(f"cpu library unavailable: {P._FAILED.get('cpu')}")


def _word(v=0):
    t = torch.zeros(1, dtype=torch.int64)  # keep 8-byte alignment; the u32 is the low word (little endian)
    t.view(torch.int32)[0] = v if v < (1 << 31) else v - (1 << 32)
    return t


def _addr(t):
    return t.data_ptr()


def _u32(t):
    return int(t.view(torch.int32)[0].item()) & 0xFFFFFFFF


def test_cpu_library_carries_the_stream_ops():
    assert P.se5_available("cpu")
    L = P.lib("cpu")
    buf = (ctypes.c_uint64 * 5)()
    assert L.formhp_pf_se5_abi(buf, 5) == 5
    assert tuple(buf) == (P.SE5_ABI_VERSION, ctypes.sizeof(P.PfStreamOpC), P.PfStreamOpC.timeout_ns.offset,
                          P.PfStreamOpC.status.offset, 0)


@pytest.mark.parametrize("word,want", [(0, 0), (7, 3), (0, -1), (5, 0xFFFFFFF0), (0x80000000 - 1, 0)])
def test_wait_returns_when_the_word_is_not_older(word, want):
    w, st = _word(word), _word(0)
    got = P.stream_wait_u32(_addr(w), want, None, device=False, kind="cpu", timeout_s=2.0, status_addr=_addr(st))
    assert got == ("host", False)
    assert _u32(st) == 0  # success never touches status


@pytest.mark.parametrize("word,want", [(2, 3), (0xFFFFFFF0, 5), (0x80000000, 0)])
def test_older_word_times_out_and_sets_status(word, want):
    w, st = _word(word), _word(0)
    t0 = time.monotonic()
    got = P.stream_wait_u32(_addr(w), want, None, device=False, kind="cpu", timeout_s=0.05, status_addr=_addr(st))
    assert got == ("host", False)
    assert time.monotonic() - t0 >= 0.04
    assert _u32(st) == 1


def test_late_writer_on_another_thread_ends_the_wait():
    w, st = _word(10), _word(0)

    def writer():
        time.sleep(0.05)
        P.stream_write_u32(_addr(w), 11, None, device=False, kind="cpu")

    th = threading.Thread(target=writer)
    th.start()
    got = P.stream_wait_u32(_addr(w), 11, None, device=False, kind="cpu", timeout_s=5.0, status_addr=_addr(st))
    th.join(5.0)
    assert got == ("host", False) and _u32(st) == 0 and _u32(w) == 11


def test_write_is_a_store_of_the_reduced_value():
    w = _word(0)
    assert P.stream_write_u32(_addr(w), -1, None, device=False, kind="cpu") == "host"
    assert _u32(w) == 0xFFFFFFFF
    assert P.stream_write_u32(_addr(w), (1 << 32) + 9, None, device=False, kind="cpu") == "host"
    assert _u32(w) == 9


def test_device_word_on_the_cpu_build_is_refused_and_named():
    w = _word(0)
    n0 = P.stats["fallbacks"]
    assert P.stream_wait_u32(_addr(w), 0, None, device=True, kind="cpu", timeout_s=0.01) is None
    assert P.stream_write_u32(_addr(w), 1, None, device=True, kind="cpu") is None
    assert P.stats["fallbacks"] >= n0 + 2


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        P.stream_wait_u32(_addr(_word(0)), 0, None, device=False, kind="cpu", mode="spin")


def test_release_u32_writes_the_awaited_word_from_the_host():
    w = _word(3)
    P.release_u32(w.view(torch.int32)[:1], 0xFFFFFFFE)
    assert _u32(w) == 0xFFFFFFFE


def test_geq_is_seq_not_older_for_every_pair():
    """The CUDA paths compare (int32_t)(*addr - want) >= 0 (driver GEQ / spin kernel); Python's want may be unreduced (-1)."""
    rnd = random.Random(1108)
    edge = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF]
    pairs = [(a, b) for a in edge for b in edge + [-1, -2]] + [(rnd.getrandbits(32), rnd.getrandbits(32)) for _ in range(5000)]
    for a, b in pairs:
        d = (a - (b % (1 << 32))) % (1 << 32)
        geq = (d if d < (1 << 31) else d - (1 << 32)) >= 0
        assert geq == seq_not_older(a, b), (a, b)


def test_abi_drift_disables_only_the_stream_ops():
    class FakeFn:
        def __init__(self, ret):
            self.ret = ret
            self.argtypes = self.restype = None

        def __call__(self, buf, n):
            for i, v in enumerate(self.ret):
                buf[i] = v
            return 5

    class Fake:
        formhp_pf_se5_abi = FakeFn((P.SE5_ABI_VERSION, 999, 0, 0, 0))
        formhp_pf_stream_wait_u32 = object()
        formhp_pf_stream_write_u32 = object()

    saved = dict(P._SE5)
    try:
        n0 = P.stats["fallbacks"]
        P._bind_se5(Fake(), "fake")
        assert P._SE5["fake"] is False and P.stats["fallbacks"] == n0 + 1
        P._bind_se5(object(), "old")  # an older cached library without the symbols: off, not named as a failure
        assert P._SE5["old"] is False
    finally:
        P._SE5.clear()
        P._SE5.update(saved)


def _src(name):
    with open(os.path.join(CSRC, name)) as f:
        return f.read()


def test_cuda_source_warms_both_kernels_and_resolves_the_driver_ops_in_warm():
    cu = _src("formhp_pf.cu")
    table = cu[cu.index("const WarmKernel kWarmKernels[]"):]
    table = table[: table.index("};")]
    for k in ("fhpf_classify_kernel", "fhpf_stream_wait_kernel", "fhpf_stream_write_kernel"):
        assert k in table
    warm = cu[cu.index("int formhp_pf_warm("):]
    warm = warm[: warm.index("\n}\n")]
    assert "fhpf_stream_wait_kernel<<<" in warm and "fhpf_stream_write_kernel<<<" in warm
    assert "wait_fn()" in warm and "can_flush(dev)" in warm and "memop_fn()" in warm


def test_cuda_source_constants_match_cuda_h():
    cu = _src("formhp_pf.cu")
    assert re.search(r"kWaitGeq\s*=\s*0x0u", cu)
    assert re.search(r"kWaitFlush\s*=\s*1u\s*<<\s*30", cu)
    assert re.search(r"kAttrCanFlushRemoteWrites\s*=\s*98", cu)
    assert '"cuStreamWaitValue32_v2"' in cu
    kern = cu[cu.index("__global__ void fhpf_stream_wait_kernel"):]
    kern = kern[: kern.index("\n}\n")]
    assert "(int32_t) (v - want) >= 0" in kern and "fhpf_ld_acquire_sys(addr)" in kern and "status" in kern
    helper = cu[cu.index("uint32_t fhpf_ld_acquire_sys("):]
    assert "ld.acquire.sys.global.u32" in helper[: helper.index("\n}\n")]


def test_switch_off_makes_every_caller_keep_its_host_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_STREAM_OPS", "0")
    assert not P.se5_available("cpu")
    w = _word(0)
    assert P.stream_wait_u32(_addr(w), 0, None, device=False, kind="cpu") is None
    assert P.stream_write_u32(_addr(w), 1, None, device=False, kind="cpu") is None and _u32(w) == 0
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_STREAM_OPS", "1")
    assert P.se5_available("cpu")
