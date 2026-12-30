# SPDX-License-Identifier: Apache-2.0
"""formhp-va208-1026: the 3080s' 208 'resource already mapped' (formb64/65/67/68, push path only).

Pinned here (CPU only):

* the BAR1 slice is mapped at a 2 MiB boundary inside a private PROT_NONE reservation with guard blocks
  (``barlink_iomap.map_io_guarded``) -- no other host / driver mapping can share a 2 MiB block with the IoMemory
  registration -- and ``_bind_region`` uses it instead of a bare ``mmap.mmap`` at a kernel-chosen 4 KiB address;
* teardown: ``cudaHostUnregister`` checked, the host mapping closed ONLY after it succeeded;
* every tolerated CUDA runtime error on these paths is NAMED (``CUDA-ERR-TOLERATED``) and CLEARED from the last-error
  slot (``utils.cuda_tolerated``), so no later torch launch check inherits it.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import pathlib
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

from flliper.srt.distributed.device_communicators import barlink_bar1 as b1
from flliper.srt.distributed.device_communicators import barlink_iomap as iom
from flliper.srt.utils import cuda_tolerated as ct
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(b1.__file__).resolve().parents[2]
MiB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------------------------------------------------
class FakeRt:
    """A libcudart with a per-thread last-error slot: a failing call sets it, cudaGetLastError reads AND resets it."""

    def __init__(self, unregister_rc=0, register_rc=0):
        self.slot = 0
        self.unregister_rc = unregister_rc
        self.register_rc = register_rc
        self.calls = []

    def _ret(self, rc):
        if rc:
            self.slot = rc
        return rc

    def cudaHostUnregister(self, ptr):
        self.calls.append(("unregister", int(ptr.value if hasattr(ptr, "value") else ptr)))
        return self._ret(self.unregister_rc)

    def cudaHostRegister(self, *a):
        self.calls.append(("register",))
        return self._ret(self.register_rc)

    def cudaGetLastError(self):
        rc, self.slot = self.slot, 0
        return rc


def _maps_in(lo, hi):
    out = []
    with open("/proc/self/maps") as f:
        for line in f:
            a, b = (int(x, 16) for x in line.split()[0].split("-"))
            if a < hi and lo < b:
                out.append((a, b, line.split()[1]))
    return out


def _memfd(nbytes):
    fd = os.memfd_create("va208-test")
    os.ftruncate(fd, nbytes)
    return fd


# ---------------------------------------------------------------------------------------------------------------------
# the guarded, aligned mapping
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="this python build has no os.memfd_create (the build machine test box) -- the test runs on the rig host")
def test_the_slice_starts_on_a_2mib_boundary_inside_its_own_guarded_reservation():
    page = mmap.PAGESIZE
    fd = _memfd(8 * MiB)
    try:
        os.pwrite(fd, b"BAR1" * 1024, 3 * page)
        length = int(1.5 * MiB) + 123                       # not a page multiple, like m_length = length + lead_in
        m = iom.map_io_guarded(fd, length, 3 * page)
    finally:
        os.close(fd)                                        # the mapping keeps the file, as with resource1_wc
    try:
        assert m.address % iom.IO_VA_ALIGN == 0
        assert m.base + iom.IO_VA_GUARD <= m.address
        body_end = m.address + -(-length // iom.IO_VA_ALIGN) * iom.IO_VA_ALIGN
        assert body_end + iom.IO_VA_GUARD <= m.base + m.span
        assert ctypes.string_at(m.address, 8) == b"BAR1BAR1"           # the file's bytes at the offset
        ctypes.memmove(m.address + 16, b"push", 4)                     # MAP_SHARED: writes reach the backing
        maps = _maps_in(m.base, m.base + m.span)
        # the WHOLE reservation is ours: the slice rw, everything else PROT_NONE -- no foreign mapping in any 2 MiB block
        assert maps and maps[0][0] <= m.base and maps[-1][1] >= m.base + m.span   # (a PROT_NONE neighbour may merge)
        assert all(p.startswith("rw") for a, b, p in maps if a < m.address + length and m.address < b)
        assert all(p.startswith("---") for a, b, p in maps if b <= m.address or a >= m.address + -(-length // page) * page)
        assert "align=2MiB" in m.describe() and f"{m.address:#x}" in m.describe()
    finally:
        m.close()
    assert _maps_in(m.base, m.base + m.span) == []                     # close returns the whole reservation
    m.close()                                                          # idempotent


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="this python build has no os.memfd_create (the build machine test box) -- the test runs on the rig host")
def test_a_bad_offset_or_a_failed_map_leaves_no_reservation_behind():
    fd = _memfd(4 * MiB)
    try:
        with pytest.raises(ValueError):
            iom.map_io_guarded(fd, MiB, 123)
        with pytest.raises(OSError):
            iom.map_io_guarded(-1, MiB, 0)                 # EBADF on the MAP_FIXED step: the reservation is released
    finally:
        os.close(fd)


def test_bind_region_maps_through_the_guard_and_registers_at_its_address():
    src = (SRT / "distributed" / "device_communicators" / "barlink_bar1.py").read_text()
    body = src[src.index("    def _bind_region(self"):]
    body = body[: body.index("\n    def ", 10)]
    assert "map_io_guarded(res_fd, m_length, m_offset)" in body
    assert "mmap.mmap(res_fd" not in body
    assert "host = int(mapped.address) + lead_in" in body
    assert "self._cuda.register_io(host - lead_in, m_length)" in body


# ---------------------------------------------------------------------------------------------------------------------
# teardown: unregister checked, the host mapping closed only after it
# ---------------------------------------------------------------------------------------------------------------------
class _Map:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _M:
    def __init__(self):
        self.reg_address = 0x7A0520000000
        self.mmap_obj = _Map()
        self.holder_handle = 3


def _cuda_with(rt):
    c = object.__new__(b1._Cuda)
    c.rt = rt
    return c


def test_a_failed_unregister_keeps_the_mapping_names_the_error_and_clears_the_slot(caplog, monkeypatch):
    rt = FakeRt(unregister_rc=713)
    monkeypatch.setattr(ct, "loaded_runtimes", lambda: [])
    m = _M()
    with caplog.at_level(logging.WARNING):
        assert iom.release_mapping(_cuda_with(rt), m) is False
    assert m.mmap_obj.closed is False                       # never a GPU mapping over freed host VA
    assert rt.slot == 0                                     # nothing left for torch's next launch check
    assert re.search(r"CUDA-ERR-TOLERATED cudaHostUnregister\(0x7a0520000000\) -> 713 \(cudaErrorHostMemoryNotRegistered\)",
                     caplog.text)


def test_a_clean_unregister_comes_first_then_the_close(monkeypatch):
    rt = FakeRt()
    m = _M()
    order = []
    m.mmap_obj.close = lambda: order.append(("close", rt.calls[:]))
    assert iom.release_mapping(_cuda_with(rt), m) is True
    assert order == [("close", [("unregister", 0x7A0520000000)])]


def test_resolve_region_and_the_transport_close_go_through_release_mapping(monkeypatch):
    seen = []
    monkeypatch.setattr(iom, "release_mapping", lambda cuda, a: seen.append(a) or True)
    holder = type("H", (), {"release": lambda self, h: seen.append(("rel", h))})()
    fake = type("S", (), {"_cuda": object(), "_holder": holder})()
    m = _M()
    b1.BarlinkBar1Transport._resolve_region(fake, m)
    assert seen == [m, ("rel", 3)]
    src = (SRT / "distributed" / "device_communicators" / "barlink_bar1.py").read_text()
    assert src.count("release_mapping(self._cuda, a)") == 2
    assert "self.rt.cudaHostUnregister(ctypes.c_void_p(address))\n        except Exception:\n            pass" not in src


def test_cuda_r_clears_the_slot_of_its_runtime_before_raising(monkeypatch):
    rt = FakeRt()
    rt.register_rc = 800
    c = _cuda_with(rt)
    with pytest.raises(b1.Bar1Unavailable) as ei:
        c._r("cudaHostRegister", 1, 2, 3)
    assert rt.slot == 0
    assert "cudaHostRegister -> cudaError 800" in str(ei.value) and "cudaErrorNotPermitted" in str(ei.value)


def test_cuda_unregister_reports_the_outcome(monkeypatch):
    monkeypatch.setattr(ct, "loaded_runtimes", lambda: [])
    assert _cuda_with(FakeRt()).unregister(0x1000) is True
    assert _cuda_with(FakeRt(unregister_rc=1)).unregister(0x1000) is False


# ---------------------------------------------------------------------------------------------------------------------
# tolerated runtime errors: named + cleared
# ---------------------------------------------------------------------------------------------------------------------
def test_tolerate_names_clears_every_runtime_and_reports_other_pending_codes(caplog):
    a, b = FakeRt(), FakeRt()
    a.slot, b.slot = 712, 208                              # 208 left by someone else in another instance
    with caplog.at_level(logging.WARNING):
        text = ct.tolerate("cudaHostRegister(x)", 712, rts=[a, b], consequence="kept as pinned")
    assert a.slot == 0 and b.slot == 0
    assert text.startswith("CUDA-ERR-TOLERATED cudaHostRegister(x) -> 712 (cudaErrorHostMemoryAlreadyRegistered)")
    assert "also pending and cleared: 208 (cudaErrorAlreadyMapped)" in text and text in caplog.text
    assert ct.tolerate("ok", 0, rts=[a]) == ""


def test_loaded_runtimes_reads_the_process_maps_without_loading_anything():
    rts = ct.loaded_runtimes()
    with open("/proc/self/maps") as f:
        assert bool(rts) == ("libcudart" in f.read())


def test_register_host_range_names_a_failure_and_drains(caplog):
    from flliper.srt.layers.moe import formhp_transport as ft

    rt = FakeRt()
    rt.register_rc = 1
    drained = []
    with caplog.at_level(logging.WARNING):
        assert ft.register_host_range(0xABC000, 4096, cudart=rt, drain=lambda: drained.append(1)) is False
    assert drained and "CUDA-ERR-TOLERATED cudaHostRegister(0xabc000, 4096 B) -> 1" in caplog.text


def test_unregister_host_range_names_a_failure_and_drains(caplog, monkeypatch):
    from flliper.srt.layers.moe import formhp_transport as ft

    drained = []
    monkeypatch.setattr(ft, "_drain_cuda_last_error", lambda: drained.append(1))
    monkeypatch.setitem(ft._REGISTERED, 0xDEF000, 4096)
    with caplog.at_level(logging.WARNING):
        ft.unregister_host_range(0xDEF000, cudart=FakeRt(unregister_rc=713))
    assert drained and "CUDA-ERR-TOLERATED cudaHostUnregister(0xdef000) -> 713" in caplog.text


def test_the_cold_arena_pin_names_and_clears_a_failed_register(monkeypatch, caplog):
    from flliper.srt.layers.moe import formhp_cold_stream as cs

    rt = FakeRt()
    rt.register_rc = 1
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    seen = []
    monkeypatch.setattr(ct, "tolerate", lambda what, rc, **k: seen.append((what, ct.code_of(rc))) or "")
    mm = mmap.mmap(-1, 4096)

    class E:
        _arena = mm

    rep = cs.pin_cold_arenas({0: [E()]})
    assert rep.failed == 1 and seen and seen[0][1] == 1 and seen[0][0].startswith("cudaHostRegister(cold arena")
    mm.close()


@pytest.mark.parametrize("rel,needle", [
    ("mem_cache/pool_host/arena_pool.py", 'tolerate(f"cudaHostRegister(arena {off}+{n})"'),
    ("mem_cache/pool_host/arena_pool.py", 'tolerate(f"cudaHostRegister(slots {a}..{b})"'),
    ("mem_cache/pool_host/arena_mamba_pool.py", 'tolerate(f"cudaHostRegister(mamba arena {off}+{n})"'),
    ("pdflip/ple_state.py", 'tolerate(f"PDFLIP-PLE-SIDE cudaHostRegister({path})"'),
    ("models/qwen4_exp_ple_prefetch.py", 'tolerate(f"PLE-PREFETCH cudaHostRegister(slot {k}, {nbytes} B)"'),
    ("models/qwen4_exp_ple_prefetch.py", 'tolerate("PLE-PREFETCH cudaHostUnregister(slot)"'),
    ("models/qwen4_exp_ple_decode_pread.py", 'tolerate(f"PLE-DECODE-PREAD cudaHostRegister(stage, {self._nbytes} B)"'),
    ("models/qwen4_exp_ple_decode_pread.py", 'tolerate("PLE-DECODE-PREAD cudaHostUnregister(stage)"'),
    ("layers/moe/expert_offload.py", 'tolerate(f"cudaHostUnregister(pinned exact {ptr:#x}, {nbytes} B)"'),
    ("layers/moe/shared_pinned.py", 'tolerate(f"cudaHostUnregister(store {p:#x})"'),
    ("mem_cache/pool_host/common.py", "clear_last_error()"),
    ("layers/moe/cold_tier_shm.py", "clear_last_error()"),
    ("distributed/device_communicators/barlink_shm.py", "clear_last_error([lib])"),
    ("distributed/device_communicators/barlink_host.py", "tolerate(f\"barlink host transport: cudaHostUnregister({ptr:#x})\""),
])
def test_every_tolerated_register_site_names_and_clears(rel, needle):
    assert needle in (SRT / rel).read_text()


def test_the_712_accepting_pools_clear_what_they_accept(monkeypatch):
    """The 712 the arena pools accept ('already registered') must not stay in the slot: it is exactly the code the
    26.10. smoke saw torch.zeros die with."""
    rt = FakeRt()
    rt.slot = 712
    ct.tolerate("cudaHostRegister(arena 0+4096)", 712, rts=[rt], consequence="already registered, kept as pinned")
    assert rt.slot == 0


def test_va_probe_reports_the_guard(monkeypatch):
    """The FORMHP-PUSH-VA line carries the evidence: io start 2 MiB aligned + the guarded reservation of each slice."""
    import test_formhp_push_1026 as push  # the fake VA driver of formb67

    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    base = push.BASE
    io = push.IoMapping(base, 64 << 20, lead=0)
    io.mmap_obj = iom.GuardedIoMap(base - iom.IO_VA_GUARD, (64 << 20) + 3 * iom.IO_VA_GUARD, base, 64 << 20)
    io.mmap_obj.closed = True                               # nothing real behind it: close must not munmap
    drv = push.FakeVaDriver(base + (1 << 30), [(base, 64 << 20)], knows_io=True)
    err, info = ur.va_probe(push.va_region(drv, {0: io}), torch_probe=False)
    assert err == "" and "io_align2MiB=yes" in info and "align=2MiB guard=2MiB" in info


# ---------------------------------------------------------------------------------------------------------------------
# formhp-int-1027 FORMHP-208-PROBE: the first step whose FRESH driver operation answers 208 is named
# ---------------------------------------------------------------------------------------------------------------------
class _ProbeRt:
    def __init__(self, bad_after):
        self.calls, self.bad_after, self.freed, self.slot = 0, bad_after, 0, 0

    def cudaMalloc(self, pp, size):
        self.calls += 1
        if self.calls > self.bad_after:
            self.slot = 208
            return 208
        pp._obj.value = 0x10000 * self.calls
        return 0

    def cudaFree(self, p):
        self.freed += 1
        return 0

    def cudaGetLastError(self):
        rc, self.slot = self.slot, 0
        return rc


class _ProbeDrv:
    def __init__(self):
        self.synced = 0

    def cuMemAlloc_v2(self, pd, size):
        pd._obj.value = 0x900000
        return 0

    def cuMemFree_v2(self, d):
        return 0

    def cuCtxSynchronize(self):
        self.synced += 1
        return 0


def _probe_env(monkeypatch, rt, drv):
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(ur, "loaded_cudarts", lambda: [rt])
    monkeypatch.setattr(ur, "_libcuda", lambda: drv)
    monkeypatch.setattr(ct, "loaded_runtimes", lambda: [rt])
    launched = []
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: launched.append(k.get("dtype")))
    monkeypatch.setitem(ur._probe_state, "first", "")
    monkeypatch.setitem(ur._probe_state, "last_clean", "")
    return ur, launched


def test_probe_names_the_first_step_with_a_208_and_the_last_clean_one(monkeypatch, caplog):
    rt, drv = _ProbeRt(bad_after=2), _ProbeDrv()     # step A: 2 clean mallocs; step B: the next malloc answers 208
    ur, launched = _probe_env(monkeypatch, rt, drv)
    dev = torch.device("cuda", 0)
    with caplog.at_level(logging.INFO):
        assert ur.probe208("A: after select_exchange_link", dev) == ""
        hit = ur.probe208("B: after open_cold_share", dev)
        assert ur.probe208("C: later", dev)              # still failing: FIRST is not repeated
    assert hit.startswith("cudaMalloc(")
    first = [r.getMessage() for r in caplog.records if "FORMHP-208-FIRST" in r.getMessage()]
    assert len(first) == 1 and "step='B: after open_cold_share'" in first[0]
    assert "previous_clean_step='A: after select_exchange_link'" in first[0]
    probes = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-208-PROBE")]
    assert len(probes) == 3 and "cudaMalloc2M=0@" in probes[0] and "-> 208 at cudaMalloc" in probes[1]
    assert rt.slot == 0                                  # the 208 is cleared, never inherited
    assert len(set(launched)) == 3 and drv.synced == 3   # a NEW fill kernel per step, a context sync per step


def test_probe_after_the_prearm_never_synchronizes(monkeypatch):
    rt, drv = _ProbeRt(bad_after=99), _ProbeDrv()
    ur, launched = _probe_env(monkeypatch, rt, drv)
    assert ur.probe208("peer graph: after the prearm self-test", torch.device("cuda", 0), sync=False) == ""
    assert rt.calls == 0 and rt.freed == 0 and drv.synced == 0 and launched     # no cudaFree / cuMemFree / sync


def test_probe_is_off_by_switch_and_on_cpu(monkeypatch):
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    assert ur.probe208("x", torch.device("cpu")) == ""
    monkeypatch.setenv(ur.PROBE_ENV, "0")
    assert not ur.probe208_enabled()


def test_the_probe_sits_at_every_push_step_and_register_slot_names_its_half():
    from flliper.srt.distributed.device_communicators import barlink_user_region as ur

    src = pathlib.Path(ur.__file__).read_text()
    for step in ("after alloc + dma-buf export", "after the bind (dma-buf attach", "after the views + prefault",
                 "after the byte-check write", "after the byte-check read"):
        assert step in src
    assert "probe208(step, device)" in src                   # every named checkpoint
    pg = (SRT / "formhp_peer_graph.py").read_text()
    assert pg.count("probe208(") == 3 and "sync=False" in pg
    reg = (SRT / "model_executor" / "cuda_graph_buffer_registry.py").read_text()
    assert 'phase = "fill launch (zero_)"' in reg and "FORMHP-208-FIRST at=register_slot" in reg
