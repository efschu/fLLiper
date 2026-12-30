# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111: the pass-pool allocator singleton (python/flliper/srt/formhp_room_alias.py), on the pure host.

The .so is built from formhp_peer_rows.ALLOC_SRC with gcc under its OWN name (room_alias/, fhra_<hash>.so) so its C statics stay separate from the
peer instance of the same source. Everything here runs without CUDA: fake VA = a ctypes buffer, the C entry points are called through ctypes
directly, torch is a stub in sys.modules.

Pinned:
  (1) register + first-fit ORDER over fhpr_malloc (aligned base, blocks pack after each other), free + reuse of the freed slot, a request bigger
      than every range gets NULL; total/live/free/blocks stay consistent;
  (2) set_ranges with a live block -> EBUSY (16) and the OLD table unchanged; after the free -> 0 and the NEW sum;
  (3) add works WHILE a block lives, and fuses only WITHIN its new list;
  (4) neighbour fusion: two adjoining 4-MiB ranges carry one 6-MiB block (fused to one range), two ranges with a gap do not;
  (5) exactly 4000 ranges register (> MAX_RANGES -> -2 registers NOTHING, old table stays; add's pre-count refuses too);
  (6) get(): None when FLLIPER_FORMHP_ROOM_ALIAS=0; singleton identity; module-level counters 0 without ranges, real with ranges; reset_for_tests;
  (7) spill through the fhpr_set_cuda seam: a fake cudaMalloc (ctypes callback) backs a block that fits no range, counted in spill_bytes, freed
      through the fake cudaFree;
  (8) allocator()/make_pool() against a fake torch: CUDAPluggableAllocator(path, "fhpr_malloc_spill", "fhpr_free"), built once, MemPool over
      alloc.allocator(); a failing ctor -> None, named once, never raises.
"""
from __future__ import annotations

import ctypes
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

from flliper.srt import formhp_room_alias as ra  # noqa: E402

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _first_fit(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS_TOPDOWN", "0")   # formhp-alias-busy-1112: this file pins the FIRST-FIT-from-the-bottom placement (the bisect form); the top-down default is in test_formhp_alias_busy_1112


def _alias(tmp_path):
    """Build the .so into tmp_path (its own cache dir -> its own C statics per test) and wrap it in a RoomAlias."""
    path, how = ra.build_allocator(str(tmp_path))
    assert path is not None, how
    return ra.RoomAlias(path)


def _buf(nbytes):
    b = ctypes.create_string_buffer(nbytes)
    base = ctypes.cast(b, ctypes.c_void_p).value
    return b, (base + 511) & ~511  # the C up() aligns every range start to 512


def test_first_fit_order_free_reuse_and_counters(tmp_path):
    buf, a0 = _buf(12 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 8 * MIB)]) == 0
    assert a.total_bytes() == 8 * MIB
    p1 = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert p1 == a0
    p2 = a.lib.fhpr_malloc(2 * MIB, 0, None)
    assert p2 == a0 + 1 * MIB  # first fit packs behind the live block
    assert a.live_blocks() == 2
    assert a.live_bytes() == 3 * MIB
    assert a.free_bytes() == a.total_bytes() - a.live_bytes() == 5 * MIB
    a.lib.fhpr_free(p2, 2 * MIB, 0, None)
    assert a.live_blocks() == 1 and a.live_bytes() == 1 * MIB and a.free_bytes() == 7 * MIB
    p3 = a.lib.fhpr_malloc(2 * MIB, 0, None)
    assert p3 == p2  # the freed slot is reused by the next first fit
    assert a.lib.fhpr_malloc(9 * MIB, 0, None) in (None, 0)  # bigger than every range -> NULL, no half block
    assert buf  # the backing buffer stays alive across the asserts


def test_set_ranges_busy_then_refresh(tmp_path):
    buf, a0 = _buf(8 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 4 * MIB)]) == 0
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)
    assert a.set_ranges([(a0, 2 * MIB)]) == ra.EBUSY == 16
    assert a.total_bytes() == 4 * MIB  # old table unchanged
    a.lib.fhpr_free(p, 1 * MIB, 0, None)
    assert a.set_ranges([(a0, 2 * MIB)]) == 0
    assert a.total_bytes() == 2 * MIB  # the new sum
    assert a.lib.fhpr_malloc(2 * MIB, 0, None) == a0
    assert buf


def test_add_with_live_blocks_fuses_inside_new_list_only(tmp_path):
    buf, a0 = _buf(16 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 4 * MIB)]) == 0
    assert a.lib.fhpr_malloc(2 * MIB, 0, None) == a0  # a live block: add must still work; leaves 2 MiB in the first range
    assert a.add([(a0 + 6 * MIB, 2 * MIB), (a0 + 8 * MIB, 2 * MIB)]) == 0
    # fused WITHIN the new list into one 4-MiB entry (the 2-MiB gap at a0+8M-2M... stays: b1+n1 = a0+8M == b2)
    assert a.total_bytes() == 4 * MIB + 4 * MIB
    assert a._nr == 2
    assert a.lib.fhpr_malloc(3 * MIB, 0, None) == a0 + 6 * MIB  # the fused entry carries a 3-MiB block
    assert buf


def test_adjacent_ranges_fuse_gap_does_not(tmp_path):
    buf, a0 = _buf(16 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 4 * MIB), (a0 + 6 * MIB, 4 * MIB)]) == 0
    assert a.lib.fhpr_malloc(6 * MIB, 0, None) in (None, 0)  # two separate 4-MiB ranges carry no 6-MiB block
    assert a.set_ranges([(a0, 4 * MIB), (a0 + 4 * MIB, 4 * MIB)]) == 0
    assert a._nr == 1  # fused into ONE 8-MiB range
    assert a.lib.fhpr_malloc(6 * MIB, 0, None) == a0
    assert buf


def test_range_limit_4000(tmp_path):
    a = _alias(tmp_path)
    base, stride = 0x2000_0000, 2 * MIB  # pure arithmetic here: no buffer must back these VAs
    lst = [(base + i * stride, MIB) for i in range(4000)]
    assert a.set_ranges(lst) == 0  # exactly 4000 fused entries: ok
    assert a.total_bytes() == 4000 * MIB
    assert a.set_ranges(lst + [(base + 4000 * stride, MIB)]) == -2  # MORE than 4000 -> refused
    assert a.total_bytes() == 4000 * MIB  # nothing registered, the OLD stand stays
    assert a.add([(0x4000_0000, MIB)]) == -2  # pre-counted: the table is full, NOTHING is appended
    assert a.total_bytes() == 4000 * MIB


def test_get_none_when_disabled_and_singleton_identity(monkeypatch):
    ra.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "0")
    assert ra.enabled() is False
    assert ra.get() is None
    assert ra.get(create=False) is None
    assert ra.total_bytes() == 0 and ra.live_bytes() == 0 and ra.free_bytes() == 0
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "1")
    assert ra.enabled() is True
    a = ra.get()
    assert a is not None
    assert ra.get() is a  # the SAME process singleton
    assert ra.get(create=False) is a
    assert ra.total_bytes() == 0  # registered ranges: none yet
    assert a.set_ranges([(0x3000_0000, 2 * MIB)]) == 0
    assert ra.total_bytes() == 2 * MIB and ra.free_bytes() == 2 * MIB and ra.live_bytes() == 0
    ra.reset_for_tests()
    assert ra.get(create=False) is None  # reset creates NOTHING


def _fake_torch(ctor_calls, fail=False):
    class FakeAlloc:
        def __init__(self, path, mname, fname):
            ctor_calls.append((path, mname, fname))
            self._inner = object()

        def allocator(self):
            return self._inner

    if fail:
        class Boom(FakeAlloc):
            def __init__(self, *args):
                ctor_calls.append("boom")
                raise RuntimeError("no cuda")

        alloc_cls = Boom
    else:
        alloc_cls = FakeAlloc
    built = {}

    def mempool(inner):
        built["inner"] = inner
        return "POOL"

    stub = types.SimpleNamespace(cuda=types.SimpleNamespace(
        memory=types.SimpleNamespace(CUDAPluggableAllocator=alloc_cls), MemPool=mempool))
    return stub, built


def test_allocator_and_make_pool_fake_torch(tmp_path, monkeypatch):
    a = _alias(tmp_path)
    calls = []
    stub, built = _fake_torch(calls)
    monkeypatch.setitem(sys.modules, "torch", stub)
    alloc = a.allocator()
    assert calls == [(a.path, "fhpr_malloc_spill", "fhpr_free")]  # the spill malloc + free names (user point 4)
    assert alloc is not None
    assert a.allocator() is alloc and len(calls) == 1  # built ONCE and remembered
    assert a.make_pool() == "POOL"
    assert built["inner"] is alloc.allocator()  # MemPool over alloc.allocator()


def test_allocator_error_is_none_not_exception(monkeypatch):
    calls = []
    stub, _built = _fake_torch(calls, fail=True)
    monkeypatch.setitem(sys.modules, "torch", stub)
    a = ra.RoomAlias("fhra_does-not-exist.so", lib=object())  # injected fake lib: no dlopen needed
    assert a.allocator() is None
    assert a.make_pool() is None
    assert a.allocator() is None and calls.count("boom") == 1  # tried once, then stays quiet; never raises


def test_stats_shape(tmp_path):
    buf, a0 = _buf(8 * MIB)
    a = _alias(tmp_path)
    assert a.set_ranges([(a0, 4 * MIB)]) == 0
    p = a.lib.fhpr_malloc(1 * MIB, 0, None)
    st = a.stats()
    assert set(st) == {"range_mib", "live_mib", "peak_mib", "fails", "spills", "spill_live_mib", "spill_peak_mib", "maxreq_mib"}
    assert st["range_mib"] == 4.0 and st["live_mib"] == 1.0 and st["peak_mib"] == 1.0
    assert st["fails"] == 0.0 and st["spills"] == 0.0
    a.lib.fhpr_free(p, 1 * MIB, 0, None)
    assert a.stats()["live_mib"] == 0.0
    assert buf


def test_spill_through_the_fake_cuda_seam(tmp_path):
    buf, a0 = _buf(4 * MIB)
    held = ctypes.create_string_buffer(2 * MIB)
    held_addr = ctypes.addressof(held)
    calls, frees = [], []

    CM = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
    CF = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)

    def cmalloc(pp, n):
        calls.append(int(n))
        pp[0] = held_addr
        return 0

    def cfree(p):
        frees.append(int(p.value) if hasattr(p, "value") else int(p))
        return 0

    cm, cf = CM(cmalloc), CF(cfree)
    a = _alias(tmp_path)
    a.lib.fhpr_set_cuda(cm, cf)
    assert a.set_ranges([(a0, 1 * MIB)]) == 0
    assert a.lib.fhpr_malloc(1 * MIB, 0, None) == a0  # fits the range: no spill yet
    assert a.spill_bytes() == 0 and len(calls) == 0
    p = a.lib.fhpr_malloc_spill(2 * MIB, 0, None)  # bigger than every range -> the fake cudaMalloc
    assert p == held_addr and calls == [2 * MIB]
    assert a.spill_bytes() == 2 * MIB
    st = a.stats()
    assert st["spill_live_mib"] == 2.0 and st["spill_peak_mib"] == 2.0 and st["spills"] == 1.0
    a.lib.fhpr_free(p, 2 * MIB, 0, None)
    assert frees == [held_addr] and a.spill_bytes() == 0
    assert buf and held  # both buffers stay alive across the asserts


def test_jj_small_pool_segments_never_land_in_a_lent_row(tmp_path, monkeypatch):
    """formhp-central-1118 jj (P2B56: a 9874 MiB room owed 7 min -- torch's 2 MiB small-pool segments of the pass stream lived for minutes inside
    the lent rows and capped every partial give-back): a block up to FLLIPER_FORMHP_ROOM_ALIAS_SMALL_SPILL_MIB (default 2) goes to the cudaMalloc spill even
    when a lent range has room; a larger block still takes the range; 0 = the old placement."""
    buf, a0 = _buf(16 * MIB)
    held = ctypes.create_string_buffer(3 * MIB)
    held_addr = ctypes.addressof(held)
    calls = []
    CM = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
    CF = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)

    def cmalloc(pp, n):
        calls.append(int(n))
        pp[0] = held_addr
        return 0

    cm, cf = CM(cmalloc), CF(lambda p: 0)
    a = _alias(tmp_path)
    a.lib.fhpr_set_cuda(cm, cf)
    assert a.set_ranges([(a0, 8 * MIB)]) == 0
    p = a.lib.fhpr_malloc_spill(2 * MIB, 0, None)
    assert p == held_addr and calls == [2 * MIB] and a.spill_bytes() == 2 * MIB   # the range had room: the small segment spilled anyway
    q = a.lib.fhpr_malloc_spill(4 * MIB, 0, None)
    assert a0 <= q < a0 + 8 * MIB and calls == [2 * MIB]                            # a large segment still takes the lent range
    assert int(a.lib.fhpr_small_spills()) == 1
    a.lib.fhpr_free(p, 2 * MIB, 0, None)
    a.lib.fhpr_free(q, 4 * MIB, 0, None)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS_SMALL_SPILL_MIB", "0")
    b = ra.RoomAlias(a.path)                       # the same .so: the per-instance switch is set at construction
    r = b.lib.fhpr_malloc_spill(2 * MIB, 0, None)
    assert a0 <= r < a0 + 8 * MIB                  # off: the old placement
    b.lib.fhpr_free(r, 2 * MIB, 0, None)
    assert buf and held
