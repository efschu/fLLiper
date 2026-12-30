# SPDX-License-Identifier: Apache-2.0
"""formhp-roomchg-1105 Hebel 2 (tms_csrc patch 7): the live span change's driver calls, against a mock driver.

230ci: ``ArenaRows.set_rows`` -> 192 x ``tms_set_spans(now=1)`` per room change, 61 ms per grow in the saver (~60-85 us per 2-MiB
cell), map-up 39-210 ms per give-back. The lattice (one handle per cell) must stay: a later shrink keeps or drops WHOLE cells, so a
handle spanning cells would either hold pages for nobody (under-booking against the 1-GB corridor) or lose a kept cell's bytes.
What can go is the number of calls: one cuMemUnmap per contiguous run of cells that go (the patch-5 form, running in pause) and
one cuMemSetAccess per run of fresh cells (PyTorch expandable segments).

Pinned against the mock driver (a range unmap over adjoining mappings like the real driver, a counted setAccess that checks its
range is fully mapped):
  (1) off = patch 3 call for call (one unmap / release / create / access per cell);
  (2) on: one unmap per run, every handle released, one access per run of fresh cells; same mapping, same live bytes;
  (3) a driver that refuses a range falls back call by call (counted), same end state;
  (4) random plan walks end in the SAME mapping (address -> size) and live bytes with the switch on and off (bit-identical pages:
      every kept cell keeps its handle);
  (5) SPANS-SUB counters, the Python glue (``TmsSpans.sub_stats``, the switch pushed from FLLIPER_FORMHP_TMS_SPANS_COALESCE, default
      on) and the grow line's ``drv=`` part.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

MIB = 1 << 20

_UNMAP_STOCK = r'''CUresult cuMemUnmap(CUdeviceptr a, size_t size) {
  auto it = g_map.find(a); if (it == g_map.end() || it->second.first != size) return CUDA_ERROR_INVALID_VALUE;
  g_map.erase(it); return CUDA_SUCCESS; }'''
_ACCESS_STOCK = r'''CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }'''

_MULTI = r'''static int g_multi = 1; static long g_unmap_calls = 0; static long g_access_calls = 0;
void mock_set_multi(int on) { g_multi = on; }
long mock_unmap_calls() { return g_unmap_calls; }
long mock_access_calls() { return g_access_calls; }
static int covered(CUdeviceptr a, size_t size, std::vector<CUdeviceptr>* keys) {
  CUdeviceptr cur = a;
  while (cur < a + size) {
    auto m = g_map.find(cur); if (m == g_map.end()) return 0;
    if (keys) keys->push_back(cur); cur += m->second.first; }
  return cur == a + size; }
CUresult cuMemUnmap(CUdeviceptr a, size_t size) {
  ++g_unmap_calls;
  auto it = g_map.find(a); if (it == g_map.end()) return CUDA_ERROR_INVALID_VALUE;
  if (it->second.first == size) { g_map.erase(it); return CUDA_SUCCESS; }
  if (!g_multi) return CUDA_ERROR_INVALID_VALUE;
  std::vector<CUdeviceptr> keys; if (!covered(a, size, &keys)) return CUDA_ERROR_INVALID_VALUE;
  for (auto k : keys) g_map.erase(k);
  return CUDA_SUCCESS; }
CUresult cuMemSetAccess(CUdeviceptr a, size_t size, const CUmemAccessDesc*, size_t) {
  ++g_access_calls;
  auto it = g_map.find(a); if (it == g_map.end()) return CUDA_ERROR_INVALID_VALUE;
  if (it->second.first == size) return CUDA_SUCCESS;
  if (!g_multi) return CUDA_ERROR_INVALID_VALUE;
  return covered(a, size, nullptr) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE; }
int mock_map_dump(unsigned long long* addr, unsigned long long* size, int cap) {
  int n = 0; for (auto& m : g_map) { if (n < cap) { addr[n] = m.first; size[n] = m.second.first; } ++n; } return n; }'''


def _mock_source() -> str:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip")
    spec = importlib.util.spec_from_file_location("_h95c_for_roomchg", os.path.join(here, "test_pdflip_d_seat_vram_h95c.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = textwrap.dedent(mod._MOCK)
    assert _UNMAP_STOCK in src and _ACCESS_STOCK in src, "the H95c mock changed -- update this test"
    return (src.replace("#include <map>", "#include <map>\n#include <vector>").replace(_UNMAP_STOCK, _MULTI)
            .replace(_ACCESS_STOCK, ""))


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    gxx = shutil.which("g++")
    inc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "include")  # build machine: CUDA_HOME=~/rigtest/cuda-12.9
    if gxx is None or not os.path.isfile(os.path.join(inc, "cuda.h")):
        pytest.skip("no g++ / CUDA headers to build the saver against a mock driver")
    import flliper.srt.pdflip as w

    src = os.path.join(os.path.dirname(w.__file__), "tms_csrc")
    out = tmp_path_factory.mktemp("tms_roomchg")
    (out / "mock_cuda.cpp").write_text(_mock_source())
    so = out / "libtms_mock.so"
    cmd = [gxx, "-std=c++17", "-shared", "-fPIC", "-DUSE_CUDA", "-DTMS_HOOK_MODE_PRELOAD",
           "-I" + inc, "-I" + src] + [os.path.join(src, f) for f in (
               "core.cpp", "entrypoint.cpp", "host_ring.cpp", "api_forwarder.cpp")] + [
           str(out / "mock_cuda.cpp"), "-o", str(so), "-Wl,-Bsymbolic", "-ldl", "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    lib = ctypes.CDLL(str(so))
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.tms_set_current_tag.argtypes = [ctypes.c_char_p]
    lib.tms_set_interesting_region.argtypes = [ctypes.c_bool]
    lib.tms_set_spans.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    lib.mock_live_bytes.restype = ctypes.c_size_t
    lib.mock_unmap_calls.restype = ctypes.c_long
    lib.mock_access_calls.restype = ctypes.c_long
    lib.mock_set_multi.argtypes = [ctypes.c_int]
    lib.tms_set_spans_coalesce.argtypes = [ctypes.c_int]
    lib.tms_spans_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)]
    return lib


def _malloc(lib, tag, size):
    lib.tms_set_current_tag(tag.encode())
    lib.tms_set_interesting_region(True)
    p = ctypes.c_void_p()
    assert lib.cudaMalloc(ctypes.byref(p), size) == 0
    lib.tms_set_interesting_region(False)
    return int(p.value)


def _set(lib, p, cells):
    n = len(cells)
    lo = (ctypes.c_uint64 * max(1, n))(*[a for a, _ in cells])
    hi = (ctypes.c_uint64 * max(1, n))(*[b for _, b in cells])
    return lib.tms_set_spans(ctypes.c_void_p(p), n, lo, hi, 1)


def _stats(lib):
    c = (ctypes.c_uint64 * 8)()
    m = (ctypes.c_double * 6)()
    assert lib.tms_spans_stats(c, m) == 1
    return list(c), list(m)


def _dump(lib, p, size):
    a = (ctypes.c_ulonglong * 4096)()
    s = (ctypes.c_ulonglong * 4096)()
    n = lib.mock_map_dump(a, s, 4096)
    return sorted((int(a[i]) - p, int(s[i])) for i in range(n) if p <= int(a[i]) < p + size)


def _cells(k, lo=0):
    """The lattice prefix: cells of 2 MiB [lo, k) in MiB units of 2."""
    return [(2 * MIB * i, 2 * MIB * (i + 1)) for i in range(lo, k)]


def _calls(lib, fn):
    u0, a0 = lib.mock_unmap_calls(), lib.mock_access_calls()
    c0, _m0 = _stats(lib)
    assert fn() == 0
    c1, _m1 = _stats(lib)
    return lib.mock_unmap_calls() - u0, lib.mock_access_calls() - a0, [x - y for x, y in zip(c1[:7], c0[:7])]


# ---------------------------------------------------------------------------------------------------------------------
# (1) off = patch 3
# ---------------------------------------------------------------------------------------------------------------------
def test_off_is_one_driver_call_per_cell(lib):
    lib.tms_set_spans_coalesce(0)
    p = _malloc(lib, "rc_off", 32 * MIB)
    assert _set(lib, p, _cells(16)) == 0                       # the lattice: 16 cells, one handle each
    live0 = lib.mock_live_bytes()
    du, da, d = _calls(lib, lambda: _set(lib, p, _cells(10)))  # 6 cells go
    assert du == 6 and da == 0 and d[1] == 6 and d[2] == 6 and d[3] == 6 and d[6] == 0
    assert lib.mock_live_bytes() == live0 - 12 * MIB
    du, da, d = _calls(lib, lambda: _set(lib, p, _cells(16)))  # 6 fresh cells
    assert du == 0 and da == 6 and d[4] == 6 and d[5] == 6
    assert lib.mock_live_bytes() == live0


# ---------------------------------------------------------------------------------------------------------------------
# (2) on: one call per run
# ---------------------------------------------------------------------------------------------------------------------
def test_on_one_unmap_and_one_access_per_run(lib):
    assert lib.tms_set_spans_coalesce(1) == 1
    try:
        p = _malloc(lib, "rc_on", 32 * MIB)
        assert _set(lib, p, _cells(16)) == 0
        live0 = lib.mock_live_bytes()
        n_ext = len(_dump(lib, p, 32 * MIB))
        assert n_ext == 16
        du, da, d = _calls(lib, lambda: _set(lib, p, _cells(10)))
        assert du == 1 and d[1] == 6 and d[2] == 1 and d[3] == 6   # one range unmap, six releases
        assert lib.mock_live_bytes() == live0 - 12 * MIB
        assert _dump(lib, p, 32 * MIB) == [(a, b - a) for a, b in _cells(10)]   # every kept cell still its own mapping
        du, da, d = _calls(lib, lambda: _set(lib, p, _cells(16)))
        assert da == 1 and d[4] == 6 and d[5] == 1                # six fresh handles, one access call
        assert _dump(lib, p, 32 * MIB) == [(a, b - a) for a, b in _cells(16)]
        assert lib.mock_live_bytes() == live0
        # two runs (a hole in the middle): two calls
        plan = _cells(4) + _cells(12, 8)
        du, _da, d = _calls(lib, lambda: _set(lib, p, plan))       # cells 4..7 and 12..15 go
        assert du == 2 and d[1] == 8
    finally:
        lib.tms_set_spans_coalesce(0)


# ---------------------------------------------------------------------------------------------------------------------
# (3) refused range -> call by call
# ---------------------------------------------------------------------------------------------------------------------
def test_refused_range_falls_back_call_by_call(lib):
    lib.tms_set_spans_coalesce(1)
    lib.mock_set_multi(0)
    try:
        p = _malloc(lib, "rc_ref", 32 * MIB)
        assert _set(lib, p, _cells(16)) == 0
        live0 = lib.mock_live_bytes()
        du, _da, d = _calls(lib, lambda: _set(lib, p, _cells(10)))
        assert du == 1 + 6 and d[6] == 1                          # the refused run, then its six cells
        du, da, d = _calls(lib, lambda: _set(lib, p, _cells(16)))
        assert da == 1 + 6 and d[6] == 1
        assert _dump(lib, p, 32 * MIB) == [(a, b - a) for a, b in _cells(16)] and lib.mock_live_bytes() == live0
    finally:
        lib.mock_set_multi(1)
        lib.tms_set_spans_coalesce(0)


# ---------------------------------------------------------------------------------------------------------------------
# (4) same pages on random walks
# ---------------------------------------------------------------------------------------------------------------------
def _walk(lib, on, seed):
    lib.tms_set_spans_coalesce(1 if on else 0)
    rng = random.Random(seed)
    p = _malloc(lib, f"rc_walk_{int(on)}_{seed}", 64 * MIB)
    assert _set(lib, p, _cells(32)) == 0
    live0 = lib.mock_live_bytes()
    hist = []
    for _ in range(40):
        # a field prefix plus a second field's prefix (two fields per allocation), sometimes with a kept tail cell
        a = rng.randrange(0, 17)
        b = rng.randrange(16, 33)
        plan = _cells(a) + _cells(b, 16)
        if rng.random() < 0.3:
            plan = _cells(a) + _cells(b, 16) + ([(62 * MIB, 64 * MIB)] if b < 31 else [])
        assert _set(lib, p, plan) == 0
        hist.append((_dump(lib, p, 64 * MIB), lib.mock_live_bytes() - live0))
    lib.tms_set_spans_coalesce(0)
    return hist


def test_random_walks_end_in_the_same_pages(lib):
    for seed in range(3):
        assert _walk(lib, False, seed) == _walk(lib, True, seed)


# ---------------------------------------------------------------------------------------------------------------------
# (5) Python glue
# ---------------------------------------------------------------------------------------------------------------------
def test_tms_spans_glue_pushes_the_switch_and_reads_the_counters(lib, monkeypatch):
    from flliper.srt.pdflip import d_seat_vram as dsv

    monkeypatch.delenv("FLLIPER_FORMHP_TMS_SPANS_COALESCE", raising=False)
    sp = dsv.TmsSpans(symbol=lambda name: getattr(lib, name))
    assert sp.coalesce is True and int(_stats(lib)[0][7]) == 1     # default on
    s0 = sp.sub_stats()
    p = _malloc(lib, "rc_glue", 16 * MIB)
    assert sp.set_spans(p, _cells(8), now=True) == 0
    assert sp.set_spans(p, _cells(3), now=True) == 0
    s1 = sp.sub_stats()
    assert s1["calls"] - s0["calls"] == 2 and s1["going"] - s0["going"] == 1 + 5 and s1["coalesce"] == 1.0  # the stock extent, then 5 cells
    monkeypatch.setenv("FLLIPER_FORMHP_TMS_SPANS_COALESCE", "0")
    sp2 = dsv.TmsSpans(symbol=lambda name: getattr(lib, name))
    assert sp2.coalesce is False and int(_stats(lib)[0][7]) == 0
    lib.tms_set_spans_coalesce(0)


def test_a_hook_without_patch7_keeps_working():
    from flliper.srt.pdflip import d_seat_vram as dsv

    class Old:
        tms_set_spans = staticmethod(lambda *a: 0)
        tms_alloc_info = staticmethod(lambda *a: 0)

    sp = dsv.TmsSpans(symbol=lambda name: getattr(Old, name))
    assert sp.sub_stats() is None and sp.coalesce is None


def test_set_rows_line_names_the_driver_classes():
    import test_formhp_roomprice_1103 as rp
    from flliper.srt import formhp_kv_elastic as ke

    ar = rp._arena(L=2, seed=1)
    n = {"c": 0}

    def sub():
        n["c"] += 1
        return {"calls": 10.0 * n["c"], "going": 0.0, "unmap_calls": 3.0 * n["c"], "releases": 6.0 * n["c"], "created": 0.0,
                "access_calls": 0.0, "fallbacks": 0.0, "coalesce": 1.0, "unmap_ms": 2.0 * n["c"], "release_ms": 0.5 * n["c"],
                "create_ms": 0.0, "map_ms": 0.0, "access_ms": 0.0, "total_ms": 3.0 * n["c"]}

    ar.spans.sub_stats = sub
    assert ar.set_rows(ar.rows_on - 8) == 0
    ex = type("X", (), {})()
    ex.arena = ar
    txt = ke.HostKvElastic._set_rows_text(ex)
    assert "drv=unmap:3/2.0,release:6/0.5" in txt and "coalesce:1" in txt, txt
