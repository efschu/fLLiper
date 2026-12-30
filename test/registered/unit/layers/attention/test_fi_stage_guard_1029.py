"""FI-STAGE-GUARD (fi_stage_guard.py) -- the formb180 crash of 29.10. at the desk, no GPU.

Pinned:
* the crash mechanism with the core dump's own numbers: FlashInfer's merge kernel computes ``num_index_sets`` as a uint32
  difference of ``merge_indptr``; a step of -117 (``UR10 = 0xffffff8b``) is 4294967179 index sets, and the 7641 loop iterations
  the dump shows walked 478 MiB past ``tmp_v[indptr[pos]]`` -- while every plan the planner can produce for the DFlash2 draft
  shape (and random ones) is monotonic, so such bytes are never a plan's;
* the byte spans the guard heals and compares are the planner's own allocation (a Python port of PrefillPlanImpl's
  AlignedAllocator sequence for both mask generations, and -- when nvcc and a planner header set are on the desk -- the real
  C++ planner of the crashed image: every array it wrote lies in a span starting at its offset, and the guarded prefix covers
  ``int_workspace_size_out``);
* HEAL: whatever the device workspace got from the staging copy, after ``after_plan`` it holds the plan's bytes; switch off /
  capture / graph split / unknown layout = nothing touched;
* HOST WATCH: a foreign write into FlashInfer's staging buffer between two plans is reported with field and words; a plan
  through the hooks or one outside them (new ``_plan_info``) never is;
* DEVICE DRIFT: a device-side change of the workspace between a plan and the next is reported with field and words; many
  plans with changing contents and no corruption report nothing (the ring pairs each check with its own plan); a workspace
  another wrapper planned into since is not checked;
* the prefill updater wires the hooks around both of its plan calls.
"""

import ast
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import torch

from flliper.srt.layers.attention import fi_graph_split as G
from flliper.srt.layers.attention import fi_stage_guard as S
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

FIELDS = {name: i for i, name in enumerate(G.PLAN_FIELDS_070)}
INT_WS = 8 << 20


# ---------------------------------------------------------------------------
# a Python port of FlashInfer's prefill planner (scheduler.cuh PrefillSplitQOKVIndptr + PrefillPlanImpl's int allocation)
# ---------------------------------------------------------------------------


def _cdiv(a, b):
    return (a + b - 1) // b


def _search_chunk(graph, max_bs_split, packed, kv, tile, min_chunk=128):
    max_kv = max([1] + list(kv))
    hi = max_kv
    lo = min_chunk
    while lo < hi:
        mid = (lo + hi) // 2
        nb = sum(_cdiv(p, tile) * _cdiv(max(k, 1), mid) for p, k in zip(packed, kv))
        if nb > max_bs_split:
            lo = mid + 1
        else:
            hi = mid
    return (graph or lo < max_kv), lo  # scheduler.cuh: enable_cuda_graph || low < max_kv_len


def plan_port(qo_lens, kv_lens, *, hq, hkv, graph, cta_tile_q=128, num_sm=170, window_left=-1, mask_every_graph=True,
              total_rows=None):
    """(plan_info list in 0.7.0 order, {array: (offset, int32 list | bytes)}) as PrefillPlanImpl writes them, page size 1."""
    bs = len(qo_lens)
    gqa = hq // hkv
    rows = total_rows if total_rows is not None else sum(qo_lens)
    max_bs_split = (2 * num_sm) // hkv
    packed = [q * gqa for q in qo_lens]
    if graph:
        tiles_q = _cdiv(rows * gqa, cta_tile_q) + bs - 1
    else:
        tiles_q = sum(_cdiv(p, cta_tile_q) for p in packed)
    eff = [min(window_left + cta_tile_q, k) if window_left >= 0 else k for k in kv_lens]
    split, chunk = _search_chunk(graph, max_bs_split, packed, eff, cta_tile_q)
    req, qt, kt, merge, o = [], [], [], [0], [0]
    for r in range(bs):
        nq = _cdiv(packed[r], cta_tile_q)
        nkv = _cdiv(max(eff[r], 1), chunk)
        for a in range(nq):
            for b in range(nkv):
                req.append(r)
                qt.append(a)
                kt.append(b)
        for _ in range(qo_lens[r]):
            merge.append(merge[-1] + nkv)
        o.append(o[-1] + qo_lens[r] * nkv)
    new_bs = len(req)
    padded = max(max_bs_split, tiles_q) if graph else new_bs
    cur = [0]

    def alloc(size, align):
        off = _cdiv(cur[0], align) * align
        cur[0] = off + size
        return off

    off_req = alloc(4 * padded, 16)
    off_qt = alloc(4 * padded, 16)
    off_kt = alloc(4 * padded, 16)
    off_o = alloc(4 * (bs + 1), 16)
    off_kc = alloc(4, 1)
    off_tnr = alloc(4, 16) if graph else 0
    off_merge = alloc(4 * (rows + 1), 16) if split else 0
    off_mask = alloc(padded, 16) if ((graph and mask_every_graph) or (split and not mask_every_graph)) else 0
    info = [0] * 15
    for name, val in (
        ("padded_batch_size", padded), ("total_num_rows", rows), ("total_num_rows_offset", off_tnr),
        ("cta_tile_q", cta_tile_q), ("request_indices_offset", off_req), ("qo_tile_indices_offset", off_qt),
        ("kv_tile_indices_offset", off_kt), ("merge_indptr_offset", off_merge), ("o_indptr_offset", off_o),
        ("kv_chunk_size_ptr_offset", off_kc), ("v_offset", 0), ("s_offset", 0), ("block_valid_mask_offset", off_mask),
        ("enable_cuda_graph", int(graph)), ("split_kv", int(split)),
    ):
        info[FIELDS[name]] = val
    arrays = {
        "request_indices": (off_req, req + [0] * (padded - new_bs)),
        "qo_tile_indices": (off_qt, qt + [0] * (padded - new_bs)),
        "kv_tile_indices": (off_kt, kt + [0] * (padded - new_bs)),
        "o_indptr": (off_o, o),
        "kv_chunk_size": (off_kc, [chunk]),
    }
    if graph:
        arrays["total_num_rows"] = (off_tnr, [sum(qo_lens)])
    if split:
        arrays["merge_indptr"] = (off_merge, merge)
    if off_mask:
        arrays["block_valid_mask"] = (off_mask, bytes(1 if i < new_bs else 0 for i in range(padded)))
    return info, arrays, cur[0]


def write_arrays(stage: torch.Tensor, arrays) -> None:
    for name, (off, vals) in arrays.items():
        if isinstance(vals, bytes):
            stage[off: off + len(vals)] = torch.tensor(list(vals), dtype=torch.uint8)
        else:
            t = torch.tensor(vals, dtype=torch.int32).view(torch.uint8)
            stage[off: off + t.numel()] = t


DRAFT = dict(hq=32, hkv=8, graph=True, window_left=2047)  # the DFlash2 draft of formb180: 32/8 heads, hd 128, sliding 2048


class FakeWrapper:
    """The three attributes the guard reads off a FlashInfer prefill wrapper; plan() writes the staging buffer like
    PrefillPlanImpl and (``copy`` = the H2D) the device workspace."""

    def __init__(self, ws: torch.Tensor = None):
        self._int_workspace_buffer = ws if ws is not None else torch.zeros(INT_WS, dtype=torch.uint8)
        self._pin_memory_int_workspace_buffer = torch.zeros(INT_WS, dtype=torch.uint8)
        self._plan_info = None
        self.last_end = 0

    def plan(self, qo_lens, kv_lens, copy=True, **kw):
        info, arrays, end = plan_port(qo_lens, kv_lens, **{**DRAFT, **kw})
        write_arrays(self._pin_memory_int_workspace_buffer, arrays)
        self._plan_info = list(info)  # a NEW list per plan, as FlashInfer's plan() assigns
        self.last_end = end
        if copy:
            self._int_workspace_buffer[:end].copy_(self._pin_memory_int_workspace_buffer[:end])
        return info, arrays

    def merge(self):
        info = self._plan_info
        off, rows = info[FIELDS["merge_indptr_offset"]], info[FIELDS["total_num_rows"]]
        return self._int_workspace_buffer[off: off + 4 * (rows + 1)].view(torch.int32).tolist()


def merge_count(indptr, pos):
    """``num_index_sets`` exactly as the kernel computes it: a uint32 difference (cascade.cuh, IdType int -> uint32_t)."""
    return (int(indptr[pos + 1]) - int(indptr[pos])) & 0xFFFFFFFF


def guarded_plan(w, *a, **kw):
    S.before_plan(w)
    out = w.plan(*a, **kw)
    S.after_plan(w, label="test")
    return out


class _Base(CustomTestCase):
    def setUp(self):
        S.STATS.__init__()
        S._NAMED.clear()
        S._LAST_WRITER.clear()
        self._p = [
            mock.patch.object(S, "plan_fields", lambda: dict(FIELDS)),
            mock.patch.dict(os.environ, {S.ENV: "1", G.GRAPH_SPLIT_ENV: ""}),
        ]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in reversed(self._p):
            p.stop()


# ---------------------------------------------------------------------------
# the crash mechanism
# ---------------------------------------------------------------------------


class TestCrashMechanism(_Base):
    def test_dump_numbers_wrap_the_uint32_count(self):
        # cuda-gdb on gpucore.735: UR10 = indptr[29] - indptr[28] = 0xffffff8b in all 32 CTAs of row 28
        self.assertEqual((-117) & 0xFFFFFFFF, 0xFFFFFF8B)
        self.assertEqual(merge_count([0] * 28 + [196, 79], 28), 4294967179)
        # UR18 = 7641 iterations x bdy 8 index sets x (32 heads x 128 x bf16 = 8 KiB) past tmp_v[indptr[28]]
        self.assertEqual(7641 * 8 * 32 * 128 * 2 // (1 << 20), 477)

    def test_draft_plan_of_formb180_is_monotonic(self):
        info, arrays, _ = plan_port([8] * 6, [2048 + 8] * 6, **DRAFT)
        merge = arrays["merge_indptr"][1]
        self.assertEqual(info[FIELDS["total_num_rows"]], 48)
        self.assertEqual(merge, [7 * i for i in range(49)])  # 6 x 7 chunks = the 42 CTAs of 340 / 8 kv heads
        self.assertTrue(all(merge_count(merge, p) <= 7 for p in range(48)))

    def test_no_plan_has_a_negative_merge_step(self):
        rnd = random.Random(1029)
        for _ in range(300):
            bs = rnd.randint(1, 6)
            qo = [rnd.choice([1, 4, 8, 16, 37]) for _ in range(bs)]
            kv = [rnd.randint(1, 9000) for _ in range(bs)]
            graph = rnd.random() < 0.5
            info, arrays, _ = plan_port(qo, kv, hq=32, hkv=8, graph=graph, window_left=rnd.choice([-1, 2047]))
            if "merge_indptr" in arrays:
                m = arrays["merge_indptr"][1]
                self.assertTrue(all(b >= a for a, b in zip(m, m[1:])), (qo, kv))


# ---------------------------------------------------------------------------
# spans
# ---------------------------------------------------------------------------


class TestSpans(_Base):
    def _check(self, info, arrays, end):
        spans = S.field_spans(info, FIELDS)
        self.assertIsNotNone(spans)
        starts = {s: (n, e) for n, s, e in spans}
        for name, (off, vals) in arrays.items():
            size = len(vals) if isinstance(vals, bytes) else 4 * len(vals)
            self.assertIn(off, starts, name)
            self.assertGreaterEqual(starts[off][1], off + size, name)
        n = S.used_bytes(spans)
        self.assertGreaterEqual(n, end)
        self.assertLess(n, end + 16)

    def test_both_mask_generations_and_modes(self):
        rnd = random.Random(7)
        for mask_every_graph in (True, False):
            for graph in (True, False):
                for _ in range(60):
                    bs = rnd.randint(1, 6)
                    qo = [rnd.choice([1, 8, 64, 512]) for _ in range(bs)]
                    kv = [rnd.randint(1, 40000) for _ in range(bs)]
                    info, arrays, end = plan_port(qo, kv, hq=24, hkv=2, graph=graph, mask_every_graph=mask_every_graph,
                                                  cta_tile_q=rnd.choice([16, 64, 128]))
                    self._check(info, arrays, end)

    def test_field_names_for_reports(self):
        info, arrays, _ = plan_port([8] * 6, [2056] * 6, **DRAFT)
        spans = S.field_spans(info, FIELDS)
        off = arrays["merge_indptr"][0] + 4 * 29
        self.assertEqual(S.field_at(spans, off), "merge_indptr[29]")

    def test_unknown_vector_refused(self):
        self.assertIsNone(S.field_spans([1, 2, 3], FIELDS))
        self.assertIsNone(S.field_spans(["x"] * 15, FIELDS))


# ---------------------------------------------------------------------------
# heal / watch / drift
# ---------------------------------------------------------------------------


class TestHeal(_Base):
    def test_stale_or_torn_staging_copy_is_healed(self):
        w = FakeWrapper()
        guarded_plan(w, [8] * 6, [2056] * 6)
        # plan k+1: the device received a torn mix (formb180: merge_indptr[29] < merge_indptr[28]) instead of the plan
        S.before_plan(w)
        info, arrays = w.plan([8] * 6, [2056] * 6, copy=False)
        off = arrays["merge_indptr"][0]
        w._int_workspace_buffer[: w.last_end].copy_(w._pin_memory_int_workspace_buffer[: w.last_end])
        w._int_workspace_buffer[off + 4 * 29: off + 4 * 30] = torch.tensor([79], dtype=torch.int32).view(torch.uint8)
        self.assertEqual(merge_count(w.merge(), 28), 4294967179)
        S.after_plan(w)
        self.assertEqual(w.merge(), [7 * i for i in range(49)])
        self.assertEqual(S.STATS.healed, 2)

    def test_switch_off_capture_graph_split_touch_nothing(self):
        for env, capturing in (({S.ENV: "0"}, False), ({}, True), ({G.GRAPH_SPLIT_ENV: "7"}, False)):
            with mock.patch.dict(os.environ, env), mock.patch.object(S, "_is_capturing", lambda: capturing):
                w = FakeWrapper()
                S.before_plan(w)
                w.plan([8] * 6, [2056] * 6, copy=False)
                S.after_plan(w)
                self.assertFalse(bool(w._int_workspace_buffer.any()), env)
                self.assertIsNone(getattr(w, S._ATTR, None) and getattr(w, S._ATTR).last(), env)

    def test_unknown_layout_stands_down(self):
        with mock.patch.object(S, "plan_fields", lambda: None):
            w = FakeWrapper()
            w.plan([8] * 6, [2056] * 6, copy=False)
            S.after_plan(w)
            self.assertFalse(bool(w._int_workspace_buffer.any()))
            self.assertEqual(S.STATS.standdown, 1)


class TestInferenceMode(_Base):
    """The start tunes FlashInfer's kernels (the NVFP4 checkpoints do) with a forward under ``torch.inference_mode()``; requests
    are planned outside it. The ring outlives both, so each side must be able to write into what the other one made."""

    def _plans(self, sides, rows=lambda k: 8, made_inside=False):
        with torch.inference_mode(made_inside):
            w = FakeWrapper()
        for k, inside in enumerate(sides):
            with self.subTest(plan=k), torch.inference_mode(inside):
                S.before_plan(w)
                with torch.inference_mode():  # FlashInfer writes its staging buffer in C++, where torch does not look
                    _, arrays = w.plan([rows(k)] * 6, [2056 + 97 * k] * 6, copy=False)  # the device gets its bytes from the guard alone
                S.after_plan(w, label="test")
                self.assertEqual(w.merge(), list(arrays["merge_indptr"][1]))
        S.before_plan(w)
        self.assertEqual((S.STATS.plans, S.STATS.host_foreign, S.STATS.device_drift, S.STATS.checked), (len(sides), 0, 0, len(sides)))

    def test_the_request_that_comes_round_to_the_slot_of_the_tuning(self):
        self._plans([True] + [False] * (2 * S.RING))  # one plan of the start, then requests: the fourth one meets its slot again

    def test_a_ring_made_outside_is_written_inside(self):
        self._plans([False] * S.RING + [True] * S.RING + [False] * (2 * S.RING))

    def test_a_slot_that_grows_inside(self):
        self._plans([False] * S.RING + [True] * S.RING + [False] * (2 * S.RING), rows=lambda k: 8 if k < S.RING else 2048)

    def test_a_wrapper_made_by_the_tuning(self):
        self._plans([True] + [False] * (2 * S.RING), made_inside=True)


class TestHostWatch(_Base):
    def test_foreign_write_into_staging_is_reported(self):
        w = FakeWrapper()
        _, arrays = guarded_plan(w, [8] * 6, [2056] * 6)
        off = arrays["merge_indptr"][0] + 4 * 29
        w._pin_memory_int_workspace_buffer[off: off + 4] = torch.tensor([79], dtype=torch.int32).view(torch.uint8)
        with self.assertLogs(S.logger, level=logging.WARNING) as cm:
            S.before_plan(w)
        self.assertEqual(S.STATS.host_foreign, 1)
        self.assertIn("merge_indptr[29]", cm.output[0])
        self.assertIn("now=79 plan=203", cm.output[0])

    def test_hooked_and_unhooked_replans_are_silent(self):
        w = FakeWrapper()
        for k in range(6):
            guarded_plan(w, [8] * 6, [2056 + 97 * k] * 6)
        w.plan([8] * 5 + [1], [3000] * 6)  # a plan outside the hooks: new _plan_info, staging rewritten
        S.before_plan(w)
        self.assertEqual(S.STATS.host_foreign, 0)
        self.assertEqual(S.STATS.device_drift, 0)
        self.assertEqual(S.STATS.unhooked, 1)


class TestDeviceDrift(_Base):
    def test_device_write_after_the_plan_is_reported(self):
        w = FakeWrapper()
        _, arrays = guarded_plan(w, [8] * 6, [2056] * 6)
        off = arrays["merge_indptr"][0] + 4 * 29
        w._int_workspace_buffer[off: off + 4] = torch.tensor([79], dtype=torch.int32).view(torch.uint8)
        with self.assertLogs(S.logger, level=logging.WARNING) as cm:
            S.before_plan(w)
        self.assertEqual(S.STATS.device_drift, 1)
        self.assertIn("DEVICE-DRIFT", cm.output[0])
        self.assertIn("merge_indptr[29] off=", cm.output[0])
        self.assertIn("now=79 plan=203", cm.output[0])

    def test_ring_pairs_each_check_with_its_own_plan(self):
        w = FakeWrapper()
        rnd = random.Random(3)
        for _ in range(3 * S.RING + 1):
            bs_kv = [rnd.randint(1, 6000) for _ in range(6)]
            guarded_plan(w, [8] * 6, bs_kv)
        S.before_plan(w)
        self.assertEqual(S.STATS.device_drift, 0)
        self.assertEqual(S.STATS.checked, 3 * S.RING + 1)

    def test_shared_workspace_is_not_checked(self):
        ws = torch.zeros(INT_WS, dtype=torch.uint8)
        a, b = FakeWrapper(ws), FakeWrapper(ws)
        guarded_plan(a, [8] * 6, [2056] * 6)
        guarded_plan(b, [8] * 5, [5000] * 5)
        S.before_plan(a)  # b planned into the shared workspace since: no drift claim against a
        self.assertEqual(S.STATS.device_drift, 0)
        setattr(a, S.SHARED_ATTR, True)
        guarded_plan(a, [8] * 6, [2056] * 6)
        a._int_workspace_buffer[0:4] = torch.tensor([5], dtype=torch.int32).view(torch.uint8)
        S.before_plan(a)
        self.assertEqual(S.STATS.device_drift, 0)


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------


class TestWiring(CustomTestCase):
    def test_prefill_updater_wraps_both_plan_calls(self):
        path = os.path.join(os.path.dirname(S.__file__), "flashinfer_backend.py")  # attention/ is a namespace package
        tree = ast.parse(open(path).read())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashInferIndicesUpdaterPrefill")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "call_begin_forward")
        src = ast.get_source_segment(open(path).read(), fn)
        for wrapper, call in (("wrapper_ragged", "_plan_r("), ("wrapper_paged", "_plan_p(")):
            b = src.find(f"_fi_stage_guard.before_plan({wrapper})")
            c = src.find(call, b)
            a = src.find(f"_fi_stage_guard.after_plan({wrapper}", c)
            self.assertTrue(0 <= b < c < a, wrapper)


# ---------------------------------------------------------------------------
# the real planner of the crashed image (nvcc + header set), host-only
# ---------------------------------------------------------------------------

_HARNESS = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>
#include <vector>
static int g_num_sm = 170;
static cudaError_t host_get_device(int* d) { *d = 0; return cudaSuccess; }
static cudaError_t host_device_get_attribute(int* v, cudaDeviceAttr a, int) {
  if (a == cudaDevAttrMultiProcessorCount) { *v = g_num_sm; }
  else if (a == cudaDevAttrComputeCapabilityMajor) { *v = 12; }
  else if (a == cudaDevAttrComputeCapabilityMinor) { *v = 0; }
  else if (a == cudaDevAttrMaxSharedMemoryPerBlockOptin) { *v = 101376; }
  else { std::abort(); }
  return cudaSuccess;
}
static cudaError_t host_memcpy_async(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  std::memcpy(dst, src, n);
  return cudaSuccess;
}
#define cudaGetDevice host_get_device
#define cudaDeviceGetAttribute host_device_get_attribute
#define cudaMemcpyAsync host_memcpy_async
#include <flashinfer/attention/scheduler.cuh>
static std::vector<int32_t> csv(const char* s) {
  std::vector<int32_t> out; std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) out.push_back(int32_t(std::stoll(tok)));
  return out;
}
// argv: graph hq hkv hd window_left qo_indptr kv_indptr
int main(int argc, char** argv) {
  if (argc != 8) return 2;
  const bool graph = std::atoi(argv[1]) != 0;
  const uint32_t hq = std::atoi(argv[2]), hkv = std::atoi(argv[3]), hd = std::atoi(argv[4]);
  const int32_t wl = std::atoi(argv[5]);
  std::vector<int32_t> qo = csv(argv[6]), kv = csv(argv[7]);
  const uint32_t batch = qo.size() - 1, rows = qo.back();
  const size_t int_ws = 8u << 20;
  std::vector<uint8_t> int_buf(int_ws, 0), pinned(int_ws, 0);
  void* float_buf = reinterpret_cast<void*>(uintptr_t(1) << 40);
  flashinfer::PrefillPlanInfo info;
  long long int_out = -1;
  try {
#ifdef FI_HAS_IMPL
    size_t fo = 0, io = 0;
    cudaError_t st = flashinfer::PrefillPlanImpl<true, int32_t>(
        fo, io, float_buf, size_t(1) << 40, int_buf.data(), pinned.data(), int_ws, info, qo.data(), kv.data(), rows,
        batch, hq, hkv, hd, hd, 1, graph, 2, wl, -1, false, 0, 0, nullptr, 2);
    int_out = (long long)io;
#elif defined(FI_PLAN_UNIFORM_Q_LEN)
    cudaError_t st = flashinfer::PrefillPlan<int32_t>(
        float_buf, size_t(1) << 40, int_buf.data(), pinned.data(), int_ws, info, qo.data(), kv.data(), rows, batch,
        hq, hkv, hd, hd, 1, graph, 2, wl, -1, false, 0, 0, nullptr, 2);
#else
    cudaError_t st = flashinfer::PrefillPlan<int32_t>(
        float_buf, size_t(1) << 40, int_buf.data(), pinned.data(), int_ws, info, qo.data(), kv.data(), rows, batch,
        hq, hkv, hd, hd, 1, graph, 2, wl, -1, false, 0, nullptr);
#endif
    if (st != cudaSuccess) { std::printf("{\"error\":1}\n"); return 0; }
  } catch (const std::exception& e) { std::printf("{\"error\":2}\n"); return 0; }
  std::vector<int64_t> vec = info.ToVector();
  std::printf("{\"plan_info\":[");
  for (size_t i = 0; i < vec.size(); ++i) std::printf(i ? ",%lld" : "%lld", (long long)vec[i]);
  std::printf("],\"int_out\":%lld,\"batch\":%u,\"nonzero_end\":", int_out, batch);
  size_t end = 0;
  for (size_t i = 0; i < int_ws; ++i) if (int_buf[i]) end = i + 1;
  std::printf("%zu}\n", end);
  return 0;
}
"""


def _planner_header_sets():
    sets = []
    for root in [r for r in os.environ.get("FLLIPER_FI_PLANNER_HEADERS", "").split(os.pathsep) if r]:
        if os.path.isfile(os.path.join(root, "include/flashinfer/attention/scheduler.cuh")):
            sets.append(root)
    return sets


@unittest.skipUnless(_planner_header_sets() and (shutil.which("nvcc") or os.path.exists("/usr/local/cuda/bin/nvcc")),
                     "needs nvcc and FLLIPER_FI_PLANNER_HEADERS=<root with include/ cccl/>")
class TestRealPlannerSpans(CustomTestCase):
    def test_guarded_prefix_covers_the_real_planner(self):
        import json

        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        for root in _planner_header_sets():
            inc, cccl = os.path.join(root, "include"), os.path.join(root, "cccl")
            header = open(os.path.join(inc, "flashinfer/attention/scheduler.cuh")).read()
            defs = (["-DFI_HAS_IMPL"] if "PrefillPlanImpl" in header else []) + (
                ["-DFI_PLAN_UNIFORM_Q_LEN"] if "uniform_q_len" in header else [])
            tmp = tempfile.mkdtemp(prefix="fi_stage_guard_")
            try:
                src, exe = os.path.join(tmp, "h.cu"), os.path.join(tmp, "h")
                open(src, "w").write(_HARNESS)
                cmd = [nvcc, "-std=c++17", "-O1", "--expt-relaxed-constexpr", "-arch=sm_80", *defs,
                       "-I" + os.path.join(cccl, "cub"), "-I" + os.path.join(cccl, "libcudacxx", "include"),
                       "-I" + os.path.join(cccl, "thrust"), "-I" + inc, "-o", exe, src]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=tmp))
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                cases = [
                    (1, 32, 8, 128, 2047, [8] * 6, [2056] * 6),  # formb180's DFlash2 draft bucket
                    (1, 32, 8, 128, 2047, [8] * 5, [2056] * 5),
                    (1, 32, 8, 128, 2047, [8] * 6, [2056, 300, 2056, 17, 2056, 1200]),
                    (1, 24, 2, 256, -1, [8] * 6, [4100, 5000, 4300, 6000, 4900, 7000]),  # the target verify bucket
                    (0, 24, 2, 256, -1, [46], [4014]),  # an eager extend
                    (0, 24, 2, 256, -1, [4096, 300], [16000, 300]),
                    (1, 24, 2, 256, -1, [512], [512]),  # graph, no split
                ]
                for graph, hq, hkv, hd, wl, qo, kv in cases:
                    qi = [0]
                    for q in qo:
                        qi.append(qi[-1] + q)
                    ki = [0]
                    for k in kv:
                        ki.append(ki[-1] + k)
                    out = subprocess.run([exe, str(graph), str(hq), str(hkv), str(hd), str(wl),
                                          ",".join(map(str, qi)), ",".join(map(str, ki))],
                                         capture_output=True, text=True, timeout=60)
                    d = json.loads(out.stdout)
                    self.assertNotIn("error", d, (root, qo, kv))
                    spans = S.field_spans(d["plan_info"], FIELDS)
                    self.assertIsNotNone(spans)
                    n = S.used_bytes(spans)
                    self.assertGreaterEqual(n, d["nonzero_end"], (root, qo, kv, spans))
                    if d["int_out"] >= 0:
                        self.assertGreaterEqual(n, d["int_out"], (root, qo, kv, spans))
                        self.assertLess(n, d["int_out"] + 16, (root, qo, kv, spans))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
