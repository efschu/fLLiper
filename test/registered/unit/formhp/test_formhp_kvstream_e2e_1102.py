# SPDX-License-Identifier: Apache-2.0
"""formhp-kvstream-e2e-1102 (strand 1, KV-streaming correctness): the attention OUTPUT of a STREAMED pool equals the RESIDENT pool's through the
REAL backend code paths -- QwenSparseAttnBackend.forward_decode (rows + resolve), _forward_extend_impl in target-verify mode (_forward_paged_attention ->
rows + resolve) and with a prefix (resident: rows over the pool; streamed: the per-sequence staging + the chunk kernel), the real HybridLinearKVPool
get/set accessors (global QSA layer ids 3 / 7 -> the full pool's local 0 / 1), the real MHATokenToKVPool and the real streamed subclass over the host
simulation of the unmodified CUDA kernels. Same K/V written through the same writer, same top-k (shaped like the indexer's: expanded compressed blocks +
tail, valid first), fp8 pool, several sequences per batch, several rounds with eviction (the ring smaller than the working set), a whole-map drop (a
pending-write ring of 64), page sizes 1 / 2 / 64, the graph route (fused rows resolve) and the production head geometry (24 q heads, 2 kv heads, 256).

The pre-existing parity tests compare BYTES (host copy -> resolve -> arena) or call one backend method on a fake; this one compares what the model sees.
Decode and verify run the same rows kernel on the same bytes in the same lane order: BITWISE. The prefix extend runs two different kernels (rows vs
the chunk kernel over the staged K/V): equal to the float64 reference within the same bound as the resident side, and finite.

Unwritten rows: the streamed host copy is POISONED (0x7F, the fp8 NaN code) before any write while the resident pool is zero (review 24), so a
read of a never-written / stale row -- e.g. the reserve-ahead rows of a host/device length gap -- diverges instead of passing on shared zeros.

NOT COVERED (named, review 24): the cross-stream ring / drain race. The host simulation runs every kernel single-threaded on one stream, so the
PDCONC side stream's append (host write + ring push) racing the main stream's resolve (drain + clock sweep + copy), the GPU memory ordering of
mapped host memory (__threadfence_system / __ldcv / L2) and the CUDA-graph replay of resolve are not exercised here; the kernel-level
interleaving tests in test_formhp_kvstream_1102.py model the protocol, not the hardware.

Driver: kvstream_e2e_driver_1102.py (subprocess, TRITON_INTERPRET=1, CUDA_VISIBLE_DEVICES=). Long lock (Triton interpreter)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python"))
DRIVER = os.path.join(HERE, "kvstream_e2e_driver_1102.py")

CASES = [
    {"name": "evict", "hq": 6, "d": 64, "page": 4, "size": 16384, "lens": [5000, 3500, 2200], "topk": 255, "decode_rounds": 4, "verify_rounds": 2,
     "extend": [64, 40, 1]},
    {"name": "page2_ringdrop", "hq": 6, "d": 64, "page": 2, "size": 16384, "lens": [4000, 3000], "topk": 255, "decode_rounds": 3, "verify_rounds": 2,
     "extend": [48, 20], "ring_cap": 64, "seed": 3},
    {"name": "page64_graph", "hq": 6, "d": 64, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255, "decode_rounds": 3, "verify_rounds": 2,
     "extend": [64, 17, 5], "graph": True, "seed": 5},
    {"name": "prod_geo", "hq": 24, "d": 256, "page": 64, "size": 8192, "lens": [2500, 1300], "topk": 127, "decode_rounds": 2, "verify_rounds": 1,
     "extend": [64, 9], "seed": 7},
    # a selection row with no key and one whose first tile has no key (formhp-kvstream-ckguard-1102)
    {"name": "holes", "hq": 6, "d": 64, "page": 64, "size": 16384, "lens": [3000, 1200], "topk": 255, "decode_rounds": 1, "verify_rounds": 1,
     "extend": [32, 8], "holes": True, "seed": 9},
    # formhp-xqastream-1102: the xqa route (verify = xqa as on the 5090 host; xqa_decode: the plain decode too) -- the REAL pack over the resident pool
    # vs the REAL pack over the streamed layer's arena through its residency map; FlashInfer's xqa (CUDA only) replaced by a torch stand-in
    {"name": "xqa", "hq": 6, "d": 64, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255, "decode_rounds": 2, "verify_rounds": 2,
     "extend": [64, 17, 5], "xqa": True, "seed": 21},
    {"name": "xqa_decode_evict", "hq": 6, "d": 64, "page": 4, "size": 16384, "lens": [5000, 3500, 2200], "topk": 255, "decode_rounds": 3,
     "verify_rounds": 2, "extend": [64, 40, 1], "xqa": True, "xqa_decode": True, "seed": 22},
    {"name": "xqa_graph", "hq": 6, "d": 64, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255, "decode_rounds": 2, "verify_rounds": 2,
     "extend": [64, 17, 5], "graph": True, "xqa": True, "xqa_decode": True, "seed": 23},
    {"name": "xqa_fp8pack", "hq": 24, "d": 256, "page": 64, "size": 8192, "lens": [2500, 1300], "topk": 127, "decode_rounds": 1, "verify_rounds": 1,
     "extend": [64, 9], "xqa": True, "fp8pack": True, "seed": 24},
    # the pack itself: arena + residency map vs the resident pool, f16 and fp8 bytes, and a lane whose block lost its slot
    {"name": "pack_arena", "pack_unit": True, "seed": 11},
    # review 43: a FORCED resolve overflow on the xqa route (12 verify rows x top-k 1023 name more distinct blocks than the ring's 1024 slots)
    {"name": "xqa_overflow", "hq": 6, "d": 64, "page": 64, "size": 32768, "lens": [6000, 5200, 4800], "topk": 1023, "decode_rounds": 0,
     "verify_rounds": 2, "extend": [], "xqa": True, "overflow": True, "seed": 31},
    # formhp-kvint8-1102 composed with the streaming (review 14 / v3): BOTH pools hold the packed int8 cell (2 kv heads x head_dim 256 -> 528 B rows;
    # a row that is not a multiple of 16 B has no streamed form). The streamed host copy of the unwritten
    # rows is poisoned (0x7F = code 127 + an fp16 NaN scale; or random bytes); the reference is the float64 attention over the DEQUANTISED resident bytes.
    {"name": "i8_evict", "int8": True, "hq": 8, "d": 256, "page": 4, "size": 16384, "lens": [5000, 3500, 2200], "topk": 255, "decode_rounds": 4, "verify_rounds": 2,
     "extend": [64, 40, 1], "seed": 11},
    {"name": "i8_graph_random_poison", "int8": True, "poison": "random", "hq": 8, "d": 256, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255,
     "decode_rounds": 3, "verify_rounds": 2, "extend": [64, 17, 5], "graph": True, "ring_cap": 64, "seed": 13},
    {"name": "i8_holes", "int8": True, "hq": 8, "d": 256, "page": 64, "size": 16384, "lens": [3000, 1200], "topk": 255, "decode_rounds": 1, "verify_rounds": 1,
     "extend": [32, 8], "holes": True, "seed": 17},
    # the xqa route under streaming with int8: the REAL pack (_compact_kv_int8, dequantising into the 16-bit scratch) over the resident packed pool vs over the
    # streamed int8 ARENA through the residency map; the packed pages handed to xqa are byte-identical
    {"name": "i8_xqa", "int8": True, "hq": 8, "d": 256, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255, "decode_rounds": 2, "verify_rounds": 2,
     "extend": [64, 17, 5], "xqa": True, "xqa_decode": True, "seed": 41},
    {"name": "i8_pack_arena", "pack_unit": True, "int8": True, "d": 256, "seed": 12},
    # review 43 with int8: a FORCED resolve overflow on the xqa route; qsa_topk_drop_unplaced (format-agnostic: slots and the map only) takes the lanes of the
    # unplaced blocks out, the streamed int8 output equals the resident int8 output for the same top-k minus exactly those lanes
    {"name": "i8_xqa_overflow", "int8": True, "hq": 8, "d": 256, "page": 64, "size": 32768, "lens": [6000, 5200, 4800], "topk": 1023, "decode_rounds": 0,
     "verify_rounds": 2, "extend": [], "xqa": True, "overflow": True, "seed": 43},
    # P2a (plan-5k-alle-bs-1107): the SAME two scenarios with the direct int8 verify (qsa/verify_direct.py, no pack, no xqa call): the cases above run with
    # FLLIPER_QSA_VERIFY_INT8_DIRECT=0 (the driver sets it) and keep pinning the pack; these run with it on
    {"name": "i8_xqa_direct", "int8": True, "direct": True, "hq": 8, "d": 256, "page": 64, "size": 16384, "lens": [4100, 2900, 700], "topk": 255, "decode_rounds": 2,
     "verify_rounds": 2, "extend": [64, 17, 5], "xqa": True, "xqa_decode": True, "seed": 41},
    {"name": "i8_xqa_overflow_direct", "int8": True, "direct": True, "hq": 8, "d": 256, "page": 64, "size": 32768, "lens": [6000, 5200, 4800], "topk": 1023,
     "decode_rounds": 0, "verify_rounds": 2, "extend": [], "xqa": True, "overflow": True, "seed": 43},
]
STEP_CASES = [c["name"] for c in CASES if not c.get("pack_unit") and not c.get("overflow")]
XQA_CASES = [c for c in CASES if c.get("xqa") and not c.get("overflow")]


@pytest.fixture(scope="module")
def reports():
    """The scenarios run in TWO driver processes at once (P2a: the pack scenarios and the direct int8 verify ones), so the wall time is the longer one, not
    the sum; the subprocess limit is the loaded build machine's, not the idle box's (the single run needed 3086 s there)."""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=PY)
    groups = [[c for c in CASES if not c.get("direct")], [c for c in CASES if c.get("direct")]]
    procs = [subprocess.Popen([sys.executable, DRIVER, json.dumps(g)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for g in groups]
    out = {}
    try:
        for g, proc in zip(groups, procs):
            stdout, stderr = proc.communicate(timeout=6000)
            got = {}
            for line in stdout.splitlines():
                if line.startswith("RES "):
                    r = json.loads(line[4:])
                    got[r["name"]] = r
            assert len(got) == len(g), stdout[-3000:] + stderr[-4000:]
            out.update(got)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    return out


@pytest.mark.parametrize("name", [c["name"] for c in CASES])
def test_the_scenario_ran(reports, name):
    assert "error" not in reports[name], reports[name].get("error")


@pytest.mark.parametrize("name", STEP_CASES)
def test_streamed_attention_output_equals_the_resident_output(reports, name):
    r = reports[name]
    assert "error" not in r, r.get("error")
    int8 = name.startswith("i8_")
    for s in r["steps"]:
        assert s["str_finite"], s
        if name.endswith("_direct"):
            # P2a: the direct int8 verify -- a tolerance against the resident output and the float64 reference (no bit criterion on the new path)
            assert s["str_vs_res"] <= 3e-3 and s["str_vs_ref"] <= 3e-3, s
        elif int8:
            # the resident extend (rows over the packed pool) and the streamed extend (the int8 rows kernel over the staged packed rows) run the SAME kernel on
            # the same bytes in the same lane order: bitwise in every step -- a never-written (poisoned) row read anywhere would show as a NaN / a difference
            assert s["bitwise"], s
            assert s["str_vs_ref"] <= max(2.0 * s["res_vs_ref"], 5e-3), s
        elif s["tag"] == "extend":
            # two kernels (rows over the pool vs the chunk kernel over the staging): both against the float64 reference, same bound
            assert s["str_vs_ref"] <= max(2.0 * s["res_vs_ref"], 5e-3), s
        else:
            assert s["bitwise"], s  # decode / verify / decode after the extend: the same kernel on the same bytes


@pytest.mark.parametrize("name", STEP_CASES)
def test_each_side_took_its_own_route(reports, name):
    """The comparison is only worth something if the streamed side really resolved / staged and the resident side really read the pool."""
    assert "error" not in reports[name], reports[name].get("error")
    p = reports[name]["paths"]
    if name.startswith("i8_"):
        assert p.get("str:_forward_streamed_prefix_extend", 0) == 2 and p.get("ck", 0) == 0, p  # int8 stages the packed rows and never takes the ck kernel
    else:
        assert p.get("str:_forward_streamed_prefix_extend", 0) == 2 and p.get("ck", 0) >= 2, p  # one per layer, one ck launch per sequence
    assert p.get("res:_forward_streamed_prefix_extend", 0) == 0, p
    assert p.get("str:_attend_rows", 0) == p.get("res:_attend_rows", 0) - 2, p  # the resident extend is the 2 extra rows calls (one per layer)
    assert p.get("str:_forward_paged_attention", 0) > 0, p  # verify -> the plan's verify kernel (rows)


def test_the_ring_evicted_and_dropped(reports):
    ev = reports["evict"]["counters"]
    # 1024 slots per layer: the misses of all calls exceed the ring, so blocks were evicted and fetched again
    assert all(c["misses"] > 1024 and c["overflow"] == 0 and c["bad_ids"] == 0 for c in ev), ev
    i8 = reports["i8_evict"]["counters"]  # the packed int8 rows: 1024 slots per layer, so blocks were evicted and fetched again
    assert all(c["misses"] > 1024 and c["overflow"] == 0 and c["bad_ids"] == 0 for c in i8), i8
    drop = reports["page2_ringdrop"]["counters"]
    assert all(c["ring_drops"] >= 1 for c in drop), drop  # a full pending-write ring dropped the whole map; the outputs above stayed bitwise


@pytest.mark.parametrize("cfg", XQA_CASES, ids=[c["name"] for c in XQA_CASES])
def test_xqa_route_packs_the_arena_bit_identically(reports, cfg):
    """formhp-xqastream-1102: with KV streaming the verify (and, with xqa_decode, the plain decode) stays on xqa. Both sides ran the REAL pack
    (_trtllm_sparse_pack_decode -> _compact_kv): the resident one over the pool by req_to_token, the streamed one over the ARENA through the layer's
    residency map after one resolve per layer and call. The packed pages handed to xqa are BYTE-identical and so is the output (same stand-in);
    the poisoned never-written host rows (0x7F) never reach a pack."""
    r = reports[cfg["name"]]
    assert "error" not in r, r.get("error")
    xqa_tags = ("verify",) + (("decode",) if cfg.get("xqa_decode") else ())
    n_xqa = 0
    for s in r["steps"]:
        if s["tag"].startswith(xqa_tags):
            if cfg.get("direct"):
                # P2a: no pack, no xqa call on either side -- the direct kernel read the resident pool / the arena through the map; the outputs agree
                # within the tolerance, and so does the float64 reference over the dequantised bytes (P-rounding bound)
                assert s["xqa_calls"] == [0, 0], s
                assert s["str_finite"] and s["str_vs_res"] <= 3e-3 and s["str_vs_ref"] <= 3e-3, s
            else:
                assert s["xqa_calls"] == [1, 1], s  # each side went through the pack + xqa exactly once
                assert s["pack_bitwise"] and s["bitwise"] and s["str_finite"], s
            n_xqa += 1
        elif s["tag"] != "extend":
            assert s["xqa_calls"] == [0, 0], s  # the plain decode stays on rows unless xqa_decode
    p = r["paths"]
    assert n_xqa > 0 and p.get("str:_forward_trtllm_sparse", 0) == p.get("res:_forward_trtllm_sparse", 0) == n_xqa, (n_xqa, p)
    assert p.get("str:_kvs_resolve_for_pack", 0) == n_xqa and p.get("res:_kvs_resolve_for_pack", 0) == 0, p  # one resolve per streamed xqa call


def test_the_xqa_pack_reads_the_arena_through_the_map(reports):
    r = reports["pack_arena"]
    assert "error" not in r, r.get("error")
    assert r["named_blocks"] > 32 and r["pack_equal_f16"] and r["pack_equal_raw"], r  # arena + map == resident pool, dequant and byte copy
    assert r["lost_lanes"] > 0 and r["lost_zero"] and r["others_equal"] and r["finite"], r  # a block without a slot: zero rows, never poison
    # review 43: the route never hands the pack such a lane -- the filter takes it out of the row (identity without an overflow)
    assert r["filter_identity"] and r["filter_drops_lost"], r


def test_the_int8_xqa_pack_reads_the_int8_arena_through_the_map(reports):
    """formhp-kvint8-1102 + formhp-xqastream-1102: the pack itself with ``kv_int8`` AND ``page_table``: the streamed int8 arena through the map equals the resident
    packed pool (dequantised f16 pages byte for byte), a block without a slot gives zero rows (never the poisoned arena bytes), the other lanes are untouched, and
    the top-k filter is the identity without an overflow and takes exactly the lost block's lanes out with one."""
    r = reports["i8_pack_arena"]
    assert "error" not in r, r.get("error")
    assert r["named_blocks"] > 32 and r["pack_equal_f16"], r
    assert r["lost_lanes"] > 0 and r["lost_zero"] and r["others_equal"] and r["finite"], r
    assert r["filter_identity"] and r["filter_drops_lost"], r


def test_the_int8_overflowed_lane_leaves_the_row_like_on_the_rows_path(reports):
    """Review 43 with the int8 cell: the same contract as the fp8 case above (qsa_topk_drop_unplaced is format-agnostic, but the pack that follows it reads
    int8 rows): the streamed int8 xqa output equals the RESIDENT int8 xqa output for the same top-k minus exactly the lanes of the unplaced blocks."""
    r = reports["i8_xqa_overflow"]
    assert "error" not in r, r.get("error")
    assert all(c["overflow"] > 0 for c in r["counters"]), r["counters"]
    steps = [s for s in r["steps"] if s["tag"].startswith("verify")]
    assert steps and sum(s["dropped"] for s in steps) > 0, steps
    for s in steps:
        assert s["xqa_calls"] == [1, 1] and s["pack_bitwise"] and s["bitwise"] and s["str_finite"], s
        assert s["str_vs_ref"] <= max(2.0 * s["res_vs_ref"], 5e-3), s


def test_an_overflowed_lane_leaves_the_row_like_on_the_rows_path(reports):
    """Review 43: when resolve overflows (ctl[3]), the lanes of the blocks it could not place must leave the row (stable compaction, the
    valid count shrinks) -- the rows path's -1 semantics -- never stay as zero rows inside the valid count (score 0, positive softmax weight:
    a silent bias). The streamed xqa output equals the RESIDENT xqa output for the same top-k minus exactly those lanes, packs byte-identical,
    and the float64 reference without those lanes."""
    r = reports["xqa_overflow"]
    assert "error" not in r, r.get("error")
    assert all(c["overflow"] > 0 for c in r["counters"]), r["counters"]  # the ring really overflowed on both layers
    steps = [s for s in r["steps"] if s["tag"].startswith("verify")]
    assert steps and sum(s["dropped"] for s in steps) > 0, steps
    for s in steps:
        assert s["xqa_calls"] == [1, 1] and s["pack_bitwise"] and s["bitwise"] and s["str_finite"], s
        assert s["str_vs_ref"] <= max(2.0 * s["res_vs_ref"], 5e-3), s


def test_the_int8_overflowed_lane_leaves_the_row_in_the_direct_verify_too(reports):
    """P2a: the direct int8 verify under a FORCED resolve overflow: the streamed output equals the resident output for the same top-k minus exactly the lanes of the
    unplaced blocks within the tolerance (same kernel, same compaction), and no pack / xqa call happened on either side."""
    r = reports["i8_xqa_overflow_direct"]
    assert "error" not in r, r.get("error")
    assert all(c["overflow"] > 0 for c in r["counters"]), r["counters"]
    steps = [s for s in r["steps"] if s["tag"].startswith("verify")]
    assert steps and sum(s["dropped"] for s in steps) > 0, steps
    for s in steps:
        assert s["xqa_calls"] == [0, 0] and s["str_finite"], s
        assert s["str_vs_res"] <= 3e-3 and s["str_vs_ref"] <= 3e-3, s
