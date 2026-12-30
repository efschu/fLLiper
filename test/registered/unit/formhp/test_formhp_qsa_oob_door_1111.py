# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 (b) + review conditions A-D: every place that turns a ``req_to_token`` slot into a MEMORY INDEX range-checks it first.

hf6w died with Xid 13 in ``_qsa_topk_drop_unplaced_kernel``: ``out_cache_loc[30]`` was 301059 x 64, a slot far outside the pool. Pinned here on the REAL kernels in the
Triton interpreter (CPU, a subprocess: TRITON_INTERPRET must be set before triton is imported):

  * the READERS -- qsa_topk_drop_unplaced, the two pack kernels, ``verify_direct._lane_slots``: a lane whose slot is outside the pool (or negative) is dropped / a zero row / invalid,
    for the STREAMED pool against the residency map's length and for a rank WITHOUT a KV stream (PAGE_SHIFT 0) against the pool's own rows; valid lanes stay bit-identical;
  * the INDEXER (condition A) -- ``graph_metadata._qsa_graph_row_metadata_kernel``: a ``last_loc`` whose compressed slot is >= the buffer's rows writes the inert slot 0 (never into
    another layer of the flat allocation), a compressed-page-table entry >= the buffer's pages inside the row's used length becomes page 0; torch-level ``guard_values`` and
    ``compressed_decode_view(num_pages=...)`` do the same for the non-graph paths;
  * the counter (conditions B, C, D): ONE int64 device tensor per device (counts [0] readers [1] indexer, first-case words [2..6]: flag, slot, request, position, reader),
    refused lanes are counted by MASKED per-lane atomics (no reduction in the attention loop), ``counter()`` REFUSES to be made inside a graph capture, the first case names the
    request and the scheduler hook aborts it BY NAME and re-arms the next first case;
  * the counter line: ``QSA-OOB n= first: slot= .. req_pool_idx= pos= reader=`` as an ERROR once, byte-equal without a case;
  * source guard: in every reader the range check comes BEFORE the page-table load.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

QSA = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt" / "layers" / "attention" / "qsa"


def _run(code: str, tag: str) -> None:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    if tag not in res.stdout and ("interpret" in res.stderr.lower() and "not supported" in res.stderr.lower()):
        pytest.skip("Triton interpreter unavailable: " + res.stderr[-300:])
    assert tag in res.stdout, res.stderr[-3000:] + res.stdout[-1500:]


_PRE = """
import torch
from flliper.srt.layers.attention.qsa import oob_door
oob_door.reset_for_tests()
CPU = torch.device('cpu')
W = lambda: oob_door.words(CPU)
# the residency map is a VIEW into a bigger buffer; every cell OUTSIDE the view holds a VALID page (7): a reader without the range check would load it and
# KEEP the lane (the fix drops it BEFORE the load)
big = torch.full((64,), 7, dtype=torch.int32)
n_blocks = 4
big[8:8 + n_blocks] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
pt = big[8:8 + n_blocks]
PS = 2                      # PAGE_SHIFT: a block = 4 cells, the pool has n_blocks << 2 = 16 rows
"""


def test_drop_unplaced_drops_outside_negative_and_past_slots_counts_them_and_names_the_first():
    _run(_PRE + """
from flliper.srt.layers.attention.qsa.rows_resolve import qsa_topk_drop_unplaced
r2t = torch.zeros(1, 16, dtype=torch.int32)
r2t[0, :8] = torch.tensor([0, 1, 5, 301059 * 64, 9, -5, 16, 15], dtype=torch.int32)
logical = torch.arange(8, dtype=torch.int32).reshape(1, 8)
seq_lens = torch.tensor([8], dtype=torch.int32)
req_pool = torch.tensor([0], dtype=torch.int32)
out = qsa_topk_drop_unplaced(logical, seq_lens, req_pool, r2t, pt, PS)
assert out.tolist() == [[0, 1, 2, 4, 7, -1, -1, -1]], out.tolist()
w = W()
assert oob_door.counter(CPU).dtype == torch.int64 and len(w) == oob_door.WORDS
assert w[0] == 3 and w[1] == 0, w
# the FIRST case (lane order: position 3, slot 301059 x 64): flag, slot, request, position, reader
assert w[2] >= 1 and w[3] == 301059 * 64 and w[4] == 0 and w[5] == 3 and w[6] == 1, w
fc = oob_door.first_case()
assert fc['src_name'] == 'topk_drop_unplaced' and fc['slot'] == 301059 * 64, fc
qsa_topk_drop_unplaced(logical, seq_lens, req_pool, r2t, pt, PS)
assert W()[0] == 6
print("DROP-OK")
""", "DROP-OK")


def test_drop_unplaced_valid_lanes_are_identical_and_uncounted():
    _run(_PRE + """
from flliper.srt.layers.attention.qsa.rows_resolve import qsa_topk_drop_unplaced
big[8:8 + 4] = torch.tensor([0, 1, -1, 3], dtype=torch.int32)    # block 2 has no page (the resolve's own unplaced case, must still drop)
r2t = torch.zeros(1, 16, dtype=torch.int32)
r2t[0, :6] = torch.tensor([0, 1, 5, 9, 12, 15], dtype=torch.int32)
logical = torch.arange(6, dtype=torch.int32).reshape(1, 6)
out = qsa_topk_drop_unplaced(logical, torch.tensor([6], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), r2t, pt, PS)
assert out.tolist() == [[0, 1, 2, 4, 5, -1]], out.tolist()
assert W()[0] == 0 and W()[2] == 0
print("VALID-OK")
""", "VALID-OK")


def test_compact_kv_streamed_and_non_streamed_outside_slots_are_zero_rows_counted_once_per_lane():
    _run(_PRE + """
from flliper.srt.layers.attention.qsa.sparse_attn import qwen_sparse_kv_extraction_compact_triton as pack
heads, dim, topk = 2, 16, 4
arena = torch.arange(32 * heads * dim, dtype=torch.float32).reshape(32, heads, dim).to(torch.float16) + 1
r2t = torch.zeros(2, 16, dtype=torch.int32)
r2t[0, :4] = torch.tensor([0, 5, 301059 * 64, 15], dtype=torch.int32)
indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
seq_lens = torch.tensor([4], dtype=torch.int32); cu_k = torch.tensor([0, 4], dtype=torch.int32); req = torch.tensor([0], dtype=torch.int32)
def run(page_table, shift):
    ok = torch.full((4, heads, dim), -3.0, dtype=torch.float16); ov = ok.clone()
    pack(arena, arena, r2t, req, indices, seq_lens, cu_k, ok, ov, 1, topk, page_table=page_table, page_shift=shift)
    return ok
# STREAMED: the map is the 4-block view
ok = run(pt, PS)
def row(slot): return int(pt[slot >> PS]) * 4 + (slot & 3)
for lane, slot in ((0, 0), (1, 5), (3, 15)):
    assert torch.equal(ok[lane], arena[row(slot)]), lane
assert torch.equal(ok[2], torch.full((heads, dim), -3.0, dtype=torch.float16)), 'the outside lane must not be read from the arena at all'
w = W(); assert w[0] == 1 and w[3] == 301059 * 64 and w[5] == 2 and w[6] == 2, w          # head 0 only: 1 lane, not 2 heads; reader = pack
# NON-STREAMED (PAGE_SHIFT 0, a rank without a KV stream): the slot is a row of the pool itself (32 rows)
oob_door.reset_for_tests(); oob_door.counter(CPU)
ok = run(None, 0)
for lane, slot in ((0, 0), (1, 5), (3, 15)):
    assert torch.equal(ok[lane], arena[slot]), lane
assert torch.equal(ok[2], torch.full((heads, dim), -3.0, dtype=torch.float16))
assert W()[0] == 1 and W()[6] == 2 + 16, W()          # N4: the first case names the no-stream form (id + 16)
r2t[0, 2] = 32                                                                    # exactly the pool's row count: outside
oob_door.reset_for_tests(); oob_door.counter(CPU)
run(None, 0); assert W()[0] == 1
r2t[0, 2] = 31                                                                    # the last row: inside, uncounted
oob_door.reset_for_tests(); oob_door.counter(CPU)
ok = run(None, 0); assert W()[0] == 0 and torch.equal(ok[2], arena[31])
print("PACK-OK")
""", "PACK-OK")


def test_compact_kv_int8_streamed_and_non_streamed():
    _run(_PRE + """
from types import SimpleNamespace
from flliper.srt.layers.attention.qsa.sparse_attn import qwen_sparse_kv_extraction_compact_triton as pack
heads, dim, topk = 2, 64, 4
row_bytes = heads * dim + heads * (dim // 64) * 2
geo = SimpleNamespace(kv_heads=heads, head_dim=dim, row_bytes=row_bytes)
g = torch.Generator().manual_seed(3)
pool = torch.randint(1, 100, (32, 1, row_bytes), dtype=torch.uint8, generator=g)
r2t = torch.zeros(2, 16, dtype=torch.int32)
r2t[0, :4] = torch.tensor([0, 5, 301059 * 64, 15], dtype=torch.int32)
indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
def run(page_table, shift):
    ok = torch.full((4, heads, dim), -3.0, dtype=torch.float16); ov = ok.clone()
    pack(pool, pool, r2t, torch.tensor([0], dtype=torch.int32), indices, torch.tensor([4], dtype=torch.int32), torch.tensor([0, 4], dtype=torch.int32),
         ok, ov, 1, topk, page_table=page_table, page_shift=shift, kv_int8=geo)
    return ok, ov
ok, ov = run(pt, PS)
assert (ok[2] == -3.0).all() and (ov[2] == -3.0).all()
for lane in (0, 1, 3):
    assert not (ok[lane] == -3.0).all(), lane
w = W(); assert w[0] == 1 and w[6] == 3 and w[3] == 301059 * 64, w
oob_door.reset_for_tests(); oob_door.counter(CPU)
ok, ov = run(None, 0)
assert (ok[2] == -3.0).all() and not (ok[1] == -3.0).all() and W()[0] == 1 and W()[6] == 3 + 16, W()
print("INT8-OK")
""", "INT8-OK")


def test_verify_lane_slots_streamed_and_non_streamed_counts_by_the_first_head_only():
    _run(_PRE + """
import triton
import triton.language as tl
from flliper.srt.layers.attention.qsa.verify_direct import _lane_slots

@triton.jit
def probe(pos_ptr, r2t_ptr, pt_ptr, n_lim, oob_ptr, slot_out, valid_out, head_arg, req_id, LANES: tl.constexpr, PAGE_SHIFT: tl.constexpr):
    offs = tl.arange(0, LANES)
    slot, valid = _lane_slots(pos_ptr, offs, LANES, 100, 0, r2t_ptr, pt_ptr, n_lim, oob_ptr, head_arg == 0, req_id, PAGE_SHIFT)
    tl.store(slot_out + offs, slot)
    tl.store(valid_out + offs, valid.to(tl.int32))

r2t = torch.zeros(16, dtype=torch.int32)
r2t[:8] = torch.tensor([0, 1, 5, 301059 * 64, 9, -5, 16, 15], dtype=torch.int32)
pos = torch.arange(8, dtype=torch.int32)
slot_out = torch.zeros(8, dtype=torch.int64); valid_out = torch.zeros(8, dtype=torch.int32)
c = oob_door.counter(CPU)
probe[(1,)](pos, r2t, pt, n_blocks, c, slot_out, valid_out, 0, 5, LANES=8, PAGE_SHIFT=PS)
assert valid_out.tolist() == [1, 1, 1, 0, 1, 0, 0, 1], valid_out.tolist()
w = W(); assert w[0] == 3 and w[3] == 301059 * 64 and w[4] == 5 and w[5] == 3 and w[6] == 4, w
probe[(1,)](pos, r2t, pt, n_blocks, c, slot_out, valid_out, 1, 5, LANES=8, PAGE_SHIFT=PS)   # a NON-first kv head counts nothing
assert W()[0] == 3
# NON-STREAMED: PAGE_SHIFT 0, the bound is the pool's rows (16 here)
oob_door.reset_for_tests(); c = oob_door.counter(CPU)
probe[(1,)](pos, r2t, pt, 16, c, slot_out, valid_out, 0, 5, LANES=8, PAGE_SHIFT=0)
assert valid_out.tolist() == [1, 1, 1, 0, 1, 0, 0, 1] and W()[0] == 3 and W()[6] == 4 + 16, (valid_out.tolist(), W())
print("LANE-OK")
""", "LANE-OK")


def test_indexer_graph_kernel_refuses_a_write_slot_and_a_page_outside_the_buffer():
    _run(_PRE + """
from flliper.srt.layers.attention.qsa import graph_metadata as g
R, D, FULL, max_pages = 4, 12, 64, 2
seq = torch.tensor([8, 8, 128, 7, 4], dtype=torch.int32)    # rows 0,1,2,4 close a group (len % 4 == 0); row 3 does not
req = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
rows = seq.numel()
r2t = torch.zeros(5, 256, dtype=torch.int32)
r2t[0, :8] = torch.arange(64, 72, dtype=torch.int32)                      # a valid row: slots 64..71 -> compressed slot 17 for the last (71 // 4)
r2t[1, :8] = torch.arange(64, 72, dtype=torch.int32); r2t[1, 7] = 301059 * 64   # the hf6w cell at the last position of a closing row
r2t[2, :128] = torch.arange(0, 128, dtype=torch.int32); r2t[2, 64] = 301059 * 64   # a page-table cell (page 2 of row 2) outside the buffer
r2t[3, :7] = torch.arange(10, 17, dtype=torch.int32); r2t[3, 64] = 301059 * 64   # row 3 has length 7: its page cell 1 lies PAST the used length -> page 0, NOT counted
r2t[4, :4] = torch.arange(253, 257, dtype=torch.int32)    # last loc 256 -> compressed slot 64 == n_cap exactly: outside (the buffer has rows 0..63)
n_cap = 64 * 4 // R                                          # the compressed buffer: 64 rows (a pool of 256 tokens)
n_cap_pages = n_cap // (FULL // R)                           # 4 compressed pages
out = dict(cl=torch.zeros(rows, dtype=torch.int32), wl=torch.zeros(rows, dtype=torch.int32), pt=torch.zeros(rows, max_pages, dtype=torch.int32),
           lp=torch.zeros(rows, dtype=torch.int32), ss=torch.zeros(rows, dtype=torch.int64), rl=torch.zeros(rows, R, dtype=torch.int32))
c = oob_door.counter(CPU)
g._qsa_graph_row_metadata_kernel[(rows,)](
    seq, req, out['cl'], out['wl'], out['pt'], out['lp'], out['ss'], out['rl'], r2t, r2t.stride(0), max_pages, n_cap, n_cap_pages, c,
    RATIO=R, RING_DEPTH=D, FULL_PAGE=FULL, PAGE_BLOCK=128, num_warps=1)
# row 0: valid write 71 // 4 = 17 (< 64); row 1: the bad cell -> the inert slot 0, counted; row 2: boundary, last loc 127 -> 31 (valid)
assert out['wl'].tolist() == [17, 0, 31, 0, 0], out['wl'].tolist()
w = W()
assert w[1] == 3 and w[0] == 0, w     # the write of row 1, the page-table cell of row 2 (inside its used length) and the write of row 4 at slot n_cap; NOT row 3's unused cell
assert out['pt'][3, 1].item() == 0, 'the unused bad cell still goes in as page 0'
assert out['pt'][2, 1].item() == 0, out['pt']                     # the page of nothing goes in as page 0
assert out['pt'][0].tolist() == [1, 1] or out['pt'][0].tolist()[0] == 1, out['pt']
fc = oob_door.first_case(); assert fc is not None and fc['src_name'].startswith('indexer'), fc
# a CLEAN batch counts nothing
oob_door.reset_for_tests(); c = oob_door.counter(CPU)
r2t[1, 7] = 71; r2t[2, 64] = 64; r2t[3, 64] = 0; r2t[4, 3] = 255
g._qsa_graph_row_metadata_kernel[(rows,)](
    seq, req, out['cl'], out['wl'], out['pt'], out['lp'], out['ss'], out['rl'], r2t, r2t.stride(0), max_pages, n_cap, n_cap_pages, c,
    RATIO=R, RING_DEPTH=D, FULL_PAGE=FULL, PAGE_BLOCK=128, num_warps=1)
assert out['wl'].tolist() == [17, 17, 31, 0, 63] and W()[1] == 0 and W()[2] == 0, (out['wl'].tolist(), W())
print("GRAPH-OK")
""", "GRAPH-OK")


def test_torch_level_guards_for_the_non_graph_metadata_paths():
    _run(_PRE + """
from flliper.srt.layers.attention.qsa.metadata import compressed_decode_view
import torch
# compressed_decode_view: 3 page cells per row at stride FULL (16 tokens per compressed page of 4, ratio 4 -> FULL = 16)
FULL = 16
table = torch.zeros(2, 64, dtype=torch.int32)
table[0, ::FULL] = torch.tensor([0, 16, 32, 48], dtype=torch.int32)               # pages 0..3, valid
table[1, ::FULL] = torch.tensor([0, 301059 * 64, 32, 301059 * 64], dtype=torch.int32)   # cells 1 and 3 are bad; row 1 has length 40 -> used pages = 3 -> only cell 1 counts
seq = torch.tensor([64, 40], dtype=torch.int32)
pages, lens = compressed_decode_view(compressed_page_size=4, compress_ratio=4, sequence_lengths=seq, token_slot_table=table, num_pages=4)
assert pages[0].tolist() == [0, 1, 2, 3], pages
assert pages[1].tolist() == [0, 0, 2, 0], pages          # bad entries become page 0 (used or not)
assert W()[1] == 1, W()                                   # only the one INSIDE the used length is counted
# unchecked without num_pages (callers without a pool): bit-identical to before
pages0, _ = compressed_decode_view(compressed_page_size=4, compress_ratio=4, sequence_lengths=seq, token_slot_table=table)
assert pages0[1, 1].item() == 301059 * 64 // FULL
# guard_values
v = torch.tensor([3, 70, -1, 5, 64])
out = oob_door.guard_values(v, 64, CPU, valid=torch.tensor([True, True, True, False, True]))
assert out.tolist() == [3, 0, 0, 5, 0], out
assert W()[1] == 1 + 3, W()                               # 70, -1 and 64 counted (5 is masked out but was in range anyway)
print("TORCH-OK")
""", "TORCH-OK")


def test_the_counter_is_int64_made_once_never_inside_a_capture_and_the_first_case_rearms(monkeypatch):
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    monkeypatch.setattr(od, "_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="INSIDE a CUDA graph capture"):
        od.counter("cpu")
    monkeypatch.setattr(od, "_capturing", lambda: False)
    c = od.counter("cpu")
    assert c.dtype.is_floating_point is False and c.element_size() == 8 and c.numel() == od.WORDS
    monkeypatch.setattr(od, "_capturing", lambda: True)
    assert od.counter("cpu") is c, "once made, a capture reuses the very same word"
    od.prepare("cpu")
    c[0] = 2 ** 40                      # int64: no overflow where int32 would wrap
    c[2], c[3], c[4], c[5], c[6] = 1, 301059 * 64, 4, 9, 2
    assert od.read("cpu") == 2 ** 40
    fc = od.first_case()
    assert fc == {"slot": 301059 * 64, "req": 4, "pos": 9, "src": 2, "src_name": "pack(_compact_kv)", "device": "cpu:0"}, fc
    od.note_first_for_hook(fc)
    assert od._STATE["first_pending"] == fc
    od.note_first_for_hook(fc)
    od.rearm()
    assert int(c[2]) == 0 and int(c[0]) == 2 ** 40 and od._STATE["first_said"] is False, "re-arm clears the flag word, never the count"


def _sched(reqs, rows=None, tp=1):
    import torch

    r2t = torch.zeros(8, 64, dtype=torch.int64)
    for idx, vals in (rows or {}).items():
        r2t[idx, : len(vals)] = torch.tensor(vals, dtype=torch.int64)
    return SimpleNamespace(chunked_req=None, running_batch=SimpleNamespace(reqs=reqs), last_batch=None, token_to_kv_pool_allocator=None,
                           req_to_token_pool=SimpleNamespace(req_to_token=r2t), tree_cache=SimpleNamespace(tp_world_size=tp))


def _spy(monkeypatch):
    from flliper.srt.layers.moe import formhp_nan_purge as NP

    got = []
    monkeypatch.setattr(NP, "queue_external", lambda rid_start, why, kind, now=None: got.append((dict(rid_start), kind, why)) or len(rid_start))
    monkeypatch.setattr(NP, "_abort", lambda *a, **k: pytest.fail("the purge machinery aborts, not the hook directly"))
    return got


def _case(req=4, pos=30, slot=301059 * 64, src=1):
    from flliper.srt.layers.attention.qsa import oob_door as od

    return {"slot": slot, "req": req, "pos": pos, "src": src, "src_name": od.src_name(src), "device": "cpu:0"}


def test_the_hook_purges_the_request_of_the_first_case_by_name_from_its_position_and_rearms(monkeypatch):
    from flliper.srt import formhp_alloc_sentinel as AS
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    AS.LINES.clear()
    bad_row = [0] * 31
    bad_row[30] = 301059 * 64
    sched = _sched([SimpleNamespace(rid="r-ok", req_pool_idx=1), SimpleNamespace(rid="r-bad", req_pool_idx=4)], rows={4: bad_row})
    assert AS.pending(sched) is False
    od.note_first_for_hook(_case())
    assert AS.pending(sched) is True
    got = _spy(monkeypatch)
    assert AS.scheduler_tick(sched) == 1
    assert got and got[0][0] == {"r-bad": 30} and got[0][1] == "qsa-oob" and str(301059 * 64) in got[0][2], got
    assert any("rid=r-bad" in m and "req_pool_idx=4" in m and "pos=30" in m and "position 30" in m for m in AS.LINES), AS.LINES
    assert not any("r-ok" in m for m in AS.LINES)
    assert AS.pending(sched) is False and od._STATE["first_said"] is False, "consumed and re-armed"


def test_n1_a_stale_first_case_aborts_nobody_a_finished_request_is_skipped_and_the_position_may_be_unknown(monkeypatch):
    from flliper.srt import formhp_alloc_sentinel as AS
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    AS.LINES.clear()
    got = _spy(monkeypatch)
    # the pool row 4 was given to ANOTHER request since the kernel saw the case: its row holds no such slot -> STALE, nothing aborted
    sched = _sched([SimpleNamespace(rid="r-new-owner", req_pool_idx=4)], rows={4: [7, 8, 9]})
    od.note_first_for_hook(_case())
    assert AS.scheduler_tick(sched) == 0 and not got and any("STALE" in m and "rid=r-new-owner" in m for m in AS.LINES), AS.LINES
    # a finished request / one already carrying a finish reason: skipped
    AS.LINES.clear()
    row = [0] * 31
    row[30] = 301059 * 64
    for flags in ({"finished": lambda: True}, {"to_finish": object()}):
        od.reset_for_tests()
        sched = _sched([SimpleNamespace(rid="r-done", req_pool_idx=4, **flags)], rows={4: row})
        od.note_first_for_hook(_case())
        assert AS.scheduler_tick(sched) == 0 and not got, flags
    assert any("already finished / being aborted -- skipped" in m for m in AS.LINES)
    # the position unknown (-1) or wrong: the slot is FOUND in the row, and the poison depth is where it was found
    od.reset_for_tests()
    sched = _sched([SimpleNamespace(rid="r-bad", req_pool_idx=4)], rows={4: [0, 0, 301059 * 64, 0]})
    od.note_first_for_hook(_case(pos=-1))
    assert AS.scheduler_tick(sched) == 1 and got[-1][0] == {"r-bad": 2}, got
    od.reset_for_tests()
    od.note_first_for_hook(_case(pos=1))                       # a wrong position: found at 2 all the same
    assert AS.scheduler_tick(sched) == 1 and got[-1][0] == {"r-bad": 2}, got


def test_n3_a_tp_tree_refuses_the_qsa_purge_by_name(monkeypatch):
    from flliper.srt import formhp_alloc_sentinel as AS
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    AS.LINES.clear()
    AS._SAID["tp"] = False
    row = [0] * 31
    row[30] = 301059 * 64
    got = _spy(monkeypatch)
    sched = _sched([SimpleNamespace(rid="r-bad", req_pool_idx=4)], rows={4: row}, tp=2)
    od.note_first_for_hook(_case())
    assert AS.scheduler_tick(sched) == 0 and not got and any("purge refused" in m and "tp_world_size=2" in m for m in AS.LINES), AS.LINES


def test_n4_the_page_shift_0_readers_are_named_in_the_first_case():
    from flliper.srt.layers.attention.qsa import oob_door as od

    assert od.src_name(2) == "pack(_compact_kv)" and od.src_name(2 + 16) == "pack(_compact_kv) [no KV stream: pool rows]"
    assert od.src_name(4 + 16).startswith("verify(_lane_slots)") and "no KV stream" in od.src_name(3 + 16)


def test_in_every_reader_the_range_check_comes_before_the_page_table_load():
    """The source guard: inside each kernel function, the ``in_range`` check (and ``note_bad``) stands BEFORE the first page-table load."""
    for fn in ("rows_resolve.py", "sparse_attn.py", "verify_direct.py"):
        src = (QSA / fn).read_text()
        loads = [m.start() for m in re.finditer(r"tl\.load\((page_table_ptr|page_table) \+", src)]
        assert loads, fn
        for pos in loads:
            fn_start = max(src.rfind("\ndef ", 0, pos), src.rfind("\n@triton.jit", 0, pos))
            body = src[fn_start:pos]
            assert "in_range" in body and "note_bad(" in body, f"{fn}: a page-table load without the range check before it in its function"
            stmt = src[pos: src.index("\n", pos)]
            assert ">> PAGE_SHIFT" not in stmt, f"{fn}: the page-table index is not the checked block: {stmt.strip()}"
    gm = (QSA / "graph_metadata.py").read_text()
    assert gm.index("bad_w =") < gm.index("tl.store(write_locs_ptr + row, write_loc)"), "the write slot is judged before it is stored"
    assert "tl.where(boundary & (~bad_w), wl, 0)" in gm and "tl.where(page >= n_cap_pages, 0, page)" in gm


def test_the_counter_line_names_qsa_oob_with_the_first_case_once_as_an_error_and_is_byte_equal_without_a_case(caplog, monkeypatch):
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.layers.attention.qsa import oob_door

    oob_door.reset_for_tests()
    pool_cls = ks._pool_class()
    pool = object.__new__(pool_cls)
    base = {"misses": 0, "lookups": 0, "calls": 1, "overflow": 0, "max_need": 0, "bad_ids": 0, "ring_drops": 0, "refreshed": 0, "invalidated": 0,
            "max_set": 1, "misses_new": 0, "misses_evicted": 0, "resolve_ns": 0, "copy_ns": 0, "wset_sum": 0, "append_oob": 0, "oob_t": 0, "oob_row": 0,
            "oob_first": 0}
    plan = ks.configure(8, 16, n_slots=8)
    pool._stream_plan = plan
    pool.layer_streams = [type("L", (), {"n_slots": 8, "layer": 0, "n_blocks": 4, "live_slots": 8, "row_bytes": 16})()]
    try:
        clean = pool.counters_line(dict(base))
    except Exception as exc:  # noqa: BLE001 -- a bare pool object must carry everything counters_line reads
        raise AssertionError(f"counters_line on the bare pool failed: {type(exc).__name__}: {exc}")
    assert "QSA-OOB" not in (clean or "")
    caplog.set_level(logging.ERROR)
    fc = {"slot": 301059 * 64, "req": 4, "pos": 30, "src": 1, "src_name": "topk_drop_unplaced", "device": "cuda:0"}
    with_case = pool.counters_line(dict(base, qsa_oob=5, qsa_oob_first=fc))
    assert with_case is not None and "QSA-OOB n=5" in with_case and f"slot={301059 * 64}" in with_case and "req_pool_idx=4" in with_case and "reader=topk_drop_unplaced" in with_case
    assert sum(1 for r in caplog.records if "QSA-OOB" in r.getMessage() and r.levelno == logging.ERROR) == 1
    again = pool.counters_line(dict(base, qsa_oob=9, qsa_oob_first=fc))
    assert "QSA-OOB n=9" in again
    assert sum(1 for r in caplog.records if "QSA-OOB" in r.getMessage() and r.levelno == logging.ERROR) == 1


def test_the_torch_write_plan_and_the_fallback_graph_update_write_the_inert_slot_for_a_bad_group_slot():
    """``_qsa_write_plan`` (the extend / paged write plan): a group whose compressed slot is >= the buffer's rows writes slot 0 and is counted; valid groups unchanged."""
    import torch

    from flliper.srt.layers.attention.qsa import oob_door as od
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend as B

    od.reset_for_tests()
    ratio = 4
    table = torch.zeros(2, 32, dtype=torch.int64)
    table[0, :8] = torch.arange(64, 72)                        # blocks 0, 1 -> compressed slots 16, 17 (valid)
    table[1, :8] = torch.arange(64, 72); table[1, 4] = 301059 * 64   # row 1: block 1 starts at the bad cell -> slot 301059 * 16
    start = torch.tensor([0, 0]); end = torch.tensor([2, 2])
    wl, gp, rows, _ = B._qsa_write_plan(token_slot_table=table, start_blocks=start, end_blocks=end, capacity=4, compress_ratio=ratio, compressed_capacity=64)
    assert wl.tolist() == [16, 17, 16, 0], wl.tolist()       # the bad group writes the inert slot 0
    assert od.words(torch.device("cpu"))[1] == 1
    od.reset_for_tests()
    wl0, _, _, _ = B._qsa_write_plan(token_slot_table=table, start_blocks=start, end_blocks=end, capacity=4, compress_ratio=ratio)
    assert wl0.tolist() == [16, 17, 16, 301059 * 16], "without a capacity (a caller without a pool): unchanged"


def test_source_guards_for_the_wrappers_bounds_and_the_pool_build():
    """The wrappers' bound of the slot (the pool's rows without a KV stream) and the counter made at the pool build are source facts a kernel test cannot see."""
    vd = (QSA / "verify_direct.py").read_text()
    assert "int(page_table.shape[0]) if page_table is not None else int(k_pool.shape[0])" in vd
    sa = (QSA / "sparse_attn.py").read_text()
    assert sa.count("int(page_table.shape[0]) if page_table is not None else int(k.shape[0])") == 2
    pool = (QSA.parents[2] / "mem_cache" / "qsa_kv_pool.py").read_text()
    assert "_oob_door.prepare(device)" in pool and pool.index("self.mem_usage") < pool.index("_oob_door.prepare(device)")
