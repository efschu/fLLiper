# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (e29): the zero-copy assist's format path reads a call's distinct CPU rows ONCE, in wide loads -- ``grouped_gpu.masked_moe``
with a ``GroupedStage``: one program builds the call's items (distinct rows -> item, lane -> item), one launch per matrix copies the items'
rows into the stage buffer, the lane kernels compute on the copies. The SAME BITS as the rows read in place (and as the per-lane loop of
before e29a), whatever the window: dead lanes, an expert in several tokens, more distinct rows than the stage holds (those lanes read the
source -- correct, counted in meta[1]), a source with interleaved records (the shared cold file: gu and down of a row in one record).

Device 20.12.2026 (zc_profil.py, Befund 55 / 56): 222 / 354 / 404 us a lookup on the 5090 against ~135 us the link carries,
one expert in 4 tokens +1312 us = 4 x 328 -- the row kernels read the mapped host rows token by token in 1-byte loads.

CPU, Triton interpreter, plain pytest, never -n. MUTANT (by hand): the stage kernel copying item it from ITEM_ROW[it] + 1 -> other bits;
_items_kernel numbering rows in descending order -> other bits only where the stage is short (the overflow case).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.descriptor import FormatDescriptor as FD  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4  # noqa: E402
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

H, I, N = 128, 64, 6
ONE = ExpertKind(1, ACT_CLAMPED_RELU2, 16.0)
GATED = ExpertKind()
CASES = [("mxfp4-one-matrix", mxfp4.MXFP4_DESC, ONE), ("int4-gated", FD("int-sym", 4, 32, "bfloat16", "ct-int-quantized"), GATED)]
WINDOWS = {
    "dead lanes and repeats": [[0, 2, -1], [1, 1, 5], [-1, -1, -1], [3, 0, 2]],
    "one expert everywhere": [[4, -1, 4], [4, 4, -1], [-1, 4, 4], [4, 4, 4]],
    "every row": [[0, 1, 2], [3, 4, 5], [5, 4, 3], [2, 1, 0]],
    "all dead": [[-1, -1, -1]] * 4,
}


def _rows(d, kind, seed=3):
    g = torch.Generator().manual_seed(seed)
    gus, dns = [], []
    for _ in range(N):
        up = gc.synthetic_record(d, I, H, g)
        down = gc.synthetic_record(d, H, I, g)
        gate = gc.synthetic_record(d, I, H, g) if int(kind.shards) == 2 else None
        r = gc.cpu_rows(d, gate, up, down)
        gus.append(r.gu)
        dns.append(r.down)
    return torch.stack(gus), torch.stack(dns)


def _block(d, kind, factors: bool, seed=3, records: bool = False):
    """The rows as a GroupedBlkBlock; ``records``: the source as the shared cold file lays it out -- one record per row (gu, then down,
    then pad), the two matrices strided views into it (stride(0) = the record pitch), as the zero-copy assist's mapped views are."""
    w13, w2 = _rows(d, kind, seed)
    if records:
        gb, db = w13[0].numel(), w2[0].numel()
        pitch = (gb + db + 63) // 64 * 64 + 64
        rec = torch.zeros(N * pitch, dtype=torch.uint8)
        for r in range(N):
            rec[r * pitch: r * pitch + gb] = w13[r].reshape(-1)
            rec[r * pitch + gb: r * pitch + gb + db] = w2[r].reshape(-1)
        st13 = (pitch, int(w13.stride(1)), int(w13.stride(2)), 1)
        st2 = (pitch, int(w2.stride(1)), int(w2.stride(2)), 1)
        w13 = rec.as_strided(tuple(w13.shape), st13, 0)
        w2 = rec.as_strided(tuple(w2.shape), st2, gb)
    if not factors:
        return gg.GroupedBlkBlock(w13, w2, d)
    g = torch.Generator().manual_seed(seed + 100)
    f = lambda lo: (torch.rand(N, generator=g) * 0.5 + lo).float()  # noqa: E731
    return gg.GroupedBlkBlock(w13, w2, d, f(0.75), f(0.5), f(0.9))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _stage(blk, z=8, n=64):
    item = max(int(blk.w13[0].numel()), int(blk.w2[0].numel()))
    return gg.GroupedStage(z, item, int(blk.w13.shape[0]), n, "cpu")


@pytest.mark.parametrize("records", [False, True], ids=["stacked", "records"])
@pytest.mark.parametrize("factors", [False, True], ids=["no-factors", "factors"])
@pytest.mark.parametrize("name,d,kind", CASES, ids=[c[0] for c in CASES])
def test_e29_staged_rows_give_the_bits_of_the_rows_read_in_place(name, d, kind, factors, records):
    blk = _block(d, kind, factors, records=records)
    st = _stage(blk)
    g = torch.Generator().manual_seed(29)
    x = (torch.randn(4, H, generator=g) * 0.6).to(torch.bfloat16)
    for wname, slots in WINDOWS.items():
        s = torch.tensor(slots, dtype=torch.int32)
        w = torch.rand(4, 3, generator=g) + 0.05
        got = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind, stage=st)
        ref = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)
        lane = gg.masked_moe_per_lane(x, blk, s, w, out_fp32=True, kind=kind)
        assert torch.equal(_bits(got), _bits(ref)), f"{name} / {wname}: the staged rows differ from the rows read in place"
        assert torch.equal(_bits(got), _bits(lane)), f"{name} / {wname}: the staged rows differ from the per-lane loop"
        live = sorted({int(v) for v in s.reshape(-1).tolist() if v >= 0})
        assert int(st.meta[0]) == len(live) and int(st.meta[1]) == 0, (wname, st.meta.tolist())
        assert st.item_row[: len(live)].tolist() == live                    # items in ascending row order
        it = {r: i for i, r in enumerate(live)}
        assert st.slot2[: s.numel()].tolist() == [it.get(int(v), -1) for v in s.reshape(-1).tolist()]
        if live:
            # the stage holds the rows' bytes: the down rows (the last matrix staged) of every item, byte for byte
            for i, r in enumerate(live):
                nb = blk.w2[r].numel()
                got_b = st.buf[i * st.item_bytes: i * st.item_bytes + nb]
                assert torch.equal(got_b, blk.w2[r].reshape(-1)), (wname, r)
    assert st.calls == len(WINDOWS) and st.skipped == 0


@pytest.mark.parametrize("name,d,kind", CASES, ids=[c[0] for c in CASES])
def test_e29_more_distinct_rows_than_the_stage_holds_stays_exact_and_is_counted(name, d, kind):
    """z = 2 items for a window of 6 distinct rows: rows 0 and 1 are staged, the lanes of rows 2..5 read the source -- the same bits."""
    blk = _block(d, kind, True, seed=7, records=True)
    st = _stage(blk, z=2)
    g = torch.Generator().manual_seed(41)
    x = (torch.randn(4, H, generator=g) * 0.6).to(torch.bfloat16)
    s = torch.tensor(WINDOWS["every row"], dtype=torch.int32)
    w = torch.rand(4, 3, generator=g) + 0.05
    got = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind, stage=st)
    ref = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)
    assert torch.equal(_bits(got), _bits(ref))
    assert st.meta[:2].tolist() == [2, 4]                                    # 2 staged, 4 beyond the stage
    assert st.item_row.tolist() == [0, 1]
    assert st.slot2[:12].tolist() == [v if v in (0, 1) else -1 for v in s.reshape(-1).tolist()]


def test_e29_many_tokens_and_lanes_tails_of_both_row_tiles():
    """T = 9, K = 6 (54 lanes), H / R and I / R tails, an expert in many tokens -- the same bits as in place and per lane."""
    d, kind = mxfp4.MXFP4_DESC, ONE
    blk = _block(d, kind, True, seed=5, records=True)
    st = _stage(blk, z=N, n=54)
    g = torch.Generator().manual_seed(31)
    x = (torch.randn(9, H, generator=g) * 0.6).to(torch.bfloat16)
    s = torch.randint(-1, N, (9, 6), generator=g, dtype=torch.int32)
    w = torch.rand(9, 6, generator=g) + 0.05
    got = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind, stage=st)
    assert torch.equal(_bits(got), _bits(gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)))
    assert torch.equal(_bits(got), _bits(gg.masked_moe_per_lane(x, blk, s, w, out_fp32=True, kind=kind)))


def test_e29_a_call_the_stage_cannot_take_runs_in_place_and_names_why():
    d, kind = mxfp4.MXFP4_DESC, ONE
    blk = _block(d, kind, False, seed=9)
    g = torch.Generator().manual_seed(43)
    x = (torch.randn(4, H, generator=g) * 0.6).to(torch.bfloat16)
    s = torch.tensor(WINDOWS["dead lanes and repeats"], dtype=torch.int32)
    w = torch.rand(4, 3, generator=g) + 0.05
    ref = gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind)
    few = _stage(blk, n=8)                                                   # 12 lanes > 8
    assert torch.equal(_bits(gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind, stage=few)), _bits(ref))
    assert few.skipped == 1 and few.calls == 0 and "12 lanes > the stage's 8" in few.skip_why
    small = gg.GroupedStage(8, 16, int(blk.w13.shape[0]), 64, "cpu")       # an item of 16 B: no matrix fits
    assert torch.equal(_bits(gg.masked_moe(x, blk, s, w, out_fp32=True, kind=kind, stage=small)), _bits(ref))
    assert small.skipped == 1 and "> the stage's item" in small.skip_why
    # rows that are not contiguous inside a row's matrix (a stride the copy cannot take as one run)
    w13 = blk.w13
    wide = torch.zeros((N, int(w13.shape[1]) * 2) + tuple(w13.shape[2:]), dtype=torch.uint8)
    wide[:, ::2] = w13
    nc = gg.GroupedBlkBlock(wide[:, ::2], blk.w2, d)
    st = _stage(blk)
    assert torch.equal(_bits(gg.masked_moe(x, nc, s, w, out_fp32=True, kind=kind, stage=st)), _bits(ref))
    assert st.skipped == 1 and "rows not contiguous" in st.skip_why


def test_e29_the_stage_books_what_it_allocates():
    """need_mib is the bytes the buffers hold (the ledger hold of the zero-copy assist is this number)."""
    st = gg.GroupedStage(16, 1671168, 512, 480, "cpu")
    b = st.buf.numel() + 4 * (st.flag.numel() + st.item_row.numel() + st.meta.numel() + st.slot2.numel())
    assert abs(st.mib - b / 2**20) < 1e-9 and st.item_bytes % 16 == 0
    assert abs(gg.GroupedStage.need_mib(16, 1671168, 512, 480) - st.mib) < 1e-9
