"""nemochonk-422b-1223: a card computes EXL3 experts that live in host RAM (zero-copy assist, format path). CPU: Triton interpreter + the format's reference."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR
from flliper.srt.expfmt.kernel_impl import exl3_zc as XZ
from flliper.srt.expfmt.kernel_impl import grouped_gpu as GG

H, I, KB, K, R = 128, 256, 2, 4, 9
GEO = (H, I, KB, KB, "mul1")


def _host(seed=1, pitch=64):
    """R rows as the shared arena holds them: gate / up run, then the down run, a pitch between rows."""
    g = torch.Generator().manual_seed(seed)
    r16 = lambda *sh: torch.randint(-32768, 32768, sh, generator=g, dtype=torch.int32).to(torch.int16)
    f16 = lambda *sh: (torch.randn(sh, generator=g) * 0.25).to(torch.float16)
    blk = XA.Exl3ArenaBlock(r16(R, 2, H // 16, I // 16, 16 * KB), r16(R, I // 16, H // 16, 16 * KB), f16(R, 2, H), f16(R, 2, I), f16(R, I), f16(R, H), codebook="mul1")
    gu, dn = XR.rows_from_block(blk)
    gb, db = int(gu.shape[1]), int(dn.shape[1])
    st = XZ._up16(gb) + XZ._up16(db) + pitch
    flat = torch.zeros(R * st, dtype=torch.uint8)
    vg, vd = flat.as_strided((R, gb), (st, 1), 0), flat.as_strided((R, db), (st, 1), XZ._up16(gb))
    vg.copy_(gu), vd.copy_(dn)
    return blk, vg, vd


def _lanes(T, rows, seed=2):
    g = torch.Generator().manual_seed(seed)
    s = torch.full((T, K), -1, dtype=torch.int32)
    for t in range(T):
        pick = torch.tensor(rows)[torch.randperm(len(rows), generator=g)[:K]]
        s[t, : len(pick)] = pick.to(torch.int32)
        s[t, int(torch.randint(0, K, (1,), generator=g))] = -1
    return s, torch.rand(T, K, generator=g), (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)


@pytest.fixture(autouse=True)
def _clean():
    XZ._BLOCKS.clear()
    yield
    XZ._BLOCKS.clear()


@pytest.mark.parametrize("staged", [False, True])
def test_the_host_rows_give_the_arenas_numbers(staged):
    blk, vg, vd = _host()
    rows = [1, 3, 4, 7, 8]
    s, w, h = _lanes(6, rows)
    st = GG.GroupedStage(len(rows), XZ.stage_item_bytes(vg, vd), R, 6 * K, "cpu") if staged else None
    out = XZ.row_moe(GEO, vg, vd, h, s, w, st)
    ref = XA.masked_moe(h, blk, s, w, out_fp32=True)
    assert float((out - ref).abs().max() / ref.abs().max()) < 1e-6
    if staged:
        assert st.calls == 1 and st.skipped == 0 and int(st.meta[0]) == len(rows) and int(st.meta[1]) == 0
        s2, w2, h2 = _lanes(3, [0, 2], seed=9)                       # the next window: other rows into the same buffer, the same block
        n = len(XZ._BLOCKS)
        a, b = XZ.row_moe(GEO, vg, vd, h2, s2, w2, st), XA.masked_moe(h2, blk, s2, w2, out_fp32=True)
        assert float((a - b).abs().max() / b.abs().max()) < 1e-6 and len(XZ._BLOCKS) == n
    assert float(XZ.row_moe(GEO, vg, vd, h, torch.full_like(s, -1), w, st).abs().max()) == 0.0


def test_a_stage_that_is_too_small_reads_the_rows_in_place():
    blk, vg, vd = _host()
    s, w, h = _lanes(2, [0, 5])
    st = GG.GroupedStage(4, int(vg.shape[1]), R, 2 * K, "cpu")        # one run fits, the expert does not
    out = XZ.row_moe(GEO, vg, vd, h, s, w, st)
    ref = XA.masked_moe(h, blk, s, w, out_fp32=True)
    assert st.skipped == 1 and "larger" in st.skip_why and float((out - ref).abs().max() / ref.abs().max()) < 1e-6


def test_the_format_offers_the_assist():
    from flliper.srt.expfmt import entry as E

    ops = E.entry_named("exl3").ops
    assert ops.zc_stage and E.entry_named("exl3").stage_kernel("zc", 120) and E.entry_named("exl3").stage_kernel("zc", 86)
