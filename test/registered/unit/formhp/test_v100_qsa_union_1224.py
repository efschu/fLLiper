# SPDX-License-Identifier: Apache-2.0
"""v100-1224: eight neighbouring rows attend over the union of their selected cells (jit_kernel/csrc/attention/qsa_union.cuh, after Basalt v0.10.0 and NInfer).

The kernels' own source on the CPU (cuda_block_sim, pd-v100's bench) against the same attention in FP64, for the picks of a decode round (a session's rows pick nearly the same cells, looked up through
the request's table and the card's pages, the union cut into parts), of rows that share less and of eight that share nothing; every cell of a union is loaded once. Planted faults have to show."""
from __future__ import annotations

import os
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import flliper.jit_kernel as jk
from flliper.jit_kernel import qsa_prompt_rows as pr
from flliper.jit_kernel import qsa_union as un
from flliper.srt.layers.attention.qsa import oob_door

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.abspath(jk.__file__)), "csrc", "attention")
KV, G, HD, ROW = 2, 12, 256, 528
HEADS, SCALE = KV * G, 256 ** -0.5
TOL, TOL_LSE = 2.0 ** -6, 1e-3                    # prompt_rows' contract: of what an output adds up; the log of the sum


def compiled(d, swap=()):
    src = open(os.path.join(SRC, "qsa_union.cuh"), encoding="utf-8").read()
    for a, b in swap:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    with open(os.path.join(d, "qsa_union.cuh"), "w", encoding="utf-8") as f:
        f.write(src)
    exe = os.path.join(d, "qsa_union_sim")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-w", f"-I{d}", f"-I{os.path.join(HERE, 'cuda_block_sim')}", "-o", exe, os.path.join(HERE, "cuda_block_sim", "qsa_union_sim.cpp")],
                   check=True, timeout=300)
    return exe


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return compiled(str(tmp_path_factory.mktemp("union")))


def pool(cells, g, loud=False):
    codes = torch.randint(-127, 128, (cells, KV * HD), generator=g, dtype=torch.int8)
    scales = (torch.exp(torch.randn((cells, KV * HD // 64), generator=g)) * (300.0 if loud else 0.01)).to(torch.float16)
    out = torch.zeros((cells, ROW), dtype=torch.uint8)
    out[:, :KV * HD], out[:, KV * HD:] = codes.view(torch.uint8), scales.view(torch.uint8).reshape(cells, -1)
    return out


def query(n, g):
    return (torch.randn((n, HEADS, HD), generator=g) * torch.exp(torch.randn((n, HEADS, 1), generator=g))).to(torch.bfloat16)


def picks(n, blocks, cells, share, g):
    """[n, 4 blocks + 3]: every eight rows draw ``share`` of their groups of four from one common draw, the rest alone; in no order, a group only partly picked, nothing at the end."""
    out = torch.full((n, 4 * blocks + 3), -1, dtype=torch.int32)
    whole = cells // 4
    for t in range(0, n, 8):
        common = torch.randperm(whole, generator=g)[: int(share * blocks)]
        for q in range(t, min(n, t + 8)):
            own = torch.randperm(whole, generator=g)
            own = own[~torch.isin(own, common)][: blocks - len(common)]
            b = torch.cat((common, own))
            b = b[torch.randperm(len(b), generator=g)]
            r = (b[:, None] * 4 + torch.arange(4)).reshape(-1)
            r[int(torch.randint(0, len(b), (1,), generator=g)) * 4 + 3] = -1                     # a group only partly picked
            out[q, : len(r)] = r.int()
    return out


def rows_of(pos, ln, req, r2t, page_table=None, limit=None):
    """The card's row of every pick (-1: none), as the reader of today finds it (verify_direct._lane_slots)."""
    ok = (pos >= 0) & (pos < ln.long()[:, None])
    slot = torch.where(ok, torch.gather(r2t[req.long()], 1, pos.long().clamp_min(0)), torch.full_like(pos, -1))
    if limit is not None:
        slot = torch.where((slot >= 0) & (slot >> 2 < limit), slot, torch.full_like(slot, -1))
    if page_table is None:
        return slot
    page = torch.where(slot >= 0, page_table[(slot >> 2).long().clamp_min(0)], torch.full_like(slot, -1))
    return torch.where(page >= 0, page * 4 + (slot & 3), torch.full_like(slot, -1))


def cells_once(pos, rows, req):
    """The cells a kernel has to load that reads each of a tile's once: a cell of a request, whichever rows of the eight picked it."""
    return sum(len({(int(req[r]), int(p)) for r in range(t, min(t + 8, len(pos))) for p, c in zip(pos[r].tolist(), rows[r].tolist()) if c >= 0}) for t in range(0, len(pos), 8))


def run(exe, d, pos, k, v, q, parts=1, ln=None, req=None, r2t=None, page_table=None, bits=0, timeout=900):
    """(out bf16, the log-sum of the parts, the rows read, the door's words); without a request's table the picks are the pool's own rows."""
    d.mkdir(parents=True, exist_ok=True)
    n, cap = pos.shape
    ln = torch.full((n,), 2 ** 30, dtype=torch.int32) if ln is None else ln
    req = torch.zeros(n, dtype=torch.int64) if req is None else req
    r2t = torch.arange(int(pos.max()) // 4 * 4 + 4, dtype=torch.int32)[None] if r2t is None else r2t
    for name, t in (("picks", pos), ("k", k), ("v", v), ("len", ln), ("req", req), ("r2t", r2t), ("q", q.view(torch.int16))) + ((("page_table", page_table),) if page_table is not None else ()):
        t.contiguous().numpy().tofile(d / name)
    limit = page_table.numel() if page_table is not None else k.shape[0] // 4
    np.array([n, cap, limit, ROW, r2t.shape[1], int(ln.dtype == torch.int64), int(req.dtype == torch.int64), bits], dtype=np.int64).tofile(d / "meta")
    np.array([SCALE]).tofile(d / "scale")
    r = subprocess.run([exe, str(d), str(parts)], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:] or f"rc {r.returncode}")
    read = lambda name, dt: torch.from_numpy(np.fromfile(d / name, dtype=dt).copy())  # noqa: E731
    lse, door, rows = read("lse", np.float32).view(parts, n, HEADS).double(), read("door", np.int64).tolist(), rows_of(pos, ln, req, r2t, page_table, limit)
    if not door[0]:
        assert int(r.stdout.split()[0]) == cells_once(pos, rows, req) * 2 * KV * HD // 16, ("every cell of a union once", r.stdout)
    return read("out", np.int16).view(torch.bfloat16).view(n, HEADS, HD), torch.logsumexp(lse * float(np.log(2)), 0).float(), rows, door


def test_a_block_fits_the_cards_it_is_for(exe, tmp_path):
    """The first card probe: the launcher asked for 214,160 bytes of shared memory a block, a 5090 gives 101,376. No bench on the CPU knows that number -- this one does."""
    g = torch.Generator().manual_seed(1)
    d = tmp_path / "room"
    run(exe, d, picks(8, 512, 4096, 0.95, g), pool(4096, g), pool(4096, g), query(8, g), 80)     # a session's 2051 picks, as many parts as one session has
    said = subprocess.run([exe, str(d), "80"], capture_output=True, text=True, timeout=900).stdout.replace(",", "").split()
    room, places, least = (int(said[said.index(w) + 1]) for w in ("room", "places", "least_parts"))
    assert room == un.room_bytes(HEADS, KV) <= un.ROOM == 101376 and places == un.TABLE
    assert least == un.least_parts(2051) == 6
    src = open(os.path.join(SRC, "qsa_union.cuh"), encoding="utf-8").read()
    assert src.count("room_bytes(qu::BITS)") == 2 and "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src, "the opt-in and the launch ask for what was checked"
    small = torch.device("cuda", 0)
    assert "shared memory" in un.unfit(small, 32, 2, HD, ROW, 2051)                               # sixteen query heads a K/V head: 115 KB


@pytest.mark.parametrize("cap", [67, 515, 1027, 2051, 4099])
def test_the_least_parts_hold_eight_lists_that_share_nothing(cap):
    """The table is fixed, so the parts have to be enough: every group's name through the kernel's own product, the fullest part against the places."""
    fours = cap // 4 + 1
    names = torch.cat([torch.arange(fours, dtype=torch.int64) * step + off | (who << 28) for who, (step, off) in enumerate(((1, 0), (1, 70000), (2, 1), (16, 3), (1, 1 << 20), (64, 5), (3, 9), (128, 11)))])
    for parts in range(un.least_parts(cap), un.MOST_PARTS + 1):
        x = ((names * 2654435769) & 0xffffffff) * parts
        most = int(torch.bincount(x >> 32, minlength=parts).max())
        assert most <= un.TABLE * 0.95, (parts, most)


def wrong(got, lse, want, want_lse, terms):
    """(deviation of what adds up, of the log-sum); infinite where something is not finite or stands where nothing is attended."""
    none = torch.isinf(want_lse)
    if not bool(torch.isfinite(got.float()).all()) or not torch.equal(torch.isinf(lse), none) or bool(got[none].any()):
        return float("inf"), float("inf")
    return (float(((got.double() - want.double()).abs() / terms.double().clamp_min(1e-30)).max()), float((lse - want_lse)[~none].abs().max()) if bool((~none).any()) else 0.0)


def fine(got, lse, q, k, v, rows, what=""):
    e, el = wrong(got, lse, *pr.reference(q, k, v, ROW, KV, rows, SCALE))
    assert e <= TOL and el <= TOL_LSE, (what, e, el)


CASES = {"a session's rows": (8, 26, 0.95, 1), "rows that share half": (16, 20, 0.45, 1), "rows that share nothing": (8, 9, 0.0, 1), "eleven rows": (11, 14, 0.8, 1),
         "in three parts": (8, 26, 0.95, 3), "in nine parts": (16, 13, 0.9, 9), "more parts than groups": (8, 3, 0.9, 40), "in twenty-seven": (8, 30, 0.95, 27)}


@pytest.mark.parametrize("name", CASES)
def test_against_float64(exe, tmp_path, name):
    n, blocks, share, parts = CASES[name]
    g = torch.Generator().manual_seed(len(name))
    k, v, q, pos = pool(1200, g), pool(1200, g), query(n, g), picks(n, blocks, 1200, share, g)
    if n > 8:
        pos[3] = -1                                                                             # a row that attends to nothing
    got, lse, rows, door = run(exe, tmp_path / "a", pos, k, v, q, parts)
    assert door[0] == 0
    fine(got, lse, q, k, v, rows, name)


def test_a_rounds_positions_through_the_requests_table_and_the_cards_pages(exe, tmp_path):
    g = torch.Generator().manual_seed(9)
    n, blocks_there = 16, 900
    r2t = torch.zeros((3, 1300), dtype=torch.int32)
    order = torch.randperm(blocks_there * 4 // 64, generator=g)
    rows = (order[:, None] * 64 + torch.arange(64)).reshape(-1)[:3456].int()
    r2t[0, :1300], r2t[1, :640], r2t[1, 640:1280], r2t[2, :704] = rows[:1300], rows[:640], rows[1344:1984], rows[2048:2752]      # requests 0 and 1 begin with the same pages
    req = torch.tensor([0] * 5 + [1] * 6 + [2] * 5, dtype=torch.int64)                          # sessions do not begin where a tile does
    ln = torch.tensor([1300, 1299, 1298, 1297, 0, 1200, 1199, 1198, 1197, 1196, 1195, 700, 699, 698, 3, 696], dtype=torch.int32)
    pos = picks(n, 18, 1280, 0.9, g)
    page = torch.full((blocks_there,), -1, dtype=torch.int32)
    slots = torch.randperm(1000, generator=g)[:blocks_there].int()
    held = torch.rand(blocks_there, generator=g) < 0.97                                          # a group without a page: its lanes are left out
    page[held] = slots[held]
    k, v, q = pool(4000, g), pool(4000, g), query(n, g)
    for parts, (a, b) in ((1, (ln, req)), (4, (ln.long(), req.int()))):
        got, lse, cells, door = run(exe, tmp_path / str(parts), pos, k, v, q, parts, a, b, r2t, page)
        assert door[0] == 0 and bool((cells[ln > 100] >= 0).any(1).all())
        fine(got, lse, q, k, v, cells, parts)
        assert bool((lse[4] == -float("inf")).all()) and not bool(got[4].any()), "a row that has ended"


def test_loud_scales_and_rows_outside_the_pool(exe, tmp_path):
    g = torch.Generator().manual_seed(4)
    k, v, q, pos = pool(800, g), pool(800, g, loud=True), query(8, g), picks(8, 12, 800, 0.7, g)
    got, lse, rows, _door = run(exe, tmp_path / "c", pos, k, v, q)
    fine(got, lse, q, k, v, rows, "loud")
    r2t = torch.arange(1200, dtype=torch.int32)[None].clone()
    r2t[0, 1000:1004], r2t[0, 1100:1104] = torch.arange(2 ** 31 - 8, 2 ** 31 - 4).int(), torch.arange(800, 804).int()        # behind the pool's last row
    pos[2, :4], pos[5, 4:6] = torch.arange(1000, 1004).int(), torch.arange(1101, 1103).int()
    for parts in (1, 3):
        got, lse, rows, door = run(exe, tmp_path / f"o{parts}", pos, k, v, q, parts, r2t=r2t)
        assert door[0] == 6 and door[2] == 2 and (door[3], door[5]) in ((800, 1100), (2 ** 31 - 8, 1000)) and door[4] == 0 and door[6] == oob_door.SRC_ID_UNION and "union" in oob_door.src_name(door[6])
        fine(got, lse, q, k, v, rows, "outside")


def test_lists_of_single_positions_and_a_table_that_is_too_small(exe, tmp_path):
    """The indexer picks whole groups of four, but nothing here takes that for granted; and what no longer fits the table is counted, not dropped in silence."""
    g = torch.Generator().manual_seed(2)
    k, v, q = pool(1600, g), pool(1600, g), query(8, g)
    base = torch.randperm(1600, generator=g)[:60]
    pos = torch.stack([torch.cat((base[torch.randperm(60, generator=g)], torch.randperm(1600, generator=g)[:7])) for _ in range(8)]).int()
    pos = torch.where(torch.rand(pos.shape, generator=g) < 0.1, torch.full_like(pos, -1), pos)
    pos = torch.stack([torch.cat((torch.unique(r[r >= 0]), torch.full((67,), -1, dtype=torch.int32)))[:67] for r in pos])          # (a row's own cells are distinct)
    got, lse, rows, door = run(exe, tmp_path / "s", pos, k, v, q, 2)
    assert door[0] == 0
    fine(got, lse, q, k, v, rows, "scattered")
    _got, _lse, _rows, door = run(exe, tmp_path / "t", pos, k, v, q, 1, bits=5)                  # 32 places for some 100 groups
    assert door[0] > 0 and door[3] == -2 and door[6] == oob_door.SRC_ID_UNION


#: (the source's words, what stands there instead), or several such pairs
FAULTS = {
    "the warp's first row for all": ("const int row = (q0 + 2 * lid) / G;", "const int row = q0 / G;"),
    "no mask": ("const bool c0 = (w0 >> row) & 1u,", "const bool c0 = true,"),
    "the group's first cell for all": ("return g4[c >> 2].base >= 0 ? g4[c >> 2].want >> (8 * (c & 3)) : 0u;", "return g4[c >> 2].base >= 0 ? g4[c >> 2].want : 0u;"),
    "a chunk's dims twice": ("decode_v_pair(r[2], s01, even[1], odd[1]);", "decode_v_pair(r[0], s01, even[1], odd[1]);"),
    "p of the neighbour cell": ("lid * 8 + (gid >> 1);", "(lid ^ 1) * 8 + (gid >> 1);"),
    "K's scale left out": ("score[2] = fmaf(s1, acc[2], score[2]);", "score[2] = fmaf(s0, acc[2], score[2]);"),
    "the warp's first row for all its query heads": ("(size_t) (tile * RT + (q0 + r) / G) * KVH * G", "(size_t) (tile * RT + q0 / G) * KVH * G"),
    "the stage is not waited for": ("        cp_wait<0>();\n        __syncthreads();                                                                        // the stage's cells are in",
                                    "        __syncthreads();                                                                        // the stage's cells are in"),
    "the next stage written over this one": ("Stage& D = S.stage[s & 1];\n        for (int i = t; i < STAGE * 16 * 2;", "Stage& D = S.stage[0 * s];\n        for (int i = t; i < STAGE * 16 * 2;"),
    "a tile skipped that a row wanted": ("(0x01010101u << (q0 / G)) | (0x01010101u << ((q0 + 7) / G));", "(0x01010101u << (q0 / G));"),
    "a group entered twice": ("if (there == NOBODY || there == name) break;", "if (there == NOBODY) break;"),
    "a cell's row forgotten": ("want |= 1u << (8 * (at[f] & 3) + r8);", "want |= 1u << (8 * (at[f] & 3));"),
    "every part takes every group": ("if ((int) (x >> 32) != part) continue;", "if ((int) (x >> 32) != part && part > 9) continue;"),
    "every row's groups are the first row's": ("if (here && e < r8 && word_at(a.req, tile * RT + e, a.req8) == line) who = e;", "if (here) who = 0;"),
    "a row that has ended": (("if (at[e] < 0 || at[e] >= len) continue;", "if (at[e] < 0) continue;"), ("at[f] < len && ", "")),
    "the last groups of a stage left standing": ("if (i >= n) { g = Group{-1, 0u}; continue; }", "if (i >= n) { g = Group{0, 0xffffffffu}; continue; }"),
    "the other K/V head's scales": ("a.row_bytes + KVH * HD + kvh * 8", "a.row_bytes + KVH * HD"),
    "a part's weight of its neighbour": ("const float w = __shfl_sync(0xffffffffu, have, p & 31);", "const float w = __shfl_sync(0xffffffffu, have, (p + 1) & 31);"),
    "parts behind the first twelve left out": ("p0 += AT_ONCE) {", "p0 += 1000) {"),
}


def round_of(case, g):
    """A round of three requests whose sessions do not begin where a tile does, one of its rows behind the end of its request; ``case`` 1: one request, more parts than the merge has in flight."""
    n, blocks, parts = ((16, 14, 2), (8, 20, 15))[case]
    r2t = torch.stack([(torch.randperm(20, generator=g)[:, None] * 64 + torch.arange(64)).reshape(-1)[:1024] for _ in range(3)]).int()
    req = torch.tensor([0] * 5 + [1] * 6 + [2] * 5, dtype=torch.int64) if case == 0 else torch.zeros(8, dtype=torch.int64)
    ln = torch.full((n,), 1024, dtype=torch.int64)
    ln[2] = 500
    return picks(n, blocks, 1024, 0.7, g), ln, req, r2t, parts


def test_the_round_the_faults_are_shown_on(exe, tmp_path):
    for case in (0, 1):
        g = torch.Generator().manual_seed(case)
        k, v, q, (pos, ln, req, r2t, parts) = pool(1280, g), pool(1280, g), query(16 - 8 * case, g), round_of(case, g)
        got, lse, rows, door = run(exe, tmp_path / str(case), pos, k, v, q, parts, ln, req, r2t)
        assert door[0] == 0
        fine(got, lse, q, k, v, rows, case)


@pytest.mark.parametrize("fault", FAULTS)
def test_planted_faults_show(tmp_path, fault):
    broken, worst = compiled(str(tmp_path), FAULTS[fault] if isinstance(FAULTS[fault][0], tuple) else [FAULTS[fault]]), []
    for case in (0, 1):
        g = torch.Generator().manual_seed(case)
        k, v, q, (pos, ln, req, r2t, parts) = pool(1280, g), pool(1280, g), query(16 - 8 * case, g), round_of(case, g)
        try:
            got, lse, rows, _door = run(broken, tmp_path / str(case), pos, k, v, q, parts, ln, req, r2t, timeout=300)
            e, el = wrong(got, lse, *pr.reference(q, k, v, ROW, KV, rows, SCALE))
            worst.append(max(e / TOL, el / TOL_LSE))
        except (RuntimeError, AssertionError):                                                  # the bench stopped it, or it loaded something other than every cell once
            worst.append(float("inf"))
    assert max(worst) > 5, (fault, worst)


def test_the_wrapper_asks_for_what_fits():
    cuda = torch.device("cuda", 0)
    assert un.unfit(torch.device("cpu"), 24, 2, 256, 528, 2051) and un.unfit(cuda, 24, 2, 128, 528, 2051) and un.unfit(cuda, 27, 3, 256, 800, 2051) and un.unfit(cuda, 24, 2, 256, 520, 2051)
    assert "table" in un.unfit(cuda, 24, 2, 256, 528, 50000)                                       # (more than 128 parts)
    assert un.tiles_of(11) == 2 and un.tiles_of(64) == 8
    part, lse = un.scratch(11, 24, 3, "cpu")
    assert tuple(part.shape) == (33, 24, 256) and tuple(lse.shape) == (33, 24) and part.dtype == lse.dtype == torch.float32
