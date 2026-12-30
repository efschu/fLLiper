# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-LEND-SPANS): a loan of the 5090's expert rows asks for the areas it holds from the ranges in front of the row cuts, not cell by cell.

Start 16g, 24.12.2026: a loan of six levels (760 MiB, 380 pages) stood 186 ms on the scheduler thread, 26 of them in the driver and 87 in the Python around its 192 calls: for every step of the search for the level the
hold ends at and for every allocation two lists of a hundred cells were subtracted, and the second one was sorted anew for every cell of the first. Same areas, same calls to the saver; what changes is the time.

The reference here is the arithmetic of before, written down again."""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_roomalias_arena_1111 as T  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

G = 2 << 20
FIELDS = (("w13", 1638400), ("w2", 819200), ("s13", 204800), ("s2", 102400))      # 2 764 800 bytes an expert, the Qwen's


def _minus_before(a, b):
    out = []
    for lo, hi in sorted(tuple(r) for r in a):
        cur = int(lo)
        for blo, bhi in sorted(tuple(r) for r in b):
            if int(bhi) <= cur:
                continue
            if int(blo) >= hi:
                break
            if cur < int(blo):
                out.append((cur, int(blo)))
            cur = max(cur, int(bhi))
            if cur >= hi:
                break
        if cur < hi:
            out.append((cur, int(hi)))
    return tuple(out)


def _gone_before(a, size, ms, k_hi, k_lo):
    return ke._ra_fuse(_minus_before(a._plan(size, ms, k_hi), a._plan(size, ms, k_lo)))


def _hold_before(a, k):
    """ArenaRows._alias_hold_by_level as it stood until 24.12.2026, through the cells of both levels at every step."""
    k, top, left, floor = int(k), int(a.rows_on), int(a.alias_budget), a._alias_floor_bytes()

    def band(m):
        out = []
        for b, size, ms in a._allocs:
            areas = _gone_before(a, size, ms, k + m, k)
            out.append((int(b), tuple(r for r in areas if r[1] - r[0] >= floor) if floor else areas))
        return out

    def nbytes(bd):
        return sum(hi - lo for _b, rs in bd for lo, hi in rs)

    lo_m, hi_m = 0, top - k
    if nbytes(band(hi_m)) <= left:
        lo_m = hi_m
    else:
        while hi_m - lo_m > 1:
            mid = (lo_m + hi_m) // 2
            if nbytes(band(mid)) <= left:
                lo_m = mid
            else:
                hi_m = mid
    hold, added = {}, []
    for b, areas in (band(lo_m) if lo_m > 0 else []):
        keep = list(a._alias_hold.get(b, ())) + [(int(lo), int(hi)) for lo, hi in areas]
        added += [(b + int(lo), int(hi) - int(lo)) for lo, hi in areas]
        if keep:
            hold[b] = tuple(sorted(keep))
    for b, hs in a._alias_hold.items():
        hold.setdefault(int(b), tuple(hs))
    return hold, added, []


def _cells(rnd, n, top=400):
    pts = sorted(rnd.sample(range(top), 2 * n))
    out = [(pts[2 * i], pts[2 * i + 1]) for i in range(n)]
    if rnd.random() < 0.5:                                              # neighbours that touch
        out = [(lo, m) for lo, hi in out for m in [(lo + hi) // 2] if m > lo] + [((lo + hi) // 2, hi) for lo, hi in out]
    rnd.shuffle(out)
    return out


def test_the_difference_is_the_one_of_before():
    rnd = random.Random(1224)
    for _ in range(3000):
        a, b = _cells(rnd, rnd.randint(0, 9)), _cells(rnd, rnd.randint(0, 9))
        assert ke._ra_minus(a, b) == _minus_before(a, b), (a, b)
    assert ke._ra_minus([(0, 10)], []) == ((0, 10),) and ke._ra_minus([], [(0, 10)]) == () and ke._ra_minus([(0, 10), (10, 20)], [(5, 15)]) == ((0, 5), (15, 20))


class _Saver:
    def __init__(self):
        self.calls = []

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return 0

    def info(self, ptr):
        return None


def _arena(monkeypatch, tensors, slots, granule=G, maxreq=0, seed=7):
    mod, holder = T._alias_mod()
    holder["maxreq"] = maxreq
    T._install(monkeypatch, "flliper.srt.formhp_room_alias", mod)
    pm, _st = T._pfpool_mod()
    T._install(monkeypatch, "flliper.srt.formhp_pfpool", pm)
    a = ke.ArenaRows(tensors, slots, granule, _Saver())
    rnd = random.Random(seed)
    a.set_ladder({l: sorted(rnd.random() for _ in range(n)) for l, n in a.layer_rows.items()})
    return a


def _qwen(monkeypatch, **k):
    """48 layers of 95 to 129 rows with four rows of room behind them, every field an allocation of its own."""
    rnd, ts, ptr = random.Random(3), [], 1 << 40
    for l in range(48):
        rows = rnd.randint(95, 129) if l else 129
        for n, rb in FIELDS:
            size = -(-(rows + 4) * rb // G) * G
            ts.append(ke._RowTensor(l, n, ptr, V.RowTensorGeom(f"L{l}.{n}", rows + 4, rows, rb, size), True))
            ptr += size + (64 << 20)
    return _arena(monkeypatch, ts, 129, **k)


def test_the_areas_are_the_same_for_any_arena(monkeypatch):
    """One to four fields in an allocation, at offsets, with paddings of their own and slack behind them, granules smaller and larger than a row."""
    rnd = random.Random(24)
    seen = 0
    for n in range(60):
        g, ts, ptr = rnd.choice((64, 100, 1000)), [], 1 << 20
        for l in range(4):
            rows, off, fields = rnd.randint(8, 20), 0, []
            for i in range(rnd.randint(1, 4)):
                rb = rnd.choice((30, 64, 100, 250))
                off = V.align_up(off, g) if rnd.random() < 0.7 else off
                pad = rnd.choice((0, 0, g, 2 * g))
                fields.append((f"f{i}", rb, off, pad))
                off += rows * rb + pad
            size = off + rnd.choice((0, 7, 3 * g))
            for name, rb, o, pad in fields:
                ts.append(ke._RowTensor(l, name, ptr + o, V.RowTensorGeom(f"L{l}.{name}", rows, rows, rb, size), True, "", o, pad))
            ptr += size + (1 << 20)
        a = _arena(monkeypatch, ts, 20, granule=g, seed=n)
        for _ in range(12):
            k_lo = rnd.randint(0, 19)
            k_hi = rnd.randint(k_lo, 20)
            for _b, size, ms in a._allocs:
                got = a._gone(size, ms, k_hi, a._keep(size, ms, k_lo))
                assert got == _gone_before(a, size, ms, k_hi, k_lo)
                seen += bool(got)
    assert seen > 500


@pytest.mark.parametrize("levels, budget_mib, floor_mib", [(6, 700, 0), (6, 300, 0), (12, 1500, 64), (36, 1500, 0), (36, 9000, 16), (24, 1, 0)])
def test_a_loan_holds_the_same_levels_and_tells_the_saver_the_same_plans(monkeypatch, levels, budget_mib, floor_mib):
    """The whole of it on an arena of the Qwen's size, twice in a row (the second loan stands on the first one's hold), the way of before beside it: same levels, same areas, every call to the saver the same."""
    a = _qwen(monkeypatch, maxreq=floor_mib << 20)
    for _loan in range(2):
        k = a.rows_on - levels
        a.alias_budget = budget_mib << 20
        hold, added, removed = _hold_before(a, k)
        plans = [(b, ke._ra_merge(a._plan(size, ms, k), hold[b]) if hold.get(b) else a._plan(size, ms, k)) for b, size, ms in a._allocs]
        assert a._alias_hold_by_level(k) == (hold, added, removed)
        a.spans.calls.clear()
        assert a.set_rows(k) == 0
        assert a.spans.calls == plans and len(plans) == 192 and a._alias_hold == hold
        held = sum(n for _b, n in added)
        if budget_mib > 1 and floor_mib < 64:
            assert 0 < held <= budget_mib << 20
        else:                                                           # less than a level, or no area as large as the largest request a pool has made
            assert held == 0


def test_no_step_of_the_search_goes_through_the_cells(monkeypatch):
    """Counted, not timed: the cells of a level are made once an allocation, for the plan the saver gets."""
    a = _qwen(monkeypatch)
    a.alias_budget = 1500 << 20
    assert a.set_rows(a.rows_on - 6) == 0
    a.alias_budget = 1500 << 20                                         # (a loan asks for its own)
    made, asked, real, gone = [], [], ke._alloc_spans, ke.ArenaRows._gone
    monkeypatch.setattr(ke, "_alloc_spans", lambda *x: made.append(1) or real(*x))
    monkeypatch.setattr(ke.ArenaRows, "_gone", lambda self, *x: asked.append(1) or gone(self, *x))
    assert a.set_rows(a.rows_on - 36) == 0
    assert len(made) == 192 and len(asked) >= 4 * 192                   # several steps of the search, none of them through the cells
