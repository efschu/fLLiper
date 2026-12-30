# SPDX-License-Identifier: Apache-2.0
"""formhp-idxsplit-1104 (H2, ``FLLIPER_QSA_INDEXER_SPLIT``; D2a-2 of forward-paketplan-v8-1104, decode-langkontext-1104 §3/§5 H2),
CPU tests.

Grid rows x split, each CTA strides over the row's LIVE key groups (bounded by context_len inside the kernel) instead of rows x
ceil(max_pages / sub_pages) = rows x 4096 CTAs at the 1M page-table width. The index arithmetic of both TileLang kernels is modelled in
Python (same formulas, CTA by CTA) and must write every position < context_len exactly once and nothing past it, from the same
sub-pages, for every page size, length and split. Mutants (danger direction: positions inside the length left unwritten -> the bounded
top-k reads garbage -> Fehltoken): a floor instead of a ceil in the stride, a dropped sub-page guard, an uncapped split.
The bitwise GPU check (split kernel vs the old grid) is test/registered/kernel/qsa/test_qsa_indexer_d2a_gpu_1104.py.

CPU only (CUDA_VISIBLE_DEVICES=), plain pytest, never -n.
"""

from __future__ import annotations

import inspect
import os
import re
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.layers.attention.qsa import indexer_effect as ie  # noqa: E402
from flliper.srt.layers.attention.qsa import mqa  # noqa: E402
from flliper.srt.layers.attention.qsa import qsa_indexer as qi  # noqa: E402
from flliper.srt.layers.attention.qsa.kernel import qsa_fast_topk  # noqa: E402

POISONS = (float("inf"), float("nan"), 3.0e38)
_getsource = inspect.getsource


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("FLLIPER_QSA_INDEXER_NOFILL", "FLLIPER_QSA_INDEXER_ROPE_NOSYNC", "FLLIPER_QSA_INDEXER_SPLIT", "FLLIPER_QSA_TOPK_SORTED",
              "FLLIPER_ATTN_SAME_KERNEL"):
        monkeypatch.delenv(k, raising=False)
    ie.reset_for_tests()
    fe.reset_for_tests()
    yield
    ie.reset_for_tests()
    fe.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------- H2 grid

def test_switch_default_auto():
    assert ie.split_spec() == "auto"


def test_resolve_split_auto_pin_cap_off(monkeypatch):
    assert ie.resolve_split(8, 4096, 170) == 85        # ceil(4 x 170 / 8)
    assert ie.resolve_split(48, 4096, 170) == 15       # bs6 verify
    assert ie.resolve_split(48, 4, 170) == 4           # never more CTAs than groups the table holds
    assert ie.resolve_split(5000, 4096, 170) == 1
    assert ie.resolve_split(8, 4096, None) == 85       # no device properties: the 5090's 170
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "7")
    assert ie.resolve_split(48, 4096, 170) == 7
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "0")
    assert ie.resolve_split(48, 4096, 170) == 0


def test_decode_grid_ctas(monkeypatch):
    monkeypatch.setattr(mqa, "_sm_count", lambda device: 170)
    assert mqa.decode_grid(48, 16384, 16, "cuda:0") == (15, 48 * 15)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "off")
    assert mqa.decode_grid(48, 16384, 16, "cuda:0") == (0, 48 * 4096)   # the old grid at the 1M width


def _ceildiv(a, b):
    return -(-a // b)


def _written_old(ctx, max_pages, ps, gpc=1, drop_subpage_guard=False):
    """Model of _tilelang_qsa_mqa_decode_kernel: (positions written, sub-pages loaded) for one row."""
    G, sub = 64, 64 // ps
    wrote, loaded = [], set()
    for gb in range(_ceildiv(_ceildiv(max_pages, sub), gpc)):
        for gi in range(gpc):
            group = gb * gpc + gi
            if group * G < ctx:
                for sp in range(sub):
                    if drop_subpage_guard or (group * sub + sp) * ps < ctx:
                        loaded.add(group * sub + sp)
                for t in range(G):
                    p = group * G + t
                    if p < ctx:
                        wrote.append(p)
    return wrote, loaded


def _written_split(ctx, split, ps, floor_stride=False, drop_subpage_guard=False):
    """Model of _tilelang_qsa_mqa_decode_split_kernel, CTA by CTA (same formulas as the kernel)."""
    G, sub = 64, 64 // ps
    live = _ceildiv(max(ctx, 0), G)
    stride = (live // split) if floor_stride else _ceildiv(live, split)
    wrote, loaded = [], set()
    for sx in range(split):
        first = sx * stride
        n = max(0, min(stride, live - first))
        for gi in range(n):
            group = first + gi
            for sp in range(sub):
                if drop_subpage_guard or (group * sub + sp) * ps < ctx:
                    loaded.add(group * sub + sp)
            for t in range(G):
                p = group * G + t
                if p < ctx:
                    wrote.append(p)
    return wrote, loaded


@pytest.mark.parametrize("ps", [8, 16, 32, 64])
def test_split_grid_writes_every_live_position_once_and_nothing_past(ps):
    max_pages = 40
    full = max_pages * ps
    for ctx in sorted({0, 1, ps - 1, ps, 63, 64, 65, 127, 128, 129, full - 1, full, 333 % full, 1000 % full}):
        want = list(range(ctx))
        old, old_loaded = _written_old(ctx, max_pages, ps)
        assert sorted(old) == want
        for split in (1, 2, 3, 5, 7, 16, _ceildiv(max_pages, 64 // ps)):
            got, loaded = _written_split(ctx, split, ps)
            assert sorted(got) == want, (ps, ctx, split)            # every position < ctx written ...
            assert len(got) == len(set(got))                         # ... exactly once
            assert loaded == old_loaded                              # the same sub-pages feed the same groups
            assert all(i < max_pages for i in loaded)                # never a page-table column past the table


def test_mutant_floor_stride_drops_groups():
    """Mutant: stride = floor(live / split) leaves the last live groups to no CTA -> unwritten logits inside the length -> the
    bounded top-k reads garbage there (Fehltoken)."""
    got, _ = _written_split(65 * 64 + 7, 4, 16, floor_stride=True)
    assert sorted(got) != list(range(65 * 64 + 7))


def test_mutant_dropped_subpage_guard_reads_past_the_table():
    """Mutant: without the per-sub-page guard a partial last group loads page-table columns past the row's live pages -- and in a
    table whose width is not a multiple of the sub-pages (38 pages, 4 per group) past the table itself (an out-of-range PageTable
    read; stale page ids -> another request's keys in k_shared)."""
    ctx = 37 * 16 + 1                                   # live pages 0..37
    _, guarded = _written_split(ctx, 3, 16)
    _, mutant = _written_split(ctx, 3, 16, drop_subpage_guard=True)
    assert max(guarded) == 37
    assert max(mutant) >= 38


def _kernel_exprs():
    """The split kernel's OWN index formulas, read from its source (review d2a-review-1104 FIX 1: a Python model with formulas of its
    own let the mutants ``first = sx * stride + 1`` and ``group = first + gi * 2`` survive). Returns the right-hand sides of
    live_groups / stride / first / n_groups / group / position and the two guard conditions, evaluated below CTA by CTA."""
    body = inspect.getsource(mqa).split("def _tilelang_qsa_mqa_decode_split_kernel(")[1].split("def _split_tag(")[0]
    body = body.split("@T.prim_func")[1]

    def rhs(name):
        m = re.search(rf"^\s*{name} = (.+)$", body, re.M)
        assert m, name
        return m.group(1).strip()

    ex = {n: rhs(n) for n in ("live_groups", "stride", "first", "n_groups", "group", "position")}
    conds = [ln.strip()[3:-1] for ln in body.splitlines() if ln.strip().startswith("if ") and ln.strip().endswith(":")]
    load = [c for c in conds if "sp" in c and "page_size" in c]
    write = [c for c in conds if c.startswith("position")]
    assert len(load) == 1 and len(write) == 1, conds
    ex["load"], ex["write"] = load[0], write[0]
    # review Nachtrag 05.11. (mutants R9..R12 survived): the loop bounds, the grid's split dim and the page-table column are read
    # from the source as well -- the walk below iterates exactly what the kernel iterates
    grid = re.search(r"with T\.Kernel\(batch, (.+?), threads=threads\) as \(bx, sx\):", body)
    pipe = re.search(r"for gi in T\.Pipelined\((.+?), num_stages=num_stages\):", body)
    subs = re.search(r"for sp in range\((.+?)\):", body)
    col = re.search(r"PageTable\[bx, (.+?)\],", body)
    tok = re.search(r"for token in T\.Parallel\((.+?)\):", body)
    assert grid and pipe and subs and col and tok, (grid, pipe, subs, col, tok)
    ex["grid_split"], ex["n_iter"], ex["n_sub"], ex["col"], ex["n_tok"] = (grid.group(1), pipe.group(1), subs.group(1), col.group(1),
                                                                          tok.group(1))
    return ex


def _written_by_source(ctx, split, ps):
    """Walk the grid with the kernel's own formulas: (positions written, page-table columns loaded) for one row."""
    ex = _kernel_exprs()
    code = {k: compile(v, k, "eval") for k, v in ex.items()}
    T = SimpleNamespace(ceildiv=lambda a, b: -(-a // b), max=max, min=min)
    env = {"T": T, "GROUP": 64, "sub_pages": 64 // ps, "page_size": ps, "context_len": ctx, "split": split}
    env["live_groups"] = eval(code["live_groups"], env)
    env["stride"] = eval(code["stride"], env)
    wrote, loaded = [], set()
    for sx in range(eval(code["grid_split"], env)):
        env["sx"] = sx
        env["first"] = eval(code["first"], env)
        env["n_groups"] = eval(code["n_groups"], env)
        for gi in range(max(0, eval(code["n_iter"], env))):
            env["gi"] = gi
            env["group"] = eval(code["group"], env)
            for sp in range(eval(code["n_sub"], env)):
                env["sp"] = sp
                if eval(code["load"], env):
                    loaded.add(eval(code["col"], env))
            for token in range(eval(code["n_tok"], env)):
                env["token"] = token
                env["position"] = eval(code["position"], env)
                if eval(code["write"], env):
                    wrote.append(env["position"])
    return wrote, loaded


@pytest.mark.parametrize("ps", [8, 16, 64])
def test_split_kernel_source_formulas_write_every_live_position_once(ps):
    """The kernel's source formulas (not a re-implementation) write every position < ctx exactly once, from the same page-table
    columns as the old full-width grid, never past the table."""
    max_pages = 40
    full = max_pages * ps
    for ctx in sorted({0, 1, ps, 63, 64, 65, 129, full - 1, full, 777 % full}):
        _, old_loaded = _written_old(ctx, max_pages, ps)
        for split in (1, 2, 3, 7, _ceildiv(max_pages, 64 // ps)):
            got, loaded = _written_by_source(ctx, split, ps)
            assert sorted(got) == list(range(ctx)), (ps, ctx, split)
            assert len(got) == len(set(got))
            assert loaded == old_loaded and all(i < max_pages for i in loaded)


@pytest.mark.parametrize("old,new", [
    ("first = sx * stride", "first = sx * stride + 1"),            # review mutant R5: group 0 owned by no CTA
    ("group = first + gi", "group = first + gi * 2"),              # review mutant R6: gaps and doubles
    ("stride = T.ceildiv(live_groups, split)", "stride = live_groups // split"),   # R7: floor stride
    ("for gi in T.Pipelined(n_groups, num_stages=num_stages):\n                    group = first + gi",
     "for gi in T.Pipelined(n_groups - 1, num_stages=num_stages):\n                    group = first + gi"),   # R9: last group
    ("with T.Kernel(batch, split, threads=threads) as (bx, sx):",
     "with T.Kernel(batch, split - 1, threads=threads) as (bx, sx):"),                                     # R10: last CTA
    ("PageTable[bx, group * sub_pages + sp],", "PageTable[bx, group * sub_pages + sp + 1],"),              # R11: wrong page
    ("for sp in range(sub_pages):\n                        if (group * sub_pages + sp) * page_size < context_len:",
     "for sp in range(sub_pages - 1):\n                        if (group * sub_pages + sp) * page_size < context_len:"),  # R12
])
def test_review_mutants_turn_the_source_walk_red(monkeypatch, old, new):
    """The source-driven walk sees the review's surviving mutants (danger direction: positions < len unwritten -> the bounded top-k
    reads garbage -> Fehltoken)."""
    src = inspect.getsource(mqa)
    assert src.count(old) >= 1
    monkeypatch.setattr(inspect, "getsource", lambda obj: src.replace(old, new) if obj is mqa else _getsource(obj))
    bad = False
    for ctx, split in ((65 * 64 + 7, 4), (640, 3), (64 * 9, 2), (64 * 9 + 17, 3)):
        got, loaded = _written_by_source(ctx, split, 16)
        _, old_loaded = _written_old(ctx, 300, 16)
        bad |= sorted(got) != list(range(ctx)) or loaded != old_loaded    # a wrong / missing page = wrong keys in k_shared
    assert bad


def test_split_kernel_source_keeps_the_write_and_load_guards():
    src = inspect.getsource(mqa)
    body = src.split("def _tilelang_qsa_mqa_decode_split_kernel(")[1].split("def _split_tag(")[0]
    assert "live_groups = T.ceildiv(T.max(context_len, 0), GROUP)" in body
    assert "stride = T.ceildiv(live_groups, split)" in body
    assert "n_groups = T.max(0, T.min(stride, live_groups - first))" in body
    assert "first = sx * stride\n" in body and "group = first + gi\n" in body
    assert "if (group * sub_pages + sp) * page_size < context_len:" in body
    assert "if position < context_len:" in body
    # the per-group arithmetic is the old kernel's, token for token
    old = src.split("def _tilelang_qsa_mqa_decode_kernel(")[1].split("def _tilelang_qsa_mqa_decode_split_kernel(")[0]
    for line in ("policy=T.GemmWarpPolicy.FullCol", "scores[token, head] = T.max(scores[token, head], 0.0)",
                 "T.reduce_sum(scores, reduced, dim=1, clear=True)", "Logits[bx, position] = reduced[token] / Scale"):
        assert line in old and line in body


def test_split_tag_is_kept_for_the_process():
    a = mqa._split_tag(5, "cpu")
    b = mqa._split_tag(5, "cpu")
    assert a is b and a.shape == (5,) and a.dtype == torch.int32
