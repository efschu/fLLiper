# SPDX-License-Identifier: Apache-2.0
"""formhp-idxgroup-1105 (H3, ``FLLIPER_QSA_INDEXER_GROUPED``; D2a-3 of forward-paketplan-v8-1104, interface),
CPU tests.

The verify rows of one request share one CTA row of the decode MQA grid: request r owns rows qo_indptr[r] .. qo_indptr[r+1]-1 (<= the
constexpr bucket max_q), each K tile is read once per request. Pinned here:

* the grouped kernel's OWN index formulas (read from its source and walked CTA by CTA, ragged layouts included): every row writes
  exactly its positions < its own length, once, nothing past it, no row of another request, page-table columns only from the
  request's first row and only below the request's longest row;
* the verify layout: the metadata's (M6 RaggedVerifyLayout) wins, today's uniform bs x k is derived from host ints only, anything
  else -> no grouping;
* the routing: select_decode_tokens forwards the layout; the per-row callers keep their old signature.

Danger direction (plan v8: "falsche Top-k-Auswahl, also Fehltoken"): mutants -- ctx from the first row only, the write bounded by the
request's longest row, the request-row guard dropped, the page table read at another row -- must turn the walk red.

The bit/ulp comparison against the per-row split kernel and the graph replay are test/registered/kernel/qsa/
test_qsa_indexer_grouped_gpu_1105.py. CPU only (CUDA_VISIBLE_DEVICES=), plain pytest, never -n.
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

_getsource = inspect.getsource


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("FLLIPER_QSA_INDEXER_NOFILL", "FLLIPER_QSA_INDEXER_SPLIT", "FLLIPER_QSA_INDEXER_GROUPED", "FLLIPER_QSA_TOPK_SORTED",
              "FLLIPER_ATTN_SAME_KERNEL"):
        monkeypatch.delenv(k, raising=False)
    ie.reset_for_tests()
    fe.reset_for_tests()
    yield
    ie.reset_for_tests()
    fe.reset_for_tests()


# ------------------------------------------------------------------------------------------------- the kernel's own formulas

def _body(src=None):
    src = src if src is not None else inspect.getsource(mqa)
    body = src.split("def _tilelang_qsa_mqa_decode_grouped_kernel(")[1].split("def _split_tag(")[0]
    return body.split("@T.prim_func")[1]


def _exprs():
    body = _body()

    def rhs(name):
        m = re.search(rf"^\s*{name} = (.+)$", body, re.M)
        assert m, name
        return m.group(1).strip()

    ex = {n: rhs(n) for n in ("q0", "nq", "live_groups", "stride", "first", "n_groups", "group", "position")}
    upd = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("ctx_max = T.max(ctx_max")]
    assert len(upd) == 1, upd
    ex["ctx_upd"] = upd[0].split("=", 1)[1].strip()
    table = re.search(r"PageTable\[(.+?), .+?\],", body)
    assert table, "page-table read"
    ex["table_row"] = table.group(1).strip()
    conds = [ln.strip()[3:-1] for ln in body.splitlines() if ln.strip().startswith("if ") and ln.strip().endswith(":")]
    load = [c for c in conds if "sp" in c and "page_size" in c]
    writes = [c for c in conds if c not in load]
    assert len(load) == 1 and len(writes) == 2, conds
    ex["load"], ex["w_row"], ex["w_pos"] = load[0], writes[0], writes[1]
    wr = re.search(r"Logits\[(.+?), position\] = reduced\[token, qi\]", body)
    assert wr, "logit write"
    ex["w_target"] = wr.group(1).strip()
    # review Nachtrag 05.11. (structure mutants G8..G10 survived): grid dims, loop bounds and the page-table column come from the
    # source as well -- the walk iterates exactly what the kernel iterates
    grid = re.search(r"with T\.Kernel\((.+?), (.+?), threads=threads\) as \(rx, sx\):", body)
    ser = re.search(r"for qi in T\.serial\((.+?)\):", body)
    pipe = re.search(r"for gi in T\.Pipelined\((.+?), num_stages=num_stages\):", body)
    subs = re.search(r"for sp in range\((.+?)\):", body)
    par = re.search(r"for token, qi in T\.Parallel\((.+?), (.+?)\):", body)
    col = re.search(r"PageTable\[.+?, (.+?)\],", body)
    assert grid and ser and pipe and subs and par and col, (grid, ser, pipe, subs, par, col)
    ex.update(grid_req=grid.group(1), grid_split=grid.group(2), n_ser=ser.group(1), n_iter=pipe.group(1), n_sub=subs.group(1),
              n_tok=par.group(1), n_q=par.group(2), col=col.group(1))
    return ex


class _Idx:
    """list with the kernel's index semantics: CL[i] with i in range (the kernel reads are clamped / guarded)."""

    def __init__(self, vals):
        self.v = list(vals)

    def __getitem__(self, i):
        assert 0 <= i < len(self.v), ("out-of-range read", i, len(self.v))
        return self.v[i]


def _walk(qo, lens, split, ps, max_q, max_pages):
    """CTA-by-CTA walk with the source formulas: {row: [positions written]}, {request: (table rows read, columns loaded)}."""
    ex = _exprs()
    code = {k: compile(v, k, "eval") for k, v in ex.items()}
    T = SimpleNamespace(ceildiv=lambda a, b: -(-a // b), max=max, min=min,
                        if_then_else=lambda c, a, b: a if c else b)
    rows = len(lens)
    wrote = {r: [] for r in range(rows)}
    reads = {}
    genv = {"T": T, "GROUP": 64, "sub_pages": 64 // ps, "page_size": ps, "split": split, "rows": rows, "max_q": max_q,
            "reqs1": len(qo)}
    for rx in range(eval(code["grid_req"], genv)):
        for sx in range(eval(code["grid_split"], genv)):
            env = dict(genv, QoIndptr=_Idx(qo), ContextLens=_Idx(lens), rx=rx, sx=sx)
            env["q0"] = eval(code["q0"], env)
            env["nq"] = eval(code["nq"], env)
            ctx_max = 0
            for q in range(eval(code["n_ser"], env)):
                env["qi"], env["ctx_max"] = q, ctx_max
                # T.if_then_else evaluates both branches: the guarded read must stay in range for every qi
                ctx_max = eval(code["ctx_upd"], env)
            env["ctx_max"] = ctx_max
            for n in ("live_groups", "stride", "first", "n_groups"):
                env[n] = eval(code[n], env)
            trows, cols = reads.setdefault(rx, (set(), set()))
            for gi in range(max(0, eval(code["n_iter"], env))):
                env["gi"] = gi
                env["group"] = eval(code["group"], env)
                for sp in range(eval(code["n_sub"], env)):
                    env["sp"] = sp
                    if eval(code["load"], env):
                        trows.add(eval(code["table_row"], env))
                        col = eval(code["col"], env)
                        assert col < max_pages, "page-table column past the table"
                        cols.add(col)
                for token in range(eval(code["n_tok"], env)):
                    for q in range(eval(code["n_q"], env)):
                        env["token"], env["qi"] = token, q
                        env["position"] = eval(code["position"], env)
                        if eval(code["w_row"], env) and eval(code["w_pos"], env):
                            wrote[eval(code["w_target"], env)].append(env["position"])
    return wrote, reads


def _layout(verify_lens, prefixes, ratio=4, pad_rows=0):
    """qo_indptr + per-row compressed lengths of a verify layout (row j of request r sees prefix + 1 + j tokens)."""
    qo, lens = [0], []
    for n, p in zip(verify_lens, prefixes):
        lens += [(p + 1 + j) // ratio for j in range(n)]
        qo.append(qo[-1] + n)
    lens += [0] * pad_rows                       # bucket padding rows (graph tail rows: seq_len 1 -> compressed 0)
    return qo, lens


CASES = [
    ([8, 8, 8], [0, 255, 4000], 16, 8),           # today's uniform verify, a short / a 1-group / a deep request
    ([8], [2559 * 4], 16, 8),                     # bs1, last rows cross a group boundary
    ([1, 8, 3, 5, 2, 8], [17, 900, 63 * 4, 64 * 4 - 3, 0, 2000], 16, 8),   # M6 ragged
    ([2, 2, 1], [127 * 4, 3, 64 * 4 * 3], 64, 2),  # bucket 2, page size 64
    ([4, 3], [33, 640], 8, 4),
]


@pytest.mark.parametrize("verify_lens,prefixes,ps,max_q", CASES)
@pytest.mark.parametrize("split", [1, 2, 5])
def test_grouped_formulas_write_each_row_exactly_its_own_positions(verify_lens, prefixes, ps, max_q, split):
    max_pages = 4096 // ps * 4
    qo, lens = _layout(verify_lens, prefixes, pad_rows=3)
    wrote, reads = _walk(qo, lens, split, ps, max_q, max_pages)
    for r in range(len(lens)):
        assert sorted(wrote[r]) == list(range(lens[r])), (r, lens[r])      # every position < the row's own length, once
        assert len(wrote[r]) == len(set(wrote[r]))
    for rx in range(len(qo) - 1):
        trows, cols = reads.get(rx, (set(), set()))
        n = qo[rx + 1] - qo[rx]
        need = max(lens[qo[rx]:qo[rx + 1]] or [0])
        assert trows <= {qo[rx]}                                           # the request's first row's page table only
        assert cols == {c for c in range(-(-need // ps))}                  # exactly the pages of its longest row
        assert n <= max_q


def _mutated(monkeypatch, old, new):
    src = inspect.getsource(mqa)
    assert src.count(old) == 1, old
    monkeypatch.setattr(inspect, "getsource", lambda obj: src.replace(old, new) if obj is mqa else _getsource(obj))


@pytest.mark.parametrize("old,new", [
    # ctx from the request's first row only: the later, longer rows lose their last positions (Fehltoken)
    ("ContextLens[T.min(q0 + qi, rows - 1)], 0))", "ContextLens[q0], 0))"),
    # the write bounded by the request's longest row instead of the row's own length (writes past a row's length)
    ("if position < ContextLens[q0 + qi]:", "if position < ctx_max:"),
    # the request-row guard dropped: the bucket's padding rows write into the next request's rows
    ("if qi < nq:", "if qi < max_q:"),
    # floor stride: groups owned by no CTA
    ("stride = T.ceildiv(live_groups, split)\n                first = sx * stride\n                n_groups = T.max(0, T.min(stride, live_groups - first))\n                T.copy(Q[q0 * heads",
     "stride = live_groups // split\n                first = sx * stride\n                n_groups = T.max(0, T.min(stride, live_groups - first))\n                T.copy(Q[q0 * heads"),
])
def test_mutants_turn_the_grouped_walk_red(monkeypatch, old, new):
    _mutated(monkeypatch, old, new)
    bad = False
    for verify_lens, prefixes, ps, max_q in CASES[:3]:
        qo, lens = _layout(verify_lens, prefixes, pad_rows=3)
        try:
            wrote, _ = _walk(qo, lens, 3, ps, max_q, 4096 // ps * 4)
        except (AssertionError, KeyError):
            bad = True
            continue
        bad |= any(sorted(wrote[r]) != list(range(lens[r])) for r in range(len(lens)))
    assert bad


@pytest.mark.parametrize("old,new", [
    ("with T.Kernel(reqs1 - 1, split, threads=threads) as (rx, sx):",
     "with T.Kernel(reqs1 - 2, split, threads=threads) as (rx, sx):"),                    # G8: the last request has no CTA row
    ("for qi in T.serial(max_q):", "for qi in T.serial(max_q - 1):"),                   # G9: ctx_max misses the last row
    ("for sp in range(sub_pages):\n                        if (group * sub_pages + sp) * page_size < ctx_max:",
     "for sp in range(sub_pages - 1):\n                        if (group * sub_pages + sp) * page_size < ctx_max:"),  # G10
    ("for gi in T.Pipelined(n_groups, num_stages=num_stages):\n                    group = first + gi\n                    # TileLang's pipeliner rejects dynamic loops around smem copies; unroll at the Python level.\n                    for sp in range(sub_pages):\n                        if (group * sub_pages + sp) * page_size < ctx_max:",
     "for gi in T.Pipelined(n_groups - 1, num_stages=num_stages):\n                    group = first + gi\n                    # TileLang's pipeliner rejects dynamic loops around smem copies; unroll at the Python level.\n                    for sp in range(sub_pages):\n                        if (group * sub_pages + sp) * page_size < ctx_max:"),
    ("with T.Kernel(reqs1 - 1, split, threads=threads)", "with T.Kernel(reqs1 - 1, split - 1, threads=threads)"),
    ("for token, qi in T.Parallel(GROUP, max_q):", "for token, qi in T.Parallel(GROUP, max_q - 1):"),
    ("PageTable[q0, group * sub_pages + sp],", "PageTable[q0, group * sub_pages + sp + 1],"),
])
def test_structure_mutants_turn_the_grouped_walk_red(monkeypatch, old, new):
    """Review Nachtrag 05.11.: grid / loop-bound / column mutants (G8..G10 and the like) are seen by the walk: missing positions,
    missing or wrong pages."""
    _mutated(monkeypatch, old, new)
    bad = False
    for verify_lens, prefixes, ps, max_q in CASES:
        qo, lens = _layout(verify_lens, prefixes, pad_rows=3)
        try:
            wrote, reads = _walk(qo, lens, 3, ps, max_q, 4096 // ps * 4)
        except (AssertionError, KeyError):
            bad = True
            continue
        bad |= any(sorted(wrote[r]) != list(range(lens[r])) for r in range(len(lens)))
        for rx in range(len(qo) - 1):
            need = max(lens[qo[rx]:qo[rx + 1]] or [0])
            bad |= reads.get(rx, (set(), set()))[1] != {c for c in range(-(-need // ps))}
    assert bad


def test_mutant_page_table_of_another_row_is_seen(monkeypatch):
    _mutated(monkeypatch, "PageTable[q0, group * sub_pages + sp]", "PageTable[q0 + 1, group * sub_pages + sp]")
    qo, lens = _layout([8, 8], [500, 900])
    _, reads = _walk(qo, lens, 2, 16, 8, 1024)
    assert any(r[0] - {qo[i]} for i, r in reads.items())


def test_grouped_kernel_keeps_the_per_row_math_lines():
    """GEMM policy, ReLU and the write's division are the per-row kernels'; the head sum is a per-row reduce over the reshaped
    heads axis (order may differ: computation order)."""
    body = _body()
    # not walked (review Nachtrag 2, G15): the copy's k_shared target slice and the KCache index -- pinned literally
    assert "k_shared[sp * page_size : (sp + 1) * page_size, :]," in body
    assert "KCache[\n                                    PageTable[q0, group * sub_pages + sp],\n                                    :,\n                                    0,\n                                    :,\n                                ]," in body
    for line in ("policy=T.GemmWarpPolicy.FullCol", "transpose_B=True", "clear_accum=True",
                 "scores_3d = T.reshape(scores, (GROUP, max_q, heads))", "T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)",
                 "Logits[q0 + qi, position] = reduced[token, qi] / Scale", "T.copy(Q[q0 * heads, 0], q_shared)"):
        assert line in body, line


# ------------------------------------------------------------------------------------------------------------ verify layout

def test_switch_default_on(monkeypatch):
    assert ie.grouped_on()
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_GROUPED", "0")
    assert not ie.grouped_on()


def test_group_q_bucket():
    assert [mqa.group_q_bucket(m) for m in (None, 0, 1, 2, 3, 4, 5, 8, 9)] == [0, 0, 0, 2, 4, 4, 8, 8, 0]


def test_uniform_qo_indptr_is_cached_and_right():
    a = mqa.uniform_qo_indptr(6, 8, "cpu")
    assert a.tolist() == [0, 8, 16, 24, 32, 40, 48] and a.dtype == torch.int32
    assert mqa.uniform_qo_indptr(6, 8, "cpu") is a


def _fb(bs, k=8, layout=None, spec=True):
    if not spec:
        return SimpleNamespace(batch_size=bs)
    return SimpleNamespace(batch_size=bs, spec_info=SimpleNamespace(draft_token_num=k, ragged_verify_layout=layout))


def test_verify_groups_uniform_from_the_draft_token_num():
    md = SimpleNamespace()
    qo, mq = qi.QSAIndexer._verify_groups(_fb(6, 8), md, 48, "cpu")
    assert mq == 8 and qo.tolist() == [0, 8, 16, 24, 32, 40, 48]
    qo, mq = qi.QSAIndexer._verify_groups(_fb(2, 3), md, 6, "cpu")       # an explicit verify width of 3
    assert mq == 3 and qo.tolist() == [0, 3, 6]


@pytest.mark.parametrize("fb,rows", [
    (_fb(2, 8), 6),                  # review Nachtrag 05.11.: ragged [2, 4] at bs=2 -- rows // bs = 3 would group the wrong rows
    (_fb(2, None), 6),               # no verify width on the spec input -> never derived from rows // bs
    (_fb(2, 3, spec=False), 6),      # no spec input at all
    (_fb(6, 8), 47), (_fb(6, 8), 49),  # DP padding / missing rows: not bs x k exactly
    (_fb(6, 1), 6), (_fb(1, 9), 9), (_fb(0, 8), 8), (_fb(None, 8), 8),
])
def test_verify_groups_refuses_what_it_cannot_prove(fb, rows):
    assert qi.QSAIndexer._verify_groups(fb, SimpleNamespace(), rows, "cpu") == (None, None)


def _layout_obj(verify_lens, max_q=None, total=None):
    qo = torch.tensor([0] + list(torch.tensor(verify_lens).cumsum(0).tolist()), dtype=torch.int32)
    return SimpleNamespace(qo_indptr_device=qo, total_verify_tokens=total, max_q_len=max_q, verify_lens_cpu=list(verify_lens))


@pytest.mark.parametrize("lay,rows", [
    (_layout_obj([2, 4], max_q=4, total=6), 6),      # review Nachtrag 2: fully filled ragged layout -> still NO grouping
    (_layout_obj([8, 8], max_q=8, total=16), 16),    # even a uniform-looking ragged layout: the QSA rows do not follow it
    (_layout_obj([2, 4], max_q=None, total=None), 6),
])
def test_a_ragged_layout_on_the_spec_input_never_groups(lay, rows):
    assert qi.QSAIndexer._verify_groups(_fb(2, 8, layout=lay), SimpleNamespace(), rows, "cpu") == (None, None)


def _md(lens, given=None, qo_len=None):
    qo = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32)
    if qo_len is not None:
        qo = qo[:qo_len]
    return SimpleNamespace(verify_qo_indptr=qo, verify_lens_cpu=tuple(lens), verify_max_q_len=given)


def test_verify_groups_metadata_layout_wins_and_derives_the_bucket():
    md = _md([1, 8, 3])
    qo, mq = qi.QSAIndexer._verify_groups(_fb(3, 8), md, 12, "cpu")
    assert qo is md.verify_qo_indptr and mq == 8
    md = _md([2, 4], given=8)                         # a larger given bound is fine; the bucket comes from the lengths
    assert qi.QSAIndexer._verify_groups(_fb(2, 8), md, 6, "cpu")[1] == 4


@pytest.mark.parametrize("md,rows", [
    (_md([2, 4], given=3), 6),                        # review Nachtrag 2: max_q_len below the longest row -> rows unwritten
    (SimpleNamespace(verify_qo_indptr=torch.tensor([0, 2, 6], dtype=torch.int32), verify_lens_cpu=None, verify_max_q_len=4), 6),
    (_md([2, 4]), 7),                                 # lengths do not cover the rows
    (_md([2, 4], qo_len=2), 6),                       # qo_indptr / lengths disagree in count
    (_md([1, 1]), 2),                                 # bucket < 2: nothing to group
    (_md([9, 1]), 10),                                # bucket > 8
    (_md([0, 6]), 6),                                 # an empty request
])
def test_verify_groups_metadata_layout_refuses_what_it_cannot_prove(md, rows):
    assert qi.QSAIndexer._verify_groups(_fb(2, 8), md, rows, "cpu") == (None, None)


def test_verify_groups_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_GROUPED", "0")
    assert qi.QSAIndexer._verify_groups(_fb(6, 8), SimpleNamespace(), 48, "cpu") == (None, None)


def test_metadata_has_the_m6_fields():
    from flliper.srt.layers.attention.qsa.metadata import QSAIndexerMetadata

    f = QSAIndexerMetadata.__struct_fields__
    assert "verify_qo_indptr" in f and "verify_lens_cpu" in f and "verify_max_q_len" in f


# ---------------------------------------------------------------------------------------------------------------- routing

def test_select_decode_tokens_forwards_the_layout(monkeypatch):
    seen = []

    def fake(q, k_cache, page_table, context_lens, max_model_len, score_scale=None, fill_tail=True, **kw):
        seen.append(kw)
        return mqa.torch_qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len, score_scale)

    monkeypatch.setattr(qi, "qsa_mqa_decode", fake)
    ix = object.__new__(qi.QSAIndexer)
    ix.block_topk, ix.compress_ratio, ix.token_topk = 4, 4, 16
    rows = 4
    q = torch.randn(rows, 8, 32).to(torch.bfloat16)
    cache = torch.randn(4, 16, 1, 32).to(torch.bfloat16)
    table = torch.zeros(rows, 2, dtype=torch.int32)
    lens = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    qpos, seq = lens * 4 + 3, lens * 4 + 4
    qo = torch.tensor([0, 4], dtype=torch.int32)
    out_g = ix.select_decode_tokens(q, cache, table, lens, 32, qpos, seq, qo_indptr=qo, max_q_len=4)
    out_r = ix.select_decode_tokens(q, cache, table, lens, 32, qpos, seq)
    assert seen[0] == {"qo_indptr": qo, "max_q_len": 4} and seen[1] == {}
    assert torch.equal(out_g, out_r)                      # the reference computes rows on their own: same selection


def test_routing_source_needs_layout_bucket_and_split():
    src = inspect.getsource(mqa.tilelang_qsa_mqa_decode)
    assert "bucket = group_q_bucket(max_q_len) if qo_indptr is not None else 0" in src
    assert "if bucket and split and q.shape[0]:" in src
    fwd = inspect.getsource(qi.QSAIndexer.forward_cuda)
    assert "QSAIndexer._verify_groups(forward_batch, indexer_metadata, q.shape[0], q.device)\n                if is_target_verify" in fwd


def test_feature_effect_names_the_grouped_graphs():
    ie.note_launch(48, 262144, False, 6 * 113, 113, group_q=8)
    ie.observe_fine({"attn_block.qkv": 84.0, "attn_block.indexer_join": 10.0})
    line = fe.line_for(fe._FEATURES[ie.NAME], 60.0)
    assert "grouped=1" in line and "r48:fill_skip_mib=48.0/ctas=678/split=113/grouped_q=8" in line
