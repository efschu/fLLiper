# SPDX-License-Identifier: Apache-2.0
"""v100 p3: the SDSA layers read the runtime's page
table IN PLACE (``models.mistral_large_5.PageRows``: ``req_to_token`` + the requests' int64 row indices) -- the backend no longer gathers
[requests, width] a layer, the score kernel and the SDSA top-k read the request's row ``prow[pb]`` of the table themselves, no int64 copy of
a row is made where nobody reads it, and the positions / head weights the requests share are made once a layer.

Pinned: the score kernels' table form = their row form bit for bit (tile with and without the mask, the persistent launch up to each row's
position; bf16-like fp16 and e4m3 keys; int64 and int32 row indices; the row at index 2 of a table whose stride is not the width) --
Triton in the CPU interpreter (TRITON_INTERPRET=1) in a subprocess; the top-k's table form (its CPU form: the exact reference over the
named row) = the copied row, an int32 / non-contiguous table refused by name; ``PageRows`` refuses int32 row indices and copies the named
row; ``_mqa_pool_attend`` over ``PageRows`` = over the gathered rows (two requests with their own rows at table rows 2 and 0, the eager
lengths and the captured form's page width); the backend builds ``PageRows`` and gathers nothing.
MUTANTS caught: a table row without the row stride, a row index without the request's entry (prow[0]), the top-k's CPU form reading
prow[0], ``PageRows.row`` taking the first request's row for every request. (The CUDA top-k's table form is held at boot:
``sdsa_topk.selftest``, row index 2 of a [3, width + 7] table, and row 0 must NOT give its slots.)"""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SCRIPT = r'''
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from flliper.kernels.ops.attention import dsa_index_score as ds
from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

MUT = os.environ.get("MUT", "")
def mutate(mod, old, new):
    # Triton builds a kernel from the source FILE: a mutant is a copy of the module on disk, loaded as its own module
    import importlib.util, tempfile
    src = open(mod.__file__).read()
    assert src.count(old) == 1, old
    path = os.path.join(tempfile.mkdtemp(), "mut_" + os.path.basename(mod.__file__))
    with open(path, "w") as fh:
        fh.write(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("mut_" + mod.__name__.rsplit(".", 1)[-1], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
ROW = "return page + tl.load(prow + pb).to(tl.int64) * pstride"
if MUT == "no_stride":
    ds = mutate(ds, ROW, "return page + tl.load(prow + pb).to(tl.int64)")
if MUT == "no_pb":
    ds = mutate(ds, ROW, "return page + tl.load(prow).to(tl.int64) * pstride")

torch.manual_seed(0)
H, D, slots, n_ctx, W = 4, 64, 500, 300, 307
q = torch.randn(3, H, D).to(torch.float16)
w = torch.randn(3, H).float()
table = torch.randint(0, slots, (3, W), dtype=torch.int32)
row = table[2, :n_ctx].contiguous()
pos = torch.tensor([0, 150, 299], dtype=torch.int32)
ok = {"tile": True, "nomask": True, "persist": True}
for keys in (torch.randn(slots, D).to(torch.float16), quant_index_rows(torch.randn(slots, D).to(torch.float16)).contiguous()):
    for prow in (torch.tensor([0, 2, 1], dtype=torch.int64), torch.tensor([0, 2, 1], dtype=torch.int32)):
        a = ds.dsa_index_scores(q, w, keys, row, n_ctx, pos=pos)
        b = ds.dsa_index_scores(q, w, keys, table, n_ctx, pos=pos, prow=prow, pb=1)
        ok["tile"] &= torch.equal(a, b)
        a = ds.dsa_index_scores(q, w, keys, row, n_ctx)
        b = ds.dsa_index_scores(q, w, keys, table, n_ctx, prow=prow, pb=1)
        ok["nomask"] &= torch.equal(a, b)
        a = ds.dsa_index_scores(q, w, keys, row, n_ctx, pos=pos, causal_only=True)
        b = ds.dsa_index_scores(q, w, keys, table, n_ctx, pos=pos, causal_only=True, prow=prow, pb=1)
        for t in range(3):
            n = int(pos[t]) + 1
            ok["persist"] &= torch.equal(a[t, :n], b[t, :n])
for k, v in ok.items():
    print(f"RESULT {k} equal={v}")
'''


def _run(mut: str = "") -> str:
    env = dict(os.environ)
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", MUT=mut)
    p = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    return p.stdout


def _check_scores(out: str) -> None:
    for k in ("tile", "nomask", "persist"):
        assert f"RESULT {k} equal=True" in out, (k, out[-600:])


def test_the_score_kernels_table_form_is_their_row_form_bit_for_bit():
    _check_scores(_run())


def test_mutant_a_table_row_without_the_row_stride_is_caught():
    with pytest.raises(AssertionError):
        _check_scores(_run("no_stride"))


def test_mutant_a_row_index_without_the_requests_entry_is_caught():
    with pytest.raises(AssertionError):
        _check_scores(_run("no_pb"))


# ---- the SDSA top-k's table form (its CPU form: the exact reference over the named row) ----------------------------------------------

def _topk_case():
    g = torch.Generator().manual_seed(3)
    sc = torch.randn(3, 400, generator=g)
    pos = torch.tensor([399, 200, 50], dtype=torch.int32)
    table = torch.randint(0, 1 << 20, (3, 407), generator=g, dtype=torch.int32)
    return sc, pos, table, torch.tensor([0, 2, 1], dtype=torch.int64)


def test_the_topk_table_form_is_the_copied_row():
    from flliper.kernels.ops.elementwise import sdsa_topk as st

    sc, pos, table, prow = _topk_case()
    want = st.sdsa_topk_slots(sc, pos, table[2, :400].contiguous(), 64)
    assert torch.equal(st.sdsa_topk_slots(sc, pos, table, 64, prow=prow, pb=1), want)
    assert not torch.equal(st.sdsa_topk_slots(sc, pos, table, 64, prow=prow, pb=0), want)   # another row: other slots


def test_the_topk_refuses_an_int32_row_index_and_a_table_it_cannot_read_in_place():
    from flliper.kernels.ops.elementwise import sdsa_topk as st

    sc, pos, table, prow = _topk_case()
    with pytest.raises(ValueError, match="int64"):
        st.sdsa_topk_slots(sc, pos, table, 64, prow=prow.to(torch.int32), pb=1)
    with pytest.raises(ValueError, match="contiguous"):
        st.sdsa_topk_slots(sc, pos, table.t().contiguous().t(), 64, prow=prow, pb=1)
    with pytest.raises(ValueError):
        st.sdsa_topk_slots(sc, pos, table[:, :300].contiguous(), 64, prow=prow, pb=1)          # narrower than the scores


def test_mutant_the_topk_cpu_form_reading_the_first_entry_is_caught():
    from flliper.kernels.ops.elementwise import sdsa_topk as st

    src = textwrap.dedent(inspect.getsource(st.sdsa_topk_slots))
    old = "row = page if prow is None else page[int(prow[int(pb)])]"
    assert src.count(old) == 1
    ns = dict(st.__dict__)
    exec(src.replace(old, "row = page if prow is None else page[int(prow[0])]"), ns)
    sc, pos, table, prow = _topk_case()
    want = st.sdsa_topk_slots(sc, pos, table[2, :400].contiguous(), 64)
    assert not torch.equal(ns["sdsa_topk_slots"](sc, pos, table, 64, prow=prow, pb=1), want)


# ---- PageRows and the pool attend over it ---------------------------------------------------------------------------------------------

def test_page_rows_refuses_int32_row_indices_and_copies_the_named_row():
    table = torch.arange(3 * 10, dtype=torch.int32).reshape(3, 10)
    with pytest.raises(ValueError, match="int64"):
        M.PageRows(table, torch.tensor([2, 0], dtype=torch.int32))
    pr = M.PageRows(table, torch.tensor([2, 0], dtype=torch.int64))
    assert pr.shape == (2, 10) and pr.dtype == torch.int32
    assert torch.equal(pr.row(0, 7), table[2, :7]) and torch.equal(pr.row(1, 4), table[0, :4])


def _cfg():
    p = R.small_params()
    p["head_dim"] = 64
    p["dsa"] = dict(p["dsa"], head_dim=16)
    return mistral_large_5_config_from_params(p)


@pytest.fixture()
def two_requests():
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    ki._reset_for_tests()
    cfg = _cfg()
    torch.manual_seed(7)
    mx = M.SparseMQAMixer(cfg, torch.float32)
    for name, prm in mx.named_parameters():
        if name.endswith("norm_weight"):
            prm.data.fill_(1.0).add_(0.1 * torch.randn_like(prm))
        elif name.endswith("norm_bias"):
            prm.data.normal_(0.0, 0.1)
        else:
            prm.data.normal_(0.0, float(prm.shape[-1]) ** -0.5)
    mx.layer_id = cfg.full_attention_layer_ids[0]
    mx.kernel = "torch"
    mx.query_chunk = 4
    pool = SparseMqaTokenToKVPool(dtype=torch.float32, head_num=1, head_dim=cfg.head_dim, sparse_mqa_index_head_dim=cfg.index_head_dim,
                                  sparse_mqa_index_fp8=False, size=200, page_size=1, full_attention_layer_ids=cfg.full_attention_layer_ids,
                                  device="cpu", mamba_pool=None)
    width = 64
    sa = (torch.randperm(90)[:31] + 3).to(torch.int64)                   # request A: 30 tokens + its decode slot
    sb = (torch.randperm(90)[:21] + 100).to(torch.int64)                 # request B: 20 tokens + its decode slot
    gathered = torch.zeros(2, width, dtype=torch.int32)
    gathered[0, :31], gathered[1, :21] = sa.to(torch.int32), sb.to(torch.int32)
    table = torch.randint(0, 200, (3, width), dtype=torch.int32)        # rows of other requests: any slots
    table[2], table[0] = gathered[0], gathered[1]
    xa, xb = torch.randn(31, cfg.hidden_size), torch.randn(21, cfg.hidden_size)
    one_a = torch.zeros(1, width, dtype=torch.int32); one_a[0] = gathered[0]
    one_b = torch.zeros(1, width, dtype=torch.int32); one_b[0] = gathered[1]
    M._mqa_pool_attend(mx, xa[:30], pool, sa[:30], one_a, [0, 30], torch.arange(30), [30], save=True)     # the two prefills
    M._mqa_pool_attend(mx, xb[:20], pool, sb[:20], one_b, [0, 20], torch.arange(20), [20], save=True)
    xd = torch.cat([xa[30:], xb[20:]])
    loc = torch.stack([sa[30], sb[20]])
    pos = torch.tensor([30, 20])
    yield mx, pool, xd, loc, pos, gathered, table, width
    ki._reset_for_tests()


def _decode(mx, pool, xd, loc, pos, page, n_ctx):
    return M._mqa_pool_attend(mx, xd, pool, loc, page, [0, 1, 2], pos, n_ctx, save=True)


def test_the_pool_attend_over_the_table_in_place_is_the_pool_attend_over_the_gathered_rows(two_requests):
    mx, pool, xd, loc, pos, gathered, table, width = two_requests
    rows = torch.tensor([2, 0], dtype=torch.int64)
    for n_ctx in ([31, 21], [width, width]):                             # the eager lengths; the captured form's page width
        want = _decode(mx, pool, xd, loc, pos, gathered, n_ctx)
        got = _decode(mx, pool, xd, loc, pos, M.PageRows(table, rows), n_ctx)
        assert torch.equal(got, want), (n_ctx, float((got - want).abs().max()))


def test_mutant_page_rows_taking_the_first_requests_row_for_every_request_is_caught(two_requests, monkeypatch):
    mx, pool, xd, loc, pos, gathered, table, width = two_requests
    want = _decode(mx, pool, xd, loc, pos, gathered, [31, 21])
    monkeypatch.setattr(M.PageRows, "row", lambda self, b, n: self.table.index_select(0, self.rows[0:1])[0, :n])
    got = _decode(mx, pool, xd, loc, pos, M.PageRows(table, torch.tensor([2, 0], dtype=torch.int64)), [31, 21])
    assert not torch.equal(got, want)


def test_the_backend_reads_the_table_in_place_and_gathers_nothing():
    from flliper.srt.layers.attention import sparse_mqa_backend as B

    src = inspect.getsource(B.SparseMqaAttnBackend._forward)
    assert "page = PageRows(self.req_to_token_pool.req_to_token, rows_idx)" in src
    assert "req_to_token.index_select" not in src
    body = inspect.getsource(M._mqa_pool_attend)
    assert "page[b, :ctx].to(torch.int64)" not in body                                      # no int64 copy of a row nobody reads
    assert "kpage, kkw = prows.table, {\"prow\": prows.rows, \"pb\": b}" in body


def test_the_topk_leaves_its_counts_unfilled_and_the_boot_poisons_them():
    """v100 p3 (f): count / gcount are torch.empty (the stages read only entries the stage before wrote); the boot
    self-test fills them with a poison first (the reference's picks must come out) and checks that a count the chunk stage did NOT write
    changes the picks (the CUDA kernels run on the card only -- here the wiring)."""
    from flliper.kernels.ops.elementwise import sdsa_topk as st

    body = inspect.getsource(st.sdsa_topk_slots)
    code = "\n".join(ln.split("#")[0] for ln in body.splitlines())                       # the code, not its comments
    assert "torch.zeros" not in code
    assert "count = torch.empty((b_n, chunks), dtype=torch.int32, device=scores.device)" in body
    assert "gcount = torch.empty((b_n, groups), dtype=torch.int32, device=scores.device)" in body
    assert body.count("_poison is not None") == 2
    selftest = inspect.getsource(st.selftest)
    assert "_poison=poison" in selftest and "_missed_count_changes(" in selftest
    power = inspect.getsource(st._missed_count_changes)
    assert "count[0, used - 1] = int(poison)" in power and "gcount[0, (used + TOP_MERGE_FAN - 1) // TOP_MERGE_FAN - 1] = int(poison)" in power
    assert inspect.signature(st.selftest).parameters["widths"].default == (3000, 6000, 20000, 40000, 70000)   # merge AND merge_groups
