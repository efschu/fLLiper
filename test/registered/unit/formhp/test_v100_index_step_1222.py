"""nemochonk-1222 (v100 d1) -- the prefill indexer scores into ONE persistent buffer a card, ``buffer // (4 ctx)`` rows a step instead of 128.


  1. The kernels in Triton's interpreter: the FP8 tile and the bf16 scorer write the same scores into the buffer as into their own tensors. In
     steps of 7 rows, one step, and steps of a third, every row's scores are bit-equal and every pick is the same. MUTANT: picks placed at
     the step's start instead of the request's rows.
  2. The card's check (dsa_index_score.step_selftest) in the interpreter: OK on the true kernels, and a misplacing step loop turns the buffer off.
  3. The model's glue (models.mistral_large_5.index_request_picks): two requests of one pass, each scored in buffer-sized steps. The picks by
     position equal the exact top-k of the whole request. MUTANTS: the pass's rows read from 0 instead of r0; the positions not sliced by the step.
  4. The booking: the planner books the buffer as the named host item at load (the profile's host_runtime_items + host_item_phases). The
     switches that turn it off book nothing.
  5. One request at a time holds the buffer. A second caller while it is held gets None (its steps allocate as before), named once. A
     new stream takes it over only behind the last user's event; the test fails if that wait goes. A capture never gets it.
"""
from __future__ import annotations

import inspect
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from flliper.kernels.ops.attention import dsa_index_score as D
from flliper.kernels.ops.elementwise import sdsa_topk as K
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


def _keys(n, d, g):
    kf = torch.randn(n, d, generator=g)
    ks = D.pow2_scale(kf.abs().amax(-1))
    codes = (kf / ks[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat([codes, ks.view(torch.uint8).reshape(n, 4)], 1).contiguous()


# 1. + 2. the kernels and the card's check in the interpreter ----------------------------------------------------------------------------
CODE = r'''
import sys, torch
mutant = sys.argv[1]
from flliper.kernels.ops.attention import dsa_index_score as D
from flliper.kernels.ops.elementwise.sdsa_topk import sdsa_topk_slots
if mutant == "steps_at_zero":      # the step loop writes every step's picks at the request's first rows
    real = D.index_steps
    def bad(score, topk_rows, rows, n_ctx, step, buf=None, picks=None):
        spans = []
        for a in range(0, rows, step):
            e = min(rows, a + step)
            sc = score(a, e, buf)
            part = topk_rows(sc, a, e, None)
            if picks is None:
                picks = torch.full((rows, int(part.shape[1])), -1, dtype=part.dtype)
            picks[0:e - a] = part
            spans.append((a, e))
        return picks, spans
    D.index_steps = bad
g = torch.Generator().manual_seed(1222)
def keys_of(n, d):
    kf = torch.randn(n, d, generator=g)
    ks = D.pow2_scale(kf.abs().amax(-1))
    codes = (kf / ks[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat([codes, ks.view(torch.uint8).reshape(n, 4)], 1).contiguous()
H, d, n, T, k = 4, 128, 600, 100, 64
q = (torch.randn(T, H, d, generator=g) * 3.0).to(torch.bfloat16)
w = torch.randn(T, H, generator=g)
keys = keys_of(n, d)
page = torch.randperm(n, generator=g).to(torch.int32)
pos = torch.arange(n - T, n, dtype=torch.int32)                 # a chunk at the end of the request, as a prefill chunk sits
qc, qw = D.q_fp8_rows(q, w)
# the buffer form = the own-tensor form
full = D.dsa_index_scores_tile(qc, qw, keys, page, n, pos)
buf = torch.full((T * n + 17,), float("nan"))
into = D.dsa_index_scores_tile(qc, qw, keys, page, n, pos, out=buf)
assert into.data_ptr() == buf.data_ptr() and torch.equal(into, full), "tile: the buffer form differs"
bkeys = torch.randn(n, d, generator=g).to(torch.bfloat16)
full_b = D.dsa_index_scores(q, w.float(), bkeys, page, n, pos=pos)
into_b = D.dsa_index_scores(q, w.float(), bkeys, page, n, pos=pos, out=buf)
assert into_b.data_ptr() == buf.data_ptr() and torch.equal(into_b, full_b), "bf16: the buffer form differs"
# the step sizes
def run(step, buf, tile=True):
    kept = torch.empty((T, n))
    def score(a, e, out):
        if tile:
            sc = D.dsa_index_scores_tile(qc[a:e], qw[a:e], keys, page, n, pos[a:e], out=out)
        else:
            sc = D.dsa_index_scores(q[a:e].contiguous(), w[a:e].float().contiguous(), bkeys, page, n, pos=pos[a:e], out=out)
        kept[a:e] = sc
        return sc
    def topk_rows(sc, a, e, out_rows):
        return sdsa_topk_slots(sc, pos[a:e], None, k, out=out_rows)
    picks, spans = D.index_steps(score, topk_rows, T, n, step, buf)
    return picks, kept, len(spans)
from flliper.srt.layers.formhp_tolerance import tol_pair
said = []
for tile in (True, False):
    ref, ref_sc, _ = run(7, None, tile)
    for step, b in ((D.step_rows(T * n, n), torch.empty(T * n)), (34, torch.empty(34 * n + 5))):
        got, sc, steps = run(step, b, tile)
        ok, why, worst = tol_pair(ref_sc, sc)                                  # the tolerance contract, never bits
        assert ok, f"tile={tile} step {step}: scores beyond the contract against the 7-row steps: {why}"
        moved, bad = D.judge_picks(ref, got, ref_sc, k)
        assert bad is None, f"tile={tile} step {step} ({steps} steps): {bad}"
        same = (sc == ref_sc) | (torch.isinf(sc) & torch.isinf(ref_sc))
        said.append(f"tile={tile} step {step}: bit-equal rows {int(same.all(-1).sum())}/{T}, worst {worst:.1e}, rows with moved picks {moved}")
print("STEP-SIZES " + " | ".join(said))
# the card's check, on this box
line = D.step_selftest("cpu", H, d, k, torch.empty(D.STEP_SELFTEST_ROWS * 1000), tile=True, depth=1000, rows=D.STEP_SELFTEST_ROWS)
assert D.step_off_why() is None, line
print("STEP-INTERP OK " + line)
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1800)
    return r.returncode == 0 and "STEP-INTERP OK" in r.stdout, (r.stdout or "")[-2000:] + (r.stderr or "")[-3000:]


def test_the_buffer_and_the_step_size_move_no_pick_beyond_the_contract_in_the_interpreter():
    ok, out = _run()
    assert ok, out
    assert "STEP-SIZES tile=True" in out and "tile=False" in out, out
    assert "picks equal in" in out and "of the contract" in out, out


def test_mutant_picks_at_the_steps_start_are_caught():
    ok, out = _run("steps_at_zero")
    assert not ok and ("AssertionError" in out or "RuntimeError" in out), out


# 3. the model's glue -------------------------------------------------------------------------------------------------------------------
def _ref_tile(qc, qw, keys, page, n_ctx, pos, prow=None, pb=0, out=None):
    """The FP8 tile's exact rule on the CPU in the kernel's call form (out= written)."""
    sc = D.scores_tile_reference(qc, qw, keys, page, n_ctx, pos).float()
    if out is None:
        return sc
    v = out[: sc.numel()].view(sc.shape)
    v.copy_(sc)
    return v


def _two_requests():
    g = torch.Generator().manual_seed(7)
    H, d = 4, 128
    spans = ((0, 40, 300), (40, 100, 450))        # (r0, r1, ctx): two requests of one pass
    T = spans[-1][1]
    q = (torch.randn(T, H, d, generator=g) * 2.0).to(torch.bfloat16)
    w = torch.randn(T, H, generator=g)
    qc, qw = D.q_fp8_rows(q, w)
    keys = _keys(600, d, g)
    pages = {r0: torch.randperm(600, generator=g)[:ctx].to(torch.int32) for r0, r1, ctx in spans}
    pos = torch.cat([torch.arange(ctx - (r1 - r0), ctx) for r0, r1, ctx in spans]).to(torch.int64)
    return spans, (qc, qw), q, w, keys, pages, pos


def _glue_picks(M, spans, tile, q, w, keys, pages, pos, topk, buf_rows, monkeypatch=None):
    out = {}
    for r0, r1, ctx in spans:
        sel = torch.full((r1 - r0, topk), -1, dtype=torch.int32)
        buf = torch.empty(buf_rows * ctx + 3)
        calls = []
        fake = SimpleNamespace(begin=lambda x, clock, c: calls.append("b") or len(calls), end=lambda ev: calls.append("e"))
        if monkeypatch is not None:
            monkeypatch.setattr(M, "_qsacard", fake)
        M.index_request_picks(sel, buf, r0, r1, ctx, 4096, pos, tile, q, w.float(), keys, pages[r0], {}, topk, x=None, clock=object())
        out[r0] = (sel, calls)
    return out


def _exact_picks(spans, tile, keys, pages, pos, topk):
    out = {}
    for r0, r1, ctx in spans:
        p32 = pos[r0:r1].clamp(0, ctx - 1).to(torch.int32)
        sc = D.scores_tile_reference(tile[0][r0:r1], tile[1][r0:r1], keys, pages[r0], ctx, p32).float()
        out[r0] = K.sdsa_topk_ref(sc, p32, None, topk)
    return out


@pytest.fixture
def M(monkeypatch):
    from flliper.srt.models import mistral_large_5 as m

    monkeypatch.setattr(D, "dsa_index_scores_tile", _ref_tile)
    return m


def test_the_model_glue_writes_each_requests_picks_by_position(M, monkeypatch):
    spans, tile, q, w, keys, pages, pos = _two_requests()
    want = _exact_picks(spans, tile, keys, pages, pos, 64)
    for buf_rows in (13, 1000):                                       # several steps a request; one step a request
        got = _glue_picks(M, spans, tile, q, w, keys, pages, pos, 64, buf_rows, monkeypatch)
        for r0, r1, ctx in spans:
            sel, calls = got[r0]
            assert torch.equal(sel, want[r0]), (buf_rows, r0)
            steps = -(-(r1 - r0) // D.step_rows(buf_rows * ctx + 3, ctx))
            assert calls == ["b", "e"] * steps, (buf_rows, r0, calls)   # the qsa_card pair a step, as before


@pytest.mark.parametrize("mutant", ["rows_from_zero", "positions_unsliced"])
def test_mutants_of_the_glue_are_caught(M, monkeypatch, mutant):
    src = inspect.getsource(M.index_request_picks)
    if mutant == "rows_from_zero":
        old, new = "tile[0][r0 + a:r0 + e], tile[1][r0 + a:r0 + e]", "tile[0][a:e], tile[1][a:e]"
    else:
        old, new = "got = (sdsa_topk_slots(sc, p32_req[a:e], None, int(topk), out=out_rows) if radix is None", \
                   "got = (sdsa_topk_slots(sc, p32_req[: e - a], None, int(topk), out=out_rows) if radix is None"
    assert src.count(old) == 1, old
    ns = dict(M.__dict__)
    exec(compile(src.replace(old, new), M.__file__, "exec"), ns)
    ns["_qsacard"] = SimpleNamespace(begin=lambda x, clock, c: None, end=lambda ev: None)   # the mutant's own globals
    monkeypatch.setattr(M, "index_request_picks", ns["index_request_picks"])
    spans, tile, q, w, keys, pages, pos = _two_requests()
    want = _exact_picks(spans, tile, keys, pages, pos, 64)
    got = _glue_picks(M, spans, tile, q, w, keys, pages, pos, 64, 13, monkeypatch)
    assert any(not torch.equal(got[r0][0], want[r0]) for r0, _r1, _c in spans), mutant


def test_the_top_k_writes_into_the_given_rows():
    g = torch.Generator().manual_seed(9)
    sc = torch.randn(5, 80, generator=g)
    pos = torch.tensor([79, 10, 40, 0, 63], dtype=torch.int32)
    base = torch.full((9, 16), -7, dtype=torch.int32)
    rows = base[2:7]
    got = K.sdsa_topk_slots(sc, pos, None, 16, out=rows)
    assert got.data_ptr() == rows.data_ptr() and torch.equal(rows, K.sdsa_topk_ref(sc, pos, None, 16))
    assert bool((base[:2] == -7).all()) and bool((base[7:] == -7).all())
    with pytest.raises(ValueError, match="out"):
        K.sdsa_topk_slots(sc, pos, None, 16, out=torch.empty((5, 8), dtype=torch.int32))


# 4. the booking --------------------------------------------------------------------------------------------------------------------------
# nemochonk-1223: + 2 MiB for flashinfer's top-k kernels, which are booked with the buffer (test_v100_topk_flashinfer_1223)
@pytest.mark.parametrize("env,mib", [({}, 258), ({"FLLIPER_ML5_INDEX_SCORE_MIB": "128"}, 130), ({"FLLIPER_ML5_INDEX_SCORE_MIB": "0"}, 2),
                                     ({"FLLIPER_ML5_TOPK_FLASHINFER": "0"}, 256),
                                     ({"FLLIPER_ML5_INDEX_KERNEL": "0"}, 0), ({"FLLIPER_ML5_INDEX_KERNEL": "fast"}, 0),
                                     ({"FLLIPER_ML5_SDSA_TOPK": "0"}, 0)])
def test_the_planner_books_the_buffer_as_a_named_host_item_at_load(monkeypatch, env, mib):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    for name in ("FLLIPER_ML5_INDEX_SCORE_MIB", "FLLIPER_ML5_INDEX_KERNEL", "FLLIPER_ML5_SDSA_TOPK", "FLLIPER_ML5_TOPK_FLASHINFER"):
        monkeypatch.delenv(name, raising=False)
    for name, val in env.items():
        monkeypatch.setenv(name, val)
    item, got_mib, why = fc.ml5_index_score_item()
    assert item == D.INDEX_SCORE_ITEM and got_mib == mib, (item, got_mib, why)
    monkeypatch.setattr(fc, "_ml5_pool_checkpoint", lambda d: True)
    monkeypatch.setattr(fc, "_ml5_copy_ahead_gate", lambda: (False, "test"))
    monkeypatch.setattr(fc, "_ml5_spec_graphs_of", lambda inputs: (None, "test"))
    monkeypatch.setattr(fc, "_stored_selftest_workspace_of", lambda inputs: {})
    old = fp.model_profile()
    try:
        fc._ml5_plan_profile(SimpleNamespace(posts=None, model_dir="/nonexistent"))
        prof = fp.model_profile()
        items, phases = dict(prof.get("host_runtime_items") or {}), dict(prof.get("host_item_phases") or {})
        if mib:
            assert items[D.INDEX_SCORE_ITEM] == float(mib) and phases[D.INDEX_SCORE_ITEM] == "load" == D.INDEX_SCORE_PHASE
            assert D.INDEX_SCORE_ITEM in str(prof.get("host_runtime_items_why"))
        else:
            assert D.INDEX_SCORE_ITEM not in items
    finally:
        fp.set_model_profile(old or None)


# 5. one holder at a time, a stream change in stream order ------------------------------------------------------------------------------------
class _Ev:
    def __init__(self):
        self.on = []

    def record(self, stream):
        self.on.append(stream.cuda_stream)


def test_one_request_holds_the_buffer_and_a_new_stream_waits_for_the_last_use(monkeypatch, caplog):
    from flliper.srt.models import mistral_large_5 as m

    monkeypatch.setattr(m, "_INDEX_SCORE_BUF", {})
    monkeypatch.setattr(m, "_INDEX_SCORE_SAID", set())
    waits = []
    streams = {h: SimpleNamespace(cuda_stream=h, wait_event=lambda ev, h=h: waits.append((h, ev))) for h in (0x11, 0x22)}
    cur = {"h": 0x11}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: streams[cur["h"]])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    dev = torch.device("cuda", 0)
    m._INDEX_SCORE_BUF[0] = {"buf": torch.empty(64), "owner": None, "ev": None, "busy": False, "handoffs": 0}
    buf = m._INDEX_SCORE_BUF[0]["buf"]
    assert m.index_score_buffer_acquire(dev) is buf and waits == []             # the first holder: nothing to wait for
    cur["h"] = 0x22
    with caplog.at_level(logging.INFO):
        assert m.index_score_buffer_acquire(dev) is None                         # held: this request keeps the 128-row steps
        assert m.index_score_buffer_acquire(dev) is None
    assert sum("held by another caller" in r.getMessage() for r in caplog.records) == 1
    cur["h"] = 0x11
    m.index_score_buffer_release(dev)
    ev = m._INDEX_SCORE_BUF[0]["ev"]
    assert ev.on == [0x11] and not m._INDEX_SCORE_BUF[0]["busy"]
    cur["h"] = 0x22
    with caplog.at_level(logging.INFO):
        assert m.index_score_buffer_acquire(dev) is buf
    assert waits == [(0x22, ev)] and m._INDEX_SCORE_BUF[0]["handoffs"] == 1    # the new stream waits behind the last use
    assert any("passes from stream 0x11 to stream 0x22" in r.getMessage() for r in caplog.records)
    m.index_score_buffer_release(dev)
    assert ev.on == [0x11, 0x22]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert m.index_score_buffer_acquire(dev) is None                             # never inside a capture
    assert m.index_score_buffer_acquire(torch.device("cuda", 1)) is None         # no buffer made on that card
