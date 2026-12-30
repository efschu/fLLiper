"""v100 (VORRANG 1): the operation boot 7eb1a1e675 died at the warm-up check

    CXXWARM BOOT FAIL key=tail:mtp/w4/bs6 ... dext_buffers.next_token_logits_buffer: (32, 65792) float32, 64 of 2105344 elements differ;
    rows [22] (1 of 32); in row 22: 64 columns, 1010..55607; max |engine - python| 2.402e-03 ... non-finite engine 2103296 python 2103296
    ... row 22: request 5 draft position 2, accepted 1 -> rejected ... 3 engine re-run(s) on the same inputs: [=engine1, =engine1, =engine1]
    -- the engine reproduces itself

What it is (pinned here): the drafter's head input moves by one bf16 step between the Python run and the engine run (the MTP head's MoE,
speculative/formhp_mtp_cxx_tail.py d6 note -- the free arithmetic the rule 07.11. allows); since the subset head runs its 2-bit SCREEN
(formhp_mtp_draft_vocab.subset_logits_screen) a row is -inf except its 64 rescored candidates and the candidate SET follows the input's
approximate scores, so a candidate at the 64th place can sit on a neighbouring column. ``max |engine - python|`` of the line is taken over
the columns finite on BOTH sides (formhp_cxx_tail.small_diff_detail), the non-finite counts are equal -- a moved candidate is invisible in
the line and refused by tol_pair ("non-finite values differ"), which the d6 contract applied to the buffer.

  * the screen is a pure function of its input: the same rows twice -> the same bits (reference arithmetic on the CPU; the kernels in
    Triton's interpreter: test_the_screened_head_is_bit_equal_on_equal_input), and a bf16-step wiggle of 10 % of the input moves at most a
    few candidates at the boundary, never the top -- the mechanism;
  * the contract (layers/formhp_tolerance.tol_screened, the MTP stage's TOL_SCREENED): the device's case is accepted with a TOL line that
    names the moved candidates; tol_pair alone refuses it (the boot's death);
  * MUTANTS refused: another row's logits, a stale row (other candidates), the top candidate lost, a candidate missing (count), a NaN,
    common candidates O(1) off; and for the bit-equality check: a second run in another summation order (an atomic sum's effect).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import types

import pytest
import torch

from flliper.srt.layers import formhp_tolerance as T

NAME = "dext_buffers.next_token_logits_buffer"


# ------------------------------------------------------------------------------------------------- the device's case and the contract
def _screened(rows=32, cols=2048, k=64, live=24, seed=5):
    """A screened logits buffer: rows < ``live`` hold ``k`` finite candidates (|x| <= 20), the rest -inf; padding rows equal on both sides."""
    g = torch.Generator().manual_seed(seed)
    t = torch.full((rows, cols), float("-inf"))
    for r in range(live):
        c = torch.randperm(cols, generator=g)[:k]
        t[r, c] = (torch.randn(k, generator=g) * 5.0).clamp(-19.99, 19.99)
    return t


def _move(t, row, n, g):
    """``n`` candidates of ``row`` that are NOT its top move to free columns (their values with them), the others wiggle by <= 2.4e-3."""
    out = t.clone()
    fin = torch.nonzero(torch.isfinite(t[row])).reshape(-1)
    top = int(t[row].argmax())
    low = [int(c) for c in fin.tolist() if int(c) != top][:n]
    free = [int(c) for c in torch.nonzero(~torch.isfinite(t[row])).reshape(-1).tolist()][:n]
    for a, b in zip(low, free):
        out[row, b] = t[row, a] - 1e-3
        out[row, a] = float("-inf")
    keep = torch.isfinite(out[row]) & torch.isfinite(t[row])
    out[row, keep] += (torch.rand(int(keep.sum()), generator=g) - 0.5) * 4.8e-3
    return out


def _stage():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    m = types.SimpleNamespace(TOL_SMALL=mt.MtpCxxTail.TOL_SMALL, TOL_SCREENED=mt.MtpCxxTail.TOL_SCREENED, _tol=mt.MtpCxxTail._tol,
                              _tol_txt=mt.MtpCxxTail._tol_txt, _screen_moves=mt.MtpCxxTail._screen_moves, _round=731)
    m._tol_note = lambda e_, what: mt.MtpCxxTail._tol_note(m, e_, what)
    return mt, m


def _judge(post, live):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    mt, m = _stage()
    e = ct.Entry((6, True, 0, False, ("target",), "mtp/w4"))
    return m, mt.MtpCxxTail._small_tolerant(m, e, None, {"small": [(NAME, live)], "small_post": [post]}, [NAME])


def test_the_boots_case_a_moved_boundary_candidate_is_the_contracts_free_arithmetic(caplog):
    g = torch.Generator().manual_seed(1)
    post = _screened()
    live = _move(post, 22, 1, g)
    # what the boot saw: one row, the same non-finite count, |d| <= 2.4e-3 on the columns finite on both sides
    fin = torch.isfinite(post) & torch.isfinite(live)
    assert int((~torch.isfinite(post)).sum()) == int((~torch.isfinite(live)).sum())
    assert float((post - live).abs()[fin].max()) <= 2.41e-3
    ok, why, _w = T.tol_pair(post.to(torch.bfloat16), live.to(torch.bfloat16))
    assert not ok and why == "non-finite values differ", "tol_pair alone is the boot's death"
    with caplog.at_level(logging.INFO):
        m, bad = _judge(post, live)
    assert bad == [] and m.tol_hits == 1, bad
    assert "SELFTEST TOL" in caplog.text and "screened rows, candidates moved at the boundary: row 22: 1 of 64" in caplog.text, caplog.text
    # the same rows unmoved (only the wiggle): tol_pair's own case, no move named
    live0 = post.clone()
    live0[22, torch.isfinite(post[22])] += 1e-3
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _m, bad = _judge(post, live0)
    assert bad == [] and "moved at the boundary" not in caplog.text
    # up to SCREEN_SWAPS_MAX moved candidates in several rows
    live8 = _move(_move(post, 3, T.SCREEN_SWAPS_MAX, g), 22, 2, g)
    assert _judge(post, live8)[1] == []


def test_mutants_are_refused():
    g = torch.Generator().manual_seed(2)
    post = _screened()

    def mut(fn):
        live = post.clone()
        fn(live)
        return _judge(post, live)[1]

    def other_row(live):                       # the logits of ANOTHER row (its candidates on other columns)
        live[22] = post[21]

    def stale(live):                           # a row of another round: other candidates, other values
        live[22] = _screened(seed=99)[22]

    def lost_top(live):                        # the screen lost the row's best candidate (moved to a free column, a lower value)
        top = int(post[22].argmax())
        free = int(torch.nonzero(~torch.isfinite(post[22])).reshape(-1)[0])
        live[22, free] = post[22, top] - 30.0
        live[22, top] = float("-inf")

    def missing(live):                         # one candidate not written (-inf, no replacement): the count differs
        live[22, int(torch.nonzero(torch.isfinite(post[22])).reshape(-1)[3])] = float("-inf")

    def nan(live):
        live[22, int(torch.nonzero(torch.isfinite(post[22])).reshape(-1)[3])] = float("nan")

    def off(live):                             # the common candidates O(1) off (a wrong expert)
        live[22, torch.isfinite(post[22])] += 1.0 + torch.rand(int(torch.isfinite(post[22]).sum()), generator=g)

    def too_many(live):                        # SCREEN_SWAPS_MAX + 1 moved
        live.copy_(_move(post, 22, T.SCREEN_SWAPS_MAX + 1, g))

    for fn in (other_row, stale, lost_top, missing, nan, off, too_many):
        assert mut(fn) == [NAME], fn.__name__
    ok, why, _w = T.tol_screened(post, _move(post, 22, T.SCREEN_SWAPS_MAX + 1, g))
    assert not ok and "more than 8" in why, why


# ------------------------------------------------------------------------------------------------- the mechanism, on the reference arithmetic
def _cands(dv, x, lev, scf, n, h, k):
    """The screen's candidate SET of one row on the reference arithmetic: q8 row x 2-bit copy, two winners a 64-row block, the best k."""
    q, d, s = dv.q8_rows_reference(x[None].to(torch.bfloat16))
    q = q.view(h // 32, 32).float()
    sco = (scf * (d[0][None] * (lev * q[None]).sum(-1) - 1.5 * s[0][None])).sum(-1).view(-1, dv.SCREEN_BLOCK)
    v2, i2 = sco.topk(2, dim=1)
    idx = (torch.arange(sco.shape[0])[:, None] * dv.SCREEN_BLOCK + i2).reshape(-1)
    return idx[v2.reshape(-1).topk(k).indices].sort().values


def test_the_screen_is_a_function_of_its_input_and_a_bf16_wiggle_moves_its_boundary():
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv

    torch.manual_seed(0)
    n, h, k = 8192, 512, 16
    w = torch.randn(n, h) * 0.02
    lv, sc = dv.pack_proxy(w)
    p = lv.view(n, h // 256, 64).to(torch.int16)
    lev = torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=2).reshape(n, h // 32, 32).float()
    scf = sc.float()
    moved = []
    for trial in range(24):
        x = (torch.randn(h) if trial % 2 else w[trial * 97] / w[trial * 97].norm() * 30.0 + torch.randn(h)).to(torch.bfloat16)
        a = _cands(dv, x.float(), lev, scf, n, h, k)
        assert torch.equal(a, _cands(dv, x.float(), lev, scf, n, h, k)), "the same input, the same candidates"
        m = torch.rand(h) < 0.10
        step = torch.where(torch.rand(h) < 0.5, -1, 1).to(torch.int16)
        x1 = (x.view(torch.int16) + torch.where(m, step, torch.zeros_like(step))).view(torch.bfloat16)
        b = _cands(dv, x1.float(), lev, scf, n, h, k)
        out = sorted(set(a.tolist()) - set(b.tolist()))
        if out:
            exact = (w[a] @ x.float())
            assert int(a[int(exact.argmax())]) not in out, "a moved candidate is never the row's top"
        moved.append(len(out))
    assert 0 < max(moved) <= T.SCREEN_SWAPS_MAX, moved     # the boundary moves under the wiggle, by a few candidates at most


# ------------------------------------------------------------------------------------------------- the kernels, bit for bit on equal input
CODE = r'''
import os, sys, torch
mutant = sys.argv[1]
try:
    from flliper.srt.models import ml5_mxfp8 as X
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
    torch.manual_seed(0)
    V, H, N = 2048, 512, 1000
    w = (torch.randn(V, H) * 0.02).to(torch.bfloat16)
    codes = torch.empty(V, H, dtype=torch.uint8)
    sw = torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8)
    view = X.MxView(codes, sw, "own", "head")
    view.fill(w)
    ids = torch.randperm(V)[:N].sort().values
    lv, sc = dv.build_screen(view, ids)
    rows = dv._mx_rows(view, ids)
    t = torch.randint(0, N, (4,))
    x = (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(4, H)).to(torch.bfloat16)
    a = dv.subset_logits_screen(x.clone(), view, ids, lv, sc, ncand=16)
    # MUTANT "atomic": the second run in ANOTHER summation order (what an atomic sum would give) -- the one-program rescore's 32 keys a step
    b = dv.subset_logits_screen(x.clone(), view, ids, lv, sc, ncand=16, rescore="one" if mutant == "atomic" else None)
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    assert torch.equal(fa, fb), "the same candidates"
    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), f"bits differ on equal input: max {float((a[fa] - b[fb]).abs().max()):.3e}"
    pa, pb = dv.row_pick(a), dv.row_pick(b)
    assert pa is None or torch.equal(pa, pb), "the pick"
except ImportError as exc:
    print(f"SCREEN-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("SCREEN-INTERP OK")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_DVOCAB_RESCORE", None)
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1800)
    out = (r.stdout or "") + (r.stderr or "")
    if "SCREEN-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "SCREEN-INTERP OK" in r.stdout, out[-3000:]


def test_the_screened_head_is_bit_equal_on_equal_input():
    ok, out = _run()
    assert ok, out


def test_mutant_another_summation_order_is_seen():
    ok, out = _run("atomic")
    assert not ok and "bits differ on equal input" in out, out
