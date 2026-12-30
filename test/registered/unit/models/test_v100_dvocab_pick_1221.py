"""v100 3b: the draft head's screen hands its rows' argmax to the drafter -- ``_dvocab_pick_kernel`` reads
the best exact candidate of every row (the largest value, NaN counted largest, the lowest subset index on a tie, an all -inf row: 0 --
torch.argmax's answer), the logits row carries it (``DVOCAB_PICK_ATTR``), the LogitsProcessor's copy into its buffer carries it on (and
clears a stale one), the EAGLE worker's top-1 (``_draft_top1``) takes it and falls back to torch.argmax without it. Trace 21.12.:
the drafter's argmax over the 65 792 columns 10.5 us a call.

  * the kernel in Triton's interpreter: random rows (= torch.argmax of the screen's row), crafted ties, a NaN, an all -inf row;
  * the screen path attaches the pick (and does not with FLLIPER_ML5_DVOCAB_PICK=0 / the one-program rescore);
  * _copy_logits_to_buffer carries the pick onto the shared buffer, clears it for a row without one, drops it for a negative logit scale;
  * _draft_top1: the pick (also through select_index), else torch.argmax;
  * MUTANT: the tie to the HIGHEST index caught.
"""
import os
import subprocess
import sys
import types

import pytest
import torch

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
    from flliper.srt.models import ml5_mxfp8 as X
    if mutant:
        import importlib.util, tempfile
        src = open(dv.__file__).read()
        a = "best = tl.min(tl.where(jm & (v == m), sub, NV), axis=0)"
        assert src.count(a) == 1, a
        src = src.replace(a, "best = tl.max(tl.where(jm & (v == m), sub, -1), axis=0)")
        path = tempfile.mkdtemp() + "/dvocab_pick_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("dvocab_pick_mutant", path)
        dv = importlib.util.module_from_spec(spec)
        sys.modules["dvocab_pick_mutant"] = dv
        spec.loader.exec_module(dv)
    # crafted rows: candidates (subset indices through ci at the top-k positions) with a tie, a NaN, an all -inf row
    NV, NC = 100, 8
    out = torch.full((4, NV), float("-inf"))
    ci = torch.tensor([[5, 70, 12, 40, 33, 90, 2, 61, 88, 9]] * 4, dtype=torch.int64)
    pick = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]] * 4, dtype=torch.int64)
    vals = [[1.0, 3.0, 0.5, 3.0, -2.0, 2.9, 0.0, 1.5],           # a tie at 3.0: subsets 70 and 40 -> 40 (the lower)
            [1.0, 2.0, float("nan"), 4.0, 0.0, 5.0, 1.0, 1.0],    # a NaN at subset 12 -> 12
            [float("-inf")] * 8,                                  # an all -inf row -> 0
            [0.1, 0.2, 0.3, 0.4, 7.0, 0.6, 0.7, 0.8]]             # plain -> 33
    for r in range(4):
        for j in range(NC):
            out[r, int(ci[r, int(pick[r, j])])] = vals[r][j]
    best = torch.empty(4, 1, dtype=torch.int64)
    dv._dvocab_pick_kernel[(4,)](out, ci, pick, best, NV, NC, out.stride(0), ci.stride(0), pick.stride(0), KP=8, num_warps=1)
    ref = out.argmax(-1, keepdim=True)
    assert torch.equal(best, ref), f"crafted rows: pick {best.flatten().tolist()} != torch.argmax {ref.flatten().tolist()}"
    print("PICK crafted", best.flatten().tolist())
    # the screen path: random and peaked rows -- the pick IS torch.argmax of the screen's row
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
    for n_r in (1, 8):
        t = torch.randint(0, N, (n_r,))
        for name, x in (("peaked", (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(n_r, H)).to(torch.bfloat16)),
                        ("random", torch.randn(n_r, H).to(torch.bfloat16))):
            os.environ.pop("FLLIPER_ML5_DVOCAB_PICK", None)
            a = dv.subset_logits_screen(x, view, ids, lv, sc, ncand=32)
            p = dv.row_pick(a)
            assert p is not None and torch.equal(p, a.argmax(-1, keepdim=True)), f"{name} rows {n_r}: the pick is not torch.argmax"
            os.environ["FLLIPER_ML5_DVOCAB_PICK"] = "0"
            assert dv.row_pick(dv.subset_logits_screen(x, view, ids, lv, sc, ncand=32)) is None, "FLLIPER_ML5_DVOCAB_PICK=0: no pick"
            os.environ.pop("FLLIPER_ML5_DVOCAB_PICK")
            assert dv.row_pick(dv.subset_logits_screen(x, view, ids, lv, sc, ncand=32, rescore="one")) is None, "the one-program rescore: no pick"
            print("PICK screen", name, n_r)
    txt = dv.rescore_selftest(view, ids, lv, sc, rows=4)
    assert "pick = torch.argmax" in txt, txt
except ImportError as exc:
    print(f"PICK-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("PICK-INTERP OK")
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    for k in ("FLLIPER_ML5_DVOCAB_PICK", "FLLIPER_ML5_DVOCAB_RESCORE"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=1500)
    out = (r.stdout or "") + (r.stderr or "")
    if "PICK-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "PICK-INTERP OK" in r.stdout, out[-3000:]


def test_the_pick_is_torch_argmax_of_the_screens_row():
    ok, out = _run()
    assert ok, out
    assert "PICK crafted [40, 12, 0, 33]" in out and out.count("PICK screen") == 4, out


def test_mutant_tie_to_the_highest_index_is_caught():
    ok, out = _run(mutant=True)
    assert not ok and "crafted rows" in out, out


def _fake_processor(scale=None, vocab=1000):
    return types.SimpleNamespace(logit_scale=scale, vocab_size=vocab)


def test_the_logits_copy_carries_the_pick_and_clears_a_stale_one():
    from flliper.srt.layers.logits_processor import LogitsProcessor

    buf = torch.zeros(2, 50)
    meta = types.SimpleNamespace(next_token_logits_buffer=buf)
    x = torch.randn(2, 50)
    pick = x.argmax(-1, keepdim=True)
    x._dvocab_pick = pick
    got = LogitsProcessor._copy_logits_to_buffer(_fake_processor(), x, meta)
    assert got is buf and getattr(got, "_dvocab_pick", None) is pick
    y = torch.randn(2, 50)                                       # a row without a pick: the shared buffer's stale pick is cleared
    got = LogitsProcessor._copy_logits_to_buffer(_fake_processor(), y, meta)
    assert got is buf and getattr(got, "_dvocab_pick", None) is None
    x2 = torch.randn(2, 50)
    x2._dvocab_pick = x2.argmax(-1, keepdim=True)
    got = LogitsProcessor._copy_logits_to_buffer(_fake_processor(scale=-1.0), x2, meta)
    assert getattr(got, "_dvocab_pick", None) is None, "a negative logit scale reverses the order: no pick"
    x3 = torch.randn(3, 50)                                      # another shape: no buffer, the float copy carries it
    x3._dvocab_pick = x3.argmax(-1, keepdim=True)
    got = LogitsProcessor._copy_logits_to_buffer(_fake_processor(), x3, meta)
    assert got is not buf and torch.equal(getattr(got, "_dvocab_pick"), x3.argmax(-1, keepdim=True))


def test_the_workers_top1_takes_the_pick_and_falls_back_to_argmax():
    from flliper.srt.speculative.eagle_worker_v2 import _draft_top1

    x = torch.randn(4, 30)
    ref = x.argmax(-1, keepdim=True)
    assert torch.equal(_draft_top1(x), ref)                      # no pick: torch.argmax
    fake = torch.tensor([[7], [8], [9], [10]])
    x._dvocab_pick = fake
    assert _draft_top1(x) is fake                                # the pick, as it is
    sel = torch.tensor([3, 1])
    assert torch.equal(_draft_top1(x, sel, x[sel]), fake[sel])   # through select_index
    x._dvocab_pick = torch.tensor([[1], [2]])                    # a pick of another row count is not this row's
    assert torch.equal(_draft_top1(x), ref)


def test_only_the_captured_draft_step_takes_the_pick():
    # the draft extend's top-1 runs outside the draft graph on the graph runner's output buffer, whose carried pick may stem from another
    # (eager) call -- only the draft step (captured with its row) takes the pick
    import inspect

    from flliper.srt.speculative import eagle_worker_v2 as ew

    src = inspect.getsource(ew)
    assert src.count("_draft_top1(") == 2, "the helper's def and the draft step only"
    step = inspect.getsource(ew.EagleDraftWorker.draft_forward)
    row = step.index("rows = logits_output.next_token_logits")
    # (rows a penalty has changed have another best: the pick is the head's own, torch.argmax asks again)
    assert row < step.index("if forward_batch.draft_penalties is None:", row) < step.index("_draft_top1(rows)", row) < step.index("topk_index = torch.argmax(rows, dim=-1, keepdim=True)", row)
