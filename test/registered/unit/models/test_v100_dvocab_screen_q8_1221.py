"""v100 3c: the draft head's
screen scores the 2-bit copy against the draft row as q8_1 (Basalt's: an int8 code a value, a scale and the scaled code sum a 32-group) with
ONE integer dot of the levels and the codes a group (dp4a on the card), at the call's own row count -- in Triton's interpreter (a process of
its own; the dp4a unpacked there):

  * ``_q8_rows_kernel`` = ``q8_rows_reference`` (codes equal, scales and sums to 1e-6);
  * the q8 screen's block winners = the float64 emulation of its arithmetic (``screen_scores_q8_reference``): the two best values of every
    64-row block to 1e-4 of the row's scale, their rows where the emulation's order is not a near-tie;
  * through ``subset_logits_screen`` (the default now): the peaked rows' pick = the exact head's argmax; the selftest's agreement >= 99 %;
  * the switch: "q8" by default, "fp16" the tl.dot kernel;
  * MUTANTS: the planes read in the wrong order, the level offset (-1.5 x the code sum) dropped -- caught.
Trace 21.12.: the fp16 screen 76 us a call (a 16-row activation tile for one draft row); Basalt 23.7 us for half the rows.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1]
try:
    from flliper.srt.models import ml5_mxfp8 as X
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
    if mutant != "0":
        import importlib.util, tempfile
        src = open(dv.__file__).read()
        if mutant == "planes":
            a, b = "lev = (wd >> (2 * i)) & 0x03030303", "lev = (wd >> (2 * (3 - i))) & 0x03030303"
        else:
            a, b = "acc += sg[None, :] * (d8[:, None] * pg - 1.5 * xs[:, None])", "acc += sg[None, :] * (d8[:, None] * pg - 0.0 * xs[:, None])"
        assert src.count(a) == 1, a
        src = src.replace(a, b)
        path = tempfile.mkdtemp() + "/dvocab_q8_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("dvocab_q8_mutant", path)
        dv = importlib.util.module_from_spec(spec)
        sys.modules["dvocab_q8_mutant"] = dv
        spec.loader.exec_module(dv)
    os.environ.pop("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", None)
    assert dv.screen_kernel() == "basalt", "the default since nemochonk-1223; a planar copy still goes through the q8 kernel"
    torch.manual_seed(0)
    V, H, N = 2048, 512, 1000
    w = (torch.randn(V, H) * 0.02).to(torch.bfloat16)
    codes = torch.empty(V, H, dtype=torch.uint8)
    sw = torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8)
    view = X.MxView(codes, sw, "own", "head")
    view.fill(w)
    head = torch.nn.Parameter(codes, requires_grad=False)
    head.mx = view
    ids = torch.randperm(V)[:N].sort().values
    lv, sc = dv.build_screen(view, ids)
    rows = dv._mx_rows(view, ids)
    # the q8 rows
    x = (torch.randn(5, H) * 2).to(torch.bfloat16)
    q, d, s = dv.q8_rows_reference(x)
    xq = torch.empty(5, H, dtype=torch.int8); xd = torch.empty(5, H // 32); xs = torch.empty(5, H // 32)
    dv._q8_rows_kernel[(5, 1)](x, xq, xd, xs, H // 32, x.stride(0), xq.stride(0), xd.stride(0), GB=32, IS_BF16=True, num_warps=4)
    assert torch.equal(xq, q), "the q8 codes"
    assert torch.allclose(xd, d, rtol=1e-6, atol=0) and torch.allclose(xs, s, rtol=1e-5, atol=1e-6), "the q8 scales / sums"
    # the block winners against the float64 emulation
    nb = (N + 63) // 64
    for n_r in (1, 3, 8):
        t = torch.randint(0, N, (n_r,))
        for name, xx in (("peaked", (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(n_r, H)).to(torch.bfloat16)),
                         ("random", torch.randn(n_r, H).to(torch.bfloat16))):
            cv, ci = dv.screen_candidates(xx, lv, sc, N, "q8")
            ref = dv.screen_scores_q8_reference(xx, lv, sc)                    # [R, N] float64
            blk = torch.full((n_r, nb * 64), float("-inf"), dtype=torch.float64)
            blk[:, :N] = ref
            top = blk.view(n_r, nb, 64).topk(3, dim=-1)
            scale = float(ref.abs().max())
            want_v = top.values[..., :2].reshape(n_r, -1)
            got_v = cv.double()
            fin = torch.isfinite(want_v)
            dv_ = float((got_v[fin] - want_v[fin]).abs().max()) / scale
            assert dv_ < 1e-4, f"{name} rows {n_r}: the block winners' scores differ from the emulation ({dv_:.2e})"
            want_i = (top.indices[..., :2] + torch.arange(nb)[None, :, None] * 64).reshape(n_r, -1)
            gaps = torch.stack([top.values[..., 0] - top.values[..., 1], top.values[..., 1] - top.values[..., 2]], -1).reshape(n_r, -1)
            clear = gaps > 1e-3 * scale
            assert torch.equal(ci[clear & fin], want_i[clear & fin]), f"{name} rows {n_r}: the block winners' rows"
            print("Q8", name, n_r, f"scores {dv_:.1e}")
    # end to end (the default screen)
    t = torch.randint(0, N, (8,))
    xp = (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(8, H)).to(torch.bfloat16)
    got = dv.subset_logits_screen(xp, view, ids, lv, sc, ncand=32)
    assert torch.equal(got.argmax(-1), dv.subset_logits_reference(xp, head, ids).argmax(-1)), "peaked: the pick is not the exact argmax"
    ar, ap, gaps = dv.screen_selftest(head, ids, lv, sc, rows=32)
    assert (ar + ap) / 2.0 >= 99.0, f"selftest agreement random {ar:.2f} peaked {ap:.2f}"
    print("Q8 selftest", ar, ap)
    os.environ["FLLIPER_ML5_DVOCAB_SCREEN_KERNEL"] = "fp16"
    assert dv.screen_kernel() == "fp16"
except ImportError as exc:
    print(f"Q8-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("Q8-INTERP OK")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    for k in ("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", "FLLIPER_ML5_DVOCAB_SCREEN", "FLLIPER_ML5_DVOCAB_RESCORE", "FLLIPER_ML5_DVOCAB_PICK"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1800)
    out = (r.stdout or "") + (r.stderr or "")
    if "Q8-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "Q8-INTERP OK" in r.stdout, out[-3000:]


def test_the_q8_screen_is_its_emulation_and_keeps_the_pick():
    ok, out = _run()
    assert ok, out
    assert out.count("Q8 peaked") == 3 and out.count("Q8 random") == 3 and "Q8 selftest" in out, out


@pytest.mark.parametrize("mutant", ["planes", "offset"])
def test_mutants_are_caught(mutant):
    ok, out = _run(mutant)
    assert not ok and "AssertionError" in out and "block winners" in out, out
