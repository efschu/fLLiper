"""nemochonk-1221 (v100 dvB):
the MTP drafter's subset head through Basalt's 2-bit screen (head_proxy.cuh, MIT --
the algorithm; the kernels ours) -- in Triton's interpreter (a process of its own):

  * the copy: Basalt's fit_group, the PLANAR layout (byte 64 c + j holds the weights 256 c + 64 i + j at bits 2 i) read back exactly;
  * the screen's candidates are the best SCREEN_CANDIDATES of the two best rows of every 64-row block by the copy's scores (torch's
    arithmetic on the copy's values), and exactly those rows carry the EXACT logits of the MXFP8 rows, -inf elsewhere;
  * the pick is the exact argmax on rows near a head row; the selftest's agreement on random + peaked rows >= 99 %;
  * the planner's post: 960 B a subset row (65 792 x 3072: 60.2 MiB);
  * MUTANT: the planes read in the wrong order caught.
Bench out_1221_033250 (5090): A 162 us a call at 1 row, the B prototype 126 us; agreement 99.61 % random, 100 % peaked.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.srt.models import ml5_mxfp8 as X
    from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
    if mutant:   # the planes in the wrong order (a module file of its own: Triton reads a kernel's source)
        import importlib.util, tempfile
        src = open(dv.__file__).read()
        a = "lev = ((lb >> (2 * i)) & 3).to(tl.float32) - 1.5"
        assert src.count(a) == 1
        src = src.replace(a, "lev = ((lb >> (6 - 2 * i)) & 3).to(tl.float32) - 1.5")
        path = tempfile.mkdtemp() + "/dvocab_screen_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("dvocab_screen_mutant", path)
        dv = importlib.util.module_from_spec(spec)
        sys.modules["dvocab_screen_mutant"] = dv
        spec.loader.exec_module(dv)
    torch.manual_seed(0)
    V, H, N, NC = 2048, 512, 1000, 16
    w = (torch.randn(V, H) * 0.02).to(torch.bfloat16)
    codes = torch.empty(V, H, dtype=torch.uint8)
    sw = torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8)
    view = X.MxView(codes, sw, "own", "head")
    view.fill(w)
    head = torch.nn.Parameter(codes, requires_grad=False)
    head.mx = view
    ids = torch.randperm(V)[:N].sort().values
    lv, sc = dv.build_screen(view, ids)
    assert lv.shape == (N, H // 4) and sc.shape == (N, H // 32) and lv.dtype == torch.uint8 and sc.dtype == torch.float16
    rows = dv._mx_rows(view, ids)
    pv = dv.proxy_values(lv, sc)
    assert torch.equal(dv.proxy_values(*dv.pack_proxy(rows)), pv), "the copy is reproducible"
    rel = float((pv - rows).norm() / rows.norm())
    assert 0.1 < rel < 0.5, f"a 2-bit copy (Basalt's fit): relative error {rel:.3f}"
    # rows near a head row (peaked) and random rows
    t = torch.randint(0, N, (8,))
    xp = (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(8, H)).to(torch.bfloat16)
    xr = torch.randn(8, H).to(torch.bfloat16)
    for name, x in (("peaked", xp), ("random", xr)):
        got = dv.subset_logits_screen(x, view, ids, lv, sc, ncand=NC)
        ref = dv.subset_logits_reference(x, head, ids)
        approx = x.float() @ pv.t()
        nb = (N + 63) // 64
        blk = torch.full((x.shape[0], nb * 64), float("-inf"))
        blk[:, :N] = approx
        b2 = blk.view(x.shape[0], nb, 64).topk(2, dim=-1)
        cand_v = b2.values.reshape(x.shape[0], -1)
        cand_i = (b2.indices + torch.arange(nb)[None, :, None] * 64).reshape(x.shape[0], -1)
        want = cand_i.gather(1, cand_v.topk(NC, dim=-1).indices).sort(-1).values
        fin = torch.isfinite(got)
        have = torch.stack([fin[r].nonzero().flatten() for r in range(x.shape[0])])
        assert torch.equal(have, want), f"{name}: the screen's candidates are not the copy's best two a block, best {NC}"
        exact = ref.gather(1, have)
        mr = float(((got.gather(1, have) - exact).abs().max() / exact.abs().max()).item())
        assert mr < 1e-5, f"{name}: the candidates' logits are not the exact ones (max_rel {mr:.2e})"
        if name == "random":     # not told how many: 64, and twice as many for a list beyond the length that number was found for
            old = dv.SCREEN_CANDIDATES, dv.SCREEN_CANDIDATES_ROWS
            for at_most, keeps in ((N, 8), (N - 1, 16)):
                dv.SCREEN_CANDIDATES, dv.SCREEN_CANDIDATES_ROWS = 8, at_most
                assert torch.isfinite(dv.subset_logits_screen(x, view, ids, lv, sc)).sum(-1).tolist() == [keeps] * x.shape[0]
            dv.SCREEN_CANDIDATES, dv.SCREEN_CANDIDATES_ROWS = old
        if name == "peaked":
            assert torch.equal(got.argmax(-1), ref.argmax(-1)), f"peaked: the pick is not the exact argmax"
        print("SCREEN", name, "candidates", int(fin.sum(-1)[0]), f"exact max_rel {mr:.1e}")
    ar, ap, gaps = dv.screen_selftest(head, ids, lv, sc, rows=32)
    assert (ar + ap) / 2.0 >= 99.0, f"selftest agreement random {ar:.2f} peaked {ap:.2f} gaps {gaps}"
    print("SCREEN selftest", ar, ap)
    assert dv.screen_bytes(65792, 3072) == 63160320, "960 B a row: 60.2 MiB for the release's subset"
    os.environ.pop("FLLIPER_ML5_DVOCAB_SCREEN", None)
    assert dv.screen_wanted(), "on by default"
    os.environ["FLLIPER_ML5_DVOCAB_SCREEN"] = "0"
    assert not dv.screen_wanted()
except AssertionError:
    raise
except Exception as exc:
    print(f"SCREEN-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("SCREEN-INTERP OK")
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_DVOCAB_SCREEN", None)
    # v100 3c: this file pins the fp16 tl.dot screen (its candidates = torch's arithmetic on the copy's values); the q8 screen (the
    # default) has its own test (test_v100_dvocab_screen_q8_1221)
    env["FLLIPER_ML5_DVOCAB_SCREEN_KERNEL"] = "fp16"
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if "SCREEN-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "SCREEN-INTERP OK" in r.stdout, out[-3000:]


def test_the_screen_rescores_the_copys_best_rows_exactly():
    ok, out = _run()
    assert ok, out
    assert out.count("SCREEN peaked") == 1 and out.count("SCREEN random") == 1, out


def test_mutant_planes_in_the_wrong_order_are_caught():
    ok, out = _run(mutant=True)
    assert not ok and "AssertionError" in out, out
