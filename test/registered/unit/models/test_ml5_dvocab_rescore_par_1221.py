"""v100 3a: the MTP drafter's screen rescores its candidates with
``_dvocab_rescore_par_kernel`` -- RESCORE_CB candidates a program, RESCORE_BK keys a step, the candidate read through the top-k positions
inside the kernel, the exact value written straight into the -inf logits row -- in Triton's interpreter (a process of its own):

  * "par" = "one" (the one-program rescore it replaces): the same finite positions (the candidates), their logits to 1e-5 of the row's
    largest, the same argmax -- random and peaked rows, 1 and 8 rows, two hidden sizes (2 and 3 steps of RESCORE_BK keys), a candidate
    count that is no multiple of RESCORE_CB (masked);
  * "par" against the exact subset head (torch on the MXFP8 rows): the candidates' logits to 1e-5;
  * the boot's selftest (``rescore_selftest``) passes and names itself; the switch: "par" by default, "one" the way back;
  * MUTANT: the candidate read at its slot instead of through the top-k position caught; MUTANT: the scale of the next 32-group caught.
Trace 21.12. (Betrieb b455429624, bs1): the one-program rescore 43.7 us a call, 3 calls a round.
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
    if mutant != "0":   # a module file of its own: Triton reads a kernel's source
        import importlib.util, tempfile
        src = open(dv.__file__).read()
        if mutant == "slot":
            a = "cand = tl.load(ci_ptr + r * stride_ci + p, mask=jm, other=0)"
            b = "cand = tl.load(ci_ptr + r * stride_ci + j, mask=jm, other=0)"
        else:
            a = "blk = (k0 + kk) // 32                                                   # [BK] the key's 32-group"
            b = "blk = (k0 + kk) // 32 + 1"
        assert src.count(a) == 1, a
        src = src.replace(a, b)
        path = tempfile.mkdtemp() + "/dvocab_rescore_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("dvocab_rescore_mutant", path)
        dv = importlib.util.module_from_spec(spec)
        sys.modules["dvocab_rescore_mutant"] = dv
        spec.loader.exec_module(dv)
    torch.manual_seed(0)
    os.environ.pop("FLLIPER_ML5_DVOCAB_RESCORE", None)
    assert dv.rescore_kernel() == "par", "on by default"
    for V, H, N in ((2048, 512, 1000), (2048, 768, 1100)):     # the screen's copy needs H a multiple of 256: 2 and 3 steps of 256 keys;
                                                                # N >= 1024 offers >= 32 block winners (the one-program kernel: a power of 2)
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
        for n_r in (1, 8):
            t = torch.randint(0, N, (n_r,))
            xp = (rows[t] / rows[t].norm(dim=-1, keepdim=True) * 30.0 + torch.randn(n_r, H)).to(torch.bfloat16)
            xr = torch.randn(n_r, H).to(torch.bfloat16)
            for name, x in (("peaked", xp), ("random", xr)):
                ref = dv.subset_logits_reference(x, head, ids)
                for nc in (16, 32):
                    a = dv.subset_logits_screen(x, view, ids, lv, sc, ncand=nc, rescore="par")
                    b = dv.subset_logits_screen(x, view, ids, lv, sc, ncand=nc, rescore="one")
                    fa, fb = torch.isfinite(a), torch.isfinite(b)
                    assert torch.equal(fa, fb), f"H {H} {name} rows {n_r} nc {nc}: par and one differ in their candidates"
                    s = float(b[fb].abs().max())
                    mr = float((a[fa] - b[fb]).abs().max()) / s
                    assert mr < 1e-5, f"H {H} {name} rows {n_r} nc {nc}: par vs one max_rel {mr:.2e}"
                    assert torch.equal(a.argmax(-1), b.argmax(-1)), f"H {H} {name} rows {n_r} nc {nc}: another argmax"
                    me = float((a[fa] - ref[fa]).abs().max()) / float(ref[fa].abs().max())
                    assert me < 1e-5, f"H {H} {name} rows {n_r} nc {nc}: par vs the exact head max_rel {me:.2e}"
                # a candidate count that is no multiple of RESCORE_CB: the masked tail; the exact head is the reference
                a = dv.subset_logits_screen(x, view, ids, lv, sc, ncand=12, rescore="par")
                fa = torch.isfinite(a)
                assert int(fa.sum(-1).min()) == 12 and int(fa.sum(-1).max()) == 12, f"12 candidates a row, got {fa.sum(-1).tolist()}"
                me = float((a[fa] - ref[fa]).abs().max()) / float(ref[fa].abs().max())
                assert me < 1e-5, f"H {H} {name} rows {n_r} nc 12: par vs the exact head max_rel {me:.2e}"
                print("RESCORE", H, name, n_r, f"par=one exact max_rel {me:.1e}")
        txt = dv.rescore_selftest(view, ids, lv, sc, rows=4)
        assert txt.startswith("rescore par=one"), txt
    os.environ["FLLIPER_ML5_DVOCAB_RESCORE"] = "one"
    assert dv.rescore_kernel() == "one"
    os.environ["FLLIPER_ML5_DVOCAB_RESCORE"] = "par"
    assert dv.rescore_kernel() == "par"
except ImportError as exc:     # only a missing package is "unavailable"; every other failure is a failure
    print(f"RESCORE-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("RESCORE-INTERP OK")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_DVOCAB_RESCORE", None)
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1800)
    out = (r.stdout or "") + (r.stderr or "")
    if "RESCORE-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "RESCORE-INTERP OK" in r.stdout, out[-3000:]


def test_the_parallel_rescore_is_the_one_program_rescore():
    ok, out = _run()
    assert ok, out
    assert out.count("RESCORE ") == 8, out


@pytest.mark.parametrize("mutant,why", [("slot", "differ in their candidates"), ("group", "par vs one max_rel")])
def test_mutants_are_caught(mutant, why):
    ok, out = _run(mutant)
    assert not ok and "AssertionError" in out and why in out, out
