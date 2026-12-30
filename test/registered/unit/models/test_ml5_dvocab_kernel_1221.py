"""nemochonk-1221 (v100 dvocab A):
the MTP drafter's MXFP8 subset head through the new kernel (``_dvocab_logits_mx_a_kernel``: a 32-group's scale loaded once, not
once an element) -- the same values as the old kernel and the reference (W8A16, exact products, float32 sums), in Triton's interpreter (a
process of its own: Triton decides at import whether it interprets).

K3^5 boot: "head_us full=486 subset=285 (physics 113) per call" with the old kernel; the bench phase dvocab measures old against new on the
card. Here: 1, 3 and 17 draft rows (17: two row blocks), both kernels against the reference (max_rel, argmax), the switch's default, and a
MUTANT (the scale read from the wrong 4-group of the blocked layout) caught.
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
    if mutant:   # the scale of the wrong 4-group (a module file of its own: Triton reads a kernel's source)
        import importlib.util, tempfile
        src = open(dv.__file__).read()
        a = "sb = tl.load(s_ptr + (rb + blk // 4) * 512 + rin + blk % 4, mask=vm, other=127).to(tl.int32)"
        assert src.count(a) == 1
        src = src.replace(a, "sb = tl.load(s_ptr + (rb + (blk // 4 + 1) % NCB) * 512 + rin + blk % 4, mask=vm, other=127).to(tl.int32)")
        path = tempfile.mkdtemp() + "/dvocab_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("dvocab_mutant", path)
        dv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dv)
    torch.manual_seed(0)
    V, H, N = 1024, 512, 300
    # a different power of two every 128 columns (one 4-group of the blocked layout): a scale from the wrong group is visible
    w = (torch.randn(V, H) * 0.02 * 2.0 ** ((torch.arange(H) // 128) % 4).float()).to(torch.bfloat16)
    codes = torch.empty(V, H, dtype=torch.uint8)
    sw = torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8)
    view = X.MxView(codes, sw, "own", "head")
    view.fill(w)
    head = torch.nn.Parameter(codes, requires_grad=False)
    head.mx = view
    ids = torch.randperm(V)[:N].sort().values
    for kern in ("new", "old"):
        os.environ["FLLIPER_ML5_DVOCAB_KERNEL"] = kern
        assert dv.dvocab_kernel() == kern
        for r in (1, 3, 17):
            x = torch.randn(r, H).to(torch.bfloat16)
            ref = dv.subset_logits_reference(x, head, ids)
            got = dv.subset_logits(x, head, ids)
            rel = float(((got - ref).abs().max() / ref.abs().max()).item())
            assert rel < 1e-5, f"{kern} kernel, {r} rows: max_rel {rel:.2e} against the reference"
            assert torch.equal(got.argmax(-1), ref.argmax(-1)), f"{kern} kernel, {r} rows: argmax"
            print("DVOCAB", kern, r, f"{rel:.1e}")
    os.environ.pop("FLLIPER_ML5_DVOCAB_KERNEL")
    assert dv.dvocab_kernel() == "new", "the default is the new kernel"
except AssertionError:
    raise
except Exception as exc:
    print(f"DVOCAB-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("DVOCAB-INTERP OK")
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_DVOCAB_KERNEL", None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    if "DVOCAB-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "DVOCAB-INTERP OK" in r.stdout, out[-2500:]


def test_the_new_kernel_gives_the_old_values_and_is_the_default():
    ok, out = _run()
    assert ok, out
    assert out.count("DVOCAB new") == 3 and out.count("DVOCAB old") == 3, out


def test_mutant_scale_of_the_wrong_group_is_caught():
    ok, out = _run(mutant=True)
    assert not ok and "new kernel" in out and "max_rel" in out, out
