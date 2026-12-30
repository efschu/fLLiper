"""nemochonk-1220 (v100 r1-r3, main): the routing kernel, the clamped ReLU^2 with ROUND_FIRST
and the float32 add -- in Triton's interpreter (a process of its own: Triton decides at import whether it interprets), against the torch
chains they replace.

The interpreter's libdevice is numpy's (exp, tanh), not CUDA's: bit equality to the card's torch chains is what the boot checks on the card
(models.mistral_large_5.glue_selftest, "ML5-GLUE SELFTEST OK ..."); here: the routing kernel's CHOICE (equal keys built from equal
logits, so both sides see equal keys whatever their exp), the weights to 1e-6, the activation to one bf16 step in both modes, the add
bit for bit (an IEEE float32 add is one everywhere) -- and one MUTANT a point.

g1c (21.12.): the routing case runs under the default dtypes the loader sets around the selftest (``set_default_torch_dtype``: float32,
bfloat16 on the host, float16 below sm80) and reproduces the K3'''' boot stop (g1's comparison under the bf16 default).
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import sys, torch
what, mutant = sys.argv[1], (sys.argv[2] if sys.argv[2] != "0" else "")
try:
    if what == "route":
        from flliper.kernels.ops.moe import ml5_route as R
        if mutant:   # a module file of its own: Triton reads a kernel's source
            import importlib.util, tempfile
            src = open(R.__file__).read()
            if mutant == "index":       # the higher index among equal keys
                pairs = [("idx = tl.min(tl.where(keys == mx, offs, BLOCK_E), axis=0)", "idx = tl.max(tl.where(keys == mx, offs, -1), axis=0)")]
            else:                       # "rowsdtype": the torch chain of the checks in the rows' dtype (as g1 / g1b had it)
                pairs = [("    lf = logits.float()\n    bf = None if bias is None else bias.float()\n", "    lf = logits\n    bf = bias\n"),
                         ("    logits = logits.float()\n    bias = None if bias is None else bias.float()\n", "")]
            for a, b in pairs:
                assert src.count(a) == 1, a
                src = src.replace(a, b)
            path = tempfile.mkdtemp() + "/ml5_route_mutant.py"
            open(path, "w").write(src)
            spec = importlib.util.spec_from_file_location("ml5_route_mutant", path)
            R = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(R)

        def rows(g):      # the selftest's rows, drawn WITHOUT a dtype as g1 drew them: the default's
            lg = torch.randn(32, 512, generator=g) * 2.0
            lg[0, 5] = lg[0, 9] = lg[0, 300] = lg[0].max() + 1.0                       # equal keys inside the top-k
            lg[1, :] = 0.25                                                             # all equal
            lg[2, 100] = lg[2, 400] = lg[2, 7] = lg[2].topk(10).values[-1].item()       # equal keys straddling the 10th place
            return lg

        # the loader runs the selftest inside set_default_torch_dtype(model dtype): bf16 on the host, fp16 below sm80
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            torch.set_default_dtype(dt)
            g = torch.Generator().manual_seed(1220)
            lg = rows(g)
            for bias, logit_space in ((torch.zeros(512), False), (torch.randn(512, generator=g) * 0.05, False),
                                      (torch.randn(512, generator=g) * 0.05, True), (None, False)):
                chk = R.route_check(lg, bias, logit_space, 10, 3.16)
                assert not chk["rule_rows"], f"{dt}: the kernel's choice is not its rule on its own keys: {chk['describe'](chk['rule_rows'][0])}"
                assert chk["sigmoid_ulp_max"] <= chk["sigmoid_ulps_max"], (f"{dt}: the kernel's scores deviate from torch's float32 sigmoid "
                                                                          f"by {chk['sigmoid_ulp_max']} ulps")
                print("ROUTE", str(dt).split(".")[-1], "bias", bias is not None, logit_space, "sigmoid ulp max", chk["sigmoid_ulp_max"],
                      "tie tol", chk["tie_tol_ulps"], "torch rows at tied keys", chk["explained_rows"])
                assert not chk["unexplained_rows"], (f"{dt}: rows differing from torch without a tie at the 10th place "
                                                     f"{chk['unexplained_rows']}: {chk['describe'](chk['unexplained_rows'][0])}")
                if bias is None or float(bias.abs().sum()) == 0.0:
                    assert chk["ids"][1].tolist() == list(range(10)), f"all equal: {chk['ids'][1].tolist()}"
                    assert chk["ids"][0][:3].tolist() == [5, 9, 300], f"equal keys inside the top-k by index: {chk['ids'][0].tolist()}"
                    tied = [i for i in range(512) if lg[2, i] == lg[2, 100]]
                    above = int((lg[2] > lg[2, 100]).sum())
                    assert sorted(set(chk["ids"][2].tolist()) & set(tied)) == tied[: 10 - above], "boundary ties: the lower indices"
            torch.set_default_dtype(torch.float32)
        # what had stopped a start, reproduced: g1's comparison -- the kernel's set against torch.topk on keys in the ROWS'
        # dtype (g1's route_reference) -- under the loader's bf16 default
        for dt in (torch.float32, torch.bfloat16):
            torch.set_default_dtype(dt)
            lg = rows(torch.Generator().manual_seed(1220))
            bias = torch.zeros(512)
            ids, _ = R.route_topk(lg.float(), bias.float(), False, 10, 3.16)
            keys_g1 = torch.sigmoid(lg) + bias
            ids_g1 = keys_g1.topk(10, dim=-1).indices
            trips = [r for r in range(32) if sorted(ids[r].tolist()) != sorted(ids_g1[r].tolist())]
            print("G1-TRIPS", str(dt).split(".")[-1], len(trips), trips[:8], "reference keys", str(keys_g1.dtype).split(".")[-1])
            torch.set_default_dtype(torch.float32)
    elif what == "relu2":
        from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_new
        # float16: the interpreter emulates bfloat16 casts by truncation (seen 23:23Z: 25 % one step off in both directions of the
        # modes), numpy's float16 cast rounds to nearest even as the card's cvt does -- the modes' arithmetic is the same either way
        x = (torch.randn(4, 4096, generator=torch.Generator().manual_seed(3)) * 20.0).to(torch.float16)
        for rf in (False, True):
            got = clamped_relu2_new(x, 16.0, (not rf) if mutant else rf)
            c = 16.0 * torch.tanh(x.float() / 16.0)
            want = torch.relu(c.to(x.dtype)).square() if rf else torch.relu(c).square().to(x.dtype)
            gi, wi = got.view(torch.int16).int(), want.view(torch.int16).int()      # float16 bits
            # two steps at most: numpy's tanh against torch's can put c on the other side of a float16 rounding point, and the routed
            # mode squares that rounded c (one step of c = two of c^2); 99 % equal -- the modes swapped fall far below that
            far = int(((gi - wi).abs() > 2).sum())
            same = float((gi == wi).float().mean())
            assert far == 0 and same > 0.99, f"round_first={rf}: {far} values more than two steps off, {same:.4f} equal"
    else:
        from flliper.kernels.ops.elementwise.add_f32 import add_f32
        g = torch.Generator().manual_seed(5)
        a = torch.randn(3, 3072, generator=g).to(torch.bfloat16)
        b = (torch.randn(3, 3072, generator=g) * (1e-3 if not mutant else 1.0)).to(torch.bfloat16)
        got = add_f32(a, b if not mutant else b.flip(0))
        assert torch.equal(got.view(torch.int32), (a.float() + b.float()).view(torch.int32)), "add bits"
except AssertionError:
    raise
except Exception as exc:
    print(f"GLUE-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("GLUE-INTERP OK")
'''


def _run(what, mutant=""):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", CODE, what, mutant or "0"], env=env, capture_output=True, text=True, timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    if "GLUE-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "GLUE-INTERP OK" in r.stdout, out[-2500:]


def test_the_routing_kernel_keeps_its_rule_under_every_default_dtype():
    """r1 / g1b / g1c: exactly its RULE on its own keys (the k largest, equal keys by the lower index: all equal -> 0..9, equal keys
    inside the top-k in index order, equal keys straddling the 10th place -> the lower indices), with and without the bias, both bias
    spaces; against the float32 torch chain only rows with keys tied at the 10th place differ -- with the rows drawn under each default
    dtype the loader may set (float32, bfloat16, float16). And the boot stop of 21.12. REPRODUCED: g1's comparison
    (torch.topk on keys in the rows' dtype) trips under the bf16 default (16 of 32 rows on the box's CPU)."""
    ok, out = _run("route")
    assert ok, out
    trips = {ln.split()[1]: int(ln.split()[2]) for ln in out.splitlines() if ln.startswith("G1-TRIPS")}
    assert trips.get("bfloat16", 0) > 0, out
    assert "reference keys bfloat16" in out, out


def test_mutant_route_higher_index_among_equal_keys_is_caught():
    ok, out = _run("route", mutant="index")
    assert not ok and "AssertionError" in out and "not its rule" in out, out


def test_mutant_route_check_in_the_rows_dtype_is_caught():
    """The check as g1 / g1b had it (the torch chain in the rows' dtype) under the loader's bf16 default: rows without a tie at the
    10th place differ -- the boot's failure, caught."""
    ok, out = _run("route", mutant="rowsdtype")
    assert not ok and "AssertionError" in out and "bfloat16" in out, out


def test_the_relu2_kernel_is_the_torch_chain_in_both_modes():
    """r2: ROUND_FIRST=False (dense / shared, square in float32) and True (routed) -- the interpreter's tanh is numpy's: one bf16 step
    at most, 99 % equal; bit equality on the card is the boot's selftest."""
    ok, out = _run("relu2")
    assert ok, out


def test_mutant_relu2_modes_swapped_is_caught():
    ok, out = _run("relu2", mutant="1")
    assert not ok and "AssertionError" in out, out


def test_the_add_kernel_is_bit_for_bit():
    ok, out = _run("add")
    assert ok, out


def test_mutant_add_on_other_operands_is_caught():
    ok, out = _run("add", mutant="1")
    assert not ok and "AssertionError" in out, out


def test_the_switches_are_on_by_default_and_the_cpu_keeps_the_chains():
    """ON unless 0; a CPU tensor never takes a kernel (route / relu2 / add: the torch chains in the CPU tests)."""
    code = ("import torch; from flliper.srt.models import mistral_large_5 as M; "
            "print('SW', M.ROUTE_FUSED, M.GLUE_FUSED)")
    base = {k: v for k, v in os.environ.items() if k not in ("FLLIPER_ML5_ROUTE_FUSED", "FLLIPER_ML5_GLUE_FUSED")}
    base["CUDA_VISIBLE_DEVICES"] = ""
    for env, want in ((base, "SW True True"), (dict(base, FLLIPER_ML5_ROUTE_FUSED="0"), "SW False True")):
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert want in r.stdout, (r.stdout + r.stderr)[-1500:]
