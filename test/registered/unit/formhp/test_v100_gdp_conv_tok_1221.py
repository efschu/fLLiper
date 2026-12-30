"""v100 1c: an INTER verify pass's GDP conv runs ONE token a program
(``_gdp_conv_tok_kernel``, grid columns x sequences x tokens) instead of one program walking the W tokens (``_gdp_conv_kernel``; trace
21.12. bs1: 3.75 us a call, 32 a round, 66 programs of one warp). In Triton's interpreter (a process of its own):

  * the token conv = the sequence conv BIT FOR BIT through ``gdp_step`` (INTER): the output y, the intermediate states, the pool's
    intermediate conv window -- widths 1..4, both tail layouts (the model's [slot, 3, C] and the pool's [slot, C, 3]), a padded slot;
  * decode steps and SPEC passes keep the sequence kernel (they commit the tail, which a token-parallel launch would race);
  * the boot selftest (``delta_tiles_selftest``, on the card) compares the two forms bit for bit; the switch: "tok" by default, "seq" the way back;
  * MUTANT: the committed rows c1, c2 never written to the window caught.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.kernels.ops.mamba import gdp_step as gs
    if mutant:
        import importlib.util, tempfile
        src = open(gs.__file__).read()
        a = "    if j == 0:\n        if PLACED:"
        assert src.count(a) == 1, a
        src = src.replace(a, "    if j == 99:\n        if PLACED:")
        path = tempfile.mkdtemp() + "/gdp_conv_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("gdp_conv_mutant", path)
        gs = importlib.util.module_from_spec(spec)
        sys.modules["gdp_conv_mutant"] = gs
        spec.loader.exec_module(gs)
    os.environ.pop("FLLIPER_ML5_GDP_CONV", None)
    assert gs.conv_form() == "tok", "on by default"
    H, K, V, R = 4, 32, 16, 2
    for w in (1, 2, 3, 4):
        for conv_cm in (False, True):
            kw, (ssm_shape, conv_shape) = gs.delta_tiles_case("cpu", H, K, V, R, width=w, dtype=torch.float32)
            if conv_cm:   # the pool's tail layout [slot, C, 3]
                kw["conv_buf"] = kw["conv_buf"].transpose(1, 2).contiguous()
            kw["slots"] = torch.tensor([2, -1], dtype=torch.int64)            # a padded row
            outs = []
            for form in ("seq", "tok"):
                a = dict(kw, s_buf=kw["s_buf"].clone(), conv_buf=kw["conv_buf"].clone())
                i_ssm = torch.zeros(ssm_shape, dtype=torch.float32)
                i_conv = torch.zeros(conv_shape, dtype=kw["lin"].dtype)
                y = gs.gdp_step(**a, inter=(i_ssm, i_conv, torch.tensor([1, 0], dtype=torch.int64)), conv_cm=conv_cm, conv=form)
                outs.append((y, i_ssm, i_conv, a["conv_buf"]))
            # the padded sequence's rows of y are never computed (both forms): the valid sequence's rows are compared
            assert torch.equal(outs[0][0][:w], outs[1][0][:w]), f"W {w} conv_cm {conv_cm}: y differ"
            for k_, what in ((1, "intermediate states"), (2, "intermediate conv window"), (3, "the tail (never written)")):
                assert torch.equal(outs[0][k_], outs[1][k_]), f"W {w} conv_cm {conv_cm}: {what} differ"
            assert torch.equal(outs[1][3], kw["conv_buf"]), "INTER: the tail is read, never written"
            print("CONVTOK", w, conv_cm)
    import inspect
    src = inspect.getsource(gs.delta_tiles_selftest)   # the boot runs it on the card (bf16, which the interpreter has no arithmetic for)
    assert 'for form in ("seq", "tok"):' in src and "conv one token a program differs from the sequence conv" in src
    os.environ["FLLIPER_ML5_GDP_CONV"] = "seq"
    assert gs.conv_form() == "seq"
except ImportError as exc:
    print(f"CONVTOK-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("CONVTOK-INTERP OK")
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_ML5_GDP_CONV", None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=1500)
    out = (r.stdout or "") + (r.stderr or "")
    if "CONVTOK-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "CONVTOK-INTERP OK" in r.stdout, out[-3000:]


def test_the_token_conv_is_the_sequence_conv_bit_for_bit():
    ok, out = _run()
    assert ok, out
    assert out.count("CONVTOK ") == 8, out


def test_mutant_without_the_committed_rows_in_the_window_is_caught():
    ok, out = _run(mutant=True)
    assert not ok and "intermediate conv window differ" in out, out
