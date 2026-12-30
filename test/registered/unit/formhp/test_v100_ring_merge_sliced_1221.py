"""v100 2b: the MTP drafter's ring merge slices the query rows of the GQA group and the head
dimension -- RING_MERGE_BG x RING_MERGE_BD a program -- and takes the spans as ONE tile (tile reductions instead of NSPLIT dependent steps;
device: the split attention's merge sliced alone stayed at 15.3 of 16.6 us) instead of ONE program a (row, kv head) reading every
span's partial output in turn (trace 21.12., Betrieb b455429624, bs1: ``_ring_merge_kernel`` 22.7 us a call, 3 calls a round). In
Triton's interpreter (a process of its own):

  * the sliced merge = the one-program merge to 1e-5 x (1 + |one|) (the span sums associate as a tree) through the split kernel's real path (``window_attention``): Mistral Large 5's
    form (bf16 1 x 256, GQA 16) and Qwen's (int8 g64 2 x 256, GQA 8), short / full / clipped windows, a hole below valid_from, an outside
    row (zero), several rows;
  * the boot's selftest (``merge_selftest``: full and masked GQA groups, empty spans, an empty row) passes and names itself;
  * the switch: "sliced" by default, "one" the way back; a head dim the slices do not divide keeps the one-program merge;
  * MUTANT: every program on the first head-dimension slice caught; MUTANT: every program on the first query rows caught.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1]
try:
    from flliper.srt.speculative import formhp_mtp_ring as mr
    if mutant != "0":   # a module file of its own: Triton reads a kernel's source
        import importlib.util, tempfile
        src = open(mr.__file__).read()
        if mutant == "dslice":
            a = "di = db * BD + tl.arange(0, BD)"
            b = "di = 0 * db + tl.arange(0, BD)"                      # every program the first slice: the others never written
        else:
            a = "gi = gb * BG + tl.arange(0, BG)"
            b = "gi = 0 * gb + tl.arange(0, BG)"
        assert src.count(a) == 1, a
        src = src.replace(a, b)
        path = tempfile.mkdtemp() + "/ring_merge_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("ring_merge_mutant", path)
        mr = importlib.util.module_from_spec(spec)
        sys.modules["ring_merge_mutant"] = mr          # the module's dataclasses resolve their annotations through sys.modules
        spec.loader.exec_module(mr)
    os.environ.pop("FLLIPER_FORMHP_MTP_RING_MERGE", None)
    assert mr.ring_merge_slices(16, 256) == (8, 16), "sliced by default"
    assert mr.ring_merge_slices(16, 200) == (0, 0), "a head dim the slices do not divide keeps the one-program merge"

    def case(fmt, heads, hq, window, positions, valid_from):
        geo = mr.geometry(2, window, 2, kv_heads=heads, head_dim=256, fmt=fmt)
        ring = mr.MtpDraftRing(geo)
        g = torch.Generator().manual_seed(window + len(positions) + hq)
        top = max(positions) + 1
        seats = torch.zeros(top, dtype=torch.int64)
        ps = torch.arange(top)
        ring.write(seats, ps, torch.randn(top, heads, 256, generator=g), torch.randn(top, heads, 256, generator=g))
        ring.reset(0, valid_from)
        q = torch.randn(len(positions), hq, 256, generator=g)
        seat = torch.tensor([0 if p >= 0 else -1 for p in positions])
        pos = torch.tensor([max(p, 0) for p in positions])
        out = {}
        os.environ["FLLIPER_FORMHP_MTP_RING_KERNEL"] = "split"
        for merge in ("one", "sliced"):
            os.environ["FLLIPER_FORMHP_MTP_RING_MERGE"] = merge
            out[merge] = mr.window_attention(q, ring, seat, pos)
        os.environ.pop("FLLIPER_FORMHP_MTP_RING_MERGE")
        os.environ.pop("FLLIPER_FORMHP_MTP_RING_KERNEL")
        dev = (out["sliced"] - out["one"]).abs()
        ok = bool((dev <= 1e-5 * (1.0 + out["one"].abs())).all())
        assert ok, f"{fmt} GQA {hq // heads} W={window} positions {positions}: sliced != one (max abs {float(dev.max()):.3e})"
        zero = [i for i, p in enumerate(positions) if p < 0]
        assert all(float(out["sliced"][i].abs().max()) == 0.0 for i in zero), "an outside row is a zero row"
        print("MERGE", fmt, window, mr.ring_splits(window), positions, f"sliced == one to {float(dev.max()):.1e}")

    case("bf16", 1, 16, 2048, [5, 700, 2047, 3000, -1], 0)        # Mistral Large 5: 1 x 256, GQA 16; 4 spans
    case("bf16", 1, 16, 4096, [100, 4095, 5000], 0)               # 8 spans, a clipped window
    case("bf16", 1, 16, 2048, [400, 1500], 300)                   # a hole below valid_from
    case("int8", 2, 8, 2048, [60, 1900, 2600], 0)                 # Qwen: int8 g64 2 x 256, GQA 8
    txt = mr.merge_selftest(torch.device("cpu"), 1, 256, mr.ring_splits(32768))
    assert txt.startswith("merge sliced BG 8 x BD 16") and "at 64 spans" in txt, txt
    print("SELFTEST", txt)
    os.environ["FLLIPER_FORMHP_MTP_RING_MERGE"] = "one"
    assert mr.ring_merge_slices(16, 256) == (0, 0)
    assert mr.merge_selftest(torch.device("cpu"), 1, 256, 4).startswith("merge one-program")
except ImportError as exc:     # only a missing package is "unavailable"
    print(f"MERGE-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("MERGE-INTERP OK")
'''


def _run(mutant="0"):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_FORMHP_MTP_RING_MERGE", None)
    env.pop("FLLIPER_FORMHP_MTP_RING_KERNEL", None)
    r = subprocess.run([sys.executable, "-c", CODE, mutant], env=env, capture_output=True, text=True, timeout=1200)
    out = (r.stdout or "") + (r.stderr or "")
    if "MERGE-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "MERGE-INTERP OK" in r.stdout, out[-3000:]


def test_the_sliced_merge_is_the_one_program_merge():
    ok, out = _run()
    assert ok, out
    assert out.count("MERGE ") == 4 and "SELFTEST merge sliced" in out, out


@pytest.mark.parametrize("mutant", ["dslice", "gslice"])
def test_mutants_are_caught(mutant):
    ok, out = _run(mutant)
    assert not ok and "AssertionError" in out and "sliced != one" in out, out
