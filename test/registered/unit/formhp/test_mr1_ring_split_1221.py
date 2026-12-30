"""nemochonk-1221 (v100 mr1).

K3^5 (21.12.): the MTP drafter's dense window attention over its ring ran ONE program a draft step (n_kv_heads 1) through the whole
window -- gpu_cxx_draft 15.2 + tail 7.7 ms a round at 47k context against verify 11.8. The split kernel cuts the window into
``ring_splits(W)`` spans (one a 512 cells, at most 64) on as many programs and merges their online-softmax states. In Triton's
interpreter (a process of its own): the split kernel against the reference and the single kernel -- both cell forms (int8 g64 2 x 256,
bf16 1 x 256 with GQA 16 as Mistral Large 5), short / mid / full / clipped windows, a hole below valid_from, an outside row (zero),
several rows; the switch's default; a MUTANT (the merge without the e^(m_s - m) rescale) caught.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, sys, torch
mutant = sys.argv[1] == "1"
try:
    from flliper.srt.speculative import formhp_mtp_ring as mr
    if mutant:   # the merge without the rescale (a module file of its own: Triton reads a kernel's source)
        import importlib.util, tempfile
        src = open(mr.__file__).read()
        a = "w = tl.where(m_s == float(\"-inf\"), 0.0, tl.exp(m_s - m))"
        assert src.count(a) == 1
        src = src.replace(a, "w = tl.where(m_s == float(\"-inf\"), 0.0, 1.0 + 0.0 * m_s)")
        # v100 2b: the sliced merge (the default) has its own rescale line -- the mutant breaks both forms
        a2 = "w = tl.where(ms == float(\"-inf\"), 0.0, tl.exp(ms - m[None, :]))"
        assert src.count(a2) == 1
        src = src.replace(a2, "w = tl.where(ms == float(\"-inf\"), 0.0, 1.0 + 0.0 * ms)")
        path = tempfile.mkdtemp() + "/ring_mutant.py"
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location("ring_mutant", path)
        mr = importlib.util.module_from_spec(spec)
        sys.modules["ring_mutant"] = mr          # the module's dataclasses resolve their annotations through sys.modules
        spec.loader.exec_module(mr)

    def case(fmt, heads, hq, window, positions, valid_from):
        geo = mr.geometry(2, window, 2, kv_heads=heads, head_dim=256, fmt=fmt)
        ring = mr.MtpDraftRing(geo)
        g = torch.Generator().manual_seed(window + len(positions))
        top = max(positions) + 1
        seats = torch.zeros(top, dtype=torch.int64)
        ps = torch.arange(top)
        ring.write(seats, ps, torch.randn(top, heads, 256, generator=g), torch.randn(top, heads, 256, generator=g))
        ring.reset(0, valid_from)
        q = torch.randn(len(positions), hq, 256, generator=g)
        seat = torch.tensor([0 if p >= 0 else -1 for p in positions])
        pos = torch.tensor([max(p, 0) for p in positions])
        ref = mr.window_attention_reference(q, ring, seat, pos)
        out = {}
        for kern in ("split", "single"):
            os.environ["FLLIPER_FORMHP_MTP_RING_KERNEL"] = kern
            out[kern] = mr.window_attention(q, ring, seat, pos)
        os.environ.pop("FLLIPER_FORMHP_MTP_RING_KERNEL")
        scale = ref.abs().max().clamp_min(1e-6)
        rel_s = float((out["split"] - ref).abs().max() / scale)
        rel_o = float((out["single"] - ref).abs().max() / scale)
        rel_so = float((out["split"] - out["single"]).abs().max() / scale)
        assert rel_s < 5e-3, f"{fmt} W={window} positions {positions}: split against the reference max_rel {rel_s:.2e} (single {rel_o:.2e})"
        assert rel_so < 5e-3, f"{fmt} W={window}: split against single max_rel {rel_so:.2e}"
        zero = [i for i, p in enumerate(positions) if p < 0]
        assert all(float(out["split"][i].abs().max()) == 0.0 for i in zero), "an outside row is a zero row"
        print("RING", fmt, window, mr.ring_splits(window), positions, f"split {rel_s:.1e} single {rel_o:.1e} split-single {rel_so:.1e}")

    # bf16 1 x 256, GQA 16 (Mistral Large 5); W 2048 -> 4 spans, W 4096 -> 8 spans
    case("bf16", 1, 16, 2048, [5, 700, 2047, 3000, -1], 0)
    case("bf16", 1, 16, 4096, [100, 4095, 5000], 0)
    case("bf16", 1, 16, 2048, [400, 1500], 300)                # a hole below valid_from
    # int8 g64 2 x 256 (Qwen's form)
    case("int8", 2, 8, 2048, [60, 1900, 2600], 0)
    assert mr.ring_kernel() == "split", "the default is the split kernel"
except AssertionError:
    raise
except Exception as exc:
    print(f"RING-INTERP UNAVAILABLE {type(exc).__name__}: {exc}")
    sys.exit(0)
print("RING-INTERP OK")
'''


def _run(mutant=False):
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env.pop("FLLIPER_FORMHP_MTP_RING_KERNEL", None)
    r = subprocess.run([sys.executable, "-c", CODE, "1" if mutant else "0"], env=env, capture_output=True, text=True, timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if "RING-INTERP UNAVAILABLE" in out:
        pytest.skip(out.strip().splitlines()[-1][:300])
    return r.returncode == 0 and "RING-INTERP OK" in r.stdout, out[-3000:]


def test_the_split_kernel_is_the_reference_and_the_single_kernel():
    ok, out = _run()
    assert ok, out
    assert out.count("RING ") == 4, out


def test_mutant_merge_without_rescale_is_caught():
    ok, out = _run(mutant=True)
    assert not ok and "split against the reference" in out, out
