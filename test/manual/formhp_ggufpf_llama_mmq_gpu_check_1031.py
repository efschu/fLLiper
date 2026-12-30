# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpf-1031: metal check of llama.cpp's MoE MMQ in the GGUF tier call (needs a card; run per card, inside a gpuq window).

  ssh -n host "docker run --rm --gpus '\\"device=0\\"' --entrypoint /opt/venv/bin/python \\
      -v /srv/rootfs/srv/flliper/wt-fl-ggufpf-1031:/w \\
      -v /srv/rootfs/models:/models:ro \\
      -e PYTHONPATH=/w/python -w /w <image> -m pytest test/manual/formhp_ggufpf_llama_mmq_gpu_check_1031.py -q -s"

On the REAL checkpoint's experts (layers 0 / 2 / 4: IQ3_S + IQ4_NL, IQ4_XS gate/up, Q8_0 down), S slots, K = 10, 30 % dead lanes:
* one mul_mat_id per type at prefill sizes: llama MMQ against the old kernel (live lanes) -- the same q8_1 integer dots, fp32
  order only: rel_fro < 1e-4 expected (the in-boot check accepts 1e-2);
* the whole tier call (masked_moe, fused chain) llama vs old: rel err < 1e-3;
* the in-boot real-data verdict (gguf_llama_mmq.verify) PASSES on this card;
* formhp-review5-1031: the down GEMM only where K = I is a whole number of 256-value MMQ steps (shape rule); the overread probe
  (test_down_overread_probe) shows what a 0xFF tail behind the last slot does at K = 640 (expected: NaN in the last row's column);
* timing of the tier call at T = 2048 / 10752 (CUDA events, median of 5) for both -- the number the prefill clock needs:
  formb225 host_tier_ms 1021.6 for 3008 rows (old), NVFP4 ~135 ms for 10752.
"""

from __future__ import annotations

import os

import pytest
import torch

SIBLING = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


def _arena(layer, S, dev):
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
    from flliper.srt.expfmt.loaders.gguf import open_checkpoint

    fg.set_boot_checkpoint(SIBLING)
    ck = open_checkpoint(SIBLING)
    projs = [tuple(ck.read_projection(layer, e, p) for p in ("gate_proj", "up_proj", "down_proj")) for e in range(S)]
    return ga.block_from_projections(projs, device=dev)


def _case(T, S, K=10, dead=0.3, seed=0):
    g = torch.Generator().manual_seed(seed + T)
    x = (torch.randn(T, 2560, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, S, (T, K), generator=g, dtype=torch.int32)
    ids[torch.rand(T, K, generator=g) < dead] = -1
    w = torch.rand(T, K, generator=g)
    return x, ids, w


def _with_llama(on: bool):
    os.environ["FLLIPER_FORMHP_GGUF_LLAMA_MMQ"] = "1" if on else "0"


@pytest.fixture(scope="module")
def blocks():
    dev = torch.device("cuda")
    from flliper.jit_kernel import gguf_llama_mmq as gl

    out = {}
    for layer in (0, 2, 4):
        blk = _arena(layer, 64, dev)
        for t in {blk.t1, blk.t3, blk.t2}:
            assert gl.prepare(int(t)), gl.state()
        out[layer] = blk
    return out


@pytest.mark.parametrize("layer", [0, 2, 4])
@pytest.mark.parametrize("T", [128, 777, 2048])
def test_single_mul_mat_id_llama_vs_old(blocks, layer, T):
    from flliper.jit_kernel import gguf_llama_mmq as gl
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk = blocks[layer]
    dev = blk.w2.device
    x, ids, _w = _case(T, blk.num_experts)
    ids = ids.to(dev)
    xf = x.to(dev).float()
    rt = ga._Routing(torch.where(ids >= 0, ids, 0), blk.num_experts, ids)
    w13 = blk.w13 if blk.w13 is not None else blk.w1
    rows = w13.shape[1]
    new = gl.gemm(xf, w13, rt.llama_route(int(blk.t1)), int(blk.t1), T, 10, False)
    ref = ga._mul_mat_id_old(xf, w13, blk.t1, rows, 10, T, rt)
    m = (ids >= 0).reshape(-1)
    a, b = new[m].double(), ref[m].double()
    rel = float((a - b).norm() / b.norm())
    print(f"layer {layer} type {blk.t1} T={T}: llama vs old rel_fro {rel:.2e}, max {float((a - b).abs().max()):.2e}")
    assert rel < 1e-4, rel
    # the down GEMM: lane rows -- formhp-review5-1031: only where K = I is a whole number of MMQ K steps OR (formhp-ggufpad-1031) the
    # stack carries zeroed guard rows behind every slot (the arena built here does: block_from_projections on the card)
    if not gl.shape_ok(int(blk.t2), T, blk.inter, int(blk.w2.stride(0)), tail_bytes=ga.slot_guard_bytes(blk.w2)):
        print(f"layer {layer} type {blk.t2} down K={blk.inter}: not a whole number of {gl.MMQ_ITER_K}-value steps -> old kernel")
        return
    h = torch.randn(T * 10, blk.inter, device=dev)
    new2 = gl.gemm(h, blk.w2, rt.llama_route(int(blk.t2)), int(blk.t2), T, 10, True)
    ref2 = ga._mul_mat_id_old(h, blk.w2, blk.t2, blk.hidden, 1, T * 10, rt)
    a, b = new2[m].double(), ref2[m].double()
    rel2 = float((a - b).norm() / b.norm())
    print(f"layer {layer} type {blk.t2} down T={T}: llama vs old rel_fro {rel2:.2e}")
    assert rel2 < 1e-4, rel2


@pytest.mark.parametrize("layer", [0, 2, 4])
def test_tier_call_llama_vs_old_and_verdict(blocks, layer):
    from flliper.jit_kernel import gguf_llama_mmq as gl
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk = blocks[layer]
    dev = blk.w2.device
    x, ids, w = _case(2048, blk.num_experts)
    _with_llama(False)
    ref = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True)
    _with_llama(True)
    got = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True)
    rel = float((got.double() - ref.double()).norm() / ref.double().norm())
    print(f"layer {layer}: tier call llama vs old rel {rel:.2e}; verdicts {gl.state()['verdict']}")
    assert rel < 1e-3, rel
    served = {blk.t1, blk.t3} | ({blk.t2} if gl.shape_ok(int(blk.t2), 2048, blk.inter, int(blk.w2.stride(0)),
                                                         tail_bytes=ga.slot_guard_bytes(blk.w2)) else set())
    for t in served:
        assert gl.verdict(int(t)) == "ok", gl.state()
    # formhp-review5-1031: both forms of a type that serves gate/up AND down were compared (one verdict per form)
    print(f"layer {layer}: verified forms {gl.state()['forms']}")


@pytest.mark.parametrize("layer", [0, 2, 4])
def test_down_overread_probe(blocks, layer):
    """formhp-review5-1031 evidence for the K-step shape rule: the down slot stack copied into a buffer whose tail behind the last slot
    is 0xFF (fp16 0xFFFF = NaN scales) vs a zero tail. At K = I = 640 (20 blocks of 32, K steps of 8 blocks) the last step reads 4 blocks
    past every row; the last slot's last row reads the tail. Expected: NaN rows with the 0xFF tail, the old kernel's numbers with the
    zero tail (= what llama.cpp's MATRIX_ROW_PADDING buys). Bypasses the shape rule on purpose (gl.gemm directly)."""
    from flliper.jit_kernel import gguf_llama_mmq as gl
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk = blocks[layer]
    if blk.inter % gl.MMQ_ITER_K == 0:
        pytest.skip("K = I is a whole number of steps here: nothing is read past a row")
    dev = blk.w2.device
    S, H, rb = blk.w2.shape
    T = 512
    ids = torch.full((T, 10), S - 1, dtype=torch.int32, device=dev)  # every lane on the LAST slot
    rt = ga._Routing(ids, S, ids)
    h = torch.randn(T * 10, blk.inter, device=dev)
    ref = ga._mul_mat_id_old(h, blk.w2, blk.t2, H, 1, T * 10, rt)
    out = {}
    for name, fill in (("ff", 0xFF), ("zero", 0)):
        buf = torch.full((S * H * rb + 4096,), fill, dtype=torch.uint8, device=dev)
        buf[: S * H * rb].copy_(blk.w2.reshape(-1))
        w = buf[: S * H * rb].view(S, H, rb)
        y = gl.gemm(h, w, rt.llama_route(int(blk.t2)), int(blk.t2), T, 10, True)
        out[name] = y
        nan_rows = int((~torch.isfinite(y)).any(dim=0).sum())
        rel = float((y.double() - ref.double()).norm() / ref.double().norm()) if torch.isfinite(y).all() else float("nan")
        print(f"layer {layer} type {blk.t2} K={blk.inter}: tail {name}: output columns with NaN/inf {nan_rows}, rel vs old {rel:.2e}")
    assert torch.isfinite(out["zero"]).all()
    # formhp-ggufpad-1031: the GUARDED stack (zeroed guard rows behind every slot) inside a buffer that is 0xFF everywhere else -- the
    # shape rule takes it, and it must be the old kernel's numbers (finite), whatever lies behind the stack
    g = ga.guard_rows(int(blk.t2), blk.inter)
    big = torch.full((S * (H + g) * rb + 4096,), 0xFF, dtype=torch.uint8, device=dev)
    full = big[: S * (H + g) * rb].view(S, H + g, rb)
    full[:, H:].zero_()
    wg = ga.tag_slot_guard(full, H)
    wg.copy_(blk.w2)
    assert gl.shape_ok(int(blk.t2), T, blk.inter, int(wg.stride(0)), tail_bytes=ga.slot_guard_bytes(wg))
    y = gl.gemm(h, wg, rt.llama_route(int(blk.t2)), int(blk.t2), T, 10, True)
    rel = float((y.double() - ref.double()).norm() / ref.double().norm())
    print(f"layer {layer} type {blk.t2} K={blk.inter}: guarded stack in 0xFF: finite {bool(torch.isfinite(y).all())}, rel vs old {rel:.2e}")
    assert torch.isfinite(y).all() and rel < 1e-4, rel


@pytest.mark.parametrize("T", [2048, 10752])
def test_timing(blocks, T):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk = _arena(0, 200, torch.device("cuda"))  # ~200 host slots per layer as in formb225 (slots/layer=198)
    dev = blk.w2.device
    x, ids, w = _case(T, blk.num_experts, dead=0.5)
    x, ids, w = x.to(dev), ids.to(dev), w.to(dev)
    res = {}
    for on in (False, True):
        _with_llama(on)
        ga.masked_moe(x, blk, ids, w, out_fp32=True)  # warm (and the verdict)
        ts = []
        for _ in range(5):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            ga.masked_moe(x, blk, ids, w, out_fp32=True)
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        res[on] = sorted(ts)[2]
    print(f"T={T} S=200 K=10 dead=50%: tier call old {res[False]:.2f} ms, llama {res[True]:.2f} ms, x{res[False] / res[True]:.1f} "
          f"(per layer; x48 layers = old {48 * res[False]:.0f} ms / llama {48 * res[True]:.0f} ms per chunk)")
