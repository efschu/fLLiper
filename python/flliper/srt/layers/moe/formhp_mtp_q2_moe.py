# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-Q2MOE (D4-M1): the MTP drafter's routed experts in Basalt Q2_0 (2.25 bit: fp16 d per 64 weights, codes {-1,0,1,2}).

Bestand (checked 04.11.): the GGUF MoE path (``gguf.fused_moe_gguf`` / ``ggml_moe_a8(_vec)``) knows ggml Q2_K..Q6_K, Q4_0..Q8_0 and IQ
types, not Basalt's Q2_0 (a different block: 64 weights, one fp16 scale, an asymmetric level set, model_sections.py:360-384); Marlin
has 4/8-bit weights only; the expfmt "grouped" formats are 4/8-bit too. Basalt's own CUDA (dec_moe.cuh grouped hit kernels) needs q8_1
activations and its blob layout inside a C++ engine. So this is a small Triton grouped mat-vec in the drafter's numerics -- W2A16:
bf16 activations, the weights dequantised in registers, fp32 accumulation, an fp32 SwiGLU intermediate (no 8-bit re-quantisation of
the activations: cheaper to keep exact than to save the 2 KiB) -- for the decode/draft shapes (rows = seats, <= 64), plus a torch
reference that also serves large-M forwards (a prefill's draft extend under NEXTN, never captured).

Pair p = (token t, slot j) of ``topk_ids`` [M, k]: kernel 1 computes the 2I gate/up rows of expert e_p for token t, the SwiGLU runs on the
[P, 2I] fp32 result, kernel 2 computes the H down rows on the [P, I] intermediate; the routing weights and the k-sum are one torch op.
Device-only, no host sync (graph-capture safe): the pair index vectors are built with ``arange`` on the device.

Fremdprojekte: Basalt dec_moe.cuh dm_glue_gu1 / launch_down (MIT) -- adopted: the format, the per-pair grouping idea; not adopted: the
q8_1 activation path (int8 dot products) and the C++ plan; vLLM/SGLang ``fused_moe`` Triton (Apache-2.0) -- the [pair, n-block] grid
pattern; llama.cpp ``mul_mat_vec_q`` (MIT) -- not used (no Q2_0 type).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-MTP-Q2MOE"
def dense_fallback_m() -> int:
    """Above this many tokens the torch reference runs (eager prefill-sized forwards; the Triton kernel is a mat-vec):
    ``FLLIPER_FORMHP_MTP_Q2_TRITON_MAX_M`` (environ.py, default 64)."""
    from flliper.srt.environ import envs

    return int(envs.FLLIPER_FORMHP_MTP_Q2_TRITON_MAX_M.get())
BLOCK_N = 64

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 -- CPU-only environments run the reference
    triton = None
    tl = None
    _HAVE_TRITON = False

_KERNEL_OK = {"ok": True}


def kernel_ok() -> bool:
    return bool(_KERNEL_OK["ok"])


def set_kernel_ok(ok: bool) -> None:
    _KERNEL_OK["ok"] = bool(ok)


def _interpret() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


if _HAVE_TRITON:

    @triton.jit
    def _q2_rows_kernel(x_ptr, xrow_ptr, eid_ptr, codes_ptr, d_ptr, out_ptr, N, K, stride_xm, stride_ce, stride_cn, stride_de,
                        stride_dn, stride_om, BLOCK_N: tl.constexpr):
        p = tl.program_id(0)
        nb = tl.program_id(1)
        row = tl.load(xrow_ptr + p)
        e = tl.load(eid_ptr + p)
        n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = (n < N) & (e >= 0)
        e_safe = tl.maximum(e, 0)
        kk = tl.arange(0, 64)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for kb in range(0, K // 64):
            k = kb * 64 + kk
            xv = tl.load(x_ptr + row * stride_xm + k).to(tl.float32)
            byte = tl.load(codes_ptr + e_safe * stride_ce + n[:, None] * stride_cn + (k[None, :] // 4), mask=nmask[:, None],
                           other=0).to(tl.int32)
            q = (byte >> ((k[None, :] % 4) * 2)) & 3
            d = tl.load(d_ptr + e_safe * stride_de + n * stride_dn + kb, mask=nmask, other=0.0).to(tl.float32)
            w = (q - 1).to(tl.float32) * d[:, None]
            acc += tl.sum(w * xv[None, :], axis=1)
        tl.store(out_ptr + p * stride_om + n, acc, mask=n < N)


def _rows_triton(x: torch.Tensor, xrow: torch.Tensor, eid: torch.Tensor, codes: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    p = int(xrow.shape[0])
    n, kq = int(codes.shape[1]), int(codes.shape[2])
    k = kq * 4
    out = torch.empty(p, n, dtype=torch.float32, device=x.device)
    if p == 0:
        return out
    grid = (p, triton.cdiv(n, BLOCK_N))
    _q2_rows_kernel[grid](x, xrow, eid, codes, d, out, n, k, x.stride(0), codes.stride(0), codes.stride(1), d.stride(0), d.stride(1),
                          out.stride(0), BLOCK_N=BLOCK_N)
    return out


def _dequant_expert(codes: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    from flliper.srt.formhp_mtp_basalt import dequantize_q2_0_planar

    return dequantize_q2_0_planar(codes, d)


def q2_0_moe_reference(x: torch.Tensor, w13_c: torch.Tensor, w13_d: torch.Tensor, w2_c: torch.Tensor, w2_d: torch.Tensor,
                       topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """The same numerics in torch (fp32 dequantised weights, fp32 accumulation, fp32 SwiGLU): CPU tests, prefill-sized M, a failed
    self-test. Loops over the experts present (host read of the ids: never under capture)."""
    m, kk = topk_ids.shape
    i = w13_c.shape[1] // 2
    xf = x.to(torch.float32)
    out = torch.zeros(m, w2_c.shape[1], dtype=torch.float32, device=x.device)
    ids = topk_ids.to(torch.int64)
    for e in torch.unique(ids).tolist():
        if e < 0:
            continue
        tok, slot = torch.nonzero(ids == e, as_tuple=True)
        w13 = _dequant_expert(w13_c[e], w13_d[e])
        gu = xf[tok] @ w13.t()
        h = torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]
        y = h @ _dequant_expert(w2_c[e], w2_d[e]).t()
        out.index_add_(0, tok, y * topk_weights[tok, slot].to(torch.float32)[:, None])
    return out.to(x.dtype)


def q2_0_moe(x: torch.Tensor, w13_c: torch.Tensor, w13_d: torch.Tensor, w2_c: torch.Tensor, w2_d: torch.Tensor,
             topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """x [M, H] bf16; w13 codes [E, 2I, H/4] + d [E, 2I, H/64]; w2 codes [E, H, I/4] + d [E, H, I/64]; topk [M, k] -> [M, H] x.dtype."""
    m, kk = topk_ids.shape
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    use_triton = _HAVE_TRITON and kernel_ok() and (x.is_cuda or _interpret()) and (m <= dense_fallback_m() or capturing)
    if not use_triton:
        if capturing:
            # review M1 item 5: the reference reads the expert ids on the host -- never inside a capture (a named stop, not a broken graph)
            raise RuntimeError(f"{MARK}: Q2_0 MoE inside a CUDA-graph capture without its Triton kernel (triton={_HAVE_TRITON}, "
                               f"kernel_ok={kernel_ok()}) -- the torch reference cannot be captured")
        return q2_0_moe_reference(x, w13_c, w13_d, w2_c, w2_d, topk_weights, topk_ids)
    timer = _timer_begin(x, m * kk)
    i = w13_c.shape[1] // 2
    p = m * kk
    xrow = torch.arange(m, device=x.device, dtype=torch.int32).repeat_interleave(kk)
    eid = topk_ids.reshape(-1).to(torch.int32).contiguous()
    gu = _rows_triton(x.contiguous(), xrow, eid, w13_c, w13_d)
    h = (torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]).contiguous()
    prow = torch.arange(p, device=x.device, dtype=torch.int32)
    y = _rows_triton(h, prow, eid, w2_c, w2_d)
    y = y.view(m, kk, -1) * topk_weights.to(torch.float32).reshape(m, kk, 1)
    out = y.sum(dim=1).to(x.dtype)
    _timer_end(timer)
    return out


# ------------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT
#: Q2_0 bytes of one expert (gate/up 1280 x 2560 + down 2560 x 640, 18 B per 64 weights) and the 5090's DRAM bandwidth (spec 1792 GB/s)
EXPERT_BYTES = (1280 * 2560 + 2560 * 640) // 64 * 18
DRAM_BPS = 1.792e12
_FE = {"registered": False, "calls": 0, "pending": []}
SAMPLE_EVERY = 64


def _register() -> None:
    if _FE["registered"]:
        return
    from flliper.srt import feature_effect as fe

    def physics(f, win_s):
        vals = f.samples.get("physics_us") or []
        if not vals:
            return None, "no sample"
        vals = sorted(vals)
        return vals[len(vals) // 2], "min(512, pairs) x 1.38 MB Q2_0 expert bytes / 1792 GB/s (upper bound of the distinct experts)"

    fe.register("mtp-fmt-q2moe", "moe_us", target=60.0, physics=None, cost="+0 VRAM vs the format's posts; W2A16 fp32 accumulation",
                physics_src="Q2_0 bytes of the pairs' experts / DRAM bandwidth", physics_fn=physics)
    _FE["registered"] = True


def _timer_begin(x: torch.Tensor, pairs: int):
    if not x.is_cuda or torch.cuda.is_current_stream_capturing():
        return None
    _FE["calls"] += 1
    _poll()
    if _FE["calls"] % SAMPLE_EVERY:
        return None
    try:
        _register()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        return (a, b, pairs)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _timer_end(t) -> None:
    if t is None:
        return
    try:
        t[1].record()
        _FE["pending"].append(t)
    except Exception:  # noqa: BLE001
        pass


def _poll() -> None:
    pend = _FE["pending"]
    if not pend:
        return
    from flliper.srt import feature_effect as fe

    keep = []
    for a, b, pairs in pend:
        try:
            if b.query():
                fe.observe("mtp-fmt-q2moe", a.elapsed_time(b) * 1000.0)
                fe.observe("mtp-fmt-q2moe", min(512, pairs) * EXPERT_BYTES / DRAM_BPS * 1e6, key="physics_us")
            else:
                keep.append((a, b, pairs))
        except Exception:  # noqa: BLE001
            pass
    _FE["pending"] = keep[-16:]


def selftest(device: torch.device, seed: int = 0) -> Tuple[bool, str]:
    """Kernel against the reference on a small random expert set on ``device`` (boot, once, before any round)."""
    if not _HAVE_TRITON:
        return False, "triton unavailable"
    from flliper.srt.formhp_mtp_basalt import q2_0_split, quantize_q2_0

    g = torch.Generator(device="cpu").manual_seed(seed)
    e, h, i, m, kk = 4, 256, 128, 3, 2
    w13 = torch.randn(e, 2 * i, h, generator=g)
    w2 = torch.randn(e, h, i, generator=g)
    c13, d13 = zip(*(q2_0_split(quantize_q2_0(w13[j])) for j in range(e)))
    c2, d2 = zip(*(q2_0_split(quantize_q2_0(w2[j])) for j in range(e)))
    args = [torch.stack(t).to(device) for t in (c13, d13, c2, d2)]
    x = torch.randn(m, h, generator=g).to(torch.bfloat16).to(device)
    ids = torch.tensor([[0, 3], [2, 2], [1, -1]], dtype=torch.int32).to(device)
    wts = torch.rand(m, kk, generator=g).to(device)
    ref = q2_0_moe_reference(x, *args, wts, ids).float()
    got = q2_0_moe(x, *args, wts, ids).float()
    err = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
    return err < 2e-2, f"max_rel={err:.2e}"
