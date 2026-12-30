# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-HC-DOWN): the hyper-connection read of a prompt pass and the mixer's down product as one kernel (csrc/hc/hc_prompt_down.cuh says how and why).

Shapes as in hc_prompt_basalt: the stream ``x`` [rows, 4 N] bf16, a half's output ``bo`` [rows, N] bf16, its injection dots ``inj`` [rows, 4] fp32, the norm's weights [4 N] bf16 (the norm multiplies
by 1 + w), ``w_inject`` [4, 4 N] and the mixer's ``w_down`` [LR, 4 N] bf16. What comes back feeds the up product: rs [rows, 4] and lo [rows, LR] = silu(down / 4) -- bf16 for hc_prompt_basalt's,
fp16 for :func:`mix_into`, the same mix with FP16 sums."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HC, KS, SMEM_LIMIT = 4, 32, 99 * 1024


@cache_once_per_arch
def _jit_hc_prompt_down_module(hidden: int, lowrank: int) -> "Module":
    return load_jit(
        "hc_prompt_down", str(int(hidden)), str(int(lowrank)),
        cuda_files=["hc/hc_prompt_down.cuh"],
        cuda_wrappers=[("hc_prompt_down", "hc_prompt_down"), ("hc_prompt_fold", "hc_prompt_fold"), ("hc_prompt_mix", "hc_prompt_mix")],
        extra_cuda_cflags=[f"-DHCD_N={int(hidden)}", f"-DHCD_LR={int(lowrank)}"],
    )


def smem_bytes(lowrank: int) -> int:
    """The kernel's shared memory: three stages of W_down and of the raw rows, two of finished rows, a scale a row (hc_prompt_down.cuh SMEM)."""
    return 3 * (int(lowrank) + 2 * 64 + HC + 1) * 2 * KS + 2 * 64 * 2 * KS + 64 * 4


def unfit(device: torch.device, hc: int, hidden: int, lowrank: int) -> Optional[str]:
    """Why the kernel cannot serve streams of this shape on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(hc) != HC:
        return f"{hc} streams (the kernel: {HC})"
    if int(hidden) % KS or int(hidden) < 4 * KS or int(lowrank) % 64 or smem_bytes(lowrank) > SMEM_LIMIT:
        return f"width {hidden}, rank {lowrank} (a width of whole {KS}s, a rank of whole 64s, {SMEM_LIMIT} bytes of shared memory)"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 12:
        return f"compute capability {major}.{minor} (built and measured for 12.0)"
    return None


@cache_once_per_arch
def _sms() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)


def down_into(x: torch.Tensor, x_out: torch.Tensor, half: Optional[Tuple[torch.Tensor, torch.Tensor]], w_norm: torch.Tensor, w_inject: torch.Tensor, w_down: torch.Tensor, eps: float,
              rs: torch.Tensor, part: torch.Tensor, lo: torch.Tensor, inj_out: torch.Tensor, sms: Optional[int] = None) -> None:
    """The finished ``half`` written into ``x_out`` (``x`` itself, or a buffer apart from it; None: nothing to write, ``x_out`` is not touched), the streams' scales ``rs``, ``lo`` [rows, LR] =
    silu(W_down normed / 4) in ``lo``'s own dtype (bf16 or fp16) and the next half's injection dots. ``part`` [rows, 4, LR + 4] fp32: between the two kernels only."""
    if int(x.shape[0]):
        bo, inj = half if half is not None else (x, rs)
        mod = _jit_hc_prompt_down_module(int(x.shape[1]) // HC, int(w_down.shape[0]))
        mod.hc_prompt_down(x, x_out, bo, inj, half is not None, w_norm, w_inject, w_down, float(eps), rs, part, int(sms or _sms()))
        mod.hc_prompt_fold(part, lo, inj_out, lo.dtype == torch.float16)


def mix_into(lo: torch.Tensor, w_up: torch.Tensor, x: torch.Tensor, rs: torch.Tensor, w_norm: torch.Tensor, mixed: torch.Tensor) -> None:
    """hc_prompt_basalt.up_mix_into with FP16 sums: ``lo`` [rows, LR] fp16."""
    if int(x.shape[0]):
        _jit_hc_prompt_down_module(int(x.shape[1]) // HC, int(lo.shape[1])).hc_prompt_mix(lo, w_up, x, rs, w_norm, mixed)


# ------------------------------------------------------------------------------------------------------------- the same arithmetic in torch
class Down(NamedTuple):
    x: torch.Tensor      # the stream behind the finished half, bf16
    rs: torch.Tensor     # fp32
    lo: torch.Tensor     # fp64: silu(down / 4) before its rounding
    inj: torch.Tensor    # fp64
    terms: torch.Tensor  # what a value of the down product adds up, by magnitude
    iterms: torch.Tensor
    xterms: Optional[torch.Tensor] = None      # what a value of the stream adds up, by magnitude: x and the half behind its gate (2 at the most); None = no half was written
    behind: Optional[Callable[[torch.Tensor], "Down"]] = None      # the same reference behind ANOTHER finished stream, the one the card wrote (:func:`judge`)


def down_reference(x: torch.Tensor, bo: Optional[torch.Tensor], inj: Optional[torch.Tensor], w_norm: torch.Tensor, w_inject: torch.Tensor, w_down: torch.Tensor, eps: float) -> Down:
    """The kernels' arithmetic in fp64, rounded exactly where they round before the last step: x' and z = x' (1 + w) to bf16."""
    from flliper.jit_kernel.hc_prompt_basalt import write_reference

    x_new = x if bo is None else write_reference(x, bo, inj)
    g = x_new.double()
    n = int(x.shape[1]) // HC
    rs = torch.rsqrt(g.unflatten(-1, (HC, -1)).pow(2).mean(-1) + eps)
    v = g * (1.0 + w_norm.double())
    z = v.float().to(x.dtype).double()

    def by_stream(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return sum(rs[:, c: c + 1] * (t[:, c * n: (c + 1) * n] @ w[:, c * n: (c + 1) * n].double().t()) for c in range(HC))

    down = by_stream(z, w_down) / HC
    return Down(x_new, rs.float(), down * torch.sigmoid(down), by_stream(v, w_inject), by_stream(z.abs(), w_down.abs()), by_stream(v.abs(), w_inject.abs()),
                None if bo is None else x.double().abs() + 2.0 * bo.double().abs().repeat(1, HC),
                None if bo is None else lambda y: down_reference(y, None, None, w_norm, w_inject, w_down, eps))


def judge(want: Down, x: torch.Tensor, rs: torch.Tensor, lo: torch.Tensor, inj: torch.Tensor) -> str:
    """'' = what the kernels left is right: the stream, its scales, silu(down / 4) to the one rounding they make and what FP32 sums lose, the injection dots."""
    if not (bool(torch.isfinite(lo.float()).all()) and bool(torch.isfinite(inj).all())):
        return "not finite"
    ulp = 2.0 ** -8                                       # half a unit in the last place of a bf16 value, at most
    lulp, tiny = (ulp, 0.0) if lo.dtype == torch.bfloat16 else (2.0 ** -11, 2.0 ** -25)          # (of an fp16 one, and below 2^-14 half the smallest step)
    # the gate is an FP32 sigmoid: the card's exp is off by a unit or two, and where x and the gated half cancel out that unit is all that is left of the value. One unit in the gate alone: 0.99996 of the
    # values equal, the worst 13 half units off, 1.8 once those terms are allowed for (hc_read_decode's judge allows the same). The interpreter's exp is exact: the card said it first (23.12.)
    gap = (x.double() - want.x.double()).abs()
    if want.xterms is not None:
        gap = (gap - want.xterms * 2.0 ** -21).clamp_min(0.0)
    off = float((gap / want.x.double().abs().clamp_min(1e-30)).max()) / ulp
    if off > 2.0 or float((x == want.x).float().mean()) < 0.999:
        return f"the stream is off by {off:.2f} half units in the last place, {float((x == want.x).float().mean()):.5f} of it equal"
    if want.behind is not None and not torch.equal(x, want.x):
        # everything below comes from the stream the card WROTE. One value of it rounded the other way (allowed above: 3 in 100 000 were, 23.12.) is 2^-8 of that value, and moves its stream's
        # scale by its share of the square sum: "the scales are off by 9.53e-06" was a value holding a four-hundredth of it, against a limit made for FP32 sums
        want = want.behind(x)
    off = float(((rs.double() - want.rs.double()).abs() / want.rs.double()).max())
    if off > 2e-6:
        return f"the scales are off by {off:.2e}"
    off = float((((lo.double() - want.lo).abs() - want.terms * 2.0 ** -20 - tiny) / (want.lo.abs().clamp_min(1e-30) * lulp)).max())
    same = float((lo == want.lo.float().to(lo.dtype)).float().mean())
    if off > 1.0 or same < (0.99 if tiny == 0.0 else 0.95):
        return f"the down product is off by {off:.2f} half units in the last place, {same:.5f} of it equal"
    off = float(((inj.double() - want.inj).abs() / want.iterms.clamp_min(1e-30)).max())
    return f"the injection dots are off by {off:.2e} of their terms" if off > 1e-5 else ""
