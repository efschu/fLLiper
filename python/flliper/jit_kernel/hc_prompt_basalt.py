"""qwen-uebertrag-1223 (q4): the boundary between two halves of a Qwen4-Exp decoder layer for a PROMPT pass through Basalt's own kernels.

One boundary = the finished half's output written into the four residual streams, the streams normed, the next half's input mixed out of them. The CUDA source is
``csrc/hc/hc_prompt_basalt.cuh`` (Basalt v0.10.0 a4cfc94, MIT; file:line in its header, the adaptations marked); the launchers are ours.

Shapes: the stream ``x`` [rows, 4 N] bf16, a half's output ``bo`` [rows, N] bf16, its injection dots ``inj`` [rows, 4] fp32 (``x' = x + bo * 2 sigmoid(inj / 4)`` per
stream), the norm's weights ``w_norm`` [4 N] bf16 as the checkpoint holds them (the norm multiplies by 1 + w), ``w_inject`` [4, 4 N] and the mixer ``w_up`` [4 N, LR] bf16.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HC = 4                # the kernels are written for four streams
ROWS_MIN = 65         # up to 64 rows the decode's one-kernel read serves (layers/hc_read_fused.MAX_ROWS)


@cache_once_per_arch
def _jit_hc_prompt_module(hidden: int, lowrank: int) -> Module:
    return load_jit(
        "hc_prompt_basalt", str(int(hidden)), str(int(lowrank)),
        cuda_files=["hc/hc_prompt_basalt.cuh"],
        cuda_wrappers=[("hc_prompt_read", "hc_prompt_read"), ("hc_prompt_silu", "hc_prompt_silu"), ("hc_prompt_up_mix", "hc_prompt_up_mix"),
                       ("hc_prompt_write", "hc_prompt_write")],
        extra_cuda_cflags=[f"-DHCP_N={int(hidden)}", f"-DHCP_LR={int(lowrank)}"],
    )


def unfit(device: torch.device, hc: int, hidden: int, lowrank: int) -> Optional[str]:
    """Why the prompt kernels cannot serve streams of this shape on ``device`` (None = they can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(hc) != HC:
        return f"{hc} streams (the kernels: {HC})"
    if int(hidden) % 32 or int(lowrank) % 32 or int(lowrank) < 64 or not 256 <= int(hidden) <= 8192:
        return f"width {hidden}, rank {lowrank} (multiples of 32, a rank of 64 or more)"
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return f"compute capability {major}.x (bf16 tensor cores need 8.0+)"
    return None


class PromptRead(NamedTuple):
    x: torch.Tensor      # the stream behind the finished half
    rs: torch.Tensor     # [rows, 4] fp32, 1 / rms of each stream
    normed: torch.Tensor # [rows, 4 N] bf16, the down product's input
    inj: torch.Tensor    # [rows, 4] fp32, the next half's injection dots


def read_into(x: torch.Tensor, x_out: torch.Tensor, half: Optional[Tuple[torch.Tensor, torch.Tensor]], w_norm: torch.Tensor, w_inject: torch.Tensor, eps: float, lowrank: int,
              rs: torch.Tensor, normed: torch.Tensor, inj_out: torch.Tensor) -> None:
    """The finished ``half`` (its output, its injection dots; None: nothing to write, ``x_out`` is not touched) written into ``x_out`` (``x`` itself, or a buffer apart from it), the streams
    normed, the next half's injection dots."""
    if int(x.shape[0]):
        bo, inj = half if half is not None else (x, rs)
        _jit_hc_prompt_module(int(x.shape[1]) // HC, lowrank).hc_prompt_read(x, x_out, bo, inj, half is not None, w_norm, w_inject, float(eps), rs, normed, inj_out)


def mix_into(down: torch.Tensor, w_up: torch.Tensor, x: torch.Tensor, rs: torch.Tensor, w_norm: torch.Tensor, mixed: torch.Tensor) -> None:
    """``mixed`` [rows, N] bf16: silu(down / 4) through ``w_up``, sigmoid, times the normed streams, their mean. ``down`` is overwritten."""
    if int(x.shape[0]):
        mod = _jit_hc_prompt_module(int(x.shape[1]) // HC, int(down.shape[1]))
        mod.hc_prompt_silu(down, down)
        mod.hc_prompt_up_mix(down, w_up, x, rs, w_norm, mixed)


def up_mix_into(lo: torch.Tensor, w_up: torch.Tensor, x: torch.Tensor, rs: torch.Tensor, w_norm: torch.Tensor, mixed: torch.Tensor) -> None:
    """:func:`mix_into` behind its silu: ``lo`` [rows, LR] bf16 = silu(down / 4) (hc_prompt_down leaves it)."""
    if int(x.shape[0]):
        _jit_hc_prompt_module(int(x.shape[1]) // HC, int(lo.shape[1])).hc_prompt_up_mix(lo, w_up, x, rs, w_norm, mixed)


def prompt_write(x: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor, lowrank: int) -> torch.Tensor:
    """The finished half written into the stream, nothing read (a capture, the PLE layer, the last layer)."""
    x_new = torch.empty_like(x)
    if int(x.shape[0]):
        _jit_hc_prompt_module(int(x.shape[1]) // HC, lowrank).hc_prompt_write(x, bo, inj, x_new)
    return x_new


# ------------------------------------------------------------------------------------------------------------- the same arithmetic in torch
def write_reference(x: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor, dt: torch.dtype = torch.float64) -> torch.Tensor:
    """x' of ``hc_read`` / ``hc_write`` in ``dt``, rounded once to the stream's dtype."""
    a = 2.0 * torch.sigmoid(inj.to(dt) / HC)
    return (x.to(dt).unflatten(-1, (HC, -1)) + a.unsqueeze(-1) * bo.to(dt).unsqueeze(-2)).flatten(-2).to(x.dtype)


def read_reference(x: torch.Tensor, bo: Optional[torch.Tensor], inj: Optional[torch.Tensor], w_norm: torch.Tensor, w_inject: torch.Tensor, eps: float,
                   dt: torch.dtype = torch.float64) -> Tuple[PromptRead, torch.Tensor]:
    """``hc_read`` in ``dt``: (what the kernel leaves, the normed rows unrounded)."""
    x_new = x if bo is None else write_reference(x, bo, inj, dt)
    g = x_new.to(dt).unflatten(-1, (HC, -1))
    rs = torch.rsqrt(g.pow(2).mean(-1) + eps)
    z = (g * rs.unsqueeze(-1)).flatten(-2) * (1.0 + w_norm.to(dt))
    return PromptRead(x_new, rs.float(), z.to(x.dtype), (z @ w_inject.to(dt).t()).float()), z


def mix_reference(down: torch.Tensor, w_up: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``hc_silu`` + ``hc_up_mix`` in ``z``'s dtype, rounded once: ``down`` as the linear layer left it, lo rounded as the kernel rounds it."""
    a = down.to(z.dtype) / HC
    lo = (a * torch.sigmoid(a)).to(down.dtype).to(z.dtype)
    gate = torch.sigmoid(lo @ w_up.to(z.dtype).t())
    return (gate * z).unflatten(-1, (HC, -1)).mean(-2).to(down.dtype)
