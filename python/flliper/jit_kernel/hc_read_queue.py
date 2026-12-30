"""qwen-v100-1223: a hyper-connection READ of a decode window (1 .. 64 rows) as ONE queued CUDA kernel that has both weight matrices on their way at the same time.

It stands beside the Triton read of ``layers/hc_read_fused.py`` and does the same work: the pending half written into the four streams, the RMS norm, the low-rank down
product, silu, the up product with its gate, the mean over the streams; in the FFN read also the router, the shared expert's gate and the top-k. Why and how: the head of
``csrc/hc/hc_read_queue.cuh``.

Shapes: the stream ``x`` [T, 4 N] bf16, the pending half's output ``bo`` [T, N] bf16 and injection dots ``inj`` [T, 4] fp32 (``x' = x + bo * 2 sigmoid(inj / 4)`` per stream),
``w_norm`` [4 N] bf16 as the checkpoint holds it (the norm multiplies by 1 + w), ``w_down`` [LR, 4 N], ``w_up`` [4 N, LR], ``w_inject`` [4, 4 N] bf16, the router ``w_router``
[E, N] and the shared gate ``w_gate`` [N] bf16.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HC = 4                # the kernel is written for four streams
MAX_ROWS = 64
MAX_EXPERTS = 1024
MAX_PICKS = 16
ERR = 512             # the counter that stays 1 when a wait ran out (hc_read_queue.cuh, C_ERR)


@cache_once_per_arch
def _jit_hc_read_queue_module(hidden: int, lowrank: int) -> Module:
    return load_jit(
        "hc_read_queue", str(int(hidden)), str(int(lowrank)),
        cuda_files=["hc/hc_read_queue.cuh"],
        cuda_wrappers=[("hc_read_queue", "hc_read_queue"), ("hc_read_queue_work", "hc_read_queue_work"), ("hc_read_queue_counters", "hc_read_queue_counters")],
        extra_cuda_cflags=[f"-DHRQ_N={int(hidden)}", f"-DHRQ_LR={int(lowrank)}"],
    )


def unfit(device: torch.device, hc: int, hidden: int, lowrank: int, experts: int = 0, top_k: int = 0) -> Optional[str]:
    """Why the queued read cannot serve this model on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(hc) != HC:
        return f"{hc} streams (the kernel: {HC})"
    if int(hidden) % 512 or not 512 <= int(hidden) <= 8192 or int(lowrank) % 16 or not 16 <= int(lowrank) <= 512:
        return f"width {hidden}, rank {lowrank} (a width in steps of 512, a rank in steps of 16)"
    if experts and (int(experts) % 16 or not 16 <= int(experts) <= MAX_EXPERTS or not 1 <= int(top_k) <= min(MAX_PICKS, int(experts))):
        return f"{experts} experts, top-{top_k} (16 .. {MAX_EXPERTS} in steps of 16, up to {MAX_PICKS} picks)"
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 9:
        return f"compute capability {major}.x (cvt.rn.bf16x2.f32 needs 9.0+)"
    return None


class QueueScratch(NamedTuple):
    work: torch.Tensor   # fp32, contents irrelevant between launches
    cnt: torch.Tensor    # int32, zeroed once, zero again behind every launch (but [ERR])


class QueueRead(NamedTuple):
    x: torch.Tensor                      # the stream behind the pending half
    mixed: torch.Tensor                  # [T, N] bf16
    inj: torch.Tensor                    # [T, 4] fp32
    ids: Optional[torch.Tensor]          # [T, k] int32
    weights: Optional[torch.Tensor]      # [T, k] fp32
    gate: Optional[torch.Tensor]         # [T] bf16
    logits: Optional[torch.Tensor]       # [T, E] fp32


def scratch(device: torch.device, hidden: int, lowrank: int) -> QueueScratch:
    """What the launches of one stream share; never two of them at a time."""
    mod = _jit_hc_read_queue_module(int(hidden), int(lowrank))
    return QueueScratch(torch.empty(int(mod.hc_read_queue_work()), dtype=torch.float32, device=device),
                        torch.zeros(int(mod.hc_read_queue_counters()), dtype=torch.int32, device=device))


def read(x: torch.Tensor, pending, w_norm: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, w_inject: torch.Tensor, eps: float, sc: QueueScratch, blocks: int,
         *, x_out: Optional[torch.Tensor] = None, w_router: Optional[torch.Tensor] = None, w_gate: Optional[torch.Tensor] = None, top_k: int = 0,
         renormalize: bool = True) -> QueueRead:
    """One read. ``pending``: (bo, inj) of the finished half or None; ``x_out``: where the stream behind it goes (None: a new buffer); ``blocks``: the card's SMs."""
    rows, n = int(x.shape[0]), int(x.shape[1]) // HC
    dev, dt = x.device, x.dtype
    write, router = pending is not None, w_router is not None
    mixed = torch.empty((rows, n), dtype=dt, device=dev)
    inj_out = torch.empty((rows, HC), dtype=torch.float32, device=dev)
    if write:
        bo, inj = pending
        xo = torch.empty((rows, int(x.shape[1])), dtype=dt, device=dev) if x_out is None else x_out
    else:
        bo, inj, xo = x, inj_out, x
    ids = weights = gate = logits = None
    if router:
        logits = torch.empty((rows, int(w_router.shape[0])), dtype=torch.float32, device=dev)
        ids = torch.empty((rows, int(top_k)), dtype=torch.int32, device=dev)
        weights = torch.empty((rows, int(top_k)), dtype=torch.float32, device=dev)
        gate = torch.empty((rows,), dtype=dt, device=dev) if w_gate is not None else None
    _jit_hc_read_queue_module(n, int(w_down.shape[0])).hc_read_queue(
        x, xo, bo, inj, write, w_norm, w_down, w_up, w_inject, float(eps), mixed, inj_out, router, w_router if router else w_norm, w_gate if gate is not None else w_norm,
        gate is not None, logits if router else inj_out, ids if router else sc.cnt, weights if router else inj_out, gate if gate is not None else w_norm, int(top_k),
        bool(renormalize), sc.work, sc.cnt, int(blocks))
    return QueueRead(xo, mixed, inj_out, ids, weights, gate, logits)


# ------------------------------------------------------------------------------------------------------------- the same arithmetic in torch
def reference(x: torch.Tensor, pending, w_norm: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, w_inject: torch.Tensor, eps: float, *,
              w_router: Optional[torch.Tensor] = None, w_gate: Optional[torch.Tensor] = None, top_k: int = 0, renormalize: bool = True,
              dt: torch.dtype = torch.float64) -> QueueRead:
    """The read in ``dt``; only what a kernel hands from one stage to the next is rounded to the stream's dtype, and what it returns."""
    b = x.dtype
    r = lambda t: t.to(b).to(dt)  # noqa: E731
    g = x.to(dt).unflatten(-1, (HC, -1))
    if pending is not None:
        bo, inj = pending
        g = r(g + (2.0 * torch.sigmoid(inj.to(dt) / HC)).unsqueeze(-1) * bo.to(dt).unsqueeze(-2))
    rs = torch.rsqrt(g.pow(2).mean(-1) + eps)
    z = (g * rs.unsqueeze(-1)).flatten(-2) * (1.0 + w_norm.to(dt))
    a = r(r(z @ w_down.to(dt).t()) / HC)
    up = r(r(a * torch.sigmoid(a)) @ w_up.to(dt).t())
    mixed = (r(torch.sigmoid(up)) * z).unflatten(-1, (HC, -1)).mean(-2).to(b)
    out = QueueRead(g.flatten(-2).to(b), mixed, (z @ w_inject.to(dt).t()).float(), None, None, None, None)
    if w_router is None:
        return out
    m = mixed.to(dt)
    logits = r(m @ w_router.to(dt).t())
    p = torch.softmax(logits, -1)
    order = torch.argsort(p, dim=-1, descending=True, stable=True)[:, :int(top_k)]     # equal ones: the lowest id first
    w = p.gather(-1, order)
    w = w / w.sum(-1, keepdim=True) if renormalize else w
    gate = None if w_gate is None else torch.sigmoid(r(m @ w_gate.to(dt))).to(b)
    return out._replace(ids=order.int(), weights=w.float(), gate=gate, logits=logits.float())
