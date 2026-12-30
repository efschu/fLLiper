# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-GDN-PROMPT): the linear mixer of a prompt slice through Basalt's kernels -- csrc/mamba/gdn_prompt_basalt.cuh (Basalt v0.10.0 a4cfc94, MIT; after Infernix and
ninfer, both Apache-2.0; what is ours and what was changed stands in its header).

Three launches between the two projections: ``prepare`` (per 16 tokens and key head the causal conv, the normed q / k, the solve (I + L)^-1 diag(beta), the decays -- the gates included), ``recur``
(the values' conv and the recurrence, the FP32 state in place) and ``norm`` (rmsnorm times the output gate). The layouts are the model's own: q | k | v rows as the in-projection leaves them (any row
stride), value head h reading key head h / 3, the state [48, value 128, key 128]. ``reference`` is the arithmetic step by step in FP64."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

S, HK, HV, TAPS = 128, 16, 48, 4          # head width, key heads, value heads, conv taps the kernels are built for
CHUNK = 16                                 # tokens a step of the recurrence
QKV, V = 2 * HK * S + HV * S, HV * S       # columns of q | k | v, of v (and of z)
L2_EPS = 1e-6                              # the q / k norm's


@cache_once_per_arch
def _jit_gdn_prompt_module() -> "Module":
    return load_jit("gdn_prompt_basalt", cuda_files=["mamba/gdn_prompt_basalt.cuh"],
                    cuda_wrappers=[(n, n) for n in ("gdn_prompt_work_bytes", "gdn_prompt_prepare", "gdn_prompt_recur", "gdn_prompt_norm")])


def unfit(device: torch.device, k_heads: int, v_heads: int, k_dim: int, v_dim: int, taps: int) -> Optional[str]:
    """Why the kernels cannot run a mixer of this shape on ``device`` (None = they can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if (int(k_heads), int(v_heads), int(k_dim), int(v_dim), int(taps)) != (HK, HV, S, S, TAPS):
        return f"{k_heads} key / {v_heads} value heads of {k_dim} / {v_dim}, {taps} taps (the kernels: {HK} / {HV} of {S}, {TAPS})"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 9:
        return f"compute capability {major}.{minor} (the recurrence's mbarriers need 9.0+)"
    return None


def work_bytes(rows: int) -> int:
    """Bytes of the packets of ``rows`` tokens: 8192 a chunk and key head, 2304 a chunk and value head."""
    return (int(rows) + CHUNK - 1) // CHUNK * (HK * 8192 + HV * 2304)


def prepare(qkv: torch.Tensor, hist: torch.Tensor, a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, a_log: torch.Tensor, dt: torch.Tensor, work: torch.Tensor) -> None:
    _jit_gdn_prompt_module().gdn_prompt_prepare(qkv, hist, a, b, w, a_log, dt, L2_EPS, work)


def recur(qkv: torch.Tensor, hist: torch.Tensor, w: torch.Tensor, work: torch.Tensor, at: int, total: int, state: torch.Tensor, y: torch.Tensor) -> None:
    _jit_gdn_prompt_module().gdn_prompt_recur(qkv, hist, w, work, int(at), int(total), state, y)


def norm(y: torch.Tensor, z: torch.Tensor, gamma: torch.Tensor, eps: float, silu: bool, out: torch.Tensor) -> None:
    _jit_gdn_prompt_module().gdn_prompt_norm(y, z, gamma, float(eps), bool(silu), out)


# ------------------------------------------------------------------------------------------------- the same arithmetic in torch, step by step
def reference(qkvz: torch.Tensor, ba: Tuple[torch.Tensor, torch.Tensor], hist: torch.Tensor, w: torch.Tensor, a_log: torch.Tensor, dt: torch.Tensor, state: torch.Tensor, gamma: torch.Tensor,
              eps: float, silu: bool, dtype: torch.dtype = torch.float64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mixer between its projections, token by token: ``qkvz`` [T, 16384], ``ba`` = (b, a) [T, 48], ``hist`` [10240, 3] (oldest first), ``state`` [48, 128, 128] (value head, value, key).
    -> (the normed output [T, 6144], the output before the norm, the state after the last token), all in ``dtype``."""
    f = lambda t: t.to(dtype)  # noqa: E731
    rows = int(qkvz.shape[0])
    x = torch.cat((f(hist).t(), f(qkvz[:, :QKV])), dim=0)                          # [3 + T, C]
    acc = sum(f(w)[:, j][None] * x[j: j + rows] for j in range(TAPS))
    act = acc * torch.sigmoid(acc)
    q, k, v = act[:, :HK * S].view(rows, HK, S), act[:, HK * S: 2 * HK * S].view(rows, HK, S), act[:, 2 * HK * S:].view(rows, HV, S)
    q, k = (t / torch.sqrt((t * t).sum(-1, keepdim=True) + L2_EPS) for t in (q, k))
    b, a = f(ba[0]), f(ba[1])
    g = torch.exp(-torch.exp(f(a_log))[None] * torch.nn.functional.softplus(a + f(dt)[None], threshold=50.0))
    beta = torch.sigmoid(b)
    st, out = f(state).clone(), []
    of = torch.arange(HV, device=qkvz.device) // (HV // HK)
    for t in range(rows):
        kt, qt = k[t][of], q[t][of]                                                # [HV, S]
        st = st * g[t][:, None, None]
        d = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", st, kt))
        st = st + d[:, :, None] * kt[:, None, :]
        out.append(torch.einsum("hvk,hk->hv", st, qt) * S ** -0.5)
    y = torch.stack(out)                                                           # [T, HV, S]
    z = f(qkvz[:, QKV:QKV + V]).view(rows, HV, S)
    n = y / torch.sqrt((y * y).mean(-1, keepdim=True) + float(eps)) * f(gamma) * (z * torch.sigmoid(z) if silu else torch.sigmoid(z))
    return n.reshape(rows, V), y.reshape(rows, V), st


def rounded(qkvz: torch.Tensor, ba: Tuple[torch.Tensor, torch.Tensor], hist: torch.Tensor, w: torch.Tensor, a_log: torch.Tensor, dt: torch.Tensor, state: torch.Tensor, gamma: torch.Tensor,
            eps: float, silu: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """What THESE KERNELS' roundings alone make of :func:`reference`: the same arithmetic in FP64, a chunk at a time as they go, rounded exactly where they round -- and nothing else. To bf16: conv + silu
    as stored, the normed q / k, the state as the operand of K S and Q S (it stays FP32 itself), Delta times its decay before it goes into the state, the output before the norm, the normed output. To
    TF32, ten bits and the rest cut off (matrix_x: ``mma ... tf32.tf32`` over FP32 registers): the solve matrix and the residual, the decayed Q K^T and Delta. -> (the normed output [T, 6144], the state).

    The kernels' own PTX, run in the interpreter on the small weights of the model's layers 0, 1, 22 and 46 (23.12.2026, eight slices of 37 .. 64 rows): the root mean square of their rows' errors is 0.9999
    .. 1.0001 times this form's, their states' 0.9999 .. 1.0001 times; after one chunk the two states are 8e-07 apart. (Without the TF32 operands the states were 2 % out: they are in.)"""
    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    tf = lambda t: (t.float().contiguous().view(torch.int32) & -8192).view(torch.float32).double()  # noqa: E731
    rows, dev = int(qkvz.shape[0]), qkvz.device
    x = torch.cat((hist.double().t(), qkvz[:, :QKV].double()))
    acc = sum(w.double()[:, j][None] * x[j: j + rows] for j in range(TAPS))
    act = bf(acc * torch.sigmoid(acc))
    q, k, v = act[:, :HK * S].view(rows, HK, S), act[:, HK * S: 2 * HK * S].view(rows, HK, S), act[:, 2 * HK * S:].view(rows, HV, S)
    q, k = (bf(t / torch.sqrt((t * t).sum(-1, keepdim=True) + L2_EPS)) for t in (q, k))
    of = torch.arange(HV, device=dev) // (HV // HK)
    logg = (-torch.exp(a_log.double())[None] * torch.nn.functional.softplus(ba[1].double() + dt.double()[None], threshold=50.0)).t()      # [HV, T]
    beta, st, out = torch.sigmoid(ba[0].double()).t(), state.double(), []
    for at in range(0, rows, CHUNK):
        n = min(CHUNK, rows - at)
        kk, qq, vv = (t[at:at + n].permute(1, 0, 2) for t in (k[:, of], q[:, of], v))                                                      # [HV, n, S]
        cum, be = logg[:, at:at + n].cumsum(-1), beta[:, at:at + n]
        pre, sb = cum.exp(), bf(st)
        decay = torch.tril((cum[:, :, None] - cum[:, None, :]).clamp_max(0.0).exp())
        eye = torch.eye(n, dtype=torch.float64, device=dev)
        inv = torch.linalg.solve_triangular(torch.tril(be[:, :, None] * (kk @ kk.transpose(1, 2)) * decay, -1) + eye, eye.expand(HV, n, n), upper=False)
        d = tf(inv * be[:, None, :]) @ tf(vv - pre[:, :, None] * torch.einsum("hnk,hvk->hnv", kk, sb))
        out.append(bf((pre[:, :, None] * torch.einsum("hnk,hvk->hnv", qq, sb) + tf((qq @ kk.transpose(1, 2)) * decay) @ tf(d)) * S ** -0.5).permute(1, 0, 2))
        st = st * pre[:, -1][:, None, None] + torch.einsum("hnv,hnk->hvk", bf(d * (cum[:, -1:] - cum).exp()[:, :, None]), kk)
    y, z = torch.cat(out), qkvz[:, QKV:QKV + V].double().view(rows, HV, S)
    r = y / torch.sqrt((y * y).mean(-1, keepdim=True) + float(eps)) * gamma.double() * (z * torch.sigmoid(z) if silu else torch.sigmoid(z))
    return bf(r.reshape(rows, V)), st
