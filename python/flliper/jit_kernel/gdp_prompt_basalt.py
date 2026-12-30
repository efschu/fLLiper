"""v100 2b:
the gated DeltaProduct of a prompt slice through Basalt's own kernels -- gdp_prep (q / k
L2-normed, decay and betas made ready, in place), gdp_gram (per row and head the inner products k_i . k_j and k_j . q) and
gdp_scan_prompt (ONE recurrence over the rows in order, fp32, a producer warp feeding the rows through bulk copies and mbarriers).
The CUDA source is ``csrc/mamba/gdp_prompt_basalt.cuh`` (Basalt v0.10.0 a4cfc94, MIT; file:line in its header); the launchers are ours.

Layouts (Basalt's, ``include/basalt/models/mistral5/kernels.hpp``): ``conv`` [rows, H K + H R K + H R V] fp32 -- q of each head, then k
of each (head, step), then v of each (head, step) -- which is the mixer's conv output as it stands (GDPMixer: wk rows [head, householder,
dim]); ``ab`` [rows, H (1 + R + 16)] fp32 -- the decay inputs [H], the step inputs [H R], then the scan's records (gdp_gram); the state
[H, V, K] fp32 (the runtime pool's layout). K = 128, V = 64, R <= 4; the bulk copies need compute capability 9.0+ (the 5090: 12.0).

``lower`` everywhere below: the lower bound of a head's LOG decay, ours (Basalt runs the Nano, which has none) -- None = none, else the model's
(params.json ``gdp.decay.lower_bound``; Mistral 5 Flash: -20), applied where the reference applies it: g = max(-exp(a_log) softplus(x + dt_bias), lower).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GDP_K = 128          # Basalt kGdpK
GDP_V = 64           # Basalt kGdpV
GDP_MAX_N = 4        # Basalt kGdpMaxN
REC_N = 16           # a head's prompt record of a row (GdpShape::rec_n)


@cache_once_per_arch
def _jit_gdp_prompt_module() -> Module:
    return load_jit(
        "gdp_prompt_basalt",
        cuda_files=["mamba/gdp_prompt_basalt.cuh"],
        cuda_wrappers=[("gdp_prompt_prep", "gdp_prompt_prep"), ("gdp_prompt_gram", "gdp_prompt_gram"),
                       ("gdp_prompt_scan", "gdp_prompt_scan"), ("gdp_prompt_conv_prep", "gdp_prompt_conv_prep"),
                       ("gdp_prompt_gate_norm", "gdp_prompt_gate_norm")],
    )


def ab_width(heads: int, n: int) -> int:
    """Floats of a row of ``ab``: the decay and step inputs, then the scan's records -- Basalt's lab = abw + heads x rec_n."""
    return int(heads) * (1 + int(n) + REC_N)


def unfit(device: torch.device, key_dim: int, value_dim: int, n: int) -> Optional[str]:
    """Why the prompt kernels cannot run a mixer of this shape on ``device`` (None = they can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(key_dim) != GDP_K or int(value_dim) != GDP_V:
        return f"key / value width {key_dim} / {value_dim} (Basalt's kernels: {GDP_K} / {GDP_V})"
    if not 1 <= int(n) <= GDP_MAX_N:
        return f"{n} Householder steps (1 to {GDP_MAX_N})"
    major, _minor = torch.cuda.get_device_capability(device)
    if major < 9:
        return f"compute capability {major}.x (the scan's bulk copies and mbarriers need 9.0+)"
    return None


def decay_bound(lower: Optional[float]) -> float:
    """``lower`` as the kernels take it: -inf = the model names none."""
    return -math.inf if lower is None else float(lower)


def pack_rows(mixed: torch.Tensor, decay: torch.Tensor, beta_l: torch.Tensor, heads: int, n: int):
    """The mixer's rows in Basalt's layouts: ``mixed`` [rows, H K + H R K + H R V] (the conv's output: q | k | v, any float dtype and
    strides) widened ONCE into a contiguous fp32 ``conv``; ``ab`` [rows, ab_width] fp32 with the decay inputs ``decay`` [rows, H] and
    the step inputs ``beta_l`` [rows, H R] (the projections' logits, any strides) in its first H (1 + R) columns. -> (conv, ab)."""
    h, r = int(heads), int(n)
    rows = int(mixed.shape[0])
    conv = torch.empty(rows, int(mixed.shape[1]), dtype=torch.float32, device=mixed.device)
    conv.copy_(mixed)
    ab = torch.empty(rows, ab_width(h, r), dtype=torch.float32, device=mixed.device)
    ab[:, :h].copy_(decay)
    ab[:, h: h * (1 + r)].copy_(beta_l)
    return conv, ab


CONV_TAPS = 4        # the adapted conv prep is built for the model's 4 taps (GDP_TAPS)


def ab_rows(decay: torch.Tensor, beta_l: torch.Tensor, heads: int, n: int) -> torch.Tensor:
    """``ab`` [rows, ab_width] fp32 with the decay inputs [rows, H] and the step inputs [rows, H R] (any strides) in its first columns."""
    h, r = int(heads), int(n)
    ab = torch.empty(int(decay.shape[0]), ab_width(h, r), dtype=torch.float32, device=decay.device)
    ab[:, :h].copy_(decay)
    ab[:, h: h * (1 + r)].copy_(beta_l)
    return ab


def conv_prep(proj: torch.Tensor, w: torch.Tensor, state: torch.Tensor, ab: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
              heads: int, n: int, lower: Optional[float] = None) -> torch.Tensor:
    """v100 2c (ADAPTED gdp_conv_prep_rows, bf16 in): the causal 4-tap conv + SiLU of the raw rows ``proj`` (bf16 [rows, C], unit column
    stride, read in place) after ``state`` (fp32 [3, C], oldest first), q / k L2-normed -> conv fp32 [rows, C]; ``ab``'s decay / step
    inputs made ready IN PLACE (what gdp_prep does). ``w`` the taps fp32 [C, 4]."""
    out = torch.empty(int(proj.shape[0]), int(proj.shape[1]), dtype=torch.float32, device=proj.device)
    if int(proj.shape[0]):
        _jit_gdp_prompt_module().gdp_prompt_conv_prep(proj, w, state, out, ab, a_log, dt_bias, int(heads), int(n), decay_bound(lower))
    return out


def gate_norm(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float, heads: int) -> torch.Tensor:
    """v100 2c (ADAPTED gdp_gate_norm, bf16 gate / y): y [rows, H V] bf16 = rms(x * silu(gate)) * w per head of V values (eps); x fp32
    [rows, H V] (the scan's outputs), gate bf16 [rows, H V] (unit column stride, read in place), w fp32 [H V]."""
    y = torch.empty(int(x.shape[0]), int(heads) * GDP_V, dtype=torch.bfloat16, device=x.device)
    if int(x.shape[0]):
        _jit_gdp_prompt_module().gdp_prompt_gate_norm(x, gate, w, float(eps), int(heads), y)
    return y


def prompt_scan(conv: torch.Tensor, ab: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, state: torch.Tensor,
                heads: int, n: int, prepared: bool = False, cuts: Sequence[int] = (),
                at: Optional[Callable[[int, torch.Tensor], None]] = None, lower: Optional[float] = None) -> torch.Tensor:
    """The three kernels on one prompt slice (``prepared``: the rows already ready, gram + scan only), IN PLACE on ``conv`` / ``ab``
    (prepared) and ``state`` (the state after the last row).
    ``cuts`` (nemochonk-1222; ascending, 0 .. rows): the recurrence stops after cuts[j] rows and ``at(j, state)`` is called there -- what it queues on the
    current stream reads the state after exactly those rows -- then goes on from it; the gram is per row and runs once.
    ``conv`` [rows, H (K + R K + R V)] fp32 contiguous (q | k | v as the conv left them); ``ab`` [rows, ab_width] fp32 contiguous, its first
    H (1 + R) columns the decay and step inputs; ``state`` [H, V, K] fp32 contiguous. -> out [rows, H V] fp32 = state . q / sqrt(K)."""
    mod = _jit_gdp_prompt_module()
    out = torch.empty(int(conv.shape[0]), int(heads) * GDP_V, dtype=torch.float32, device=conv.device)
    if int(conv.shape[0]) == 0:
        return out
    if not prepared:                                    # conv_prep (2c) made the rows ready already
        mod.gdp_prompt_prep(conv, ab, a_log, dt_bias, int(heads), int(n), decay_bound(lower))
    mod.gdp_prompt_gram(conv, ab, int(heads), int(n))
    done, rows = 0, int(conv.shape[0])
    for j, c in enumerate(cuts):
        c = int(c)
        if not done <= c <= rows:
            raise ValueError(f"prompt_scan: cuts {list(cuts)} of {rows} rows (ascending, none past the end)")
        if c > done:
            mod.gdp_prompt_scan(conv[done:c], ab[done:c], state, state, out[done:c], int(heads), int(n))
            done = c
        at(j, state)
    if done == 0:
        mod.gdp_prompt_scan(conv, ab, state, state, out, int(heads), int(n))
    elif done < rows:
        mod.gdp_prompt_scan(conv[done:], ab[done:], state, state, out[done:], int(heads), int(n))
    return out


# ------------------------------------------------------------------------------------------------- the same arithmetic in torch
def decay_reference(x: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, lower: Optional[float] = None) -> torch.Tensor:
    """gdp_decay in torch: the decays [rows, H] of the logits ``x`` [rows, H] fp32."""
    x = x + dt_bias.float()[None, :]
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    g = -torch.exp(a_log.float())[None, :] * sp
    return torch.exp(g if lower is None else g.clamp_min(float(lower)))


def prep_reference(conv: torch.Tensor, ab: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, heads: int, n: int,
                   lower: Optional[float] = None) -> None:
    """gdp_prep_kernel's arithmetic in torch (fp32, in place): q of each head and k of each (head, step) times 1 / sqrt(sum x^2 + 1e-6);
    decay exp(-exp(a_log) softplus(x + dt_bias)) (softplus x for x > 20), betas sigmoid(x)."""
    h, r = int(heads), int(n)
    qk = conv[:, : h * (1 + r) * GDP_K].view(-1, h * (1 + r), GDP_K)
    qk.mul_(1.0 / torch.sqrt((qk * qk).sum(-1, keepdim=True) + 1e-6))
    ab[:, :h] = decay_reference(ab[:, :h], a_log, dt_bias, lower)
    ab[:, h: h * (1 + r)] = torch.sigmoid(ab[:, h: h * (1 + r)])


def scan_reference(conv: torch.Tensor, ab: torch.Tensor, state: torch.Tensor, heads: int, n: int) -> torch.Tensor:
    """The prompt scan's recurrence in torch (fp32, the kernel's FORM: a row's dots with the state taken before its steps, the steps'
    coupling from the inner products k_i . k_j, the read q . s + sum_j d_j (k_j . q)) on rows ``prep_reference`` made ready;
    ``state`` [H, V, K] updated in place. -> out [rows, H V]."""
    h, r = int(heads), int(n)
    rows = int(conv.shape[0])
    qc, kc = h * GDP_K, h * r * GDP_K
    q = conv[:, :qc].view(rows, h, GDP_K)
    k = conv[:, qc: qc + kc].view(rows, h, r, GDP_K)
    v = conv[:, qc + kc:].view(rows, h, r, GDP_V)
    decay = ab[:, :h]
    beta = ab[:, h: h * (1 + r)].view(rows, h, r)
    out = torch.empty(rows, h, GDP_V, dtype=torch.float32, device=conv.device)
    s = state
    for t in range(rows):
        kk = torch.einsum("hik,hjk->hij", k[t], k[t])                   # k_i . k_j
        kq = torch.einsum("hjk,hk->hj", k[t], q[t])                      # k_j . q
        xk = torch.einsum("hvk,hjk->hvj", s, k[t])                       # s . k_j (the state before the row)
        xq = torch.einsum("hvk,hk->hv", s, q[t])
        dec = decay[t][:, None]
        ds = []
        for j in range(r):
            sk = dec * xk[:, :, j]
            for i in range(j):
                sk = sk + ds[i] * kk[:, i, j][:, None]
            ds.append(beta[t][:, j][:, None] * (v[t][:, j] - sk))
        o = dec * xq
        for j in range(r):
            o = o + ds[j] * kq[:, j][:, None]
        out[t] = o * (1.0 / GDP_K ** 0.5)
        s.mul_(decay[t][:, None, None])
        for j in range(r):
            s.add_(ds[j][:, :, None] * k[t][:, j][:, None, :])
    return out.view(rows, h * GDP_V)


def conv_prep_reference(proj: torch.Tensor, w: torch.Tensor, state: torch.Tensor, ab: torch.Tensor, a_log: torch.Tensor,
                        dt_bias: torch.Tensor, heads: int, n: int, lower: Optional[float] = None) -> torch.Tensor:
    """gdp_conv_prep_rows_bf16_kernel's arithmetic in torch (fp32): y_t = SiLU(sum_j w[:, j] x[t - 3 + j]) over [state | proj], j from the
    oldest, acc / (1 + exp(-acc)); q / k L2-normed (prep_reference's rule); ``ab`` made ready in place. -> conv fp32 [rows, C]."""
    rows, c = int(proj.shape[0]), int(proj.shape[1])
    seq = torch.cat((state.float(), proj.float()), dim=0)                      # [3 + rows, C]
    acc = torch.zeros(rows, c, dtype=torch.float32, device=proj.device)
    for j in range(CONV_TAPS):
        acc = acc + w.float()[:, j][None, :] * seq[j: j + rows]
    out = acc / (1.0 + torch.exp(-acc))
    h, r = int(heads), int(n)
    qk = out[:, : h * (1 + r) * GDP_K].view(rows, h * (1 + r), GDP_K)
    qk.mul_(1.0 / torch.sqrt((qk * qk).sum(-1, keepdim=True) + 1e-6))
    ab[:, :h] = decay_reference(ab[:, :h], a_log, dt_bias, lower)
    ab[:, h: h * (1 + r)] = torch.sigmoid(ab[:, h: h * (1 + r)])
    return out


def gate_norm_reference(x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float, heads: int) -> torch.Tensor:
    """gdp_gate_norm_bf16_kernel's arithmetic in torch: t = x * g / (1 + exp(-g)), y = t / sqrt(mean_V t^2 + eps) * w, rounded to bf16."""
    rows, h = int(x.shape[0]), int(heads)
    g = gate.float()
    t = (x.float() * (g / (1.0 + torch.exp(-g)))).view(rows, h, GDP_V)
    inv = 1.0 / torch.sqrt((t * t).sum(-1, keepdim=True) / float(GDP_V) + float(eps))
    return (t * inv * w.float().view(1, h, GDP_V)).reshape(rows, h * GDP_V).to(torch.bfloat16)
