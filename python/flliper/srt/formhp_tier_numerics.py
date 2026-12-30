# SPDX-License-Identifier: Apache-2.0
"""Expert-level tier-numerics A/B harness for Form B (spec 6 WP13, spec 4).

The SAME expert (NVFP4 gate/up + down, SwiGLU) is computed through every
arithmetic a Form-B placement can put it on, on CPU tensors, and the outputs
are compared pairwise (max abs, max rel, cosine, rel-L2):

``truth``          float64 dequant weights x float64 activations (the yard-
                   stick; not a tier a boot runs).
``marlin_w4a16``   decode tier on host/peer GPUs (D3): weights dequantised to
                   bf16 (e2m1 x e4m3 block scale is exact in bf16), bf16
                   activations, exact accumulation, per-tensor global scale
                   applied on the accumulator, bf16 outputs, bf16
                   intermediate.  A MODEL of the Marlin NVFP4 path, not the
                   kernel -- GPU parity vs this reference is WP15.
``ggml_q8``        CPU tier: weights go through the REAL ggml NVFP4 block
                   format (``gguf.quants.NVFP4``: 64-weight super-block,
                   4 x ue4m3 scale per 16, doubled-e2m1 nibbles). ggml's
                   NVFP4 has no tensor-global scale: here the e4m3 block
                   scales are carried unchanged (ue4m3 == e4m3fn for
                   positive values, exact) and the global scale
                   (``weight_scale_2``) is a separate per-tensor multiply on
                   the GEMM output. Activations are real ggml Q8_0
                   (``gguf.quants.Q8_0``, bit-exact to ggml-quants.c), fp32
                   intermediate re-quantised to Q8_0 for the down GEMM.
``ggml_w4a16``     CPU tier since formhp-cpuw4a16-1029
                   (W4A16 everywhere): the same ggml NVFP4 weights, fp32
                   activations (no Q8_0), fp32 SwiGLU intermediate (never
                   rounded to 8 bit). The tier the AVX2 kernel and the
                   zero-copy assist compute (``python -m
                   flliper.srt.formhp_tier_numerics --real`` also runs the
                   REAL kernels, ``avx2_w4a16`` / ``avx2_q8``, on checkpoint
                   experts).
``ggml_q8_fold``   same, but the global scale is FOLDED into the block
                   scales (a second rounding to 3 mantissa bits, and values
                   below 2^-6 fall into the ue4m3 subnormal range or flush to
                   zero). WP5 ("scale folding") has to choose between the two
                   layouts; this tier prices the folded one, with its
                   flush/saturation counts, on real tensors.
``native_w4a4``    prefill host tier (D3): exact weights, activations
                   quantised to NVFP4 (group 16, e4m3 scale, dynamic
                   per-tensor global scale, the ModelOpt/``suggest_nvfp4_
                   global_scale`` convention), bf16 GEMM output, intermediate
                   re-quantised to NVFP4.

Adoption: the ggml side is the ``gguf`` PyPI package
(MIT), not re-implemented; the NVFP4 quantiser below is the standard E2M1 /
E4M3 recipe (round-to-nearest-even on the E2M1 grid, ``torch.float8_e4m3fn``
for the scales). What is NOT done here: no comparison against a running
ggml/kt-kernel binary and no GPU kernel -- accumulation order is deliberately
exact (float64) in every tier so only QUANTISATION differences show; the
reduction-order noise belongs to the model-level KLD gate in
``formhp_instruments.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from flliper.srt.formhp_instruments import (
    FormhpNumericsRefusal,
    FormhpTensorDelta,
    compare_formhp_tensors,
)

__all__ = [
    "E2M1_MAGNITUDES",
    "NVFP4_GROUP",
    "GGML_SUPER_BLOCK",
    "Q8_0_BLOCK",
    "TIER_NAMES",
    "DECODE_COSINE_MIN",
    "NATIVE_COSINE_MIN",
    "FormhpNvfp4Tensor",
    "FormhpExpertNvfp4",
    "GgmlScaleFoldStats",
    "FormhpTierPair",
    "FormhpExpertABResult",
    "quantize_nvfp4_reference",
    "dequantize_nvfp4",
    "nvfp4_to_ggml_blocks",
    "ggml_dequant_weights",
    "make_synthetic_expert",
    "expert_truth_fp64",
    "expert_marlin_w4a16",
    "expert_ggml_q8",
    "expert_ggml_w4a16",
    "expert_ggml_q8_fold",
    "expert_native_w4a4",
    "expert_tier_ab",
]

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_GROUP = 16
GGML_SUPER_BLOCK = 64  # 4 x 16, ggml NVFP4 block (gguf.quants.NVFP4)
Q8_0_BLOCK = 32
_E4M3_MAX = 448.0

TIER_NAMES = (
    "truth",
    "marlin_w4a16",
    "ggml_q8",
    "ggml_w4a16",
    "ggml_q8_fold",
    "native_w4a4",
)

#: not fixed by the spec (it fixes only the model-level KLD band); tunables
#: with measured defaults, see ``expert_tier_ab`` and the report.
DECODE_COSINE_MIN = 0.999
NATIVE_COSINE_MIN = 0.97

_E2M1_LUT = torch.tensor(
    list(E2M1_MAGNITUDES) + [-m for m in E2M1_MAGNITUDES], dtype=torch.float64
)


@dataclass(frozen=True)
class FormhpNvfp4Tensor:
    """NVFP4 tensor in ModelOpt form: dequant = e2m1 * block_scale * global.

    ``codes`` uint8 [N, K], low nibble used (bit 3 = sign, bits 0-2 = index
    into ``E2M1_MAGNITUDES``); ``scales`` float32 [N, K//16] holding exact
    e4m3 values; ``global_scale`` is ModelOpt's ``weight_scale_2``.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: float

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.codes.shape[0]), int(self.codes.shape[1]))


@dataclass(frozen=True)
class FormhpExpertNvfp4:
    """One expert: fused gate/up [2I, H] (gate rows first) and down [H, I]."""

    gate_up: FormhpNvfp4Tensor
    down: FormhpNvfp4Tensor

    @property
    def hidden(self) -> int:
        return self.gate_up.shape[1]

    @property
    def inter(self) -> int:
        return self.gate_up.shape[0] // 2


# ---------------------------------------------------------------------------
# NVFP4 reference quantiser / dequantiser
# ---------------------------------------------------------------------------
def _round_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, _E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def _nearest_e2m1_codes(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto the E2M1 grid; returns uint8 nibbles."""
    mags = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float64)
    a = v.abs().clamp(max=6.0).to(torch.float64)
    dist = (a.unsqueeze(-1) - mags).abs()
    # exact ties go to the EVEN index (even mantissa bit): penalise odd ones
    odd = (torch.arange(8) % 2 == 1).to(torch.float64) * 1e-12
    idx = torch.argmin(dist + odd, dim=-1)
    sign = (v < 0).to(torch.int64) * 8
    return (idx + sign).to(torch.uint8)


def quantize_nvfp4_reference(
    w: torch.Tensor, global_scale: Optional[float] = None
) -> FormhpNvfp4Tensor:
    """Quantise a float [N, K] tensor to NVFP4 (group 16, ModelOpt recipe).

    ``global_scale`` defaults to amax/(6*448) (ModelOpt ``weight_scale_2``);
    the activation path uses the same recipe per call.
    """
    if w.dim() != 2 or w.shape[1] % NVFP4_GROUP != 0:
        raise FormhpNumericsRefusal(
            f"quantize_nvfp4_reference: need [N, K%16==0], got {tuple(w.shape)}"
        )
    if w.device.type != "cpu":
        raise FormhpNumericsRefusal("quantize_nvfp4_reference: CPU tensors only")
    n, k = w.shape
    w32 = w.detach().to(torch.float32)
    if global_scale is None:
        amax = float(w32.abs().max().item())
        global_scale = amax / (6.0 * _E4M3_MAX) if amax > 0.0 else 1.0
    g = w32.reshape(n, k // NVFP4_GROUP, NVFP4_GROUP)
    amax_g = g.abs().amax(dim=-1)
    scales = _round_e4m3(amax_g / 6.0 / float(global_scale))
    eff = scales * float(global_scale)
    safe = torch.where(eff > 0, eff, torch.ones_like(eff))
    v = torch.where(eff.unsqueeze(-1) > 0, g / safe.unsqueeze(-1), torch.zeros_like(g))
    codes = _nearest_e2m1_codes(v).reshape(n, k)
    return FormhpNvfp4Tensor(codes=codes, scales=scales, global_scale=float(global_scale))


def dequantize_nvfp4(t: FormhpNvfp4Tensor, include_global: bool = True) -> torch.Tensor:
    """float64 [N, K] dequant; ``include_global=False`` leaves the tensor-
    global factor out (the Marlin tier applies it on the accumulator)."""
    n, k = t.shape
    vals = _E2M1_LUT[(t.codes.to(torch.int64) & 0xF)].reshape(n, k // NVFP4_GROUP, NVFP4_GROUP)
    out = vals * t.scales.to(torch.float64).unsqueeze(-1)
    if include_global:
        out = out * float(t.global_scale)
    return out.reshape(n, k)


# ---------------------------------------------------------------------------
# ggml (gguf package) side
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GgmlScaleFoldStats:
    """What folding the tensor-global scale into ue4m3 block scales costs."""

    blocks: int
    flushed_to_zero: int      # nonzero effective scale below the ue4m3 range
    saturated: int            # effective scale above 448 (clamped)
    max_rel_scale_err: float  # over blocks with a nonzero effective scale
    mean_rel_scale_err: float


def nvfp4_to_ggml_blocks(
    t: FormhpNvfp4Tensor, fold_global: bool = False
) -> Tuple[np.ndarray, GgmlScaleFoldStats]:
    """Pack an NVFP4 tensor into real ggml NVFP4 super-blocks (36 B / 64 w).

    Layout per ``gguf.quants.NVFP4.dequantize_blocks``: 4 ue4m3 scale bytes,
    then for each of the 4 sub-blocks 8 bytes, byte i = code[i] (low nibble)
    | code[i+8] (high nibble). ``fold_global=False`` stores the e4m3 block
    scales byte-for-byte (the global scale stays a tensor-level factor);
    ``fold_global=True`` re-encodes block scale x global with ggml's own
    ``fp32_to_ue4m3`` and reports what that cost.
    """
    from gguf.quants import NVFP4

    n, k = t.shape
    if k % GGML_SUPER_BLOCK != 0:
        raise FormhpNumericsRefusal(
            f"ggml NVFP4 needs K % 64 == 0, got K={k} (the real CPU kernel "
            "has the same constraint)"
        )
    if fold_global:
        eff = (t.scales.to(torch.float64) * float(t.global_scale)).numpy().astype(np.float32)
        raw = NVFP4.fp32_to_ue4m3(eff)  # [N, K/16] uint8
    else:
        eff = t.scales.numpy().astype(np.float32)
        raw = t.scales.to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
        if np.any(raw == 0x7F):
            raise FormhpNumericsRefusal("e4m3 NaN byte 0x7F in block scales")
    back = NVFP4.ue4m3_to_fp32(raw) * 2.0  # undo the kvalues 0.5 factor
    eff64 = eff.astype(np.float64)
    nz = eff64 > 0
    rel = np.abs(back.astype(np.float64) - eff64)[nz] / eff64[nz]
    stats = GgmlScaleFoldStats(
        blocks=int(eff.size),
        flushed_to_zero=int(np.sum(nz & (raw == 0))),
        saturated=int(np.sum(eff64 > _E4M3_MAX)),
        max_rel_scale_err=float(rel.max()) if rel.size else 0.0,
        mean_rel_scale_err=float(rel.mean()) if rel.size else 0.0,
    )
    codes = t.codes.numpy().astype(np.uint8) & 0xF
    n_super = n * k // GGML_SUPER_BLOCK
    c = codes.reshape(n_super, 4, 2, 8)  # [super, sub, half, i]
    qs = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).astype(np.uint8).reshape(n_super, 32)
    d = raw.reshape(n_super, 4)
    return np.concatenate([d, qs], axis=1), stats


def ggml_dequant_weights(
    t: FormhpNvfp4Tensor, fold_global: bool = False
) -> Tuple[torch.Tensor, GgmlScaleFoldStats]:
    """float64 [N, K] weights as the ggml NVFP4 format actually represents
    them, tensor-global scale included (as a separate factor unless folded)."""
    from gguf.quants import NVFP4

    blocks, stats = nvfp4_to_ggml_blocks(t, fold_global)
    n, k = t.shape
    w = torch.from_numpy(NVFP4.dequantize_blocks(blocks).reshape(n, k).astype(np.float64))
    if not fold_global:
        w = w * float(t.global_scale)
    return w, stats


def _q8_0_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """x [R, C] -> ggml Q8_0 (blocks of 32 along C) -> back, float64."""
    from gguf.quants import Q8_0

    r, c = x.shape
    if c % Q8_0_BLOCK != 0:
        raise FormhpNumericsRefusal(f"Q8_0 needs C % 32 == 0, got {c}")
    blocks = x.detach().to(torch.float32).numpy().reshape(-1, Q8_0_BLOCK)
    q = Q8_0.quantize_blocks(blocks)
    return torch.from_numpy(Q8_0.dequantize_blocks(q).astype(np.float64)).reshape(r, c)


# ---------------------------------------------------------------------------
# tiers
# ---------------------------------------------------------------------------
def _silu(x: torch.Tensor) -> torch.Tensor:
    return x / (1.0 + torch.exp(-x))


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float64)


def _check_x(x: torch.Tensor, e: FormhpExpertNvfp4) -> None:
    if x.device.type != "cpu" or x.dim() != 2 or x.shape[1] != e.hidden:
        raise FormhpNumericsRefusal(
            f"activations must be CPU [T, {e.hidden}], got {x.device} {tuple(x.shape)}"
        )


def expert_truth_fp64(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    _check_x(x, e)
    h = x.to(torch.float64) @ dequantize_nvfp4(e.gate_up).T
    a = _silu(h[:, : e.inter]) * h[:, e.inter:]
    return (a @ dequantize_nvfp4(e.down).T).to(torch.float32)


def expert_marlin_w4a16(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    _check_x(x, e)
    w1 = _bf16(dequantize_nvfp4(e.gate_up, include_global=False))
    w2 = _bf16(dequantize_nvfp4(e.down, include_global=False))
    h = _bf16((_bf16(x) @ w1.T) * float(e.gate_up.global_scale))
    a = _bf16(_silu(h[:, : e.inter]) * h[:, e.inter:])
    y = _bf16((a @ w2.T) * float(e.down.global_scale))
    return y.to(torch.float32)


def _expert_ggml(x: torch.Tensor, e: FormhpExpertNvfp4, fold: bool) -> torch.Tensor:
    _check_x(x, e)
    w1, _ = ggml_dequant_weights(e.gate_up, fold)
    w2, _ = ggml_dequant_weights(e.down, fold)
    h = (_q8_0_roundtrip(x) @ w1.T).to(torch.float32).to(torch.float64)
    a = (_silu(h[:, : e.inter]) * h[:, e.inter:]).to(torch.float32)
    return (_q8_0_roundtrip(a) @ w2.T).to(torch.float32)


def expert_ggml_q8(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    return _expert_ggml(x, e, fold=False)


def expert_ggml_w4a16(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    """formhp-cpuw4a16-1029: ggml weights, fp32 activations, fp32 intermediate (exact accumulation like every tier here)."""
    _check_x(x, e)
    w1, _ = ggml_dequant_weights(e.gate_up, False)
    w2, _ = ggml_dequant_weights(e.down, False)
    h = (x.to(torch.float32).to(torch.float64) @ w1.T).to(torch.float32).to(torch.float64)
    a = (_silu(h[:, : e.inter]) * h[:, e.inter:]).to(torch.float32).to(torch.float64)
    return (a @ w2.T).to(torch.float32)


def expert_ggml_q8_fold(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    return _expert_ggml(x, e, fold=True)


def _nvfp4_act_roundtrip(a: torch.Tensor) -> torch.Tensor:
    return dequantize_nvfp4(quantize_nvfp4_reference(a.to(torch.float32)))


def expert_native_w4a4(x: torch.Tensor, e: FormhpExpertNvfp4) -> torch.Tensor:
    _check_x(x, e)
    h = _bf16(_nvfp4_act_roundtrip(x) @ dequantize_nvfp4(e.gate_up).T)
    a = _silu(h[:, : e.inter]) * h[:, e.inter:]
    return _bf16(_nvfp4_act_roundtrip(a) @ dequantize_nvfp4(e.down).T).to(torch.float32)


_TIER_FN = {
    "truth": expert_truth_fp64,
    "marlin_w4a16": expert_marlin_w4a16,
    "ggml_q8": expert_ggml_q8,
    "ggml_w4a16": expert_ggml_w4a16,
    "ggml_q8_fold": expert_ggml_q8_fold,
    "native_w4a4": expert_native_w4a4,
}


def make_synthetic_expert(
    hidden: int = 256, inter: int = 128, seed: int = 0, std: float = 0.02
) -> FormhpExpertNvfp4:
    """Gaussian expert, quantised through the NVFP4 reference recipe."""
    g = torch.Generator().manual_seed(seed)
    gu = torch.randn(2 * inter, hidden, generator=g) * std
    dn = torch.randn(hidden, inter, generator=g) * std
    return FormhpExpertNvfp4(
        gate_up=quantize_nvfp4_reference(gu), down=quantize_nvfp4_reference(dn)
    )


# ---------------------------------------------------------------------------
# the A/B
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FormhpTierPair:
    a: str
    b: str
    kind: str  # "decode" (gated at decode floor), "native" (native floor), "info"
    delta: FormhpTensorDelta


@dataclass(frozen=True)
class FormhpExpertABResult:
    ok: bool
    rows: int
    pairs: Tuple[FormhpTierPair, ...]
    scale_fold_gate_up: GgmlScaleFoldStats  # of the ggml_q8_fold tier
    scale_fold_down: GgmlScaleFoldStats
    decode_cosine_min: float
    native_cosine_min: float
    reasons: Tuple[str, ...]

    def pair(self, a: str, b: str) -> FormhpTierPair:
        for p in self.pairs:
            if (p.a, p.b) == (a, b):
                return p
        raise KeyError((a, b))

    def as_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "rows": self.rows,
            "decode_cosine_min": self.decode_cosine_min,
            "native_cosine_min": self.native_cosine_min,
            "pairs": [
                {
                    "a": p.a, "b": p.b, "kind": p.kind,
                    "max_abs": p.delta.max_abs, "max_rel": p.delta.max_rel,
                    "cosine": p.delta.cosine, "rel_l2": p.delta.rel_l2,
                }
                for p in self.pairs
            ],
            "scale_fold": {
                "gate_up": self.scale_fold_gate_up.__dict__,
                "down": self.scale_fold_down.__dict__,
            },
            "reasons": list(self.reasons),
        }


#: (a, b, kind): decode tiers must agree with each other and the truth
#: (D3: same dequant-to-bf16 arithmetic); native W4A4 differs by design and
#: is held to the lower floor; the folded-scale ggml layout is a WP5 design
#: choice and is reported, never gated.
_PAIRS = (
    ("truth", "marlin_w4a16", "decode"),
    ("truth", "ggml_q8", "decode"),
    ("marlin_w4a16", "ggml_q8", "decode"),
    ("truth", "ggml_w4a16", "decode"),
    ("marlin_w4a16", "ggml_w4a16", "decode"),
    ("ggml_q8", "ggml_w4a16", "info"),
    ("truth", "native_w4a4", "native"),
    ("marlin_w4a16", "native_w4a4", "native"),
    ("ggml_q8", "native_w4a4", "native"),
    ("truth", "ggml_q8_fold", "info"),
    ("marlin_w4a16", "ggml_q8_fold", "info"),
)


def expert_tier_ab(
    x: torch.Tensor,
    expert: FormhpExpertNvfp4,
    decode_cosine_min: float = DECODE_COSINE_MIN,
    native_cosine_min: float = NATIVE_COSINE_MIN,
) -> FormhpExpertABResult:
    """Run the four arithmetics on ``x`` [T, H] and compare all pairs.

    ``ok`` needs every decode-tier pair at ``decode_cosine_min`` and every
    native-involving pair at ``native_cosine_min`` (``info`` pairs are
    reported only); the floors are NOT spec
    values (the spec fixes the model-level KLD band only) and are echoed in
    the result with every pair's numbers so a reviewer reads the evidence.
    """
    outs: Dict[str, torch.Tensor] = {name: fn(x, expert) for name, fn in _TIER_FN.items()}
    _, fold_gu = ggml_dequant_weights(expert.gate_up, fold_global=True)
    _, fold_dn = ggml_dequant_weights(expert.down, fold_global=True)
    pairs: List[FormhpTierPair] = []
    reasons: List[str] = []
    ok = True
    for a, b, kind in _PAIRS:
        d = compare_formhp_tensors(outs[a], outs[b])
        if kind == "info":
            reasons.append(
                "info %s vs %s: cosine %.6f (max_rel %.4g, rel_l2 %.4g)"
                % (a, b, d.cosine, d.max_rel, d.rel_l2)
            )
        else:
            floor = decode_cosine_min if kind == "decode" else native_cosine_min
            good = d.cosine >= floor  # NaN compares False -> not ok
            ok = ok and good
            reasons.append(
                "%s %s vs %s: cosine %.6f %s %.4f (max_rel %.4g, rel_l2 %.4g)"
                % ("ok " if good else "LOW", a, b, d.cosine, ">=" if good else "<",
                   floor, d.max_rel, d.rel_l2)
            )
        pairs.append(FormhpTierPair(a=a, b=b, kind=kind, delta=d))
    return FormhpExpertABResult(
        ok=ok,
        rows=int(x.shape[0]),
        pairs=tuple(pairs),
        scale_fold_gate_up=fold_gu,
        scale_fold_down=fold_dn,
        decode_cosine_min=decode_cosine_min,
        native_cosine_min=native_cosine_min,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# formhp-cpuw4a16-1029: checkpoint experts through the models AND the real CPU kernels
# ---------------------------------------------------------------------------
def expert_from_checkpoint(ckpt: str, layer: int, expert: int) -> Tuple[FormhpExpertNvfp4, Dict[str, torch.Tensor]]:
    """A checkpoint expert (ModelOpt NVFP4: packed uint8 [N, K/2] low nibble = even element, e4m3 [N, K/16], weight_scale_2)
    as this harness's tensor (codes unpacked, scales as float32) plus the raw projections (for the CPU tier's ggml builder).
    Gate and up must share ``weight_scale_2`` (they do in the checkpoints of this fork: one ``gs13`` per expert)."""
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import load_expert_projection

    raw = {p: load_expert_projection(ckpt, layer, expert, p) for p in ("gate_proj", "up_proj", "down_proj")}

    def tens(r) -> FormhpNvfp4Tensor:
        w = r["weight"]
        codes = torch.stack([w & 0x0F, w >> 4], dim=-1).reshape(w.shape[0], w.shape[1] * 2)
        return FormhpNvfp4Tensor(codes=codes.contiguous(), scales=r["weight_scale"].to(torch.float32).contiguous(),
                                 global_scale=float(r["weight_scale_2"]))

    g, u, d = tens(raw["gate_proj"]), tens(raw["up_proj"]), tens(raw["down_proj"])
    if g.global_scale != u.global_scale:
        raise FormhpNumericsRefusal(f"layer {layer} expert {expert}: gate / up weight_scale_2 differ")
    gu = FormhpNvfp4Tensor(codes=torch.cat([g.codes, u.codes], 0), scales=torch.cat([g.scales, u.scales], 0),
                           global_scale=g.global_scale)
    return FormhpExpertNvfp4(gate_up=gu, down=d), raw


def activations(hidden: int, tokens: int, seed: int, outliers: bool) -> torch.Tensor:
    """bf16-valued test activations [T, H] (the door's x is bf16): unit gaussian, with ``outliers`` a few channels x 20-60 and
    a log-normal channel spread -- the shape of residual-stream hidden states, where per-32 Q8_0 blocks lose the most."""
    g = torch.Generator().manual_seed(int(seed))
    x = torch.randn(tokens, hidden, generator=g)
    if outliers:
        x = x * torch.exp(0.6 * torch.randn(hidden, generator=g))
        idx = torch.randperm(hidden, generator=g)[: max(1, hidden // 256)]
        x[:, idx] *= 20.0 + 40.0 * torch.rand(len(idx), generator=g)
    return x.to(torch.bfloat16).to(torch.float32)


def real_kernel_outputs(x: torch.Tensor, raw: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """The CPU tier's REAL AVX2 kernels on the checkpoint expert: ``avx2_w4a16`` (default) and ``avx2_q8`` (the old arithmetic)."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    e = k.expert_from_native_projections(
        *((raw[p]["weight"], raw[p]["weight_scale"], float(raw[p]["weight_scale_2"])) for p in ("gate_proj", "up_proj", "down_proj")))
    return {"avx2_w4a16": k.expert_forward_single(e, x, k.KERNEL_W4A16),
            "avx2_q8": k.expert_forward_single(e, x, k.KERNEL_Q8_BASALT)}


def real_expert_report(ckpt: str, picks: List[Tuple[int, int]], tokens: int = 8, seed: int = 0,
                       outliers: bool = True) -> List[Dict[str, object]]:
    """Per checkpoint expert: every tier (models + real kernels) against ``marlin_w4a16`` and ``truth``."""
    rows = []
    names = ("ggml_q8", "ggml_w4a16", "avx2_q8", "avx2_w4a16")
    for i, (layer, expert) in enumerate(picks):
        e, raw = expert_from_checkpoint(ckpt, layer, expert)
        x = activations(e.hidden, tokens, seed + i, outliers)
        outs = {"truth": expert_truth_fp64(x, e), "marlin_w4a16": expert_marlin_w4a16(x, e),
                "ggml_q8": expert_ggml_q8(x, e), "ggml_w4a16": expert_ggml_w4a16(x, e)}
        outs.update(real_kernel_outputs(x, raw))
        for n in names:
            for ref in ("marlin_w4a16", "truth"):
                d = compare_formhp_tensors(outs[ref], outs[n])
                rows.append({"layer": layer, "expert": expert, "tier": n, "vs": ref, "rel_l2": d.rel_l2, "cosine": d.cosine,
                             "max_rel": d.max_rel})
        d = compare_formhp_tensors(outs["truth"], outs["marlin_w4a16"])
        rows.append({"layer": layer, "expert": expert, "tier": "marlin_w4a16", "vs": "truth", "rel_l2": d.rel_l2,
                     "cosine": d.cosine, "max_rel": d.max_rel})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import statistics

    ap = argparse.ArgumentParser(description="formhp tier numerics on checkpoint experts (CPU only)")
    ap.add_argument("--ckpt", required=True, help="an NVFP4 checkpoint, e.g. nvidia/Qwen3.8-Flash-Next-NVFP4")
    ap.add_argument("--picks", default="0:0,5:17,11:123,20:300,29:77,38:450,47:511")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--plain", action="store_true", help="unit gaussian activations (default: outlier channels)")
    a = ap.parse_args(argv)
    picks = [tuple(int(v) for v in p.split(":")) for p in a.picks.split(",")]
    rows = real_expert_report(a.ckpt, picks, a.tokens, outliers=not a.plain)
    print(f"checkpoint {a.ckpt}, experts {picks}, T={a.tokens}, activations {'gaussian' if a.plain else 'outlier channels'}")
    print(f"{'tier':<13} {'vs':<13} {'rel_l2 median':>13} {'rel_l2 max':>11} {'cosine min':>11} {'max_rel max':>11}")
    keys = []
    for r in rows:
        if (r["tier"], r["vs"]) not in keys:
            keys.append((r["tier"], r["vs"]))
    for t, v in keys:
        sel = [r for r in rows if r["tier"] == t and r["vs"] == v]
        print(f"{t:<13} {v:<13} {statistics.median(r['rel_l2'] for r in sel):13.3e} {max(r['rel_l2'] for r in sel):11.3e} "
              f"{min(r['cosine'] for r in sel):11.7f} {max(r['max_rel'] for r in sel):11.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
