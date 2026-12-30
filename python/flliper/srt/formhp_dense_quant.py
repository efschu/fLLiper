# SPDX-License-Identifier: Apache-2.0
"""Form-B (WP8): dense online BF16 -> FP8 E4M3 per-channel quantisation spec.

Design spec
row 8, decision D7 and risk R10: the dense BF16 working set (6.85 GiB,
5.3 ms/round of the C1 round time) and the BF16 lm_head (0.9 ms x verify +
draft rows) are ~40 % of the decode round; online FP8 E4M3 of that set is
the lever. "Online" = quantised once at load from the BF16 checkpoint
(existing Marlin-FP8 / modelopt-FP8 linear methods consume the result); no
runtime requantisation of activations (still W8A16-style: weights FP8,
activations BF16). Default ON when the KLD gate (tools/formhp_kld_gate.py)
passes; ``--dense-quant none`` keeps BF16 (D7).

This module is the SPEC: shape rules + quantiser + closed error bound, with
a reference quantiser so the KLD harness and the runtime methods grade
against one definition. It is deliberately import-light (torch only).

Per-channel scheme (per output row, symmetric, no zero-point):
    scale[n] = max(abs(w[n, :])) / 448            (448 = E4M3_MAX)
    q[n, k]  = round_to_e4m3(w[n, k] / scale[n])  (RN-even via torch cast)
    w_hat    = float(q) * scale
Per-channel (not per-group 128 like the checkpoint's group_1) because the
dense GEMMs are read whole-row per decode step and one fp32 scale per row
keeps the dequant a single broadcast multiply; it also puts no alignment
constraint on K (shape rule below).

Error bound (exact, measured, and asserted by the WP8 test on a REAL BF16
tensor slice from the checkpoint):
    |w_hat[n,k] - w[n,k]| <= |w[n,k]| * (2**-4 + 2**-24) + scale[n] * 2**-10
  * 2**-4: e4m3 has 3 mantissa bits -> half-ulp relative error bound in the
    normal range (verified: max observed 0.0588 < 0.0625).
  * 2**-24: the fp32 divide w/scale itself (one RN step).
  * scale * 2**-10: half the e4m3 subnormal spacing (min subnormal 2**-9);
    covers values that round to zero.
Tensor-level: RMS(err) / RMS(w) <= 2**-4 / sqrt(3) = 0.0361 (rounding noise
uniform in the half-ulp); measured 0.026 on synthetic lognormal weights and
asserted on the real slice.

Shape rules: quantisation needs a 2-D [out, in] weight. 1-D tensors
(norms, gains, A_log, dt_bias, multipliers) and tiny 2-D tables stay BF16
-- no bandwidth win at their size, and the router decision is the one
error mode that costs more than the bytes (a flipped top-k expert swaps a
whole expert computation; a FP8'd weight error does not). lm_head is
served by the same row scheme under the separate label ``fp8_head`` so the
launcher can gate it independently (residency lever row "+0.59 GiB").
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, NamedTuple, Optional, Sequence, Tuple

import torch

__all__ = [
    "E4M3_MAX",
    "E4M3_MIN_NORMAL",
    "E4M3_MIN_SUBNORMAL",
    "REL_ROUND_BOUND",
    "FP32_REL",
    "SUBNORMAL_ABS_LOG2",
    "RMS_RATIO_BOUND",
    "TinyTableFloorMiB",
    "per_channel_scales",
    "quantize_dense_e4m3_per_channel",
    "dequantize_e4m3_per_channel",
    "fp8_e4m3_elementwise_bound",
    "rms_error_ratio",
    "DenseQuantDecision",
    "dense_quant_policy",
    "quantize_rows_chunked",
    "module_tensor_name",
    "module_quant_action",
    "DenseFp8Census",
    "dense_fp8_census",
    "dense_fp8_census_from_dir",
    "DenseFp8Arm",
    "ONLINE_MODES",
    "PRECISION_VALUES",
    "arm",
    "disarm",
    "armed",
    "online_fp8_method",
    "SHARED_HC_MODES",
    "SHARED_HC_DEFAULT",
    "shared_hc_member",
    "shared_hc_effective",
    "shared_hc_switch",
]

#: Largest finite float8_e4m3fn magnitude.
E4M3_MAX = 448.0
#: Smallest e4m3 normal (2**-6).
E4M3_MIN_NORMAL = 2.0**-6
#: Smallest e4m3 subnormal (2**-9); half of it (2**-10) is the absolute
#: rounding-error bound once a value is in the subnormal range.
E4M3_MIN_SUBNORMAL = 2.0**-9
#: Half-ulp relative rounding bound of e4m3 in the normal range.
REL_ROUND_BOUND = 2.0**-4
#: One rounding step of fp32 arithmetic (for the w/scale divide).
FP32_REL = 2.0**-24
#: log2 of the subnormal absolute bound expressed in scale units.
SUBNORMAL_ABS_LOG2 = -10.0
#: Tensor-level RMS error ratio bound: 2**-4 / sqrt(3).
RMS_RATIO_BOUND = REL_ROUND_BOUND / math.sqrt(3.0)
#: 2-D tensors below this many MiB in BF16 stay BF16 (no win; see module
#: docstring). 1 MiB covers every tiny table in the dense set (largest
#: kept tiny table: attn_hyper_connection.block_inject_weight 4x10240 BF16
#: = 0.08 MiB).
TinyTableFloorMiB = 1.0

#: Scale floor for all-zero rows, so dequant cannot produce 0/0 NaN.
_ZERO_ROW_SCALE = 2.0**-30

# Name patterns of the 6.85 GiB dense set (design section 2.2: attention
# (12 full-attn layers), GDN (36 linear-attn layers), HC mixers, shared
# experts). Verified against the real checkpoint's tensor names.
_DENSE_FP8_PATTERNS = (
    r"\.self_attn\.(q|k|v|o)_proj\.weight$",
    # QSA indexer projection (12 full-attention layers, [640, 2560] BF16).
    r"\.self_attn\.indexer\.index_qk_proj\.weight$",
    r"\.linear_attn\.in_proj_(qkv|z|a|b)\.weight$",
    r"\.linear_attn\.out_proj\.weight$",
    r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$",
    # Hyper-connection mixers: per-layer (attn_/mlp_hyper_connection) AND the
    # top-level/mtp hyper_connection_mixer all end in input_mix_weight_{up,
    # down}.weight; one pattern covers all three families.
    r"input_mix_weight_(up|down)\.weight$",
)
# Kept BF16 on purpose -- reasons in the module docstring.
_KEEP_PATTERNS = (
    r"\.mlp\.gate\.weight$",            # router: top-k flip cost >> bytes
    r"\.mlp\.shared_expert_gate\.weight$",  # 1-row sigmoid gate, tiny
    r"\.linear_attn\.(A_log|dt_bias)$",
    r"\.linear_attn\.conv1d\.weight$",
    r"\.linear_attn\.norm\.weight$",
    r"_norm\.weight$",
    r"\.norm\.weight$",
    r"layer_multipliers",
    r"embed_tokens",                    # RAM-tier lever, separate decision
    r"\.fc\.weight$",                   # MTP projection: small, hot
)
_HEAD_PATTERN = re.compile(r"lm_head\.weight$")

# formhp-sharedhc-1030: the two
# families of the dense set above that stay BF16 under FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 (default) whatever the dense switch
# says. The policy below still CLASSIFIES them as dense ("fp8" = "may be quantised": the spec, the census, the
# FLLIPER_FORMHP_SHARED_HC_QUANT=follow arm); the load seam and the plan read the switch.
_SHARED_HC_PATTERNS = (
    ("shared", re.compile(r"\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$")),
    ("hc", re.compile(r"input_mix_weight_(up|down)\.weight$")),
)
#: ``bf16`` = shared experts + HC mixers BF16 (default); ``follow`` = they follow FLLIPER_FORMHP_DENSE_QUANT
SHARED_HC_MODES = ("bf16", "follow")
SHARED_HC_DEFAULT = "bf16"


def shared_hc_member(name: str) -> Optional[str]:
    """``shared`` / ``hc`` for a checkpoint tensor name of the shared-expert / hyper-connection-mixer family, else None."""
    for label, pat in _SHARED_HC_PATTERNS:
        if pat.search(name):
            return label
    return None


def shared_hc_switch(value=None) -> str:
    """The validated switch word: ``value`` when given, else FLLIPER_FORMHP_SHARED_HC_QUANT (default ``bf16``). A word outside
    SHARED_HC_MODES is a named refusal (a typo must not silently quantise -- or silently keep -- 0.8 GiB)."""
    if value is None:
        try:
            from flliper.srt.environ import envs

            value = envs.FLLIPER_FORMHP_SHARED_HC_QUANT.get()
        except Exception:  # noqa: BLE001 -- no env registry (bare unit test): the default
            value = SHARED_HC_DEFAULT
    v = str(value or SHARED_HC_DEFAULT).strip().lower()
    if v not in SHARED_HC_MODES:
        raise ValueError(f"FLLIPER_FORMHP_SHARED_HC_QUANT={value!r} is not one of {SHARED_HC_MODES}")
    return v


def shared_hc_effective(dense_precision: Optional[str], switch: str) -> str:
    """The precision shared experts + HC mixers really get: ``bf16`` under the switch ``bf16`` or a BF16 dense set, else the
    dense precision (``follow``)."""
    d = str(dense_precision or "bf16")
    if switch == "bf16" or d == "bf16":
        return "bf16"
    return d


def per_channel_scales(w: torch.Tensor) -> torch.Tensor:
    """fp32 [out] symmetric per-row scales: row amax / 448, floored."""
    if w.ndim != 2:
        raise ValueError(
            f"per-channel quantisation needs a 2-D [out, in] weight, got "
            f"{tuple(w.shape)}"
        )
    amax = w.to(torch.float32).abs().amax(dim=1)
    return (amax / E4M3_MAX).clamp_min(_ZERO_ROW_SCALE)


def quantize_dense_e4m3_per_channel(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise one dense BF16/FP32 weight to (e4m3 codes, fp32 scales).

    torch's cast to float8_e4m3fn is round-to-nearest-even, which is what
    the bound in the module docstring assumes. Input must be BF16 or FP32:
    BF16 is the checkpoint dtype (6.85 GiB set) and every BF16 value is
    exactly representable in FP32, so the divide sees no extra rounding.
    """
    if w.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"dense quantisation input must be bf16/fp32, got {w.dtype}")
    scales = per_channel_scales(w)
    codes = (w.to(torch.float32) / scales.unsqueeze(1)).to(torch.float8_e4m3fn)
    return codes, scales


def dequantize_e4m3_per_channel(
    codes: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    if codes.dtype != torch.float8_e4m3fn:
        raise ValueError(f"expected float8_e4m3fn codes, got {codes.dtype}")
    return (codes.to(torch.float32) * scales.unsqueeze(1)).to(out_dtype)


def fp8_e4m3_elementwise_bound(
    w: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Per-element error bound [out, in] for the scheme above.

    |w_hat - w| <= |w| * (2**-4 + 2**-24) + scale * 2**-10 -- see module
    docstring for each term's origin. No empirical slack; the bound holds
    as computed (asserted on a real BF16 slice in the WP8 test).
    """
    w32 = w.to(torch.float32)
    return w32.abs() * (REL_ROUND_BOUND + FP32_REL) + scales.unsqueeze(
        1
    ) * (2.0**SUBNORMAL_ABS_LOG2)


def rms_error_ratio(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """RMS(err)/RMS(w) over the whole tensor; bound RMS_RATIO_BOUND."""
    err = w_hat.to(torch.float64) - w.to(torch.float64)
    w64 = w.to(torch.float64)
    denom = w64.pow(2).mean().sqrt()
    if float(denom) == 0.0:
        return 0.0
    return float(err.pow(2).mean().sqrt() / denom)


class DenseQuantDecision(NamedTuple):
    action: str  # "fp8" | "fp8_head" | "keep"
    reason: str


def dense_quant_policy(
    name: str, shape: torch.Size, dtype: torch.dtype
) -> DenseQuantDecision:
    """Decide per checkpoint tensor: online-FP8, FP8 head, or keep BF16.

    This is the shape-rule half of WP8: it enumerates the 6.85 GiB dense
    set by NAME PATTERN (verified against the real Qwen3.8-Flash-Next
    checkpoint names) and refuses quantisation for anything that is not a
    2-D matrix or falls under a keep rule. The launcher (WP10) and the
    loader plan (WP7) call this; nothing here depends on a device.
    """
    if _HEAD_PATTERN.search(name):
        return DenseQuantDecision("fp8_head", "lm_head: FP8 head (R10 lever)")
    if len(shape) != 2:
        return DenseQuantDecision("keep", f"not a 2-D matrix (shape {tuple(shape)})")
    if dtype not in (torch.bfloat16, torch.float32):
        return DenseQuantDecision("keep", f"dtype {dtype} is not BF16/FP32")
    for pat in _KEEP_PATTERNS:
        if re.search(pat, name):
            return DenseQuantDecision("keep", f"keep-rule {pat!r}")
    mib = shape[0] * shape[1] * 2 / 2**20
    if mib < TinyTableFloorMiB:
        return DenseQuantDecision(
            "keep", f"tiny table ({mib:.2f} MiB < {TinyTableFloorMiB} MiB), no win"
        )
    for pat in _DENSE_FP8_PATTERNS:
        if re.search(pat, name):
            return DenseQuantDecision("fp8", f"dense set {pat!r}")
    # Unknown 2-D BF16 matrix: keep, do not guess (a wrong quantisation is
    # a quality regression; a missed one only costs bandwidth).
    return DenseQuantDecision("keep", "2-D but not in the enumerated dense set")



# ===========================================================================
# WIRING (formhp-fp8-1026): the spec above, applied at load on the Form B host
# ===========================================================================
# The quantiser runs IN THE WEIGHT LOADER, per incoming checkpoint tensor (per shard of a merged module), on the
# tensor's own device (the safetensors stream: CPU). The module's parameters are born FP8 [out, in] + fp32 [out, 1]
# (``layers/quantization/formhp_dense_fp8.FormhpDenseFp8LinearMethod``, a ``W8A8Fp8LinearMethod`` in its serialized
# mode -- per-channel weight scale, dynamic per-token activation, cutlass ``fp8_scaled_mm`` on sm_120): no BF16 copy
# of the dense set ever lands on the card. That is load-bearing, not a nicety: Form B loads into the weight-chunk tag
# pools, and a tag pool never hands a freed block back (formhp-w WP11d: 5.6 GiB stuck per 3080). Quantising a BF16
# parameter after the load (``Fp8LinearMethod``'s online mode) would free the BF16 bytes INTO those pools and the
# host would gain nothing.

#: Rows per quantiser step: bounds the fp32 temporaries (lm_head is 248320 x 2560) without changing a single code
#: or scale (the scheme is per row).
QUANT_CHUNK_ROWS = 8192


def quantize_rows_chunked(
    w: torch.Tensor, chunk_rows: int = QUANT_CHUNK_ROWS
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_dense_e4m3_per_channel`` in row blocks: identical codes and scales (each row is quantised alone),
    fp32 temporaries of at most ``chunk_rows`` rows. Returns (codes [out, in] e4m3, scales [out] fp32)."""
    if w.ndim != 2:
        raise ValueError(f"dense FP8 needs a 2-D [out, in] tensor, got {tuple(w.shape)}")
    if w.shape[0] <= chunk_rows:
        return quantize_dense_e4m3_per_channel(w)
    codes = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
    scales = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for r0 in range(0, w.shape[0], chunk_rows):
        c, sc = quantize_dense_e4m3_per_channel(w[r0 : r0 + chunk_rows])
        codes[r0 : r0 + chunk_rows].copy_(c)
        scales[r0 : r0 + chunk_rows].copy_(sc)
    return codes, scales


# Module prefix -> the checkpoint tensor name the policy above was written (and verified) against. The model merges
# q/k/v (qkv_proj), gate/up (gate_up_proj), in_proj_qkv/z (in_proj_qkvz), in_proj_b/a (in_proj_ba), and Qwen4-Exp
# drops ``.self_attn`` from the attention module path (load_weights renames ``.self_attn`` away). The merged module is
# judged by its FIRST constituent with the merged module's full shape -- every constituent of each merge shares the
# constituent's verdict (pinned against the real checkpoint by test).
_MODULE_TO_TENSOR = (
    (re.compile(r"(^|\.)layers\.(\d+)\.(?:self_attn\.)?qkv_proj$"), r"\1layers.\2.self_attn.q_proj"),
    (re.compile(r"(^|\.)layers\.(\d+)\.(?:self_attn\.)?([qkvo])_proj$"), r"\1layers.\2.self_attn.\3_proj"),
    (re.compile(r"(^|\.)layers\.(\d+)\.(?:self_attn\.)?indexer\.index_qk_proj$"),
     r"\1layers.\2.self_attn.indexer.index_qk_proj"),
    (re.compile(r"\.in_proj_qkvz$"), ".in_proj_qkv"),
    (re.compile(r"\.in_proj_ba$"), ".in_proj_a"),
    (re.compile(r"\.gate_up_proj$"), ".gate_proj"),
)
#: Never quantised by this path whatever their shape: the drafter (MTP, its own post) and the vision tower (its own post,
#: on the host since formhp-vision-1026, BF16 as the checkpoint ships it).
_FOREIGN_MODULE = re.compile(r"(^|\.)(mtp|visual|vision_tower|vision_model)(\.|$)")


def module_tensor_name(prefix: str) -> Optional[str]:
    """Checkpoint-style ``<...>.weight`` name of the module at ``prefix`` (None for the drafter / vision tower)."""
    if not prefix or _FOREIGN_MODULE.search(prefix):
        return None
    name = prefix
    for pat, rep in _MODULE_TO_TENSOR:
        new = pat.sub(rep, name)
        if new != name:
            name = new
            break
    return name + ".weight"


def module_quant_action(prefix: str, shape: Sequence[int], dtype: torch.dtype) -> DenseQuantDecision:
    """``dense_quant_policy`` for a MODULE (its prefix and full logical [out, in] shape)."""
    name = module_tensor_name(prefix)
    if name is None:
        return DenseQuantDecision("keep", "drafter / vision module (not the host dense set)")
    return dense_quant_policy(name, torch.Size([int(x) for x in shape]), dtype)


# --------------------------------------------------------------------------- plan side: the measured FP8 set
_ST_DTYPES = {
    "BF16": (2, torch.bfloat16), "F16": (2, torch.float16), "F32": (4, torch.float32),
    "F8_E4M3": (1, torch.float8_e4m3fn), "U8": (1, torch.uint8), "I8": (1, torch.int8),
    "I32": (4, torch.int32), "I64": (8, torch.int64), "F64": (8, torch.float64),
}


def host_dense_tensor(name: str) -> bool:
    """A tensor of the host's dense set + vocabulary (what formhp_plan's ``dense_gib`` + ``embed_head_gib`` price):
    not a routed expert, not the drafter, not the vision tower, not the PLE n-gram table (host RAM)."""
    return not (
        ".experts." in name
        or name.startswith("mtp.") or ".mtp." in name
        or "visual." in name
        or ".ple_embedding." in name
    )


@dataclass
class DenseFp8Census:
    """What the online quantiser does to a checkpoint's host dense set, in bytes (from the tensor headers)."""

    dense_bf16_bytes: int = 0      # the FP8 set as the checkpoint stores it
    dense_fp8_bytes: int = 0       # ... as the host holds it: e4m3 codes + one fp32 scale per row
    dense_kept_bytes: int = 0      # dense tensors the policy keeps (routers, norms, tiny tables, PLE projections)
    head_bf16_bytes: int = 0
    head_fp8_bytes: int = 0
    tensors_fp8: int = 0
    #: formhp-sharedhc-1030: the shared-expert + HC-mixer part of the FP8 set above (INCLUDED in dense_bf16_bytes /
    #: dense_fp8_bytes): what FLLIPER_FORMHP_SHARED_HC_QUANT=bf16 keeps BF16
    shared_hc_bf16_bytes: int = 0
    shared_hc_fp8_bytes: int = 0
    tensors_shared_hc: int = 0

    @property
    def dense_savings_bytes(self) -> int:
        return self.dense_bf16_bytes - self.dense_fp8_bytes

    @property
    def head_savings_bytes(self) -> int:
        return self.head_bf16_bytes - self.head_fp8_bytes

    @property
    def shared_hc_savings_bytes(self) -> int:
        """The part of ``dense_savings_bytes`` the shared experts + HC mixers contribute (0 when the checkpoint has none)."""
        return self.shared_hc_bf16_bytes - self.shared_hc_fp8_bytes


def dense_fp8_census(tensors: Iterable[Tuple[str, Sequence[int], str]]) -> DenseFp8Census:
    """(name, shape, safetensors dtype) -> census. Embed tokens is neither dense nor head (kept BF16, own post)."""
    out = DenseFp8Census()
    for name, shape, st_dtype in tensors:
        if not host_dense_tensor(name) or "embed_tokens" in name:
            continue
        esize, dtype = _ST_DTYPES.get(str(st_dtype), (1, torch.uint8))
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * esize
        d = dense_quant_policy(name, torch.Size([int(x) for x in shape]), dtype)
        fp8 = numel + (int(shape[0]) * 4 if len(shape) == 2 else 0)
        if d.action == "fp8_head":
            out.head_bf16_bytes += nbytes
            out.head_fp8_bytes += fp8
        elif d.action == "fp8":
            out.dense_bf16_bytes += nbytes
            out.dense_fp8_bytes += fp8
            out.tensors_fp8 += 1
            if shared_hc_member(name):
                out.shared_hc_bf16_bytes += nbytes
                out.shared_hc_fp8_bytes += fp8
                out.tensors_shared_hc += 1
        else:
            out.dense_kept_bytes += nbytes
    return out


def dense_fp8_census_from_dir(model_dir: str) -> DenseFp8Census:
    """The census from the checkpoint's safetensors headers (headers only, no tensor bytes read)."""
    import json

    from flliper.srt.formhp_loader_plan import _safetensors_header

    with open(os.path.join(model_dir, "model.safetensors.index.json")) as handle:
        shards = sorted(set(json.load(handle)["weight_map"].values()))

    def _rows():
        for shard in shards:
            for name, meta in _safetensors_header(os.path.join(model_dir, shard)).items():
                if name != "__metadata__":
                    yield name, meta["shape"], meta["dtype"]

    out = dense_fp8_census(_rows())
    # desk/formhp-wna8-1031: the zero padding of the 4/8-bit linears the Marlin fit takes at a padded form is held on the card
    # beyond the checkpoint bytes -- booked with the dense set (0 for Minachist's 10240 x 320 mixers: no padding needed)
    import logging

    logger = logging.getLogger(__name__)
    try:
        from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_marlin_fit as _mfit

        pad, _fitted, padded = _mfit.pad_bytes_from_checkpoint(model_dir, skip=lambda n: not host_dense_tensor(n))
        if pad:
            logger.info("WNA16-MARLIN-FIT padding booked: %d B over %d padded layer(s) (dense set, %s)", pad, padded, model_dir)
            out.dense_kept_bytes += int(pad)
    except Exception as exc:  # noqa: BLE001 -- the census stays the checkpoint's; named
        logger.warning("WNA16-MARLIN-FIT padding not booked (%s: %s)", type(exc).__name__, exc)
    return out


# --------------------------------------------------------------------------- load side: the arming and the seam
#: The online dense / head precisions (formhp-int8g32-1030): ``fp8`` = per-channel E4M3, FP8 method (the pre-1030 default,
#: a measurement switch since formhp-densebf16-1030), ``int8g32`` = INT8 with one bf16 scale per 32 weights served W8A16 by
#: GPTQ-Marlin (a MEASUREMENT switch),
#: ``bf16`` = kept as shipped (the DEFAULT since formhp-densebf16-1030: quantising costs accuracy -- nothing
#: armed, the checkpoint's BF16 dense set and lm_head load unchanged).
ONLINE_MODES = ("fp8", "int8g32")
PRECISION_VALUES = ("fp8", "bf16", "int8g32")


def _mode(value) -> Optional[str]:
    """bool True -> "fp8" (the pre-int8g32 callers), False / None / "bf16" -> None, "fp8" / "int8g32" as is."""
    if value is True:
        return "fp8"
    if value in (False, None, "", "bf16"):
        return None
    v = str(value)
    if v not in ONLINE_MODES:
        raise ValueError(f"online dense precision {value!r} is not one of {PRECISION_VALUES}")
    return v


@dataclass
class DenseFp8Arm:
    """Armed only while the Form B HOST builds its TARGET model (``formhp_construct.dense_fp8_load_scope``).
    ``dense`` / ``head`` stay the "quantise this part" booleans; ``dense_mode`` / ``head_mode`` say HOW
    (``fp8`` | ``int8g32``, None = BF16)."""

    dense: bool
    head: bool
    decisions: Counter = field(default_factory=Counter)   # "fp8" / "fp8_head" / "keep" / "skip:<method>" / "int8g32..."
    fp8_modules: list = field(default_factory=list)       # prefixes that got an online method (FP8 or int8g32)
    dense_mode: Optional[str] = None
    head_mode: Optional[str] = None
    #: formhp-sharedhc-1030: FLLIPER_FORMHP_SHARED_HC_QUANT as armed (``bf16`` = shared experts + HC mixers keep BF16)
    shared_hc: str = SHARED_HC_DEFAULT
    shared_hc_kept: list = field(default_factory=list)    # prefixes the switch kept BF16


_ARM: Optional[DenseFp8Arm] = None


def arm(dense, head, shared_hc: Optional[str] = None) -> DenseFp8Arm:
    """``dense`` / ``head``: a bool (True = FP8, the original contract) or a precision word (``fp8`` | ``int8g32`` |
    ``bf16``). ``shared_hc``: ``bf16`` | ``follow``; None = FLLIPER_FORMHP_SHARED_HC_QUANT (default ``bf16``,
    formhp-sharedhc-1030)."""
    global _ARM
    dm, hm = _mode(dense), _mode(head)
    _ARM = DenseFp8Arm(dm is not None, hm is not None, dense_mode=dm, head_mode=hm, shared_hc=shared_hc_switch(shared_hc))
    return _ARM


def disarm() -> Optional[DenseFp8Arm]:
    global _ARM
    got, _ARM = _ARM, None
    return got


def armed() -> Optional[DenseFp8Arm]:
    return _ARM


_UNQUANTIZED = ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod")


def _logical_shape(layer) -> Tuple[int, int]:
    if hasattr(layer, "output_size") and hasattr(layer, "input_size"):
        return int(layer.output_size), int(layer.input_size)
    # ParallelLMHead (VocabParallelEmbedding): rows = vocab, cols = hidden.
    return int(getattr(layer, "org_vocab_size", 0) or 0), int(getattr(layer, "embedding_dim", 0) or 0)


def online_fp8_method(layer, prefix: str, current):
    """Construction seam (``LinearBase.__init__`` / ``VocabParallelEmbedding.__init__`` for a ``ParallelLMHead``): the
    online-FP8 method for a host dense module / the head that would otherwise load unquantised, else ``current``.
    Identity while not armed (every boot that is not a Form B host building its target model), and for any module a
    checkpoint quant method already claims (``current`` not an unquantised method)."""
    a = _ARM
    if a is None:
        return current
    if type(current).__name__ not in _UNQUANTIZED:
        a.decisions[f"skip:{type(current).__name__}"] += 1
        return current
    dtype = getattr(layer, "params_dtype", None) or torch.get_default_dtype()
    d = module_quant_action(prefix, _logical_shape(layer), dtype)
    a.decisions[d.action] += 1
    if not ((d.action == "fp8" and a.dense) or (d.action == "fp8_head" and a.head)):
        return current
    if d.action == "fp8" and a.shared_hc == "bf16":
        fam = shared_hc_member(module_tensor_name(prefix) or "")
        if fam is not None:
            # formhp-sharedhc-1030: shared expert / HC mixer -> BF16 whatever the dense switch says
            a.decisions[f"keep_{fam}_bf16"] += 1
            a.shared_hc_kept.append(prefix)
            return current
    mode = (a.dense_mode if d.action == "fp8" else a.head_mode) or "fp8"
    if mode == "int8g32":
        from flliper.srt.layers.quantization.formhp_dense_int8g32 import FormhpDenseInt8G32LinearMethod, marlin_shape_ok

        out_f, in_f = _logical_shape(layer)
        # the head's parameter holds the PADDED vocab rows (zero rows past the checkpoint's); that is the GEMM's N
        out_f = int(getattr(layer, "num_embeddings_padded", 0) or out_f) if d.action == "fp8_head" else out_f
        why = marlin_shape_ok(out_f, in_f)
        if why is not None:
            # never seen on the NF dense set (every module fits the kernel); named, and the module keeps BF16
            a.decisions["int8g32_shape_keep"] += 1
            return current
        a.decisions["int8g32" if d.action == "fp8" else "int8g32_head"] += 1
        a.fp8_modules.append(prefix)
        return FormhpDenseInt8G32LinearMethod()
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod

    a.fp8_modules.append(prefix)
    return FormhpDenseFp8LinearMethod()
