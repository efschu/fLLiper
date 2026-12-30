# SPDX-License-Identifier: Apache-2.0
"""Form B drafter quantisation (formhp-draftq-1030): ``FLLIPER_FORMHP_DRAFT_QUANT``, FOR MEASUREMENT.

The DFlash2 drafter
(incoai/Qwen3.8-Flash-Next-DFlash2, 0.6 B, shipped BF16) runs on the Form B host. This switch quantises ALL of its
linear layers (``LinearBase``: qkv/o, gate_up/down, the two conv ``kernel_projection`` per layer, ``fc``) online at load
from the BF16 checkpoint, so the window can measure draft time, accept length and VRAM per mode. The default stays
``bf16`` -- nothing is armed, every module keeps ``UnquantizedLinearMethod``, the boot is byte-identical.

Not quantised, whatever the mode: the drafter has no embedding / lm_head of its own (DFlash uses the TARGET's, so
``FLLIPER_PDFLIP_DRAFT_SHARE_EMBED`` / ``FLLIPER_FORMHP_HEAD_QUANT`` stay the only knobs for those); the selector's two
[vocab, 256] codebooks (``VocabParallelEmbedding``, row lookups) and ``hidden_projection`` (a bare ``nn.Linear``, 1.25 MiB);
norms and the conv ``base_kernel``. The draft block stays 8 tokens.

Modes (the kernel is in each case a FINISHED one already in the tree -- nothing new is compiled):

=================  =======================================  ==================================================
mode               numerics                                 kernel
=================  =======================================  ==================================================
``bf16``           as shipped (default)                     cuBLAS (``UnquantizedLinearMethod``)
``fp8_w8a8``       e4m3 weight per out-channel (fp32 scale)  cutlass ``fp8_scaled_mm`` (sgl-kernel, sm_89+/sm_120)
                   x e4m3 activation per token (dynamic)     -- ``W8A8Fp8LinearMethod``, the dense set's W8A8 lane
``fp8_w8a16``      e4m3 weight per out-channel (bf16 scale)  Marlin FP8 (``gptq_marlin_gemm`` kFE4M3fn,
                   x bf16 activation                         channelwise; ``prepare_fp8_layer_for_marlin``)
``int8_w8a16``     int8 weight per out-channel (bf16 scale,  GPTQ-Marlin 8 bit (``gptq_marlin_gemm`` uint8b128,
                   symmetric) x bf16 activation              channelwise; ``gptq_marlin_repack`` num_bits=8)
``int8_w8a8``      int8 weight per out-channel (fp32 scale)  sgl-kernel ``int8_scaled_mm`` (``W8A8Int8LinearMethod``)
                   x int8 activation per token (dynamic)
``int8g32_w8a16``  int8 weight, one fp16 scale per 32 of a   ``jit_kernel/q8g32_rows`` (pd-v100 1223, from Basalt / NInfer:
                   row (Q8_0) x bf16 activation              the drafter's shapes, few rows, no repack)
=================  =======================================  ==================================================

Where the BF16 becomes 8 bit: in the weight loader, per incoming checkpoint tensor (per shard of a merged module), on
the tensor's own device (the safetensors stream: CPU) -- the dense set's construction (``formhp_dense_fp8``): no BF16
copy of a quantised linear is ever allocated on the card. The Marlin modes repack after the load (same byte count).

``int8g32_w8a16`` keeps the K and V rows of every ``qkv_proj`` in BF16 beside the 8-bit q/k/v (on the host until the fused helper stacks them, 50 MiB as in ``bf16``): the context K/V stay fused and are
what the unquantised drafter writes; the 8-bit weights serve the draft block (the drafter's own weights may be 8 bit, the target's never).

Side effect named here, not hidden (the four modes of October): a quantised ``qkv_proj`` disables the DFlash fused context-KV materialisation
(``dflash_utils.can_dflash_use_fused_qkv_proj`` needs ``UnquantizedLinearMethod``); the context K/V then come from the
full ``qkv_proj`` forward with Q discarded (``DFlashAttention.kv_proj_only``'s quantised fallback). The boot line says
``fused_kv=off`` so the draft-ms comparison carries it.

This module is torch-only and device-free (the KLD script and the tests import it on CPU): the per-mode quantisers, a
numerics EMULATION of every mode (dequantised weight + fake-quantised activation, for the offline KLD), the arm / seam
(``LinearBase.__init__`` calls ``draft_quant_method``), the census and the boot line.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch

__all__ = [
    "MODES",
    "DEFAULT_MODE",
    "KERNELS",
    "ENV",
    "parse_mode",
    "current_mode",
    "quantize_fp8_rows",
    "quantize_int8_rows",
    "dequantize_rows",
    "fake_quant_act",
    "emulate_weight",
    "weight_bytes",
    "DraftQuantArm",
    "arm",
    "disarm",
    "armed",
    "set_effective",
    "effective_mode",
    "draft_quant_method",
    "draft_quant_census",
    "boot_line",
]

ENV = "FLLIPER_FORMHP_DRAFT_QUANT"
DEFAULT_MODE = "bf16"
MODES = ("bf16", "fp8_w8a8", "fp8_w8a16", "int8_w8a16", "int8_w8a8", "int8g32_w8a16")

#: Boot-line label of the kernel each mode runs (FORMHP-DRAFT-QUANT kernel=...).
KERNELS: Dict[str, str] = {
    "bf16": "cublas-bf16",
    "fp8_w8a8": "cutlass-fp8_scaled_mm(per-token-e4m3-act,per-channel-e4m3-w)",
    "fp8_w8a16": "marlin-fp8(gptq_marlin_gemm-kFE4M3fn,channelwise,bf16-act)",
    "int8_w8a16": "gptq_marlin-8bit(gptq_marlin_gemm-uint8b128,channelwise,bf16-act)",
    "int8_w8a8": "sgl-int8_scaled_mm(per-token-int8-act,per-channel-int8-w)",
    "int8g32_w8a16": "q8g32_rows(int8-w,one-fp16-scale-per-32,bf16-act;basalt/ninfer)",
}

E4M3_MAX = 448.0
INT8_MAX = 127.0
_ZERO_ROW_SCALE = 2.0**-30
#: rows per quantiser step (bounds fp32 temporaries; per-row scheme, so codes and scales do not depend on it)
CHUNK_ROWS = 8192
#: Marlin tile rule (``marlin_utils.GPTQ_MARLIN_MIN_THREAD_N/K``): a shard outside it stays BF16 (decision keep:shape).
MARLIN_MIN_N, MARLIN_MIN_K = 64, 128
#: ``int8_scaled_mm`` alignment (``w8a8_int8.INT8_SCALED_MM_ALIGN_N/K``).
INT8MM_ALIGN_N, INT8MM_ALIGN_K = 8, 16


def parse_mode(raw: Optional[str]) -> str:
    """Normalise a switch value; an unknown value is a named error (fail fast at arm time, never a silent BF16)."""
    v = (raw if raw is not None else "").strip().lower() or DEFAULT_MODE
    aliases = {"none": "bf16", "off": "bf16", "0": "bf16", "unquant": "bf16"}
    v = aliases.get(v, v)
    if v not in MODES:
        raise ValueError(f"{ENV}={raw!r}: unknown mode; one of {', '.join(MODES)}")
    return v


def current_mode() -> str:
    try:
        from flliper.srt.environ import envs

        return parse_mode(str(envs.FLLIPER_FORMHP_DRAFT_QUANT.get()))
    except AttributeError:  # an environ without the field (tests with a stub)
        return parse_mode(os.environ.get(ENV))


# ----------------------------------------------------------------------------------------------------- quantisers
def _row_amax(w: torch.Tensor) -> torch.Tensor:
    return w.to(torch.float32).abs().amax(dim=1)


def _chunked(w: torch.Tensor, one, code_dtype: torch.dtype, chunk_rows: int = CHUNK_ROWS):
    if w.ndim != 2:
        raise ValueError(f"draft quantisation needs a 2-D [out, in] weight, got {tuple(w.shape)}")
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"draft quantisation input must be bf16/fp16/fp32, got {w.dtype}")
    if w.shape[0] <= chunk_rows:
        return one(w)
    codes = torch.empty(w.shape, dtype=code_dtype, device=w.device)
    scales = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for r0 in range(0, w.shape[0], chunk_rows):
        c, s = one(w[r0 : r0 + chunk_rows])
        codes[r0 : r0 + chunk_rows].copy_(c)
        scales[r0 : r0 + chunk_rows].copy_(s)
    return codes, scales


def _scale_in(scale: torch.Tensor, scale_dtype: Optional[torch.dtype]) -> torch.Tensor:
    """The scale the KERNEL multiplies by, as fp32: a Marlin kernel takes the scale in the activation dtype (bf16), so
    the codes are formed against the bf16-rounded scale (no extra systematic per-row error from rounding it later)."""
    if scale_dtype is None or scale_dtype == torch.float32:
        return scale
    return scale.to(scale_dtype).to(torch.float32).clamp_min(_ZERO_ROW_SCALE)


def quantize_fp8_rows(w: torch.Tensor, scale_dtype: Optional[torch.dtype] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(e4m3 codes [out, in], fp32 scales [out]): scale = row amax / 448, RN-even cast (the dense set's scheme,
    ``formhp_dense_quant.quantize_dense_e4m3_per_channel``). ``scale_dtype=bf16``: codes against the bf16 scale."""

    def one(x):
        s = _scale_in((_row_amax(x) / E4M3_MAX).clamp_min(_ZERO_ROW_SCALE), scale_dtype)
        q = (x.to(torch.float32) / s.unsqueeze(1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return q, s

    return _chunked(w, one, torch.float8_e4m3fn)


def quantize_int8_rows(w: torch.Tensor, scale_dtype: Optional[torch.dtype] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(int8 codes [out, in] in [-127, 127], fp32 scales [out]): symmetric, scale = row amax / 127, round-half-even.
    ``scale_dtype=bf16``: codes against the bf16 scale (clamped to +-127: a bf16 scale rounded down by <= 2**-9 moves
    the extreme code by < 0.5, so the clamp never costs more than the rounding itself)."""

    def one(x):
        s = _scale_in((_row_amax(x) / INT8_MAX).clamp_min(_ZERO_ROW_SCALE), scale_dtype)
        q = torch.round(x.to(torch.float32) / s.unsqueeze(1)).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
        return q, s

    return _chunked(w, one, torch.int8)


def dequantize_rows(codes: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (codes.to(torch.float32) * scales.reshape(-1, 1).to(torch.float32)).to(out_dtype)


def _weight_scale_dtype(mode: str) -> Optional[torch.dtype]:
    return torch.bfloat16 if mode in ("fp8_w8a16", "int8_w8a16") else None


def quantize_for_mode(w: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """The loader's quantiser of ``mode`` (codes, fp32 scales; int8g32: fp16 scales [out, in / 32])."""
    if mode == "int8g32_w8a16":
        from flliper.jit_kernel.q8g32_rows import quantize

        return quantize(w)
    if mode.startswith("fp8_"):
        return quantize_fp8_rows(w, _weight_scale_dtype(mode))
    if mode.startswith("int8_"):
        return quantize_int8_rows(w, _weight_scale_dtype(mode))
    raise ValueError(f"no quantiser for mode {mode!r}")


def emulate_weight(w: torch.Tensor, mode: str, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """The weight the kernel of ``mode`` effectively multiplies by (dequantised codes x scale), for the offline KLD."""
    if mode == "bf16":
        return w.to(out_dtype)
    codes, scales = quantize_for_mode(w, mode)
    if mode == "int8g32_w8a16":
        from flliper.jit_kernel.q8g32_rows import dequantize

        return dequantize(codes, scales).to(torch.float32)        # the kernel takes code and scale exactly, never their BF16 product
    return dequantize_rows(codes, scales, out_dtype)


def fake_quant_act(x: torch.Tensor, mode: str) -> torch.Tensor:
    """The activation the kernel of ``mode`` sees, dequantised (identity for the W8A16 modes and bf16): per-token
    dynamic e4m3 (``flliper_per_token_quant_fp8``: scale = row amax / 448) or int8 (``per_token_quant_int8``: scale =
    row amax / 127)."""
    if mode not in ("fp8_w8a8", "int8_w8a8"):
        return x
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).to(torch.float32)
    amax = x2.abs().amax(dim=1, keepdim=True).clamp_min(1e-10)
    if mode == "fp8_w8a8":
        s = amax / E4M3_MAX
        q = (x2 / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    else:
        s = amax / INT8_MAX
        q = torch.round(x2 / s).clamp(-INT8_MAX, INT8_MAX)
    return (q * s).to(x.dtype).reshape(shape)


def weight_bytes(out_features: int, in_features: int, mode: str) -> int:
    """Bytes a linear of [out, in] holds on the card in ``mode`` (codes + one scale per row; Marlin: the same N*K
    bytes repacked + bf16 scales + its lock workspace is per layer and not counted here)."""
    n, k = int(out_features), int(in_features)
    if mode == "bf16":
        return 2 * n * k
    if mode == "int8g32_w8a16":
        return n * k + 2 * n * (k // 32)
    if mode in ("fp8_w8a16", "int8_w8a16"):
        return n * k + 2 * n
    return n * k + 4 * n


# ----------------------------------------------------------------------------------------------------- arm + seam
@dataclass
class DraftQuantArm:
    """Armed only while the Form B host builds its DFlash2 DRAFT model (``formhp_construct.draft_quant_load_scope``)."""

    mode: str
    decisions: Counter = field(default_factory=Counter)  # "<mode>" / "keep:shape" / "skip:<method>"
    modules: list = field(default_factory=list)          # prefixes that took the quantised method


_ARM: Optional[DraftQuantArm] = None
#: The mode the host's drafter really loaded with (set once by ``draft_quant_load_scope``; FORMHP-DSTEP tags its line
#: ``dq=<mode>`` when it is not bf16).
_EFFECTIVE = DEFAULT_MODE


def set_effective(mode: str) -> None:
    global _EFFECTIVE
    _EFFECTIVE = parse_mode(mode)


def effective_mode() -> str:
    return _EFFECTIVE


def arm(mode: str) -> DraftQuantArm:
    global _ARM
    _ARM = DraftQuantArm(parse_mode(mode))
    return _ARM


def disarm() -> Optional[DraftQuantArm]:
    global _ARM
    got, _ARM = _ARM, None
    return got


def armed() -> Optional[DraftQuantArm]:
    return _ARM


_UNQUANTIZED = ("UnquantizedLinearMethod",)

#: pd-v100 1223, ``int8g32_w8a16``: matrices that stay BF16, by the end of their name. The projection that makes the convolution's coefficients in front of the attention (5 x [640, 2560], 16 MiB) carries most of
#: what 8 bit changes in this drafter: against the exact computation (fp32) today's BF16 draft stands at KLD 0.0042 with 79.5 % of its path's tokens the same, all in 8 bit at 0.0180 / 71.9 %, this one left in BF16 at
#: 0.0085 / 79.2 % (devtools/formhp_draft_quant_kld.py's 448 positions, proxy features, 23.12.).
KEEP_BF16 = ("attention_conv.kernel_projection",)


def shape_ok(mode: str, n: int, k: int) -> bool:
    """Whether the per-rank shard [n, k] fits the kernel of ``mode`` (otherwise the module stays BF16, counted)."""
    if mode in ("fp8_w8a16", "int8_w8a16"):
        return n % MARLIN_MIN_N == 0 and k % MARLIN_MIN_K == 0
    if mode == "int8g32_w8a16":
        return n % 16 == 0 and k % 256 == 0           # jit_kernel.q8g32_rows.unfit
    if mode == "int8_w8a8":
        return n % INT8MM_ALIGN_N == 0 and k % INT8MM_ALIGN_K == 0
    if mode == "fp8_w8a8":
        return n % 16 == 0 and k % 16 == 0  # cutlass fp8_scaled_mm: 16-element alignment of both operands
    return True


def method_for(mode: str):
    """A fresh linear method instance of ``mode`` (CUDA kernels are imported lazily, at apply / process time)."""
    from flliper.srt.layers.quantization import formhp_draft_quant_methods as m

    return {
        "fp8_w8a8": m.FormhpDraftFp8W8A8Method,
        "fp8_w8a16": m.FormhpDraftFp8MarlinMethod,
        "int8_w8a16": m.FormhpDraftInt8MarlinMethod,
        "int8_w8a8": m.FormhpDraftInt8W8A8Method,
        "int8g32_w8a16": m.FormhpDraftInt8G32Method,
    }[mode]()


def draft_quant_method(layer, prefix: str, current, partition: Optional[Tuple[int, int]] = None):
    """Construction seam (``LinearBase.__init__``): the quantised method of the armed mode for a drafter linear that
    would otherwise load unquantised, else ``current``. Identity while not armed (every boot without the switch, every
    target model). ``partition`` = this rank's (out, in) shard; default the logical shape (the draft is tp_size 1 on
    the Form B solo host)."""
    a = _ARM
    if a is None or a.mode == "bf16":
        return current
    if type(current).__name__ not in _UNQUANTIZED:
        a.decisions[f"skip:{type(current).__name__}"] += 1
        return current
    if partition is None:
        # The Form B solo host builds the draft under a tp_size-1 override (model_runner, draft-solo placement), so the
        # logical shape IS the shard. Built under a wider TP the shard is not known here yet: stay BF16, counted.
        try:
            from flliper.srt.runtime_context import get_parallel

            tp = int(get_parallel().tp_size or 1)
        except Exception:  # noqa: BLE001 -- no parallel context (unit tests): a single rank
            tp = 1
        if tp > 1:
            a.decisions["keep:tp"] += 1
            return current
        partition = (int(getattr(layer, "output_size", 0) or 0), int(getattr(layer, "input_size", 0) or 0))
    n, k = int(partition[0]), int(partition[1])
    if a.mode == "int8g32_w8a16" and str(prefix).endswith(KEEP_BF16):
        a.decisions["keep:sensitive"] += 1
        return current
    if n <= 0 or k <= 0 or not shape_ok(a.mode, n, k):
        a.decisions["keep:shape"] += 1
        return current
    a.decisions[a.mode] += 1
    a.modules.append(prefix)
    return method_for(a.mode)


# ----------------------------------------------------------------------------------------------------- census + line
def draft_quant_census(model) -> Dict[str, float]:
    """What the loader did to the drafter (after ``process_weights_after_loading``), in MiB of parameters ON the model:
    the quantised linears (codes + scales + Marlin workspace), the BF16 those linears would take, the rest of the
    drafter (codebooks, norms, conv base kernels, hidden_projection, any linear kept BF16), and the totals."""
    mib = 2.0**20
    out = {"modules": 0, "kept_linears": 0, "weights_mib": 0.0, "linear_bf16_mib": 0.0, "rest_mib": 0.0,
           "total_mib": 0.0}
    seen = set()
    for _name, mod in model.named_modules():
        mode = getattr(mod, "_formhp_draft_quant", None)
        if mode is None:
            continue
        out["modules"] += 1
        n = int(getattr(mod, "output_size_per_partition", 0) or getattr(mod, "output_size", 0) or 0)
        k = int(getattr(mod, "input_size_per_partition", 0) or getattr(mod, "input_size", 0) or 0)
        out["linear_bf16_mib"] += 2 * n * k / mib
        for t in list(mod.parameters(recurse=False)) + [getattr(mod, "workspace", None)]:
            if isinstance(t, torch.Tensor) and id(t) not in seen:
                seen.add(id(t))
                out["weights_mib"] += t.numel() * t.element_size() / mib
    for _name, p in model.named_parameters():
        if id(p) not in seen:
            seen.add(id(p))
            out["rest_mib"] += p.numel() * p.element_size() / mib
    from flliper.srt.layers.linear import LinearBase

    for _name, mod in model.named_modules():
        if isinstance(mod, LinearBase) and getattr(mod, "_formhp_draft_quant", None) is None:
            out["kept_linears"] += 1
    out["total_mib"] = out["weights_mib"] + out["rest_mib"]
    return out


def boot_line(mode: str, census: Optional[Dict[str, float]], *, rank="?", fused_kv: Optional[bool] = None,
              decisions: Optional[Dict[str, int]] = None, note: str = "") -> str:
    """The named boot line: ``FORMHP-DRAFT-QUANT mode=... weights_mib=... kernel=...`` (+ the rest of the census)."""
    c = census or {}
    parts = [
        f"FORMHP-DRAFT-QUANT mode={mode}",
        f"weights_mib={float(c.get('weights_mib', 0.0)):.1f}",
        f"kernel={KERNELS.get(mode, '?')}",
        f"rank={rank}",
        f"modules={int(c.get('modules', 0))}",
        f"kept_linears={int(c.get('kept_linears', 0))}",
        f"linear_bf16_mib={float(c.get('linear_bf16_mib', 0.0)):.1f}",
        f"saves_mib={float(c.get('linear_bf16_mib', 0.0)) - float(c.get('weights_mib', 0.0)):.1f}" if mode != "bf16"
        else "saves_mib=0.0",
        f"rest_mib={float(c.get('rest_mib', 0.0)):.1f}",
        f"total_mib={float(c.get('total_mib', 0.0)):.1f}",
    ]
    if fused_kv is not None:
        parts.append(f"fused_kv={'on' if fused_kv else 'off'}")
    if decisions:
        parts.append("decisions=" + ",".join(f"{k}:{v}" for k, v in sorted(decisions.items())))
    if note:
        parts.append(note)
    return " ".join(parts)


def linear_shapes_of_checkpoint(headers: Sequence[Tuple[str, Sequence[int], str]]) -> Dict[str, Tuple[int, int]]:
    """{tensor name: (out, in)} of the drafter's quantisable linears from safetensors headers (plan side / KLD)."""
    keep = ("codebook", "hidden_projection", "norm", "base_kernel")
    out = {}
    for name, shape, _dt in headers:
        if len(shape) == 2 and name.endswith(".weight") and not any(t in name for t in keep):
            out[name] = (int(shape[0]), int(shape[1]))
    return out
