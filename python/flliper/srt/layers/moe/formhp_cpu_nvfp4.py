# SPDX-License-Identifier: Apache-2.0
"""Form-B (WP5): CPU NVFP4 reference and ModelOpt -> kt-kernel loader mapping.

This is the CPU-tier expert arithmetic for Form B: cold experts live in host
RAM in the kt-kernel NVFP4 layout and are computed there (W4A16, AVX2 path),
never leaving to a card. Two things live here:

1. The loader mapping from ModelOpt checkpoint tensor names (``weight``,
   ``weight_scale``, ``weight_scale_2``, ``input_scale`` per projection) to
   the kt-kernel ``NVFP4`` expert layout, with the two-level scale folded
   into one bf16 scale per group of 16 values.
2. A pure-torch CPU reference GEMM over that layout, plus a float64 dequant
   oracle, so any future real kernel (kt-kernel AVX2 build, or our own) can
   be graded against both by cosine similarity.

Layout adopted (NOT invented) from kvcache-ai/ktransformers PR #2176,
"NVFP4 (E2M1 nibble + e4m3 per-16 block scale x per-tensor global, ModelOpt)"
(kt-kernel/python/utils/loader.py ``NVFP4SafeTensorLoader``,
kt-kernel/python/utils/amx.py NVFP4 wiring, kt-kernel/operators/avx2/
mxfp4-moe.hpp group_size==16 fast path; merged 2026-09-01):

* Weights stay ``uint8 [N, K/2]`` exactly as on disk -- "NVFP4 shares
  MXFP4's E2M1 codepoints and low-nibble-first packing, so the weight bytes
  go to the FP4 kernel untouched". Two E2M1 nibbles per byte; the LOW nibble
  of byte ``j`` is element ``2*j``, the HIGH nibble is element ``2*j+1``.
  Three sources agree on low-nibble-first: the PR docstring above;
  ``dequantize_nvfp4`` in
  ``flliper/srt/layers/quantization/compressed_tensors/schemes/
  compressed_tensors_w4a4_nvfp4.py`` (codes[:, 0::2] = packed & 0x0F); and
  Basalt's ``src/kernels/cpu/ggml/ggml_cpu_dots.c`` ("The codes of sub-block
  s are qs[8s..8s+7], low nibbles first").
* The scale is ONE bf16 tensor per weight, shape ``[N, K/16]``:
  ``scale[n, g] = float(e4m3(weight_scale[n, g])) * weight_scale_2``
  (PR #2176 ``_fold_scales_to_bf16``, verbatim formula). bf16 rounding of
  the product is what the kernel's group path already accepts; measured
  against a float64 dequant the folding costs ~1e-6 of cosine only.
* ``input_scale`` is NOT used on the CPU path (W4A16: activations stay
  bf16/fp32, nothing is quantised at runtime). It is read only to validate
  and is then dropped, same as the PR's loader discards it.
* Kernel arithmetic (the reference below mirrors it): fp32 products of the
  fp32 activation with the LUT-decoded fp32 E2M1 code, summed within each
  16-value group in fp32, multiplied by the group scale in fp32, accumulated
  across groups in fp32. No bf16 rounding of intermediates.

Scale-direction note. ModelOpt stores ``weight_scale_2`` as the DEQUANT scale
(multiply), unlike compressed-tensors, whose ``weight_global_scale`` is
stored in the quantise direction (divide). The in-tree comment in
``compressed_tensors_w4a4_nvfp4.dequantize_nvfp4`` documents the CT direction;
ModelOpt's multiply direction is what PR #2176's fold does and what
``ModelOptNvFp4A16LinearMethod.process_weights_after_loading`` feeds to the
Marlin kernel here (``weight_global_scale = weight_scale_2.max()``).
A wrong direction does not crash; it rescales every row by ~scale2**2, which
the bound check in ``load_expert_projection`` catches (max |w| <= 6*448*s2).

E2M1 code points are the standard NVFP4 grid (+-0, 0.5, 1, 1.5, 2, 3, 4, 6),
same table as ``_E2M1_CODE_POINTS`` in the compressed-tensors scheme and
ggml's ``kvalues_fp4``. Basalt's ``nvfp4_scale()`` in ``ggml_cpu_dots.c``
decodes the same e4m3 block-scale bits; its table is halved against a
doubled E2M1 table, so its products match this decode exactly.
"""

from __future__ import annotations

import json
import os
from typing import Dict, NamedTuple, Sequence, Tuple

import torch

__all__ = [
    "NVFP4_GROUP_SIZE",
    "E2M1_CODE_POINTS",
    "E4M3_MAX",
    "ExpertProjKtLayout",
    "fold_nvfp4_scales",
    "unpack_nvfp4_weights",
    "dequant_from_kt_layout",
    "dequant_modelopt_float64",
    "nvfp4_gemm_reference",
    "fuse_gate_up",
    "silu",
    "expert_forward_reference",
    "cosine_similarity_flat",
    "load_expert_projection",
    "checkpoint_weight_map",
    "kt_layout_from_modelopt",
]

#: Elements sharing one E4M3 block scale (NVFP4 format constant; the kt
#: kernel refuses any other group size for the NVFP4 method).
NVFP4_GROUP_SIZE = 16

#: The 16 E2M1 code points indexed by nibble value (bits SEEES -> value).
#: Identical to ``_E2M1_CODE_POINTS`` in compressed_tensors_w4a4_nvfp4.py
#: and to ggml's kvalues_fp4.
E2M1_CODE_POINTS: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

#: Largest finite float8_e4m3fn magnitude (the e4m3fn grid tops out at 448).
E4M3_MAX = 448.0


class ExpertProjKtLayout(NamedTuple):
    """One projection in the kt-kernel NVFP4 expert layout.

    ``packed`` is the untouched disk bytes (uint8 [N, K/2], low nibble =
    even element); ``scale`` is the folded bf16 [N, K//16] per-group scale.
    ``input_scale`` is kept for logging/validation only -- the CPU path is
    W4A16 and ignores it (PR #2176).
    """

    packed: torch.Tensor
    scale: torch.Tensor
    input_scale: float


def _e2m1_lut(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(E2M1_CODE_POINTS, dtype=dtype, device=device)


def unpack_nvfp4_weights(packed: torch.Tensor) -> torch.Tensor:
    """Expand uint8 [N, K/2] nibble packing to E2M1 values [N, K].

    Low nibble first: element ``2*j`` is ``packed[..., j] & 0x0F``, element
    ``2*j+1`` is ``packed[..., j] >> 4``. Same expansion as the in-tree
    ``dequantize_nvfp4`` and the kernel's ``lut_lo``/``lut_hi`` decode.
    """
    if packed.dtype != torch.uint8:
        raise ValueError(
            f"NVFP4 packed weights must be uint8, got {packed.dtype}"
        )
    if packed.ndim != 2:
        raise ValueError(
            f"NVFP4 packed weights must be 2-D [N, K/2], got shape "
            f"{tuple(packed.shape)}"
        )
    n, k_half = packed.shape
    codes = torch.empty(n, k_half * 2, dtype=torch.uint8, device=packed.device)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = (packed >> 4) & 0x0F
    return _e2m1_lut(torch.float32, packed.device)[codes.long()]


def fold_nvfp4_scales(
    weight_scale: torch.Tensor, weight_scale_2: torch.Tensor
) -> torch.Tensor:
    """Fold the two ModelOpt scale levels into one bf16 kt-kernel scale.

    Verbatim PR #2176 ``NVFP4SafeTensorLoader._fold_scales_to_bf16``:
    ``scale[n, g] = float(e4m3(weight_scale[n, g])) * weight_scale_2`` ->
    bf16 contiguous, shape [N, K/16]. bf16 is lossy for e4m3 products (3
    mantissa bits widened into 7 with a per-tensor factor); that is the
    precision the kernel's group path consumes, worth ~1e-6 of cosine.
    """
    if weight_scale.ndim != 2:
        raise ValueError(
            f"weight_scale must be [N, K/{NVFP4_GROUP_SIZE}], got "
            f"{tuple(weight_scale.shape)}"
        )
    s = weight_scale.to(torch.float32) * weight_scale_2.to(torch.float32).reshape(())
    return s.to(torch.bfloat16).contiguous()


def kt_layout_from_modelopt(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    input_scale: torch.Tensor | float | None = None,
    reference_amax: float | None = None,
) -> ExpertProjKtLayout:
    """Map one ModelOpt NVFP4 projection onto the kt-kernel layout.

    Weights pass through untouched (uint8 [N, K/2]); scales are folded to
    bf16 [N, K/16]. Geometry is validated exactly as PR #2176's loader
    implies (uint8 pass-through, one scale per 16 values).

    The one thing geometry CANNOT catch is the scale DIRECTION:
    ``weight_scale_2`` must be the dequant scale (multiply, ModelOpt), not
    the quantise scale (divide, compressed-tensors). An inverted value
    dequantises to magnitudes off by ``1/scale**2`` -- astronomically wrong,
    but invisible from inside this tensor because e2m1<=6 and e4m3<=448 cap
    any product at 2688*scale. So direction is judged against external
    ground truth: pass ``reference_amax`` (e.g. max|w| of the same-shape
    BF16 shared-expert projection in the same checkpoint) and the folded
    layout is refused when the dequantised amax misses it by more than a
    factor of 16 -- two directions differ by ~1e10, so 16x is generous.
    """
    packed = weight.contiguous()
    if packed.dtype != torch.uint8:
        packed = packed.view(torch.uint8)
    n, k_half = packed.shape
    k = k_half * 2
    if k % NVFP4_GROUP_SIZE:
        raise ValueError(
            f"NVFP4 needs K divisible by {NVFP4_GROUP_SIZE}, got K={k}"
        )
    if tuple(weight_scale.shape) != (n, k // NVFP4_GROUP_SIZE):
        raise ValueError(
            f"weight_scale shape {tuple(weight_scale.shape)} does not match "
            f"a [{n}, {k}] weight at group {NVFP4_GROUP_SIZE}: expected "
            f"{(n, k // NVFP4_GROUP_SIZE)}"
        )
    s2 = weight_scale_2.to(torch.float32).reshape(())
    if not torch.isfinite(s2) or float(s2) <= 0.0:
        raise ValueError(f"weight_scale_2 must be a positive finite scalar, got {s2}")
    if float(weight_scale.to(torch.float32).abs().max()) == 0.0:
        raise ValueError("weight_scale is all zero -- folded layout would be dead")
    scale = fold_nvfp4_scales(weight_scale, weight_scale_2)
    if reference_amax is not None:
        values = unpack_nvfp4_weights(packed).view(n, -1, NVFP4_GROUP_SIZE)
        dequant_amax = float(
            (values * scale.to(torch.float32).unsqueeze(-1)).abs().max()
        )
        ratio = dequant_amax / max(float(reference_amax), 1e-30)
        if not (1.0 / 16.0 <= ratio <= 16.0):
            raise ValueError(
                "weight_scale_2 is likely stored in the QUANTISE direction "
                "(divide) while the kt fold multiplies: dequantised amax "
                f"{dequant_amax} misses the reference amax {reference_amax} "
                f"by x{ratio:.3g}. Checkpoint convention: ModelOpt = "
                "dequant scale, compressed-tensors = quantise scale."
            )
    if input_scale is not None:
        in_sc = (
            float(input_scale.reshape(()))
            if isinstance(input_scale, torch.Tensor)
            else float(input_scale)
        )
    else:
        in_sc = float("nan")
    return ExpertProjKtLayout(packed=packed, scale=scale, input_scale=in_sc)


def dequant_from_kt_layout(
    packed: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Materialise a dense [N, K] weight from the kt layout (reference only).

    value = E2M1(nibble) * folded_scale, exact in fp32 given the bf16 scale.
    """
    if tuple(scale.shape) != (packed.shape[0], packed.shape[1] * 2 // NVFP4_GROUP_SIZE):
        raise ValueError(
            f"folded scale shape {tuple(scale.shape)} inconsistent with "
            f"packed {tuple(packed.shape)}"
        )
    values = unpack_nvfp4_weights(packed)
    values = values.view(packed.shape[0], -1, NVFP4_GROUP_SIZE)
    values = values * scale.to(torch.float32).unsqueeze(-1)
    return values.view(packed.shape[0], -1).to(out_dtype)


def dequant_modelopt_float64(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    """Float64 oracle dequant of the RAW ModelOpt tensors.

    This is the ground truth the acceptance gate grades against: E2M1 code
    value times the e4m3 block scale (exact in fp32, widened) times the
    fp32 per-tensor scale, all carried in float64 so the matmul itself adds
    no error. The only thing it shares with the kt layout is the byte
    decoding; the scale folding (bf16 rounding) is what it measures.
    """
    packed = weight if weight.dtype == torch.uint8 else weight.view(torch.uint8)
    values = unpack_nvfp4_weights(packed).to(torch.float64)
    block = weight_scale.to(torch.float32).to(torch.float64)
    block = block.repeat_interleave(NVFP4_GROUP_SIZE, dim=1)
    glob = weight_scale_2.to(torch.float32).to(torch.float64).reshape(())
    return values * block * glob


def nvfp4_gemm_reference(
    x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """CPU reference GEMM in the kt group_size==16 fast-path arithmetic.

    ``x`` is [M, K] bf16 (or fp32; bf16 casts to fp32 exactly -- the kernel
    does the same via GGML_BF16_TO_FP32). Returns [M, N] fp32:

        y[m, n] = sum_g  scale_f32[n, g] * sum_{k in g} x[m, k] * w_e2m1[n, k]

    Products fp32, per-group sums fp32, scale applied fp32 per group, fp32
    accumulation across groups. That is the kernel's single-row path
    (``total0``/``total1`` fmadd chains) in tensor notation; SIMD lane
    order is an fp32-summation-order detail below cosine 1e-9.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [M, K], got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"x must be bf16/fp32/fp64, got {x.dtype}")
    x32 = x.to(torch.float32)
    w = unpack_nvfp4_weights(packed)  # fp32 [N, K], exact code points
    n, k = w.shape
    if x32.shape[1] != k:
        raise ValueError(
            f"activation width {x32.shape[1]} != weight width {k}"
        )
    groups = k // NVFP4_GROUP_SIZE
    w_g = w.view(n, groups, NVFP4_GROUP_SIZE)
    x_g = x32.view(x32.shape[0], groups, NVFP4_GROUP_SIZE)
    partial = torch.einsum("mgk,ngk->mng", x_g, w_g)  # per-group fp32 dots
    out = torch.einsum("mng,ng->mn", partial, scale.to(torch.float32))
    return out


def fuse_gate_up(
    gate: ExpertProjKtLayout, up: ExpertProjKtLayout
) -> ExpertProjKtLayout:
    """Concatenate gate and up into the fused w13 GEMM (2560 -> 1280 rows).

    The kt loader keeps gate and up as separate lists; the fused view is a
    plain row concatenation in (gate, up) order -- the same order the MoE
    path uses when it splits w13 (col 0 = gate, col 1 = up halves of a
    fused layer, see ``_compute_gemm1_alphas``). No byte is repacked: the
    kt layout is row-independent.
    """
    if gate.packed.shape[1] != up.packed.shape[1]:
        raise ValueError("gate and up must share the input width K")
    return ExpertProjKtLayout(
        packed=torch.cat([gate.packed, up.packed], dim=0),
        scale=torch.cat([gate.scale, up.scale], dim=0),
        input_scale=gate.input_scale,
    )


def silu(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(x.to(torch.float32))


def expert_forward_reference(
    x: torch.Tensor,
    gate: ExpertProjKtLayout,
    up: ExpertProjKtLayout,
    down: ExpertProjKtLayout,
) -> torch.Tensor:
    """Full CPU-tier expert block: silu(x@Wg^T) * (x@Wu^T) @ Wd^T, fp32.

    The arithmetic the CPU poller runs per cold expert (gate and up fused
    into one GEMM first, SwiGLU in fp32, down projection). Input x is
    [M, K_in] bf16/fp32; output [M, N_down] fp32.
    """
    w13 = fuse_gate_up(gate, up)
    y13 = nvfp4_gemm_reference(x, w13.packed, w13.scale)
    half = y13.shape[1] // 2
    gated = silu(y13[:, :half]) * y13[:, half:]
    return nvfp4_gemm_reference(gated.to(torch.bfloat16), down.packed, down.scale)


def cosine_similarity_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity over flattened tensors, float64."""
    a64 = a.to(torch.float64).reshape(-1)
    b64 = b.to(torch.float64).reshape(-1)
    denom = a64.norm() * b64.norm()
    if float(denom) == 0.0:
        return 1.0 if float((a64 - b64).norm()) == 0.0 else 0.0
    return float((a64 @ b64) / denom)


_WEIGHT_MAPS: Dict[Tuple[str, int, int], Dict[str, str]] = {}
#: of the same file: {layer: the shards its experts lie in} (:func:`checkpoint_expert_shards`)
_EXPERT_SHARDS: Dict[Tuple[str, int, int], Dict[int, Tuple[str, ...]]] = {}


def _index_of(ckpt_dir: str) -> Tuple[str, Tuple[str, int, int]]:
    """(the index file of the checkpoint, what names its content: path, mtime, size)."""
    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        # nemochonk-1219: the Mistral native layout names its index after the consolidated shards
        alt = os.path.join(ckpt_dir, "consolidated.safetensors.index.json")
        if os.path.exists(alt):
            index_path = alt
    st = os.stat(index_path)
    return index_path, (os.path.realpath(index_path), int(st.st_mtime_ns), int(st.st_size))


def checkpoint_weight_map(ckpt_dir: str) -> Dict[str, str]:
    """``weight_map`` of ``<ckpt_dir>/model.safetensors.index.json``, parsed ONCE per (path, mtime, size).

    The index of the Qwen3.8-Flash-Next NVFP4 exports has ~296 000 entries (34 MB, 0.22 s to parse). The cold
    tier of Form B reads 110 experts x 48 layers x 3 projections = 15 840 projections through
    ``load_expert_projection``; parsing the index per call was ~58 minutes of pure json at boot."""
    index_path, key = _index_of(ckpt_dir)
    got = _WEIGHT_MAPS.get(key)
    if got is None:
        with open(index_path) as f:
            got = json.load(f)["weight_map"]
        _WEIGHT_MAPS.clear()  # one checkpoint per process; never hold two 34 MB maps
        _WEIGHT_MAPS[key] = got
    return got


def checkpoint_expert_shards(ckpt_dir: str, layer: int) -> Tuple[str, ...]:
    """The shards the experts of ``layer`` lie in, by the names of the Qwen3.8 exports (() = none by such a name). All layers are looked up in one pass, ONCE per weight map: looking through its 296 000 names for one layer
    took 23 ms, and three times as much beside a thread that computes, for every layer a background copy had touched."""
    _path, key = _index_of(ckpt_dir)
    got = _EXPERT_SHARDS.get(key)
    if got is None:
        head, mid, by = "model.language_model.layers.", ".mlp.experts.", {}
        for name, shard in checkpoint_weight_map(ckpt_dir).items():
            if name.startswith(head) and mid in name:
                by.setdefault(int(name[len(head): name.index(".", len(head))]), set()).add(shard)
        _EXPERT_SHARDS.clear()
        got = _EXPERT_SHARDS[key] = {l: tuple(sorted(s)) for l, s in by.items()}
    return got.get(int(layer), ())


def load_expert_projection(
    ckpt_dir: str, layer: int, expert: int, proj: str
) -> Dict[str, torch.Tensor]:
    """Read ONE expert projection's ModelOpt tensors via safetensors safe_open.

    Uses ``model.safetensors.index.json`` to find the shard and opens only
    that shard, so a test reading a few tensors touches a few MiB, not the
    63 GiB of expert shards. Returns the dict with keys ``weight``,
    ``weight_scale``, ``weight_scale_2`` and (when present) ``input_scale``.

    Naming follows the checkpoint (multimodal Qwen nests under
    ``model.language_model.layers.{L}.mlp.experts.{E}``); the same
    prefix-candidate walk PR #2176's loader performs is applied here.
    """
    if proj not in ("gate_proj", "up_proj", "down_proj"):
        raise ValueError(f"unknown expert projection {proj!r}")
    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    weight_map = checkpoint_weight_map(ckpt_dir)

    bases = [
        f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}",
        f"model.layers.{layer}.mlp.experts.{expert}.{proj}",
        f"language_model.model.layers.{layer}.mlp.experts.{expert}.{proj}",
    ]
    base = None
    for cand in bases:
        if f"{cand}.weight" in weight_map:
            base = cand
            break
    if base is None:
        raise KeyError(
            f"no expert tensors for layer={layer} expert={expert} proj={proj} "
            f"under any of {bases} in {index_path}"
        )

    shard_files: dict[str, list[str]] = {}
    for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        key = f"{base}.{suffix}"
        if key in weight_map:
            shard_files.setdefault(weight_map[key], []).append(key)

    out: Dict[str, torch.Tensor] = {}
    from safetensors import safe_open

    for fname, keys in shard_files.items():
        with safe_open(os.path.join(ckpt_dir, fname), framework="pt") as f:
            for k in keys:
                out[k[len(base) + 1 :]] = f.get_tensor(k)
    for required in ("weight", "weight_scale", "weight_scale_2"):
        if required not in out:
            raise KeyError(f"{base}.{required} missing after read")
    return out


def load_layer_experts_kt_layout(
    ckpt_dir: str, layer: int, experts: Sequence[int],
    projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
) -> Dict[int, Dict[str, ExpertProjKtLayout]]:
    """Build the kt-kernel layout for a set of experts of one layer.

    Reads each projection's raw tensors with ``load_expert_projection``
    (a few MiB at a time) and maps them through
    ``kt_layout_from_modelopt``. This is the exact function set Form B's
    CPU tier would call at boot for the cold experts; WP5's acceptance
    test runs it for layer 0, experts 0..3 of the real checkpoint.
    """
    out: Dict[int, Dict[str, ExpertProjKtLayout]] = {}
    for e in experts:
        per_proj: Dict[str, ExpertProjKtLayout] = {}
        for proj in projs:
            raw = load_expert_projection(ckpt_dir, layer, e, proj)
            per_proj[proj] = kt_layout_from_modelopt(
                raw["weight"],
                raw["weight_scale"],
                raw["weight_scale_2"],
                raw.get("input_scale"),
            )
        out[e] = per_proj
    return out
