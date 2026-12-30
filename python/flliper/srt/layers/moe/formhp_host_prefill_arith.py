# SPDX-License-Identifier: Apache-2.0
"""Form B WP16: arithmetic of the host card's routed experts in prefill.

The 5090 (host tier) computes its routed experts in PREFILL
either as native NVFP4 block-scaled MMA (``w4a4``, default ON) or as Marlin
W4A16 (``w4a16``, the decode arithmetic), selectable by
``--formhp-host-prefill-arith``. DECODE stays W4A16 on every tier; the sm_8x
peers (RTX 3080: no FP4 tensor cores) always run Marlin.

This module is the decision and the plumbing around it, nothing else:

* :func:`host_prefill_arith` -- the flag (env > server args > default ``w4a4``).
* :func:`resolve_expert_arith` -- pure: (card, phase, resident layout, tokens
  per expert) -> arithmetic, kernel name, and which layout conversion the call
  needs (``none`` / ``inverse_scratch`` Marlin->native / ``forward_scratch``
  native->Marlin), with the reason in words.
* :func:`convert_for_prefill` -- the dispatch to the layout conversion
  (``quantization/nvfp4_expert_layouts``): a fused GPU kernel when one exists
  (stub, :func:`fused_kernel_available`), else the gather implementation.
* :func:`native_cutlass_moe` -- the W4A4 call itself on a native block, written
  from the recipe of ``ModelOptNvFp4FusedMoEMethod.process_weights_after_loading``.
  NOT validated on a GPU (the prepared parity tests are skip-unless-CUDA).
* the cost model and the decision matrix (``DECISION_MATRIX``), with every
  number tagged by its source: [rec] = a record in this tree
  (docs/NVFP4_NATIVE_LAYOUT_CONTRACT.md sections 12-14), [calc] = computed here.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
import os
from typing import Dict, List, Optional, Sequence

import torch

from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

logger = logging.getLogger(__name__)

W4A4 = "w4a4"
W4A16 = "w4a16"
CHOICES = (W4A4, W4A16)
# default W4A16 since 29.10. (experts W4A16 everywhere); W4A4 only on explicit request
DEFAULT = W4A16
ENV = "FLLIPER_FORMHP_HOST_PREFILL_ARITH"

DECODE, PREFILL = "decode", "prefill"
SM12X_NATIVE_KERNEL = "flashinfer_cutlass_nvfp4_w4a4"
MARLIN_KERNEL = "marlin_w4a16"
NATIVE_W4A16_GROUPED = "native_w4a16_grouped (not built)"

#: Below this many tokens per expert the native path is not worth its
#: conversion: Marlin is bandwidth bound there and ties native (M=48: 95 vs 87 us
#: [rec, section 12]); the break-even sits near M~48-64 per expert [calc].
MIN_TOKENS_PER_EXPERT = 64


def parse_host_prefill_arith(value: str) -> str:
    v = str(value).strip().lower()
    if v not in CHOICES:
        raise ValueError(f"--formhp-host-prefill-arith must be one of {CHOICES}, got {value!r}")
    return v


def host_prefill_arith(server_args=None) -> str:
    """Environment (if set) > server args > default (``w4a4``)."""
    env = os.environ.get(ENV, "").strip()
    if env:
        return parse_host_prefill_arith(env)
    if server_args is None:
        try:
            from flliper.srt.runtime_context import get_server_args

            server_args = get_server_args()
        except Exception:  # no runtime context yet (tests, tools)
            server_args = None
    v = getattr(server_args, "formhp_host_prefill_arith", None)
    return parse_host_prefill_arith(v) if v else DEFAULT


@dataclasses.dataclass(frozen=True)
class ArithDecision:
    arith: str  # W4A4 | W4A16
    kernel: str
    convert: str  # "none" | "inverse_scratch" (Marlin->native) | "forward_scratch" (native->Marlin)
    reason: str


def native_w4a4_kernel_present() -> bool:
    """FlashInfer's CUTLASS fused MoE is importable (located, not imported)."""
    try:
        return importlib.util.find_spec("flashinfer.fused_moe") is not None
    except (ImportError, ValueError):
        return False


def resolve_expert_arith(
    *,
    requested: str,
    capability_major: int,
    phase: str,
    resident_layout: str,
    tokens_per_expert: float = float("inf"),
    native_kernel_present: Optional[bool] = None,
    min_tokens_per_expert: int = MIN_TOKENS_PER_EXPERT,
    strict: bool = False,
) -> ArithDecision:
    """Pure decision for one expert GEMM group (a layer of a prefill chunk, or a decode step)."""
    requested = parse_host_prefill_arith(requested)
    if phase not in (DECODE, PREFILL):
        raise ValueError(f"phase must be {DECODE!r} or {PREFILL!r}, got {phase!r}")
    if resident_layout not in (L.NATIVE, L.MARLIN):
        raise ValueError(f"resident_layout must be 'native' or 'marlin', got {resident_layout!r}")
    resident_kernel = MARLIN_KERNEL if resident_layout == L.MARLIN else NATIVE_W4A16_GROUPED
    if phase == DECODE:
        return ArithDecision(W4A16, resident_kernel, "none", "decode is W4A16 on every tier")
    if int(capability_major) != 12:
        if resident_layout != L.MARLIN:
            raise ValueError("an sm_8x card has no FP4 tensor cores and holds the Marlin layout only")
        return ArithDecision(W4A16, MARLIN_KERNEL, "none", f"sm_{capability_major}x has no FP4 tensor cores")
    # sm_12x, prefill
    conv_to_marlin = "forward_scratch" if resident_layout == L.NATIVE else "none"
    if requested == W4A16:
        return ArithDecision(W4A16, MARLIN_KERNEL, conv_to_marlin, "flag w4a16")
    if tokens_per_expert < min_tokens_per_expert:
        return ArithDecision(
            W4A16, MARLIN_KERNEL, conv_to_marlin,
            f"{tokens_per_expert:g} tokens/expert < {min_tokens_per_expert}: below the conversion break-even",
        )
    present = native_w4a4_kernel_present() if native_kernel_present is None else native_kernel_present
    if not present:
        msg = "native W4A4 MoE kernel (flashinfer.fused_moe) not importable"
        if strict:
            raise RuntimeError(f"--formhp-host-prefill-arith w4a4: {msg}")
        logger.warning("%s: host prefill falls back to Marlin W4A16", msg)
        return ArithDecision(W4A16, MARLIN_KERNEL, conv_to_marlin, msg + " (fallback)")
    conv = "inverse_scratch" if resident_layout == L.MARLIN else "none"
    return ArithDecision(W4A4, SM12X_NATIVE_KERNEL, conv, "flag w4a4 on sm_12x prefill")


# ---------------------------------------------------------------------------
# Layout conversion dispatch
# ---------------------------------------------------------------------------

FUSED_KERNEL_MODULE = "flliper.srt.layers.quantization.nvfp4_expert_layout_kernels"
#: set to 0 to force the torch gather path (default: fused Triton kernel on CUDA tensors)
FUSED_LAYOUT_ENV = "FLLIPER_FORMHP_FUSED_LAYOUT"


def fused_kernel_available() -> bool:
    """The fused Marlin->native Triton kernel (WP15 B2) can be imported (triton present)."""
    try:
        return (
            importlib.util.find_spec(FUSED_KERNEL_MODULE) is not None and importlib.util.find_spec("triton") is not None
        )
    except (ImportError, ValueError):
        return False


def _fused_usable(block: L.MarlinExpertBlock) -> bool:
    import os

    return (
        block.w13.is_cuda and os.environ.get(FUSED_LAYOUT_ENV, "1") != "0" and fused_kernel_available()
    )


def convert_for_prefill(
    block: L.MarlinExpertBlock, ids: Optional[Sequence[int]] = None, impl: str = "auto"
) -> L.NativeExpertBlock:
    """Marlin-resident experts (all of ``block`` or the wave ``ids``) -> a native
    block for the W4A4 call. ``impl``: ``auto`` (fused Triton kernel on CUDA tensors, else gather),
    ``fused`` (the kernel; needs CUDA tensors or TRITON_INTERPRET=1), ``gather``, ``ref``."""
    import os

    if impl == "auto":
        impl = "fused" if _fused_usable(block) else "gather"
    if impl == "fused":
        if not fused_kernel_available():
            raise RuntimeError(f"fused Marlin->native kernel ({FUSED_KERNEL_MODULE}) is not importable (triton missing)")
        if not block.w13.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError("impl='fused' needs CUDA tensors (or TRITON_INTERPRET=1 for the CPU interpreter)")
        from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as K

        return K.marlin_to_native_gpu(block, ids=ids)
    return L.marlin_to_native(block, ids=ids, impl=impl)


def native_cutlass_moe(
    x: torch.Tensor,
    block: L.NativeExpertBlock,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    input_scale13: torch.Tensor,
    input_scale2: torch.Tensor,
) -> torch.Tensor:
    """flashinfer ``cutlass_fused_moe`` on a native block (sm_12x). ``topk_ids``
    index the block's experts (local slots). Recipe copied from
    ``ModelOptNvFp4FusedMoEMethod.process_weights_after_loading`` and the prepared
    GPU test ``test_nvfp4_moe_per_arch_gpu_1025.run_native_w4a4``; unvalidated."""
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    out = torch.empty(x.shape[0], block.hidden, dtype=torch.bfloat16, device=x.device)
    r = cutlass_fused_moe(
        output=out,
        input=x,
        token_selected_experts=topk_ids.to(torch.int),
        token_final_scales=topk_weights,
        fc1_expert_weights=block.w13.view(torch.long),
        fc2_expert_weights=block.w2.view(torch.long),
        output_dtype=torch.bfloat16,
        quant_scales=block.cutlass_quant_scales(input_scale13, input_scale2),
        input_sf=None,
        activation_type=ActivationType.Swiglu,
    )
    # formhp-prec12-1030: flashinfer 0.7.0 (image formb204pd) returns [output]; a release returning the tensor itself would make
    # ``[0]`` its first ROW -- take the list element only when it is a list
    return r[0] if isinstance(r, (list, tuple)) else r


# ---------------------------------------------------------------------------
# Cost model [calc] and decision matrix
# ---------------------------------------------------------------------------


def expert_bytes(hidden: int = 2560, inter: int = 640) -> int:
    """Bytes of one expert in any of the three layouts (all equal): codes + block scales."""
    codes = (2 * inter * hidden + hidden * inter) // 2
    scales = (2 * inter * hidden + hidden * inter) // 16
    return codes + scales


def copy_us(nbytes: float, gibps: float) -> float:
    return nbytes / (gibps * 2**30) * 1e6


def permute_us(nbytes: float, gbps: float = 500.0, launch_us: float = 5.0) -> float:
    """On-GPU permutation: read + write ``nbytes`` at ``gbps`` effective plus one launch."""
    return 2.0 * nbytes / (gbps * 1e9) * 1e6 + launch_us


def move_cost_us(
    *, link_gibps: float, perm_gbps: float, fused: bool, n_experts: int = 1, hidden: int = 2560, inter: int = 640
) -> Dict[str, float]:
    """Cost of moving ``n_experts`` over one link with a re-layout at one end.
    Unfused = copy then permute; fused ('pull-and-repack' / 'repack-and-push'
    through shared-memory staging) = the permutation hides under the copy."""
    nb = n_experts * expert_bytes(hidden, inter)
    c = copy_us(nb, link_gibps)
    p = permute_us(nb, perm_gbps, launch_us=5.0)
    total = max(c, p) if fused else c + p
    return {"bytes": float(nb), "copy_us": c, "permute_us": p, "total_us": total}


def prefill_conversion_ms_per_chunk(
    experts_per_layer: int, layers: int = 48, perm_gbps: float = 500.0, passes: float = 1.0
) -> float:
    """Marlin->native scratch conversion of a whole host tier once per prefill chunk. ``passes`` = how many
    full read+write passes the implementation makes (fused kernel 1; torch gather ~12)."""
    nb = experts_per_layer * expert_bytes()
    return layers * passes * 2.0 * nb / (perm_gbps * 1e9) * 1e3


def scratch_bytes(experts_per_wave: int) -> int:
    return experts_per_wave * expert_bytes()


#: per card x phase: (kernel, layout, evidence). 'V2' = the order of 25.10. (5090 native both phases, 3080
#: Marlin), 'A' = Marlin resident on the 5090, native only as the prefill scratch.
DECISION_MATRIX: Dict[str, Dict[str, Dict[str, str]]] = {
    "5090 sm_120 (host)": {
        "decode": {
            "A": "Marlin W4A16 grouped (fused_marlin_moe), layout marlin. [rec s13a] gate_up M=1 18.5 us, down 12.5 us (dense)",
            "V2": "native layout; NO grouped native W4A16 kernel exists in tree: flashinfer cute-dsl-native is dense "
            "(24.7 / 12.6 us dense, 11 experts/layer one launch each ~ 0.4 ms/layer [calc]); W4A4 cutlass 53.3 / 32.9 us "
            "(error 9.6 % vs 0.17 %); Basalt vec_dot_nvfp4_q8_1 is W4A8 (0.85 % vs 0.25 %), grouped, sm_120 only in its build",
        },
        "prefill w4a4": {
            "A": "flashinfer cutlass native W4A4 on a per-chunk native scratch (Marlin->native, 'inverse_scratch')",
            "V2": "flashinfer cutlass native W4A4 / Basalt FP4 MMA in place, no conversion. [rec s12] M=512 220.6 us vs "
            "Marlin 874 us (3.96x), M=4096 1575 vs 7546 us (4.8x)",
        },
        "prefill w4a16": {
            "A": "Marlin in place, no conversion",
            "V2": "native->Marlin forward scratch ('forward_scratch', gptq_marlin_repack kernel exists) then Marlin",
        },
    },
    "3080 sm_86 (peer)": {
        "decode": {
            "A": "Marlin W4A16, layout marlin. [rec s14] D.gate_up M=1 39.1 us (635 GB/s class)",
            "V2": "same (3080 stays Marlin). Native-layout W4A8 GEMV (N4D) is at parity for M<=8 (39.8 us, 592 GB/s), "
            "6-18 % slower at M=16 and on P.down; the 233 GB/s figure is the N4A staging GEMM, not N4D",
        },
        "prefill": {
            "A": "Marlin W4A16 (no FP4 hardware). [rec s14] P.gate_up M=512 3231 us (57 TF) vs N4A W4A8 2749 us (66 TOPS); "
            "after the GA10x unlock the BF16 mma rate is 2x (54 -> 110 TF), W4A8 INT8 rate unchanged: Marlin is "
            "expected to lead [calc, unmeasured]",
            "V2": "same",
        },
    },
    "CPU tier (CCD0)": {
        "decode": {
            "A": "Basalt AVX2 NVFP4 x Q8_0 dot (MIT) on the ggml block layout; kt-kernel layout unverified (WP5)",
            "V2": "same",
        },
        "prefill": {"A": "cold experts are streamed to a card (cold waves, WP9), not computed on the CPU", "V2": "same"},
    },
}

#: per move: how, and the cost [calc] for ONE expert (2.637 MiB), PCIe x16 24 GiB/s, on-GPU permutation 500 GB/s
MOVE_MATRIX: List[Dict[str, str]] = [
    {"move": "5090(native) -> 3080(Marlin) [V2 demote]",
     "how": "P2P/BAR1 copy of native bytes into the 3080, forward repack on the receiving 3080 (gptq_marlin_repack, exists)",
     "cost": "copy 107 us @24 GiB/s (194 us @13.3), + repack ~16 us unfused; fused pull-and-repack = copy time"},
    {"move": "3080(Marlin) -> 5090(native) [V2 promote]",
     "how": "inverse repack on the SENDING 3080 into the outgoing staging (impl 'gather', fused kernel pending), then copy",
     "cost": "copy 107-194 us + inverse ~16 us (fused kernel); with the torch gather ~0.3 ms/expert on a small batch, bandwidth-bound for a wave [calc]"},
    {"move": "GPU -> CPU tier", "how": "native -> ggml block permutation on the sending GPU (nvfp4_expert_layouts.native_to_ggml), D2H copy",
     "cost": "copy 107-194 us + ~16 us permute; on the CPU 2.9 ms/expert in torch [measured here, 2 threads]"},
    {"move": "CPU tier -> 5090", "how": "H2D copy of ggml bytes, ggml_to_native on the receiving 5090",
     "cost": "copy 107 us + ~5 us permute on the 5090"},
    {"move": "CPU tier -> 3080", "how": "H2D copy of ggml bytes, ggml->native->Marlin on the receiving 3080 (two permutations or one composed table)",
     "cost": "copy 194 us + ~32 us"},
    {"move": "prefill scratch (A): host tier once per chunk", "how": "Marlin -> native into a scratch, all experts of the layer, side stream",
     "cost": "134 experts = 353 MiB scratch; at ~1.2 TB/s effective on the 5090: fused kernel (1 read+write pass) 0.62 ms/layer = 30 ms/chunk; torch gather (~8 passes) 4.9 ms/layer = 237 ms/chunk [calc]"},
]
