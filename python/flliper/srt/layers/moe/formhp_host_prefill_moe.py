# SPDX-License-Identifier: Apache-2.0
"""Form B WP16 wiring: ``--formhp-host-prefill-arith`` in the host tier's PREFILL MoE.

``formhp_host_prefill_arith`` decides (pure) and converts; this module is where the decision is
CALLED from the MoE forward. The insertion points, both small:

* ``models/qwen4_exp.py::_run_qwen4_exp_mlp`` wraps ``self.mlp(...)`` in
  :func:`host_prefill_phase_scope` -- the forward mode is known there and nowhere deeper
  (``ForwardContext`` carries only the attention backend) -- so the MoE layer can tell a prefill chunk
  from a decode/verify step;
* ``ModelOptNvFp4FusedMoEMethod.apply`` (Marlin branch) asks :func:`hook_for_layer` for the layer's
  :class:`HostTierPrefillHook`; no hook (the layer is not a Form B host-tier layer) = the unchanged
  Marlin call, field for field.

What the hook does for one layer call (``HostTierPrefillHook.try_apply``):

* decode, verify, draft, or a prefill below the per-expert break-even  ->  returns ``None``: Marlin
  W4A16 runs exactly as before (variant (a): Marlin stays resident everywhere, DECODE is untouched);
* flag ``w4a16``  ->  ``None`` (Marlin), the decision is counted;
* flag ``w4a4`` on sm_12x prefill (default)  ->  the experts the chunk actually uses are converted
  Marlin -> native into a per-chunk scratch (one pass of the fused kernel of WP15 B2 when it is
  importable, else the torch gather with a NAMED warning -- the gather costs ~237 ms/chunk against ~30 ms
  fused [calc], i.e. it eats the gain), the lookups of the tier are run through the native FP4 call
  (``formhp_host_prefill_arith.native_cutlass_moe``, flashinfer ``cutlass_fused_moe``) and combined.

The phase decision is STATIC (shapes only): tokens per expert is estimated as T * top_k / num_experts, the
same uniform-routing figure the break-even was derived from (64 tokens/expert at top-10 of 512 = ~3300
tokens), so the choice never needs a host sync. The expert set of the scratch does need one (the unique
experts of the chunk); under CUDA-graph capture the hook therefore steps aside to Marlin and says so once.

The native call is made per LOOKUP ROW (k = 1): the lookups of this tier are compacted out of the [T, k]
router output, each runs as its own row against its expert's slot in the wave scratch, and the rows are
summed back per token in fp32. That is exact (a row's output is weight x expert(x)), needs no assumption
on how ``cutlass_fused_moe`` treats ids outside the local range, and is what the CPU tests pin against a
dense reference. The GPU window may replace it with the EP-style masked call once that is measured.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_host_prefill_arith as A
from flliper.srt.layers.moe.formhp_phase import (  # noqa: F401  (re-exported)
    DECODE,
    PREFILL,
    current_phase,
    host_prefill_phase_scope,
    phase_from_forward_mode,
)
from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

logger = logging.getLogger(__name__)

#: Experts of native scratch per wave. 0 = the whole tier at once (353 MiB for the 134 experts of config
#: C2); 34 = the < 1-slot, 90 MiB wave of the WP16 report.
WAVE_EXPERTS_ENV = "FLLIPER_FORMHP_HOST_PREFILL_WAVE_EXPERTS"
#: Marks every MoE layer of this process as a Form B host-tier layer (first-window measurement on a plain
#: Marlin boot; WP11's construction sets ``layer.formhp_host_tier = True`` per layer instead).
HOST_TIER_ENV = "FLLIPER_FORMHP_HOST_TIER"

FALLBACK_WARNING = "FORMHP-WP16-CONVERT-FALLBACK"

# ---------------------------------------------------------------------------
# Decision (pure)
# ---------------------------------------------------------------------------


def expected_tokens_per_expert(num_tokens: int, top_k: int, num_experts: int) -> float:
    """Uniform-routing estimate of the rows each expert gets in this call: T * k / E (static, no sync)."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be > 0, got {num_experts}")
    return float(num_tokens) * float(top_k) / float(num_experts)


@dataclasses.dataclass(frozen=True)
class HostPrefillDispatch:
    """What one layer call does. ``native`` = take the W4A4 path (scratch + native call); otherwise Marlin
    in place. ``reason`` is words, for the log and the tests."""

    phase: str
    arith: str
    kernel: str
    convert: str
    native: bool
    tokens_per_expert: float
    reason: str


def decide_dispatch(
    *,
    requested: str,
    capability_major: int,
    phase: str,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    resident_layout: str = L.MARLIN,
    native_kernel_present: Optional[bool] = None,
    strict: bool = False,
    unsupported: Optional[str] = None,
) -> HostPrefillDispatch:
    """The per-call decision, no tensors. ``unsupported``: a reason the native call cannot serve this layer's
    MoE config (activation, clamp, ...); it forces Marlin and is the reason reported."""
    tpe = expected_tokens_per_expert(num_tokens, top_k, num_experts)
    d = A.resolve_expert_arith(
        requested=requested,
        capability_major=capability_major,
        phase=phase,
        resident_layout=resident_layout,
        tokens_per_expert=tpe,
        native_kernel_present=native_kernel_present,
        strict=strict,
    )
    native = d.arith == A.W4A4
    reason = d.reason
    if native and unsupported:
        native, reason = False, f"native W4A4 cannot serve this MoE config: {unsupported} (Marlin)"
        return HostPrefillDispatch(phase, A.W4A16, A.MARLIN_KERNEL, "none", False, tpe, reason)
    return HostPrefillDispatch(phase, d.arith, d.kernel, d.convert, native, tpe, reason)


def unsupported_native_reason(runner_config) -> Optional[str]:
    """Why ``cutlass_fused_moe`` (Swiglu, no clamp) cannot serve this layer's MoE config, else None."""
    if not getattr(runner_config, "is_gated", True):
        return "non-gated MoE"
    act = getattr(runner_config, "activation", "silu")
    if act != "silu":
        return f"activation {act!r} (native call is SwiGLU)"
    if getattr(runner_config, "gemm1_alpha", None) is not None:
        return "gemm1_alpha"
    if getattr(runner_config, "gemm1_clamp_limit", None) is not None or getattr(runner_config, "swiglu_limit", None) is not None:
        return "swiglu clamp limit"
    if getattr(runner_config, "apply_router_weight_on_input", False):
        return "apply_router_weight_on_input"
    return None


# ---------------------------------------------------------------------------
# Scratch conversion (fused kernel or named fallback)
# ---------------------------------------------------------------------------

_warned: set = set()
_warn_lock = threading.Lock()


def _warn_once(key: str, message: str) -> None:
    with _warn_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.warning("%s %s", key, message)


def conversion_impl(block: L.MarlinExpertBlock) -> str:
    """Which implementation ``convert_for_prefill(impl='auto')`` will use for ``block``: the fused kernel
    (WP15 B2) when it is importable and the block is on a CUDA device (or the module says it is usable),
    else the torch gather."""
    usable = getattr(A, "_fused_usable", None)  # present once WP15 B2 is merged
    if usable is not None:
        return "fused" if usable(block) else "gather"
    return "fused" if (A.fused_kernel_available() and block.w13.is_cuda) else "gather"


def convert_scratch(block: L.MarlinExpertBlock, ids: Sequence[int]) -> L.NativeExpertBlock:
    """Marlin-resident experts ``ids`` (a wave) -> native scratch. Fused kernel when available; otherwise the
    torch gather, with the named warning ``FORMHP-WP16-CONVERT-FALLBACK`` once per process: the gather is
    correct but costs ~237 ms per chunk (fused ~30 ms [calc]) and cancels the W4A4 gain."""
    impl = conversion_impl(block)
    if impl != "fused":
        _warn_once(
            FALLBACK_WARNING,
            "fused Marlin->native layout kernel unavailable (flliper.srt.layers.quantization."
            "nvfp4_expert_layout_kernels not importable or block not on CUDA): torch gather fallback, "
            "~237 ms per prefill chunk for a 134-expert host tier against ~30 ms fused [calc]; "
            "--formhp-host-prefill-arith w4a16 avoids the conversion",
        )
    return A.convert_for_prefill(block, ids=list(ids), impl="auto")


# ---------------------------------------------------------------------------
# The native call over waves of scratch
# ---------------------------------------------------------------------------


def wave_slots_from_env(default: int = 0) -> int:
    import os

    raw = os.environ.get(WAVE_EXPERTS_ENV, "").strip()
    if not raw:
        return default
    v = int(raw)
    if v < 0:
        raise ValueError(f"{WAVE_EXPERTS_ENV} must be >= 0, got {v}")
    return v


def plan_waves(unique_slots: Sequence[int], wave_experts: int) -> List[List[int]]:
    """Cut the experts the chunk uses into scratch waves (ascending slot order). 0 = one wave."""
    u = sorted(int(s) for s in unique_slots)
    if not u:
        return []
    if wave_experts <= 0 or wave_experts >= len(u):
        return [u]
    return [u[i : i + wave_experts] for i in range(0, len(u), wave_experts)]


def run_native_waves(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    weights: torch.Tensor,
    block: L.MarlinExpertBlock,
    input_scale13: torch.Tensor,
    input_scale2: torch.Tensor,
    *,
    wave_experts: int = 0,
    native_fn: Callable = A.native_cutlass_moe,
    convert_fn: Callable = convert_scratch,
) -> torch.Tensor:
    """Partial MoE output of this tier for a prefill chunk, through native W4A4 on per-wave scratch.

    ``local_ids`` [T, k] are arena slots of ``block`` (``-1`` = the lookup is not this tier's), ``weights``
    [T, k] the router weights. Returns [T, H] in ``x.dtype``; tokens with no lookup in this tier get 0. Each
    used expert is converted exactly once per call; the scratch of a wave is freed before the next.
    ``native_fn`` / ``convert_fn`` are injectable (the CPU tests pass references)."""
    t, k = local_ids.shape
    out32 = torch.zeros(t, block.hidden, dtype=torch.float32, device=x.device)
    flat = local_ids.reshape(-1).long()
    live = flat >= 0
    if not bool(live.any()):
        return out32.to(x.dtype)
    used = torch.unique(flat[live]).tolist()
    tok = torch.arange(t, device=x.device).repeat_interleave(k)
    wflat = weights.reshape(-1)
    for wave in plan_waves(used, wave_experts):
        scratch = convert_fn(block, wave)
        rank = torch.full((block.num_experts,), -1, dtype=torch.long, device=x.device)
        rank[torch.as_tensor(wave, dtype=torch.long, device=x.device)] = torch.arange(len(wave), device=x.device)
        pos = rank[flat.clamp(min=0)]
        sel = torch.nonzero(live & (pos >= 0), as_tuple=False).reshape(-1)
        rows = x.index_select(0, tok[sel])
        res = native_fn(
            rows,
            scratch,
            pos[sel].to(torch.int32).unsqueeze(1),
            wflat[sel].unsqueeze(1),
            input_scale13,
            input_scale2,
        )
        out32.index_add_(0, tok[sel], res.to(torch.float32))
        del scratch
    return out32.to(x.dtype)


# ---------------------------------------------------------------------------
# The layer hook
# ---------------------------------------------------------------------------


class HostTierPrefillHook:
    """Per-layer state: the flag, the decision counters, the cached activation scales."""

    def __init__(
        self,
        *,
        requested: Optional[str] = None,
        capability_major: Optional[int] = None,
        num_experts: Optional[int] = None,
        wave_experts: Optional[int] = None,
        native_fn: Callable = A.native_cutlass_moe,
        convert_fn: Callable = convert_scratch,
        native_kernel_present: Optional[bool] = None,
    ):
        self.requested = A.host_prefill_arith() if requested is None else A.parse_host_prefill_arith(requested)
        if capability_major is None:
            capability_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        self.capability_major = int(capability_major)
        self.num_experts = num_experts  # global expert count; None = taken from the layer at first call
        self.wave_experts = wave_slots_from_env() if wave_experts is None else int(wave_experts)
        self.native_fn = native_fn
        self.convert_fn = convert_fn
        # located once: resolve_expert_arith warns on every call when the kernel is missing
        self.native_kernel_present = (
            A.native_w4a4_kernel_present() if native_kernel_present is None else native_kernel_present
        )
        if not self.native_kernel_present and self.requested == A.W4A4:
            _warn_once(
                "FORMHP-WP16-NO-NATIVE-KERNEL",
                "flashinfer.fused_moe is not importable: host prefill runs Marlin W4A16 although "
                "--formhp-host-prefill-arith is w4a4",
            )
        self._scales: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.counts: Dict[str, int] = {}
        self._logged: set = set()

    # -- bookkeeping -------------------------------------------------------
    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def _log_once(self, disp: HostPrefillDispatch) -> None:
        key = (disp.arith, disp.kernel, disp.convert, disp.native, disp.reason)
        if key in self._logged:
            return
        self._logged.add(key)
        logger.info(
            "FORMHP-WP16 host prefill: arith=%s kernel=%s convert=%s native=%s tokens/expert~%.1f (%s)",
            disp.arith, disp.kernel, disp.convert, disp.native, disp.tokens_per_expert, disp.reason,
        )

    # -- inputs ------------------------------------------------------------
    def input_scales(self, layer) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-LAYER activation global scales (``w13_input_scale.max()``, ``w2_input_scale.max()``) the native call
        needs; Marlin does not use them but the layer keeps the checkpoint values. Cached after the first read
        (one host-visible reduction, outside any graph capture)."""
        if self._scales is None:
            try:
                in13 = layer.w13_input_scale.data.max().to(torch.float32)
                in2 = layer.w2_input_scale.data.max().to(torch.float32)
            except AttributeError as e:  # pragma: no cover - layer without checkpoint input scales
                raise RuntimeError(
                    "native W4A4 host prefill needs the layer's w13_input_scale / w2_input_scale (checkpoint "
                    "activation scales); this layer dropped them -- use --formhp-host-prefill-arith w4a16"
                ) from e
            self._scales = (in13, in2)
        return self._scales

    def dispatch_for(self, *, num_tokens: int, top_k: int, runner_config=None) -> HostPrefillDispatch:
        disp = decide_dispatch(
            requested=self.requested,
            capability_major=self.capability_major,
            phase=current_phase(),
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=int(self.num_experts),
            native_kernel_present=self.native_kernel_present,
            unsupported=None if runner_config is None else unsupported_native_reason(runner_config),
        )
        return disp

    # -- the call ----------------------------------------------------------
    def try_apply(self, layer, dispatch_output, runner_config, expert_map: Optional[torch.Tensor] = None):
        """The native W4A4 combine for this layer call, or ``None`` = run the unchanged Marlin path."""
        if current_phase() != PREFILL:
            return None  # decode / verify / draft: untouched, not even counted
        if self.num_experts is None:
            self.num_experts = int(getattr(layer, "num_experts", 0) or runner_config.num_experts)
        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        topk_ids, topk_weights = topk.topk_ids, topk.topk_weights
        disp = self.dispatch_for(num_tokens=int(x.shape[0]), top_k=int(topk_ids.shape[1]), runner_config=runner_config)
        self._count(f"{disp.arith}:{'native' if disp.native else 'marlin'}")
        self._log_once(disp)
        if not disp.native:
            return None
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            _warn_once(
                "FORMHP-WP16-GRAPH-CAPTURE",
                "prefill MoE is being captured in a CUDA graph: the native W4A4 path needs the host-visible "
                "expert set of the chunk and steps aside to Marlin W4A16 for captured calls",
            )
            self._count("graph-capture:marlin")
            return None
        from flliper.srt.layers.moe.token_dispatcher import StandardCombineInput

        local_ids = topk_ids.long() if expert_map is None else expert_map.to(topk_ids.device)[topk_ids.long()]
        in13, in2 = self.input_scales(layer)
        out = run_native_waves(
            x,
            local_ids,
            topk_weights,
            L.MarlinExpertBlock.from_layer(layer),
            in13,
            in2,
            wave_experts=self.wave_experts,
            native_fn=self.native_fn,
            convert_fn=self.convert_fn,
        )
        scale = getattr(runner_config, "routed_scaling_factor", None)
        if scale is not None and scale != 1.0:
            out = out * scale  # fused_marlin_moe applies it inside; the native call does not
        return StandardCombineInput(hidden_states=out)


def host_tier_marked(layer) -> bool:
    """The layer is a Form B host-tier layer: set by WP11's construction, or process-wide by the env."""
    if getattr(layer, "formhp_host_tier", False):
        return True
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_HOST_TIER.get())
    except Exception:
        import os

        return os.environ.get(HOST_TIER_ENV, "") not in ("", "0", "false", "False")


def hook_for_layer(layer) -> Optional[HostTierPrefillHook]:
    """The layer's hook (created on first ask), or ``None`` if it is not a host-tier layer on an sm_12x card.
    The negative answer is cached on the layer so the default path pays one attribute read."""
    cached = getattr(layer, "_formhp_host_prefill_hook", None)
    if cached is not None:
        return cached or None
    hook: Optional[HostTierPrefillHook] = None
    if host_tier_marked(layer) and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
        hook = HostTierPrefillHook()
    layer._formhp_host_prefill_hook = hook if hook is not None else False
    return hook
