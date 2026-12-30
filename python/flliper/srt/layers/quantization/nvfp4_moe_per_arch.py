# SPDX-License-Identifier: Apache-2.0
"""Per-architecture NVFP4 MoE expert backend of a ModelOpt NVFP4 checkpoint.

A mixed rig (RTX 5090 sm_120 + RTX 3080 sm_86) serves ONE NVFP4 checkpoint
(nvidia/Qwen3.8-Flash-Next-NVFP4, dealignai/...-ABLITERATED-NVFP4): the routed
experts are stored as E2M1 + E4M3 block scales + per-expert fp32 globals, and
each card computes them on its own best path, both of them upstream code:

* sm_12x (5090) -> ``flashinfer_cutlass``: native W4A4 (upstream
  ``ModelOptNvFp4FusedMoEMethod`` + ``FlashInferCutlassMoeQuantInfo``);
* sm_8x  (3080) -> ``marlin``: W4A16 through the upstream Marlin FP4 repack
  (``marlin_utils_fp4.prepare_moe_nvfp4_layer_for_marlin*``), the weights are
  repacked to the Marlin layout at load, on that rank only.

Neither path is written here; this module only decides, per process and per
layer, which of the two the already-existing ``--moe-runner-backend`` value
means for THIS card -- exactly what the operator would otherwise have to type
as a different ``--moe-runner-backend`` per card.

One byte layout per group, when experts are offloaded
-----------------------------------------------------
The expert offload (``--rank-moe-resident-fraction`` < 1, the host store, the
Platztausch and the flip exchange) moves expert rows between ranks and between
the card and the host. It has a load-time half for the Marlin layout ONLY
(``ModelOptNvFp4FusedMoEMethod._nvfp4_host_staging_device``; the installer
refuses a native layer, ``_OFFLOAD_CONDITIONAL_REASONS``). ``offload_active()``
is deliberately group-wide, so under offload every NVFP4 MoE layer of every
rank stays on Marlin, the 5090 included (the pre-existing
``--moe-runner-backend marlin`` form of the NF NVFP4 profiles). The native
sm_12x path is therefore taken when no rank of the group offloads experts.

Default ON (``FLLIPER_NVFP4_MOE_PER_ARCH``); an explicit ``marlin`` is never
changed on any card.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

#: Backend values this module returns (``MoeRunnerBackend`` values).
MARLIN = "marlin"
FLASHINFER_CUTLASS = "flashinfer_cutlass"

#: Requested values a rank re-resolves on sm_12x / sm_8x. Everything else
#: (triton, deep_gemm, cutedsl, an explicit cutlass ...) is the decision.
_AUTO_LIKE = ("auto", "")


@dataclass(frozen=True)
class NvFp4MoeChoice:
    backend: str  # a MoeRunnerBackend value
    reason: str
    changed: bool  # differs from the requested value


def checkpoint_has_nvfp4_experts(quant_cfg: Optional[Mapping[str, Any]]) -> bool:
    """Does this ``hf_config.quantization_config`` store routed experts as NVFP4?

    * ``quant_algo == "NVFP4"`` (dealignai export, flat ``modelopt`` config):
      yes -- the ``ignore`` list names what stays BF16 (attention, shared
      expert, router, PLE, vision, MTP), everything else, i.e. ``mlp.experts``,
      is NVFP4.
    * ``MIXED_PRECISION`` (nvidia export): yes iff ``quantized_layers`` lists a
      ``...experts`` entry whose ``quant_algo`` is NVFP4 (the MTP experts of
      that export are ``FP8_BLOCK_SCALES`` and do not count).
    """
    if not quant_cfg:
        return False
    algo = str(quant_cfg.get("quant_algo") or "").upper()
    if algo == "NVFP4":
        return True
    if algo == "MIXED_PRECISION":
        for name, info in (quant_cfg.get("quantized_layers") or {}).items():
            if (
                isinstance(info, Mapping)
                and ".experts" in str(name)
                and not str(name).startswith("mtp.")
                and str(info.get("quant_algo", "")).upper() == "NVFP4"
            ):
                return True
    return False


def resolve_nvfp4_moe_backend(
    capability: Tuple[int, int],
    requested: str,
    *,
    offload_active: bool,
    enabled: bool = True,
) -> NvFp4MoeChoice:
    """The MoE runner backend of one card for an NVFP4-expert checkpoint.

    ``capability``: (major, minor) of the card that computes. ``requested``: the
    ``--moe-runner-backend`` value (``auto`` when the operator named none).
    ``offload_active``: group-wide expert offload (see module docstring).
    """
    req = str(requested or "auto").strip().lower()
    if not enabled:
        return NvFp4MoeChoice(req, "FLLIPER_NVFP4_MOE_PER_ARCH off: requested value kept", False)
    major = int(capability[0])
    if req == MARLIN:
        return NvFp4MoeChoice(MARLIN, "explicit marlin: one layout on every card", False)
    if 8 <= major < 10:
        # sm_80..sm_90: no FP4 tensor cores, no flashinfer FP4 MoE kernel.
        # Marlin W4A16 is the only upstream NVFP4 MoE path there, so an
        # explicit native backend (which would die in create_weights) is
        # replaced as well.
        return NvFp4MoeChoice(
            MARLIN,
            f"sm_{major}{int(capability[1])}: no native FP4 -> Marlin FP4 W4A16 "
            "(weights repacked at load on this rank)",
            req != MARLIN,
        )
    if major == 12:
        if req not in _AUTO_LIKE and req not in ("flashinfer_trtllm", FLASHINFER_CUTLASS):
            return NvFp4MoeChoice(req, "explicit non-default backend kept", False)
        if offload_active:
            return NvFp4MoeChoice(
                MARLIN,
                "sm_12x: expert offload active in the group -> one byte layout "
                "(Marlin) on every rank; the offload half exists for Marlin only",
                req != MARLIN,
            )
        return NvFp4MoeChoice(
            FLASHINFER_CUTLASS,
            "sm_12x: native W4A4 FP4 tensor cores via FlashInfer CUTLASS "
            "(trtllm-gen MoE kernels are sm_100 only)",
            req != FLASHINFER_CUTLASS,
        )
    return NvFp4MoeChoice(req, f"sm_{major}x: requested value kept", False)


def _group_offload_active() -> bool:
    """``offload_active()`` that is conservative on error: unknown means
    Marlin (the layout every offload path supports)."""
    try:
        from flliper.srt.layers.moe.resident_fraction import offload_active

        return bool(offload_active())
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "NVFP4 MoE per-arch: offload_active() failed (%r) -> treating the "
            "group as offloaded (Marlin everywhere)",
            exc,
        )
        return True


def per_arch_enabled() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_NVFP4_MOE_PER_ARCH.get())


def resolve_for_device(requested: str, device_id: Optional[int] = None) -> NvFp4MoeChoice:
    """:func:`resolve_nvfp4_moe_backend` for a real card (current device when
    ``device_id`` is None) and the live group offload state."""
    from flliper.srt.utils.common import get_device_capability

    cap = get_device_capability(device_id)
    if cap is None or cap[0] is None:
        return NvFp4MoeChoice(str(requested or "auto"), "no CUDA capability: kept", False)
    return resolve_nvfp4_moe_backend(
        (int(cap[0]), int(cap[1])),
        requested,
        offload_active=_group_offload_active(),
        enabled=per_arch_enabled(),
    )
