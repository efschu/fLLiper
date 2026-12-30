# SPDX-License-Identifier: Apache-2.0
"""Packages the server does without until a start picks a way that needs one. The image leaves most of them out: the licence of nvidia-cutlass-dsl does not allow to pass it on, two others need it, the
rest runs on none of the supported cards. A start that needs a missing one says so before the first rank starts, in one sentence: the package, what asked for it, what happens without it, how to install
it. Where there is a slower way it is a warning, else the start is refused."""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Package:
    module: str                      # what the code imports
    requirement: str                 # what installs it; the same words stand in pyproject.toml


CUTLASS = Package("cutlass", "nvidia-cutlass-dsl[cu13]==4.7.1")
FLASH_ATTN = Package("flash_attn", "flash-attn-4==4.0.0b32")
QUACK = Package("quack", "quack-kernels>=0.6.5")
CUDNN = Package("cudnn", "nvidia-cudnn-frontend")
DEEP_GEMM = Package("deep_gemm", "sgl-deep-gemm==0.1.4.post1")
TOKENSPEED = Package("tokenspeed_mla", "tokenspeed_mla==0.1.7")
TILELANG = Package("tilelang", "tilelang==0.1.11")

#: a setting's value -> what computes it
_NEEDS: Dict[str, Tuple[Package, ...]] = {
    "cutedsl": (CUTLASS,), "cutedsl_mla": (CUTLASS,), "flashinfer_cutedsl": (CUTLASS,), "fa4": (FLASH_ATTN, CUTLASS), "flashinfer_cudnn": (CUDNN,), "tokenspeed_mla": (TOKENSPEED,),
    "deep_gemm": (DEEP_GEMM,), "deepgemm": (DEEP_GEMM,),
}
#: the settings that pick a way, and their names on the command line
_SETTINGS = {
    "attention_backend": "--attention-backend", "prefill_attention_backend": "--prefill-attention-backend", "decode_attention_backend": "--decode-attention-backend",
    "mm_attention_backend": "--mm-attention-backend", "speculative_draft_attention_backend": "--speculative-draft-attention-backend", "linear_attn_backend": "--linear-attn-backend",
    "linear_attn_decode_backend": "--linear-attn-decode-backend", "linear_attn_prefill_backend": "--linear-attn-prefill-backend", "moe_runner_backend": "--moe-runner-backend",
    "speculative_moe_runner_backend": "--speculative-moe-runner-backend", "fp8_gemm_runner_backend": "--fp8-gemm-backend", "fp4_gemm_runner_backend": "--fp4-gemm-backend",
    "bf16_gemm_backend": "--bf16-gemm-backend", "dsa_paged_mqa_logits_backend": "--dsa-paged-mqa-logits-backend",
}


def have(package: Package) -> bool:
    try:
        return importlib.util.find_spec(package.module) is not None
    except (ImportError, ValueError):                      # (ValueError: a stand-in in sys.modules without a spec)
        return False


def _sentence(packages: Sequence[Package], who: str, without: str) -> str:
    return f"{' and '.join(p.module for p in packages)} {'is' if len(packages) == 1 else 'are'} not installed, {who}. {without} pip install " + " ".join(f"'{p.requirement}'" for p in packages)


def missing_for(args: Any) -> List[str]:
    """What this start picked and cannot compute, a sentence each."""
    out = []
    for field, flag in _SETTINGS.items():
        value = getattr(args, field, None)
        needs = _NEEDS.get(value, ()) if isinstance(value, str) else ()
        if value == "cutedsl" and field.startswith("linear_attn"):
            needs = (CUTLASS, QUACK)
        gone = [p for p in needs if not have(p)]
        if gone:
            out.append(_sentence(gone, f"and {flag} {value} computes with {'it' if len(gone) == 1 else 'them'}", "Choose another backend, or install:"))
    return out


def slow_for(hf_config: Any) -> List[str]:
    """What this model computes a slower way, a sentence each."""
    from flliper.srt.layers.attention.qsa.config import is_qwen_qsa

    if hf_config is None or not is_qwen_qsa(hf_config) or have(TILELANG):
        return []
    return [_sentence([TILELANG], "and this model picks with it what it reads of the text before (QSA)", "torch does it now: the answers stay right, but long prompts take longer and more of the card's memory. To install it:")]


def check(args: Any) -> None:
    """Called once a start, before its first rank."""
    gone = missing_for(args)
    if gone:
        raise ValueError("this start asks for what is not installed: " + " | ".join(gone))
    for text in slow_for(getattr(getattr(args, "model_config", None), "hf_config", None)):
        logger.warning("OPTIONAL-PACKAGES %s", text)
