# SPDX-License-Identifier: Apache-2.0
"""formhp-yarnstages-1101: YaRN in stages per request (switch at a stage crossing by a
re-prefill; draft).

ONE cos/sin cache holds a block per stage f = 1 .. S: block f covers positions 0 .. original * f - 1 at YaRN factor f, and sits at row
offset ``OFF[f] = original * (1 + 2 + ... + (f - 1))``. A request of stage f reads its rows by adding ``OFF[f]`` to its mRoPE positions
(forward_batch_info builds them; nothing else reads them for RoPE), so the gather, the triton kernel, the CUDA graph's static buffers
and the QSA indexer's rope matrix stay as they are -- only the values of the positions change. Block 1 carries EXACTLY the unscaled
rope's frequencies (``MRotaryEmbedding``'s base form, no YaRN arithmetic): a request below ``original`` computes bit-identically to a
boot without YaRN. Blocks f >= 2 are ``YaRNScalingMRotaryEmbedding``'s rows at factor f (same inv_freq formula, same mscale).

Every row goes through ``_build_cos_sin_rows`` -- the eager build, the growth path and the lazy fill (lazy_cos_sin_cache) alike; that
builder clamps each block's span itself and continues each block's arange, so lazy windows and eager rows are bit-for-bit the same. The
lazy fill (base._ensure_cos_sin_cache_length) commits one contiguous window [filled, min(capacity, max(needed+1, filled+chunk))) per
step: the window end comes from the HOST bound (seq_lens max plus the stage offset, model_runner), so the MiB a stage crossing commits
is determined BEFORE the write. Entering stage f commits EVERY lower block in full plus block f's reached depth -- a stage-1-only boot
touches block 1 (~64 MiB at rotary_dim 64 fp32); jumps: stage 2 about 192 MiB total, stage 3 about 384 MiB, stage 4 about 640 MiB
(a jump straight to stage 4 pays blocks 1-3 whole, ~320 MiB, plus block 4). Since 24d7044fe the unfilled tail is host-preferred
(PREFERRED_LOCATION=CPU): written rows live in HOST memory and are read over PCIe; rows past the window are never written at all.
"""

from __future__ import annotations

import logging
import math
import os
from typing import List, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.rotary_embedding.lazy_cos_sin_cache import register_lazy_safe
from flliper.srt.layers.rotary_embedding.mrope import YaRNScalingMRotaryEmbedding
from flliper.srt.layers.rotary_embedding.yarn import yarn_get_mscale_simple

logger = logging.getLogger(__name__)


#: formhp-yarnstages-1101 (C): the geometry of the staged rotary this process built (one model per process; the draft keeps its rope).
#: None = no staged rotary -> no request gets an offset.
_ACTIVE = {"original": None, "stages": None}
#: formhp-yarnstages-1101 fix (3): the lookahead, FIXED at the first call. The cache is built from it and every crossing check
#: must use the SAME value -- building the rows with one lookahead and checking the crossings with another shifts the block ends.
_LA_CACHE = {"v": None}


def spec_lookahead() -> int:
    """formhp-yarnstages-1101 fix (3): rows a stage block must cover PAST the length a request has reached.

    ``crossing_indices`` reads the CURRENT length (origin + output ids); a DFlash verify step writes
    ``draft tokens * (1 + Overlap)`` further positions in one go, so checking the bare length lets a
    verify land on the next block's rows before the crossing was noticed. The lookahead covers the
    widest single-step write; ``FLLIPER_FORMHP_YARN_LOOKAHEAD`` overrides the derived value.

    Derived ONCE (first call -- the staged rotary's cache construction, which runs after the server args exist) and kept for
    the whole process: block widths, the top-block top-up and the crossing checks all read this one figure.
    """
    if _LA_CACHE["v"] is None:
        value = 8  # the margin alone: enough for one verify step without draft-size knowledge
        via = "fallback-margin"
        raw = os.environ.get("FLLIPER_FORMHP_YARN_LOOKAHEAD")
        if raw is not None and str(raw).strip():
            try:
                value = max(0, int(float(raw)))
                via = "env-overrides"
            except (TypeError, ValueError):
                pass  # a broken override must not disable the lookahead itself
        else:
            try:
                from flliper.srt.runtime_context import get_server_args

                value = int(get_server_args().speculative_num_draft_tokens or 0) * 2 + 8  # draft * (1 + Overlap=1) + margin
                via = "server_args"
            except Exception:  # noqa: BLE001 -- no server args yet (early unit tests): the margin alone
                pass
        _LA_CACHE["v"] = value
        # Review 1101: log the fixed figure once (it is frozen for the whole process from here on),
        # and say loudly when even the server args were unavailable -- the bare margin 8 is the
        # weakest lookahead and hides a mis-ordered cache construction.
        logger.info("formhp-yarnstages: spec lookahead fixed at %d (%s)", value, via)
        if via == "fallback-margin":
            logger.warning(
                "formhp-yarnstages: lookahead fell back to the bare margin 8 (no server args readable at cache-build time)"
            )
    return int(_LA_CACHE["v"])


def active_geometry():
    """(original, stages) of the staged rotary this process built, or None."""
    if _ACTIVE["original"] is None:
        return None
    return int(_ACTIVE["original"]), int(_ACTIVE["stages"])


def stage_angles(stage: int) -> Optional[Tuple[Tuple[float, ...], float]]:
    """(406) (inverse frequencies as fp32 values, attention scale) of stage ``stage`` of this process's staged rotary; None when the process
    built none or not that stage. Stage 1 = the unscaled RoPE, scale 1.0."""
    a = (_ACTIVE.get("angles") or {}).get(max(1, int(stage or 1)))
    return None if a is None else (tuple(a[0]), float(a[1]))


def request_offsets(rope_stages) -> Optional[List[int]]:
    """Per request the row offset its mRoPE positions get, or None when no staged rotary is active or every request is stage 1 (the
    callers then build the positions exactly as before)."""
    geo = active_geometry()
    if geo is None or not rope_stages:
        return None
    offs = offsets_for(rope_stages, geo[0], geo[1])
    return offs if any(offs) else None


def stage_offsets(original: int, stages: int) -> List[int]:
    """Row offset of each stage's block, index = stage (index 0 unused, = 0)."""
    out = [0, 0]
    for f in range(1, int(stages)):
        out.append(out[-1] + int(original) * f)
    return out


def stage_for_length(tokens: int, original: int, stages: int) -> int:
    """The stage a request of ``tokens`` positions needs: 1 up to ``original``, f up to ``original * f``, capped at ``stages``."""
    return max(1, min(int(stages), int(math.ceil(max(1, int(tokens)) / float(original)))))


@register_lazy_safe
class StagedYaRNMRotaryEmbedding(YaRNScalingMRotaryEmbedding):
    """MRoPE with one YaRN block per stage (factor 1 .. ``stages``) in one cache; see the module doc."""

    def __init__(self, head_size: int, rotary_dim: int, max_position_embeddings: int, base: int, is_neox_style: bool,
                 scaling_factor: float, dtype: torch.dtype, *, mrope_section: Optional[List[int]] = None,
                 mrope_interleaved: bool = False, extrapolation_factor: float = 1, attn_factor: float = 1, beta_fast: int = 32,
                 beta_slow: int = 1, truncate: bool = True) -> None:
        self.stages = max(1, int(math.ceil(float(scaling_factor))))
        self.stage_original = int(max_position_embeddings)
        self.stage_offsets = stage_offsets(self.stage_original, self.stages)
        _ACTIVE["original"], _ACTIVE["stages"] = self.stage_original, self.stages
        super().__init__(head_size, rotary_dim, max_position_embeddings, base, is_neox_style, float(self.stages), dtype,
                         mrope_section=mrope_section, mrope_interleaved=mrope_interleaved,
                         extrapolation_factor=extrapolation_factor, attn_factor=attn_factor, beta_fast=beta_fast,
                         beta_slow=beta_slow, truncate=truncate)
        # formhp-pf2b-yarnstage-1130 (406): the ANGLES of every stage, as plain numbers -- what a card without this cache needs to compute a
        # stage's RoPE itself (a V100's PF2b stage: inverse frequencies + the attention scale the rows carry; ``stage_angles``). The fp32 values
        # of ``_stage_inv_freq`` / ``_stage_mscale``, the very numbers ``_stage_rows`` multiplies.
        _ACTIVE["rotary_dim"] = int(self.rotary_dim)
        _ACTIVE["angles"] = {f: (tuple(float(x) for x in self._stage_inv_freq(f).to(torch.float32).tolist()),
                                 float(torch.tensor(self._stage_mscale(f), dtype=torch.float32).item()))
                             for f in range(1, self.stages + 1)}

    # -- the cache layout ----------------------------------------------------------------------------------------------------------
    def _cos_sin_cache_rows(self) -> int:
        # fix (3): the TOP block carries the spec lookahead on top of its width, so the widest
        # single verify step still reads inside the cache instead of past its last row. Lower
        # blocks keep their exact width: a lower stage's lookahead rows are covered by its next
        # block after the early crossing (see crossing_indices).
        return int(self.stage_offsets[self.stages] + self.stage_original * self.stages + spec_lookahead())

    # LOW #9 (review 1102): no own _ensure_cos_sin_cache_length. The base lazy fill writes the contiguous window
    # [filled, min(capacity, max(needed+1, filled+chunk))) -- its end is the HOST bound (seq_lens max plus the stage
    # offset, model_runner._ensure_rope_cache_for_batch), so the committed MiB per step is booked before the write --
    # and _build_cos_sin_rows already splits that window per block (each block keeps its arange, the 1-ulp rule of
    # fix (5)). A per-block cursor here would compute the very same rows: redundant state, no different bytes.

    def _stage_inv_freq(self, f: int) -> torch.Tensor:
        if f == 1:  # the unscaled rope, bit for bit (RotaryEmbedding._compute_inv_freq(base))
            return 1.0 / (self.base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim))
        return self._compute_inv_freq(float(f))

    def _stage_mscale(self, f: int) -> float:
        if f == 1:
            return 1.0
        return float(yarn_get_mscale_simple(float(f)) * self.attn_factor)

    def _build_cos_sin_rows(self, start: int, end: int, *, device: Optional[torch.device] = None,
                            dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        # fix (5), documented choice: the lazy fill extends this cache as a PREFIX of rows
        # (lazy_cos_sin_cache hands one contiguous [start, end) span to the managed buffer, see
        # base.py's _ensure_cos_sin_cache_length). Per-block row counts are therefore not a thing
        # here: each block keeps its fixed width and only the TOP block widens by the lookahead.
        # That is enough -- a staged read addresses OFF[f] + t with t < stage_original * f, so it
        # never reaches past the end of its own block, and every earlier block is filled first.
        #
        # The extension rows of the top block are computed as their OWN chunk (t continuing the
        # block's arange), never inside the block's own einsum: einsum over an arange of another
        # length moves the base rows by an ulp, and the block's promise is bit-for-bit equality
        # with the standalone YaRN-f module (verified by test_yarn_staged_1101 on this rig).
        parts = []
        for f in range(1, self.stages + 1):
            lo = self.stage_offsets[f]
            n = self.stage_original * f
            a, b = max(int(start), lo), min(int(end), lo + n)
            if a >= b:
                continue
            parts.append(self._stage_rows(f, a - lo, b - lo, device))
        # fix (3): the top block's lookahead rows (positions stage_original * stages and a bit
        # further) -- appended after the block's own width, covering one verify step. The t of
        # those rows continues the block's own arange, so the frequencies match the block.
        la = spec_lookahead()
        top = self.stages
        off_top = self.stage_offsets[top]
        width = self.stage_original * top
        a2, b2 = max(int(start), off_top + width), min(int(end), off_top + width + la)
        if a2 < b2:
            parts.append(self._stage_rows(top, a2 - off_top, b2 - off_top, device))
        if not parts:
            inv = self._stage_inv_freq(1)
            return torch.empty((0, self.rotary_dim), dtype=dtype or inv.dtype, device=device or inv.device)
        rows = torch.cat(parts, dim=0)
        return rows if dtype is None else rows.to(dtype=dtype)

    def _stage_rows(self, f: int, t_start: int, t_end: int, device: Optional[torch.device]) -> torch.Tensor:
        """Rows of stage block ``f`` for the position stretch ``t_start..t_end`` of that block."""
        inv = self._stage_inv_freq(f)
        if device is not None:
            inv = inv.to(device=device)
        t = torch.arange(int(t_start), int(t_end), dtype=inv.dtype, device=inv.device)
        freqs = torch.einsum("i,j->ij", t, inv)
        m = self._stage_mscale(f)
        return torch.cat((freqs.cos() * m, freqs.sin() * m), dim=-1)

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        return self._build_cos_sin_rows(0, self._cos_sin_cache_rows())

    # -- what a request adds to its positions ----------------------------------------------------------------------------------------
    def offset_for_stage(self, stage: int) -> int:
        return int(self.stage_offsets[max(1, min(self.stages, int(stage)))])

    def stage_for_length(self, tokens: int) -> int:
        return stage_for_length(tokens, self.stage_original, self.stages)


def stage_extra_key(base: Optional[str], stage: int) -> Optional[str]:
    """formhp-yarnstages-1101 (B): the prefix-cache namespace of a request at ``stage`` -- stage 1 keeps the key exactly as it was (a
    stage-1 request shares every cache entry with a boot without stages); stage f >= 2 appends ``|rope{f}`` (keys rotated with another
    factor are never shared)."""
    if int(stage) <= 1:
        return base
    return (base or "") + f"|rope{int(stage)}"


def set_request_stage(req, stage: int) -> None:
    """Set ``req.rope_stage`` and its prefix-cache key (``req.extra_key``) from the base key remembered at its first stage."""
    if not hasattr(req, "_rope_base_key"):
        req._rope_base_key = getattr(req, "extra_key", None)
    req.rope_stage = int(stage)
    req.extra_key = stage_extra_key(req._rope_base_key, int(stage))
    req._rope_cross_due = False   # formhp-yarnstage-run-1108: a crossing a RUN flagged is done with the stage change


def init_request_stage(req, prompt_tokens: int) -> None:
    """At a request's birth: its stage from its prompt length when a staged rotary is active; otherwise stage 1, key untouched.

    Fix (3): the birth stage is priced for the prompt PLUS the spec lookahead (and a later decode
    stretch keeps its own margin through ``crossing_indices``), so a prompt sitting exactly on a
    block boundary does not need a second re-prefill on its very first verify step.
    """
    geo = active_geometry()
    if geo is None:
        req.rope_stage = 1
        return
    set_request_stage(req, stage_for_length(prompt_tokens + spec_lookahead(), geo[0], geo[1]))


def crossing_indices(reqs) -> List[int]:
    """formhp-yarnstages-1101 (D): the running requests whose next position leaves their stage block (length >= stage x original,
    below the top stage): they are re-prefilled one stage up. [] when no staged rotary is active."""
    geo = active_geometry()
    if geo is None:
        return []
    original, stages = geo
    la = spec_lookahead()
    out = []
    for i, r in enumerate(reqs):
        st = int(getattr(r, "rope_stage", 1) or 1)
        if st >= stages:
            continue
        try:
            if r.finished():
                continue
        except Exception:  # noqa: BLE001
            pass
        n = len(getattr(r, "origin_input_ids", None) or ()) + len(getattr(r, "output_ids", None) or ())
        # fix (3): fire one draft-window EARLY so the verify's lookahead rows are inside the block
        # that was selected at the crossing, not past its last row
        # formhp-yarnstage-run-1108: a RUN that saw the row at its in-RUN crossing threshold (formhp_yarn_run: block end - cross margin) but
        # ended before its leave switch flags it -- crossed here at once, never left to run on to the block end in Python rounds
        if n + la >= st * original or getattr(r, "_rope_cross_due", False):
            out.append(i)
    return out


def offsets_for(stages_of_requests: Sequence[int], original: int, stages: int) -> List[int]:
    """Per request the row offset its positions get (stage 1 / unknown = 0)."""
    off = stage_offsets(original, stages)
    return [int(off[max(1, min(int(stages), int(s or 1)))]) for s in stages_of_requests]
