# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5b-1113 (PF5b): the planner's stage price learns from the boot's MEASURED stage episodes.

Why: the planner prices the pipeline against PF2a from seed / live rates (``formhp_pf2b_stages``); on the logs of 13.11. its verdict is pf2a in 39-59 of 35-66 plans per boot
and the forced E4 episodes were priced -22.6 % / -0.2 % / -31.7 % (FORMHP-PF2B-FORCED lines, boot 7e0ea0eb40) -- and NO stage pass has ever been measured. PF5a (formhp_pf2b_gain) now prints, per stage episode
that ran, the measured gain against today's rounds next to the planner's own gain. This module closes the loop: ``R = (1 + measured gain) / (1 + planned gain)`` per measured episode (a ratio of two ratios, so a
common error of both prices -- the seeds are ~1.65 x too optimistic for PF2a AND for the stages -- cancels), kept for the boot, and the planner's verdict test reads the calibrated gain
``(1 + gain) * R - 1`` against MIN_GAIN. Stage episodes that run slower than priced stop being chosen; faster ones are chosen at sizes the seed price refused.

Not a model: no new rate, no fit -- only the measured ratio. Shrunk toward 1 while few episodes are measured (weight n / (n + SHRINK_N)), clipped to ``CLIP``, geometric mean of the newest ``KEEP``.
Only episodes with a MEASURED baseline (today's rounds near the pass size, coverage >= MIN_COVER) count -- never the planner's own figure standing in for today's. A forced test episode counts like
a natural one (it is the only way the first measurement can exist). The raw ``StagePlan.gain`` / ``tok_s`` stay UNcalibrated (the PIPE line's gain_planned must stay the raw price or the loop would chase
itself); only the verdict reads R, and the reason / plan line name it. The prefilter memo's signature carries the factor's bucket (a verdict that moved with R is never answered from an old bracket).

Switch ``FLLIPER_FORMHP_PF2B_CALIB`` (default ON; 0 = R is 1.0, the verdict as before). FEATURE-EFFECT ``pf2b-calib``."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-CALIB"
ENV = "FLLIPER_FORMHP_PF2B_CALIB"
NAME = "pf2b-calib"
KEEP = 16
SHRINK_N = 2.0
CLIP = (0.5, 1.5)
MIN_COVER = 0.5
#: a single sample's ratio is clipped before it enters the mean (a broken measurement must not move the factor beyond the clip alone)
SAMPLE_CLIP = (0.2, 3.0)

_LOCK = threading.Lock()
_ST: Dict[str, Any] = {}


def _fresh() -> Dict[str, Any]:
    return {"logr": [], "refused": 0, "on_said": False}


_ST.update(_fresh())


def reset_for_tests() -> None:
    with _LOCK:
        _ST.clear()
        _ST.update(_fresh())


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note(figs: Dict[str, Any], episode: Any = "?") -> str:
    """Book one measured stage episode (the figures :func:`formhp_pf2b_gain.pipe_line` returned). Returns why it did not count ("" = it did). Never raises."""
    if not enabled():
        return "switch off"
    try:
        gm, gp = float(figs.get("gain", float("nan"))), float(figs.get("gain_planned", float("nan")))
        src, cover = str(figs.get("src", "-")), float(figs.get("cover", 0.0) or 0.0)
        why = ""
        if gm != gm:
            why = "no measured gain (no baseline near the pass sizes)"
        elif gp != gp:
            why = "no planned gain on the plan"
        elif not src.startswith("near"):
            why = f"baseline source {src}"
        elif cover < MIN_COVER:
            why = f"baseline covers {cover:.2f} of the rows (< {MIN_COVER:.2f})"
        elif 1.0 + gp <= 0.0 or 1.0 + gm <= 0.0:
            why = "a gain at or below -100 %"
        if why:
            with _LOCK:
                _ST["refused"] += 1
            logger.info("%s episode=%s not counted: %s", MARK, episode, why)
            return why
        r = min(SAMPLE_CLIP[1], max(SAMPLE_CLIP[0], (1.0 + gm) / (1.0 + gp)))
        with _LOCK:
            _ST["logr"].append(math.log(r))
            del _ST["logr"][:-KEEP]
            n = len(_ST["logr"])
        f = factor()
        logger.info("%s episode=%s measured_gain=%+.1f%% planned_gain=%+.1f%% ratio=%.3f -> factor=%.3f over n=%d (the planner's verdict reads (1+gain)*factor-1 against MIN_GAIN)",
                    MARK, episode, 100.0 * gm, 100.0 * gp, r, f, n)
        try:
            from flliper.srt import feature_effect as fe

            fe.register(NAME, "stage_price_factor", 1.0, None, cost="instrument_only", lower_is_better=False, physics_src="measured_stage_over_planned")
            fe.observe(NAME, f)
            fe.count(NAME, "samples")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return ""
    except Exception:  # noqa: BLE001 -- an instrument
        return "error"


def samples() -> int:
    with _LOCK:
        return len(_ST["logr"])


def factor() -> float:
    """The calibration factor R the verdict multiplies ``1 + gain`` with: 1.0 without a sample or with the switch off."""
    if not enabled():
        return 1.0
    with _LOCK:
        lr = list(_ST["logr"])
    if not lr:
        return 1.0
    w = len(lr) / (len(lr) + SHRINK_N)
    return min(CLIP[1], max(CLIP[0], math.exp(w * sum(lr) / len(lr))))


def bucket() -> int:
    """The factor in 5 % buckets (the prefilter memo's signature)."""
    return int(round(math.log(factor()) / math.log(1.05)))


def calibrated_gain(gain: float) -> float:
    return (1.0 + float(gain)) * factor() - 1.0


def describe() -> str:
    n = samples()
    return "-" if n == 0 else f"{factor():.3f}(n={n})"
