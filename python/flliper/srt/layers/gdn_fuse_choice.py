"""formhp-gdnchoice-1028: which GDN path serves a row count -- the fused kernel (FORMHP-GDN-IN / FORMHP-GDN-OUT) or the unfused production
pair -- decided by timing both on the card, per (stage, shape, rows), the first time an eager call meets that row count.

formb170 A/B on one image: bs6 dense 13.6 ms a round with GDN-IN + GDN-OUT on, 10.9 ms with both off -- +2.7 ms at
48 rows. At 17..64 rows the production in_proj lane is a cutlass / triton W8A8 GEMM (qkvz 41.9 MB: ~27.5 us) and the fused W8A16 GEMV is not
faster (~48.8 us estimated by the 27B line); the self-test proves the bits, not the speed.

Rule (``decide``):
  * rows > ``FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS`` (default 8, bs1 = 1 + 7 draft rows): the unfused pair, always -- the safe default until the
    measured lines justify more. With the calibration on, these row counts are still timed once and logged, so the cap can be raised on data.
  * rows <= the cap, calibration on (``FLLIPER_FORMHP_GDN_FUSE_CALIB``, default on): the faster of the two by the cold graph timer (the
    autotuner's: CUDA events, L2 flushed before each call); a timing failure keeps the pair.
  * no measurement possible (calibration off, a capture, no CUDA): the cap alone.
One line per decision: ``FORMHP-GDN-FUSE-CALIB stage=<in|out> rows=<r> shape=<..> fused=<us> pair=<us> faster=<..> cap=<c> -> <fused|pair>``.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class GdnFuseChoice:
    """Decisions per (stage, shape key, rows) and the measured times behind them."""

    decisions: Dict[tuple, bool] = {}
    times: Dict[tuple, Tuple[float, float]] = {}


def _env(name: str, default):
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return default


def max_rows() -> int:
    return int(_env("FLLIPER_FORMHP_GDN_FUSE_MAX_ROWS", 8))


def calib_on() -> bool:
    return bool(_env("FLLIPER_FORMHP_GDN_FUSE_CALIB", True))


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def decide(stage: str, key: tuple, rows: int, fused_fn: Callable[[], object], pair_fn: Callable[[], object], device=None, *,
           can_time: Optional[bool] = None, timer: Optional[Callable[[Callable[[], object]], float]] = None, timing: str = "") -> bool:
    """True = run the fused kernel for this call. ``fused_fn`` / ``pair_fn`` each perform one call of their path on the live inputs (the
    timer runs them in a graph; their outputs are discarded). ``can_time`` / ``timer`` default to "eager CUDA" / the autotuner's cold timer."""
    cap = max_rows()
    k = (stage, tuple(key), int(rows))
    got = GdnFuseChoice.decisions.get(k)
    if got is not None:
        return got
    if can_time is None:
        can_time = (not _capturing()) and device is not None and getattr(device, "type", "cpu") == "cuda"
    if not calib_on() or not can_time:
        return rows <= cap  # not cached: a later eager call may still measure
    if timer is None:
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at

        timer, timing = at.timer_for(device)
    try:
        t_f = float(timer(fused_fn))
        t_p = float(timer(pair_fn))
        faster = "fused" if t_f < t_p else "pair"
        why = ""
    except Exception as exc:  # noqa: BLE001 -- the measurement is an optimisation: a failure keeps the pair
        t_f = t_p = float("nan")
        faster, why = "pair", f" (timing failed: {type(exc).__name__}: {str(exc)[:120]})"
    dec = faster == "fused" and rows <= cap
    GdnFuseChoice.decisions[k] = dec
    GdnFuseChoice.times[k] = (t_f, t_p)
    logger.info("FORMHP-GDN-FUSE-CALIB stage=%s rows=%d shape=%s fused=%.1fus pair=%.1fus faster=%s cap=%d timing=%s -> %s%s",
                stage, rows, "x".join(str(int(v)) for v in key), t_f, t_p, faster, cap, timing or "-", "fused" if dec else "pair", why)
    return dec
