# SPDX-License-Identifier: Apache-2.0
"""formhp-dcgate-1109: FEATURE-EFFECT se5-dcgate -- does the device collect run where it saves host time?

The device collect (DEVCOLLECT, S-E5) is chosen ONCE per prefill pass by the pass's width (``formhp_exchange.FormhpExchangeV2._dc_pass_route``):
``rows >= FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS`` -> device, below -> the ready-order host collect of 7w5. The threshold is the measured
break-even (``devtools/dcgate_breakeven.py``: PREFILLCLOCK ``collect_ms`` of the 7w5 boots against the 7xa / 7xb2 boots, per width class).

This line says per window what the gate did: the passes per way (``passes_dev`` / ``passes_host``), the host collect ms per way (``dev_ms`` =
collect_ms + the round end's block, ``host_ms`` = collect_ms) and the milliseconds saved against the OTHER way. The other way's cost of a pass
is not measurable live (the pass ran one way only), so it is the PRIOR of the same width class from the measurement above: a device pass is
credited ``PRIOR_HOST_MS(rows) - dev_ms``, a host pass ``PRIOR_DEV_MS(rows) - host_ms`` -- a pass that ran the way the gate chose and cost less than
the other way's prior saved that difference; a negative sum says the gate chose the dearer way on this boot (verdict HARM, with the reason).

Metric (main): ``saved_ms`` per pass (higher is better). Switch ``FLLIPER_FORMHP_SE5_EFFECT`` (shared with se5-devcollect, default on).
Never raises into the pass."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Sequence, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "se5-dcgate"

#: (class upper edge in rows, p50 collect_ms) -- the host collect (7w5-alt + 7w5-neu boots, 09.11.) and the device collect (7xa-alt, 7xa-neu, 7xb2),
#: ``python3 -I devtools/dcgate_breakeven.py --prior`` (class = rows in (previous edge, edge]; beyond the last edge the last class holds)
PRIOR_HOST_MS: Tuple[Tuple[int, float], ...] = ((64, 44.5), (128, 31.8), (192, 38.1), (256, 36.7), (320, 34.5), (384, 36.3), (448, 39.1), (512, 40.5),
                                                (640, 46.9), (768, 53.7), (1024, 72.4), (1280, 99.4), (1536, 148.2), (2048, 212.2), (3072, 288.4),
                                                (4096, 451.4), (8192, 340.3), (16384, 581.6))
PRIOR_DEV_MS: Tuple[Tuple[int, float], ...] = ((64, 49.0), (128, 50.1), (192, 50.9), (256, 51.0), (320, 52.1), (384, 53.0), (448, 50.9), (512, 50.1),
                                               (640, 49.4), (768, 51.1), (1024, 50.0), (1280, 50.0), (1536, 50.7), (2048, 50.3), (3072, 102.5),
                                               (4096, 95.4), (8192, 179.1), (16384, 352.2))


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_SE5_EFFECT", "1")).strip().lower() not in ("0", "false", "no", "off")


def min_rows_setting() -> int:
    """The gate's threshold now (FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS; -1 = unreadable)."""
    try:
        from flliper.srt.environ import envs

        return int(envs.FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS.get())
    except Exception:  # noqa: BLE001
        return -1


def prior_ms(table: Sequence[Tuple[int, float]], rows: int) -> float:
    """The prior collect ms of the width class holding ``rows``."""
    for edge, ms in table:
        if rows <= edge:
            return ms
    return table[-1][1]


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    p = lambda k: fe.fmt(fe.pct(f.samples.get(k, []), 0.5))  # noqa: E731
    pd, ph = int(c.get("passes_dev", 0)), int(c.get("passes_host", 0))
    saved = float(c.get("saved_ms_sum", 0.0))
    thr = min_rows_setting()
    extra = (f"passes_dev={pd} passes_host={ph} dev_ms_p50={p('dev_ms')} host_ms_p50={p('host_ms')} saved_ms_sum={saved:.1f} "
             f"saved_ms_dev={float(c.get('saved_ms_dev', 0.0)):.1f} saved_ms_host={float(c.get('saved_ms_host', 0.0)):.1f} min_rows={thr}")
    if pd + ph == 0:
        return "OK", "no_pass_in_the_window", extra
    if saved < 0:
        return "HARM", f"the_chosen_way_cost_{-saved:.0f}_ms_more_than_the_other_way's_prior", extra
    return "OK", f"{saved:.0f}_ms_saved_against_the_other_way's_prior", extra


def _reg() -> None:
    fe.register(NAME, "saved_ms_per_pass", 0.0, None,
                cost="one_env_read_and_one_dict_store_per_pass", lower_is_better=False,
                physics_src="the other way's cost of the pass is its prior (devtools/dcgate_breakeven.py), not a bound", verdict_fn=_verdict)


def note_pass(rows: int, device: bool, collect_ms: float, end_wait_ms: float = 0.0) -> Optional[float]:
    """One prefill pass at its PREFILLCLOCK end. ``device`` = the way the pass ran; ``collect_ms`` = PREFILLCLOCK collect_ms; ``end_wait_ms`` =
    the device round end's block (0 for the host way). Returns the pass's saved ms (None = not booked)."""
    if not enabled():
        return None
    try:
        _reg()
        rows = int(rows)
        if device:
            cost = float(collect_ms) + float(end_wait_ms)
            saved = prior_ms(PRIOR_HOST_MS, rows) - cost
            way = "dev"
        else:
            cost = float(collect_ms)
            saved = prior_ms(PRIOR_DEV_MS, rows) - cost
            way = "host"
        fe.observe(NAME, saved)
        fe.observe(NAME, cost, key=f"{way}_ms")
        fe.count(NAME, f"passes_{way}")
        fe.count(NAME, "saved_ms_sum", saved)
        fe.count(NAME, f"saved_ms_{way}", saved)
        return saved
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        logger.debug("dcgate effect", exc_info=True)
    return None
