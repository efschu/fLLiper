# SPDX-License-Identifier: Apache-2.0
"""formhp-xwincredit-1109: FEATURE-EFFECT xwin-credit-devcollect -- does the per-seat request-slot credit across the device collect prevent
overwrites, and what does it cost?

Background: with S-E5 DEVCOLLECT a collected chunk is only QUEUED on the seat chains, so the old rule "collected =
the request slot is free" let the host put into the slot of the slowest seat (230v7x9, V100 rank 4: ``request header (seq 2408224, chunk 0) ... expected
seq 2408223 chunk 4``). The credit orders such a put on the card behind the seat's own link of the slot's last occupant.

Metric per round with a credit decision: ``overwrites_prevented`` (edges queued while the seat's slot was still unread at queue time: an upper bound of
the overwrites the old rule allowed -- the blocking path's consumed-word spin may have delayed some of them anyway). Booked also: the
checks, the device edges queued, the host-side releases, and per seat how often it was the one held (``held_by_seat``: the slowest seat). Acceptance
of the feature is not this number but ZERO ``V100PeerError`` / ``FormhpHeaderMismatch`` per boot with the line present; a boot where it prevents
nothing is a boot where no seat lagged a chunk (said so, never a failure). Switch ``FLLIPER_FORMHP_XWIN_CREDIT_EFFECT`` (default on); the credit
itself has no switch (it is a correctness rule, always on with DEVCOLLECT)."""

from __future__ import annotations

import logging
import os
from typing import Dict, Tuple

from flliper.srt import feature_effect as fe

logger = logging.getLogger(__name__)

NAME = "xwin-credit-devcollect"


def enabled() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_XWIN_CREDIT_EFFECT", "1")).strip().lower() not in ("0", "false", "no", "off")


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    rounds = len(f.samples.get("metric", []))
    prevented = int(c.get("overwrites_prevented", 0))
    extra = (f"rounds={rounds} checked={int(c.get('checked', 0))} dev_ordered={int(c.get('dev_ordered', 0))} read_known={int(c.get('read_known', 0))} "
             f"host_checked={int(c.get('host_checked', 0))} overwrites_prevented={prevented}")
    seats = sorted((k[len("held_seat"):], int(v)) for k, v in c.items() if k.startswith("held_seat"))
    if seats:
        extra += " held_by_seat={" + ",".join(f"{s}:{n}" for s, n in seats) + "}"
    if prevented:
        return "OK", f"{prevented} overwrite(s) of an unread request slot prevented in {rounds} round(s)", extra
    return "OK", f"no seat lagged a chunk behind the next put in {rounds} round(s) (nothing to prevent)", extra


def _reg() -> None:
    fe.register(NAME, "overwrites_prevented_per_round", 0.0, None,
                cost="one_dict_store_per_link_+_one_event_wait_on_the_put_stream_per_ordered_put_(no_host_spin_no_poll)",
                lower_is_better=True, physics_src="a put waits for the slowest seat's read of the slot's last occupant (its DEVCOLLECT link)",
                verdict_fn=_verdict)


def note_round(d: Dict[str, int], held: Dict[int, int]) -> None:
    """One round's deltas (``checked`` / ``dev_ordered`` / ``read_known`` / ``host_checked`` / ``overwrites_prevented``) and the per-seat holds."""
    if not enabled():
        return
    try:
        _reg()
        fe.observe(NAME, float(d.get("overwrites_prevented", 0)))
        for k, v in d.items():
            if v:
                fe.count(NAME, k, float(v))
        for seat, n in held.items():
            if n:
                fe.count(NAME, f"held_seat{seat}", float(n))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        logger.debug("xwin credit effect", exc_info=True)
