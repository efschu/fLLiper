"""formhp-roomread-1102 (T2): WHERE the chunk room's grow/shrink time goes -- per chunk of one
prompt read, or per prompt read -- measured in the boot, not argued from one hour of log.

THE QUESTION. Strand 5 (boot 145213, scheduler thread): 40 s/h of KV-elastic grow/shrink for the chunk room
(235 grow, mean 112 ms; 329 shrink, mean 42 ms) and a FORMHP-ROOM-HANDBACK of ~220 ms per prompt. The proposal: keep the room
across the chunks of ONE read (lend at its start, give back at its end) instead of per chunk.

WHAT THE SAME HOUR SAYS (``FORMHP-CHUNK-ROOM give`` lines joined to the KV-elastic op logged before each, 558 gives):
  first lend of a read     215 gives  23.6 s   (one grow per prompt read)
  shrink at a read's end   315 gives  12.9 s   (the hand-back)
  grow INSIDE a read        18 gives   2.8 s   (a top-up: the width ramps 448 -> 1920 rows, not a flap)
  shrink INSIDE a read      10 gives   1.0 s   (the last chunk starts the hand-back before it runs: ``last_trim``)
  = 3.8 s of the 40 s happen between chunks of one read; 36 s happen between reads. No shrink-then-regrow inside a read
  occurred at all (8 candidate pairs in the hour are all across two reads). A per-read hold therefore saves at most ~3.8 s/h
  and that part is the designed last-chunk hand-back; the lever would be a hold ACROSS reads, which is priced below.

THE PRICE OF A HOLD ACROSS READS (decode side, same hour): DSTEP wall_ms (64-round windows, 174 of them) regressed on rows and
the windows' mean ``cold_total`` -> wall = 14.1 + 0.76 x rows + 0.0532 x cold (R2 0.887): ``MS_PER_COLD`` = 0.0532 ms per cold
lookup per round. Cold per round by slots/layer: 284+ 266, 276-283 352, 250-275 439, <250 613 (means); inside the same number
of running requests the lent classes are higher (running=2: 327 vs 128, running=1: 478 vs 206) -- slots matter, but the whole
slope is weak (R2 0.016: load and a concurrent prefill dominate; strand 5's "cold follows the load" is right for the variance and
not for the mean). The boot's own FORMHP-CHUNK-ROOM lines measure ``decode_cold_frac`` 0.71-1.00 (lent 478-668 vs free 256-382
cold per round). A hold of the ~17 slots/layer a read lends above the residue costs ~100 ms of decode time per second held;
the avoided cycle is ~170 ms (grow 112 ms + shrinks): break-even gap ~1.7 s. Read gaps in the hour: median 2.0 s, 48 % under
2 s, 77 % under 3.6 s -- a net gain of the order of 8 s/h at best, against the hand-back rule. Not built: it needs the decision
 (the rule is his) and this ledger's numbers from a boot.

THIS MODULE is the measurement the decision needs, bit-identical (log only, no branch reads it): one ``FORMHP-ROOM-READ`` line per
``FLLIPER_FORMHP_ROOM_READ_LINE_S`` (default 300 s; 0 = off) with the ops split by kind, their ms, the gaps between reads, and the
price terms (measured decode_cold_frac, ``MS_PER_COLD``) -- the next boot prices the hold from its own numbers.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

LINE = "FORMHP-ROOM-READ"
#: ms per cold lookup per decode round -- measured of boot 145213 (DSTEP wall ~ rows + cold, R2 0.887, n=174 windows)
MS_PER_COLD = 0.0532
KINDS = ("first", "topup", "mid_shrink", "end_shrink")
DEFAULT_LINE_S = 300.0
GAPS_KEEP = 512


def line_period_s(env=None) -> float:
    env = os.environ if env is None else env
    try:
        return max(0.0, float(env.get("FLLIPER_FORMHP_ROOM_READ_LINE_S", "") or DEFAULT_LINE_S))
    except (TypeError, ValueError):
        return DEFAULT_LINE_S


def _pct(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return -1.0
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


class ReadLedger:
    """The room's ops by kind. A READ opens with the first grow after the last read's end and ends with the first shrink at
    ``remaining == 0`` (the hand-back; its further steps are end shrinks of the same end)."""

    def __init__(self) -> None:
        self.n: Dict[str, int] = {k: 0 for k in KEYS_}
        self.ms: Dict[str, float] = {k: 0.0 for k in KEYS_}
        self.reads = 0
        self.gaps: List[float] = []
        self._open = False
        self._end_t: Optional[float] = None
        self._line_t: Optional[float] = None

    def note(self, now: float, grow: bool, ms: float, remaining: int, decode_live: Optional[bool] = None) -> Optional[str]:
        """One landed room change. Returns the summary line when one is due (and the period is on)."""
        ms = max(0.0, float(ms or 0.0))
        if grow:
            if not self._open:
                kind = "first"
                self._open = True
                self.reads += 1
                if self._end_t is not None:
                    self.gaps.append(max(0.0, now - self._end_t))
                    del self.gaps[:-GAPS_KEEP]
            else:
                kind = "topup"
        elif int(remaining) > 0:
            kind = "mid_shrink"
        else:
            kind = "end_shrink"
            if self._open:
                self._open = False
                self._end_t = now
        self.n[kind] += 1
        self.ms[kind] += ms
        return self._maybe_line(now, decode_live)

    def summary(self, cold_lent: float = 0.0, cold_free: float = 0.0, cold_frac: Optional[float] = None) -> Dict[str, Any]:
        within = self.ms["topup"] + self.ms["mid_shrink"]
        between = self.ms["first"] + self.ms["end_shrink"]
        g = sorted(self.gaps)
        per_read = (between / self.reads) if self.reads else 0.0
        extra_cold = max(0.0, float(cold_lent) - float(cold_free))
        return {
            "reads": self.reads, "n": dict(self.n), "ms": {k: round(v, 1) for k, v in self.ms.items()},
            "within_read_ms": round(within, 1), "between_reads_ms": round(between, 1),
            "between_share": round(between / (within + between), 3) if (within + between) > 0 else 0.0,
            "avoided_ms_per_hold": round(per_read, 1), "gap_p50_s": round(_pct(g, 0.5), 2), "gap_p90_s": round(_pct(g, 0.9), 2),
            "decode_extra_cold_per_round": round(extra_cold, 1), "decode_cold_frac": cold_frac,
            "decode_ms_lost_per_round_lent": round(extra_cold * MS_PER_COLD, 2),
        }

    def _maybe_line(self, now: float, decode_live: Optional[bool]) -> Optional[str]:
        period = line_period_s()
        if period <= 0:
            return None
        if self._line_t is None:
            self._line_t = now
            return None
        if now - self._line_t < period:
            return None
        self._line_t = now
        try:
            from flliper.srt import formhp_chunk_fit as CF

            lent, free = CF.DECODE_COLD["lent"], CF.DECODE_COLD["free"]
            s = self.summary(lent[0] if lent[1] else 0.0, free[0] if free[1] else 0.0, CF.decode_cold_frac())
        except Exception:  # noqa: BLE001 - the price terms are optional; the ops split stands alone
            s = self.summary()
        line = ("%s reads=%d ops first=%d/%.0f ms topup=%d/%.0f ms mid_shrink=%d/%.0f ms end_shrink=%d/%.0f ms | within one read "
                "%.0f ms, between reads %.0f ms (%.0f %%) | gap p50=%.2f s p90=%.2f s | a hold across reads avoids ~%.0f ms per "
                "read and costs decode_extra_cold=%.0f/round x %.4f ms/cold = %.2f ms/round while lent (decode_cold_frac=%s; "
                "decode_live=%s) (log only: the room's decisions do not read this)" % (
                    LINE, s["reads"], s["n"]["first"], s["ms"]["first"], s["n"]["topup"], s["ms"]["topup"],
                    s["n"]["mid_shrink"], s["ms"]["mid_shrink"], s["n"]["end_shrink"], s["ms"]["end_shrink"],
                    s["within_read_ms"], s["between_reads_ms"], 100.0 * s["between_share"], s["gap_p50_s"], s["gap_p90_s"],
                    s["avoided_ms_per_hold"], s["decode_extra_cold_per_round"], MS_PER_COLD, s["decode_ms_lost_per_round_lent"],
                    ("%.2f" % s["decode_cold_frac"]) if s["decode_cold_frac"] is not None else "-", decode_live))
        logger.info("%s", line)
        return line


KEYS_ = KINDS
#: the process-wide ledger ``formhp_chunk_fit`` notes every landed room change into
LEDGER = ReadLedger()
