# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDLOAD: the load of every card of Form B, per decode-window phase (formhp-decodeutil-1026).

Why. nvidia-smi's utilisation says "a kernel was resident" -- the peers' spin kernels count as busy, the host's spin after its own
experts counts as busy, and nothing tells which PHASE of the decode window a card works in. The decode question is "when does the 5090
compute, when do the 3080s compute, who waits for whom". The window clocks already measure every term (FORMHP-GRAPHCLOCK on the host:
dense / host experts / add / spin on peers / spin on the CPU door; FORMHP-PEERGRAPH on each peer: compute / copy / put / wait per layer;
DECODE-HOST-SPLIT: the host spans outside the verify graph); what was missing is the WINDOW PERIOD (verify launch -> next verify launch)
as the denominator, and one line that adds the terms up per card. This module is that line, for the live process (the clocks call
:func:`host_load` / :func:`peer_load` with their own medians and a :class:`PeriodMeter`) and for a finished boot log
(``python -m flliper.srt.formhp_cardload <boot>.D.log``: joins the host and peer lines by time; the only place that sees both sides,
so the only place that can name the BAR1 flight per layer = host-seen peer round trip - the peer's own turn).

The line (one per card)::

    FORMHP-CARDLOAD card=host rank=0 period_ms=37.1 busy_pct=41 spin_pct=20 outside_pct=40 dense_ms=9.6 experts_ms=2.8 add_ms=1.9
        edge_ms=1.1 spin_peer_ms=4.3 spin_door_ms=3.0 outside_ms=15.0 draft_ms=.. vprep_ms=.. ple_ms=.. launch_host_ms=..
        accept_ms=.. dext_ms=.. sched_ms=.. other_ms=..
    FORMHP-CARDLOAD card=peer1 rank=1 period_ms=37.1 busy_pct=12 spin_pct=36 outside_pct=45 compute_ms=4.1 xfer_ms=0.7
        spin_ms=13.4 outside_ms=16.6 compute_layer_us=85 xfer_layer_us=15

v100cardload-1109 (F3): the LAST fields of a line are ``experts_per_round`` / ``experts_p90`` -- the distinct experts the card computed in one layer of
a decode round (a sampled round's mean over the layers; median / nearest-rank p90 over the sampled rounds of the line's window, the TierCostRecorder's own
count). Only the host's process counts routed experts per card (the partners' processes never see the routing as a count), so the HOST line carries
every card's pair: its own as ``experts_per_round`` / ``experts_p90``, a partner's as ``peer<k>_experts_per_round`` / ``peer<k>_experts_p90`` (the V100
seats ``peer3`` / ``peer4`` too). A line of a card whose count is not known simply has no such field; the old fields never move.

``busy`` = the card computes for the window (host: dense + experts + add + edge; peer: expert compute + its own copy/put kernels),
``spin`` = a resident kernel waits for another card (host: after its experts for the peers, after the peers for the door; peer: its
wait kernel until the host's request), ``outside`` = period - the graph's span (host: draft, accept, Python loop; peer: nothing
resident at all). busy + spin + outside = 100 % by construction (the remainder of the span the terms do not name is ``edge`` on the
host -- launch, head, tail, put, door store -- and is busy time).

No GPU context: everything is host arithmetic over numbers the clocks already read. No fixed constant decides anything: the only knob
is :data:`PAUSE_FACTOR` (named start value), the multiple of the running median period beyond which an interval is a pause of the
decode stream (no request, a prefill, a flip) and not a window period.

Fremdprojekte: nvidia-smi dmon / NVML ``nvmlDeviceGetUtilizationRates`` (the "kernel resident" percentage this line refines, read-only
comparison only), Nsight Systems' per-stream timeline (the phase vocabulary); no code copied.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = [
    "PAUSE_FACTOR",
    "PeriodMeter",
    "host_load",
    "peer_load",
    "experts_stats",
    "format_line",
    "analyze_lines",
    "main",
]

#: named start value: an interval longer than PAUSE_FACTOR x the running median period is a pause, not a window period
PAUSE_FACTOR = 4.0


class PeriodMeter:
    """Window period from consecutive launch stamps (host ``perf_counter`` seconds). ``note()`` once per window launch; ``take()``
    returns the median interval (ms) of the window since the last ``take`` and starts a new one. An interval longer than
    ``pause_factor`` x the running median (or, before any median exists, longer than ``first_pause_s``) is a pause and is dropped."""

    def __init__(self, *, pause_factor: float = PAUSE_FACTOR, keep: int = 256, first_pause_s: float = 1.0, clock=time.perf_counter):
        self.pause_factor = float(pause_factor)
        self.first_pause_s = float(first_pause_s)
        self._clock = clock
        self._last: Optional[float] = None
        self._win: List[float] = []
        self._hist: Deque[float] = deque(maxlen=max(8, int(keep)))
        self.pauses = 0

    def _median_hist(self) -> Optional[float]:
        if not self._hist:
            return None
        s = sorted(self._hist)
        return s[len(s) // 2]

    def note(self, now: Optional[float] = None) -> None:
        t = self._clock() if now is None else float(now)
        last, self._last = self._last, t
        if last is None:
            return
        dt = t - last
        if dt <= 0:
            return
        med = self._median_hist()
        limit = (med * self.pause_factor) if med is not None else self.first_pause_s
        if dt > limit:
            self.pauses += 1
            return
        self._hist.append(dt)
        self._win.append(dt)

    def take(self) -> Optional[float]:
        win, self._win = self._win, []
        if not win:
            return None
        s = sorted(win)
        return s[len(s) // 2] * 1000.0


def _f(d: Mapping[str, Any], k: str, default: float = 0.0) -> float:
    v = d.get(k)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def experts_stats(per_round: Sequence[float]) -> Optional[Tuple[float, float]]:
    """(median, p90) of a window's per-round distinct-experts values (the tree's rules: the median is ``sorted[len // 2]``, the p90 the nearest rank), or None
    for an empty window / no finite value."""
    s = sorted(float(v) for v in per_round if v == v)
    if not s:
        return None
    n = len(s)
    return s[n // 2], s[min(n - 1, max(0, int(0.9 * n + 0.999999) - 1))]


def _put_experts(out: Dict[str, float], card: str, stat: Optional[Tuple[float, float]], *, own: bool) -> None:
    if stat is None:
        return
    pre = "" if own else f"{card}_"
    out[f"{pre}experts_per_round"] = float(stat[0])
    out[f"{pre}experts_p90"] = float(stat[1])


def host_load(gc: Mapping[str, Any], period_ms: Optional[float], split: Optional[Mapping[str, float]] = None,
              card_experts: Optional[Mapping[str, Tuple[float, float]]] = None) -> Optional[Dict[str, float]]:
    """The host card's window, from GRAPHCLOCK medians (ms: span, dense, host_tier, add, peer_wait, door_wait) and the period (ms).
    ``split``: per-window host spans outside the graph (ms; any of draft, vprep, ple, launch, accept, dext, sched, recv, result),
    printed as they are -- they are host clocks, the card is idle (or drafting) during them. ``card_experts`` (v100cardload-1109): card name -> (median, p90) of the
    distinct experts per layer of a decode round over the window (``experts_stats``); ``host`` becomes ``experts_per_round`` / ``experts_p90``, every other
    card ``<card>_experts_per_round`` / ``<card>_experts_p90``. None when the period is unknown."""
    if not period_ms or period_ms <= 0:
        return None
    span = _f(gc, "span_ms")
    dense, experts, add = _f(gc, "dense_ms"), _f(gc, "host_tier_ms"), _f(gc, "add_ms")
    spin_peer, spin_door = _f(gc, "peer_wait_ms"), _f(gc, "door_wait_ms")
    edge = max(span - dense - experts - add - spin_peer - spin_door, 0.0)
    period = max(float(period_ms), span)
    outside = max(period - span, 0.0)
    busy = dense + experts + add + edge
    spin = spin_peer + spin_door
    out = {
        "period_ms": period,
        "busy_pct": 100.0 * busy / period,
        "spin_pct": 100.0 * spin / period,
        "outside_pct": 100.0 * outside / period,
        "dense_ms": dense,
        "experts_ms": experts,
        "add_ms": add,
        "edge_ms": edge,
        "spin_peer_ms": spin_peer,
        "spin_door_ms": spin_door,
        "outside_ms": outside,
    }
    if gc.get("peer_rtt_layer_us") is not None:
        out["peer_rtt_layer_us"] = _f(gc, "peer_rtt_layer_us")
    if gc.get("cpu_rtt_layer_us") is not None:
        out["cpu_rtt_layer_us"] = _f(gc, "cpu_rtt_layer_us")
    if split:
        # host clocks (DECODE-HOST-SPLIT means per window), printed as measured: the replay is asynchronous, so the host's verify
        # launch span is NOT the graph span and the two clocks are never subtracted from each other
        for k in ("draft", "vprep", "ple", "launch", "accept", "dext", "sched", "recv", "result", "other"):
            if split.get(k) is not None:
                out[("launch_host" if k == "launch" else k) + "_ms"] = float(split[k])
    for card, stat in sorted((card_experts or {}).items(), key=lambda kv: (kv[0] != "host", _card_no(kv[0]), kv[0])):
        _put_experts(out, card, stat, own=card == "host")
    return out


def peer_load(pg: Mapping[str, Any], period_ms: Optional[float], layers: int,
              experts: Optional[Tuple[float, float]] = None) -> Optional[Dict[str, float]]:
    """A peer card's window, from PEERGRAPH medians (wall_ms; per layer us: compute, copy, put, wait) and the period (ms). ``experts`` (v100cardload-1109,
    optional): this card's own (median, p90) of the distinct experts per layer of a decode round (``experts_stats``) -> ``experts_per_round`` / ``experts_p90``."""
    if not period_ms or period_ms <= 0 or layers <= 0:
        return None
    L = float(layers)
    wall = _f(pg, "wall_ms")
    c_l, x_l = _f(pg, "compute_layer_us"), _f(pg, "copy_us") + _f(pg, "put_us")
    w_l = _f(pg, "wait_layer_us")
    compute, xfer, spin = c_l * L / 1e3, x_l * L / 1e3, w_l * L / 1e3
    period = max(float(period_ms), wall)
    outside = max(period - wall, 0.0)
    # the wall is the replay as the driver saw it; what the per-layer terms do not name inside it is spin (graph entry, the
    # first request) -- never more busy time than measured
    resident_rest = max(wall - compute - xfer - spin, 0.0)
    spin += resident_rest
    out = {
        "period_ms": period,
        "busy_pct": 100.0 * (compute + xfer) / period,
        "spin_pct": 100.0 * spin / period,
        "outside_pct": 100.0 * outside / period,
        "compute_ms": compute,
        "xfer_ms": xfer,
        "spin_ms": spin,
        "outside_ms": outside,
        "compute_layer_us": c_l,
        "xfer_layer_us": x_l,
        "rows": _f(pg, "rows"),
    }
    _put_experts(out, "", experts, own=True)
    return out


_ORDER = (
    "period_ms", "busy_pct", "spin_pct", "outside_pct", "dense_ms", "experts_ms", "add_ms", "edge_ms", "spin_peer_ms",
    "spin_door_ms", "compute_ms", "xfer_ms", "spin_ms", "outside_ms", "draft_ms", "vprep_ms", "ple_ms", "launch_host_ms", "accept_ms",
    "dext_ms", "sched_ms", "recv_ms", "result_ms", "other_ms", "compute_layer_us", "xfer_layer_us", "peer_rtt_layer_us",
    "cpu_rtt_layer_us", "flight_layer_us", "rows", "experts_per_round", "experts_p90",
)

_PER_CARD_EXPERTS = re.compile(r"^peer(\d+)_experts_(?:per_round|p90)$")


def _card_no(card: str) -> int:
    m = re.match(r"^peer(\d+)$", card)
    return int(m.group(1)) if m else 0

LEGEND = (
    "(per decode window, medians; busy = the card computes for the window, spin = a resident kernel waits for another card, "
    "outside = period - graph span: no window work on this card; host busy = dense + experts + add + edge (launch, head, tail, put, "
    "door store); peer busy = expert compute + its copy/put kernels; draft..other = host clocks outside the verify graph "
    "(DECODE-HOST-SPLIT); flight = host-seen peer round trip - the peer's turn, per layer = BAR1 + flag latency)"
)


def vram_line(card: str, rank: int, *, free_mib: float, total_mib: float, allocated_mib: float, reserved_mib: float,
              max_reserved_mib: float) -> str:
    """formhp-peerpost-1028 FORMHP-PEER-VRAM: a card's VRAM beside its load line (every 30 s) -- the peer runtime post had no
    runtime witness (formb169/170g: 180-694 MiB free on the 3080s against a planned ~1067)."""
    return (f"FORMHP-PEER-VRAM card={card} rank={int(rank)} free_mib={free_mib:.0f} total_mib={total_mib:.0f} "
            f"allocated_mib={allocated_mib:.0f} reserved_mib={reserved_mib:.0f} cached_free_mib={reserved_mib - allocated_mib:.0f} "
            f"max_reserved_mib={max_reserved_mib:.0f} (torch view; free = the driver's, near-OOM 400 hard, the 1-GB line a "
            f"plan target)")


def format_line(card: str, rank: int, load: Mapping[str, float], *, legend: bool = True) -> str:
    parts = [f"FORMHP-CARDLOAD card={card} rank={int(rank)}"]
    for k in _ORDER:
        if k in load:
            v = float(load[k])
            parts.append(f"{k}={v:.0f}" if k.endswith("_pct") or k == "rows" else f"{k}={v:.2f}" if k.endswith("_ms") else f"{k}={v:.1f}")
    # v100cardload-1109 (F3): a partner's pair carried on the host line comes after every older field (and after the host's own pair), peer1 before peer2 ...
    for k in sorted((k for k in load if _PER_CARD_EXPERTS.match(k)), key=lambda k: (int(_PER_CARD_EXPERTS.match(k).group(1)), k.endswith("_p90"))):
        parts.append(f"{k}={float(load[k]):.1f}")
    if legend:
        parts.append(LEGEND)
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------------------------------------
# offline: a finished boot log
# ---------------------------------------------------------------------------------------------------------------------------

_TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP(\d+)\]")


def _kv(line: str) -> Dict[str, str]:
    head = line.split(" (", 1)[0]
    return dict(re.findall(r"(\w+)=(\S+)", head))


def _med(v: Optional[str]) -> Optional[float]:
    if v is None or v in ("-", ""):
        return None
    try:
        return float(v.split("/")[0])
    except ValueError:
        return None


def analyze_lines(lines: Iterable[str], *, layers: int = 48) -> List[str]:
    """Join a boot log's FORMHP-GRAPHCLOCK (rank 0), FORMHP-PEERGRAPH (peers), DECODE-HOST-PERIOD / DECODE-HOST-SPLIT (rank 0) lines:
    every GRAPHCLOCK line gets the newest period and split that precede it and the newest PEERGRAPH line of every peer; returns the
    CARDLOAD lines (host first, then the peers, then a FORMHP-CARDLOAD-FLIGHT line with the BAR1 flight per layer)."""
    period: Optional[float] = None
    split: Optional[Dict[str, float]] = None
    peers: Dict[int, Dict[str, str]] = {}
    out: List[str] = []
    for line in lines:
        m = _TS.match(line)
        if not m:
            continue
        stamp, rank = m.group(1), int(m.group(2))
        if "FORMHP-PEERGRAPH rank=" in line and "rounds=" in line:
            peers[rank] = _kv(line)
            continue
        if rank != 0:
            continue
        if "DECODE-HOST-PERIOD" in line:
            period = _med(_kv(line).get("wall_ms")) or period
            continue
        if "DECODE-HOST-SPLIT rank=" in line and "wall_ms=" in line:
            kv = _kv(line)
            sp = {k: _med(kv.get(f"{k}_ms")) for k in ("draft", "vprep", "launch", "accept", "dext", "sched", "recv", "result", "other")}
            ple = (_med(kv.get("ple_sync_ms")) or 0.0) + (_med(kv.get("ple_stage_ms")) or 0.0)
            sp["ple"] = ple
            # an all-zero split is the uninstrumented path (draft/verify never fed), not a measurement
            split = sp if any((v or 0.0) > 0.0 for k, v in sp.items() if k not in ("sched", "recv", "result", "other")) else None
            period = _med(kv.get("wall_ms")) or period
            continue
        if "FORMHP-GRAPHCLOCK rank=" not in line:
            continue
        kv = _kv(line)
        gc = {k: _med(v) for k, v in kv.items()}
        hl = host_load(gc, period, split)
        if hl is None:
            continue
        out.append(f"[{stamp}] " + format_line("host", 0, hl, legend=False))
        turns = []
        for r in sorted(peers):
            pg = {k: _med(v) for k, v in peers[r].items()}
            pl = peer_load(pg, period, layers)
            if pl is not None:
                out.append(f"[{stamp}] " + format_line(f"peer{r}", r, pl, legend=False))
                turns.append(_f(pg, "turn_layer_us"))
        if turns and gc.get("peer_rtt_layer_us") is not None:
            # the host's round trip covers put -> both peers' partials in; the slower peer's turn is inside it
            flight = max(_f(gc, "peer_rtt_layer_us") - max(turns), 0.0)
            out.append(f"[{stamp}] FORMHP-CARDLOAD-FLIGHT peer_rtt_layer_us={_f(gc, 'peer_rtt_layer_us'):.1f} "
                       f"peer_turn_layer_us={max(turns):.1f} flight_layer_us={flight:.1f} flight_window_ms={flight * layers / 1e3:.2f}")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m flliper.srt.formhp_cardload <boot>.D.log [layers]", file=sys.stderr)
        return 2
    layers = int(args[1]) if len(args) > 1 else 48
    with open(args[0], errors="replace") as f:
        for line in analyze_lines(f, layers=layers):
            print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
