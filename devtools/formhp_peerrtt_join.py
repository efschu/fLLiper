#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp-peerrtt-1027: join the host's FORMHP-GRAPHCLOCK lines with the peers' FORMHP-PEERGRAPH lines of ONE boot log by the protocol
rounds they sampled (``sample_rounds=``), and print the two frames next to each other.

Why. Until formb69 the host sampled its replay counter and the peers their attempt counter: the lines were medians over DIFFERENT rounds,
and the two frames of the same ping-pong disagreed by ~4 ms per window (host moe_span ~19.4 ms, peer span ~15.5 ms) -- which is what pointed
at the pre-armed round's decline drain. Both clocks sample by the round number now; a host line and a peer line that share >= MIN_COMMON
rounds describe the same windows, and then ``host moe_span - peer span`` must be the host's own ends only (layer 0's put + the last layer's
add, ~0.1 ms). A larger gap is a real finding (named in the last column), not sampling.

Usage:  python3 devtools/formhp_peerrtt_join.py <boot.log> [--min-common 4] [--rank 1]

Columns (ms unless noted): rounds = shared sample rounds; host moe / peer span; gap = host moe - peer span; pw = host peer_wait (sum over
the layers), pw_l0 = its layer-0 part (us), pw_gt500 = layers per window above 500 us; drain = the peer's decline drain (ctrl_drain_ms med,
n); ctrl = the peer's pending-record share (EWMA) and armed rounds skipped. Only the host's rank 0 line and the chosen peer rank's line are
joined; the other peer is the same story with a different seat.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Dict, List, Optional, Tuple

KV = re.compile(r"(\w+)=(\S+)")


def kv(line: str) -> Dict[str, str]:
    return dict(KV.findall(line.split(" (med/max", 1)[0]))


def med(s: Optional[str]) -> Optional[float]:
    """First number of a ``med/max`` field."""
    if s is None or s == "-":
        return None
    try:
        return float(s.split("/")[0])
    except ValueError:
        return None


def rounds_of(d: Dict[str, str]) -> List[int]:
    s = d.get("sample_rounds", "-")
    return [] if s in ("-", "") else [int(x) for x in s.split(",") if x.isdigit()]


def parse(path: str, peer_rank: int) -> Tuple[List[Tuple[str, Dict[str, str]]], List[Tuple[str, Dict[str, str]]]]:
    host, peer = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            if "FORMHP-GRAPHCLOCK rank=0 " in line:
                host.append((line[1:20], kv(line)))
            elif f"FORMHP-PEERGRAPH rank={peer_rank} " in line:
                peer.append((line[1:20], kv(line)))
    return host, peer


def join(host, peer, min_common: int):
    out = []
    for t, h in host:
        hr = set(rounds_of(h))
        if not hr:
            continue
        best, best_n = None, 0
        for tp, p in peer:
            n = len(hr & set(rounds_of(p)))
            if n > best_n:
                best, best_n = (tp, p), n
        if best is not None and best_n >= min_common:
            out.append((t, h, best[0], best[1], best_n))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log")
    ap.add_argument("--min-common", type=int, default=4)
    ap.add_argument("--rank", type=int, default=1, help="peer rank to join (1 or 2)")
    a = ap.parse_args(argv)
    host, peer = parse(a.log, a.rank)
    if not host or not peer:
        print(f"no FORMHP-GRAPHCLOCK rank=0 ({len(host)}) or FORMHP-PEERGRAPH rank={a.rank} ({len(peer)}) lines in {a.log}", file=sys.stderr)
        return 2
    if not any(rounds_of(h) for _, h in host):
        print("the host lines carry no sample_rounds= (a boot before formhp-peerrtt-1027): nothing to join by round", file=sys.stderr)
        return 3
    rows = join(host, peer, a.min_common)
    print(f"{'time':8} {'rounds':>6} {'host_moe':>8} {'peer_span':>9} {'gap':>6} {'pw':>6} {'pw_l0us':>8} {'pw>500':>6} {'drain_ms':>9} {'ctrl':>5} {'skip':>6}")
    gaps = []
    for t, h, tp, p, n in rows:
        moe, span = med(h.get("moe_span_ms")), med(p.get("span_ms"))
        gap = (moe - span) if moe is not None and span is not None else None
        if gap is not None:
            gaps.append(gap)
        f = lambda x, w, d=2: (f"{x:{w}.{d}f}" if x is not None else " " * (w - 1) + "-")  # noqa: E731
        print(f"{t[11:]:8} {n:>6} {f(moe, 8)} {f(span, 9)} {f(gap, 6)} {f(med(h.get('peer_wait_ms')), 6)} {f(med(h.get('pw_l0_us')), 8, 1)} "
              f"{h.get('pw_gt500us_layers', '-'):>6} {p.get('ctrl_drain_ms', '-'):>9} {p.get('ctrl_rate', '-'):>5} {p.get('arm_skipped', '-'):>6}")
    if gaps:
        gaps.sort()
        print(f"\n{len(gaps)} joined line pairs; host moe - peer span: median {gaps[len(gaps) // 2]:.2f} ms, min {gaps[0]:.2f}, max {gaps[-1]:.2f} "
              "(expected ~0.1 ms when both frames describe the same rounds; a stable larger gap is a real term, e.g. the declined armed rounds' "
              "drain: compare with the drain column)")
    else:
        print("\nno line pair shares enough sample rounds (lower --min-common, or the sampling lines were emitted at different times)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
