#!/usr/bin/env python3
"""S-E1 M-d: cost of a DEAD row against compaction + program switch, per bs 1..6 -- from a boot log, no GPU needed.

Why a log and not a card script: the cost of a dead row is the card's own marginal round cost  card(bs) - card(bs - k)  -- a dead row runs the
SAME program as a live one -- and the card's round per bs is measured by every boot (FORMHP-HOSTIDLE ``card_ms`` from the card's %globaltimer stamps,
FEATURE-EFFECT cxxloop-run ``period_ms_bs<n>``). The price of the other way (the seamless switch = lead round + gather) is measured by the first boot
with the new code (FEATURE-EFFECT ``commit-join`` / ``commit-leave``, FORMHP-CXXRUN COMMIT lines) and fed in with ``--switch-ms``; until then the
log's own switch idle by end reason (RUNGAP) is the upper bound.

  python3 devtools/decodeown_dead_row_cost.py <boot D.log> [--switch-ms 3.0] [--lag-rounds 4]

Prints one table: bs, card ms, marginal ms per row, dead-row waste per round for k = 1..bs-1, rounds a dead row may live before compaction
(= switch_ms / marginal) and the waste of the ``--lag-rounds`` bridge (the rounds Python needs to compose the successor program).
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
from collections import defaultdict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--switch-ms", type=float, default=None, help="measured cost of the seamless switch (lead round + gather); default: the log's idle p50 of finish/length ends")
    ap.add_argument("--card", default=None, help="comma list of the card's round ms for bs 1..N (e.g. the clean 230v5r table 17.64,22.66,27.60,32.29,38.61,42.69); default: the log's HOSTIDLE medians, which mix loads and may be non-monotone")
    ap.add_argument("--lag-rounds", type=float, default=4.0, help="rounds a finished row stays in the program until the successor takes over (consume lag + compose + margin)")
    a = ap.parse_args()
    card: dict[int, list[float]] = defaultdict(list)
    idle: dict[str, list[tuple[int, float]]] = defaultdict(list)
    rx_card = re.compile(r"FORMHP-HOSTIDLE bs=(\d+) .*? card_ms=([0-9.]+) card_src=stamps")
    rx_why = re.compile(r"FORMHP-CXXRUN RUNGAP .*?by_why=(\S+)")
    with open(a.log, errors="ignore") as f:
        for line in f:
            if "FORMHP-HOSTIDLE" in line:
                m = rx_card.search(line)
                if m:
                    card[int(m.group(1))].append(float(m.group(2)))
            elif "FORMHP-CXXRUN RUNGAP" in line:
                m = rx_why.search(line)
                if m:
                    for it in m.group(1).split(","):
                        w, v = it.split(":")
                        n, ms = v.split("/")
                        idle[w].append((int(n), float(ms)))
    if not card and not a.card:
        print("no FORMHP-HOSTIDLE card_ms (card_src=stamps) in the log", file=sys.stderr)
        return 2
    med = {bs: st.median(v) for bs, v in sorted(card.items())}
    if a.card:
        med = {i + 1: float(x) for i, x in enumerate(a.card.split(","))}
    elif any(med[b] < med[b - 1] for b in med if b - 1 in med):
        print("WARNING: the log's card_ms medians are not monotone in bs (windows differ in context length / load): pass --card with a clean table", file=sys.stderr)
    sw: float
    if a.switch_ms is not None:
        sw, sw_src = a.switch_ms, "measured (--switch-ms)"
    else:
        xs = [(n, ms) for w in ("finish", "length") for n, ms in idle.get(w, [])]
        tot = sum(n for n, _ in xs)
        sw = sum(n * ms for n, ms in xs) / tot if tot else 10.0
        sw_src = f"log idle of finish/length ends today ({tot} ends)" if tot else "default 10 ms (no finish/length ends in the log)"
    print(f"log: {a.log}\nswitch cost used: {sw:.1f} ms [{sw_src}]; bridge: {a.lag_rounds:g} rounds")
    print(f"{'bs':>3} {'card_ms':>8} {'row_ms':>7} | dead-row waste ms/round for k=1..: | {'life_rounds':>11} {'bridge_ms/row':>13}")
    bss = sorted(med)
    for bs in bss:
        row = ""
        for k in range(1, bs):
            lo = med.get(bs - k)
            row += f" {med[bs] - lo:6.1f}" if lo is not None else "      -"
        prev = med.get(bs - 1)
        mrg = (med[bs] - prev) if prev is not None else float("nan")
        life = sw / mrg if prev is not None and mrg > 0 else float("nan")
        bridge = a.lag_rounds * mrg if prev is not None else float("nan")
        print(f"{bs:>3} {med[bs]:8.2f} {mrg:7.2f} |{row:<36}| {life:11.1f} {bridge:13.1f}")
    print("\nlife_rounds = rounds a dead row may stay in the program before compaction + switch is cheaper (switch_ms / row_ms).")
    print("bridge_ms/row = card ms wasted per finished row while the successor program is composed (--lag-rounds x row_ms).")
    print("\nend reasons today (RUNGAP, n-weighted idle p50 ms): ", ", ".join(
        f"{w}={sum(n * ms for n, ms in v) / sum(n for n, _ in v):.0f}({sum(n for n, _ in v)})" for w, v in sorted(idle.items(), key=lambda kv: -sum(n for n, _ in kv[1]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
