#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LA14 boot evidence of the V100 ranks as ranks of the world: counts, in ONE D log, the lines that prove
(or refute) that rank 3 / 4 came up together with TP0-2 as normal scheduler ranks. Reads a D log, writes a table, exit 0 = every check passed, 1 = at least one failed (named), 2 = unreadable log.

  python3 devtools/formhp_v100_rank_boot_zeigt.py <boot_...D.log> [--ranks 5] [--members 3,4] [--window-s 120]

Checks (each a line of the table, PASS / FAIL / NO-DATA):
  no-lean-peer       0 lines of the retired external form: ``[v100rank`` / ``[v100peer`` prefix, ``V100-RANK entry``, ``FORMHP-SCHEDULER-RANK``, ``FORMHP-V100-JOIN``
  tp-lines           every rank 0..N-1 has ``TP<n>]``-tagged lines (the V100 ranks log like the 3080s)
  start-window       the FIRST ``TP<n>]`` line of every rank lies within --window-s of the earliest one (ranks start in the same window; the spread is printed)
  member-reply       ``FORMHP-PF2B-STAGE MEMBER REPLY rank=<m>`` with pf2b_stage=1 and pf2b_owner=1 for every member
  qsa-capable        ``FORMHP-PF2B-QSA CAPABLE v100=`` names both V100 cards and no ``no stage on ...(no reply)`` line
  expert-lookups     the LAST ``FORMHP-PEERGRAPH rank=<m>`` line of every member carries expert_lookups > 0 (the owner counter: a rank that is only booked shows 0)
Stdlib only."""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

_TP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP(\d+)\]")
_LEAN = ("[v100rank", "[v100peer", "V100-RANK entry", "FORMHP-SCHEDULER-RANK", "FORMHP-V100-JOIN")
_REPLY = re.compile(r"FORMHP-PF2B-STAGE MEMBER REPLY rank=(\d+).*?pf2b_stage=(\d+) pf2b_owner=(\d+)")
_PG = re.compile(r"FORMHP-PEERGRAPH rank=(\d+) .*?expert_lookups=(\d+)")
_QSA = re.compile(r"FORMHP-PF2B-QSA CAPABLE v100=(\S*)")


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def analyse(lines: Sequence[str], ranks: int = 5, members: Sequence[int] = (3, 4), window_s: float = 120.0) -> List[Tuple[str, str, str]]:
    """-> [(check, verdict, detail)] over the D log's lines."""
    lean = 0
    first: Dict[int, datetime] = {}
    count: Dict[int, int] = {}
    reply: Dict[int, Tuple[int, int]] = {}
    lookups: Dict[int, int] = {}
    qsa: Optional[str] = None
    no_reply_lines = 0
    for ln in lines:
        if any(k in ln for k in _LEAN):
            lean += 1
        m = _TP.match(ln)
        if m:
            r = int(m.group(2))
            count[r] = count.get(r, 0) + 1
            if r not in first:
                first[r] = _ts(m.group(1))
        m = _REPLY.search(ln)
        if m:
            reply[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
        m = _PG.search(ln)
        if m:
            lookups[int(m.group(1))] = int(m.group(2))     # the last one wins
        m = _QSA.search(ln)
        if m:
            qsa = m.group(1)
        if "FORMHP-PF2B-STAGES STAGE-CARDS no stage on" in ln and "(no reply)" in ln:
            no_reply_lines += 1
    out: List[Tuple[str, str, str]] = []
    out.append(("no-lean-peer", "PASS" if lean == 0 else "FAIL", f"{lean} line(s) of the retired external form"))
    want = list(range(int(ranks)))
    miss = [r for r in want if not count.get(r)]
    out.append(("tp-lines", "PASS" if not miss else "FAIL", "per rank " + ", ".join(f"TP{r}={count.get(r, 0)}" for r in want)))
    if len(first) == len(want):
        t0 = min(first.values())
        spread = max((t - t0).total_seconds() for t in first.values())
        out.append(("start-window", "PASS" if spread <= window_s else "FAIL", f"first TP line of every rank within {spread:.0f} s (limit {window_s:.0f} s): "
                    + ", ".join(f"TP{r}+{(first[r] - t0).total_seconds():.0f}s" for r in want)))
    else:
        out.append(("start-window", "NO-DATA", f"no TP line for rank(s) {miss}"))
    bad = [m for m in members if reply.get(m) != (1, 1)]
    out.append(("member-reply", "PASS" if not bad else ("NO-DATA" if not reply else "FAIL"),
                ", ".join(f"rank {m}: pf2b_stage/owner={reply.get(m, '-')}" for m in members)))
    ok = qsa is not None and "v100a" in qsa and "v100b" in qsa and no_reply_lines == 0
    out.append(("qsa-capable", "PASS" if ok else ("NO-DATA" if qsa is None and not no_reply_lines else "FAIL"), f"CAPABLE v100={qsa!s}, 'no reply' lines {no_reply_lines}"))
    zero = [m for m in members if lookups.get(m, 0) <= 0]
    out.append(("expert-lookups", "PASS" if not zero else ("NO-DATA" if not lookups else "FAIL"),
                ", ".join(f"rank {m}: expert_lookups={lookups.get(m, '-')}" for m in members)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("log")
    ap.add_argument("--ranks", type=int, default=5)
    ap.add_argument("--members", default="3,4")
    ap.add_argument("--window-s", type=float, default=120.0)
    ns = ap.parse_args(argv)
    try:
        with open(ns.log, errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        print(f"formhp_v100_rank_boot_zeigt: {exc}", file=sys.stderr)
        return 2
    rows = analyse(lines, ns.ranks, [int(x) for x in ns.members.split(",") if x], ns.window_s)
    w = max(len(r[0]) for r in rows)
    for name, verdict, detail in rows:
        print(f"{name:<{w}}  {verdict:<7}  {detail}")
    return 0 if all(v == "PASS" for _n, v, _d in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
