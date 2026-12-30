# SPDX-License-Identifier: Apache-2.0
"""Per-position acceptance CURVE from the SPEC-ACCEPT-PROFILE log lines (CPU only, stdlib only).

WHY. A mean ``accept len`` cannot tell "the drafter is weak on this text" from "something in the pipeline degrades the
deeper positions or one class of requests" (draft KV of the wrong seat, truncated window, holes, a shifted capture). The
two have different SHAPES: a weak drafter on hard text has a LOW but FLAT conditional curve, a broken context has a
curve that collapses with depth or only on one request class. The serving group already writes the raw material --
one ``SPEC-ACCEPT-PROFILE`` line per finished request with the correct-drafts histogram
(``accept_profile.format_profile``, ``FLLIPER_LOG_SPEC_ACCEPT_PROFILE_HEAD_ROUNDS``) -- but nothing turned it into the
curve, nor split it by seat count or by draft-cold. This module does, offline, from the boot logs; no server, no GPU.

Definitions (histogram ``h[k]`` = verify rounds with exactly ``k`` correct drafts, bonus token not counted):

* ``reached[j]``  = rounds in which draft position ``j`` was evaluated = ``sum(h[j:])`` (position ``j`` is only
  evaluated when positions ``0..j-1`` were all correct);
* ``p[j]``        = ``sum(h[j+1:]) / sum(h[j:])`` -- the CONDITIONAL accept of position ``j`` (the EAGLE per-position
  acceptance; equals ``LaneSpecPolicy.position_accept``). Undefined (None) where ``reached[j] == 0``;
* ``accept_length(cap)`` = tokens per verify round incl. the bonus, with at most ``cap`` drafts counted (``cap`` = block
  size - 1 of a shorter block), the like-for-like number against a model card that was measured at a shorter block;
* ``geometric_p`` = the constant ``p`` whose geometric chain over ``k_max`` drafts gives the observed accept length.

Round-weighted: a group is the SUM of its requests' histograms, never a mean of means (a 2-round request does not vote
like a 2000-round one).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

_LINE = re.compile(
    r"SPEC-ACCEPT-PROFILE rid=(?P<rid>\S+) draft_cold=(?P<cold>yes|no) prompt=(?P<prompt>\d+) "
    r"rounds=(?P<rounds>\d+) accept_length=\S+ correct_drafts_hist=\[(?P<hist>[\d, ]*)\]"
)
_MRR = re.compile(r"--max-running-requests[ =](\d+)")
_TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def accept_length(hist: Sequence[int], cap: Optional[int] = None) -> Optional[float]:
    """Tokens per verify round incl. the bonus token; ``cap`` limits the counted drafts."""
    rounds = sum(hist)
    if rounds <= 0:
        return None
    return sum((min(k, cap) if cap is not None else k) * n + n for k, n in enumerate(hist)) / rounds


def conditional_curve(hist: Sequence[int]) -> List[Optional[float]]:
    """``p[j]`` for ``j = 0 .. len(hist)-1`` (None where position j was never reached)."""
    reached = sum(hist)
    out: List[Optional[float]] = []
    for n in hist:
        out.append((reached - n) / reached if reached > 0 else None)
        reached -= n
    return out


def reached_counts(hist: Sequence[int]) -> List[int]:
    out, reached = [], sum(hist)
    for n in hist:
        out.append(reached)
        reached -= n
    return out


def geometric_p(accept: float, k_max: int) -> Optional[float]:
    """The constant p with ``1 + p + ... + p**k_max == accept`` (bisection); None outside (1, k_max + 1)."""
    if not (1.0 < accept < k_max + 1.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(mid**i for i in range(k_max + 1)) < accept:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def add_hist(a: List[int], b: Sequence[int]) -> List[int]:
    width = max(len(a), len(b))
    out = list(a) + [0] * (width - len(a))
    for i, n in enumerate(b):
        out[i] += n
    return out


def parse_log(path: str, text: Optional[str] = None) -> Iterator[Dict]:
    """One dict per SPEC-ACCEPT-PROFILE line of a boot log: seats (from the argv echo, None if absent), rid, cold,
    prompt, hist, timestamp."""
    if text is None:
        with open(path, "r", errors="replace") as fh:
            text = fh.read()
    m = _MRR.search(text)
    seats = int(m.group(1)) if m else None
    for line in text.splitlines():
        hit = _LINE.search(line)
        if not hit:
            continue
        ts = _TS.match(line)
        yield {
            "log": path,
            "seats": seats,
            "rid": hit.group("rid")[:8],
            "cold": hit.group("cold") == "yes",
            "prompt": int(hit.group("prompt")),
            "hist": [int(x) for x in hit.group("hist").replace(" ", "").split(",") if x != ""],
            "ts": ts.group(1) if ts else "",
        }


def _prompt_class(prompt: int, edges: Sequence[int]) -> str:
    lo = 0
    for e in edges:
        if prompt < e:
            return f"{lo}-{e - 1}"
        lo = e
    return f">={lo}"


def group_requests(
    reqs: Iterable[Dict], by: Sequence[str], prompt_edges: Sequence[int] = (256, 4096, 32768)
) -> Dict[tuple, Dict]:
    """Round-weighted groups keyed by the ``by`` fields (``seats``, ``cold``, ``prompt``=class, ``rid``)."""
    groups: Dict[tuple, Dict] = defaultdict(lambda: {"hist": [], "requests": 0})
    for r in reqs:
        key = []
        for f in by:
            key.append(_prompt_class(r["prompt"], prompt_edges) if f == "prompt" else r[f])
        g = groups[tuple(key)]
        g["hist"] = add_hist(g["hist"], r["hist"])
        g["requests"] += 1
    return dict(groups)


def describe(hist: Sequence[int], caps: Sequence[int] = (3,)) -> Dict:
    acc = accept_length(hist)
    k_max = len(hist) - 1
    return {
        "rounds": sum(hist),
        "accept_length": acc,
        "accept_length_cap": {str(c): accept_length(hist, c) for c in caps},
        "conditional_curve": conditional_curve(hist),
        "reached": reached_counts(hist),
        "geometric_p": geometric_p(acc, k_max) if acc is not None else None,
    }


def _fmt(v: Optional[float], spec: str = "{:.2f}") -> str:
    return "  n/a" if v is None else spec.format(v)


def format_table(groups: Dict[tuple, Dict], by: Sequence[str], caps: Sequence[int] = (3,)) -> str:
    head = ["/".join(by), "reqs", "rounds", "accept"] + [f"acc@k{c}" for c in caps] + ["geo_p", "conditional p[0..]"]
    rows = [head]
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        d = describe(g["hist"], caps)
        curve = " ".join(_fmt(p) for p in d["conditional_curve"][: max(1, len(g["hist"]) - 1)])
        rows.append(
            ["/".join(str(x) for x in key), str(g["requests"]), str(d["rounds"]), _fmt(d["accept_length"])]
            + [_fmt(d["accept_length_cap"][str(c)]) for c in caps]
            + [_fmt(d["geometric_p"]), curve]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(head) - 1)]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(r[:-1], widths)) + "  " + r[-1] for r in rows
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+", help="boot log paths or globs (D logs)")
    ap.add_argument("--by", default="seats,cold", help="comma list of seats,cold,prompt,rid (default seats,cold)")
    ap.add_argument("--cap", default="3", help="comma list of draft caps for the like-for-like accept (3 = block 4)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    by = [f for f in args.by.split(",") if f]
    caps = [int(c) for c in args.cap.split(",") if c]
    paths: List[str] = []
    for pat in args.logs:
        paths.extend(sorted(glob.glob(pat)) or [pat])
    reqs = [r for p in paths for r in parse_log(p)]
    if not reqs:
        print("no SPEC-ACCEPT-PROFILE line found (FLLIPER_LOG_SPEC_ACCEPT_PROFILE_HEAD_ROUNDS off, or no request finished)")
        return 1
    groups = group_requests(reqs, by)
    if args.json:
        out = [
            {"key": dict(zip(by, k)), "requests": g["requests"], "hist": g["hist"], **describe(g["hist"], caps)}
            for k, g in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0]))
        ]
        json.dump(out, sys.stdout, indent=1)
        print()
    else:
        print(format_table(groups, by, caps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
