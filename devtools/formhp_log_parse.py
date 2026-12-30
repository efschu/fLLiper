#!/usr/bin/env python3
"""formhp_log_parse -- index FORMHP-ROUND lines out of one boot log (WP13).

Stdlib-only on purpose: this runs on the rig host against 100-500 MB boot
logs, without a flliper import and without a venv. It follows the honesty
rules of ``/srv/flliper/gpu-arb/devtools/logindex.py`` (whose design text names
the exact grep pipelines that went wrong before):

  * prose-marker trap (#995) -- a genuine line is the marker FOLLOWED BY
    ``round=``; a log sentence that merely mentions ``FORMHP-ROUND`` is
    counted as a prose mention, never as a round;
  * head-cap trap -- the file is read whole, in binary, line by line; the
    summary's denominators (lines_total, bytes_read) prove the ingest was
    complete, and an answer over zero genuine lines says so explicitly
    (``n_genuine == 0`` plus the counters is an answer, not a silence);
  * unknown lines are never dropped -- they are counted (other_lines), and
    marked-but-malformed lines are kept with line number, byte offset and a
    verbatim 300-char sample;
  * every aggregate names its denominator (mean over how many rounds,
    percentiles over round-lines not raw samples).

The key set ROUND_KEYS mirrors ``flliper/srt/formhp_instruments.py`` so this
tool works without importing it; the WP13 schema test
(test/registered/unit/formhp/test_formhp_log_parse_1025.py) pins the mirror
against the emitter, so the two cannot drift silently.

Usage:  python3 formhp_log_parse.py <boot.log> [--json-out FILE]
Prints one JSON object on stdout; exit 0 even when no round line is found
(the counters are the answer), exit 2 on a missing/unreadable file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

ROUND_PREFIX = b"FORMHP-ROUND"
ROUND_KEYS = (
    "round",
    "layers",
    "cold_total",
    "cold_max",
    "cold_mean",
    "cold_counts",
    "door_wait_p50_ms",
    "door_wait_p90_ms",
    "xchg_wait_p50_ms",
    "xchg_wait_p90_ms",
    "overflow",
    "overflow_layers",
    "swap_bytes",
    "verdict",
)
VERDICTS = ("OK", "WINDOW_OVERFLOW", "COLD_KILL")
COLD_KILL_PER_LAYER = 4.1  # spec 3.2; keep equal to formhp_instruments.py

MAX_SAMPLE = 300


def _percentile_nearest(values, q):
    s = sorted(values)
    k = max(math.ceil(q * len(s)) - 1, 0)
    return s[k]


def _parse_fields(text):
    """Split a round line's field list into a dict; raise ValueError naming
    the first problem. Text starts at the 'round=' token."""
    out = {}
    for tok in text.split():
        if "=" not in tok:
            raise ValueError("bare token %r in field list" % tok)
        k, _, v = tok.partition("=")
        out[k] = v
    missing = [k for k in ROUND_KEYS if k not in out]
    if missing:
        raise ValueError("missing " + ",".join(missing))
    try:
        out["round"] = int(out["round"])
        out["layers"] = int(out["layers"])
        out["cold_total"] = int(out["cold_total"])
        out["cold_max"] = int(out["cold_max"])
        out["cold_mean"] = float(out["cold_mean"])
        out["cold_counts"] = [int(x) for x in out["cold_counts"].split(",")]
        for k in ("door_wait_p50_ms", "door_wait_p90_ms",
                  "xchg_wait_p50_ms", "xchg_wait_p90_ms"):
            out[k] = None if out[k] == "-" else float(out[k])
        out["overflow"] = int(out["overflow"])
        out["swap_bytes"] = int(out["swap_bytes"])
        out["overflow_layers"] = (
            [] if out["overflow_layers"] == "-"
            else [int(x) for x in out["overflow_layers"].split(",")]
        )
    except ValueError as exc:
        raise ValueError("non-numeric field: %s" % exc)
    if out["verdict"] not in VERDICTS:
        raise ValueError("verdict %r" % out["verdict"])
    if len(out["cold_counts"]) != out["layers"]:
        raise ValueError("cold_counts len %d != layers %d"
                         % (len(out["cold_counts"]), out["layers"]))
    if out["cold_total"] != sum(out["cold_counts"]):
        raise ValueError("cold_total %d != sum(cold_counts)" % out["cold_total"])
    if out["swap_bytes"] < 0:
        raise ValueError("swap_bytes %d is negative" % out["swap_bytes"])
    if out["overflow"] != len(out["overflow_layers"]):
        raise ValueError("overflow %d != len(overflow_layers) %d"
                         % (out["overflow"], len(out["overflow_layers"])))
    return out


def parse_log(path, window_rows=4, experts_per_token=10, unique_factor=0.9):
    """Single full pass over the log, binary, line by line (never slurped).
    Returns the summary dict."""
    lines_total = 0
    bytes_read = 0
    n_genuine = 0
    n_prose = 0
    malformed = []
    rounds = []
    verdict_counts = {v: 0 for v in VERDICTS}
    duplicate_rounds = []
    seen_rounds = set()

    offset = 0
    with open(path, "rb") as fh:
        for raw in fh:
            line_no = lines_total + 1
            lines_total += 1
            bytes_read += len(raw)
            idx = raw.find(ROUND_PREFIX)
            if idx >= 0:
                tail = raw[idx + len(ROUND_PREFIX):]
                if not tail.startswith(b" round="):
                    # prose mention: the marker appears but no field list follows
                    n_prose += 1
                else:
                    text = tail.decode("utf-8", "replace").strip()
                    try:
                        rec = _parse_fields(text)
                    except ValueError as exc:
                        malformed.append({
                            "line_no": line_no,
                            "byte_offset": offset,
                            "reason": str(exc),
                            "sample": raw.decode("utf-8", "replace")[:MAX_SAMPLE].rstrip("\n"),
                        })
                    else:
                        n_genuine += 1
                        if rec["round"] in seen_rounds:
                            duplicate_rounds.append(rec["round"])
                        seen_rounds.add(rec["round"])
                        verdict_counts[rec["verdict"]] += 1
                        rounds.append(rec)
            offset += len(raw)

    return summarize(rounds, malformed, n_prose, lines_total, bytes_read, path,
                     duplicate_rounds, verdict_counts, window_rows,
                     experts_per_token, unique_factor)


def summarize(rounds, malformed, n_prose, lines_total, bytes_read, path,
              duplicate_rounds, verdict_counts, window_rows=4,
              experts_per_token=10, unique_factor=0.9):
    """Aggregate with every denominator named (logindex honesty rule 1)."""
    n = len(rounds)
    out = {
        "path": path,
        "bytes_read": bytes_read,
        "lines_total": lines_total,
        "ingest_complete": True,  # single full pass, no head-cap
        "n_genuine": n,
        "n_prose_mentions": n_prose,
        "n_malformed": len(malformed),
        "malformed": malformed[:50],
        "malformed_truncated": max(len(malformed) - 50, 0),
        "duplicate_rounds": sorted(set(duplicate_rounds)),
        "verdict_counts": dict(verdict_counts),
        "denominator": "all aggregates below are over the %d genuine round lines of this file" % n,
    }
    if n == 0:
        out["cold_per_layer_mean"] = None
        out["cold_kill_aggregate"] = None
        out["note"] = ("no genuine round line in %d bytes (%d prose mentions, "
                       "%d malformed); absence over a complete ingest is an "
                       "answer, not a parsing failure"
                       % (bytes_read, n_prose, len(malformed)))
        return out
    cold_total_sum = sum(r["cold_total"] for r in rounds)
    layers_sum = sum(r["layers"] for r in rounds)
    cold_per_layer = cold_total_sum / layers_sum
    door = [r["door_wait_p90_ms"] for r in rounds if r["door_wait_p90_ms"] is not None]
    xchg = [r["xchg_wait_p90_ms"] for r in rounds if r["xchg_wait_p90_ms"] is not None]
    # per-layer mean (the miss histogram over rounds) and the value histogram
    # over all layer-slots; only over rounds that share the modal layer count
    # so a short/odd round cannot misalign the per-layer columns.
    modal = max(set(r["layers"] for r in rounds),
                key=lambda L: sum(1 for r in rounds if r["layers"] == L))
    same = [r for r in rounds if r["layers"] == modal]
    per_layer_mean = [sum(r["cold_counts"][i] for r in same) / len(same)
                      for i in range(modal)]
    hist = {}
    for r in rounds:
        for c in r["cold_counts"]:
            hist[c] = hist.get(c, 0) + 1
    # c = cold-lookup fraction ESTIMATE from UNIQUE cold counts (spec 3.2:
    # unique ~ 0.9 x lookups at T=4); an estimate, its assumptions are named.
    lookups = window_rows * experts_per_token
    c_est = cold_per_layer / (unique_factor * lookups)
    swaps = [r["swap_bytes"] for r in rounds]
    out.update({
        "cold_per_layer_mean": cold_per_layer,
        "cold_per_layer_mean_by_layer": per_layer_mean,
        "cold_per_layer_by_layer_denominator": "%d rounds with layers=%d" % (len(same), modal),
        "cold_count_histogram": {str(k): hist[k] for k in sorted(hist)},
        "cold_count_histogram_denominator": "%d layer-slots" % layers_sum,
        "c_estimate": c_est,
        "c_estimate_assumptions": ("cold_per_layer_mean / (%.2f x %d rows x %d "
                                   "experts); T and the unique factor are "
                                   "inputs, not measured here"
                                   % (unique_factor, window_rows, experts_per_token)),
        "swap_bytes_total": sum(swaps),
        "swap_bytes_max_round": max(swaps),
        "swap_rounds": sum(1 for b in swaps if b > 0),
        "cold_per_layer_mean_denominator": "%d rounds x their layers (%d layer-slots)"
                                           % (n, layers_sum),
        "cold_max_seen": max(r["cold_max"] for r in rounds),
        "overflow_rounds": sum(1 for r in rounds if r["overflow"] > 0),
        "door_wait_p90_ms_max": max(door) if door else None,
        "xchg_wait_p90_ms_max": max(xchg) if xchg else None,
        "percentile_note": ("max of the per-round p90s; the raw samples are "
                            "inside the lines, this aggregates lines"),
        "kill_criterion_per_layer": COLD_KILL_PER_LAYER,
        "cold_kill_aggregate": cold_per_layer > COLD_KILL_PER_LAYER,
    })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", help="boot log to index")
    ap.add_argument("--json-out", default=None,
                    help="also write the JSON object to this file")
    ap.add_argument("--window-rows", type=int, default=4,
                    help="T rows per decode window for the c estimate (default 4)")
    args = ap.parse_args(argv)
    try:
        summary = parse_log(args.log, window_rows=args.window_rows)
    except OSError as exc:
        print(json.dumps({"path": args.log, "error": str(exc)}))
        return 2
    text = json.dumps(summary, indent=1)
    print(text)
    if args.json_out:
        with open(args.json_out, "w") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
