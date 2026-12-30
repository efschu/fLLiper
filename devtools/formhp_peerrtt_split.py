#!/usr/bin/env python3
"""formhp_peerrtt_split -- where the per-layer peer round trip of a captured Form B decode window goes (formhp-peerrtt-1026).

Stdlib-only (runs on the rig host against 100-500 MB boot logs without a flliper import), reads the two instrument lines that carry the
numbers and joins them:

  * host, ``FORMHP-GRAPHCLOCK``: ``peer_rtt_layer_us`` (request stored -> both partials in), ``host_tier_ms`` (what the host does meanwhile)
    and the legs ``put_pay_us put_rb_us seat0_us seat1_us skew_us detect_us``;
  * every peer, ``FORMHP-PEERGRAPH rank=<r>``: ``turn_layer_us`` (flag seen -> partial flag stored on the peer's own clock) =
    ``hdr_us + copy_us + compute_layer_us + put_us`` and ``put_us = payload_us + readback_us``.

The join is MEDIAN-BASED (a median of the host's per-layer round trip against medians of the peer's terms): an estimate of where the
time sits, not a per-layer identity -- the two cards' %globaltimer clocks are not synchronised, so nothing is subtracted across cards
except whole intervals measured on ONE card:

    extern   = seat_rtt - (peer turn)        what is NOT the peer's own work: the request's flight + the peer's poll detection (hin) and
                                             the partial's flight + the host's poll + header check (back)
    back     ~ readback_us / 2 + detect_us   readback_us is the peer's own measurement of one PCIe round trip to the host RAM (a
                                             non-posted read behind the payload): the partial flag's flight is about half of it
    hin      = extern - back                 (the remainder; includes the peer's poll detection of the request)

Every partner seat has its line (``FORMHP-PEERSKEW rank=0``: the round trip of a seat in every layer, by the host card's clock); a log without them has the two seats of GRAPHCLOCK. ``way_us`` = extern, the way there and
back of a layer in which this seat was asked: what changes when its data take another way.

One line per boot on stdout (JSON with --json). Every figure names its denominator (the number of lines it is a median over).
Usage: python3 formhp_peerrtt_split.py <boot.log> [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Dict, List, Optional

KV = re.compile(r"(\w+)=([^\s]+)")
GRAPHCLOCK = "FORMHP-GRAPHCLOCK"
PEERGRAPH = "FORMHP-PEERGRAPH rank="
PEERSKEW = "FORMHP-PEERSKEW rank=0 "
SEAT_VEC = re.compile(r"\bseat(\d+)_med_us=([0-9.,\-]+)")


def _first(v: Optional[str]) -> Optional[float]:
    """``med/max`` -> med; ``-`` / missing -> None."""
    if v is None or v == "-":
        return None
    try:
        return float(v.split("/")[0])
    except ValueError:
        return None


def _median(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return s[len(s) // 2]


def parse(path: str) -> Dict[str, object]:
    host: List[Dict[str, str]] = []
    peers: Dict[str, List[Dict[str, str]]] = {}
    seats: Dict[int, List[float]] = {}
    lines = 0
    with open(path, "rb") as f:
        for raw in f:
            lines += 1
            if b"FORMHP-GRAPHCLOCK rank=" not in raw and b"FORMHP-PEERGRAPH rank=" not in raw and PEERSKEW.encode() not in raw:
                continue
            line = raw.decode("utf-8", "replace")
            if PEERSKEW in line:                             # a value a layer, "-" = the seat was not asked there
                for s, vec in SEAT_VEC.findall(line):
                    seats.setdefault(int(s), []).extend(float(v) for v in vec.split(",") if v not in ("", "-"))
                continue
            body = line.split("(", 1)[0]  # the legend in parentheses is prose
            if PEERGRAPH in line:
                kv = dict(KV.findall(body[body.index("FORMHP-PEERGRAPH") :]))
                peers.setdefault(kv.get("rank", "?"), []).append(kv)
            elif GRAPHCLOCK + " rank=" in line:
                host.append(dict(KV.findall(body[body.index(GRAPHCLOCK) :])))
    return {"lines": lines, "host": host, "peers": peers, "seats": seats}


def split(parsed: Dict[str, object]) -> Dict[str, object]:
    host: List[Dict[str, str]] = parsed["host"]  # type: ignore[assignment]
    peers: Dict[str, List[Dict[str, str]]] = parsed["peers"]  # type: ignore[assignment]
    med = lambda key, rows: _median([v for v in (_first(r.get(key)) for r in rows) if v is not None])  # noqa: E731
    out: Dict[str, object] = {"graphclock_lines": len(host), "peers": {}}
    for k in ("peer_rtt_layer_us", "put_pay_us", "put_rb_us", "seat0_us", "seat1_us", "skew_us", "detect_us"):
        out[k] = med(k, host)
    ht = med("host_tier_ms", host)
    out["host_tier_layer_us"] = None if ht is None else ht * 1e3 / 48.0
    legs: Dict[str, Dict[str, Optional[float]]] = {}
    for rank, rows in sorted(peers.items()):
        legs[rank] = {k: med(k, rows) for k in ("turn_layer_us", "hdr_us", "copy_us", "compute_layer_us", "put_us", "payload_us", "readback_us",
                                               "host_turn_us", "wait_layer_us")}
        legs[rank]["lines"] = len(rows)  # type: ignore[assignment]
    out["peers"] = legs
    # per seat: the host's seat round trip minus that peer's own turn
    seats = {"1": out.get("seat0_us"), "2": out.get("seat1_us")}
    slow: Optional[float] = None
    every: Dict[int, List[float]] = parsed.get("seats") or {}  # type: ignore[assignment]
    for rank, d in sorted(legs.items()):
        s = int(rank) - 1 if rank.isdigit() else -1          # (rank r = partner seat r - 1)
        seat = _median(every[s]) if every.get(s) else {0: out.get("seat0_us"), 1: out.get("seat1_us")}.get(s)
        turn = d.get("turn_layer_us")
        d["seat_rtt_us"] = seat
        if seat is not None and turn is not None:
            d["extern_us"] = d["way_us"] = seat - turn
            rb, det = d.get("readback_us"), out.get("detect_us")
            if rb is not None and isinstance(det, float):
                d["back_est_us"] = rb / 2.0 + det
                d["hin_est_us"] = d["extern_us"] - d["back_est_us"]
            slow = d["extern_us"] if slow is None else max(slow, d["extern_us"])
    out["extern_us_slowest_peer"] = slow
    out["_seats"] = seats
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = split(parse(a.log))
    except OSError as e:
        print(f"cannot read {a.log}: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(res, indent=1, sort_keys=True, default=str))
        return 0
    f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    print(f"peer_rtt_layer_us={f(res['peer_rtt_layer_us'])} (median over {res['graphclock_lines']} GRAPHCLOCK lines) "  # type: ignore[arg-type]
          f"host_tier_layer_us={f(res['host_tier_layer_us'])} extern_us_slowest_peer={f(res['extern_us_slowest_peer'])}")  # type: ignore[arg-type]
    print("host legs: " + " ".join(f"{k}={f(res[k])}" for k in ("put_pay_us", "put_rb_us", "seat0_us", "seat1_us", "skew_us", "detect_us")))  # type: ignore[arg-type]
    for rank, d in res["peers"].items():  # type: ignore[union-attr]
        print(f"peer rank {rank} ({d.get('lines')} PEERGRAPH lines): " + " ".join(
            f"{k}={f(d.get(k))}" for k in ("turn_layer_us", "hdr_us", "copy_us", "compute_layer_us", "payload_us", "readback_us", "seat_rtt_us",
                                          "extern_us", "back_est_us", "hin_est_us")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
