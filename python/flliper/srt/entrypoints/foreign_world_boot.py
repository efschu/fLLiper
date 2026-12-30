# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode boot setup of the V100 world members (13.11.2026, main's point 1): the rank-world numbers of a boot whose V100 ranks are scheduler ranks like the 3080s.

The V100 are members of the Form B rank world (rank_role host,worker,worker,worker,worker; rank-tp-ratio 1,0,0,0,0; ``--rank-gpu-id`` extended by the V100). "TP" is only
the code name of the rank world (no tensor parallelism in Form B). This module DERIVES -- from the launcher's host ordinals and the BDFs of the V100 -- what a boot script puts into the
environment and into the profile's ``--extra-d`` words; nothing is hardcoded about which physical index or BDF is which card (the BDFs come from the caller, the V100 are resolved by BDF in the
namespace of the wrapper at launch, ``foreign_rank_cards``).

  * ``FLLIPER_FOREIGN_RANKS``: one spec per V100, ``mode: scheduler``, tp_rank = len(host ranks) + i, bdf, python only where the caller names one (else the V100 cards' environment, formhp_v100_home)
  * ``DREI_V100_PEERS`` empty (no board peers started by v100_init.sh) and ``FLLIPER_FORMHP_EXTERNAL_PEERS=0`` (nobody is outside the world)
  * ``--tp-size N --rank-gpu-id <host ordinals>,<1000+rank...> --rank-role host,worker,... --rank-tp-ratio 1,0,...`` and the per-rank vectors EXTENDED by one value per V100
    (``--rank-user-reserve-mib`` 0; ``--rank-gpu-memory-mib`` = the V100's NVML total minus the planning corridor)

``--rank-moe-ratio`` / ``--rank-moe-resident-fraction`` need NO V100 values: nf-nvfp4-b.env drops both from the D body for Form B (line 267: "DEAD in Form B ... read by no Form B rank"); the expert
placement is the one central placer's, not a vector of the boot. FLLIPER_FORMHP_PEER_CARDS (the V100 seats' kernel / link / vram / bdf) stays EXACTLY as the profile has it today:
its entries are PARTNER SEATS in rank order (formhp_topology.parse_peer_cards), seats 0..3 = ranks 1..4 in a world of 5 as they were 2 TP peers + 2 external peers in a world of 3.

Pure at import (stdlib). CLI: ``python foreign_world_boot.py --host-ordinals 0,1,2 --foreign 3@0000:14:00.0,4@0000:11:00.0 [--python P] [--totals-mib 16384,16384]``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shlex
import sys
from typing import Dict, List, Optional, Sequence, Tuple

VIRTUAL_ORDINAL_BASE = 1000   # == foreign_rank_cards.FOREIGN_ORDINAL_BASE (pinned by a test; this file stays importable without the package)
PLANNING_CORRIDOR_MIB = 1024   # ~1 GB free per card is the PLAN target, not a runtime gate
_BDF = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")

#: ``--extra-d`` vectors that are EXTENDED by one value per V100.
EXTEND_FILL = {"--rank-user-reserve-mib": "0"}
#: Form A words that nf-nvfp4-b.env drops from the D body (line 267) because no Form B rank reads them -- dropped here too, nothing to extend.
DROPPED = ("--rank-moe-ratio", "--rank-moe-resident-fraction")


class WorldBootError(ValueError):
    """The boot setup of the world members cannot be derived -- by name."""


@dataclasses.dataclass(frozen=True)
class WorldPlan:
    tp_size: int
    rank_gpu_id: Tuple[int, ...]
    rank_role: Tuple[str, ...]
    rank_tp_ratio: Tuple[int, ...]
    foreign_ranks: Tuple[dict, ...]
    gpu_memory_mib_tail: Tuple[int, ...]

    def env(self) -> Dict[str, str]:
        return {
            "FLLIPER_FOREIGN_RANKS": json.dumps(list(self.foreign_ranks), separators=(",", ":")),
            "DREI_V100_PEERS": "",
            "FLLIPER_FORMHP_EXTERNAL_PEERS": "0",
        }

    def extra_d_words(self) -> List[str]:
        """The flags that REPLACE the launcher's (argparse: the last one wins): world size, placement, roles, the first-rank-only attention ratio."""
        return ["--tp-size", str(self.tp_size), "--rank-gpu-id", ",".join(str(g) for g in self.rank_gpu_id),
                "--rank-role", ",".join(self.rank_role), "--rank-tp-ratio", ",".join(str(r) for r in self.rank_tp_ratio)]


def parse_foreign(text: str) -> List[Tuple[int, str]]:
    """``3@0000:14:00.0,4@0000:11:00.0`` (the notation of ``DREI_V100_PEERS``) -> ``[(rank, bdf)]``."""
    out: List[Tuple[int, str]] = []
    for item in [x for x in str(text).replace(" ", ",").split(",") if x]:
        r, sep, b = item.partition("@")
        if not sep or not r.isdigit() or not _BDF.match(b):
            raise WorldBootError(f"foreign entry {item!r}: want <rank>@<bdf> (e.g. 3@0000:14:00.0)")
        out.append((int(r), b.lower()))
    if not out:
        raise WorldBootError("no foreign ranks named")
    return out


def foreign_from_peer_cards(n_host: int, text: str) -> Tuple[List[Tuple[int, str]], List[int]]:
    """The V100 seats of ``FLLIPER_FORMHP_PEER_CARDS`` as the profile has them today: the entries WITH a ``bdf=`` are the foreign cards; seat ``s`` is world rank ``s + 1`` (formhp_topology: partner
    seats in rank order, host = rank 0). Returns ``([(rank, bdf)], [vram_mib])``; a foreign seat without ``vram=`` is a named error (its budget is the profile's number, never a guess)."""
    seats = [x.strip() for x in str(text).split(";")]
    foreign: List[Tuple[int, str]] = []
    vram: List[int] = []
    for s_, item in enumerate(seats):
        kv = dict(p.split("=", 1) for p in item.split(",") if "=" in p)
        if "bdf" not in kv:
            continue
        if "vram" not in kv or not kv["vram"].isdigit():
            raise WorldBootError(f"peer card seat {s_} ({kv.get('name', '?')}) names a bdf but no vram=<MiB>")
        foreign.append((s_ + 1, kv["bdf"].lower()))
        vram.append(int(kv["vram"]))
    if not foreign:
        raise WorldBootError("no seat of the peer cards names a bdf: no foreign card")
    if foreign[0][0] < n_host:
        raise WorldBootError(f"seat {foreign[0][0] - 1} is a foreign card but the first {n_host} ranks are host ranks")
    return foreign, vram


def plan(host_ordinals: Sequence[int], foreign: Sequence[Tuple[int, str]], *, python: str = "", totals_mib: Optional[Sequence[int]] = None,
         corridor_mib: int = PLANNING_CORRIDOR_MIB, budgets_mib: Optional[Sequence[int]] = None) -> WorldPlan:
    host = [int(g) for g in host_ordinals]
    if not host or any(g < 0 or g >= VIRTUAL_ORDINAL_BASE for g in host):
        raise WorldBootError(f"host ordinals {host}: need at least one, each a real CUDA ordinal (< {VIRTUAL_ORDINAL_BASE})")
    f = sorted((int(r), str(b)) for r, b in foreign)
    ranks = [r for r, _ in f]
    if ranks != list(range(len(host), len(host) + len(f))):
        raise WorldBootError(f"foreign ranks {ranks} must continue the world directly after the {len(host)} host rank(s): {list(range(len(host), len(host) + len(f)))} "
                             "(a gap or a rank inside the host range is an external peer, not a world member)")
    if len({b for _, b in f}) != len(f):
        raise WorldBootError(f"a card named twice in {f}: one card per process, one process per V100 rank")
    if budgets_mib is not None:
        if len(budgets_mib) != len(f) or any(int(b) <= 0 for b in budgets_mib):
            raise WorldBootError(f"{list(budgets_mib)} budgets for {len(f)} foreign ranks")
        if totals_mib is not None and any(int(b) > int(t) for b, t in zip(budgets_mib, totals_mib)):
            raise WorldBootError(f"a foreign budget {list(budgets_mib)} MiB exceeds the card total {list(totals_mib)} MiB")
        tail = tuple(int(b) for b in budgets_mib)
    elif totals_mib is not None:
        if len(totals_mib) != len(f):
            raise WorldBootError(f"{len(totals_mib)} totals for {len(f)} foreign ranks")
        tail = tuple(int(t) - int(corridor_mib) for t in totals_mib)
        if any(t <= 0 for t in tail):
            raise WorldBootError(f"a foreign card total {list(totals_mib)} MiB leaves nothing after the planning corridor {corridor_mib} MiB")
    else:
        tail = ()
    n = len(host) + len(f)
    return WorldPlan(
        tp_size=n,
        rank_gpu_id=tuple(host) + tuple(VIRTUAL_ORDINAL_BASE + r for r in ranks),
        rank_role=("host",) + ("worker",) * (n - 1),
        rank_tp_ratio=(1,) + (0,) * (n - 1),
        foreign_ranks=tuple({"tp_rank": r, "bdf": b, **({"python": python} if python else {}), "mode": "scheduler"} for r, b in f),
        gpu_memory_mib_tail=tail,
    )


def extend_extra_d(extra_d: str, p: WorldPlan) -> Tuple[str, List[str]]:
    """The profile's ``--extra-d`` text brought to the world: ``--rank-role`` / ``--rank-tp-ratio`` it carries are REPLACED by the world's (the profile's value must be the host world's, same length),
    ``--rank-user-reserve-mib`` is extended by one 0 per V100, ``--rank-moe-ratio`` / ``--rank-moe-resident-fraction`` are DROPPED exactly as ``nf-nvfp4-b.env`` drops them for Form B (they are Form A
    ownership words, read by no Form B rank: nf-nvfp4-b.env:54 and :267), and ``--tp-size`` / ``--rank-gpu-id`` / ``--rank-gpu-memory-mib`` are NOT touched here: the launcher extends its own (``launcher._world_member_rank_gpu_id``, argv_d) from the same
    ``FLLIPER_FOREIGN_RANKS`` + ``FLLIPER_FORMHP_PEER_CARDS``. Returns ``(text, notes)``."""
    words = shlex.split(extra_d)
    notes: List[str] = []
    n_f = len(p.foreign_ranks)
    n_h = p.tp_size - n_f
    out: List[str] = []
    i = 0
    seen = set()
    while i < len(words):
        w = words[i]
        has_val = i + 1 < len(words)
        if w in DROPPED and has_val:
            notes.append(f"{w} {words[i + 1]} dropped (Form B: read by no rank, nf-nvfp4-b.env:267)")
            i += 2
            continue
        if w in ("--tp-size", "--rank-gpu-id") and has_val:
            raise WorldBootError(f"the profile's --extra-d already carries {w}: it would collide with the world replacement")
        if w in ("--rank-role", "--rank-tp-ratio") and has_val:
            want = p.rank_role if w == "--rank-role" else tuple(str(r) for r in p.rank_tp_ratio)
            vals = words[i + 1].split(",")
            if len(vals) not in (n_h, p.tp_size):
                raise WorldBootError(f"the profile's {w} {words[i + 1]} has {len(vals)} value(s), neither the host world's {n_h} nor the world's {p.tp_size}")
            out += [w, ",".join(str(v) for v in want)]
            seen.add(w)
            i += 2
            continue
        if w in EXTEND_FILL and has_val:
            vals = words[i + 1].split(",")
            if len(vals) == n_h:
                vals = vals + [EXTEND_FILL[w]] * n_f
            elif len(vals) != p.tp_size:
                raise WorldBootError(f"the profile's {w} {words[i + 1]} has {len(vals)} value(s), neither the host world's {n_h} nor the world's {p.tp_size}")
            out += [w, ",".join(vals)]
            i += 2
            continue
        out.append(w)
        i += 1
    for w, v in (("--rank-role", ",".join(p.rank_role)), ("--rank-tp-ratio", ",".join(str(r) for r in p.rank_tp_ratio))):
        if w not in seen:
            out += [w, v]
    return " ".join(shlex.quote(x) for x in out), notes


def extend_vectors(extra_d: str, n_members: int) -> Tuple[str, List[str]]:
    """What the LAUNCHER does with the profile's ``--extra-d`` when the world has ``n_members`` V100 members (no profile edit, no staging sed): the per-rank vectors the profile carries for the host world
    get one value per member appended -- ``--rank-role`` ``worker``, ``--rank-tp-ratio`` ``0``, ``--rank-user-reserve-mib`` ``0`` -- and the Form A expert words (``--rank-moe-ratio`` /
    ``--rank-moe-resident-fraction``) are dropped as nf-nvfp4-b.env:267 drops them. A vector that already has the world's length is left alone. Returns ``(text, notes)``."""
    n = int(n_members)
    fill = {"--rank-role": "worker", "--rank-tp-ratio": "0", "--rank-user-reserve-mib": "0"}
    words = shlex.split(extra_d)
    out: List[str] = []
    notes: List[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        has_val = i + 1 < len(words)
        if w in DROPPED and has_val:
            notes.append(f"{w} {words[i + 1]} dropped (Form B: read by no rank, nf-nvfp4-b.env:267)")
            i += 2
            continue
        if w in fill and has_val:
            vals = words[i + 1].split(",")
            out += [w, ",".join(vals + [fill[w]] * n)]
            notes.append(f"{w} {words[i + 1]} -> {out[-1]}")
            i += 2
            continue
        out.append(w)
        i += 1
    return " ".join(shlex.quote(x) for x in out), notes


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--host-ordinals", required=True)
    ap.add_argument("--foreign", default="", help="<rank>@<bdf>,... (or --peer-cards)")
    ap.add_argument("--peer-cards", default="", help="the profile's FLLIPER_FORMHP_PEER_CARDS: foreign seats = entries with bdf=, budgets = their vram=")
    ap.add_argument("--python", default="", help="another interpreter for the V100 ranks")
    ap.add_argument("--totals-mib", default="")
    ap.add_argument("--corridor-mib", type=int, default=PLANNING_CORRIDOR_MIB)
    ns = ap.parse_args(argv)
    try:
        host = [int(x) for x in ns.host_ordinals.split(",") if x]
        if ns.peer_cards:
            foreign, vram = foreign_from_peer_cards(len(host), ns.peer_cards)
        else:
            foreign, vram = parse_foreign(ns.foreign), None
        p = plan(host, foreign, python=ns.python, totals_mib=[int(x) for x in ns.totals_mib.split(",") if x] or None, corridor_mib=ns.corridor_mib,
                 budgets_mib=vram)
    except WorldBootError as exc:
        print(f"foreign_world_boot: {exc}", file=sys.stderr)
        return 2
    for k, v in p.env().items():
        print(f"{k}={shlex.quote(v)}")
    print("EXTRA_D_WORDS=" + shlex.quote(" ".join(p.extra_d_words())))
    if p.gpu_memory_mib_tail:
        print("RANK_GPU_MEMORY_MIB_TAIL=" + ",".join(str(t) for t in p.gpu_memory_mib_tail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
