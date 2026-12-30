# SPDX-License-Identifier: Apache-2.0
"""Reads the files of FORMHP-PASS-SKETCH (formhp_pass_sketch): does each prompt pass add up by itself, and where do passes over the same prompt part first?

    python3 -I formhp_pass_compare.py <folder with the .tly files> [--rows N] [--far F]

A PASS BY ITSELF (every part of a window's result is known card by card, as four sums a row): what arrived at a partner is what the host sent; the host's own part, the shared expert and the partners' answers
give the total behind them; the streamed, the rescued and the processor's parts on top of it give the result. What a card without a file of its own gave (recorded bodies) is what is left over: it has to be
nothing in rows that asked that card for nothing.

PASSES OVER THE SAME PROMPT (as many rows behind as many tokens, the same experts chosen in the first layer): the middle one of all is the measure, row by row. A row is off at a step where it lies further from
it than ``--far`` times what is usual there (and 3 %). The FIRST step at which rows are off that were not off before is where the pass went wrong: ``in`` = between the experts of the layer before and those of
this one (attention or linear attention, per-layer embeddings), ``out`` = the experts of this layer. For ``out`` the expert the rows have in common is named, with the place it lay in and the card that computed
it. The states a pass begins with and leaves are compared alike, and what the next piece of the same request begins with against what the piece before it left.

NO NUMBERS (NaN, inf; FLLIPER_FORMHP_FRESH_FILL=1 fills fresh memory with them): the first place of a pass where a sum is none is named -- layer, step, card, rows --, and that pass is no measure for the others:
the middle one is taken of the passes that are numbers throughout, a row that is none lies infinitely far from it.

numpy only: it runs where the files are, or where they were copied to."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAGIC = b"PASSTLY1"
#: a pass by itself may be off by this much of its parts' size (the answers travel in BF16)
TOL = 0.03
#: a row counts as off from this relative distance on, whatever is usual
LEAST = 0.03


def read(path: str) -> Dict[str, Any]:
    """One file: head, tables, and ``x``: name -> layer -> [(piece, values)]."""
    raw = np.fromfile(path, np.uint8)
    if raw.size < 16 or raw[-8:].tobytes() != MAGIC:
        raise ValueError(f"{path}: not a file of this kind, or not finished")
    n = int.from_bytes(raw[-16:-8].tobytes(), "little")
    got = json.loads(raw[-16 - n:-16].tobytes())
    x: Dict[str, Dict[int, List[Tuple[int, Any]]]] = {}
    for name, layer, chunk, dtype, shape, at in got.pop("index"):
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        x.setdefault(name, {}).setdefault(layer, []).append((chunk, raw[at:at + size].view(dtype).reshape(shape)))
    got["x"] = x
    return got


class Pass:
    """One pass: the host's file and the partners' ones."""

    def __init__(self, host: Dict[str, Any], partners: Dict[int, Dict[str, Any]]):
        self.host, self.partners, h = host, partners, host["head"]
        self.round, self.rows, self.t, self.rids, self.prefix = h["round"], h["rows"], h["t"], h.get("rids") or [], h.get("prefix_lens") or [h.get("prefix", -1)]
        self.short, self.failed = bool(h.get("short")), h.get("failed") or ""
        self.layers = sorted(host["x"].get("in.sums", {}))

    @property
    def name(self) -> str:
        return f"round {self.round} {time.strftime('%H:%M:%SZ', time.gmtime(self.t))} {','.join(self.rids) or '-'} ({self.rows} rows behind {','.join(map(str, self.prefix))})"

    def sums(self, name: str, layer: int) -> Optional[Any]:
        """The host's ``[rows, 4]`` of one step or part, None where there is none."""
        got = self.host["x"].get(name + ".sums", {}).get(layer)
        return None if got is None else np.concatenate([x for _c, x in sorted(got, key=lambda p: p[0])]).astype(np.float64)

    def ids(self, layer: int) -> Any:
        return self.host["x"]["ids"][layer][0][1]

    def edge(self, layer: int) -> Tuple[Optional[Any], Optional[Any]]:
        """(``[rows, 2]`` the last expert a row chose and the first it left out, ``[rows, 2]`` the router's numbers for the two); (None, None): not in the file, or of another window."""
        got = [self.host["x"].get(name, {}).get(layer) for name in ("edge.ids", "edge.logits")]
        if None in got:
            return None, None
        e, v = got[0][0][1], got[1][0][1]
        ids = self.ids(layer)
        return (e, v.astype(np.float64)) if len(e) == len(ids) and ((ids == e[:, :1]).any(-1) | (ids < 0).any(-1)).all() else (None, None)

    def blocks(self, layer: int) -> Optional[Tuple[Any, Any, Tuple[int, int]]]:
        """Of the pass's last row in a sparse layer: (the blocks it chose, every block's number, (first, end) of the blocks it could see); None: not in the file."""
        got = [self.host["x"].get(name, {}).get(layer) for name in ("blocks", "scores", "scores.span")]
        if None in got:
            return None
        chosen, scores, span = (g[-1][1][0] for g in got)
        return np.unique(chosen[chosen >= 0]), scores.astype(np.float64), (int(span[0]), int(span[1]))

    def table(self, layer: int) -> Optional[List[Any]]:
        """(tier, slot, row in host RAM) of every expert."""
        got = [t for t in self.host.get("tiers", ()) if t[0] <= layer]
        return [np.asarray(x[layer]) for x in got[-1][1:]] if got else None

    def share(self, layer: int) -> Tuple[Dict[int, int], Dict[int, int], List[int]]:
        """(expert -> the card that took it over, row in host RAM -> the card that streamed it, the dropped rows)."""
        for at, (names, owners), cold, dropped in self.host.get("shares", ()):
            if at == layer:
                return dict(zip(names, owners)), {r: int(card) for card, rows in cold.items() for r in rows}, dropped
        return {}, {}, []

    def asked(self, rank: int, layer: int) -> Optional[Any]:
        """bool ``[rows]``: the row has an expert card ``rank`` was to compute."""
        table, (code, card) = self.table(layer), self.host.get("codes", {}).get(str(rank), (-1, -1))
        if table is None:
            return None
        taken, cold, _dropped = self.share(layer)
        mine = table[0] == code
        for e, owner in taken.items():
            mine[e] = owner == card
        rows = [r for r, c in cold.items() if c == card]
        if rows:
            mine = mine | ((table[0] == 3) & np.isin(table[2], rows))
        ids = self.ids(layer)
        return ((ids >= 0) & mine[np.where(ids >= 0, ids, 0)]).any(-1)

    def of_partner(self, rank: int, name: str, layer: int) -> Tuple[Optional[Any], Optional[Any]]:
        """(the partner's sums laid on the pass's rows, which rows it had); (None, None): no file or nothing of the kind."""
        f = self.partners.get(rank)
        got = f["x"].get(name + ".sums", {}).get(layer) if f is not None else None
        if got is None:
            return None, None
        dense = {(at, chunk): n for at, chunk, n in f["dense"]}
        out, had, at = np.zeros((self.rows, 4)), np.zeros(self.rows, bool), 0
        for chunk, x in sorted(got, key=lambda p: p[0]):
            n = dense.get((layer, chunk), len(x))
            rows = np.arange(at, at + n)
            if (layer, chunk) in dense:
                rows = at + np.flatnonzero(self.asked(rank, layer)[at:at + n])[:len(x)]
            out[rows], had[rows] = x[:len(rows)], True
            at += n
        return out, had

    def by_whom(self, layer: int, e: int, rows: Any) -> str:
        """Which calls were handed expert ``e`` for the rows that chose it, out of the tallies: ``own``, ``cold``, ``zc``, ``door`` .. on the host, ``r1.relief`` .. on a partner."""
        ids, found = self.ids(layer), {}
        rows = [int(r) for r in rows if (ids[int(r)] == e).any()]
        digit = {r: int(np.flatnonzero(ids[r] == e)[0]) for r in rows}
        def look(name: str, values: Any, at: Dict[int, int]) -> None:
            for j, who in enumerate(name[:-6].split(",")):
                n = sum(int(values[j][at[r]] // 4) >> (2 * digit[r]) & 3 for r in rows if r in at)
                if n and who != "want":
                    found[who] = found.get(who, 0) + n
        for name, layers in self.host["x"].items():
            for _chunk, x in layers.get(layer, ()) if name.endswith(".tally") else ():
                look(name, x, {r: r for r in rows})
        for rank, f in self.partners.items():
            dense = {(at, chunk): n for at, chunk, n in f["dense"]}
            for name, layers in f["x"].items():
                first = 0
                for chunk, x in sorted(layers.get(layer, ()), key=lambda p: p[0]) if name.endswith(".tally") else ():
                    n = dense.get((layer, chunk), x.shape[1])
                    lie = first + np.flatnonzero(self.asked(rank, layer)[first:first + n])[:x.shape[1]] if (layer, chunk) in dense else np.arange(first, first + n)
                    look(",".join(f"r{rank}.{w}" for w in name[:-6].split(",")) + ".tally", x, {int(r): i for i, r in enumerate(lie)})
                    first += n
        return ", ".join(f"{who} ({n} rows)" for who, n in sorted(found.items(), key=lambda p: -p[1])) or "a card without a file"

    def where(self, layer: int, e: int) -> str:
        """In words: where an expert lay and who was to compute it."""
        table = self.table(layer)
        if table is None:
            return f"expert {e}"
        taken, cold, dropped = self.share(layer)
        tier, slot, row = (int(c[e]) for c in table)
        text = f"expert {e}: tier {tier}, slot {slot}, row in host RAM {row}"
        if e in taken:
            text += f", taken over by card {taken[e]}"
        if tier == 3 and not self.short:
            text += f", streamed by card {cold[row]}" if row in cold else ", dropped (rescued or on the processor)" if row in dropped else ", streamed by nobody named"
        return text


def load(folder: str) -> List[Pass]:
    """Every pass of a folder, in the order of time."""
    files = []
    for path in sorted(glob.glob(os.path.join(folder, "*.tly"))):
        try:
            files.append(read(path))
        except ValueError as exc:
            print("left out:", exc)
    hosts = [f for f in files if f["head"]["rank"] == 0 or "peers" in f and f["peers"] or f["x"].get("ids")]
    out = []
    for h in hosts:
        mine = {f["head"]["rank"]: f for f in files if f is not h and f["head"]["round"] == h["head"]["round"] and abs(f["head"]["t"] - h["head"]["t"]) < 60 and not f["x"].get("ids")}
        out.append(Pass(h, mine))
    return sorted(out, key=lambda p: p.t)


def size(x: Any) -> Any:
    return np.sqrt((np.asarray(x, np.float64) ** 2).sum(-1))


def numbers(x: Any) -> Any:
    """bool ``[rows]``: every one of the row's sums is a number."""
    return np.isfinite(np.asarray(x, np.float64)).all(-1)


def middle(x: Any) -> float:
    """The median of those that are numbers."""
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else 0.0


#: the steps of a layer in the order their sums are made: (name in the file, on a partner, in words)
STEPS = (("in", False, "in front of the experts"), ("in", True, "what arrived at rank {}"), ("own", False, "the host's own experts"), ("shared", False, "the shared expert"),
         ("own", True, "rank {}'s own experts"), ("cold", True, "rank {}'s experts out of host RAM"), ("relief", True, "the experts rank {} took over"), ("out", True, "what rank {} sent"),
         ("mid", False, "the total with the partners' answers"), ("cold", False, "the streamed experts"), ("rescued", False, "the rescued experts"), ("cpu.some", False, "the processor's part"),
         ("cpu", False, "the processor's part"), ("out", False, "behind the experts"))


def no_numbers(p: Pass, most: int = 8) -> List[str]:
    """Where a pass stops being numbers, in words: the state it began with, else the first layer with such a sum and there every step whose rows were numbers until then (the parts of a sum stand beside one
    another: each is named, the sum they go into is not). [] = it is numbers throughout."""
    begun = sorted((layer, kind) for (kind, layer), v in states(p, "state0").items() if not np.isfinite(v).all())
    if begun:
        return ["the state the pass begins with is no number: " + ", ".join(f"{kind} of layer {layer}" for layer, kind in begun[:most]) + (f" and {len(begun) - most} more" if len(begun) > most else "")]
    for layer in p.layers:
        out, sick, beside = [], np.zeros(p.rows, bool), np.zeros(p.rows, bool)
        for name, partner, words in STEPS:
            part, new = name in ("own", "shared", "cold", "relief", "rescued", "cpu.some", "cpu"), np.zeros(p.rows, bool)
            if not part:
                sick, beside = sick | beside, np.zeros(p.rows, bool)
            for rank in sorted(p.partners) if partner else (0,):
                if partner:
                    x, had = p.of_partner(rank, name, layer)
                    ill = None if x is None else had & ~numbers(x)
                elif name == "cpu.some":
                    ill = np.zeros(p.rows, bool)
                    for (_c, rows), (_d, x) in zip(p.host["x"].get("cpu.rows", {}).get(layer, ()), p.host["x"].get("cpu.some_sums", {}).get(layer, ())):
                        ill[np.asarray(rows)[~numbers(x)]] = True
                else:
                    x = p.sums(name, layer)
                    ill = None if x is None else ~numbers(x)
                if ill is not None and (ill & ~sick).any():
                    r = np.flatnonzero(ill & ~sick)
                    out.append(f"layer {layer}: no number: {words.format(rank)}: {len(r)} rows, {spans(r)}")
                    new |= ill
            beside, sick = (beside | new, sick) if part else (beside, sick | new)
        if out:
            return out[:most]
    left = sorted((layer, kind) for (kind, layer), v in states(p, "state1").items() if not np.isfinite(v).all())
    return ["the state the pass leaves is no number: " + ", ".join(f"{kind} of layer {layer}" for layer, kind in left[:most])] if left else []


def adds_up(p: Pass) -> List[str]:
    """What does not add up in one pass, in words; [] = everything does."""
    bad: List[str] = no_numbers(p)

    def hold(layer: int, what: str, left: Any, scale: Any, rows: Optional[Any] = None) -> None:
        """``left``: what is over where nothing should be. (Rows that are no numbers are named above.)"""
        left, scale = np.where(numbers(left)[:, None], left, 0.0), np.where(np.isfinite(scale), scale, 0.0)
        scale = scale + 0.1 * middle(scale) + 1e-30
        off = size(left) > TOL * scale
        if rows is not None:
            off &= rows
        if off.any():
            r = np.flatnonzero(off)
            bad.append(f"layer {layer}: {what}: {len(r)} rows, {spans(r)}, up to {float((size(left) / scale)[r].max()):.2f} of their size")

    for layer in p.layers:
        sent = p.sums("in", layer)
        for rank in sorted(p.partners):
            got, had = p.of_partner(rank, "in", layer)
            if got is not None:
                hold(layer, f"rows arrived at rank {rank} other than they were sent", got - np.where(had[:, None], sent, 0.0), size(sent), had)
        parts = [p.sums(n, layer) for n in ("own", "shared", "cold", "rescued")]
        own, shared, cold, rescued = (x if x is not None else np.zeros((p.rows, 4)) for x in parts)
        mid, out = p.sums("mid", layer), p.sums("out", layer)
        if p.short or mid is None or out is None:
            continue
        rest, scale = mid - own - shared, size(own) + size(shared)
        for rank in sorted(p.partners):
            x, _had = p.of_partner(rank, "out", layer)
            if x is not None:
                rest, scale = rest - x, scale + size(x)
                inside = [y for y in (p.of_partner(rank, n, layer)[0] for n in ("own", "cold", "relief")) if y is not None]
                hold(layer, f"rank {rank} sent other than the sum of its parts", x - sum(inside), sum(size(y) for y in inside))
        silent = [r for r in p.host.get("peers", ()) if r not in p.partners]
        asked = np.zeros(p.rows, bool)
        for rank in silent:
            a = p.asked(rank, layer)
            asked |= a if a is not None else True
        hold(layer, "the answers added are not those the partners sent" + (f" (rows that asked ranks {silent} for nothing)" if silent else ""), rest, scale + size(mid), ~asked)
        cpu = np.zeros((p.rows, 4))
        for (_c, rows), (_d, x) in zip(p.host["x"].get("cpu.rows", {}).get(layer, ()), p.host["x"].get("cpu.some_sums", {}).get(layer, ())):
            np.add.at(cpu, rows, x)
        whole = p.sums("cpu", layer)
        cpu = cpu + (whole if whole is not None else 0.0)
        hold(layer, "the result is not the total with the streamed, the rescued and the processor's parts", out - mid - cold - rescued - cpu, size(out) + size(cold) + size(rescued) + size(cpu))
    return bad


def spans(rows: Sequence[int], most: int = 6) -> str:
    """Row numbers, short: 3-9, 12, 40-41, .."""
    out: List[List[int]] = []
    for r in rows:
        if out and int(r) == out[-1][1] + 1:
            out[-1][1] = int(r)
        else:
            out.append([int(r), int(r)])
    return "rows " + ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in out[:most]) + (f" and {len(out) - most} stretches more" if len(out) > most else "")


def equal(passes: List[Pass]) -> List[List[Pass]]:
    """Passes over the same rows: as many, behind as many, the same experts chosen by nearly every row in the first layer."""
    groups: List[List[Pass]] = []
    for p in passes:
        if p.failed or not p.layers:
            continue
        for g in groups:
            q = g[0]
            if (p.rows, p.prefix, p.layers) == (q.rows, q.prefix, q.layers) and float((np.sort(p.ids(p.layers[0]), -1) == np.sort(q.ids(q.layers[0]), -1)).all(-1).mean()) > 0.9:
                g.append(p)
                break
        else:
            groups.append([p])
    return groups


def distances(xs: List[Any], good: Any) -> Tuple[Any, float]:
    """(``[passes, rows]`` relative distance of every row from the middle one of the ``good`` passes, what is usual among those). A row that is no number: infinitely far."""
    x = np.stack(xs)
    ref = np.median(x[good], 0)
    n = size(ref)
    fine = numbers(x)
    d = np.where(fine, size(np.where(fine[..., None], x, 0.0) - ref) / (n + 0.1 * np.median(n) + 1e-30), np.inf)
    return d, float(np.median(d[good]))


def measures(group: List[Pass]) -> Any:
    """bool ``[passes]``: numbers throughout -- the middle one is taken of these."""
    return np.array([not no_numbers(p) for p in group])


def first_steps(group: List[Pass], far: float) -> List[List[Dict[str, Any]]]:
    """Per pass the steps at which rows go off that were not off before, in the order of the pass. (At least two of them have to be numbers throughout.)"""
    good = measures(group)
    out: List[List[Dict[str, Any]]] = [[] for _ in group]
    was = np.zeros((len(group), group[0].rows), bool)
    for layer in group[0].layers:
        for step in ("in", "out"):
            xs = [p.sums(step, layer) for p in group]
            if any(x is None for x in xs):
                continue
            d, usual = distances(xs, good)
            by_row = np.median(d[good], 0)
            off = d > np.maximum(LEAST, far * np.maximum(usual, by_row))
            for k, p in enumerate(group):
                new = np.flatnonzero(off[k] & ~was[k])
                if len(new):
                    out[k].append(dict(layer=layer, step=step, rows=new, far=float(d[k][new].max()), usual=usual, all=int(off[k].sum())))
            was |= off
    return out


def common_experts(p: Pass, others: List[Pass], layer: int, rows: Any, most: int = 3) -> List[Tuple[int, int, int]]:
    """(expert, how many of ``rows`` chose it, how many rows of the pass did), the ones the rows have in common first. Rows that chose other experts than in the other passes are no witnesses."""
    ids = p.ids(layer)
    e, n = np.unique(ids[rows][ids[rows] >= 0], return_counts=True)
    every = np.array([(ids == x).any(-1).sum() for x in e])
    order = np.argsort(-(n / len(rows)) * (n / np.maximum(1, every)))
    return [(int(e[i]), int(n[i]), int(every[i])) for i in order[:most]]


def tell(p: Pass, others: List[Pass], s: Dict[str, Any]) -> List[str]:
    """One first step, in words."""
    rows = s["rows"]
    far = f"up to {s['far']:.2f}" if np.isfinite(s["far"]) else "no numbers among them"
    out = [f"    layer {s['layer']} {'behind the experts' if s['step'] == 'out' else 'in front of the experts'}: {len(rows)} rows off for the first time, {far} (usual {s['usual']:.4f}); {spans(rows)}"]
    if s["step"] == "out":
        q = others[0]
        other = (np.sort(p.ids(s["layer"])[rows], -1) != np.sort(q.ids(s["layer"])[rows], -1)).any(-1)
        if other.any():
            out.append(f"      {int(other.sum())} of them chose other experts than the same row of round {q.round}: a choice between near equals, not a wrong result by itself")
            out += [f"        {line}" for line in choices(p, q, s["layer"], rows[other])]
        same = rows[~other]
        for e, n, every in common_experts(p, others, s["layer"], same) if len(same) else ():
            if n * 2 >= len(same) or n == every:
                out.append(f"      {n} of {len(same)} have {p.where(s['layer'], e)}, computed by {p.by_whom(s['layer'], e, same)} (chosen by {every} rows of the pass)")
                out.append(f"        in round {q.round} {q.where(s['layer'], e)}, computed by {q.by_whom(s['layer'], e, same)}")
    return out


def choices(p: Pass, q: Pass, layer: int, rows: Any, most: int = 3) -> List[str]:
    """How near the last choice of ``rows`` was in both passes, in words (files that hold it: formhp_route_edge)."""
    out = []
    for r in [int(r) for r in rows][:most]:
        words = []
        for x in (p, q):
            e, v = x.edge(layer)
            if e is not None:
                words.append(f"round {x.round} took {int(e[r, 0])} ({v[r, 0]:.4f}) and left {int(e[r, 1])} ({v[r, 1]:.4f})")
        if words:
            out.append(f"row {r}: " + "; ".join(words))
    return out


def block_changes(group: List[Pass], most: int = 6) -> List[List[str]]:
    """Per pass, in words: the sparse layers whose last row chose other blocks than most passes did there, the ones it lacks and the ones it has for them, each with its number and the place it has among all."""
    out: List[List[str]] = [[] for _ in group]
    for layer in sorted(group[0].host["x"].get("blocks", {})):
        got = [p.blocks(layer) for p in group]
        if any(g is None for g in got):
            continue
        n = max(len(g[1]) for g in got)
        taken = np.zeros((len(group), n), bool)
        for t, (chosen, _s, _span) in zip(taken, got):
            t[chosen] = True
        usual = taken.sum(0) * 2 > len(group)
        for k, (_c, s, (a, b)) in enumerate(got):
            lacks, has = np.flatnonzero(usual & ~taken[k]), np.flatnonzero(taken[k] & ~usual)
            if len(lacks) or len(has):
                place = lambda e: int((s[a:b] > s[e]).sum()) + 1  # noqa: E731,B023
                tell = lambda es: ", ".join(f"{e} ({s[e]:.4f}, place {place(e)})" for e in es[:most]) + (f" and {len(es) - most} more" if len(es) > most else "") or "none"  # noqa: E731,B023
                out[k].append(f"layer {layer}: the last row lacks blocks {tell(lacks)}; has {tell(has)}")
    return out


def states(p: Pass, which: str) -> Dict[Tuple[str, int], Any]:
    return {(name[len(which) + 1:], layer): v[0][1].astype(np.float64) for name, layers in p.host["x"].items() if name.startswith(which + ".") for layer, v in layers.items()}


def far_states(a: Dict[Tuple[str, int], Any], b: Dict[Tuple[str, int], Any]) -> List[Tuple[float, str, int]]:
    """(relative distance, kind, layer), the largest first. Where one of the two is no number: none if they are the same, else infinitely far."""
    def apart(x: Any, y: Any) -> float:
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return 0.0 if np.array_equal(x, y, equal_nan=True) else float("inf")
        return float(np.sqrt(((x - y) ** 2).sum() / max(1e-30, (y ** 2).sum())))

    return sorted(((apart(a[k], b[k]), *k) for k in a if k in b), reverse=True)


def report(passes: List[Pass], far: float) -> int:
    """Everything, in lines. -> how many passes something is wrong with"""
    wrong = 0
    print(f"{len(passes)} passes")
    for p in passes:
        bad = [f"the sketch itself failed: {p.failed}"] if p.failed else adds_up(p)
        if bad:
            wrong += 1
            print(f"  DOES NOT ADD UP {p.name}, files of ranks {sorted(p.partners) or 'none'}")
            for line in bad[:12]:
                print("   ", line)
    if not wrong:
        print("  each one adds up by itself")
    by_rid: Dict[str, List[Pass]] = {}
    for p in passes:
        for rid in p.rids[:1]:
            by_rid.setdefault(rid, []).append(p)
    for rid, ps in by_rid.items():
        for a, b in zip(ps, ps[1:]):
            d = far_states(states(b, "state0"), states(a, "state1"))
            if d and d[0][0] > 1e-3:
                wrong += 1
                print(f"  THE STATE CHANGED BETWEEN TWO PIECES {rid}: round {b.round} begins with another than round {a.round} left: " + ", ".join(f"{kind} of layer {layer} by {x:.3f}" for x, kind, layer in d[:4]))
    for group in equal(passes):
        if len(group) < 3:
            continue
        print(f"\n{len(group)} passes over the same {group[0].rows} rows behind {group[0].prefix}{' (a short piece)' if group[0].short else ''}")
        good = measures(group)
        if not good.all():
            print(f"  {int((~good).sum())} of them hold sums that are no numbers (named above); the measure is the middle one of the other {int(good.sum())}")
        if good.sum() < 2:
            print("  too few to compare with")
            continue
        for which, name in (("state0", "begins with"), ("state1", "leaves")):
            st = [states(p, which) for p in group]
            if all(st):
                ref = {k: np.median(np.stack([s[k] for s, g in zip(st, good) if g]), 0) for k in st[0]}
                d = [far_states(s, ref)[0] for s in st]
                usual = float(np.median([x[0] for x, g in zip(d, good) if g]))
                for p, (x, kind, layer) in zip(group, d):
                    if x > max(LEAST, far * usual):
                        print(f"  {p.name} {name} another state: {kind} of layer {layer} by {x:.3f} (usual {usual:.4f})")
        for p, lines in zip(group, block_changes(group)):
            for line in lines:
                print(f"  {p.name}: {line}")
        for p, steps in zip(group, first_steps(group, far)):
            others = [q for q in group if q is not p]
            if not steps:
                print(f"  {p.name}: no row off")
                continue
            print(f"  {p.name}: {sum(len(s['rows']) for s in steps)} rows off, first at")
            for s in steps[:3]:
                print("\n".join(tell(p, others, s)))
    return wrong


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--rows", type=int, default=0, help="only passes of at least so many rows")
    ap.add_argument("--far", type=float, default=8.0, help="how many times further than usual a row has to lie to be off")
    a = ap.parse_args(argv)
    passes = [p for p in load(a.folder) if p.rows >= a.rows]
    if not passes:
        print("no files")
        return 2
    return 1 if report(passes, a.far) else 0


if __name__ == "__main__":
    sys.exit(main())
