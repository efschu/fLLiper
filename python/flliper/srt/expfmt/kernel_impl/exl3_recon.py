# SPDX-License-Identifier: Apache-2.0
"""422b-1227: the experts of a prompt's window unpacked TOGETHER, a few at a time, and multiplied in one launch a projection over all their rows.

WHOSE. ExLlamaV3 v1.7.5, modules/moe_batch_recon.py, the "ragged" form of ``BatchReconLayer`` (MIT, Copyright (c) turboderp): ``reconstruct_had_batch`` unpacks a group's matrices to fp16 with both transforms
folded in, ``exl3_moe_rows`` gathers the rows of each expert back to back, ``hgemm_ragged`` multiplies every expert's rows with its own matrix in ONE launch. The kernels are the ones of the module every rank has.

WHAT IT GIVES (27.12.2026, real experts 1536 -> 7168 at 3 bits, 64 of them on the card, uneven rows; ms a call, today's grouped kernel / with wide tiles / this):

    rows        5090                    3080
    2 048       7.0 /  5.8 /  6.5      21.1 /  14.7 / 15.6
    6 144      18.6 / 13.8 / 10.3      60.4 /  37.5 / 29.3
    16 384     45.7 / 33.5 / 21.7     156.7 /  95.9 / 61.2
    24 576     67.1 / 49.6 / 30.6     232.0 / 143.8 / 84.9

fp16 all the way: 0.1 % (5090) and 0.2 % (3080) from the grouped kernel in the L2 of the sums.

WHAT IT NEEDS. The number of rows each expert has, ON THE HOST: the launch's tile table is made there. A host that is ahead of its card has to wait for them once a window; nothing here reads the card. The
form of a call:

    counts = RowCounts(device, experts)                 # one a rank, kept
    counts.take(ids, weights)                           # once a window, as soon as the router's picks are there: counted on the card, copied down beside everything else
    n = counts.get()                                    # int64 [experts]: waits for that copy alone
    with rows_known([int(n[e]) for e in experts_of_the_arena_s_places]):      # one number a place of the block the call is over
        marlin_masked_moe(h, block, slots, weights, ...)                      # as ever; any number of rows

Without :func:`rows_known`, for experts of fewer than :data:`EXPERT_ROWS` rows or on a card without the launches the grouped kernel serves the call as before. A wrong number would be a wrong sum: the card compares them with its
own on the way and the next call (or :func:`settle`, at the pass's end) raises.

MEMORY. ExLlamaV3 takes what it needs from the allocator, up to ~560 MiB with its group sizes. Here it is one set of buffers a card (:func:`work_bytes`, a post of the plan), kept from the first call on: a group is
at most :data:`GROUP` experts and :data:`ROWS` rows, an expert with more rows is several entries over the same matrix."""

from __future__ import annotations

import os
import contextlib
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from flliper.srt.formhp_capture_gate import gated_pin, gated_pin_if

ENV = "FLLIPER_EXL3_MOE_TOGETHER"
ENV_GROUP, ENV_ROWS = "FLLIPER_EXL3_MOE_TOGETHER_GROUP", "FLLIPER_EXL3_MOE_TOGETHER_ROWS"
#: experts unpacked at a time, and rows of a group
GROUP, ROWS = 4, 4096
#: rows of ONE expert from which it is unpacked (fewer: the grouped kernel with its wide tiles, in the same call). The unpacking costs the same whatever the rows, a tile the more the more there are; above 256
#: the grouped kernel decodes an expert once a 256 rows. Calls of 2 048 rows, 64 real experts of 111 rows in the middle and 477 at most: all of them unpacked 6.5 ms, from 257 rows on 5.6, none 5.8 (5090);
#: 15.6 / 14.2 / 14.7 (3080)
ENV_FROM, EXPERT_ROWS = "FLLIPER_EXL3_MOE_TOGETHER_FROM", 257
_BUF: Dict[tuple, Dict[str, torch.Tensor]] = {}
#: calls and launches since the start (read by a test or a log line)
COUNT = {"calls": 0, "groups": 0, "entries": 0, "rows": 0}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


_HERE = threading.local()


@contextlib.contextmanager
def rows_known(counts: Optional[Sequence[int]]) -> Iterator[None]:
    """The tier calls of this thread inside the block have ``counts[s]`` lanes with a weight on place ``s`` of their arena; None = not known."""
    was, _HERE.counts = getattr(_HERE, "counts", None), counts
    try:
        yield
    finally:
        _HERE.counts = was


def known() -> Optional[Sequence[int]]:
    return getattr(_HERE, "counts", None)


class RowCounts:
    """How many lanes each expert has in a window, for the host. ``take`` queues the count and its copy down on the current stream, ``get`` waits for that copy and nothing behind it."""

    def __init__(self, device: Any, experts: int):
        self.device, self.experts = torch.device(device), int(experts)
        cuda = self.device.type == "cuda"
        self._host = gated_pin_if(cuda, torch.zeros, (self.experts + 1,), dtype=torch.int64, what="exl3_recon.RowCounts")
        self._event = torch.cuda.Event() if cuda else None

    def take(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        fe = ids.reshape(-1).to(torch.int64)
        fe = torch.where((fe >= 0) & (fe < self.experts) & (weights.reshape(-1).to(torch.float16) != 0), fe, torch.full_like(fe, self.experts))      # the kernel's own rule for a lane
        n = torch.zeros((self.experts + 1,), dtype=torch.int64, device=fe.device).scatter_add_(0, fe, torch.ones_like(fe))
        self._host.copy_(n, non_blocking=self._event is not None)
        if self._event is not None:
            self._event.record()

    def get(self) -> List[int]:
        ev = self._event
        if ev is not None:
            while not ev.query():
                time.sleep(2e-5)             # (off the interpreter's lock: the other range's thread goes on)
        return self._host[: self.experts].tolist()


def short_keys(places: torch.Tensor, most: int) -> torch.Tensor:
    """The places of a call's lanes (0 .. ``most``) as the narrowest key a sort takes: the card's sort goes over a key's bits, 64 of them for a number that needs ten. The order is the same one."""
    return places.to(torch.int16) if int(most) < 32768 else places


def _asked(env: str, default: int) -> int:
    try:
        return max(1, int(str(os.environ.get(env, "") or default)))
    except ValueError:
        return default


def sizes() -> Tuple[int, int]:
    """(experts, rows) of a group; read once a card, when its buffers are made."""
    return _asked(ENV_GROUP, GROUP), _asked(ENV_ROWS, ROWS)


def work_bytes(hidden: int, inter: int, gated: bool = False, group: Optional[int] = None, rows: Optional[int] = None) -> int:
    """Bytes of the buffers on one card: the matrices of a group, its rows in front of, between and behind the two products."""
    g, r = sizes()
    g, r, h, i = int(group or g), int(rows or r), int(hidden), int(inter)
    return 2 * g * h * i + 2 * r * h + (4 if gated else 2) * r * i + 4 * r * h


def plan(counts: Sequence[int], group: int, rows: int) -> List[List[Tuple[int, int, int]]]:
    """Groups of (expert, first of its rows, how many): every row of every expert once, at most ``group`` entries and ``rows`` rows each. Largest first, as ExLlamaV3's plan_groups."""
    out: List[List[Tuple[int, int, int]]] = []
    cur: List[Tuple[int, int, int]] = []
    room = rows
    for e in sorted((e for e in range(len(counts)) if counts[e] > 0), key=lambda e: -counts[e]):
        at, left = 0, int(counts[e])
        while left:
            if cur and (len(cur) >= group or (left > room and (room < rows // 4 or left <= rows))):
                out.append(cur)
                cur, room = [], rows
            n = min(left, room)
            cur.append((e, at, n))
            at, left, room = at + n, left - n, room - n
            if room == 0:
                out.append(cur)
                cur, room = [], rows
    if cur:
        out.append(cur)
    return out


def _buffers(dev: torch.device, hidden: int, inter: int, gated: bool) -> Dict[str, Any]:
    key = (str(dev), int(hidden), int(inter), bool(gated))
    got = _BUF.get(key)
    if got is None:
        g, r = sizes()
        e = lambda n, t: torch.empty((n,), dtype=t, device=dev)   # noqa: E731
        got = _BUF[key] = {"group": g, "rows": r, "w": e(g * hidden * inter, torch.float16), "x": e(r * hidden, torch.float16), "u": e(r * inter, torch.float16),
                           "g": e(r * inter, torch.float16) if gated else None, "y": e(r * hidden, torch.float32)}
    return got


_NEEDS = ("reconstruct_had_batch", "exl3_moe_rows", "hgemm_ragged")
#: the comparisons of host and card counts under way: (host word, event)
_CHECKS: List[Tuple[torch.Tensor, Any]] = []


def settle(wait: bool = True) -> None:
    """Every comparison that is through (``wait``: all of them): raises where the host's numbers were not the card's."""
    while _CHECKS and (wait or _CHECKS[0][1] is None or _CHECKS[0][1].query()):
        word, ev = _CHECKS.pop(0)
        if ev is not None:
            ev.synchronize()
        if int(word):
            _CHECKS.clear()
            raise RuntimeError(f"EXL3-TOGETHER WRONG ROW COUNTS: {int(word)} places of an arena had another number of rows on the card than the host said; the sums of that window are wrong")


def hot(ext: Any, counts: Optional[Sequence[int]], mul1: bool, gated: bool) -> List[int]:
    """The places of a call whose experts are unpacked: enough rows (:data:`EXPERT_ROWS`), the mul1 codebook, a module that has the launches (``exllamav3_ext``, and a V100's ``exl3_sm70.Ext``). Empty = nothing known, or none."""
    if counts is None or not takes(ext, mul1, gated):
        return []
    least = _asked(ENV_FROM, EXPERT_ROWS)
    return [e for e, n in enumerate(counts) if n >= least]


def takes(ext: Any, mul1: bool, gated: bool) -> bool:
    return mul1 and on() and all(callable(getattr(ext, n, None)) for n in (*_NEEDS, "silu_mul" if gated else "clamped_relu2_mul"))


def add_experts(ext: Any, x: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, slots: int, inter: int, tabs: Sequence[torch.Tensor], k13: float, k2: float, gated: bool, limit: float,
                counts: Sequence[int], out: torch.Tensor, only: Optional[Sequence[int]] = None) -> None:
    """``out[t] += sum over the lanes of t in [0, slots) of w * expert(x[t])``, ``only`` = over these places' lanes (:func:`hot`; the rows of all are compared). ``x`` fp16 [T, H], ``sel`` int64 / ``rw`` fp16 [T, K], ``tabs`` = the nine address tables of the arena (gate, up, down: trellis, suh,
    svh each), ``counts`` = the lanes of each place with a weight other than zero, as the host knows them."""
    settle(wait=False)
    if len(counts) != slots:
        raise ValueError(f"EXL3-TOGETHER: {len(counts)} row counts for an arena of {slots} places")
    top_k, h = int(sel.shape[1]), int(x.shape[1])
    b = _buffers(x.device, h, int(inter), gated)
    fe, fw = sel.reshape(-1), rw.reshape(-1)
    fe = torch.where((fe >= 0) & (fe < slots) & (fw != 0), fe, torch.full_like(fe, slots))
    order = short_keys(fe, slots).argsort(stable=True)
    tok, w = order // top_k, fw[order]
    start, at = [], 0
    for n in counts:
        start.append(at)
        at += int(n)
    mine = None if only is None else set(only)
    groups = plan(counts if mine is None else [n if e in mine else 0 for e, n in enumerate(counts)], b["group"], b["rows"])
    flat = [(e, start[e] + a, n) for g in groups for e, a, n in g]
    # one small tensor for all groups: the expert, the first of its lanes in the sorted list and how many, an entry each; behind them the host's counts, for the card to compare
    n_flat = len(flat)
    small = torch.tensor([v for t in zip(*flat) for v in t] + [int(n) for n in counts], dtype=torch.int64) if flat else torch.tensor([int(n) for n in counts], dtype=torch.int64)
    small = small.to(x.device, non_blocking=True)
    seen = torch.zeros((slots + 1,), dtype=torch.int64, device=x.device).scatter_add_(0, fe, torch.ones_like(fe))[:slots]
    wrong = (seen != small[3 * n_flat:]).sum()
    if x.is_cuda:
        word, ev = gated_pin(torch.empty, (), dtype=torch.int64, what="exl3_recon.add_experts"), torch.cuda.Event()
        word.copy_(wrong, non_blocking=True)
        ev.record()
        _CHECKS.append((word, ev))
    else:
        _CHECKS.append((wrong, None))
        settle()
    if not flat:
        return
    meta = small[: 3 * n_flat].view(3, n_flat)
    ptr = torch.stack([t.to(torch.int64) for t in tabs]).index_select(1, meta[0])
    COUNT["calls"] += 1
    COUNT["groups"] += len(groups)
    COUNT["entries"] += n_flat
    COUNT["rows"] += sum(n for *_x, n in flat)
    base = torch.arange(b["rows"], device=x.device)
    j = 0
    for g in groups:
        k, n = len(g), [c for _e, _a, c in g]
        r, m, p = sum(n), meta[:, j: j + k], [q.contiguous() for q in ptr[:, j: j + k]]
        j += k
        xs = b["x"][: r * h].view(r, h)
        ext.exl3_moe_rows(x, tok, m[1].contiguous(), m[2].contiguous(), xs)

        def product(rows_in: torch.Tensor, first: int, k_in: int, n_out: int, bits: float, res: torch.Tensor) -> torch.Tensor:
            weight = b["w"][: k * k_in * n_out].view(k, k_in, n_out)
            ext.reconstruct_had_batch(weight, p[first], p[first + 1], p[first + 2], float(bits), False, True)
            res = res[: r * n_out].view(r, n_out)
            ext.hgemm_ragged(rows_in, weight, res, n)
            return res

        u = product(xs, 3, h, inter, k13, b["u"])
        if gated:
            ext.silu_mul(product(xs, 0, h, inter, k13, b["g"]), u, u, float(limit))
        else:
            ext.clamped_relu2_mul(u, u, u, float(limit))
        # the routing weights go in in front of the last product, over fp16 rows a quarter as large as its sums in fp32 (one more rounding to 11 bits)
        lanes = base[:r] + torch.repeat_interleave(m[1] - (torch.cumsum(m[2], 0) - m[2]), m[2], output_size=r)
        u.mul_(w.index_select(0, lanes)[:, None])
        out.index_add_(0, tok.index_select(0, lanes), product(u, 6, inter, h, k2, b["y"]))
