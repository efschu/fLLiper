# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-PREFILL (qwen-mtp-1224): behind a prompt pass the MTP drafter computes what a later draft reads, and nothing else.

WHAT A DRAFT READS of the rows of a prompt pass: the K/V cells of the last ``window`` positions (the drafter's ring), and the output of
each request's LAST row (its token and its hidden state start the first chain). The MTP head is one layer: a row's K/V come from its
inputs alone -- the embedding, the target's hidden state, the input fusion, the first hyper-connection read, the K/V projection.
Everything behind that (query, gate, attention, output projection, the second read, the experts) is for the row's OWN output, and of
those outputs one a request is read.

WHAT RAN: the whole layer over every row. The ring had already cut the attention to the last row (formhp_mtp_ring.prefill_read_rows,
k33p); the experts still took all of them: a pass of 16384 rows is 163 840 expert rows on the 5090, behind each of the two last passes
of a long prompt. Under Basalt's Q2_0 experts anything above 64 rows runs the torch reference (one expert after the other,
layers/moe/formhp_mtp_q2_moe.py); under the checkpoint's FP8 experts the expert rows' intermediates are about 1 GiB (calculated).

HERE: the rows a draft may read go through the K/V part in steps of STEP_ROWS, straight into the ring; then the last row of each request
goes through the whole layer as a batch of its own, reading the cells just written. A row before ``total - window`` is never read by a
draft of this prompt and writes nothing (host ints, :func:`note_first`; a prompt with images keeps every row: its cells lie by the
temporal position, not by the token's number).

Only the DRAFT is concerned: the target's verify decides every token. ``FLLIPER_FORMHP_MTP_PREFILL_KV`` = 1 (default) | 0 (every row
through the whole layer, as before), also in the switch file.

Fremdprojekte: Basalt (MIT, src/models/qwen4exp/decode/mtp) does the same: ``forward.cpp`` "full = false stops after the K/V append (the
prompt only needs the cache)", ``prefill.cpp`` skips the rows before ``first_needed``; the idea, no code. SGLang's EAGLE draft extend runs
every row (its drafters are dense and small).
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.speculative import formhp_mtp_ring as _mring

logger = logging.getLogger(__name__)

MARK = "FORMHP-MTP-PREFILL"
SWITCH = "FLLIPER_FORMHP_MTP_PREFILL_KV"
#: a pass with fewer rows besides the last ones goes through the whole layer: the experts' decode-sized kernels serve it
MIN_ROWS = 64
#: rows of one K/V step: the fused input and its normed copy are 20 KiB a row each
STEP_ROWS = 2048
#: where the worker leaves the first row a draft may read, one number a request (:func:`note_first`)
FIRST = "_formhp_mtp_first_rows"
SAY_EVERY = 64

_COUNT: Dict[str, int] = {"passes": 0, "rows": 0, "kv": 0, "whole": 0}
_TIMES: Dict[str, Any] = {"pending": [], "ms": []}


class Plan(NamedTuple):
    rows: int                             # rows of the pass
    last: Tuple[int, ...]                 # the row of each request whose output is read
    steps: Tuple[Tuple[int, int], ...]    # the rows whose K/V a draft may read, in steps


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_MTP_PREFILL_KV.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return os.environ.get(SWITCH, "1").strip().lower() not in ("0", "false", "off", "no")


def note_first(forward_batch: Any, prefixes: Sequence[int], totals: Sequence[int], window: int) -> None:
    """The first row of each request a later draft may read: a draft at position p >= total - 1 reads p - window + 1 .. p. Host ints."""
    images = getattr(forward_batch, "contains_mm_inputs", None)
    if callable(images) and images():
        return
    setattr(forward_batch, FIRST, [max(0, int(t) - int(window) - int(p)) for p, t in zip(prefixes, totals)])


def plan(forward_batch: Any, n_rows: int) -> Optional[Plan]:
    """How this forward's rows split, or None = every row through the whole layer (no ring, not a prompt pass, a forward whose other
    outputs are read, a capture, a small pass, the switch). Host ints only."""
    if _mring.active() is None or not on():
        return None
    last = _mring.prefill_last_rows(forward_batch, n_rows)
    if last is None or int(n_rows) - len(last) < MIN_ROWS:
        return None
    lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
    first = getattr(forward_batch, FIRST, None)
    if first is None or len(first) != len(lens):
        first = [0] * len(lens)
    spans: List[List[int]] = []
    at = 0
    for n, f in zip(lens, first):
        a = at + min(max(0, int(f)), n)
        if a < at + n:
            if spans and spans[-1][1] == a:
                spans[-1][1] = at + n
            else:
                spans.append([a, at + n])
        at += n
    steps = tuple((i, min(i + STEP_ROWS, b)) for a, b in spans for i in range(a, b, STEP_ROWS))
    return Plan(int(n_rows), tuple(last), steps)


def last_rows_batch(forward_batch: Any, read: torch.Tensor, input_ids: torch.Tensor, positions: torch.Tensor) -> Any:
    """``forward_batch`` as the batch of its requests' last rows: one row a request. The seats, the mode, the capture mode and the
    sampling fields are the pass's own; what counts rows counts these."""
    sub = copy.copy(forward_batch)
    n = int(read.shape[0])
    sub.input_ids, sub.positions = input_ids, positions
    if getattr(forward_batch, "mrope_positions", None) is not None:
        sub.mrope_positions = positions if positions.dim() == 2 else forward_batch.mrope_positions.index_select(-1, read)
    sub.extend_seq_lens = torch.ones_like(forward_batch.extend_seq_lens)
    sub.extend_seq_lens_cpu = [1] * n
    if getattr(forward_batch, "extend_start_loc", None) is not None:
        sub.extend_start_loc = torch.arange(n, device=forward_batch.extend_start_loc.device, dtype=forward_batch.extend_start_loc.dtype)
    if getattr(forward_batch, "extend_num_tokens", None) is not None:
        sub.extend_num_tokens = n
    return sub


def run(part: Plan, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any, embeds: torch.Tensor, hidden: torch.Tensor,
        fill: Callable[..., Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor, torch.Tensor]:
    """The K/V steps of ``part`` into the ring; -> (input_ids, positions, forward_batch, embeds, hidden) of the last rows, with which the
    caller goes on as if they were the pass. ``fill(embeds, hidden, positions, forward_batch) -> (k, v)`` [rows, kv heads, head dim]."""
    ring = _mring.active()
    timer = _timer(input_ids, part.rows)
    seats = _mring.row_seats(forward_batch, part.rows)
    cell_pos = (positions[0] if positions.dim() == 2 else positions).reshape(-1)[: part.rows].to(torch.int64)
    for a, b in part.steps:
        k, v = fill(embeds[a:b], hidden[a:b], positions[..., a:b], forward_batch)
        ring.write(seats[a:b], cell_pos[a:b], k, v)
        del k, v
    _timer_end(timer)
    _count(part)
    read = torch.tensor(part.last, dtype=torch.int64).to(input_ids.device, non_blocking=True)
    ids, pos = input_ids.index_select(0, read), positions.index_select(-1, read)
    return ids, pos, last_rows_batch(forward_batch, read, ids, pos), embeds.index_select(0, read), hidden.index_select(0, read)


# ------------------------------------------------------------------------------------------------------------------------- the instrument
def _timer(t: torch.Tensor, rows: int) -> Optional[Tuple[Any, Any, int]]:
    """Card time of one pass's K/V steps: a pair of events, read when the card has passed them (never a wait)."""
    if not t.is_cuda:
        return None
    try:
        keep = []
        for a, b, n in _TIMES["pending"]:
            if b.query():
                _TIMES["ms"] = (_TIMES["ms"] + [(a.elapsed_time(b), n)])[-SAY_EVERY:]
            else:
                keep.append((a, b, n))
        _TIMES["pending"] = keep[-4:]
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        return a, b, int(rows)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def _timer_end(t: Optional[Tuple[Any, Any, int]]) -> None:
    if t is not None:
        t[1].record()
        _TIMES["pending"].append(t)


def _count(part: Plan) -> None:
    kv = sum(b - a for a, b in part.steps)
    _COUNT["passes"] += 1
    _COUNT["rows"] += part.rows
    _COUNT["kv"] += kv
    n = _COUNT["passes"]
    if n == 1:
        logger.info("%s ON: a prompt pass gives the drafter's ring the K/V of the rows a draft may read, in steps of %d rows, and only each request's last row "
                    "goes through the experts (first pass: %d rows, K/V of %d, %d last row(s)); %s=0 = every row through the whole layer", MARK, STEP_ROWS,
                    part.rows, kv, len(part.last), SWITCH)
    elif n % SAY_EVERY == 0:
        ms = sorted(m * 1000.0 / max(1, r) for m, r in _TIMES["ms"])
        logger.info("%s passes=%d rows=%d kv_rows=%d (the rest lies before the window) card_us_per_row p50=%s n=%d", MARK, n, _COUNT["rows"], _COUNT["kv"],
                    f"{ms[len(ms) // 2]:.2f}" if ms else "-", len(ms))
