# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PENALTY: repetition, frequency and presence penalty, min_new_tokens and logit_bias counted ON THE CARD, so that a round of requests with any of them is one
recorded program like every other.

WHY. Some clients send a penalty with every request, and one such request took all sessions of its round to the Python stretch. Nor was that what it asked for: with the MTP the host counted the LAST token it knew, one a
round, whatever the round had accepted, and every row of a verify window got the penalty of the window's start; min_new_tokens counted rounds. In the DFlash2's rounds none of them had any effect behind the first token.

THE RULE is SGLang's (sgl-project/sglang PRs 52035 and 52054, merged 21.11.2026, Apache-2.0) and Basalt's (MIT, include/basalt/kernels/sampler.hpp penalty_rows); vLLM's sampler
(combine_outputs_with_spec_tokens, Apache-2.0) puts the drafts into the history, too. Row j of a window decides what follows the window's token j: it counts the answer so far AND the window's tokens 1..j.
That is what plain decoding counts when it picks that token, so a draft cannot change which tokens are penalised, and the accept stays exact. Behind the accept the card counts the drafts it
took and the token behind them. The host writes a seat once, when a request enters it.

* counted: the tokens of the ANSWER, never the prompt's (as before; OpenAI's and SGLang's reading). The first token of an answer is drawn at the end of the prompt pass, on the card alone: it is
  counted as the first window's token 0, when the request enters its seat.
* order: frequency and presence, rounded to the logits' format, then repetition (divide above 0, multiply below), min_new_tokens' stop tokens to -inf, then the bias (as eagle_sample had it).
  Behind it come the custom processors and the grammar's mask, as before.
* a mixed batch: seats of requests without any of it hold neutral entries, their rows are left alone. A batch without any such request does not come here at all: its key, its program and its
  kernels are the ones it had (nothing added to its round). All kinds are one key, ``/pen``: which of them a seat has stands in the tables.
* neutral values (0, 1.0, {}, null) are none; min_new_tokens is none once the host knows the answer has that many.

* the drafter (``FLLIPER_FORMHP_PENALTY_DRAFT``, default 1): the accept is exact whatever is drafted, but a drafter that does not know the penalties proposes the target's best token of BEFORE them. A small
  model reading real texts of 800 tokens, drafting for itself: with frequency 0.3 its token is taken at 55.6 % of the places in English, 63.5 % in German and code, against 61.8, 66.2 and
  67.7 % for one that knows them -- and in the last quarter 44, 63 and 61 against 57, 68 and 70, for the penalty grows with the answer. So the row a drafter picks from gets the same rule
  (:meth:`RoundPenalties.propose`), in the recordings and draft graphs of such rounds only.

Memory: two tables [seats, vocabulary] of 4 bytes, made and booked at the boot (:func:`booking_mib`), at fixed addresses -- the recorded rounds read them there.
``FLLIPER_FORMHP_PENALTY`` = 1 (default) | 0 = as before: the MTP's rounds count one token a round on the host and run in Python; the DFlash2's count nothing behind the first token, wherever they run
(FORMHP-PENALTY-RUN). Read at the start: the tables are booked and the rounds recorded there."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PENALTY"
ENV = "FLLIPER_FORMHP_PENALTY"
ENV_DRAFT = "FLLIPER_FORMHP_PENALTY_DRAFT"
REPETITION, FREQUENCY, PRESENCE, LEAST, BIAS = 1, 2, 4, 8, 16
NAMES = ((REPETITION, "repetition"), (FREQUENCY, "frequency"), (PRESENCE, "presence"), (LEAST, "min_new_tokens"), (BIAS, "logit_bias"))
#: stop tokens a seat has room for before the table is made wider (a new address: the recordings that read it are made again)
STOPS = 32
#: the part of a recording's key that says: this round applies and counts penalties
TAG = "/pen"
#: what the plan books for a model whose profile names no vocabulary (the Qwen's 248,320 tokens)
VOCAB_QWEN = 248320

#: tables larger than this are not made: a server that was started without a number of requests keeps 2,048 seats and more, 4 GiB of tables at the Qwen's vocabulary
MOST_MIB = 256

_ACTIVE: Dict[str, Any] = {"pool": None}


def switch_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() in ("1", "true", "on", "yes")


def draft_on() -> bool:
    return switch_on() and str(os.environ.get(ENV_DRAFT, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def kinds(req: Any) -> int:
    """What this request still asks for, as bits; 0 = nothing (neutral values are nothing)."""
    k = req.__dict__.get("_penalty_kinds") if hasattr(req, "__dict__") else None
    if k is None:
        sp = req.sampling_params
        bias = getattr(sp, "logit_bias", None)
        k = ((REPETITION if float(getattr(sp, "repetition_penalty", 1.0) or 1.0) != 1.0 else 0) | (FREQUENCY if float(getattr(sp, "frequency_penalty", 0.0) or 0.0) != 0.0 else 0)
             | (PRESENCE if float(getattr(sp, "presence_penalty", 0.0) or 0.0) != 0.0 else 0) | (LEAST if int(getattr(sp, "min_new_tokens", 0) or 0) > 0 else 0)
             | (BIAS if bias and any(float(v) for v in bias.values()) else 0))
        try:
            req._penalty_kinds = k
        except AttributeError:
            pass
    if k & LEAST and len(req.output_ids) >= int(req.sampling_params.min_new_tokens):
        k &= ~LEAST
    return k


def names(k: int) -> str:
    return "+".join(n for bit, n in NAMES if k & bit) or "none"


def names_of(reqs: Optional[Sequence[Any]]) -> str:
    """The kinds a batch brings, by name: what the refusal of a round says."""
    k = 0
    for r in reqs or ():
        try:
            k |= kinds(r)
        except Exception:  # noqa: BLE001 -- a stand-in without sampling parameters: the line names what it can
            pass
    return names(k)


def stop_ids(req: Any, vocab: int) -> List[int]:
    """The tokens that end this request's answer (the penalizer's own list, sampling/penaltylib/min_new_tokens.py, and the model's)."""
    ids = set(getattr(req.sampling_params, "stop_token_ids", None) or ()) | set(getattr(req, "eos_token_ids", None) or ())
    tok = getattr(req, "tokenizer", None)
    if tok is not None:
        ids |= set(getattr(tok, "additional_stop_token_ids", None) or ())
        if getattr(tok, "eos_token_id", None) is not None:
            ids.add(tok.eos_token_id)
    return sorted(int(i) for i in ids if i is not None and 0 <= int(i) < vocab)


def answered(req: Any) -> List[int]:
    """The tokens of the answer that stand in the model's state when the request enters its seat: none behind a fresh prompt pass; all known ones when the pass read them back in
    (a request that had been retracted). The token the pass itself drew comes from the card."""
    n = int(getattr(req, "kv_committed_len", 0) or 0) - len(req.origin_input_ids)
    return [int(t) for t in list(req.output_ids)[: max(0, n)]]


class Pool:
    """The tables of all seats (an entry a ``req_pool_idx``), and which request each seat was written for."""

    def __init__(self, seats: int, vocab: int, device: Any):
        dev = torch.device(device)
        self.seats, self.vocab = int(seats), int(vocab)
        self.counts = torch.zeros((self.seats, self.vocab), dtype=torch.int32, device=dev)
        self.bias = torch.zeros((self.seats, self.vocab), dtype=torch.float32, device=dev)
        self.lens = torch.zeros(self.seats, dtype=torch.int32, device=dev)
        self.frequency = torch.zeros(self.seats, dtype=torch.float32, device=dev)
        self.presence = torch.zeros(self.seats, dtype=torch.float32, device=dev)
        self.repetition = torch.ones(self.seats, dtype=torch.float32, device=dev)
        self.least = torch.zeros(self.seats, dtype=torch.int32, device=dev)
        self.stops = torch.full((self.seats, STOPS), -1, dtype=torch.int64, device=dev)
        self.biased = torch.zeros(self.seats, dtype=torch.int32, device=dev)
        self.owner: List[Any] = [None] * self.seats
        self._left: List[torch.Tensor] = []            # tables of stop tokens that became too narrow (a few KiB, and only behind more than STOPS of them)
        self._bias_row = [False] * self.seats          # the host's copy of `biased`: whose row of the big table has to be cleared
        self.entered = 0

    def tables(self) -> List[Tuple[str, torch.Tensor]]:
        return [(n, getattr(self, n)) for n in ("counts", "bias", "lens", "frequency", "presence", "repetition", "least", "stops", "biased")]

    def to(self, device: Any) -> "Pool":
        out = Pool(self.seats, self.vocab, device)
        for n, t in self.tables():
            getattr(out, n).copy_(t)
        return out

    def bytes(self) -> int:
        return sum(int(t.numel()) * t.element_size() for _n, t in self.tables())

    def views(self, seats: Sequence[int]) -> List[torch.Tensor]:
        """What a round changes, for these seats: their counts and lengths (the recording's check puts them back and compares them)."""
        return [v for s in seats for v in (self.counts[int(s)], self.lens[int(s): int(s) + 1])]

    @staticmethod
    def _key(req: Any) -> Tuple[Any, ...]:
        # a request that comes back behind another prompt pass is written again: that pass drew a token of its own. (A retraction sets the count of passes back to 0, so it is no name by itself.)
        return (getattr(req, "rid", None), id(req), int(getattr(req, "retraction_count", 0) or 0), int(getattr(req, "extend_batch_idx", 0) or 0))

    def _to(self, values: Any, dtype: torch.dtype) -> torch.Tensor:
        # ordinary memory: the driver takes these few bytes at the call, nothing waits and nothing is pinned beside a recording
        return torch.tensor(values, dtype=dtype).to(self.counts.device, non_blocking=True)

    def sync(self, reqs: Sequence[Any], roots: torch.Tensor) -> int:
        """Write the seats whose request is new; ``roots`` [requests]: the last token each of them drew, on the card. On the stream of the round, in front of its accept."""
        fresh = []
        for i, r in enumerate(reqs):
            s, key = int(r.req_pool_idx), self._key(r)
            if self.owner[s] != key:
                fresh.append((i, s, r))
                self.owner[s] = key
        if fresh:
            self._enter(fresh, roots)
        return len(fresh)

    def _enter(self, fresh: List[Tuple[int, int, Any]], roots: torch.Tensor) -> None:
        self.entered += len(fresh)
        rows, seats, reqs = [f[0] for f in fresh], [f[1] for f in fresh], [f[2] for f in fresh]
        sp = [r.sampling_params for r in reqs]
        idx = self._to(seats, torch.int64)
        told = [answered(r) for r in reqs]
        self.counts.index_fill_(0, idx, 0)
        flat = [s * self.vocab + t for s, ts in zip(seats, told) for t in ts if 0 <= t < self.vocab]
        root = roots.reshape(-1).index_select(0, self._to(rows, torch.int64)).to(torch.int64).clamp_(0, self.vocab - 1) + idx * self.vocab
        at = torch.cat([self._to(flat, torch.int64), root]) if flat else root
        self.counts.view(-1).index_put_((at,), torch.ones_like(at, dtype=torch.int32), accumulate=True)
        self.lens.index_copy_(0, idx, self._to([len(t) + 1 for t in told], torch.int32))
        val = self._to([[float(p.frequency_penalty), float(p.presence_penalty), float(p.repetition_penalty)] for p in sp], torch.float32)
        for k, t in enumerate((self.frequency, self.presence, self.repetition)):
            t.index_copy_(0, idx, val[:, k])
        self.least.index_copy_(0, idx, self._to([int(p.min_new_tokens or 0) for p in sp], torch.int32))
        ids = [stop_ids(r, self.vocab) if int(p.min_new_tokens or 0) > 0 else [] for r, p in zip(reqs, sp)]
        wide = max(len(i) for i in ids)
        if wide > int(self.stops.shape[1]):
            grown, old = torch.full((self.seats, 2 * wide), -1, dtype=torch.int64, device=self.stops.device), self.stops
            grown[:, : int(old.shape[1])] = old
            self.stops = grown
            # The recorded rounds read the table where it was. Whoever starts or changes a run asks for this mark and records them again; the rounds of a run that is under way go on reading the old one, so it stays.
            self._left.append(old)
            from flliper.srt.speculative import formhp_round_record as _rrec

            _rrec.note_realloc("penalties.stops", int(old.data_ptr()), int(grown.data_ptr()))
        n = int(self.stops.shape[1])
        self.stops.index_copy_(0, idx, self._to([i + [-1] * (n - len(i)) for i in ids], torch.int64))
        for s, p in zip(seats, sp):
            pairs = [(int(t), float(v)) for t, v in (getattr(p, "logit_bias", None) or {}).items() if float(v) and 0 <= int(t) < self.vocab]
            if self._bias_row[s] or pairs:
                row = torch.zeros(self.vocab, dtype=torch.float32)
                for t, v in pairs:
                    row[t] = v
                self.bias[s].copy_(row, non_blocking=False)
                self._bias_row[s] = bool(pairs)
        self.biased.index_copy_(0, idx, self._to([int(self._bias_row[s]) for s in seats], torch.int32))

    def written(self, reqs: Sequence[Any]) -> bool:
        """Is every one of these requests the one its seat was written for?"""
        return all(self.owner[int(r.req_pool_idx)] == self._key(r) for r in reqs)


@dataclass
class RoundPenalties:
    """The penalties of one round's batch: what the accept applies and commits. ``kinds``: of all its requests."""

    pool: Pool
    seats: List[int]
    kinds: int

    def names(self) -> str:
        return names(self.kinds)

    def unfit(self, logits: Any, window: Any) -> str:
        """'' = the kernels take this round, so it can be recorded; else why not."""
        from flliper.jit_kernel import row_penalties as K

        if not isinstance(logits, torch.Tensor) or not logits.is_cuda:
            return "device"
        n = len(self.seats)
        if not isinstance(window, torch.Tensor) or int(window.numel()) % n:
            return "window"
        return "" if K.unfit(logits, window.reshape(n, -1), self.pool.vocab) is None else "shape"

    def apply(self, logits: torch.Tensor, window: torch.Tensor, seats: torch.Tensor) -> None:
        """``logits`` [requests * rows, vocabulary] in place; ``window`` [requests * rows]: the tokens the rows stand behind; ``seats`` [requests] on the card."""
        p, w = self.pool, window.reshape(int(seats.numel()), -1)
        at = seats.reshape(-1).to(torch.int64)
        if logits.is_cuda:
            from flliper.jit_kernel import row_penalties as K

            if K.unfit(logits, w, p.vocab) is None:
                K.apply(logits, w, at, p.counts, p.lens, p.frequency, p.presence, p.repetition, p.least, p.stops, p.bias, p.biased)
                return
        apply_plain(logits, w, at, p)

    def propose(self, logits: torch.Tensor, drafts: Optional[torch.Tensor], seats: torch.Tensor, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """For a drafter: ``logits`` [requests, columns] in place, as the target's row behind these ``drafts`` [requests, k] (None = none since the last accept) will be; ``ids`` [columns]: the token of each
        column of its head (None: column = token). -> logits."""
        p, at = self.pool, seats.reshape(-1).to(torch.int64)
        d = None if drafts is None else drafts.reshape(int(at.numel()), -1).to(torch.int64)
        if logits.is_cuda:
            from flliper.jit_kernel import row_penalties as K

            if K.draft_unfit(logits, ids, d, p.vocab) is None:
                K.draft(logits, ids, d, at, p.counts, p.lens, p.frequency, p.presence, p.repetition, p.least, p.stops, p.bias, p.biased)
                return logits
        draft_plain(logits, ids, d, at, p)
        return logits

    def commit(self, decided: torch.Tensor, taken: torch.Tensor, seats: torch.Tensor) -> None:
        """``decided`` [requests * rows]: what every row decided; the first ``taken`` [requests] of a request's are the answer's from now on."""
        p, at = self.pool, seats.reshape(-1).to(torch.int64)
        if decided.is_cuda and decided.dtype in (torch.int32, torch.int64) and taken.dtype == torch.int32 and decided.is_contiguous() and taken.is_contiguous():
            from flliper.jit_kernel import row_penalties as K

            K.commit(decided, taken, at, p.counts, p.lens)
            return
        n = int(at.numel())
        d = decided.reshape(n, -1).to(torch.int64)
        ok = (torch.arange(int(d.shape[1]), device=d.device)[None, :] < taken.reshape(n, 1)) & (d >= 0) & (d < p.vocab)
        p.counts.view(-1).index_put_(((at[:, None] * p.vocab + d.clamp(0, p.vocab - 1)).reshape(-1),), ok.reshape(-1).to(torch.int32), accumulate=True)
        p.lens.index_add_(0, at, taken.reshape(-1).to(torch.int32))


def apply_plain(logits: torch.Tensor, window: torch.Tensor, seats: torch.Tensor, p: Pool) -> None:
    """The rule in plain tensor steps, [rows, vocabulary] buffers and all: what the kernel is held against, and the way of a card or a shape it does not take."""
    n, w, v = int(window.shape[0]), int(window.shape[1]), p.vocab
    c = p.counts[seats].repeat_interleave(w, dim=0)
    tok = window.to(torch.int64)
    ok = (tok >= 0) & (tok < v)
    row = torch.arange(n * w, device=tok.device)
    j = row % w
    for k in range(1, w):      # the window's token k is in front of every decision from row k on
        t = tok[:, k].repeat_interleave(w)
        c.index_put_((row, t.clamp(0, v - 1)), ((j >= k) & ok[:, k].repeat_interleave(w)).to(torch.int32), accumulate=True)

    def par(t: torch.Tensor) -> torch.Tensor:
        return t[seats].repeat_interleave(w)[:, None]

    seen, x = c > 0, logits.float()
    x = torch.where(seen, x - (par(p.frequency) * c.float() + par(p.presence)), x).to(logits.dtype).float()
    rep = par(p.repetition)
    x = torch.where(seen, torch.where(x < 0, x * rep, x / rep), x)
    early = (p.lens[seats].repeat_interleave(w) + j)[:, None] < par(p.least)
    stop = torch.zeros((n * w, v + 1), dtype=torch.bool, device=tok.device)
    ids = p.stops[seats].repeat_interleave(w, dim=0)
    stop.scatter_(1, torch.where((ids >= 0) & (ids < v), ids, v), True)
    x = x.masked_fill(early & stop[:, :v], float("-inf"))
    logits.copy_(x.to(logits.dtype).float() + torch.where(par(p.biased) > 0, p.bias[seats].repeat_interleave(w, dim=0), 0.0))


def draft_plain(logits: torch.Tensor, ids: Optional[torch.Tensor], drafts: Optional[torch.Tensor], seats: torch.Tensor, p: Pool) -> None:
    """A drafter's row by :func:`apply_plain`: at the tokens of its columns, behind a window of the drafts so far."""
    n, k = int(seats.numel()), 0 if drafts is None else int(drafts.shape[1])
    at = torch.arange(int(logits.shape[1]), device=logits.device) if ids is None else ids.to(torch.int64)
    full = logits.new_full((n, k + 1, p.vocab), float("-inf"))
    full[:, k].index_copy_(1, at, logits)
    root = torch.full((n, 1), -1, dtype=torch.int64, device=logits.device)
    rows = full.reshape(n * (k + 1), p.vocab)
    apply_plain(rows, root if drafts is None else torch.cat([root, drafts], dim=1), seats, p)
    logits.copy_(rows.reshape(n, k + 1, p.vocab)[:, k].index_select(1, at))


# ---------------------------------------------------------------------------------------------------------------------------------
# the process: one pool, made at the boot
# ---------------------------------------------------------------------------------------------------------------------------------
def active() -> Optional[Pool]:
    return _ACTIVE["pool"] if switch_on() else None


def tables_mib(seats: int, vocab: int) -> int:
    """MiB of the tables (counts and bias: 4 bytes a token and seat each; the rest is a few hundred bytes a seat)."""
    return -(-int(seats) * (int(vocab) * 8 + 8 * STOPS + 24) // (1 << 20))


def booking_mib(seats: int, vocab: int) -> int:
    """MiB of the tables that :func:`install` will make; 0 = none."""
    if not switch_on() or seats <= 0 or vocab <= 0 or tables_mib(seats, vocab) > MOST_MIB:
        return 0
    return tables_mib(seats, vocab)


def install(seats: int, vocab: int, device: Any, without: str = "a round of a request with a penalty counts on the host and runs in Python", group: Any = None) -> Optional[Pool]:
    """The boot: tables, kernels, and the kernels held against :func:`apply_plain`. None = the switch is off or the check failed, said by name with ``without``: what this drafter does then. ``group``: ranks that
    draw the same tokens count all of them or none: a round with a penalty gathers its logits, and a rank that knows of no penalty would not take part. Called by every rank of it, equally often."""
    if not switch_on():
        _ACTIVE["pool"] = None
        logger.info("%s OFF (%s=0): %s", MARK, ENV, without)
        return None
    if tables_mib(seats, vocab) > MOST_MIB:
        logger.warning("%s OFF: tables for %d seats x %d tokens would take %d MiB, %d at the most are made -- %s (start with a number of requests: --max-running-requests)", MARK, seats, vocab, tables_mib(seats, vocab), MOST_MIB, without)
        _ACTIVE["pool"] = None
        return None
    cur = _ACTIVE["pool"]
    if cur is not None and (cur.seats, cur.vocab, cur.counts.device) == (int(seats), int(vocab), torch.device(device)):
        return cur
    pool, ok, why = Pool(seats, vocab, device), True, "no card"
    if pool.counts.is_cuda:
        try:
            from flliper.jit_kernel import row_penalties as K
            from flliper.srt.utils.jit_cold_build import cold_build_window

            with cold_build_window(f"{MARK} kernel"):      # a first build takes half a minute: the peers' deadlines know it
                K.load()
            ok, why = selftest(pool)
        except Exception as exc:  # noqa: BLE001 -- no compiler, no kernel: the host's count, said by name
            ok, why = False, f"the kernels are not to be had ({type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''})"
    if group is not None and int(getattr(group, "world_size", 1) or 1) > 1:
        said = torch.tensor([int(ok)], dtype=torch.int32)
        torch.distributed.all_reduce(said, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
        if ok and not int(said.item()):
            ok, why = False, "another rank of the group cannot count"
    if not ok:
        logger.error("%s OFF: %s -- %s", MARK, why, without)
        _ACTIVE["pool"] = None
        return None
    _ACTIVE["pool"] = pool
    logger.info("%s ON: %d seats x %d tokens, %.1f MiB (counts and biases on the card; every row of a window counts the tokens in front of it, the accept counts what it took; %s; %s=0 = the host's "
                "count of before)", MARK, pool.seats, pool.vocab, pool.bytes() / 2 ** 20, why, ENV)
    return pool


def counts(batch: Any) -> bool:
    """Does the card count for this batch's rounds? Then the host neither counts nor builds a [requests, vocabulary] table for them."""
    if active() is None or getattr(batch, "spec_algorithm", None) is None or batch.spec_algorithm.is_none():
        return False
    mode = getattr(batch, "forward_mode", None)
    return mode is not None and mode.is_decode()


def wanted(batch: Any) -> bool:
    """Does a request of the batch ask for any of it, whoever counts? The same answer on every rank: it needs no table."""
    return switch_on() and any(kinds(r) for r in getattr(batch, "reqs", None) or ())


def asked(batch: Any) -> int:
    """What the requests of the batch still ask for, all of them together, as bits (:func:`kinds`); 0 = nothing, or the card does not count."""
    k = 0
    for r in batch.reqs if active() is not None else ():
        k |= kinds(r)
    return k


def begin_round(batch: Any, window: torch.Tensor) -> Optional[RoundPenalties]:
    """In front of a round's accept, on its stream and outside any recording: None for a batch without a penalty (three reads a request), else the seats of new requests are written
    and the round's penalties hang on its sampling info. A window that reads the rest of a prompt (formhp_short_read) is no round: its first token is the prompt's, and what the request says first is drawn behind it."""
    si = getattr(batch, "sampling_info", None)
    pool = active()
    if si is None or pool is None or getattr(batch, "formhp_reads_prompt", False):
        return None
    si.penalties, k = None, asked(batch)
    if not k:
        return None
    n = len(batch.reqs)
    pool.sync(batch.reqs, window.reshape(n, -1)[:, 0])
    si.penalties = RoundPenalties(pool, [int(r.req_pool_idx) for r in batch.reqs], k)
    return si.penalties


def for_graph(seats: int) -> Optional[RoundPenalties]:
    """For a draft graph that is captured for rounds with a penalty: it reads the tables, which request sits where comes with the graph's own input. None = no such graph."""
    pool = active()
    return RoundPenalties(pool, list(range(int(seats))), 0) if pool is not None and draft_on() else None


def run_tag(batch: Any, drawn: Optional[torch.Tensor] = None) -> Optional[str]:
    """For whoever starts rounds without :func:`begin_round` (a run of whole rounds, a batch that takes another's place inside it): "" = no request of the batch has a penalty; TAG = one has, and every seat of
    the batch is written; None = a request is new in its seat -- also one without a penalty: the seat may hold what the request before it left. ``drawn`` (an entry a ``req_pool_idx``: the last token
    each request drew, on the card; the FutureMap's): the seats are written here, on the caller's stream, instead. Requests that are not new are not touched: their rounds may be under way."""
    pool = active()
    if pool is None or not asked(batch):
        return ""
    if drawn is not None and not pool.written(batch.reqs):
        pool.sync(batch.reqs, drawn.index_select(0, pool._to([int(r.req_pool_idx) for r in batch.reqs], torch.int64)))
    return TAG if pool.written(batch.reqs) else None


def selftest(pool: Pool, rows: int = 4) -> Tuple[bool, str]:
    """The kernels at the server's own vocabulary against :func:`apply_plain` and a count, both on the host: every kind alone, all together, a seat without any, tokens that repeat inside the window. On the
    card it takes seven seats' tables and one tensor of their rows (some 20 MiB for a moment, 40 at the Qwen's vocabulary)."""
    from flliper.jit_kernel import row_penalties as K

    try:
        n, v, dev = min(7, pool.seats), pool.vocab, pool.counts.device
        t = Pool(n, v, "cpu")
        g = torch.Generator(device="cpu").manual_seed(1224)
        hist = torch.randint(0, v, (n, 300), generator=g)
        hist[:, :40] = hist[:, 40:80]                                  # tokens said twice
        for s in range(n):
            t.counts[s] = torch.bincount(hist[s], minlength=v).to(torch.int32)
        t.lens.fill_(300)
        par = ((0.0, 0.0, 1.0, 0, 0.0), (0.3, 0.0, 1.0, 0, 0.0), (0.0, 0.7, 1.0, 0, 0.0), (0.0, 0.0, 1.2, 0, 0.0), (0.0, 0.0, 1.0, 302, 0.0), (0.0, 0.0, 1.0, 0, 5.0), (-0.2, 0.4, 0.9, 303, -3.0))[:n]
        for s, (fr, pr, re, le, bi) in enumerate(par):
            t.frequency[s], t.presence[s], t.repetition[s], t.least[s] = fr, pr, re, le
            t.stops[s, :2] = torch.tensor([int(hist[s, 0]), (int(hist[s, 1]) + 1) % v])
            t.bias[s, hist[s, 5].item()], t.bias[s, (hist[s, 6].item() + 1) % v] = bi or 9.0, -bi or 9.0      # a seat without a bias: what stands in its row is not read
            t.biased[s] = int(bi != 0.0)
        window = torch.randint(0, v, (n, rows), generator=g)
        window[:, 1] = hist[:, 0]                                       # a token of the history, and one that comes twice in the window
        window[:, rows - 1] = window[:, min(2, rows - 1)]
        at, card = torch.arange(n, dtype=torch.int64), t.to(dev)
        r = RoundPenalties(card, list(range(n)), BIAS | FREQUENCY)
        worst, touched = 0.0, 0
        for dtype in (torch.float32, torch.bfloat16):
            x = (torch.randn(n * rows, v, generator=g) * 6.0).to(dtype)
            want, got = x.clone(), x.to(dev, copy=True)
            apply_plain(want, window, at, t)
            why = K.unfit(got, window.to(dev), v)
            if why is not None:
                return False, f"the kernel does not take the server's shape: {why}"
            r.apply(got, window.to(dev), at.to(dev))
            got = got.cpu()
            if not torch.equal(torch.isinf(want), torch.isinf(got)):
                return False, f"{dtype}: other tokens blocked than by the rule"
            fin = ~torch.isinf(want)
            d = ((want - got).abs() / want.abs().clamp_min(1.0))[fin].max().item()
            worst, touched = max(worst, d), touched + int((want != x).sum())
            if d > (1e-5 if dtype == torch.float32 else 2.0 ** -7):
                return False, f"{dtype}: {d:.1e} away from the rule"
            if not torch.equal(got[:rows], x[:rows]) or torch.equal(got, x):
                return False, f"{dtype}: the seat without a penalty was changed, or no seat was"
        ids = torch.randperm(v, generator=g)[: v // 2].sort().values                     # a drafter's own list, a few of its columns scored
        ids = torch.cat([ids, hist[:, :12].reshape(-1), t.stops[:, 0]]).unique()
        scored = torch.isin(ids, torch.cat([hist[:, :12].reshape(-1), window.reshape(-1), t.stops[:, 0], ids[:64]]))
        x = torch.where(scored, torch.randn(n, len(ids), generator=g) * 6.0, float("-inf"))
        want, got = x.clone(), x.to(dev, copy=True)
        draft_plain(want, ids, window[:, 1:], at, t)
        why = K.draft_unfit(got, ids.to(dev), window[:, 1:].contiguous().to(dev), v)
        if why is not None:
            return False, f"the drafter's kernel does not take the server's shape: {why}"
        r.propose(got, window[:, 1:].to(dev), at.to(dev), ids.to(dev))
        got = got.cpu()
        fin = ~torch.isinf(want)
        if not torch.equal(fin, ~torch.isinf(got)) or not torch.equal(want.argmax(-1), got.argmax(-1)) or float(((want - got).abs() / want.abs().clamp_min(1.0))[fin].max()) > 1e-5 or torch.equal(got, x):
            return False, "the drafter's rows are not the rule's"
        decided = torch.randint(0, v, (n, rows), generator=g)
        decided[:, 1] = decided[:, 0]
        taken = torch.tensor([1 + s % rows for s in range(n)], dtype=torch.int32)
        want_c = t.counts.clone()
        for s in range(n):
            for j in range(int(taken[s])):
                want_c[s, decided[s, j]] += 1
        r.commit(decided.to(torch.int32).to(dev), taken.to(dev), at.to(dev))
        if not torch.equal(card.counts.cpu(), want_c) or card.lens.tolist() != [300 + int(x) for x in taken]:
            return False, "the count behind the accept is not the host's"
        return True, f"self-test PASSED: {n} kinds of requests, {touched} logits moved as the rule says, worst {worst:.1e}"
    except Exception as exc:  # noqa: BLE001 -- the boot goes on with the count of before
        return False, f"self-test raised {type(exc).__name__}: {exc}"
