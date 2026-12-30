# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WRONG-READ: an answer that was computed without one of its experts, or with numbers that are none, ends with an error. It does not go on, and nothing of it goes into a cache.

WHAT IS LOOKED AT, behind every pass of a prompt and every round, before a token of it is used:
  refused     ``ExpertTierMap.readguard_hits``: the kernels left out an expert whose 5090 row has no memory (FORMHP-MAP-READGUARD) and counted it, a layer. The sum lacks him, the tokens are wrong. The count names no
              request: every request on the card ends.
  not finite  the last hidden state of EVERY row, summed on the card: a number that is none anywhere below stays one in its row up to there. One word a request slot, 0 or NaN; NaN stays until the slot's next request
              begins. Exactly that request ends.
Both are copied to the host behind the pass, with what is copied anyway, and lie there when its result does: nobody waits for them. On the card it is one sum over the rows and two small kernels; ON says what they take.

WHAT A HIT DOES, at once:
* the requests end with 503 and a text that says why (``formhp_nan_purge._abort``, the scheduler's own way out); the tokens of this pass are never handed over;
* from the position on from which a request computed itself nothing of it stays in the prefix tree, on the card or in the RAM, and nothing goes in (``formhp_nan_purge.queue_external``); whoever sits on such a node ends,
  too. A second hit within the hour takes the request's whole text out: what it read from the cache may be the reason;
* the disk takes nothing until those nodes are gone, from the second time on nothing until the next start (``formhp_wrong_sum.Disk``);
* the lent rows go back and stay empty (:data:`LENDS`): they are the only ones that lose their memory, or become a prompt's buffers, in the run. Experts the table still has in a row of the 5090 without memory, or in
  one whose scales are broken, are brought back onto the RAM row that holds their bytes (``formhp_row_guard.RowGuard.bring_home``);
* the log says so in lines that begin with FORMHP-WRONG-READ: layer, card, row, expert, request. None of them comes without a hit, but those that say ON.
The server goes on.

EVERY START SHOWS IT (:func:`prove`), behind the warm phases and with the boot's hold still up: in the middle of two answers of the boot's own a broken word, and a lookup that was left out, are written on the CARD, where
only the copies behind the recorded rounds bring them to the host. Both requests have to end with the error. A count that is kept on the card and never arrives looks like a server without a fault; that was so once, for
two months. Nothing follows from such an end: no cache is emptied, the disk stays open, the lend stays. If one of them is answered to its end the line says BLIND.

WHAT IT DOES NOT SEE. A wrong number that is finite, computed from an expert whose row is mapped: the order in which rows lose and get their memory is there for that (formhp_row_guard), and the counts of who computed
what (FORMHP-ROUND-TALLY, FORMHP-PASS-TALLY; what they find ends an answer by FORMHP-WRONG-SUM).

``FLLIPER_FORMHP_ANSWER_GUARD=0``: nobody looks. A server that starts with it records its decode without the sum; turned on later, the refused lookups and the prompts' passes are looked at."""

from __future__ import annotations

import logging
import os
import sys
import time
import weakref
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from flliper.srt import formhp_wrong_sum as _sums

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-WRONG-READ", "FLLIPER_FORMHP_ANSWER_GUARD"
SLOTS = 1024                 # request slots there is a word for; a server has as many as requests may run
KEPT = 4096                  # requests whose first own position is remembered
AGAIN_S = 3600.0
LENDS = ("flliper.srt.formhp_lend_rows", "flliper.srt.formhp_partner_lend")      # whose rows change hands in the run: the 5090's, the partner cards' (where there is such a lend)
SAY_EVERY = 1 << 16

#: the proof's requests: formhp_cxxwarm.RID_PREFIX in front, so the boot's hold lets them through. The word, or the count, is written at the third look at such an answer, and again every eighth one
PROOF = "formhp-cxxwarm-wrongread-"
NUMBER, EXPERT = PROOF + "number-", PROOF + "expert-"
PLANT_AT, AGAIN = 3, 8
OF_THE_BOOT = ("formhp-cxxwarm-", "boot-warmup-", "HEALTH_CHECK")

_GUARD: Optional["weakref.ref[AnswerGuard]"] = None


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def current() -> Optional["AnswerGuard"]:
    """The guard of this process's host, None = none (another server, or switched off at the start)."""
    r = _GUARD
    return r() if r is not None else None


def attach(tier_map: Any, stats: Any) -> Optional["AnswerGuard"]:
    """With the captured window's runtime, before the first recording: the words lie at their addresses from then on, and ``stats`` copies them behind every round."""
    global _GUARD
    _GUARD = None
    if getattr(tier_map, "readguard_hits", None) is None or getattr(stats, "_h_rguard", None) is None:
        return None
    g = AnswerGuard(tier_map, stats)
    _GUARD = weakref.ref(g)
    if not g.open:
        logger.info("%s off (%s=0): an answer without one of its experts, or with numbers that are none, goes on", MARK, ENV)
        return g
    try:
        us = g.cost()
    except Exception as exc:  # noqa: BLE001 -- a measurement
        logger.warning("%s its price on the card could not be measured: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        us = None
    logger.info("%s ON: every pass and every round is looked at before its tokens are used%s (%s=0 in the switch file: nobody looks)", MARK, "" if us is None else f"; on the card at most {us:.1f} us a round of 16 rows", ENV)
    return g


class AnswerGuard:
    def __init__(self, tier_map: Any, stats: Any):
        self.map, self.stats = tier_map, stats
        self.flags = torch.zeros(SLOTS, dtype=torch.float32, device=tier_map.readguard_hits.device)
        self.h_flags, self.h_hits = stats.watch(self.flags), stats._h_rguard
        self.v_flags, self.v_hits = self.h_flags.numpy(), self.h_hits.numpy()
        self.seen = self.v_hits.copy()
        self.total = int(self.seen.sum())
        #: who has a slot, since his first pass; from which position on he computed himself
        self.owner: Dict[int, str] = {}
        self.first: "OrderedDict[str, int]" = OrderedDict()
        self.ended: "OrderedDict[str, bool]" = OrderedDict()
        self.last_hit: Optional[float] = None
        self.n = self.ns = self.hits = 0
        self.open = self.recorded = on()
        #: the boot's proof: open until the first request that is not the boot's own; {rid: looks so far}; lookups made up and not seen yet; for how many requests a round was recorded with the sum in it
        self.proof, self.planted, self.made, self.sizes = True, {}, 0, set()

    # -- on the card ------------------------------------------------------------------------------------------------------------------------
    def rows(self, hidden: torch.Tensor, batch: Any) -> None:
        """Behind the model's last block, in front of the logits: ``hidden`` [rows, H], every row of the pass. Recorded with a decode round; behind a prompt's pass the words go to the host from here."""
        extend = bool(batch.forward_mode.is_extend())
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if not (self.recorded if capturing else self.open):
            return
        if capturing:
            self.sizes.add(int(batch.req_pool_indices.shape[0]))
        if extend:
            self.begin(batch.rids or (), getattr(batch, "req_pool_indices_cpu", None), batch.req_pool_indices, batch.extend_prefix_lens_cpu)
        self._sum(hidden, batch.req_pool_indices, batch.extend_seq_lens if extend else None)
        if not capturing:
            self.h_hits.copy_(self.map.readguard_hits, non_blocking=True)
            self.h_flags.copy_(self.flags, non_blocking=True)

    def _sum(self, hidden: torch.Tensor, slots: torch.Tensor, lens: Optional[torch.Tensor]) -> None:
        n, rows = int(slots.shape[0]), int(hidden.shape[0])
        if lens is None or n == 1:
            s = hidden.reshape(n, -1).sum(-1, dtype=torch.float32)
        else:
            s, slots = hidden.sum(-1, dtype=torch.float32), torch.repeat_interleave(slots, lens.to(slots.device), output_size=rows)
        self.flags.index_add_(0, slots, s - s)                     # 0 for a number, NaN for one that is none

    def begin(self, rids: Any, slots: Optional[torch.Tensor], on_card: torch.Tensor, pre: Any) -> None:
        """A request's first pass: the word of its slot is somebody else's until here. On the pass's own stream, behind everything his predecessor launched. ``slots``: the host's copy of ``on_card``; ``pre``: where
        each request's rows of this pass begin."""
        if slots is None or pre is None or len(rids) != len(slots):
            return
        for i, (rid, slot) in enumerate(zip(rids, slots.tolist())):
            rid = str(rid)
            if self.owner.get(slot) == rid:
                continue
            self.owner[slot] = rid
            self.first[rid] = min(int(pre[i]), self.first.pop(rid, int(pre[i])))
            while len(self.first) > KEPT:
                self.first.popitem(last=False)
            self.flags.index_fill_(0, on_card[i:i + 1], 0.0)

    def moved(self, old: int, new: int) -> None:
        """A running request goes on in another slot, nothing runs on the card meanwhile: its word goes along, and what stood there goes with the slot's last owner."""
        rid = self.owner.pop(old, None)
        if rid is not None:
            self.owner[new] = rid
        self.flags[new:new + 1].copy_(self.flags[old:old + 1])
        self.v_flags[new] = self.v_flags[old]

    def cost(self, hidden: int = 8192, rows: int = 16, n: int = 64) -> Optional[float]:
        """us of the card a decode round, measured as it runs there: recorded, with rows wider than any of these models has."""
        dev = self.flags.device
        if dev.type != "cuda":
            return None
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE

        x, slots = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=dev), torch.zeros(1, dtype=torch.int64, device=dev)
        self._sum(x, slots, None)
        torch.cuda.synchronize(dev)
        with CAPTURE_GATE.capture():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(n):
                    self._sum(x, slots, None)
        a, b, took = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
        for _ in range(5):
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            took.append(a.elapsed_time(b) * 1000.0 / n)
        return sorted(took)[2]

    # -- on the host ------------------------------------------------------------------------------------------------------------------------
    def look(self, processor: Any, batch: Any) -> int:
        """The result of ``batch`` lies there, none of its tokens is used yet. -> the requests that were ended. (The scheduler is asked for behind a finding alone.)"""
        t0 = time.perf_counter_ns()
        if self.n & 63 == 0 and on() != self.open:
            self.open = not self.open
            self.total, self.seen = int(self.v_hits.sum()), self.v_hits.copy()
            logger.info("%s %s from now on (%s in the switch file)%s", MARK, "ON" if self.open else "off", ENV,
                        "; the decode was recorded without the sum: its rounds are looked at for refused lookups alone" if self.open and not self.recorded else "")
        self.n += 1
        ended = 0
        if self.open:
            total, word = int(np.add.reduce(self.v_hits)), float(np.add.reduce(self.v_flags))
            if total != self.total:
                ended += self._refused(processor.metrics_reporter.scheduler, batch)
            if word != word:
                ended += self._not_finite(processor.metrics_reporter.scheduler, batch)
            if self.proof:
                self._plant(batch)
        self.ns += time.perf_counter_ns() - t0
        if self.n % SAY_EVERY == 0:
            logger.info("%s ON: looked %d times, %.1f us each on the scheduler's thread, %d hits", MARK, self.n, self.ns / 1e3 / self.n, self.hits)
        return ended

    def _plant(self, batch: Any) -> None:
        """The boot's proof (:func:`prove`): what no kernel made is written where the kernels write it. The first request of somebody else closes this for good: a rid of that name is a rid like any other then."""
        for r in getattr(batch, "reqs", None) or ():
            rid, slot = str(r.rid), getattr(r, "req_pool_idx", None)
            if not rid.startswith(OF_THE_BOOT):
                self.proof = False
                return
            if not rid.startswith(PROOF) or rid in self.ended or slot is None or r.finished():
                continue
            n = self.planted[rid] = self.planted.get(rid, 0) + 1
            if n >= PLANT_AT and (n - PLANT_AT) % AGAIN == 0:
                if rid.startswith(EXPERT):
                    self.made += 1
                    self.map.readguard_hits[:1].add_(1)
                else:
                    self.flags[int(slot):int(slot) + 1].fill_(float("nan"))

    def _shown(self, sched: Any, reqs: List[Any], what: str) -> int:
        """A request of the boot's proof ends as any other would, and nothing else follows: what it computed is right."""
        from flliper.srt.layers.moe import formhp_nan_purge as P

        for r in reqs:
            rid = str(r.rid)
            self.ended[rid] = True
            r.finished_len = len(r.output_ids)
            P._abort(sched, r, f"the boot's own proof: {what}, made up on the card, came to the host", mark=MARK)
            logger.info("%s ON: the boot's proof: %s, made up on the card, came to the host with the copies %d look(s) later and ended the request; the sum over the rows is recorded in the rounds of %s requests", MARK, what,
                        (self.planted.get(rid, 0) - PLANT_AT) % AGAIN + 1, ", ".join(map(str, sorted(self.sizes))) or "no (this model hands no hidden state over)")
        return len(reqs)

    def _refused(self, sched: Any, batch: Any) -> int:
        now = self.v_hits.copy()
        new, self.seen, self.total = now - self.seen, now, int(now.sum())
        layers = [(int(l), int(new[l])) for l in np.flatnonzero(new)]
        if not layers:
            return 0                                               # (a word on its way: whole at the next look)
        from flliper.srt.layers.moe import formhp_nan_purge as P

        reqs = [r for r in {id(r): r for r in list(getattr(batch, "reqs", None) or ()) + P._live_reqs(sched)}.values() if getattr(r, "req_pool_idx", None) is not None]
        if self.made and len(layers) == 1 and layers[0][0] == 0 and layers[0][1] <= self.made:
            self.made -= layers[0][1]
            return self._shown(sched, [r for r in reqs if str(r.rid).startswith(EXPERT) and str(r.rid) not in self.ended], "an expert that was not there")
        self._say("REFUSED: the kernels left out %d lookup(s) of experts whose 5090 row has no memory: %s; the table has there: %s", sum(n for _l, n in layers),
                  ", ".join(f"layer {l}: {n}" for l, n in layers[:12]), self._table() or "nobody any more")
        return self._end(sched, reqs, "one of its experts was not there (FORMHP-WRONG-READ)")

    def _not_finite(self, sched: Any, batch: Any) -> int:
        reqs = [r for r in getattr(batch, "reqs", None) or () if getattr(r, "req_pool_idx", None) is not None and int(r.req_pool_idx) < SLOTS and self.v_flags[int(r.req_pool_idx)] != 0.0
                and str(r.rid) not in self.ended and not r.finished()]
        if not reqs:
            return 0                                               # (the word of a request that is gone: its slot's next one begins with 0)
        if self.proof and all(str(r.rid).startswith(NUMBER) and self.planted.get(str(r.rid), 0) >= PLANT_AT for r in reqs):
            return self._shown(sched, reqs, "a number that is none")
        self._say("NOT FINITE: the last hidden state of %s holds numbers that are none; broken rows of the 5090: %s (a partner card's rows are not looked at)", ", ".join(f"{str(r.rid)[:8]} (slot {int(r.req_pool_idx)})" for r in reqs),
                  self._broken() or "none")
        return self._end(sched, reqs, "it was computed with numbers that are none (FORMHP-WRONG-READ)")

    def _say(self, text: str, *args: Any) -> None:
        self.hits += 1
        logger.error("%s #%d " + text, MARK, self.hits, *args)

    def _rows(self) -> Any:
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        return getattr(lr.installed() if lr is not None else None, "guard", None)

    def _table(self) -> str:
        g = self._rows()
        return ", ".join(f"layer {l} expert {e} row {r} (of {int(g.rows[l])}; {w})" for l, e, r, w in g.still_named()[:6]) if g is not None else ""

    def _broken(self) -> str:
        g = self._rows()
        try:
            return ", ".join(f"layer {l} row {r} expert {e}" for l, r, e in g.broken()[:6]) if g is not None else ""
        except Exception as exc:  # noqa: BLE001 -- what ends the answers is known without it
            return f"not readable ({type(exc).__name__}: {str(exc)[:120]})"

    def _end(self, sched: Any, reqs: List[Any], what: str) -> int:
        from flliper.srt.layers.moe import formhp_nan_purge as P

        now = time.monotonic()
        whole = self.last_hit is not None and now - self.last_hit < AGAIN_S
        self.last_hit = now
        reqs = [r for r in reqs if str(r.rid) not in self.ended]
        disk = _sums.Disk(now)
        start: Dict[str, Optional[int]] = {str(r.rid): 0 if whole else self.first.get(str(r.rid), 0) for r in reqs}
        for r in reqs:
            self.ended[str(r.rid)] = True
            if not r.finished():
                r.finished_len = len(r.output_ids)                 # what this pass made is never handed over
                P._abort(sched, r, f"the answer was ended: {what}; please ask again", mark=MARK)
        while len(self.ended) > KEPT:
            self.ended.popitem(last=False)
        if not reqs:
            disk(True, anew=False)                                 # (nobody runs whose cells could get into a cache)
        elif not P.queue_external(start, what, "wrong-read", now=now, reqs=reqs, done=disk):
            disk(False)                                            # (nobody takes nodes out: FLLIPER_FORMHP_NAN_PURGE=0)
        lends = [m.installed() for m in map(sys.modules.get, LENDS) if m is not None]
        for lend in lends:
            if lend is not None:
                lend.stop(f"{MARK} #{self.hits}")
        logger.error("%s #%d ended with an error: %s; nothing of theirs goes into a cache%s%s. The server goes on", MARK, self.hits,
                     ", ".join(f"{rid[:8]} from position {p}" for rid, p in start.items()) or "nobody", " (the whole text: the second hit within an hour)" if whole else "", ", the lent rows go back and stay empty" if any(x is not None for x in lends) else "")
        return len(reqs)


def rows(hidden: torch.Tensor, batch: Any) -> None:
    """:meth:`AnswerGuard.rows` of this process's host; without one a global read."""
    g = current() if _GUARD is not None else None
    if g is not None:
        g.rows(hidden, batch)


def begins(batch: Any) -> None:
    """The scheduler's batch of a prompt's pass, before its first row is computed, whichever way it takes: a short rest goes through recorded rounds, and no model's forward sees where it begins."""
    g = current() if _GUARD is not None else None
    if g is not None and g.open:
        g.begin([r.rid for r in batch.reqs or ()], getattr(batch, "req_pool_indices_cpu", None), batch.req_pool_indices, getattr(batch, "prefix_lens", None))


def moved(old: int, new: int) -> None:
    """formhp_seat_compact: the request in slot ``old`` goes on in slot ``new``."""
    g = current() if _GUARD is not None else None
    if g is not None and max(old, new) < SLOTS:
        g.moved(int(old), int(new))


def passed() -> None:
    """Behind a pass of a model that sums no hidden state (:meth:`AnswerGuard.rows`): what the kernels refused in it goes to the host with it. Nothing while a round is recorded: the round's own copies have it."""
    g = current() if _GUARD is not None else None
    if g is not None and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        g.h_hits.copy_(g.map.readguard_hits, non_blocking=True)


def look(processor: Any, batch: Any) -> int:
    """Called by the scheduler's result processor as soon as a result lies there and before a token of it is used."""
    n = _sums.take(processor.metrics_reporter.scheduler) if _sums.pending() else 0      # FORMHP-WRONG-SUM: a tally has found one meanwhile (switched on and off by itself)
    g = current() if _GUARD is not None else None
    return n + g.look(processor, batch) if g is not None else n


def ended(req: Any) -> bool:
    """Did a hit end this request? Its tokens go into no grammar: the automaton's refusal would take the place of the reason."""
    g = current() if _GUARD is not None else None
    return _sums.ended(getattr(req, "rid", None)) or g is not None and str(getattr(req, "rid", None)) in g.ended


def clean(logits: torch.Tensor) -> None:
    """A first token is drawn from whole numbers, also in a row that has none: the draw would end the server's work on the card, and the look that ends the request comes behind it."""
    g = current() if _GUARD is not None else None
    if g is not None and g.open:
        torch.nan_to_num_(logits, nan=-1e30, posinf=1e30, neginf=-1e30)


def prove(ask: Callable[[Dict[str, Any], float], Tuple[int, Dict[str, Any], str]], clock: Callable[[], float] = time.monotonic) -> Optional[bool]:
    """The HTTP process, behind the warm phases, the boot's hold still up. ``ask(body, seconds)`` -> (HTTP status, the answer's JSON, its raw text). -> True = both requests ended with the error; False = one was answered to
    its end, said as an ERROR, the server goes on the air all the same; None = switched off."""
    if not on():
        return None
    t0, blind = clock(), []
    for kind, what in ((NUMBER, "a number that is none"), (EXPERT, "an expert that was not there")):
        code, js, raw = ask({"rid": f"{kind}{int(time.time() * 1e3) % 10 ** 9}", "text": "Zahlen der Reihe nach: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,", "sampling_params": {"max_new_tokens": 400, "temperature": 0.0, "ignore_eos": True}}, 60.0)
        if code != 503 or MARK not in raw:
            blind.append(f"{what}: HTTP {code} {str(js.get('text') if code == 200 else raw)[:80]!r}")
    if blind:
        logger.error("%s BLIND: %s, made up on the card in the middle of an answer, did not end it: such an answer goes out at this start", MARK, " | ".join(blind))
        return False
    logger.info("%s ON, shown at this start in %.1f s: a broken number and a missing expert, both made up on the card in the middle of an answer, each ended it with an error", MARK, clock() - t0)
    return True
