# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: the scheduler's overlap for drafted rounds whose output a grammar constrains.

ORIGIN: SGLang pull request #31488 "Overlap grammar (constrained decoding) with speculative decode verify" (merged 2026-07-21, Apache-2.0,
https://github.com/sgl-project/sglang/pull/31488). Taken over: a request's automaton is advanced over the previous round's tokens INSIDE the verify, right after the target
forward was launched (the "grammar barrier"); the draft tokens come to the host by copies queued ahead of that launch; the mask lies in pinned memory and goes up without a
wait; the result path takes the tokens the barrier kept instead of advancing again. Read as well: #32393, #32409 (refactorings), #55540 (streams from the barrier), #52128
(open: the sync of a mixed step -- mixed chunks are off here).
OURS: what the barrier advanced is kept per request, not per result (a chunk still in flight does not mark its request done); a round the card gave up is named before its
tokens enter an automaton (formhp_round_accept); the wait is booked as the result's wait (DECODE-HOST-PERIOD); the runtime switch; the line.

WHY. A batch with a grammar gave the overlap up (scheduler.is_disable_overlap_for_batch, "We do not support overlap + spec + grammar yet"): the previous result was processed
before the launch, and the mask -- pageable memory -- was copied to the card behind the verify just launched, so the thread stood until the card had finished the round.
Whatever the thread does between two rounds came on top of the card's round. 14 boots of 21./22.12., medians, no prefill inside: bs1 17.0 against 10.7 ms a round,
bs2 22.1 / 12.5, bs4 23.3 / 14.0, bs8 25.6 / 20.2; at most 29 % of the decode time of the evening job of 21.12. (1328 structured outputs).

A round R+1 now:   draft, copies of the draft tokens, target verify launched
                 | R's result waited for, its tokens through the automata, the draft tokens, the masks and their upload, accept + next draft queued
                 | R's result processed (text, stops, cache).
Left of the first bar nothing waits for the card; the middle runs beside the verify of R+1.

``FLLIPER_FORMHP_GRAMMAR_OVERLAP`` (default 1; a runtime switch, formhp_pf2b_switches.NAMES): 0 = as before, the overlap given up and both copies blocking. The barrier itself
is asked in either position: the switch may change between the scheduler's look and the worker's.

THE DFLASH WORKER (qwen-1225) asks for the barrier at the same place of its round (``DFlashWorkerV2._grammar_draft`` in front of the launch, ``_grammar_masks`` behind it); its verify block is one chain, so the
draft tokens are all it needs on the host (:class:`DraftChain`). The result path and the scheduler's rule are the same ones.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_GRAMMAR_OVERLAP"
MARK = "FORMHP-GRAMMAR-OVERLAP"
LINE_S = 60.0
_ST: Dict[str, Any] = {"t": None, "rounds": 0, "ahead": 0, "result_ms": 0.0, "mask_ms": 0.0, "total": 0}


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def wire(worker: Any, barrier: Callable[[], int]) -> bool:
    """The scheduler, once: a worker whose verify asks for the barrier (it has the attribute) gets it; any other keeps giving the overlap up."""
    if not hasattr(worker, "grammar_barrier"):
        return False
    worker.grammar_barrier = barrier
    return True


def overlaps(worker: Any) -> bool:
    """May a decode batch with a grammar be launched ahead of the previous result? Only when the worker advances the automata itself."""
    return on() and getattr(worker, "grammar_barrier", None) is not None


class _OnTheHost:
    """A draft's tensors on the host. ``ahead``: copies queued behind the draft and in front of the verify, nobody waits before :meth:`tensors`; else the blocking copies as before."""

    def __init__(self, src: Tuple[torch.Tensor, ...], ahead: bool):
        self.ahead, self._done = bool(ahead), None
        if not self.ahead:
            self._t = tuple(t.cpu() for t in src)
            return
        from flliper.srt.managers.utils import _async_d2h

        self._t = tuple(_async_d2h(t) for t in src)
        if src[0].is_cuda:
            self._done = torch.cuda.Event()
            self._done.record()

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        if self._done is not None:
            self._done.synchronize()
        return self._t

    def upload(self, mask: torch.Tensor, device: Any) -> torch.Tensor:
        """The mask to the card: queued behind the verify, in front of the accept that reads it. From pageable memory the copy blocks until the card gets there."""
        return mask.to(device, non_blocking=True) if self.ahead else mask.to(device)


class DraftTree(_OnTheHost):
    """The verify input's token tree: (retrieve_next_token, retrieve_next_sibling, draft tokens)."""

    def __init__(self, verify_input: Any, ahead: bool):
        rnt = verify_input.retrieve_next_token
        super().__init__((rnt, verify_input.retrieve_next_sibling, verify_input.draft_token.view(rnt.shape)), ahead)


class DraftChain(_OnTheHost):
    """The draft tokens of a verify block that is one chain, [requests, block], the anchor in front."""

    def __init__(self, draft_tokens: torch.Tensor, ahead: bool):
        super().__init__((draft_tokens,), ahead)


def barrier(fn: Optional[Callable[[], int]]) -> float:
    """The previous round's tokens through the automata, before a mask of this round is built. -> when it was done (perf_counter)."""
    t0 = time.perf_counter()
    n = int(fn() or 0) if fn is not None else 0
    t1 = time.perf_counter()
    _ST["ahead"] += int(n > 0)
    _ST["result_ms"] += (t1 - t0) * 1e3
    return t1


def note(t_masks: float) -> None:
    """One constrained round's masks are on their way (``t_masks``: when their work began); a line a minute."""
    now = time.perf_counter()
    _ST["rounds"] += 1
    _ST["total"] += 1
    _ST["mask_ms"] += (now - t_masks) * 1e3
    if _ST["t"] is None or now - _ST["t"] >= LINE_S:
        n = _ST["rounds"]
        logger.info("%s %s constrained rounds=%d (total %d) launched ahead of the previous result=%d; a round: %.2f ms for that result and its automata, %.2f ms for draft "
                    "tokens + masks + upload -- beside the verify just launched (%s=0 = the overlap given up; SGLang #31488)", MARK, "on" if on() else "OFF", n, _ST["total"],
                    _ST["ahead"], _ST["result_ms"] / n, _ST["mask_ms"] / n, ENV)
        _ST.update(t=now, rounds=0, ahead=0, result_ms=0.0, mask_ms=0.0)
