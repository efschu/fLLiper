# SPDX-License-Identifier: Apache-2.0
"""qwen-ruecknahme-1223 FORMHP-TAILCLOCK: where the 5090 is between two check passes of a decode round, on its own clock.

WHY (one session). A round of one session took 16.1 ms (Start 10): the check pass is measured layer by layer (GRAPHCLOCK / DENSECLOCK), the
~2.4 ms around it by nobody. They are one recorded program of the C++ round engine, no Python runs in it and event nodes are re-recorded under a reader; the profiler needs the admin key.

WHAT. One ``%globaltimer`` stamp (``formhp_hostsplit.launch_stamp``: one thread, one store) behind each part of the stretch the worker already names for its host clock (DSTEP): the recorder
takes the stamps up as nodes of the segments it cuts anyway, so the program gets no launch more. The table (8 words) rides the RUN's trace ring behind every verify replay beside the marks of the
check pass, i.e. a sampled round N carries the stretch of round N - 1 and the begin of its own check pass; the end of check pass N - 1 lies in the ring's slot before. One line beside every
GRAPHCLOCK line:

  FORMHP-TAILCLOCK rank=0 samples=8 round_ms= verify_ms= rest_ms= before_us= accept_us= states_us= publish_us= draft_kv_us= next_us= chain_us= after_us=       (median/max)

``before`` = end of the check pass -> the stretch begins (the trace copies, the logits' hand-over), ``accept`` = selection and acceptance, ``states`` = the committed GDN states, ``publish`` = the
new lengths and tokens to the next round, ``draft_kv`` = the accepted rows into the drafter's K/V, ``next`` = the drafter's next input, ``chain`` = the draft of the next round, ``after`` =
draft -> the next check pass begins (result ring, page tables, inputs). They sum to ``rest`` = round - verify. A torn or incomplete chain is counted (``invalid=``), never guessed.

THE DRAFT (Start 11: ``chain`` is 1.88 ms of 2.41). A second table (32 words) of the same kind for what lies between ``next`` and ``chain``: the
block's ids, the window's page map, the recorded draft layer by layer -- one layer (:data:`FINE_LAYER`) kernel by kernel --, its norm, the target's head over the seven rows, top-k, lattice, walk.
The stamps are nodes of the draft's own recorded graph (:func:`draft` at its places in ``models/dflash.py``). Second line:

  FORMHP-DRAFTCLOCK rank=0 samples=8 chain_us= ids_us= map_us= l0_us= l1_norm_us= .. l1_us= l2_us= l3_us= l4_us= norm_us= head_us= topk_us= lattice_us= walk_us= out_us= end_us=

A part is named by the stamp that ends it; a place that was never stamped (a drafter without convolutions) is not in the line, its time is in the next part.

``FLLIPER_FORMHP_TAILCLOCK`` (default ON; 0 = no stamp, no copy, no line). Fremdprojekte: none (NVTX / CUPTI cannot see inside a replayed graph; the in-house stamp kernel is reused)."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-TAILCLOCK"
ENV = "FLLIPER_FORMHP_TAILCLOCK"
#: the part that ENDS at a mark of the worker's round (``formhp_dstep.MARKS``); ``open`` begins the stretch
PART_OF: Dict[str, str] = {"a_pred": "open", "a_acc": "accept", "a_mamba": "states", "a_pub": "publish", "x_kv": "draft_kv", "x_end": "next", "x_chain": "chain"}
CHAIN = tuple(PART_OF.values())
SLOT = {name: i for i, name in enumerate(CHAIN)}
SLOTS = 8                                                                            # the last one takes the one-time compile stamp
TERMS = ("before",) + CHAIN[1:] + ("after",)

#: the places inside the draft, in the order the card passes them; ``l1`` = the whole rest of layer 1 behind its last named kernel
FINE_LAYER = 1
DRAFT = ("ids", "map", "l0", "l1_norm", "l1_conv_in", "l1_qkv", "l1_rope", "l1_attn", "l1_o", "l1_conv_out", "l1_mlp_norm", "l1_mlp_conv", "l1_gate_up", "l1_down", "l1", "l2", "l3", "l4", "norm",
         "head", "topk", "lattice", "walk", "out")
DRAFT_SLOT = {name: i for i, name in enumerate(DRAFT)}
DRAFT_SLOTS = 32
DRAFT_MARK = "FORMHP-DRAFTCLOCK"
#: qwen-v100-1223 (FORMHP-GDN-ASIDE): the fold of the GDN states runs on a stream of its own beside the parts behind ``accept``; its two stamps ride the draft's table
BESIDE_SLOT = {"fold_begin": DRAFT_SLOTS - 2, "fold_end": DRAFT_SLOTS - 1}

_CLOCK: Optional["TailClock"] = None


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def mark(name: str) -> None:
    """The worker's stretch, at its mark ``name``: a stamp on the current stream (a node of the recording's segment). Nothing without a clock; never raises."""
    c = _CLOCK
    if c is None:
        return
    try:
        c.stamp(name)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a round or a recording
        c.failed(exc)


def draft(name: str) -> None:
    """A place inside the draft (:data:`DRAFT`), like :func:`mark`; an unknown name (a sixth layer) is no place."""
    c = _CLOCK
    if c is None or name not in DRAFT_SLOT:
        return
    try:
        c.stamp_draft(name)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a round or a recording
        c.failed(exc)


def beside(name: str) -> None:
    """A place on the stream beside the round's (:data:`BESIDE_SLOT`), like :func:`mark`."""
    c = _CLOCK
    if c is None:
        return
    try:
        c.stamp_beside(name)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks a round or a recording
        c.failed(exc)


class TailClock:
    """The table on the card, its place in the samples and the statistics. ``stamp_fn(slot)`` and ``table`` are the test's; on a card the shared stamp kernel."""

    def __init__(self, device: Any, rank: int = 0, stamp_fn: Optional[Callable[[int], None]] = None, emit: Optional[Callable[[str], None]] = None,
                 draft_fn: Optional[Callable[[int], None]] = None):
        import torch

        self.rank, self.emit = int(rank), emit if emit is not None else logger.info
        self.table = torch.zeros(SLOTS, dtype=torch.int64, device=device)
        self.draft_table = torch.zeros(DRAFT_SLOTS, dtype=torch.int64, device=device)
        self._fn, self._fn_draft = stamp_fn, draft_fn
        self._recs: List[Dict[str, float]] = []
        self._drafts: List[Dict[str, float]] = []
        self._folds: List[Dict[str, float]] = []
        self.invalid = self.errors = 0
        if stamp_fn is None:
            from flliper.srt.layers.moe.formhp_hostsplit import launch_stamp

            launch_stamp(self.table, SLOTS - 1)                                      # compile and load now: inside a recording it would build a module mid-capture
            self._fn = lambda slot: launch_stamp(self.table, int(slot))
            self._fn_draft = lambda slot: launch_stamp(self.draft_table, int(slot))

    def stamp(self, name: str) -> None:
        self._fn(SLOT[PART_OF[name]])

    def stamp_draft(self, name: str) -> None:
        if self._fn_draft is not None:
            self._fn_draft(DRAFT_SLOT[name])

    def stamp_beside(self, name: str) -> None:
        if self._fn_draft is not None:
            self._fn_draft(BESIDE_SLOT[name])

    def take_beside(self, inside: Sequence[int], stretch: Sequence[int]) -> bool:
        """The fold beside a round :meth:`take` kept: how long it took, how long behind the acceptance it began, how far it reached past the end of the draft (the round waited for that much).
        Stamps from before this round's acceptance are an earlier round's (the states were written in front of the draft this time): no sample."""
        t0, t1, a, z = int(inside[BESIDE_SLOT["fold_begin"]]), int(inside[BESIDE_SLOT["fold_end"]]), int(stretch[SLOT["accept"]]), int(stretch[SLOT["chain"]])
        if not 0 < a <= t0 < t1:
            return False
        self._folds.append({"fold": (t1 - t0) / 1e3, "fold_from": (t0 - a) / 1e3, "fold_past": max(0, t1 - z) / 1e3})
        return True

    def take_draft(self, inside: Sequence[int], stretch: Sequence[int]) -> bool:
        """The draft of a round :meth:`take` kept: its places between the stretch's ``next`` and ``chain``. A place without a stamp is left out; one that runs backwards or past the end is another
        draft's (its window was not replayed in this round): no sample."""
        self.take_beside(inside, stretch)
        a, z = int(stretch[SLOT["next"]]), int(stretch[SLOT["chain"]])
        there = [(n, int(inside[DRAFT_SLOT[n]])) for n in DRAFT if int(inside[DRAFT_SLOT[n]]) > 0]
        t = [a] + [v for _, v in there] + [z]
        if not there or any(y < x for x, y in zip(t, t[1:])):
            return False
        rec = {n: (v - u) / 1e3 for (n, v), u in zip(there, t)}
        rec["end"], rec["chain"] = (z - t[-2]) / 1e3, (z - a) / 1e3
        self._drafts.append(rec)
        return True

    def failed(self, exc: BaseException) -> None:
        self.errors += 1
        if self.errors == 1:
            logger.warning("%s a stamp failed (%s: %s): the part is missing in the line, the round goes on (named once)", MARK, type(exc).__name__, exc)

    def take(self, stretch: Sequence[int], begin: int, begin_before: int, end_before: int) -> bool:
        """One round: the stretch's stamps, the begin of the check pass behind it, begin and end of the one before it (ns of the card's clock). -> kept"""
        t = [int(end_before)] + [int(stretch[SLOT[n]]) for n in CHAIN] + [int(begin)]
        if int(begin_before) <= 0 or min(t) <= 0 or any(b < a for a, b in zip([int(begin_before)] + t, t)):
            self.invalid += 1                                                        # a round without this stretch (a new batch's first), a torn table
            return False
        rec = {n: (b - a) / 1e3 for n, a, b in zip(TERMS, t, t[1:])}
        rec["round"], rec["verify"], rec["rest"] = (t[-1] - int(begin_before)) / 1e6, (t[0] - int(begin_before)) / 1e6, (t[-1] - t[0]) / 1e6
        self._recs.append(rec)
        return True

    def flush(self) -> Optional[str]:
        recs, self._recs, invalid, self.invalid = self._recs, [], self.invalid, 0
        drafts, self._drafts = self._drafts, []
        folds, self._folds = self._folds, []
        if not recs and not invalid:
            return None

        def q(key: str, form: str, of: Optional[List[Dict[str, float]]] = None) -> str:
            v = sorted(r[key] for r in (recs if of is None else of) if key in r)
            return f"{format(v[len(v) // 2], form)}/{format(v[-1], form)}" if v else "-"

        line = (f"{MARK} rank={self.rank} samples={len(recs)} invalid={invalid} " + " ".join(f"{k}_ms={q(k, '.2f')}" for k in ("round", "verify", "rest")) + " "
                + " ".join(f"{k}_us={q(k, '.0f')}" for k in TERMS)
                + (f" folds={len(folds)} " + " ".join(f"{k}_us={q(k, '.0f', folds)}" for k in ("fold", "fold_from", "fold_past")) if folds else "")
                + " (the card's own clock, median/max: end of the check pass -> trace copies -> selection and acceptance -> GDN states -> new lengths -> the drafter's K/V -> its next input -> the next "
                  "round's draft -> the next check pass; they sum to rest = round - verify; fold = the GDN states written beside the draft (FORMHP-GDN-ASIDE), from .. behind the acceptance, past .. the "
                  "draft's end, which is what the round waited for it; FLLIPER_FORMHP_TAILCLOCK=0 = off)")
        self.emit(line)
        if drafts:
            self.emit(f"{DRAFT_MARK} rank={self.rank} samples={len(drafts)} " + " ".join(f"{k}_us={q(k, '.0f', drafts)}" for k in ("chain",) + DRAFT + ("end",) if any(k in d for d in drafts))
                      + f" (the card's own clock, median/max, a part named by the place that ends it: ids = the block's ids and positions, map = the window's page map up to the recorded draft, l0..l4 = its "
                        f"layers, layer {FINE_LAYER} kernel by kernel, head = the target's head over the drafted rows, out = the copies behind the walk; they sum to the chain of {MARK})")
        return line


def for_card(device: Any, rank: int = 0) -> Optional[TailClock]:
    """The process' clock on the host's card, or None (off, no card, no Triton: named once). A new graph clock takes the one that stands: the recordings hold its table's address."""
    global _CLOCK
    if _CLOCK is not None:
        return _CLOCK
    if not on() or getattr(device, "type", str(device)) != "cuda":
        return None
    try:
        from flliper.srt.layers.moe.formhp_hostsplit import _HAS_TRITON

        if not _HAS_TRITON:
            return None
        _CLOCK = TailClock(device, rank)
        logger.info("%s ON: the parts of a decode round between two check passes, one stamp each inside the recorded stretch (table of %d words, copied with the exchange trace)", MARK, SLOTS)
    except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the boot
        logger.warning("%s off: %s: %s", MARK, type(exc).__name__, exc)
        _CLOCK = None
    return _CLOCK
