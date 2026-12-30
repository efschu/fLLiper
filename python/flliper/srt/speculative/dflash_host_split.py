# SPDX-License-Identifier: Apache-2.0
"""DECODE-HOST-SPLIT (fnFL2 H58) for the DFLASH spec-v2 decode round (formhp-decodeutil-1026).

Why. ``EAGLEWorkerV2`` feeds the H58 host spans (draft / vprep / launch / accept / verify / dext) and the six device marks of the round;
``DFlashWorkerV2.forward_batch_generation`` -- the decode round of Form B -- fed none of them, so on formb20/21 every DECODE-HOST-SPLIT
and FORMHP-HOSTCLOCK line read ``draft_ms=0 verify_ms=0 ... other_ms=33`` and the ~15 ms of every decode window that lie OUTSIDE the
verify graph (40 % of the window, both peer cards idle) had no name. This is the same instrument, fed at the DFLASH round's phase
boundaries:

* ``draft``  -- round start -> the drafted block is final (block prep, embed, the draft forward / replay, the greedy pick, the solo
  host's block broadcast);
* ``vprep``  -- the rank sync of the block + ``prepare_for_verify`` (the verify ForwardBatch);
* PLE stage  -- not timed here: ``finish_ple_verify_stage`` feeds ``ple_sync`` / ``ple_stage`` itself (between vprep and launch);
* ``launch`` -- the target verify forward (graph replay launch + whatever the host waits for inside it);
* ``accept`` -- verify end -> committed (logits gather, target predict, accept / bonus, logprobs, mamba commit, PLE bonus post,
  publish);
* ``verify`` -- vprep start -> accept end (= vprep + ple + launch + accept, the H58 partition);
* ``dext``   -- the committed tokens into the draft KV (``_append_target_hidden_to_draft_kv_by_loc``) up to the round's return.

Device marks: DRAFT_BEGIN/END around the draft, VERIFY_LAUNCH/END around the verify forward, DEXT_BEGIN/END around the draft-KV
append (the H58 ``DeviceGapProbe``: events read late with ``query()``, never a sync; a no-op while the split is off or under capture).

Cost: one ``perf_counter`` per boundary and a float add; the marks are the H58 ones (off unless the split's device probe is on).
The C++ round tail (formhp_cxx_tail) feeds the same two closing boundaries through ``cxx_tail_begin`` / ``cxx_tail_end`` (M1'a).

Fremdprojekte: the in-tree H58 instrument (``decode_host_split``) and its EAGLE feed are the pattern; nothing new is measured here.
"""

from __future__ import annotations

import time
from typing import Optional

from flliper.srt.managers.scheduler_components import decode_host_split as _h58

__all__ = ["DflashRoundSplit"]


class DflashRoundSplit:
    """One decode round's H58 feed. Call the methods in round order; a method called out of order (a phase skipped by an early
    return) only closes what it can -- the spans stay disjoint and never count a stretch twice."""

    __slots__ = ("_t", "_tv", "_clock")

    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._t: Optional[float] = None
        self._tv: Optional[float] = None

    def _span(self, name: str) -> None:
        if self._t is None:
            return
        t1 = self._clock()
        setattr(_h58.SPLIT, name, getattr(_h58.SPLIT, name) + (t1 - self._t) * 1000.0)
        self._t = t1

    def begin(self) -> None:
        self._t = self._clock()
        self._tv = None
        _h58.mark(_h58.MARK_DRAFT_BEGIN)

    def draft_end(self) -> None:
        _h58.mark(_h58.MARK_DRAFT_END)
        self._span("draft_ms")
        self._tv = self._t

    def vprep_end(self) -> None:
        self._span("vprep_ms")

    def launch_begin(self) -> None:
        # the PLE stage between vprep and the launch notes its own spans (ple_sync / ple_stage); restart the chain here so the launch
        # span does not count it a second time
        if self._t is not None:
            self._t = self._clock()
        _h58.mark(_h58.MARK_VERIFY_LAUNCH)

    def launch_end(self) -> None:
        _h58.mark(_h58.MARK_VERIFY_END)
        self._span("launch_ms")

    def accept_end(self) -> None:
        self._span("accept_ms")
        if self._tv is not None and self._t is not None:
            _h58.SPLIT.verify_ms += (self._t - self._tv) * 1000.0
        self._tv = None
        _h58.mark(_h58.MARK_DEXT_BEGIN)

    def dext_end(self) -> None:
        _h58.mark(_h58.MARK_DEXT_END)
        self._span("dext_ms")
        self._t = None

    # -- M1'a (forward-paketplan-v4-1103, review v3 K-1): the C++ round tail (formhp_cxx_tail._engine_round) --------------
    # The engine runs accept .. the chained draft of N+1 as ONE command; the Python stretch's accept_end/dext_end never ran
    # there, so the device probe dropped every such round (gpu_unread 64/64). The engine round brackets its command with these
    # two: same marks and spans as the Python tail, the round tagged ``cxx`` so DECODE-HOST-SPLIT reports it apart (accept =
    # verify end -> the command, dext = the engine command incl. the chained draft).

    def cxx_tail_begin(self) -> None:
        """Right before the engine command (its gates passed): closes accept/verify, records DEXT_BEGIN, tags the round."""
        self.accept_end()
        _h58.tag_cxx_tail()

    def cxx_tail_end(self) -> None:
        """Right after ``run_command`` returned DONE (every op of the stretch queued on the forward stream)."""
        self.dext_end()
