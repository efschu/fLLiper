# SPDX-License-Identifier: Apache-2.0
"""What the penalizers have counted of a request, kept with the request.

The repetition, frequency and presence penalties and ``min_new_tokens`` are counted in tensors of the running batch, a token a step (``ScheduleBatch.cumulate_penalty_output_tokens``). A request that is retracted leaves the
batch, and the batch its prompt is read into again began to count at zero: behind the pause its answer went on with other penalties, and ``min_new_tokens`` began anew. So the request remembers which of its tokens have been
counted, in their order, and a new batch counts them first (``BatchedPenalizerOrchestrator.cumulate_output_history``, out of SGLang's pull request 47252).

Remembered, and not simply all it has said, as that pull request has it, because that is not what an answer without a pause has here:

* With overlap a step is prepared before the last one's token is known, and counts the one before it (in the very first one the prompt's last token). The request goes on one token behind, as it did: no token is counted
  twice and none is left out.
* With speculative decoding only the last token of a round reaches the penalizers (``speculative.eagle_utils.eagle_prepare_for_decode``); so it does behind a pause. The last round's in front of the pause is counted by the prompt
  pass, which names a token where the next round would have; with overlap by the step behind it.

Nothing changes for a request that has never been retracted: the token of every step is the one it has always been. (SGLang has changed that since, in its pull requests 51788 and 52035: every token once, right
behind its sampling, out of a pool of its own. That is another count for every request with a penalty, and a rebuilding of the samplers of all drafters.)"""

from __future__ import annotations

from typing import Any, List, Optional

#: the place of the prompt's last token among the counted ones: counted in a first step that is prepared before any token is known
PROMPT = -1


class Counted:
    """``order``: the places in ``output_ids`` of the tokens counted so far, one a step (:data:`PROMPT` = the prompt's last). ``next``: behind a retraction, the place of the next step's; None = the last known token, as ever.
    ``again``: so many tokens the request had when a prompt pass that reads it again was built, None = no such pass since the last step."""

    __slots__ = ("order", "next", "again")

    def __init__(self) -> None:
        self.order: List[int] = []
        self.next: Optional[int] = None
        self.again: Optional[int] = None


def penalised(req: Any) -> bool:
    p = req.sampling_params
    return p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0 or p.presence_penalty != 0.0 or p.min_new_tokens > 0


def _of(req: Any) -> Counted:
    c = getattr(req, "penalty_counted", None)
    if not isinstance(c, Counted):
        c = req.penalty_counted = Counted()
    return c


def _drafts(batch: Any) -> bool:
    algorithm = getattr(batch, "spec_algorithm", None)
    return algorithm is not None and not algorithm.is_none()


def _on_the_card(batch: Any) -> bool:
    """The card counts every token a round of drafts takes (``speculative.formhp_penalties``), and this count serves the prompt pass alone: whoever reads an answer again names its next token behind all of it."""
    from flliper.srt.speculative import formhp_penalties

    return _drafts(batch) and formhp_penalties.active() is not None


def _behind(batch: Any) -> bool:
    """A step is prepared before the last one's tokens are known."""
    return getattr(batch, "enable_overlap", False) is True


def _before_the_next(order: List[int], said: int, drafts: bool, behind: bool = False) -> List[int]:
    """The tokens that are counted when a prompt pass names the token behind the ``said`` ones. Without drafts every step names one token: the first comes from the prompt's pass and the k-th behind it from a step that has
    counted k tokens. (One more than ``order`` where the last step's token is known, ``order`` itself where it was given up with the retraction.) With drafts: those of the rounds there were."""
    order = [i for i in order if i < said]
    if drafts:
        return order if behind or said - 1 in order[-1:] else order + [said - 1]
    order = order[:said]
    while len(order) < said:
        order.append(min(order[-1] + 1 if order else 0, said - 1))
    return order


def _token(req: Any, place: int) -> int:
    return int(req.output_ids[place] if place >= 0 else req.origin_input_ids[-1])


def before(batch: Any, req: Any) -> List[int]:
    """The tokens of ``req`` a batch that is being built has to count before its first step; [] for a request that begins. (Asked for every piece of a prompt that is read in pieces: nothing is noted but that it was.)"""
    said = len(req.output_ids)
    if not said:
        return []
    if _on_the_card(batch):
        return [int(t) for t in req.output_ids] if penalised(req) else []
    c, retracted = getattr(req, "penalty_counted", None), getattr(req, "retraction_count", 0)
    reads = getattr(getattr(batch, "forward_mode", None), "name", None) in ("EXTEND", "SPLIT_PREFILL", "MIXED")
    if reads and isinstance(retracted, int) and retracted > 0 and penalised(req):
        c = _of(req)
        c.again = said
        order = _before_the_next(c.order, said, _drafts(batch), _behind(batch))
    else:                                                     # (built for its next step, which counts by itself what is new: a decode that comes back from host RAM, a prompt read on another server)
        order = [i for i in c.order if i < said] if isinstance(c, Counted) else []
    return [_token(req, i) for i in order]


def step(batch: Any, req: Any) -> int:
    """The token of ``req`` the step that is being prepared counts."""
    last = len(req.output_ids) - 1
    if not penalised(req):
        return _token(req, last)
    c = _of(req)
    if c.again is not None:
        drafts = _drafts(batch)
        c.order = _before_the_next(c.order, c.again, drafts, _behind(batch))
        if not drafts:
            c.next = c.order[-1] + 1 if c.order else 0
        else:                                                 # (one round's last token at the most is still to be counted)
            c.next = None if c.again - 1 in c.order[-1:] else c.again - 1
        c.again = None
    place = last
    if c.next is not None and c.next <= last:
        place, c.next = c.next, None if _drafts(batch) else c.next + 1
    c.order.append(place)
    return _token(req, place)
