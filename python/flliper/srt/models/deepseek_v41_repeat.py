# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's rounds with proposals out of the conversation's own text behind the drafter's (``speculative/formhp_text_repeat``, adapted from Basalt v0.10.0, MIT).

The drafter runs behind every round as before and says five tokens. Where it is sure of them and they go along a place the text has had, the text goes on behind them, and the round may be wider than the drafter's block. Whether it
is, the choice by the rounds' measured times says as ever (``DeepseekV41ForCausalLM._tokens_of``): what does not pay is not computed. A round computes every proposal, so an answer never depends on them.

Where the drafter is not sure, but the text has gone on from here before, a round has the text's tokens and none of the drafter's, if that makes more tokens a ms (``DeepseekV41ForCausalLM.worth``): a file that is written once more
lies further back than the 128 tokens the drafter reads.

WHAT IT COSTS A CONVERSATION THAT REPEATS NOTHING: one append of the tokens that stood and one search a round, some microseconds while the card is at the drafter, and one more search where the drafter is sure. The prompt is taken in on a thread of
its own (1 us a token, without the interpreter's lock); until it is in, the rounds are the drafter's alone. What the prompt has in common with the conversation's last one stays as it is.

Third-party: Basalt v0.10.0 (src/spec/suffix_drafter.cpp, src/spec/draft_policy.cpp, src/program/serve/slot_window.cpp), through ``formhp_text_repeat``."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Held:
    """The text of the conversation in one place, for the request ``key``: ``base`` tokens that are taken in by ``job``, and behind them ``tail``, which have stood since; so many of these are in the library's text already (``put``).
    ``base`` None = nobody knows what stands in front of the next round."""

    __slots__ = ("rep", "job", "key", "base", "tail", "put", "seen", "rounds", "asked", "alone", "said", "stood", "ms")

    def __init__(self, rep: Any):
        self.rep, self.job, self.key, self.base, self.tail, self.put = rep, None, None, None, [], 0
        self.seen: Tuple[Optional[int], List[int], int] = (None, [], 0)      # what :meth:`Texts.look` has found: behind which token, what follows, how long the repeat is
        self.zero()

    def zero(self) -> None:
        self.rounds = self.asked = self.alone = self.said = self.stood = 0
        self.ms = 0.0


class Texts:
    """The texts of the conversations that decode, by their place (``st.talk``). One thread asks: the one that launches the rounds."""

    def __init__(self, vocab: int, places: int = 1):
        from flliper.srt.speculative import formhp_text_repeat as TR

        self.on, self.held = TR.on, {t: Held(TR.Repeats(vocab)) for t in range(max(1, int(places)))}
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="ds41-text")

    def begin(self, talk: int, key: Any, prompt: Sequence[int], said: Sequence[int]) -> None:
        """The answer of the request ``key`` goes on in this place, behind ``prompt`` and what it has ``said`` so far. Nobody waits: the text is taken in beside the rounds. (An answer that only stood still for another's prompt has
        its text.)"""
        h, key = self.held.get(int(talk)), None if key is None else (key, len(prompt))         # (a client may give another question the same name)
        if h is None or key is not None and h.key == key and h.base is not None:
            return
        if not self.on():
            h.key = h.base = None                                # (switched on again in the middle of an answer: not with another one's text)
            return
        if h.job is not None:
            h.job.cancel()
        said = np.asarray(list(said), dtype=np.int64)
        h.key, h.base, h.tail, h.put = key, len(prompt) + len(said), [], 0
        h.job = self.pool.submit(lambda: h.rep.become(np.concatenate([np.array(prompt, dtype=np.int64), said])))

    def goes_on(self, talk: int, at: int) -> None:
        """The next round begins at ``at``: what stands is what is in front of that."""
        h = self.held.get(int(talk))
        if h is None or h.base is None:
            return
        if at > h.base + len(h.tail):
            h.base = None                                        # (tokens nobody told of: until the next answer)
            return
        if at < h.base:
            h.base, h.tail = at, []
        del h.tail[at - h.base:]
        if h.put > len(h.tail):                                  # (it is taken in: something stands behind it)
            h.put = len(h.tail)
            h.rep.cut(at)

    def stood(self, talk: int, at: int, tokens: Sequence[int]) -> None:
        """These tokens, from ``at`` on, stand."""
        h = self.held.get(int(talk))
        if h is not None and h.base is not None:
            self.goes_on(talk, at)
            if h.base is not None:
                h.tail += tokens
                h.rounds += 1

    def _there(self, h: Held) -> bool:
        """The library's text is what stands. False = it is still being taken in, or lost."""
        job: Optional[Future] = h.job
        if h.base is None or job is None or not job.done():
            return False
        if job.cancelled() or job.exception() is not None:
            logger.warning("DS41 text: a prompt is not taken in (%s), this answer's rounds are the drafter's alone", "given up" if job.cancelled() else job.exception())
            h.base = None
            return False
        if len(h.rep) > h.base + h.put:                          # (taken in longer than what stands by now)
            h.rep.cut(h.base + h.put)
        if h.put < len(h.tail):
            h.rep.append(h.tail[h.put:])
            h.put = len(h.tail)
        return True

    def look(self, talk: int, known: int, most: int) -> List[int]:
        """What the text goes on with behind the token ``known``, for :meth:`choose`: searched for while the card is at the drafter. -> of a repeat that may take the drafter's place whatever that says: what is likely to be asked for
        next. (Three tokens in a row have been there before nearly everywhere in a program: nobody reads 672 rows for that.)"""
        from flliper.srt.speculative.formhp_text_repeat import OTHER

        h = self.held.get(int(talk))
        if h is None:
            return []
        t0, h.seen = time.perf_counter(), (None, [], 0)
        if most > 0 and self.on() and self._there(h):
            h.seen = (int(known), *h.rep.follow([known], most))
        h.ms += 1e3 * (time.perf_counter() - t0)
        return h.seen[1] if h.seen[2] >= OTHER else []

    def choose(self, talk: int, known: int, ids: List[int], sure: List[float], most: int, worth: Callable[[List[float]], float]) -> Tuple[List[int], List[float], int, int]:
        """The proposals of the round behind the token ``known``: the drafter's ``ids``, the text behind them where they go along it, or the text alone where that is worth more; ``worth(how sure of each)`` = tokens a ms of the best
        round out of them. -> (proposals, how sure of each, how many of them are the drafter's, how long the repeat behind the others is: 0 = they are the drafter's alone)"""
        from flliper.srt.speculative.formhp_text_repeat import DRAFTS, MARGIN

        h, best = self.held.get(int(talk)), (ids, sure, len(ids), 0)
        if h is None:
            return best
        t0, (behind, got, match) = time.perf_counter(), h.seen
        h.seen = (None, [], 0)
        if DRAFTS <= len(ids) < most and self._there(h):
            more, how, across = h.rep.extend(known, ids, sure, most)
            h.asked += 1
            if across:
                best = (more, how, len(ids), across)
        if behind == known and got:
            more, how = h.rep.alone(got, match, ids, sure)
            if more and worth(how) > MARGIN * worth(best[1]):
                best = (more, how, 0, match)
                h.alone += 1
            elif not best[3]:
                h.rep.passed(match)
        h.ms += 1e3 * (time.perf_counter() - t0)
        return best

    # DRAFTS THAT WERE DRAWN (deepseek_v41_markov.Draws) are taken with min(1, p / q), and the answer has the distribution p only if whether a draft is computed has nothing to do with which token it is. So nobody looks at them, or at
    # what follows from them, before that is decided: :meth:`choose` in two halves. What the text says is not drawn, and may be looked at whenever one likes.
    def in_place_of(self, talk: int, known: int, guess: List[float], worth: Callable[[List[float]], float]) -> Optional[Tuple[List[int], List[float], int]]:
        """In front of the choice of a round's width: the text alone, if that is worth more than the drafter's proposals, by what was known of these before they were drawn (``guess``: how sure of each). -> (proposals, how sure of
        each, how long the repeat is); None = the drafter's go."""
        from flliper.srt.speculative.formhp_text_repeat import MARGIN

        h = self.held.get(int(talk))
        if h is None:
            return None
        t0, (behind, got, match) = time.perf_counter(), h.seen
        h.seen, best = (None, [], 0), None
        if behind == known and got:
            how = h.rep.unseen(got, match)
            if how and worth(how) > MARGIN * worth(guess):
                best = got, how, match
                h.alone += 1
            else:
                h.rep.passed(match)
        h.ms += 1e3 * (time.perf_counter() - t0)
        return best

    def behind(self, talk: int, known: int, ids: List[int], sure: List[float], most: int) -> Tuple[List[int], List[float], int]:
        """Once it is decided that all of the drafter's ``ids`` are computed: they and the text behind them, where they go along it. -> (proposals, how sure of each, how long the repeat is; 0 = they are the drafter's alone)"""
        from flliper.srt.speculative.formhp_text_repeat import DRAFTS

        h = self.held.get(int(talk))
        if h is None or not DRAFTS <= len(ids) < most or not self._there(h):
            return ids, sure, 0
        t0 = time.perf_counter()
        got = h.rep.extend(known, ids, sure, most)
        h.asked += 1
        h.ms += 1e3 * (time.perf_counter() - t0)
        return got

    def heard(self, talk: int, match: int, n: int, k: int) -> None:
        """A round had ``n`` proposals out of the text, all in front of them stood (there may be none), and ``k`` of them did."""
        h = self.held.get(int(talk))
        if h is not None:
            h.rep.heard(match, n, k)
            h.said, h.stood = h.said + n, h.stood + k

    def passed(self, talk: int, match: int) -> None:
        """There were proposals out of the text behind a repeat of ``match`` tokens, and the round computed none of them: nobody hears what they were worth."""
        h = self.held.get(int(talk))
        if h is not None:
            h.rep.passed(match)

    def over(self, talk: int) -> None:
        """An answer is over, or stands still for another's prompt: its line."""
        h = self.held.get(int(talk))
        if h is None or not h.rounds:
            return
        logger.info("DS41 text: %d rounds, %d of them asked it to go on behind the drafter's proposals, %d had it in their place: %d tokens computed out of the text, %d stood; %.2f ms in all (%.1f us a round)%s", h.rounds, h.asked,
                    h.alone, h.said, h.stood, h.ms, 1e3 * h.ms / h.rounds, "" if h.base is not None else "; its text was not known to the end")
        h.zero()


def open_(vocab: int, places: int, wide: int, block: int) -> Any:
    """:class:`Texts`, or None: rounds are no wider than the drafter's block, it is switched off, or the library cannot be had (named)."""
    try:
        from flliper.srt.speculative import formhp_text_repeat as TR

        if wide <= block + 1 or not TR.on():
            return None
        got = Texts(vocab, places)
    except Exception as exc:  # noqa: BLE001 -- the drafter's proposals alone, as before
        logger.warning("DS41 text: no proposals out of the text (%s: %s)", type(exc).__name__, str(exc)[:300])
        return None
    logger.info("DS41 text: behind %d proposals of the drafter the conversation's own text goes on, up to %d tokens a round (%s=0 = the drafter's alone)", block, wide, TR.ENV)
    return got
