# SPDX-License-Identifier: Apache-2.0
"""A request that is retracted and goes on later has the penalties, and the ``min_new_tokens``, it would have without the pause (sampling/penaltylib/counted). Before, the batch its prompt was read into again counted from
zero. Real classes: ScheduleBatch, SamplingBatchInfo, the four penalizers. The loop is played, in the three orders the real one has: every token known before the next step is prepared; with overlap, one step behind; and
with overlap where a prompt's own token is known at once. What each step's logits meet is held against the answer that never stood, token by token."""
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.managers import schedule_batch as sb
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.sampling import sampling_batch_info as sbi
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

VOCAB, EOS = 11, 2
TEXT = [5, 5, 7, 5, 9, 1, 7, 7, 3, 5, 9, 9, 0, 4, 5, 6]          # what is said, whatever the penalties: they are looked at, not obeyed
PENALTIES = {"repetition": dict(repetition_penalty=1.5), "frequency": dict(frequency_penalty=0.5), "presence": dict(presence_penalty=0.75), "min_new_tokens": dict(min_new_tokens=9),
             "all of them": dict(repetition_penalty=1.25, frequency_penalty=0.25, presence_penalty=-0.5, min_new_tokens=6)}
ORDERS = {"no overlap": (False, True), "overlap": (True, False), "overlap, the first token at once": (True, True)}


@pytest.fixture(autouse=True)
def _args(monkeypatch):
    monkeypatch.setattr(sbi, "get_server_args", lambda: SimpleNamespace(enable_deterministic_inference=False, enable_custom_logit_processor=False))


class Req:
    def __init__(self, slot, **params):
        self.rid, self.slot = f"r{slot}", slot
        self.sampling_params = SamplingParams(**params)
        self.tokenizer = SimpleNamespace(additional_stop_token_ids=None, eos_token_id=EOS)
        self.origin_input_ids, self.output_ids = [8, 10, 8], []
        self.finished_reason = self.custom_logit_processor = self.grammar = None
        self.return_logprob, self.retraction_count = False, 0

    def finished(self):
        return False


def built(*reqs, mode=ForwardMode.EXTEND, drafts=False, overlap=False):
    """A batch as its prompt's pass is built, with the sampling state it makes itself."""
    b = sb.ScheduleBatch(reqs=list(reqs), model_config=SimpleNamespace(is_encoder_decoder=False), device="cpu")
    b.forward_mode, b.enable_overlap = mode, overlap
    if drafts:
        b.spec_algorithm = SimpleNamespace(is_none=lambda: False)
    b.req_pool_indices = torch.tensor([r.slot for r in reqs]); b.req_pool_indices_cpu = b.req_pool_indices.clone()
    b.seq_lens = torch.tensor([5 for _ in reqs]); b.orig_seq_lens = b.seq_lens.to(torch.int32); b.seq_lens_cpu = b.seq_lens.clone()
    b.sampling_info = sbi.SamplingBatchInfo.from_schedule_batch(b, VOCAB)
    return b


def met(b, row):
    """What a row of logits meets: (added, multiplied)."""
    o, add = b.sampling_info.penalizer_orchestrator, torch.zeros((len(b.reqs), VOCAB))
    if not o.is_required:
        return add[row].tolist(), None
    o.accumulate_additive_penalties(add)
    scale = o.accumulate_scaling_penalties()
    return add[row].tolist(), None if scale is None else scale[row].tolist()


class Loop:
    """One answer of ``len(TEXT)`` tokens. ``retract``: known tokens at which it is retracted, a pause each; ``lost`` = the step that is under way then is given up, as the scheduler does it (else it is waited for).
    ``beside``: another request that decodes all the while, with penalties of its own. ``pieces``: passes the prompt is read in again. -> ``seen``: per token what its logits met."""

    def __init__(self, params, order, retract=(), lost=True, beside=None, pieces=1):
        (self.overlap, self.first), self.lost, self.pieces = ORDERS[order], lost, pieces
        self.r, self.seen, self.known_by_then = Req(1, **params), {}, []
        self.other = None if beside is None else Req(0, **beside)
        self.running = None if self.other is None else built(self.other)
        if self.other is not None:
            self.other.output_ids = [4]
        self.n, self.pending, retract = 0, None, list(retract)
        self._prompt()
        while self.n < len(TEXT):
            if retract and len(self.r.output_ids) >= retract[0]:
                retract.pop(0)
                self._pause()
            else:
                self._step()

    @property
    def row(self):
        return 0 if self.other is None else 1

    def _named(self, b, row):
        self.seen.setdefault(self.n, []).append(met(b, row))
        self.n += 1
        return TEXT[self.n - 1]

    def _prompt(self):
        for _ in range(self.pieces):
            b = built(self.r)
        token = self._named(b, 0)
        if self.first:
            self.r.output_ids.append(token)
        else:
            self.pending = token
        if self.running is None:
            self.running = b
        else:
            self.running.merge_batch(b)

    def _step(self):
        if self.running.sampling_info.penalizer_orchestrator.is_required:
            self.known_by_then.append((self.r.output_ids or self.r.origin_input_ids)[-1])
            self.running.cumulate_penalty_output_tokens()
        token = self._named(self.running, self.row)
        if self.pending is not None:
            self.r.output_ids.append(self.pending)
            self.pending = None
        if self.overlap:
            self.pending = token
        else:
            self.r.output_ids.append(token)
        if self.other is not None:
            self.other.output_ids.append(TEXT[-self.n])

    def _pause(self):
        if self.pending is not None:
            if self.lost:
                self.n -= 1
            else:
                self.r.output_ids.append(self.pending)
            self.pending = None
        self.r.retraction_count += 1
        if self.other is None:
            self.running = None
        else:
            self.running.filter_batch(keep_indices=[0])
        self._prompt()


@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("what", list(PENALTIES))
@pytest.mark.parametrize("pause", [dict(retract=(5,)), dict(retract=(5,), lost=False), dict(retract=(3, 8, 9), pieces=3), dict(retract=(6,), beside=dict(frequency_penalty=0.125, min_new_tokens=30)),
                                   dict(retract=(4, 7), beside={})], ids=["once", "waited for", "again and again, in pieces", "beside one with penalties", "beside one without"])
def test_every_token_meets_what_it_meets_without_the_pause(what, order, pause):
    want = Loop(PENALTIES[what], order, **{k: v for k, v in pause.items() if k == "beside"}).seen
    got = Loop(PENALTIES[what], order, **pause).seen
    for n in range(len(TEXT)):
        for x in got[n]:                                       # (a token that was given up with the retraction has been drawn twice)
            assert x == want[n][0], f"token {n}"


@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("what", list(PENALTIES))
def test_nothing_said_yet(what, order):
    """Retracted before any of its tokens is known: it begins anew, with what a request that begins has."""
    fresh, r = built(Req(1, **PENALTIES[what])), Req(1, **PENALTIES[what])
    built(r)
    r.retraction_count = 1
    assert met(built(r), 0) == met(fresh, 0)
    want, got = Loop(PENALTIES[what], order).seen, Loop(PENALTIES[what], order, retract=(0,)).seen
    if ORDERS[order][1]:
        return                                                 # (here its first token is known at once: the case of the test above)
    assert all(x == want[n][0] for n in got for x in got[n])


@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("beside", [None, dict(presence_penalty=0.5)])
def test_without_a_pause_every_step_counts_the_token_it_always_has(monkeypatch, order, beside):
    """The last one known, in the very first step with overlap the prompt's last; also of the request beside it, and of one without a penalty."""
    counted, real = [], sbi.penaltylib.BatchedPenalizerOrchestrator.cumulate_output_tokens
    monkeypatch.setattr(sbi.penaltylib.BatchedPenalizerOrchestrator, "cumulate_output_tokens", lambda self, output_ids: (counted.append(output_ids.tolist()), real(self, output_ids))[1])
    x = Loop(PENALTIES["all of them"], order, beside=beside)
    assert [c[-1] for c in counted] == x.known_by_then and len(counted) == len(TEXT) - 1
    if beside is not None:
        assert [c[0] for c in counted] == x.other.output_ids[: len(counted)]
    first = {"no overlap": [5, 5, 7], "overlap": [8, 5, 5], "overlap, the first token at once": [5, 5, 5]}[order]
    assert x.known_by_then[:3] == first


ROUNDS = (1, 3, 1, 4, 2, 3)                                      # tokens that stand, a round each: the prompt's own one, then with drafts


def places_counted(b, row=0):
    """What the frequency penalty has counted, by the token."""
    return {t: round(-v / 0.5) for t, v in enumerate(met(b, row)[0]) if v and t != EOS}


def counts(tokens):
    return {t: tokens.count(t) for t in set(tokens)}


@pytest.mark.parametrize("after", [1, 2, 3, 4, 5])
def test_with_drafts_the_last_token_of_every_round(after):
    """Several tokens a round, and the penalizers hear of the last one alone, in front of the next round. The prompt pass behind a pause names a token where that round would have: it has the last one, too, and so has all that follows."""
    ends = [sum(ROUNDS[: i + 1]) - 1 for i in range(len(ROUNDS))]

    def played():
        r = Req(1, frequency_penalty=0.5, min_new_tokens=20)
        b = built(r, drafts=True)
        r.output_ids = TEXT[:1]
        for i in range(1, after):
            b.cumulate_penalty_output_tokens()
            r.output_ids = TEXT[: ends[i] + 1]
        return r, b

    _r, b = played()
    b.cumulate_penalty_output_tokens()                           # (round ``after`` is about to begin)
    r, _b = played()
    r.retraction_count = 1
    again = built(r, drafts=True)
    assert met(again, 0) == met(b, 0) and places_counted(again) == counts([TEXT[e] for e in ends[:after]])
    r.output_ids.append(TEXT[len(r.output_ids)])
    for _ in range(2):
        again.cumulate_penalty_output_tokens()
        r.output_ids += TEXT[len(r.output_ids): len(r.output_ids) + 2]
    n = ends[after - 1] + 1
    assert places_counted(again) == counts([TEXT[e] for e in ends[:after]] + [TEXT[n], TEXT[n + 2]])


@pytest.mark.parametrize("known", [True, False])
def test_with_drafts_and_overlap_no_token_is_lost_and_none_counted_twice(known):
    """A step is prepared one round behind: the last token in front of the pause is counted by the first step behind the prompt pass, whether that pass's own token is known by then or not."""
    r = Req(1, frequency_penalty=0.5)
    b = built(r, drafts=True, overlap=True)
    r.output_ids = TEXT[:1]
    b.cumulate_penalty_output_tokens()
    r.output_ids = TEXT[:4]
    b.cumulate_penalty_output_tokens()
    r.output_ids = TEXT[:5]                                      # (known, and no step has been prepared since)
    r.retraction_count = 1
    again = built(r, drafts=True, overlap=True)
    assert places_counted(again) == counts([TEXT[0], TEXT[3]])
    if known:
        r.output_ids = TEXT[:6]
    again.cumulate_penalty_output_tokens()
    assert places_counted(again) == counts([TEXT[0], TEXT[3], TEXT[4]])
    r.output_ids = TEXT[:6]
    again.cumulate_penalty_output_tokens()
    assert places_counted(again) == counts([TEXT[0], TEXT[3], TEXT[4], TEXT[5]])


def test_a_batch_that_is_built_for_its_next_step_counts_nothing_ahead():
    """A decode whose rows come back, a prompt read on another server: the step behind counts the last token itself."""
    r = Req(1, **PENALTIES["all of them"])
    r.output_ids = TEXT[:1]
    for mode in (ForwardMode.PREBUILT, ForwardMode.DECODE):
        assert met(built(r, mode=mode), 0) == met(built(Req(1, **PENALTIES["all of them"])), 0)
    b = built(r, mode=ForwardMode.PREBUILT)
    for t in TEXT[1:6]:
        b.cumulate_penalty_output_tokens()
        r.output_ids.append(t)
    r.retraction_count = 1
    back = built(r, mode=ForwardMode.PREBUILT)
    assert met(back, 0) == met(b, 0)
    back.cumulate_penalty_output_tokens()
    b.cumulate_penalty_output_tokens()
    assert met(back, 0) == met(b, 0)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("said", [1, 4, 11])
def test_where_the_card_counts_the_prompt_pass_behind_a_pause_has_every_token(monkeypatch, said, overlap):
    """The rounds count on the card, all the tokens they take (speculative/formhp_penalties), and what is counted here serves that one pass: the answer may end when it has so many TOKENS as were asked for. Nothing of it for the
    request beside it that begins, nor for one without a penalty."""
    from flliper.srt.speculative import formhp_penalties as card

    monkeypatch.setattr(card, "active", lambda: object())
    for least in (said, said + 1):
        r, begins, plain = Req(1, frequency_penalty=0.5, min_new_tokens=least), Req(0, frequency_penalty=0.5), Req(2)
        r.output_ids, r.retraction_count = TEXT[:said], 1
        plain.output_ids, plain.retraction_count = TEXT[:said], 1
        b = built(begins, r, plain, drafts=True, overlap=overlap)
        assert places_counted(b, 1) == counts(TEXT[:said]) and (met(b, 1)[0][EOS] == 0) == (least == said)
        assert not any(met(b, 0)[0]) and not any(met(b, 2)[0])
