# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 with several places: rounds the scheduler launches for one conversation and samples itself -- a grammar, log probabilities, a penalty (formhp_rounds_ahead.not_plain) -- while the place another prompt was read
into last is somebody else's. Their tokens belong into the book of the conversation they are of (models/deepseek_v41_keep): there they decide what its next question finds, and the other one's says what its rows are."""
import types

import pytest
import torch
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, text_of  # noqa: F401
from test_deepseek_v41_keep_1227 import toy  # noqa: F401
from test_deepseek_v41_places_1228 import many  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_tables_1228 import world  # noqa: F401

from flliper.srt import formhp_rounds_ahead as RA

WHY = {"grammar": "grammar", "log probabilities": "log probabilities or hidden states asked for", "penalty": "penalty"}


def asked(r, why):
    """What the runner hands the model for one more token of ``r``."""
    info = types.SimpleNamespace(grammars=[object()] if why == "grammar" else None, vocab_mask=None, has_custom_logit_processor=False, logit_bias=None, sampling_seed=None, acc_additive_penalties=None,
                                 acc_scaling_penalties=None, penalizer_orchestrator=types.SimpleNamespace(is_required=why == "penalty"))
    return types.SimpleNamespace(req_pool_indices=torch.tensor([int(r.req_pool_idx)]), positions=torch.tensor([len(r.origin_input_ids) + len(r.output_ids) - 1]), input_ids=torch.tensor([r.output_ids[-1]]), reqs=[r],
                                 sampling_info=info, return_logprob=why == "log probabilities")


def sampled(x, r, why):
    """A step of the scheduler's own for ``r`` alone."""
    s, fb = x.s, asked(r, why)
    assert RA.not_plain(fb) == WHY[why]                                        # (so its rounds are not launched ahead)
    rows = s.decode_answer(fb)
    if rows is None:
        s.before_decode_replay(fb)
        rows = s._round_step(s.decode_graph_rung_for(fb), None)
        s.drafter.read(s.round_tapped, s.round_pos, s.round_talk)              # (what runs behind the round on the card: after_decode_replay)
        x.card.passed.clear()
    token, at = int(rows.next_token_logits[0].argmax()), int(fb.positions[0])
    x.judges[r.talk].says(token)
    x.said[r.talk].append(token)
    x._slots(r, at, at + 1)
    r.output_ids.append(token)
    r.kv_committed_len = at + 1
    if len(r.output_ids) >= r.sampling_params.max_new_tokens:
        x._over(r)


@pytest.mark.parametrize("why", list(WHY))
def test_the_tokens_go_into_their_own_conversation_s_book(many, why):  # noqa: F811
    x = many()
    a, b = x.asks(text_of(60, 1), 30), x.asks(text_of(90, 2), 4)
    x.until(lambda: len(b.output_ids) >= 4)                                    # (b's prompt was the last one read; its answer is over)
    x.ahead.land()
    mine, his = x.keeper.seats[a.talk], x.keeper.seats[b.talk]
    assert a.talk != b.talk and x.keeper.now is his and x.sched.running_batch.reqs == [a]
    book, n = his.ids.copy(), his.n
    while a in x.sched.running_batch.reqs:
        sampled(x, a, why)
        assert his.n == n and (his.ids == book).all(), "tokens of another conversation in its book"
        whole = list(a.origin_input_ids) + list(a.output_ids)
        assert mine.ids[: mine.n].tolist() == whole[: mine.n] and mine.n >= len(whole) - 7, (mine.n, len(whole))          # (all but the round under way: a token and five drafts at the most)
    for _ in range(4):
        x.turn()
    for r in (a, b):                                                           # both go on at the end of their answers
        text = list(r.origin_input_ids) + list(r.output_ids)
        again = x.asks(text + text_of(4, 9), 5)
        x.answers()
        assert again.cached >= len(text) - 3, (again.cached, len(text))
