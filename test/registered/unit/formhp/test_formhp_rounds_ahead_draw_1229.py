# SPDX-License-Identifier: Apache-2.0
"""formhp_rounds_ahead.Decode.draw is called right behind a round's launch, on the round's stream: whatever waits for that stream there waits for the whole round, and the drafter's launch stands behind it. So the numbers of the requests
are put together by the card itself, and every row is still drawn with the numbers of its own request."""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import pytest
import torch

from flliper.srt import formhp_rounds_ahead as RA
from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.sampling.sampling_batch_info import SamplingBatchInfo


def _decode(n):
    i = SamplingBatchInfo(temperatures=torch.arange(1.0, n + 1)[:, None], top_ps=torch.linspace(0.5, 1, n), top_ks=torch.arange(n) + 3, min_ps=torch.arange(n) / 100, is_all_greedy=False, is_any_greedy=False, need_top_p_sampling=True,
                          need_top_k_sampling=True, need_min_p_sampling=True, vocab_size=7, device="cpu")
    d, seen = object.__new__(RA.Decode), []
    d.info, d.infos, d.whose = i, {}, None
    d.runner = types.SimpleNamespace(model=types.SimpleNamespace(), sampler=lambda out, info, *_a: (seen.append(info), out.next_token_logits.argmax(-1))[1])
    return d, seen


def test_every_row_is_drawn_with_its_own_request_s_numbers():
    d, seen = _decode(4)
    for whose in ((0, 1, 2, 3), (0, 0, 0, 1, 2, 2, 3), (3,), (0, 0, 0, 1, 2, 2, 3)):
        d.whose = whose
        d.draw(torch.rand(len(whose), 7))
        for k in ("temperatures", "top_ps", "top_ks", "min_ps"):
            assert torch.equal(getattr(seen[-1], k), getattr(d.info, k)[list(whose)]), k
    assert seen[1] is seen[3] and len(d.infos) == 3
    d.whose = None                                                                  # (one request: all rows are his)
    d.draw(torch.rand(5, 7))
    assert torch.equal(seen[-1].temperatures, d.info.temperatures[[0] * 5])


def test_a_model_that_takes_its_rows_itself_is_asked_first():
    """Its drafts may have been drawn, and the sampler knows nothing of that. It gets every row's own numbers; where it says nothing, or all take the likeliest token, the sampler draws."""
    d, seen = _decode(3)
    took, says = [], torch.tensor([4, 5, 6])
    d.runner.model.take_rows = lambda rows, info: took.append((rows, info)) or says
    d.whose, rows = (0, 2, 2), torch.rand(3, 7)
    assert d.draw(rows) is says and not seen and took[0][0] is rows and took[0][1].temperatures.shape[0] == 3 and took[0][1] is d.infos[d.whose]
    says = None
    assert torch.equal(d.draw(rows), rows.argmax(-1)) and len(took) == 2 and len(seen) == 1
    d.info.is_all_greedy = True
    d.draw(rows)
    assert len(took) == 2 and len(seen) == 2


def test_nothing_comes_from_the_host(monkeypatch):
    """No tensor is made of the host's numbers: whether such a copy waits for the stream is up to the driver, and ``torch.tensor(.., device=)`` always does."""
    d, seen = _decode(4)

    def none(*_a, **_kw):
        raise AssertionError("a copy out of the host's memory behind a round's launch")

    monkeypatch.setattr(RA, "torch", types.SimpleNamespace(**{**vars(torch), **dict.fromkeys(("tensor", "as_tensor", "from_numpy"), none)}))
    for whose in ((0, 1, 2, 3), (0, 1, 1, 2, 3), (0, 1, 2, 3)):
        d.whose = whose
        d.draw(torch.rand(len(whose), 7))
    assert len(seen) == 3
    got = d.filters(4)
    assert torch.equal(got[0], d.info.temperatures.reshape(-1)) and torch.equal(got[1], d.info.top_ks) and got[4] is True


def test_what_the_card_reads_later_is_not_given_out_before(monkeypatch):
    """Nobody waits, so the card reads the scheduler's tensors behind the round that is under way. Every one that is read, by the draw or by the meter's filters, is marked for the stream that reads it."""
    d, _seen = _decode(4)
    marked, i = [], d.info
    monkeypatch.setattr(RA, "_still_read", lambda t: marked.append(t.untyped_storage().data_ptr()))
    whose = {t.untyped_storage().data_ptr() for t in (i.temperatures, i.top_ps, i.top_ks, i.min_ps)}
    assert len(whose) == 4
    for w in ((0, 1, 2, 3), (0, 2, 2, 3), (3,)):
        d.whose = w
        marked.clear()
        d.draw(torch.rand(len(w), 7))
        assert set(marked) == whose and len(marked) == 4
        marked.clear()
        d.filters(len(w))
        assert set(marked) == whose and len(marked) == 4
    marked.clear()
    d.draw(torch.rand(1, 7))                                                        # (its numbers are there already, made on the round's own stream)
    assert not marked


@pytest.mark.parametrize("card", [True, False])
def test_the_mark_is_for_the_stream_that_reads(monkeypatch, card):
    marks = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: ("the round's", device))
    RA._still_read(types.SimpleNamespace(is_cuda=card, device="cuda:0", record_stream=marks.append))
    assert marks == ([("the round's", "cuda:0")] if card else [])


@pytest.mark.parametrize("of", [RA.Decode.draw, RA.Decode.filters, RA.Decode.rows, RA.Decode.launch, A.Ahead._launch, A.Ahead._go, A.Ahead._looked, A.Ahead._send])
def test_no_such_call_on_a_round_s_way(of):
    calls = [n for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(of)))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not [n.lineno for n in calls if n.func.attr in ("tensor", "as_tensor") and any(k.arg == "device" for k in n.keywords)]
    assert of not in (RA.Decode.draw, RA.Decode.filters) or not [n.lineno for n in calls if n.func.attr in ("tensor", "as_tensor", "to")]
    assert not [n.lineno for n in calls if n.func.attr in ("item", "cpu")]


def test_it_does_not_grow_without_end(monkeypatch):
    d, _seen = _decode(4)
    monkeypatch.setattr(RA.Decode, "WAYS", 5)
    for n in range(1, 40):
        d.whose = tuple(k % 4 for k in range(n))
        d.draw(torch.rand(n, 7))
        assert len(d.infos) <= 5
