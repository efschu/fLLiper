# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's drafter picks each draft out of a short list, one token of every 32 (models/deepseek_v41_dspark.Drafter._chain): the same draft as out of the whole vocabulary wherever its group has no token the head alone likes
better, the best there is otherwise; the same for several conversations at once; and with whole rows asked for, those, and what the list would have cost."""
import types

import pytest
import torch

from flliper.srt.models import deepseek_v41_dspark as DS
from flliper.srt.models import deepseek_v41_meter as DM
from flliper.srt.models import deepseek_v41_server as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

BLOCK, RANK, C = 5, 16, 40
VOCAB = DS.GROUP * C


def drafter(seed, vocab=VOCAB, short=True, strong=1.0):
    g, me = torch.Generator().manual_seed(seed), object.__new__(DS.Drafter)
    w = {"markov_w1.weight": torch.randn((vocab, RANK), generator=g).to(torch.bfloat16), "markov_w2.weight": (strong * torch.randn((vocab, RANK), generator=g)).to(torch.bfloat16)}
    me.stages, me.short, me.keep = 3, short, None
    me.raw = lambda name: w[name.removeprefix("mtp.2.markov_head.")]
    return me, w


def by_hand(w, logits, token):
    """The definition, one conversation: -> (the drafts out of the whole vocabulary, those out of the list, given the same tokens in front of each)"""
    whole, listed, t = [], [], int(token)
    for i in range(BLOCK):
        row = logits[i] + (w["markov_w1.weight"][t][None] @ w["markov_w2.weight"].T).float()[0]
        stand_for = [max(range(c, len(row), len(row) // DS.GROUP), key=lambda j: float(logits[i, j])) for c in range(len(row) // DS.GROUP)]
        whole.append(int(row.argmax())), listed.append(max(stand_for, key=lambda j: float(row[j])))
        t = yield whole[-1], listed[-1]


def follow(w, logits, token, which):
    """The chain by hand, going on from its own drafts: ``which`` = 0 the whole vocabulary, 1 the list."""
    out, it = [], by_hand(w, logits, token)
    got = next(it)
    while True:
        out.append(got[which])
        try:
            got = it.send(got[which])
        except StopIteration:
            return out


@pytest.mark.parametrize("seed,spread", [(0, 8.0), (1, 3.0), (2, 1.0), (3, 0.2)])
def test_the_best_of_every_group(seed, spread):
    """Rows of a head that is sure of itself, less so, and hardly at all beside what the token before adds."""
    me, w = drafter(seed)
    g = torch.Generator().manual_seed(100 + seed)
    for _ in range(6):
        logits, token = spread * torch.randn((1, BLOCK, VOCAB), generator=g), torch.randint(0, VOCAB, (1,), generator=g)
        ids, near = me._chain(logits, token, 0)
        assert ids[0].tolist() == follow(w, logits[0], token, 1)
        assert torch.equal(near[0], w["markov_w1.weight"][[int(token), *ids[0, :-1].tolist()]])
        me.short = False
        assert me._chain(logits, token, 0)[0][0].tolist() == follow(w, logits[0], token, 0)
        me.short = True


def test_the_frequent_tokens_never_stand_in_each_others_way():
    """The first C numbers are the most frequent tokens. Whichever of them wins, it is the list's draft too, however many of the others the head likes better."""
    me, w = drafter(7)
    g = torch.Generator().manual_seed(8)
    for _ in range(20):
        logits = torch.randn((1, BLOCK, VOCAB), generator=g) - 50.0
        logits[..., :C] += 50.0
        token = torch.randint(0, C, (1,), generator=g)
        ids = me._chain(logits, token, 0)[0]
        assert ids[0].tolist() == follow(w, logits[0], token, 0) and int(ids.max()) < C


@pytest.mark.parametrize("short", [True, False])
def test_several_conversations_are_each_alone(short):
    me, w = drafter(11, short=short)
    g = torch.Generator().manual_seed(12)
    logits, token = 2.0 * torch.randn((3, BLOCK, VOCAB), generator=g), torch.randint(0, VOCAB, (3,), generator=g)
    ids, near = me._chain(logits, token, torch.arange(3))
    assert ids.shape == (3, BLOCK) and near.shape == (3, BLOCK, RANK)
    for k in range(3):
        one, its = me._chain(logits[k: k + 1], token[k: k + 1], 0)
        assert torch.equal(one[0], ids[k]) and torch.equal(its[0], near[k])


def test_who_asks_for_whole_rows_gets_them():
    """The drafts come out of the whole rows then; beside each row stands what the list has, given the same tokens in front of it, or None where there is no list."""
    me, w = drafter(21, strong=2.0)
    g, kept, other = torch.Generator().manual_seed(22), [], 0
    me.keep = lambda *a: kept.append(a)
    for turn in range(30):
        kept.clear()
        me.short = turn % 5 != 4
        logits, token = 0.7 * torch.randn((1, BLOCK, VOCAB), generator=g), torch.randint(0, VOCAB, (1,), generator=g)
        ids = me._chain(logits, token, 5)[0][0].tolist()
        assert ids == follow(w, logits[0], token, 0) and [(i, talk) for i, _row, talk, _pick in kept] == [(i, 5) for i in range(BLOCK)]
        assert all(row.shape == (1, VOCAB) and int(row.argmax()) == x for (_i, row, _t, _p), x in zip(kept, ids))
        it = by_hand(w, logits[0], token)
        got = next(it)
        for i in range(BLOCK):
            assert kept[i][3] is None if not me.short else int(kept[i][3]) == got[1]
            other += got[0] != got[1]
            got = it.send(got[0]) if i + 1 < BLOCK else got
    assert other > 5                                             # (rows made to disagree now and then)


def test_what_the_list_would_have_cost():
    """Counted by hand: of the drafts that stood those from the first other token on, and where that other token was the one the round drew. A round of temperature 0 (top-k 1) says nothing."""
    me, w = drafter(23, strong=2.0)
    g, meter = torch.Generator().manual_seed(24), DM.Meter(2, BLOCK, VOCAB, "cpu")
    me.keep, by, whole = meter.keep, [0.0] * 4, (torch.ones(BLOCK + 1), torch.full((BLOCK + 1,), -1), torch.ones(BLOCK + 1), torch.zeros(BLOCK + 1), False)
    for turn in range(60):
        talk = turn % 2
        logits, token = 0.7 * torch.randn((1, BLOCK, VOCAB), generator=g), torch.randint(0, VOCAB, (1,), generator=g)
        ids = me._chain(logits, token, torch.tensor([talk]) if turn % 3 else talk)[0][0].tolist()
        picks = meter.picks[talk * BLOCK: (talk + 1) * BLOCK].tolist()
        drawn = [x if u < 0.75 else p if u < 0.9 else 7 for x, p, u in zip(ids, picks, torch.rand(BLOCK, generator=g).tolist())] + [0]
        cold = turn % 7 == 6
        filters = whole if not cold else (whole[0], torch.ones(BLOCK + 1, dtype=torch.int64), *whole[2:])
        meter.look(torch.randn((BLOCK + 1, VOCAB), generator=g), torch.tensor(drawn), [(talk, 0, [int(token), *ids], [0.5] * BLOCK)], filters)
        if cold:
            continue
        by[0] += 1
        alike = True
        for x, p, d in zip(ids, picks, drawn):
            by[3] += alike and p != x and d == p
            alike = alike and p == x
            if d != x:
                break
            by[1], by[2] = by[1] + 1, by[2] + (not alike)
    assert meter.listed.tolist() == by and by[2] > 3 and by[3] > 0, by
    line = meter.said()
    assert f"out of the short list {by[2] / by[0]:.4f} of the {by[1] / by[0]:.3f} drafts that stood a round would not have, and {by[3] / by[0]:.4f} times a round" in line and not meter.listed.any()
    plain = DM.Meter(1, BLOCK, VOCAB, "cpu")
    for i in range(BLOCK):
        plain.keep(i, torch.zeros((1, VOCAB)), 0)
    plain.look(torch.randn((2, VOCAB)), torch.tensor([5, 0]), [(0, 0, [1, 5], [0.5])], tuple(t[:2] if torch.is_tensor(t) else t for t in whole))
    assert "short list" not in plain.said()                      # (a drafter without one)


def test_switched_off_and_a_vocabulary_that_has_no_groups(monkeypatch):
    monkeypatch.delenv(DS.ENV_SHORT, raising=False)
    assert not DS.short_list()                                   # (it lost drafts: a start asks for it)
    for word, on in (("0", False), ("off", False), ("False", False), ("1", True), ("both", True)):
        monkeypatch.setenv(DS.ENV_SHORT, word)
        assert DS.short_list() == on
    me, w = drafter(31, vocab=VOCAB + 3)
    logits, token = torch.randn((1, BLOCK, VOCAB + 3), generator=torch.Generator().manual_seed(1)), torch.tensor([5])
    assert me._chain(logits, token, 0)[0][0].tolist() == follow(w, logits[0], token, 0)


def test_either_way_in_one_start(monkeypatch):
    """A start that was given "both" drafts by the switch file from round to round; any other start as it was recorded, whatever the file says."""
    of = S.DeepseekV41ForCausalLM._drafting
    both, one = types.SimpleNamespace(_draft_graphs={0: ["short"]}, _draft_whole={0: ["whole"]}, _draft_keeping=None, _draft_twos=None), types.SimpleNamespace(_draft_graphs={0: ["as recorded"]}, _draft_whole=None, _draft_keeping=None, _draft_twos=None)
    monkeypatch.setenv(DS.ENV_SHORT, "both")
    assert DS.both_ways() and DS.short_list() and of(both) == {0: ["short"]}
    for word, got in (("0", "whole"), ("1", "short"), ("0", "whole")):
        monkeypatch.setenv(DS.ENV_SHORT, word)
        assert not DS.both_ways() and of(both) == {0: [got]} and of(one) == {0: ["as recorded"]}
    monkeypatch.delenv(DS.ENV_SHORT)
    assert not DS.both_ways() and of(both) == {0: ["whole"]}


def test_the_checkpoint_s_vocabulary_has_groups():
    assert DM.VOCAB % DS.GROUP == 0 and DM.VOCAB // DS.GROUP == 4040


@pytest.mark.skipif(not torch.cuda.is_available(), reason="times on a card")
def test_it_is_quicker_on_a_card():
    me, w = drafter(41, vocab=DM.VOCAB)
    big = {k: v.cuda() for k, v in w.items()}
    me.raw = lambda name: big[name.removeprefix("mtp.2.markov_head.")]
    logits, token, took = torch.randn((1, BLOCK, DM.VOCAB), device="cuda"), torch.tensor([5], device="cuda"), {}
    for me.short in (True, False):
        g = torch.cuda.CUDAGraph()
        me._chain(logits, token, 0)
        with torch.cuda.graph(g):
            me._chain(logits, token, 0)
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(50):
            g.replay()
        b.record(), b.synchronize()
        took[me.short] = a.elapsed_time(b) / 50
    print(types.SimpleNamespace(**{"short_ms": round(took[True], 3), "whole_ms": round(took[False], 3)}))
    assert took[True] < 0.6 * took[False]
