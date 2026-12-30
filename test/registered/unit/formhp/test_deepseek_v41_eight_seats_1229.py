# SPDX-License-Identifier: Apache-2.0
"""Up to eight conversations of DeepSeek-V4.1 at once (models/deepseek_v41_tables.PLACES), in the worlds the tests with four have: one, four, five and eight of them, who come and go, a prompt that seven answers ride beside, a ninth who
waits, and what a single one pays for the other seven places: nothing."""
import contextlib
import random
import types

import pytest
import torch
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: F401
from test_deepseek_v41_keep_1227 import toy as keeps_toy  # noqa: F401
from test_deepseek_v41_places_1228 import Many, room_for
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_tables_1228 import world  # noqa: F401
import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_drawn_rounds_1229 as DR
import test_deepseek_v41_ride_1229 as RI
import test_deepseek_v41_seats_1228 as SE
import test_deepseek_v41_together_1228 as TO

from flliper.srt import formhp_kv_index_vmm as KI
from flliper.srt.models import deepseek_v41_dspark as DS
from flliper.srt.models import deepseek_v41_keep as KEEP
from flliper.srt.models import deepseek_v41_markov as M
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models import deepseek_v41_tables as TB
from flliper.srt.models import deepseek_v41_widths as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

EIGHT = 8


@pytest.fixture
def eight(monkeypatch):
    for m in (TO, RI, SE, DR):
        monkeypatch.setattr(m, "TALKS", EIGHT)


@pytest.fixture
def many(keeps_toy, monkeypatch, world):  # noqa: F811
    """That of places_1228, in the model it has there."""
    if AH.DEV != "cpu":
        pytest.skip("the card is played on the CPU")
    return lambda **kw: Many(keeps_toy, monkeypatch, world, **kw)


def test_there_are_eight_places_and_rows_for_all_of_them():
    assert TB.PLACES == EIGHT
    assert S.ROUND_ROWS >= 3 * EIGHT and S.rows_now(S.ROUND_ROWS) >= EIGHT                          # (everybody has the token that is known and two drafts)
    assert max(S.round_widths(EIGHT)) == max(S.round_widths(4)) and S.round_widths(EIGHT) == S.round_widths(4), "the partner cards record nothing more"
    assert max(n for n in S.round_widths(EIGHT) if n <= S.ROUND_ROWS) <= 64


def test_the_drafter_has_four_a_launch(monkeypatch):
    """No kernel and no pool of its own for five to eight; four recordings more, and those are booked."""
    assert DS.LAUNCH == 4 <= M.MOST
    assert [DS.launches(p, DS.LAUNCH) for p in (1, 4, 5, 8)] == [[(0, 1)], [(0, 4)], [(0, 4), (4, 1)], [(0, 4), (4, 4)]]
    assert [DS.twos_mib(p) for p in (1, 2, 4, 5, EIGHT)] == [0, 0, 20, 20 + DS.RECORDING_MIB, 20 + 4 * DS.RECORDING_MIB]
    monkeypatch.setenv(DS.ENV_AT_ONCE, "0")                      # (two a launch: as many recordings more, and no pool of four)
    assert [DS.twos_mib(p) for p in (4, EIGHT)] == [0, 4 * DS.RECORDING_MIB] and len({at for p in range(5, 9) for at in DS.launches(p, 2)} - {at for p in range(1, 5) for at in DS.launches(p, 2)}) == 4


def test_the_start_says_what_the_recordings_took_and_what_the_look_left(monkeypatch, caplog):
    """RED before: 222 MiB were held against the 44 that are booked for the recordings, and 174 of them were torch's cache, which has a post of its own."""
    MIB, at = 2 ** 20, {"free": 9000, "torch": 9000}

    def looks():
        at["free"], at["torch"] = at["free"] - 174, at["torch"] + 174
        return "", "seen"

    @contextlib.contextmanager
    def taking(g, pool=None):
        if not made:
            at["free"], at["torch"] = at["free"] - 48, at["torch"] + 46
        made.append(g)
        yield

    made, card = [], torch.device("cuda", 0)
    me = types.SimpleNamespace(drafter=types.SimpleNamespace(short=False), fixed=types.SimpleNamespace(talks=EIGHT), home=card, rounds_ahead=None, _drafts_apart=looks, _draft=lambda: None, _draft_for=lambda *a: None,
                               draft_picks=None, _recordings_took=S.DeepseekV41ForCausalLM._recordings_took)
    monkeypatch.setattr(S, "GUESS", False), monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: types.SimpleNamespace(pool=lambda: "pool")), monkeypatch.setattr(torch.cuda, "graph", taking)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None), monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (at["free"] * MIB, 32000 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: at["torch"] * MIB)
    with caplog.at_level("INFO"):
        S.DeepseekV41ForCausalLM.decode_graphs_captured(me)
    line = next(r.getMessage() for r in caplog.records if "its round is recorded" in r.getMessage())
    assert "took 46 MiB of the card in torch's hands and 2 of the driver's" in line and f"{DS.twos_mib(EIGHT)} beyond them" in line and "left 174 in torch's cache" in line, line
    assert 26 + DS.twos_mib(EIGHT) >= 46 + 2 and len(made) == 11


def test_what_four_more_places_take_of_the_card(monkeypatch):
    """The sums the drafts are drawn from: 10 MiB, an expert and a half. Whatever else a conversation has it has while somebody talks."""
    t = {"dspark_block_size": 5, "vocab_size": 129280, "hidden_size": 5120, "num_key_value_heads": 1}
    monkeypatch.setattr(S, "_row_bytes", lambda _t: 5120 * 4 * 6)
    assert S.wider_rounds_mib(t, EIGHT) == S.wider_rounds_mib(t, 4)
    assert M.mib(EIGHT, 5, 129280) - M.mib(4, 5, 129280) == pytest.approx(9.86, abs=0.01)


#: so many conversations, in places that are not in order
WHO = {1: (6,), 2: (7, 1), 3: (4, 0, 6), 4: (7, 0, 5, 2), 5: (4, 7, 1, 6, 0), 6: (2, 7, 0, 5, 3, 1), 7: (6, 1, 3, 0, 7, 4, 2), 8: (3, 7, 0, 5, 2, 6, 1, 4)}


class Recorded:
    """Every round is one that there is a recording of. (Five and seven rows there is none of: what plays a round here would play them all the same.)"""

    rungs = ()

    def launch(self, rung, *a, **kw):
        assert rung in self.s.decode_graph_rungs(), (rung // S.RUNG, rung % S.RUNG)
        self.rungs = (*self.rungs, rung)
        return super().launch(rung, *a, **kw)

    def one_each(self, who):
        """A round the scheduler launches: one of them has a grammar, and every one gets a token."""
        s = self.s
        s._states = dict(self.states)
        at = [self.said[k][0] + len(self.said[k]) - 2 for k in who]
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor(who), positions=torch.tensor(at), input_ids=torch.tensor([self.said[k][-1] for k in who]))
        assert s.decode_answer(fb) is None
        s.before_decode_replay(fb)
        rung = s.decode_graph_rung_for(fb)
        assert rung in s.decode_graph_rungs() and rung % S.RUNG - S.APART == S.recorded(len(who))
        rows = s._round_step(rung, None).next_token_logits
        self.card.passed.clear()
        assert rows.shape[0] == len(who)
        for k, row in zip(who, rows):
            t = int(row.argmax())
            self.judges[k].says(t)
            self.said[k].append(t)


class Several(Recorded, TO.Several):
    pass


class Drawing(Recorded, DR.Drawing):
    """... at prices by which drafts ride. (Those a start begins with say 10 ms a row: no round has more rows than conversations, nothing is drawn, and a test of what is drawn has nothing to say.)"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        DR._paces(self.s, 1.0)

    def _behind(self, n, draw=None, parts=0):
        """The sampler is asked when the round goes out, as formhp_rounds_ahead.Decode.draw is: whoever leaves or comes until the card gets to it changes nothing of whose rows these are and at what temperature."""
        then = list(self.whose), list(self.who), dict(self.heats)

        def drawn(rows):
            now = self.whose, self.who, self.heats
            self.whose, self.who, self.heats = then
            try:
                return draw(rows)
            finally:
                self.whose, self.who, self.heats = now

        return super()._behind(n, drawn, parts)

    def drew(self):
        """Drafts rode, of whoever has a temperature; some were taken and some were not."""
        rode, taken = self.took
        return 0 < taken < rode


class Riding(Recorded, RI.Riding):
    pass


def test_there_is_a_recording_for_any_number():
    assert [S.recorded(p) for p in range(1, 9)] == [1, 2, 3, 4, 6, 6, 8, 8] and all(S.recorded(n) == n for n in S.ROUND_TOKENS)
    assert [S.each(p) for p in (1, 4, 5, 7, 8)] == [[1], [1] * 4, [1] * 4 + [2], [1] * 6 + [2], [1] * 8]


@pytest.mark.parametrize("P", range(1, 9))
def test_the_rows_of_a_round_are_those_of_a_recording(P):
    """Whatever the drafts are: drawn, the likeliest, some of either, or none at all. RED for five and seven where a round of as many rows as there are conversations had to be recorded."""
    g, seen = random.Random(P), set()
    for i in range(3000):
        cost = {n: g.choice((14.0, 20.0)) + g.choice((0.5, 1.4)) * n for n in S.ROUND_TOKENS if P <= n <= (16 if P == 1 else 24)}
        sures = [[g.random() ** 0.4 for _ in range(g.choice((0, 1, 5, 5)) if i % 3 else 0)] for _ in range(P)]
        says = [W.Said(s, d, [g.random() ** 0.4 for _ in range(d)]) for s in sures for d in (g.choice((0, len(s))),)]
        counts = W.grow(says, cost, [1.0 / g.uniform(0.05, 0.12) for _ in range(P)] if P > 1 else [1.0])
        assert not counts or len(counts) == P and sum(counts) in cost and all(1 <= n <= 1 + len(s) for n, s in zip(counts, sures))
        assert counts or P > 1
        seen.add(sum(counts))
    assert len(seen - {0}) >= 4 and (0 in seen or P not in (5, 7)), "(who has no draft to fill six or eight rows with: one after the other)"


@played
@pytest.mark.parametrize("hot", [False, True], ids=["likeliest", "sampled"])
@pytest.mark.parametrize("P", range(1, 9))
def test_every_answer_is_the_one_it_is_alone(toy, eight, P, hot):  # noqa: F811
    who = WHO[P]
    x = Several(toy, P, 0.9 if P % 2 else 0.75, hot, open_=who)
    for k in who:
        x.comes(k, text_of(9 + 11 * k, k))
    for i in range(12):
        x.decode(who, i == 0)
    assert x.ahead.dropped == 0 and x.room.untouched(*who) and all(len(x.said[k]) >= 14 for k in who)
    x.ahead.land()
    assert not x.card.todo and all(x.states[k].pos == x.said[k][0] + len(x.said[k]) - 2 for k in who)
    assert max(rung % S.RUNG % S.APART for rung in x.rungs) > P, "no draft rode"


@played
@pytest.mark.parametrize("mixed", [False, True], ids=["all with a temperature", "some without"])
@pytest.mark.parametrize("P", range(1, 9))
def test_with_a_temperature(toy, eight, P, mixed):  # noqa: F811
    """Drafts are drawn, and what is taken of them has the text's distribution; who has none is answered as alone."""
    who = WHO[P]
    x = Drawing(toy, 40 + P, {k: 0.0 if mixed and i % 2 else (1.0, 0.7, 1.5)[i % 3] for i, k in enumerate(who)}, open_=who)
    for k in who:
        x.comes(k, text_of(8 + 7 * k, k), 90)
    for i in range(14 if P > 1 else 40):
        x.decode(who, i == 0)
    assert all(len(x.said[k]) >= 16 for k in who) and x.ahead.dropped == 0
    assert x.drew(), x.took
    assert x.off ** 2 < 16 * max(x.var, 1.0), (x.off, x.var)


@played
@pytest.mark.parametrize("P", [5, 8])
def test_even_tokens_come_as_often_as_they_should(toy, eight, P):  # noqa: F811
    """Over as many tokens as say something: how often an even one came, against how likely it was in its row (as drawn_rounds_1229 has it for four). Two launches of the drafter write the drafts of these."""
    who, off, var, kept, took = WHO[P], 0.0, 0.0, 0, [0, 0]
    while kept < 1000:
        x, first = Drawing(toy, 300 + P + kept, {k: (1.0, 0.7, 1.5)[i % 3] for i, k in enumerate(who)}, open_=who), True
        for k in who:
            x.comes(k, text_of(8 + 7 * k, kept + k), 90)
        while max(len(x.said[k]) for k in who) < 85:
            x.decode(who, first)
            first = False
        x.ahead.land()
        off, var, kept, took = off + x.off, var + x.var, kept + x.kept, [a + b for a, b in zip(took, x.took)]
    assert off ** 2 < 16 * var and took[0] > 250 and 0.3 < took[1] / took[0] < 0.95, (off, var, kept, took)


@played
@pytest.mark.parametrize("filed", [False, True])
@pytest.mark.parametrize("P", range(2, 9))
def test_with_a_grammar(toy, eight, P, filed):  # noqa: F811
    """A token each, in rounds the scheduler launches, then several again. Where five or seven of them have six or eight rows, one row is a token nobody asked for: it leaves nothing that anybody reads."""
    who = WHO[P]
    x = Several(toy, 60 + P, 0.9, filed=filed, open_=who)
    for k in who:
        x.comes(k, text_of(10 + 5 * k, k))
    for _ in range(5):
        x.one_each(who)
    x.s.rounds_over()
    for i in range(5):
        x.decode(who, i == 0)
    x.ahead.land()
    for _ in range(3):
        x.one_each(who[::-1])
    x.s.rounds_over()
    for i in range(3):
        x.decode(who[::-1], i == 0)
    assert x.room.untouched(*who)


@played
@pytest.mark.parametrize("P", [4, 5, 7, 8])
def test_without_a_draft(toy, eight, P):  # noqa: F811
    """Everybody may have one token more and no other: nobody's drafts can fill six rows for five."""
    who = WHO[P]
    x = Several(toy, 80 + P, 0.9, open_=who)
    x.most = lambda owed: 1
    for k in who:
        x.comes(k, text_of(10 + 5 * k, k))
    for i in range(6):
        x.decode(who, i == 0)
    assert all(len(x.said[k]) >= 7 for k in who)


@played
@pytest.mark.parametrize("seed", range(4))
def test_they_come_and_go(toy, eight, seed):  # noqa: F811
    """Any number of one to eight, in any order of places, with and without a temperature, and now and then a stretch in which one has a grammar; every token without a temperature is held against the one its conversation has alone."""
    g, running, seen = random.Random(seed), [], set()
    x = Drawing(toy, 20 + seed, dict.fromkeys(range(EIGHT), 0.0), open_=range(EIGHT))
    for step in range(60):
        new = False
        for k in list(running):
            if len(x.said[k]) > 40 or len(running) > 1 and g.random() < 0.05:
                x.goes(k), running.remove(k)
        while len(running) < EIGHT and (not running or g.random() < 0.4):
            k = g.choice([k for k in range(EIGHT) if k not in running])
            x.heats[k] = g.choice((0.0, 0.0, 1.0, 1.4)) if seed else 0.0
            x.comes(k, text_of(g.randrange(5, 60), 100 * step + k), 60)
            running.insert(g.randrange(len(running) + 1), k)
            new = True
        if len(running) > 1 and not any(x.heats[k] for k in running) and g.random() < 0.25:
            x.ahead.land()
            for _ in range(2):
                x.one_each(running)
            x.s.rounds_over()
            new = True
        x.decode(running, new)
        seen.add(len(running))
    assert {5, 7, 8} <= seen, seen
    assert x.drew() or not seed, x.took                          # (seed 0: nobody has a temperature, nothing is drawn)


@played
@pytest.mark.parametrize("n", [4, 5, 6, 7])
@pytest.mark.parametrize("new", [14, 130])
def test_a_prompt_is_read_beside_so_many_answers(toy, eight, n, new):  # noqa: F811
    """They ride along or are held back, none of their tokens is lost, and all go on together."""
    x = Riding(toy, new + n, 0.8, False, open_=range(EIGHT))
    for k in range(n):
        x.comes(k, text_of(12 + 5 * k, k), 60)
    for i in range(4):
        x.decode(range(n), i == 0)
    assert x.reads(text_of(new, 70 + new)) == n
    for i in range(5):
        x.decode(range(n + 1), i == 0)
    assert all(len(x.said[k]) > 6 for k in range(n + 1))


def test_a_ninth_waits_and_is_seen_to(many):
    """He stands in the scheduler's queue, which is what /v1/loads counts, until one of the eight is through; then he has that one's place."""
    x = many(talks=EIGHT)
    rs = [x.asks(text_of(20 + 5 * i, i), 9 if i == 3 else 30) for i in range(EIGHT + 1)]
    x.until(lambda: len(x.sched.running_batch.reqs) == EIGHT)
    assert x.sched.waiting_queue == [rs[-1]] and not rs[-1].output_ids and len({r.talk for r in rs[:-1]}) == EIGHT
    x.until(lambda: rs[-1].output_ids)
    assert rs[-1].talk == rs[3].talk and len(rs[3].output_ids) == 9 and all(len(r.output_ids) < 30 for r in rs[:3])
    x.answers()
    for _ in range(5):
        x.turn()
    assert x.t.vf.committed_bytes() == 0 and all(s.job is None and s.asker is None for s in x.keeper.seats)


@pytest.mark.parametrize("talks,holds", [(4, 8), (EIGHT, 16)])
def test_host_ram_has_addresses_for_twice_as_many(many, monkeypatch, talks, holds):
    """... as there may be at once; a server with four places has what it had."""
    monkeypatch.delenv(KEEP.ENV_ROWS, raising=False)
    k = many(talks=talks, rows_mib=None).keeper
    assert k.places == holds * ((k.fixed.ctx + k.fixed.wide) // k.page)


def test_one_alone_has_what_it_has_with_four_places(many):
    took = []
    for talks in (4, EIGHT):
        KI.reset_for_tests()                                     # (a server has one set of tables, and who asks for them finds the first)
        x = many(talks=talks)
        r = x.asks(text_of(90, 1), 12)
        x.until(lambda: r.output_ids)
        took.append(x.t.vf.committed_bytes())
        assert sum(t is not None for t in x.t.upto) == 1
        x.answers()
    assert took[0] == took[1] > 0


def test_eight_outgrow_the_card_and_none_breaks_off(many, caplog):
    """Together they need far more than there is, two of them most of it. Whoever began last waits, in the queue; every answer ends, with the tokens it has alone."""
    asked = [(text_of(110 if i in (2, 5) else 14 + 3 * i, 40 + i), 60 if i in (2, 5) else 40) for i in range(EIGHT)]
    x, want = many(talks=4), []
    for ids, n in asked:
        r = x.asks(ids, n)
        x.answers()
        want.append(list(r.output_ids))
    KI.reset_for_tests()
    x = many(talks=EIGHT)
    room_for(x, EIGHT, 16)
    rs, queued = [x.asks(ids, n) for ids, n in asked], 0
    for _ in range(5000):
        if not x.sched.waiting_queue and not x.sched.running_batch.reqs:
            break
        if x.turn() == "pause and round":
            queued += 1
            assert x.sched.waiting_queue and x.sched.waiting_queue[0] not in x.sched.running_batch.reqs
    assert [list(r.output_ids) for r in rs] == want and "ENDS rid=" not in caplog.text
    assert x.keeper.count["paused"] == queued and x.t.late == 0


@pytest.mark.parametrize("seed", range(4))
def test_whoever_comes_and_goes_there_is_a_place_or_he_waits(many, seed):
    rng = random.Random(seed)
    x = many(seed=seed, talks=EIGHT, right=rng.choice((0.6, 0.95)))
    talks, open_, most = [text_of(rng.randrange(10, 60), 100 + i) for i in range(11)], {}, 0
    for step in range(260):
        for i, r in list(open_.items()):
            if len(r.output_ids) >= r.sampling_params.max_new_tokens:
                talks[i] = (talks[i] + list(r.output_ids) + text_of(rng.randrange(1, 6), step))[: 200 if rng.random() < 0.8 else 40]
                del open_[i]
        if len(open_) < 11 and rng.random() < 0.5:
            i = rng.choice([i for i in range(11) if i not in open_])
            open_[i] = x.asks(talks[i], rng.randrange(3, 30))
        x.turn()
        most = max(most, len(x.sched.running_batch.reqs))
        assert len(x.sched.running_batch.reqs) <= EIGHT
    assert most == EIGHT
    x.answers()
