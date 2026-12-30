# SPDX-License-Identifier: Apache-2.0
"""Which way a long prompt goes (models/deepseek_v41_pd: ``Paces``, ``Middle.next_piece``): the choice as the server makes it, prompt behind prompt, against a card that takes what starts 84 to 90 took, on a clock of its
own. (GGUF experts, a 5090 with two 3080 and two V100; seconds.)

    the partner cards   14 930 tokens as a prompt's first pass 2.68, 14 296 behind it 1.76 to 1.88, the last 9 565 with the upper blocks 1.95; 67 400 tokens in all 9.4 to 9.9, 102 472 14.4
    wide pieces         33 700 tokens as a prompt's first piece 5.5 to 6.6, behind another one 4.7 to 5.0; 26 270 behind a pass 4.0, behind a piece 3.7; the end 0.45; 67 400 tokens in all 11.4 to 12.5
"""
import types

import pytest

from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_server as SV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

CHECKPOINT = types.SimpleNamespace(kv_sources=(2, 8, 14, 20), ratios=(0, 0) + (2,) * 38, experts=384, top_k=6)
OWED, PASS, ROOM = 2549, 14296, 34168


class Card:
    """The server around the choice: the runtime's passes, the pieces ahead of them, and what each of them takes."""

    def __init__(self, mp, kind="gguf", first=0.9, opens=(1.4, 0.45), scale=1.0):
        mp.setattr(PD, "experts", lambda: PD.EXPERTS[kind]), mp.setattr(PD.time, "perf_counter", lambda: self.now)
        for name in (PD.ENV, PD.ENV_END):
            mp.delenv(name, raising=False)
        self.now, self.first, self.opens, self.scale = 100.0, first, opens, scale
        m = self.m = object.__new__(PD.Middle)
        m.cfg, m.text, m.last, m.off, m.wide, m._halves = CHECKPOINT, types.SimpleNamespace(owed=lambda l: OWED), 20, "", PD.WIDE, None
        m.lead, m.st, m.tokens, m.count, m.give_back, m.widest = None, None, None, {"prompts": 0}, lambda: None, lambda: ROOM
        m.why, m._pass, m.width, m.req, m._went, m._opened, m._came, m.tried, m.slots = "", None, 16384, None, None, None, None, None, PD.RING_MOST
        m.paces = PD.Paces(CHECKPOINT)
        mp.setattr(PD.Middle, "_halves_now", lambda self: False), mp.setattr(PD.Middle, "_owed", lambda self: False)
        mp.setattr(PD.Middle, "_ring_beside", lambda self, n: PD.RING_MOST)

    def cards(self, n, before, begins, ends):
        self.now += 0.35 + 0.95 * n / 1e4 + 0.7 * ends + self.first * begins + self.m.paces._deeper(n, before)

    def piece(self, n, opened):
        took = self.scale * 140e-6 * n + (0.0 if opened is None else self.opens[opened])
        self.now += took
        return took

    def reads(self, whole, room=ROOM, lines=()):
        """-> (s from its first token to its last, how it went: a letter a pass, piece, or stretch through all cards). The server's own steps in front of a pass (``pass_ready``, ``_wide_pieces``) ask, in the order they do it there.
        ``room`` = the most a wide piece may have; ``lines`` = where all cards take so many tokens."""
        m, t0 = self.m, self.now
        req = types.SimpleNamespace(rid="r", origin_input_ids=[1] * whole, output_ids=[])
        first, self.went, states, self.asked = 0, "", {}, []
        me = types.SimpleNamespace(middle=m, keeper=None, _bench=None, _states=states)
        me._state_for = lambda slot, at, *a: states.setdefault(slot, types.SimpleNamespace(pos=at))
        m.widest = lambda: room

        def all_cards(st, *a):
            if st.pos in lines:
                self.now, st.pos, self.went = self.now + 2.0, st.pos + 2 * PASS, self.went + "L"
            return st.pos in [n + 2 * PASS for n in lines]

        def wide_piece(st, k, _req, _keeper, last):
            m._pass, opened = None, None if self.went[-1:] in ("P", "L") else 1 if self.went else 0
            self.asked.append((opened, m._opened))
            m._learns(k, st.pos, self.piece(k, opened), 7000, 2520.0)
            st.pos, self.went = st.pos + k, self.went + "P"
            if last:
                self.now += 0.45
                m.paces.took_end(0.45)
            return True

        me._all_cards, me._wide_piece = all_cards, wide_piece
        while first < whole:
            end = min(whole, first + (PASS + 634 if first == 0 else PASS))
            req.extend_range = types.SimpleNamespace(start=first, end=end)
            SV.DeepseekV41ForCausalLM.pass_ready(me, [req])
            left = SV.DeepseekV41ForCausalLM._wide_pieces(me, first, [0], [end - first], [whole], [req])
            if left:
                self.cards(left, end - left, begins=not self.went, ends=end == whole)
                self.went += "c"
                if 0 in states:
                    states[0].pos = end
            first = end
        m.prompt_ends(req, whole)
        return self.now - t0, self.went


def test_the_prompts_of_a_morning(monkeypatch):
    """As the starts were asked: two of 16 800 tokens, two of 67 400, again and again. RED before: the first pass stood for all of them, the prompt went over to wide pieces behind it, so that nothing but first passes was
    measured any more, and every prompt looked dearer the partner cards' way than the last (10.4, 11.7, 11.5, 12.0 s, where it takes 9.6)."""
    x, said = Card(monkeypatch), []
    for _ in range(6):
        for n in (16830, 16854, 67487, 67471):
            said.append((n, *x.reads(n)))
    assert sum("P" in w for _n, _s, w in said) <= 1, said                                       # (the way nobody has gone here yet is tried once)
    long = [s for n, s, w in said if n > 60000 and "P" not in w]
    assert all(9.3 < s < 10.2 for s in long)
    guess = x.m.paces.ever(67487, 0, PASS + 634, begins=True)
    assert abs(guess / long[-1] - 1) < 0.05, (guess, long)


@pytest.mark.parametrize("whole", [102499, 226227])
def test_a_longer_one_does_not_change_its_way_again_and_again(monkeypatch, whole):
    """Either way takes as long, within a tenth; each change has its price."""
    x = Card(monkeypatch)
    for _ in range(8):
        took, went = x.reads(whole)
        assert sum(a != b for a, b in zip(went, went[1:])) <= 1, went
    assert took < 1.1 * min(self_way(monkeypatch, whole, way) for way in "cP")


def self_way(mp, whole, way):
    """What it takes in one way from its first token to its last."""
    x = Card(mp)
    mp.setattr(PD.Paces, "ever" if way == "P" else "piece", lambda *a, **k: 1e6)
    try:
        return x.reads(whole)[0]
    finally:
        mp.undo()


@pytest.mark.parametrize("seconds,later", [(2.4, 6), (4.4, 12)])
def test_it_comes_back_from_wrong_times(monkeypatch, seconds, later):
    """What a start has learnt by the old rule (2.4 s for a pass that takes 1.8), or by a morning in which the partner cards took more than twice as long: so many prompts ``later`` the choice is right again, though nothing measures
    the way that is not taken."""
    x = Card(monkeypatch)
    p = x.m.paces
    for _ in range(12):
        p.took(14930, 0, seconds)                                                               # (nobody said that these were first ones)
    p.scale, p.opens = 0.7 * p.scale, [0.0, 0.0]
    assert p.ever(67487, 0, 14930) > 11.5 and "P" in x.reads(67487)[1]
    ways = [x.reads(67487)[1] for _ in range(later)]
    assert "P" not in ways[-1] and "P" not in ways[-2], ways


def test_a_way_that_stays_dear_is_asked_less_and_less(monkeypatch, caplog):
    """The partner cards take 2.3 times as long from here on, and stay so: they are asked again now and then, each time behind more prompts, and once they are quick again the first such question is enough."""
    x = Card(monkeypatch)
    caplog.set_level("INFO")
    x.reads(67487)
    real, slow = x.cards, [2.3]                                                                 # (a time more than twice off is said: 2.0 itself was 2.035 by times that were held too short, and is 2.000 by the right ones)
    x.cards = lambda *a, **k: (lambda t0: (real(*a, **k), setattr(x, "now", t0 + slow[0] * (x.now - t0))))(x.now)
    ways = [x.reads(67487)[1] for _ in range(80)]
    asked = [i for i, w in enumerate(ways) if w[0] == "c"]
    gaps = [b - a for a, b in zip(asked, asked[1:]) if b - a > 1]
    assert "P" in ways[3] and gaps == sorted(gaps) and gaps[-1] >= 2 * gaps[0] and len(gaps) < 7 and all(w in ("PP", "cPP") for w in ways[3:]), (asked, ways)
    assert sum("partner cards were asked again" in r.getMessage() and "old ones hold" in r.getMessage() for r in caplog.records) == len(gaps) and any("held to take" in r.getMessage() and "; r)" in r.getMessage() for r in caplog.records)
    slow[0] = 1.0
    later = [x.reads(67487)[1] for _ in range(40)]
    first = next(i for i, w in enumerate(later) if w[0] == "c")
    assert sum("P" in w for w in later[first + 1:]) <= 1 and "old ones are gone" in caplog.text, later


def test_a_question_in_front_of_every_pass_counts_once(monkeypatch):
    """A prompt of five passes is asked five times whether the rest goes in wide pieces. RED before: their times went back by as many steps, a longer prompt's by more."""
    x = Card(monkeypatch)
    p = x.m.paces
    x.reads(67487)
    p.scale, p.opens, p.end = 3.0, [2.0, 2.0], 1.0
    p.left["pieces"].was, p.left["pieces"].gap = None, 0
    for i in range(1, 4):
        assert "P" not in x.reads(67487)[1] and p.left["pieces"].gap == i
        assert p.scale == pytest.approx(p.SCALE + (3.0 - p.SCALE) * p.FADE ** i) and p.end == pytest.approx(p.END + (1.0 - p.END) * p.FADE ** i)


def test_a_prompt_that_has_shown_both_ways_has_gone_past_none(monkeypatch):
    """... whichever came first; and one that is no longer than two of the shortest pieces says nothing by what it did not do."""
    x = Card(monkeypatch)
    m, req, gone = x.m, object(), lambda: tuple(left.gap for left in x.m.paces.left.values())
    m.pass_begins(req, 0, PASS)
    m.req, m._pass, m._opened = req, None, 0
    m._learns(30000, 0, 5.0, 7000, 2520.0)
    m._pass, x.now = (req, 30000, PASS, x.now, False), x.now + 1.8
    m.prompt_ends(req, 30000 + PASS)
    assert gone() == (0, 0)
    x.reads(67487)
    assert gone() == (0, 1)
    m.req, m._went = None, None
    x.reads(2 * PD.LEAST - 2)
    assert gone() == (0, 1)


def test_a_slow_link_is_forgotten_too(monkeypatch):
    """What an expert took on its way is part of a piece's times. RED before: it stayed as dear as it was last seen for as long as nobody went in wide pieces."""
    p = PD.Paces(CHECKPOINT)
    began = p.piece(26273, PD.RING_MOST, 0)
    for _ in range(12):
        p.took_piece(26273, PD.RING_MOST, 0, p.scale * p._timeline(26273, PD.RING_MOST, 0), 7000, 7000 * 1.4)
    assert p.load > 1.3 and p.piece(26273, PD.RING_MOST, 0) > 1.4 * began
    for _ in range(20):
        p.passed_over("pieces")
    assert p.piece(26273, PD.RING_MOST, 0) < 1.03 * began
    p.took_end(0.7)
    assert p.end != p.END and p.left["pieces"].gap == 20                                         # (such an end comes behind the pipeline as well, and says nothing of the pieces)
    p.took_piece(26273, PD.RING_MOST, 0, began, 7000, 7000 * 0.4)
    assert p.left["pieces"].was is None and p.load == pytest.approx(0.4)   # (the old times are gone: the new one counts alone)


def test_a_short_pass_does_not_say_whether_the_old_times_hold(monkeypatch):
    """Most of what 3 000 tokens take a pass takes for itself: the old times and the first ones lie closer together there than two such passes. It is learnt, and the question stays. RED before: half of them wiped out the old times."""
    x = Card(monkeypatch)
    p = x.m.paces
    for _ in range(12):
        p.took(14940, 0, 4.3, begins=True)
    dear = p.ever(67487, 0, 14940, begins=True)
    p.passed_over("cards")
    for i in range(6):
        assert p.took(3000, 0, 2.7, ends=True, begins=True) is None
    left = p.left["cards"]
    assert left.was is not None and left.gap == 1 and left.held == 0
    p._put("cards", left.was)
    assert p.ever(67487, 0, 14940, begins=True) > 0.8 * dear
    assert p.took(14940, 0, 4.3, begins=True) is True and left.held == 1 and left.was is None


@pytest.mark.parametrize("wide,says", [(7400, True), (3000, False)])
def test_narrow_passes_are_the_partner_cards_way_too(monkeypatch, wide, says):
    """102 499 tokens went in 13 passes of some 8 000: the card had no room for wider ones. Such a prompt has gone past nobody, and its passes say whether the old times hold; still narrower ones are learnt, and the question stays. RED
    with one width for all: the prompt that went this way made what it had taught go back."""
    monkeypatch.setitem(globals(), "PASS", wide), monkeypatch.setattr(PD.Paces, "piece", lambda self, *a, **k: 1e6)
    x = Card(monkeypatch)
    p, left = x.m.paces, x.m.paces.left["cards"]
    p.passed_over("cards")
    for _ in range(5):
        assert x.reads(67487)[1] == "c" * -(-(67487 - 634) // wide)
        assert left.gap == (0 if says else 1) and (left.was is None) is says
    assert p.ever(67487, 0, wide, begins=True) == pytest.approx(x.reads(67487)[0], rel=0.08)


def test_first_times_that_are_too_dear_are_found_out(monkeypatch):
    """A way has become quicker than the server thinks at its start. Nobody would ever take it: what it goes back to is too dear itself. RED without :data:`Paces.MORE`."""
    x = Card(monkeypatch)
    p = x.m.paces
    p.EVER = tuple(1.3 * v for v in p.EVER)
    ways = [x.reads(67487)[1] for _ in range(60)]
    first = next(i for i, w in enumerate(ways) if w[0] == "c")
    assert 1 < first < 40 and sum("P" in w for w in ways[first + 1:]) <= 5, ways


def test_what_trying_costs(monkeypatch):
    """Both ways take what they are held to, wide pieces a fifth more: they are tried now and then, and all of it is less than half a hundredth of the prompts' time."""
    x = Card(monkeypatch)
    best = min(self_way(monkeypatch, 67487, way) for way in "cP")
    x = Card(monkeypatch)
    took = [x.reads(67487) for _ in range(150)]
    tried = sum("P" in w for _s, w in took)
    assert 1 <= tried <= 4 and sum(s for s, _w in took) < 1.005 * 150 * best, (tried, sum(s for s, _w in took) / 150, best)


def test_a_prompt_that_asks_again_is_asked_again_itself(monkeypatch):
    """The partner cards' old times have gone back, so this prompt does not go through all cards. Its first pass says that they hold: the pipeline is asked for the rest of it. RED before: a prompt that was refused once stayed so, and what
    its first pass took was learnt behind that question."""
    x, seen = Card(monkeypatch), []
    m, p = x.m, x.m.paces
    lead = m.lead = types.SimpleNamespace(runs=False, awaits=lambda *a: False, let_go=lambda: None, refused=None)

    def comes(at, whole, *a):
        seen.append((at, lead.refused))
        lead.refused = lead.refused or (whole, at)

    lead.comes = comes
    monkeypatch.setattr(PD.Paces, "piece", lambda self, *a, **k: 1e6)
    for asks in (False, True):
        for _ in range(12):
            p.took(14940, 0, 5.0, begins=True)
        if asks:
            p.passed_over("cards")
        del seen[:]
        lead.refused, x.first = None, 3.0
        x.reads(67487)
        assert [r for _at, r in seen] == [None, None if asks else (67487, 0)] + [(67487, seen[1][0] if asks else 0)] * 3, seen


def test_a_way_that_cannot_be_tried_is_not_tried_with_every_prompt(monkeypatch):
    """The pipeline is the fastest. After a while a prompt is to try wide pieces instead, and the card has no room for them: the pipeline has the next ones."""
    m = Card(monkeypatch).m
    lead = types.SimpleNamespace(m=m, _passed=lambda n: 0.0)
    monkeypatch.setattr(PD.Paces, "ever", lambda self, *a, **k: 30.0)
    monkeypatch.setattr(PD.Paces, "piece", lambda self, n, *a, **k: 10.0 * n / 60000)
    m.paces.opens, tried = [0.0, 0.0], []
    for i in range(120):
        req = object()
        m.pass_begins(req, 0, PASS)
        if PD.Lead._other(lead, 0, 60000, req) < 9.3:
            assert lead.plain == (pytest.approx(10.0), "pieces")
            m.tried = (req, lead.plain[1])
            tried.append(i)
        m._pass = None
        m.prompt_ends(req, 60000)
    assert 4 <= len(tried) <= 8 and all(b - a > 10 for a, b in zip(tried, tried[1:])), tried


def slower(x, speed):
    """The same server on a machine where everything takes ``speed`` times as long."""
    cards, piece, learns, end = x.cards, x.piece, x.m._learns, x.m.paces.took_end

    def timed(what, *a):
        t0 = x.now
        said = what(*a)
        x.now = t0 + speed * (x.now - t0)
        return said

    x.cards, x.piece = (lambda n, before, begins, ends: timed(cards, n, before, begins, ends)), lambda n, opened: speed * timed(piece, n, opened)
    x.m._learns = lambda n, first, seconds, came, ms: learns(n, first, seconds, came, speed * ms)
    x.m.paces.took_end = lambda s: (setattr(x, "now", x.now + (speed - 1.0) * s), end(speed * s))[1]
    return x


@pytest.mark.parametrize("pieces,costs", [(1.0, 0.02), (0.7, 0.05)])
@pytest.mark.parametrize("speed", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_a_machine_that_is_slower_or_faster_than_the_one_the_times_are_from(monkeypatch, speed, pieces, costs):
    """The first times are one machine's: on another they are where the server begins, and its own take their place. ``pieces``: 0.7 = wide pieces take a third less than they are held to there, and are the better way. RED before: they
    were not found out in 200 prompts, 18 % more time; and on a machine four times as slow the choice went to and fro, 4.5 %."""
    best = {}
    for way in "cP":
        x = slower(Card(monkeypatch, scale=pieces), speed)
        with monkeypatch.context() as mp:
            mp.setattr(PD.Paces, "ever" if way == "P" else "piece", lambda *a, **k: 1e6)
            best[way] = [x.reads(67487)[0] for _ in range(3)][-1]
    x = slower(Card(monkeypatch, scale=pieces), speed)
    took = [x.reads(67487) for _ in range(200)]
    good = min(best, key=best.get)
    assert good == {1.0: "c", 0.7: "P"}[pieces] and sum(s for s, _w in took) / 200 < (1.0 + costs) * best[good], best
    assert sum(w[0] == good for _s, w in took[20:]) > 0.8 * 180 and x.m.paces.here == pytest.approx(speed, rel=0.4)


def test_wide_pieces_where_they_are_quicker(monkeypatch):
    """With EXL3 experts a pass is dear: a prompt of 100 000 tokens goes in pieces from its beginning, and stays with them."""
    x = Card(monkeypatch, "exl3", first=0.0, opens=(0.3, 0.3))
    real = x.cards
    x.cards = lambda n, before, begins, ends: (real(n, before, begins, ends), setattr(x, "now", x.now + 0.35 + 1.15 * n / 1e4 + 0.4 * ends))[0]
    for _ in range(6):
        assert set(x.reads(100962)[1]) == {"P"}


def test_a_change_needs_a_lead(monkeypatch):
    """A prompt that has begun stays where it is for a few tenths. (MUTANT, no lead: it goes over behind its first pass.)"""
    x = Card(monkeypatch)
    m, req = x.m, object()
    for went, cards, pieces, piece in ((None, 10.0, 9.9, True), (None, 9.9, 10.0, False), ("cards", 10.0, 9.5, False), ("cards", 10.0, 8.5, True), ("pieces", 9.5, 10.0, True), ("pieces", 8.5, 10.0, False)):
        monkeypatch.setattr(PD.Paces, "ever", lambda self, *a, cards=cards, **k: cards)
        monkeypatch.setattr(PD.Paces, "piece", lambda self, n, *a, pieces=pieces, **k: pieces * n / 60000)
        m.req, m._went, m._pass, m.paces.opens, m.paces.end = None, None if went is None else (req, went), (req, 0, PASS, 0.0, went is None), [0.0, 0.0], 0.0
        assert bool(m.next_piece(0, 60000, False, PASS)) is piece, (went, cards, pieces)
        assert m._opened == {None: 0, "cards": 1, "pieces": None}[went]


def test_what_a_prompt_has_come_by(monkeypatch):
    """The way is the one its last tokens came, not the one last thought of: the choice is asked twice in front of a first piece. And every piece that comes behind a pass is said to (its longer time is no other piece's)."""
    x = Card(monkeypatch)
    m = x.m
    ways = lambda *a, **k: (x.reads(*a, **k)[1], x.asked)[0]  # noqa: E731
    monkeypatch.setattr(PD.Paces, "ever", lambda self, *a, **k: 1e6)
    assert ways(67487) == "PP" and x.asked == [(0, 0), (None, None)]
    real = PD.Middle.next_piece
    turn = {}                                                                                   # (from which token on it is no)
    monkeypatch.setattr(PD.Middle, "next_piece", lambda self, first, *a, **k: 0 if any(p <= first < q for p, q in turn.items()) else real(self, first, *a, **k))
    turn.update({0: PASS})
    assert ways(67487) == "cPP" and x.asked == [(1, 1), (None, None)]
    turn.clear(), turn.update({17000: 40000})                                                   # RED before: it went over to passes in the middle and back, and the piece behind them passed for one behind a piece
    assert ways(102499, room=20480) == "PccPPP" and x.asked == [(0, 0), (1, 1), (None, None), (None, None)], x.asked
    turn.clear()
    assert ways(102499, lines=(0,)).startswith("LP") and x.asked[0] == (None, None)
    assert m._went is None or m._went[1] == "pieces"


def test_the_pipeline_is_weighed_for_the_prompt_that_comes(monkeypatch):
    """``pass_ready`` asks before the pass begins, when the last prompt is still in hand. RED before: behind one that went in pieces a new one had no first posts, and the other way looked a second quicker than it is."""
    x, said = Card(monkeypatch), []
    lead = x.m.lead = types.SimpleNamespace(runs=False, awaits=lambda *a: False, let_go=lambda: None, m=x.m, _passed=lambda n: 0.0)
    lead.comes = lambda at, whole, tokens, width, req=None: said.append((at, x.m._way(req), PD.Lead._other(lead, at, whole, req)))
    monkeypatch.setattr(PD.Paces, "ever", lambda self, n, before, width, ends=True, begins=False: 20.0 + 5.0 * begins)
    monkeypatch.setattr(PD.Paces, "piece", lambda self, n, *a, **k: n * 1e-4)
    x.m.paces.opens, x.m.paces.took_piece = [1.5, 0.5], lambda *a: False
    monkeypatch.setattr(PD.Paces, "MORE", 0.0)
    for _ in range(2):
        del said[:]
        assert x.reads(60000)[1] == "PP" and x.m.req is not None
        assert said[0] == (0, None, pytest.approx(6.0 + 1.5)), said
    monkeypatch.setattr(PD.Paces, "piece", lambda self, n, *a, **k: n * 1.0)
    del said[:]
    assert x.reads(60000)[1] == "ccccc"
    assert [(way, s) for _at, way, s in said] == [(None, pytest.approx(25.0 - x.m.paces.end))] + [("cards", pytest.approx(20.0 - x.m.paces.end))] * 4


def test_each_first_one_has_a_post_of_its_own(monkeypatch):
    x = Card(monkeypatch)
    p = x.m.paces
    for i in range(40):
        n = 9000 + 1000 * (i % 7)
        p.took(n, 0, 0.4 + 1.0 * n / 1e4 + 1.6 * (i % 5 == 0) + p._deeper(n, 0), begins=i % 5 == 0)
        for opened, more in ((0, 1.8), (None, 0.0), (1, 0.6)):
            p.took_piece(30000, PD.RING_MOST, 0, 4.2 + more, 7000, 2520.0, opened)
    assert abs(p.ever(12000, 0, 12000, ends=False, begins=True) - p.ever(12000, 0, 12000, ends=False) - 1.6) < 0.25 and abs(p.ever(12000, 0, 12000, ends=False) - 1.6) < 0.2
    assert abs(p.piece(30000, PD.RING_MOST, 0) - 4.2) < 0.05 and abs(p.opens[0] - 1.8) < 0.05 and abs(p.opens[1] - 0.6) < 0.05


#: (tokens, tokens before, s, ends, begins) of the passes of a start with GGUF experts, eight seats: four short prompts of one pass, one prompt of two passes; and a long one beside seven answers
SHORT = [(2547, 0, 1.00, True, True), (2558, 0, 0.93, True, True), (2549, 0, 0.92, True, True), (2544, 0, 0.86, True, True)]
TWO = [(14434, 0, 1.93, False, True), (10535, 14434, 1.75, True, False)]
LONG = [(8138, 0, 1.40, False, True)] + [(8108, 8138 + 8108 * i, 1.16 + 4e-4 * i, False, False) for i in range(27)] + [(7402, 227054, 1.75, True, False)]


@pytest.mark.parametrize("seen", [SHORT, TWO, SHORT + TWO, SHORT + 10 * TWO, SHORT + TWO + LONG, SHORT + TWO + LONG + 3 * SHORT, SHORT + 10 * TWO + LONG + 9 * SHORT + 5 * TWO],
                         ids=["short", "two passes", "both", "ten of two passes", "a long one", "twelve short behind it", "all of them"])
def test_what_begins_and_ends_a_prompt_says_nothing_of_the_passes_between(monkeypatch, seen):
    """234 456 tokens in passes of 8 138 took 33 to 34 s to where the upper blocks begin, 26 through all cards. Whatever short prompts came before: it is held to take about that, never less than the pipeline (it was 23)."""
    p = Card(monkeypatch).m.paces
    for n, before, seconds, ends, begins in seen:
        p.took(n, before, seconds, ends=ends, begins=begins)
    between = p.ever(8138, 0, 8138, ends=False)
    assert 0.95 < between < 1.25, between
    assert 30.0 < p.ever(234456, 0, 8138, begins=True) - p.end < 39.0


def test_a_first_pass_still_says_what_a_first_pass_takes(monkeypatch):
    """.. and a last one what a last one does: of prompts of one and of two passes nothing is held to take longer than it does."""
    p = Card(monkeypatch).m.paces
    for n, before, seconds, ends, begins in 6 * (SHORT + TWO):
        p.took(n, before, seconds, ends=ends, begins=begins)
    assert abs(p.ever(2550, 0, 2550, begins=True) - 0.93) < 0.25
    assert abs(p.ever(24969, 0, 14434, begins=True) - 3.68) < 0.6


def test_the_passes_between_say_what_they_take(monkeypatch):
    """A machine half as fast: a long prompt puts it right, as before."""
    p = Card(monkeypatch).m.paces
    for n, before, seconds, ends, begins in SHORT + TWO + LONG:
        p.took(n, before, 2.0 * seconds, ends=ends, begins=begins)
    assert abs(p.ever(8138, 100000, 8138, ends=False) / (2.0 * 1.16) - 1) < 0.15
