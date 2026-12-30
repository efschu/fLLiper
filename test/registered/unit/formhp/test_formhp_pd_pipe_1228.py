# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the whole pipeline in five real processes on the CPU (``pd_pipe_world_1228``): a request's long prompt goes through all cards, its end through the upper blocks, rounds follow, and a next question. Every row,
window and key of the state and every token of the answer is held against the sequence form that reads the same text from its first token on. Then what goes wrong: whatever it is, the answer is the same, nobody waits for
ever, and behind it every card is as it was.

``cards`` with streams in fp32: nothing is lost between the cards, so what differs is a defect. The links are played hard, then (``float32-links``) the real ones, every way through the RAM's ring; and once more in fp16,
as on the device."""
import os
import threading
import time

import pytest
import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_keep_1227 as KT
from test_deepseek_v41_ahead_1227 import make_toy, text_of
from test_deepseek_v41_keep_1227 import Chat
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

import pd_pipe_world_1228 as W
from flliper.srt import formhp_pd_stage as S
from flliper.srt.formhp_pd_plan import beats
from flliper.srt.models import deepseek_v41 as D
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

#: s for the cards' steps where one is meant to be over its time. A piece takes some 0.1 s here, on a machine that has ten times that to do more than 1 s: these are wide, and so is what a prompt may take (:data:`MOST`). That
#: nobody waited for a time to pass is told by the reason a prompt is given up for: a card's own, not that something was not done
SHORT, MOST = dict(BLOCK_S=12.0, PIECE_S=40.0, CLOSE_S=40.0, BEAT_S=15.0), 90


@pytest.fixture(scope="module")
def model():
    with pytest.MonkeyPatch.context() as mp:
        W.patched(mp.setattr)
        toy = make_toy(W.BLOCKS)
        for block in W.BLOCKS:                               # (the toy makes a weight when it is asked for first and keeps it: that is not to be in the middle of a prompt, whose own pool would be blamed for it)
            for name in ("wkv.weight", "q_weight", "k_weight"):
                toy[2].get(f"layers.{block}.engram.{name}")
        yield toy


@pytest.fixture(scope="module", params=["float32", "float32-links", "float32-links-places", "float32-links-places-stay", "float16"])
def cards(tmp_path_factory, request):
    env, was = pytest.MonkeyPatch(), W.CUT
    env.setenv("FLLIPER_FORMHP_PD_STAY", str(int("stay" in request.param)))                     # (the experts of a card's blocks stay with it for the prompt)
    if "places" in request.param:                            # (two places a partner card, and the cut that is for)
        env.setenv("FLLIPER_FORMHP_PD_PLACES", "2")
        W.cut_in(W.TWICE)
    c = W.Cards(tmp_path_factory.mktemp("pipe"), limits=SHORT, said=True, half=request.param.split("-")[0], real_links="links" in request.param)
    try:
        yield c
    finally:
        c.end(), env.undo(), W.cut_in(was)


@pytest.fixture
def server(model, cards, monkeypatch, request):
    """``server(...)`` -> the toy server whose long prompts go through the cards."""
    if cards.half == "float16" and request.node.originalname not in ("test_a_prompt_through_five_cards", "test_a_conversation"):
        pytest.skip("what goes wrong does not depend on it")
    W.patched(monkeypatch.setattr), W.streams_in(monkeypatch.setattr, cards.half)
    for name, v in SHORT.items():
        monkeypatch.setattr(S, name, v)
    monkeypatch.setattr(AH.Oracle, "targets", (12, 13, 14))
    if cards.half == "float32":
        whole = KT.Fresh.like

        def like(self, st):
            """... and the lower blocks' part nearly to the bit: only the sum of an expert's few rows may have been rounded another way."""
            whole(self, st)
            c, far = self.x.text.cfg, lambda a, b: (a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1).clamp_min(1e-9)
            for what, a, b in [(f"rows {s}", D.unpack_rows(st.rows[s][: st.pos // c.ratios[s]]), D.unpack_rows(self.st.rows[s][: st.pos // c.ratios[s]])) for s in c.kv_sources]:
                d = far(a, b)
                assert float(d.median()) < 0.06 and float((d > 0.3).float().mean()) < 0.05, (what, float(d.median()), float((d > 0.3).float().mean()))

        monkeypatch.setattr(KT.Fresh, "like", like)
    else:
        monkeypatch.setattr(KT, "like", lambda a, b: not len(b) or float((d := (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-9)).max()) < 1.2 and float(d.median()) < 0.3)
        monkeypatch.setattr(KT.Fresh, "says", lambda self, token: self._read([token]))          # (one of six experts gives way to another by a rounding: which token is the likeliest is no word on the pipeline here)
    cards.script()
    cards.stand()

    def make(seed=0, cards=cards, **kw):
        x = Chat(model, monkeypatch, seed=seed)
        x.pipe = W.Host(x, cards, monkeypatch, **kw)
        return x

    yield make
    cards.script()


def asked(x, ids, n=8, **kw):
    x.learn(ids, n)
    t0 = time.monotonic()
    cached, said = x.ask(ids, n, **kw)
    return cached, said, time.monotonic() - t0


def through(x, n, cards, prompts=1):
    """The last prompt has gone through the pipeline whole, as the prompts before it."""
    p = x.pipe
    assert not p.lead.told, "the prompt's width has not been reckoned"
    stay = os.environ["FLLIPER_FORMHP_PD_STAY"] == "1"
    assert p.stays == (0 if stay else sum(len(q) >= 3 for q in p.pieces))                       # (experts have moved in for the longer ones; where they stay, nobody moves)
    assert (p.line.supply.total["kept"] > 0) == stay
    assert not any(p.early) and len(p.held) == prompts, p.early                                 # (a whole prompt leaves nothing in its pool, not even for a moment)
    assert not p.failed and not p.lead.off and len(p.pieces) == prompts and p.line.count["prompts"] == prompts and p.line.count["given up"] == 0 and x.middle.count["pieces"] == 0
    assert p.line.count["pieces"] == sum(len(q) for q in p.pieces) and sum(q[1] for q in p.pieces[-1]) == n
    assert all(r.failed == "" and not r.silent for r in p.reports) and p.rest == [True, False] * prompts
    cards.as_before(), p.as_before()


# ---- as it should be ----------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,width", [(300, 76), (240, 82), (171, 90), (257, 128)])
def test_a_prompt_through_five_cards(server, cards, n, width):
    x = server(width=width)
    _c, said, _t = asked(x, text_of(n, n))
    assert len(said) == 8 and len(x.pipe.pieces[0]) >= 2
    through(x, n, cards)


def test_a_conversation(server, cards):
    """The next question is long again: its line begins behind what is known, the cards get the windows and rows of it. Then a short one, and one that has nothing to do with it."""
    x = server(width=76)
    ids = text_of(144, 1)
    _c, said, _t = asked(x, ids)
    through(x, 144, cards)
    more = ids + said + text_of(142, 2)
    cached, _said, _t = asked(x, more)
    assert cached >= 120
    through(x, len(more) - cached, cards, 2)
    cached, said, _t = asked(x, ids + text_of(20, 3))
    assert cached >= 120 and len(said) == 8 and len(x.pipe.pieces) == 2
    asked(x, text_of(216, 4))
    through(x, 216, cards, 3)


def spans(cards):
    """[(from, to, card)] of the pieces the two V100s have computed."""
    out = []
    for r in (3, 4):
        with open(f"{cards.path['said']}-{r}") as f:
            out += [(*(int(v) for v in line.split()), r) for line in f]
    return sorted(out)


SLOW = [["computed", r, None, None, "sleep", 0.3] for r in (3, 4)]


def test_the_two_v100s_at_once(server, cards):
    """Nobody waits for the other one to stand still: each of them stays in the middle of a piece until the other one is, too. That is the beat in which the later one has its first piece."""
    beat = {seg.rank: b for seg, b in zip(W.cut_of(), beats(W.cut_of()))}
    x, had = server(width=76), set(spans(cards))
    cards.script(["computed", 4, None, 0, "meet", 30.0], ["computed", 3, None, beat[4] - beat[3], "meet", 30.0])
    asked(x, text_of(300, 9), 2)
    some = [s for s in spans(cards) if s not in had]
    assert len(some) == 8 and any(a[1] > b[0] and a[2] != b[2] for a, b in zip(some, some[1:])), some
    cards.script()
    through(x, 300, cards)


def test_the_two_v100s_never_at_once(server, cards, tmp_path):
    """If that is asked for: one computes while the other one does not."""
    if cards.station is not None:
        pytest.skip("the links have no part in it")
    two = W.Cards(tmp_path, limits=SHORT, said=True, v100=(3, 4))
    try:
        x = server(cards=two, width=76)
        two.script(*SLOW)
        asked(x, text_of(300, 9), 2)
        some = spans(two)
        assert len(some) == 8 and all(a[1] <= b[0] for a, b in zip(some, some[1:])), some
    finally:
        two.end()


@pytest.mark.parametrize("lag", range(4))
def test_home_a_beat_later(server, cards, lag):
    """With two places a card home may do its later segments a beat later (``formhp_pd_plan.beats``): every order that the plan's walk does not find standing still gets through, and is as right as the first one."""
    if W.CUT != W.TWICE:
        pytest.skip("one place a card")
    from flliper.srt.formhp_pd_plan import flow

    cut = W.cut_of()
    try:
        flow(cut, [[1.0] * len(cut)] * 4, [0.1] * len(cut), 0, 1, (), 2, lag)
    except RuntimeError:
        pytest.skip("this order stands still")
    x = server(width=76)
    x.pipe.lag = lag
    asked(x, text_of(300, 90 + lag), 4)
    through(x, 300, cards)
    assert x.pipe.reports[-1].failed == ""


PASSES = (90,) * 3                                           # what the runtime cuts a prompt of 300 into


def exchange_goes_on(ex):
    """Nobody holds it any more, and it orders again."""
    n = ex.ordered
    ex.step()
    assert ex.pf2b_hold is None and ex.ordered == n + 1


def test_a_long_prompt_right_behind_an_answer(server, cards):
    """A round before the prompt comes the exchange still had groups under way, others published, and a switch out: it is held and brought to rest between two passes, and the prompt goes through all cards the first time it
    asks. Then it goes on."""
    ex = W.Exchange()
    x = server(width=76, exchange=ex)
    asked(x, text_of(30, 100), 6)
    assert ex.flights and ex.switched and ex.job and ex.ordered >= 5
    had, ids = x.middle.count["pieces"], text_of(300, 101)
    _c, said, _t = asked(x, ids, 6, pieces=PASSES)
    p = x.pipe
    assert len(said) == 6 and len(p.pieces) == 1 and p.pieces[0][0][0] == 0 and sum(q[1] for q in p.pieces[0]) == 300 and not p.failed, (p.pieces, p.failed)
    assert x.middle.count["pieces"] == had and ex.holds >= 1
    cards.as_before(), p.as_before(), exchange_goes_on(ex)


def test_an_exchange_that_does_not_come_to_rest(server, cards, caplog):
    """... then the prompt goes in this card's own wide pieces, not in the runtime's passes, and the log says why. It is not held for good."""
    ex = W.Exchange(never=True)
    x = server(width=76, exchange=ex)
    asked(x, text_of(30, 102), 6)
    had = x.middle.count["tokens"]
    with caplog.at_level("INFO"):
        _c, said, took = asked(x, text_of(300, 103), 6, pieces=PASSES)
    p = x.pipe
    assert len(said) == 6 and not p.pieces and took < MOST and not p.lead.off and x.middle.count["tokens"] - had >= 200, (p.pieces, took, x.middle.count)
    assert [m for m in caplog.messages if "FORMHP-PD" in m and ("not now" in m or "rest" in m)], "nobody has said why"
    cards.as_before(), p.as_before(), exchange_goes_on(ex)


@pytest.mark.parametrize("never", [False, True])
def test_whoever_asked_goes_before_his_pass_begins(server, cards, never):
    """The exchange is held for a long prompt, and that one never comes: behind the next answer it is held no more."""
    ex = W.Exchange(never)
    x = server(width=76, exchange=ex)
    asked(x, text_of(30, 104), 6)
    if not callable(getattr(x.s, "pass_ready", None)):
        pytest.skip("nobody is told of a pass")
    ready, seen = x.s.pass_ready, []
    x.s.pass_ready = lambda reqs: (ready(reqs), seen.append(ex.pf2b_hold))
    read = x.s.forward

    class Gone(Exception):
        pass

    def forward(*a, **k):
        raise Gone

    x.s.forward = forward
    with pytest.raises(Gone):
        x.ask(text_of(300, 105), 6, pieces=PASSES, judged=False)
    x.s.forward, x.s.pass_ready = read, ready
    x.give_up(x.req)
    assert seen and seen[0] is not None, "the prompt has not been waited for at all"
    _c, said, _t = asked(x, text_of(30, 106), 6)
    assert len(said) == 6
    exchange_goes_on(ex)


def test_one_long_prompt_behind_the_other(server, cards):
    """Behind each of them every card has the room it had: nothing stands in a pool that went back (:class:`W.Pool`, looked at by every card and the host), and a partner's process holds as much as before."""
    x = server(width=76)

    def stand():
        out = {}
        for r in cards.ranks:
            with open(f"{cards.path['said']}-stands-{r}") as f:
                out[r] = int(f.read().split()[-1])
        return out

    held = []
    for k in range(3):
        asked(x, text_of(300, 80 + k), 6)
        through(x, 300, cards, k + 1)
        held.append(stand())
    assert held[0] == held[1] == held[2], held               # (the first one has made what is kept for good)


# ---- what goes wrong ----------------------------------------------------------------------------------------------------------------------------------
def goes_on(x, cards, n=280, seed=70, off=False):
    """The next prompt: through the pipeline whole, or, after a defect, the way without it; right either way."""
    cards.script()
    p, had = x.pipe, len(x.pipe.pieces)
    _c, said, _t = asked(x, text_of(n, seed), 5)
    assert len(said) == 5 and len(p.pieces) == had + (not off) and bool(p.lead.off) == off
    cards.as_before(), p.as_before()


#: (what, on which card, at which piece or block, what, s) -> what the server says, may the next prompt go through the pipeline, how long it may take
FAILS = {
    "no room on a card": (["room", 1, None, None, "no room"], "card 1: room: the experts have it", True, MOST),
    "no memory for the weights": (["weights", 4, None, None, "oom"], "out of memory", True, MOST),
    "no memory in the middle": (["piece", 2, None, 2, "oom"], "out of memory", True, MOST),
    "a kernel raises on a 3080": (["computed", 1, None, 1, "illegal instruction"], "illegal instruction", False, MOST),
    "a kernel raises on a V100": (["kernel", 3, None, None, "illegal address"], "illegal address", False, MOST),
    "an expert does not come": (["expert", 2, None, None, "read error"], "read error", False, MOST),
    "the last card fails with the last piece": (["computed", 2, None, 3, "at the very end"], "at the very end", False, MOST),
    "a card hangs in a block": (["piece", 1, None, 1, "sleep", 30.0], "not done after", True, 2 * MOST),
    "the host's own kernel": (["kernel", 0, None, None, "oom"], "out of memory", True, MOST),
    "the host's own part": (["feed", 0, None, 2, "the asker has gone"], "the asker has gone", False, MOST),
    "the host behind a piece": (["behind", 0, None, 1, "the keeper"], "the keeper", False, MOST),
}


@pytest.mark.parametrize("what", list(FAILS))
def test_something_fails(server, cards, what):
    line, says, again, most = FAILS[what]
    x = server(width=100 if again else 76)                   # (the next prompt's pieces are a quarter narrower where memory was short, and still hold the prompt's end)
    cards.script(line)
    _c, said, took = asked(x, text_of(300, len(what)), 6)
    p = x.pipe
    assert len(said) == 6 and len(p.failed) == 1 and says in p.failed[0] and took < most, (p.failed, took)
    assert x.middle.count["pieces"] > 0 and bool(p.lead.off) == (not again)                     # (from where the state stood this card has gone on alone)
    cards.as_before(), p.as_before()
    goes_on(x, cards, off=not again)


def test_a_card_s_process_dies(server, cards):
    """Nobody knows what it had moved, in its own rows or in the memory all cards share: the host raises, it does not go on with that memory. The other cards are as they were."""
    x = server(width=76)
    cards.script(["computed", 4, None, 1, "die"])
    ids = text_of(300, 41)
    x.learn(ids, 6)
    t0 = time.monotonic()
    with pytest.raises(Exception, match=r"card\(s\) \[4\]"):
        x.ask(ids, 6, judged=False)
    assert time.monotonic() - t0 < MOST and x.pipe.reports[0].lost == (4,) and x.pipe.room[-1] is False
    cards.as_before(but=(4,))


def test_the_server_ends_in_the_middle(server, cards):
    """A partner's process is told to end while its card computes: it gives everything back first, and the host does not wait for its next word."""
    x = server(width=76)
    end = f"{cards.path['script']}.end-2"
    cards.script(["computed", 2, None, 0, "sleep", 0.8])
    t = threading.Timer(0.5, lambda: open(end, "w").close())
    ask = x.pipe.line.prompt
    x.pipe.line.prompt = lambda *a, **k: (t.start(), ask(*a, **k))[1]
    try:
        _c, said, took = asked(x, text_of(300, 42), 6)
        assert len(said) == 6 and len(x.pipe.failed) == 1 and took < MOST, (x.pipe.failed, took)
        cards.as_before(), x.pipe.as_before()
    finally:
        t.join()
        cards.procs[2].join(5)
        os.path.exists(end) and os.unlink(end)


@pytest.mark.parametrize("seed", range(4))
def test_copies_that_are_late(server, cards, seed):
    """A card gives a prompt up while its neighbour still copies into its room: the room is not given back before that copy is out (``Lane.whole``: a byte that comes later is found), and the next prompt begins at once. (The time is a part's, a piece has some eight.)"""
    x = server(width=100)
    cards.script(["copy", (3, 0, 4, 0)[seed], None, (0, 0, 1, 1)[seed], "sleep", 0.15], ["computed", (1, 3, 2, 4)[seed], None, None, "oom"])
    _c, said, took = asked(x, text_of(300, 43 + seed), 6)
    assert len(said) == 6 and len(x.pipe.failed) == 1 and took < MOST
    goes_on(x, cards)


def test_other_bytes_on_the_last_way(server, cards):
    """What comes into the prompt's last segment is not what was sent, and the card there looks at it late: the state does not move on behind that piece."""
    if cards.station is None:
        pytest.skip("the played links do not compare")
    x = server(width=100)
    cards.script(["spoil", 2, None, None, "", 0.0], ["looked", 0, None, len(W.cut_of()) - 2, "", 2.0])
    _c, said, took = asked(x, text_of(300, 70), 6)
    assert took > 2.0, "nobody has looked late"
    assert len(said) == 6 and len(x.pipe.failed) == 1 and "other bytes" in x.pipe.failed[0] and x.pipe.line.count["pieces"] == 0, (x.pipe.failed, x.pipe.line.count)
    cards.as_before(), x.pipe.as_before()


def test_whoever_asked_goes_in_the_middle(server, cards):
    """Between two steps of the host's the prompt is given up, without a word of blame: every card is as it was, and the next prompt goes through the pipeline."""
    x = server(width=76)
    x.pipe.leaves_at = time.monotonic() + 0.6
    cards.script(["computed", 1, None, None, "sleep", 0.4])
    ids = text_of(300, 60)
    x.ask(ids, 4, pieces=(76,), leaves=1, judged=False)
    p = x.pipe
    assert p.pieces and not p.lead.off and p.lead.count["given up"] == 0 and p.line.count["pieces"] < len(p.pieces[0]), (p.failed, p.lead.count, p.line.count)
    cards.as_before(), p.as_before()
    p.leaves_at = None
    goes_on(x, cards)


@pytest.mark.parametrize("n", [30, 280])
def test_another_request_comes_in_the_middle(server, cards, n):
    """While the pieces of a prompt are on their way somebody else asks something, short or long. He waits until every card has given back what it had: neither a round of the first answer nor a pass of his meets a card that has
    not. Both answers are right (:func:`asked` compares them)."""
    x = server(width=76)
    p, waiting, seen, prompt, token = x.pipe, [], [], x.pipe.line.prompt, x.ahead.token

    def through_cards(order, st, feed, before, behind, gone):
        def over(piece):
            if piece.piece == 1:
                seen.append([int(cards.board.words[r][S.STATE]) for r in cards.ranks])
                waiting.append(text_of(n, 63))
            return behind(piece)

        return prompt(order, st, feed, before, over, gone)

    def rounds(*a):
        cards.as_before()
        return token(*a)

    p.line.prompt, x.ahead.token = through_cards, rounds
    _c, said, _t = asked(x, text_of(300, 62), 6)
    assert len(said) == 6 and len(waiting) == 1 and any(s != S.FREE for s in seen[0]), seen
    p.line.prompt = prompt
    _c, said, _t = asked(x, waiting[0], 6)
    assert len(said) == 6 and len(p.pieces) == 1 + (n > 200) and not p.failed
    cards.as_before(), p.as_before()


def test_a_card_that_loses_its_room(server, cards):
    """Its experts do not come home: no round may follow on it. The host does not go on as if nothing were."""
    x = server(width=76)
    cards.script(["give back", 2, None, None, "the drive is gone"])
    ids = text_of(300, 61)
    x.learn(ids, 4)
    with pytest.raises(Exception, match=r"card\(s\) \[2\]"):
        x.ask(ids, 4, judged=False)
    assert x.pipe.reports[0].lost == (2,) and x.pipe.room[-1] is False
    cards.script()
    cards.procs[2].kill(), cards.procs[2].join(5)            # (the server ends with it; the next test gets a new one)


@pytest.mark.parametrize("card", [2, 0])
def test_the_experts_that_had_moved_in_do_not_go_home(server, cards, card):
    """The prompt is through, and then the exchange cannot be undone: experts of other blocks stand in the memory all cards read. The room does come back, but no token may follow."""
    if not card and os.environ["FLLIPER_FORMHP_PD_STAY"] == "1":
        pytest.skip("where experts stay for a prompt nobody moves in on the host's card")
    x = server(width=76)
    cards.script(["nobody goes home", card, None, None, ""])
    ids = text_of(300, 61)
    x.learn(ids, 4)
    with pytest.raises(Exception, match=r"card\(s\) \[2\]" if card else "the host's card: those who lived here"):
        x.ask(ids, 4, judged=False)
    assert x.pipe.room[-1] is False and not card or 2 in {*x.pipe.reports[0].silent, *x.pipe.reports[0].lost}
    cards.script()
    if card:
        cards.procs[2].kill(), cards.procs[2].join(5)        # (the server ends with it; the next test gets a new one)
