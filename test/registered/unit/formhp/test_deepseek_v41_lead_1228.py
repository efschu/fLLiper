# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's long prompts through all cards, as the server runs them (``deepseek_v41_pd.Lead``, ``deepseek_v41_server._all_cards``): a whole conversation on a small random model on the CPU. The partner cards are
threads with the service, the stage and the supply of the real ones; what goes from card to card lies in a file (``pd_stage_toy_1228``).

What a prompt leaves is held to the bit against the same pieces all computed on the host's card (a cut of one segment): what goes from card to card, and who computes what when, changes nothing. How far streams of 16 bits
are from today's says ``test_deepseek_v41_stage_1228``."""

import contextlib
import logging
import sys
import threading
import time
import types

import pytest
import test_deepseek_v41_ahead_1227 as AH
import torch
from test_deepseek_v41_keep_1227 import chat, text_of  # noqa: F401
from test_deepseek_v41_pd_1228 import Store, wide  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, small, torch_forms  # noqa: F401
from test_formhp_pd_line_1228 import Link as HomeLink
from test_formhp_pd_line_1228 import host_links

import pd_stage_toy_1228 as T
from flliper.srt import formhp_pd_stage as S
from flliper.srt import formhp_pd_tools as TOOLS
from flliper.srt import formhp_pd_line as L
from flliper.srt.formhp_pd_line import Line
from flliper.srt.formhp_pd_supply import Supply
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_stage as ST

#: like the checkpoint: two window blocks, three sources with readers behind them, then the last source, and the upper blocks
SHAPE = dict(layers=15, ratios=(0, 0) + (2,) * 9 + (1,) * 4, kv_sources=(2, 5, 8, 11), index_sources=(2, 5, 8, 11, 13), candidate_layer=11)
CUT = "0:3 3:1 1:1 0:1 4:1 2:1 0:3"


@pytest.fixture(scope="module")
def toy():
    """The model of the tests before this one, with the checkpoint's order of blocks; Engram rows in front of a window block and of a source."""
    was, AH.small = AH.small, lambda kw: small({**SHAPE, **kw})
    try:
        return AH.make_toy((1, 8))
    finally:
        AH.small = was


class CardTools(T.Tools):
    """A partner card with the model's own stage; its links, script and log are the toy's."""

    def __init__(self, places, rank, script, text, seed):
        super().__init__(places, rank, script)
        self.text, self.seed, self.opened = text, seed, 0

    def room(self, order, blocks, *_alone):
        super().room(order, blocks)
        return [s for s, seg in enumerate(order.plan.cut) if seg.rank == self.rank]

    def inside(self, _room):
        return contextlib.nullcontext()

    def weights(self, order, blocks, room):
        c, text = self.text.cfg, self.text

        def bring(_blocks, _device, _place):
            own = D.V41Text(c, text.lin, text.get, ST._nobody, "cpu", None)
            own.back = text.back
            return own

        stage = ST.Stage(c, bring)
        stage.open(blocks, "cpu", None, order.pieces[-1][0] + order.pieces[-1][1])
        self.opened += 1
        return stage

    def supply(self, order, blocks, room):
        store = Store(self.text.cfg, 9)                      # (the same ways as on the host's card: in which order a sum is added is a block's, not a card's)
        with torch.inference_mode(False):                    # (the toy's loader writes tensors, the real one bytes at an address)
            store.open_ring(4)
        s = Supply(store, store.kernel, lambda _b: self.text.cfg.experts, 4, 2)
        s.close = lambda: None
        return s

    def leave(self):
        self.log.append("leave")


class Books:
    """What the host does around a prompt, in its order."""

    def __init__(self):
        self.said = []

    def open(self, prompt, tables):
        self.said.append(("open", prompt, tables))

    def shut(self):
        self.said.append("shut")


def standing(c, st):
    """Of a conversation behind a piece: everything that what follows reads."""
    out = {f"window {l}": w.clone() for l, w in enumerate(st.window) if w is not None}
    for s in c.kv_sources:
        n = st.pos // c.ratios[s]
        out.update({f"rows {s}": st.rows[s][:n].clone(), f"keys {s}": st.keys[s][:n].float().clone()} if n else {})
        out.update((f"open {s} {i}", t.clone()) for i, t in enumerate(st.open[s] or ()))
    out["ngram"] = st.ngram.clone()
    return out


def same(a, b):
    assert sorted(a) == sorted(b)
    for name in a:
        assert torch.equal(a[name], b[name]), name


@pytest.fixture
def piped(wide, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv(TOOLS.ENV, "2"), monkeypatch.setenv(TOOLS.ENV_CUT, CUT)
    monkeypatch.setattr(AH.Oracle, "targets", (12, 13, 14))  # (as the checkpoint's drafter: behind the blocks a pipeline runs through)
    monkeypatch.setattr(PD, "STEP", 2)
    HomeLink.late, HomeLink.most, HomeLink.on_way = 0.0, 0, []
    cards = []

    def make(rows=80, width=76, **kw):
        x = wide(rows, **kw)
        s, text = x.s, x.text
        path, places, script = str(tmp_path / f"board{len(cards)}"), str(tmp_path / f"places{len(cards)}"), str(tmp_path / f"script{len(cards)}")
        T.Places(places, 8)
        board = S.Board.create(path, 5)
        x.cards = [CardTools(places, r, script, text, r) for r in (1, 2, 3, 4)]
        services = [S.Service(path, t.rank, t).start() for t in x.cards]
        cards.extend(services)
        x.books, x.rest, x.stood, x.moved = Books(), [], {}, []
        store = Store(text.cfg, 9)
        store.bytes = (1, 1)
        kernel = type("Kernel", (), {"__call__": lambda self, *a: store.kernel(*a), "bytes": 0, **{n: (lambda self, *_a: None) for n in ("open", "close", "know", "forget")}})()

        x.here = types.SimpleNamespace(store=store, stay=lambda *a: x.moved.append(a[1:4]), done=lambda: x.moved.append("home"))

        def make_line():
            def links(order):
                while not x.line.stages.stands():            # (as in test_formhp_pd_line_1228)
                    time.sleep(1e-4)
                T.Tools(places, 0, script).room(order, ())
                return host_links(places, script, order)

            home = ST.Home(text)
            line = x.line = Line(home, S.Stages(board, x.rest.append), links, Supply(store, kernel, lambda _b: text.cfg.experts, 4, 2), seconds=20.0, packet=S._Packet)
            commit = home.commit

            def noted(st, p):
                commit(st, p)
                x.stood[st.pos] = standing(text.cfg, st)

            home.commit = noted
            return types.SimpleNamespace(line=line, depot=x.books, here=x.here, kernel=kernel, stages=line.stages, checkpoint="folder")

        monkeypatch.setattr(PD, "store_tables", lambda: "tables")
        s.middle.lead = x.lead = PD.Lead(s.middle, make_line)
        x.lead.most = x.lead.limit = width
        x.script = script
        return x

    yield make
    for c in cards:
        assert c.end(5.0)


def asks(x, ids, n=6, **k):
    x.learn(ids, n)
    x.stood = {}
    return x.ask(ids, n, judged=False, **k)


def test_a_conversation_through_all_cards(piped, monkeypatch):
    """A long prompt from its first token on, a short one, and a long one behind a beginning that is known: what stands behind every piece, what the prompt's end is made of and what is answered are what one card makes of
    it."""
    x = piped()
    monkeypatch.setenv(TOOLS.ENV_CUT, "0:11")
    one = piped()
    for turn, through in enumerate((1, 1, 2)):
        ids = text_of(300, 1) if turn == 0 else text_of(100, 50) if turn == 1 else ids + said + text_of(206, 7)
        got = []
        for y, cut in ((x, CUT), (one, "0:11")):
            monkeypatch.setenv(TOOLS.ENV_CUT, cut)
            cached, said = asks(y, ids, pieces=(60, 50, 40))
            assert not y.lead.off and y.lead.count["prompts"] == through and y.lead.count["given up"] == 0 and (cached > 90) == (turn == 2)
            got.append((cached, said))
        assert got[0] == got[1] and sorted(x.stood) == sorted(one.stood) and len(x.stood) == (4, 0, 3)[turn], sorted(x.stood)
        for pos in x.stood:
            same(x.stood[pos], one.stood[pos])
    assert all(t.opened == 2 for t in x.cards) and not any(t.opened for t in one.cards) and x.rest == [True, False] * 2
    assert x.books.said == [("open", 1, "tables"), "shut", ("open", 2, "tables"), "shut"]
    assert x.moved == [("tables", 4, "folder"), "home", ("tables", 3, "folder"), "home"]      # (experts move in on the host's card too, and go home behind every prompt)


def test_a_pass_of_a_prompt_through_all_cards_is_told_to_the_prices(piped):
    """The pass in which the whole prompt is computed, and those behind it that find their tokens computed (``deepseek_v41_pd.OTHER_PASSES``)."""
    from test_deepseek_v41_pd_1228 import told_to_the_prices

    x = piped()
    each = told_to_the_prices(x)
    asks(x, text_of(300, 1), pieces=(60, 50, 40))
    assert x.lead.count["prompts"] == 1 and not x.middle.count["pieces"] and len(each) == 4 and all(left == 0 and told > 0 for _n, left, told in each)


def test_a_prompt_through_all_cards_says_nothing_of_the_other_ways(piped, monkeypatch):
    """... and counts as one that went past them (``Paces.passed_over``). RED before where one pass of the runtime holds the whole prompt: the pipeline's time stood for that pass."""
    x, took = piped(), []
    p = x.middle.paces
    monkeypatch.setattr(p, "took", lambda *a, **k: took.append(a))
    for seed, pieces in ((1, (60, 50, 40)), (2, (300,))):
        asks(x, text_of(300, seed), pieces=pieces)
    assert x.lead.count["prompts"] == 2 and not x.lead.count["given up"] and not x.middle.count["pieces"] and not took, took
    assert [(p.left[w].gap, p.left[w].held) for w in ("cards", "pieces")] == [(2, 0)] * 2


def test_nothing_of_the_state_stands_in_the_pieces_memory(piped, monkeypatch):
    """The memory of the pieces goes back whole behind the prompt. One tensor of the state that was allocated in there keeps all of it (6 GiB that no expert finds, until the server ends): looked at when it goes back,
    behind a prompt that is through and behind one that broke off."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    x, inside, asked = piped(), [], []
    at = lambda t: t.untyped_storage().data_ptr()                                             # noqa: E731

    class Seen(TorchDispatchMode):                           # (what it has seen is kept: no address is given twice)
        def __torch_dispatch__(self, call, types, args=(), kwargs=None):
            out, had = call(*args, **(kwargs or {})), {at(t) for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
            inside.extend(t for t in tree_leaves(out) if isinstance(t, torch.Tensor) and at(t) not in had)
            return out

    @contextlib.contextmanager
    def own_memory(_m):
        with Seen():
            yield

    back = PD.Middle.give_back

    def give_back(m):
        st, there = m.st, {at(t) for t in inside}
        if there and st is not None and st.pos:
            kept = {**{f"window.{l}": w for l, w in enumerate(st.window)}, **{f"open.{s}": o for s, o in st.open.items()}, **{f"tapped.{l}": t for l, t in st.tapped.items()}, "rows": st.rows, "keys": st.keys, "ngram": st.ngram}
            asked.append((st.pos, [n for n, v in kept.items() if any(isinstance(t, torch.Tensor) and at(t) in there for t in tree_leaves(v))]))
        inside.clear()
        back(m)

    monkeypatch.setattr(PD.Middle, "own_memory", own_memory), monkeypatch.setattr(PD.Middle, "give_back", give_back)
    asks(x, text_of(300, 1))
    assert asked and asked[0][0] == 300 and not any(names for _pos, names in asked), asked
    asked.clear()
    commit = x.line.home.commit

    def fails(st, p):
        if p.piece == 2:
            raise RuntimeError("a fault of the card")
        commit(st, p)

    x.line.home.commit = fails
    asks(x, text_of(304, 5))
    assert asked and 0 < asked[0][0] < 304 and not any(names for _pos, names in asked), asked


def test_the_end_of_a_prompt_waits_for_memory(piped, monkeypatch, caplog):
    """The state stands behind the prompt when its last rows are copied out of the pieces' memory. The card has none for that: they wait in RAM until the pieces' memory has gone, and what is answered is the same."""
    ids, tail, asked, got = text_of(300, 3), ST.Home.tail, [], []

    def once(self, on):
        asked.append(None)
        if len(asked) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 200.00 MiB")
        out = tail(self, on)
        asked[-1] = [t.clone() for t in out[0]]
        return out

    monkeypatch.setattr(ST.Home, "tail", once)
    with caplog.at_level(logging.WARNING):
        for x in (piped(), piped()):
            got.append(asks(x, ids, pieces=(60, 50, 40)))
            assert x.lead.count["prompts"] == 1 and x.lead.count["given up"] == 0 and x.middle.count["pieces"] == 0
    assert len(asked) == 3 and "waits in RAM" in caplog.text and got[0] == got[1] and all(torch.equal(a, b) for a, b in zip(asked[0], asked[2]))


def test_the_blocks_above_fail_behind_a_prompt_through_all_cards(piped, monkeypatch):
    """The last piece is through and its windows stand; the blocks above have no memory. The keeper has nothing by then that would set the conversation back over these windows, and the runtime, which asks for the same pass
    again, gets the right answer or none, with a reason."""
    ids, x, one, said, n = text_of(300, 3), piped(), piped(), None, [0]
    real, read = x.text.rest, x._read
    right = asks(one, ids, pieces=(60, 50, 40))[1]

    def fails(*a):
        n[0] += 1
        k, st = x.keeper, x.middle.st
        assert (k.was is None or k.was[0] is not st) and st.pos == len(ids)
        if n[0] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 200.00 MiB")
        return real(*a)

    def again(*a):
        try:
            return read(*a)
        except torch.OutOfMemoryError:
            return read(*a)

    monkeypatch.setattr(x.text, "rest", fails), monkeypatch.setattr(x, "_read", again)
    try:
        _cached, said = asks(x, ids, pieces=(60, 50, 40))
    except RuntimeError as exc:
        assert any(why in str(exc) for why in ("nobody has its last row", "nothing is kept there", "continues at position")), exc
    assert n[0] >= 1 and x.lead.count["prompts"] >= 1 and (said is None or said == right)


def test_every_piece_tells_the_watchers_that_the_forward_goes_on(piped, monkeypatch):
    """One forward computes the whole prompt, through all cards or in the host's own pieces; the scheduler counts it once."""
    from flliper.srt import formhp_goes_on as GO

    x, was = piped(), GO.count()
    x.learn(text_of(300, 3), 2)
    x.stood, was = {}, GO.count()
    x.ask(text_of(300, 3), 2, judged=False)
    assert x.lead.count["prompts"] == 1 and GO.count() - was == len(x.stood) == 4 and GO.last() > 0 and GO.how_far() == (x.req.rid, 300, 300)
    monkeypatch.setenv(TOOLS.ENV, "0")
    was, had = GO.count(), x.middle.count["pieces"]
    x.ask(text_of(300, 4), 2, judged=False)
    assert GO.count() - was == x.middle.count["pieces"] - had > 1 and GO.how_far() == (x.req.rid, 300, 300)


class Exchange:
    """The exchange of experts between the cards as a prompt finds it (``formhp_bufswap_exec.BufSwapHost`` and the steps of ``CascadeSwapDriver``): groups under way, which land while the partner cards' ring says idle, and
    a switch that is published, whose rows are free in the tables only until its job has gone through two steps. Whoever does not hold it has it begin more of both, in a round and in a pass."""

    def __init__(self, monkeypatch, never=False, latched=False):
        from flliper.srt import formhp_peerwake as PW
        from flliper.srt import formhp_pf2b_boot as boot

        self.flights, self.switched, self.held, self.begun, self.never, self.latched, self.idle, self.left, self.asked = [], [], None, 0, never, latched, False, 0, []
        self.drv = types.SimpleNamespace(_bufswap=self, job=None, idle_tick=self.step)
        monkeypatch.setattr(boot, "host_cascade", lambda: self.drv)
        monkeypatch.setattr(PW, "ring_idle", lambda: setattr(self, "idle", True)), monkeypatch.setattr(PW, "ring_busy", lambda: setattr(self, "idle", False))

    def goes_on(self):
        if self.held is None:
            self.begun, self.left, self.drv.job = self.begun + 1, 2, object()
            self.flights.extend("ab"), self.switched.append("c")

    def hold_for_pf2b(self, on, why=""):
        self.held = why if on else None

    def idle_for_pf2b(self):
        return not self.flights and not self.switched

    def busy(self):
        return {0: {1}} if self.flights or self.switched else {}

    def collect(self):
        return []

    def step(self, running=False, safe=False):
        assert not running and safe
        if self.drv.job is not None:
            self.left -= int(self.idle and not self.never)
            self.drv.job = self.drv.job if self.left > 0 else None
        elif not self.latched:                               # (the driver has something else first for as long as nothing of its own is open)
            self.tick()

    def tick(self):
        assert self.held is not None, "a step of the exchange while it is not held begins something new"
        if self.drv.job is None:
            self.switched = []
            del self.flights[: int(self.idle and not self.never)]


@pytest.fixture
def launched(monkeypatch):
    """The scheduler's last step in front of everything it launches (``formhp_scheduler_hooks.handback_pre_run``), and an exchange that uses every round and every pass."""
    def make(x, **kw):
        ex, read, step, token = Exchange(monkeypatch, **kw), x._read, x._step, x.ahead.token

        def pass_(req, *a):
            x.s.pass_ready([req])
            ex.asked.append((ex.held is not None, ex.idle_for_pf2b() and ex.drv.job is None, ex.idle))
            out = read(req, *a)
            ex.goes_on()
            return out

        def round_(fn):
            def launch(*a):
                x.s.pass_ready(())
                assert ex.held is None                       # (a round runs with the exchange at work)
                ex.goes_on()
                return fn(*a)
            return launch

        monkeypatch.setattr(x, "_read", pass_), monkeypatch.setattr(x, "_step", round_(step)), monkeypatch.setattr(x.ahead, "token", round_(token))
        return ex

    return make


@pytest.mark.parametrize("latched", [False, True])
def test_a_long_prompt_right_behind_another_answer(piped, launched, caplog, latched):
    """The other answer's last round leaves groups under way and a switch that is published, both at once. The prompt goes through all cards all the same, with its first pass. RED before: it was refused in front of every
    pass, and the passes in between began more."""
    ids, x, one = text_of(300, 7), piped(), piped()
    right = asks(one, ids, pieces=(60, 50, 40))[1]
    ex = launched(x, latched=latched)
    asks(x, text_of(30, 1), 5)
    assert ex.flights and ex.switched and ex.drv.job is not None and ex.begun >= 5 and not x.lead.count["prompts"]
    ex.asked.clear()
    with caplog.at_level(logging.INFO):
        _cached, said = asks(x, ids, pieces=(60, 50, 40))
    assert said == right and x.lead.count == {"prompts": 1, "tokens": len(ids), "given up": 0}
    assert ex.asked[0] == (True, True, False)                # (held, at rest, and the cards told that the host is at work again)
    assert "the exchange between the cards is at rest" in caplog.text and "not now" not in caplog.text
    assert ex.held is None and ex.begun >= 10                # (behind the prompt it goes on)


def test_an_exchange_that_does_not_come_to_rest_costs_no_narrow_pass(piped, launched, monkeypatch, caplog):
    """A card owes its answer for good. The prompt goes in wide pieces of the host's card, although passes with the partner cards are thought to be as fast; the reason is said; nobody waits more than twice; nothing new
    is begun while it is read; and behind it the exchange goes on."""
    from flliper.srt import formhp_pd_room as R

    monkeypatch.setattr(R, "REST_S", 0.05), monkeypatch.setenv("FLLIPER_FORMHP_PF2B_BUFSWAP_DRAIN_MS", "5")
    ids, x, one = text_of(300, 8), piped(), piped()
    right = asks(one, ids, pieces=(60, 50, 40))[1]
    monkeypatch.setenv(PD.ENV, "1"), monkeypatch.setattr(x.middle.paces, "ever", lambda *a, **k: 0.0)
    ex = launched(x, never=True)
    asks(x, text_of(30, 1), 5)
    x.learn(ids, 2)
    begun, x.theirs[:] = ex.begun, []
    waited, rest = [], R.host_rest
    monkeypatch.setattr(R, "host_rest", lambda drv, seconds: (waited.append(seconds), rest(drv, seconds))[1])
    with caplog.at_level(logging.INFO):
        _cached, said = x.ask(ids, 2, judged=False, pieces=(60, 50, 40))
    narrow = [n for _at, n, wide_ in x.theirs if not wide_ and n > 1]
    assert said == right[:2] and x.lead.count["tokens"] == 0 and x.lead.off == "" and not narrow, x.theirs
    assert waited[:2] == [0.05, 0.05] and not any(waited[2:]) and ex.begun <= begun + 2                                    # (the pass that has just been read, and the round behind the prompt)
    assert "did not come to rest" in caplog.text and "group(s) under way" in caplog.text and "goes on in wide pieces" in caplog.text
    asks(x, text_of(20, 2), 3)
    assert ex.held is None


def test_whoever_goes_away_leaves_no_exchange_that_stands_still(piped, launched, monkeypatch):
    """The prompt has been refused once and is gone in front of its second pass: whatever the scheduler launches next, the exchange goes on."""
    from flliper.srt import formhp_pd_room as R

    monkeypatch.setattr(R, "REST_S", 0.02), monkeypatch.setenv("FLLIPER_FORMHP_PF2B_BUFSWAP_DRAIN_MS", "5")
    x = piped()
    ex = launched(x, never=True)
    asks(x, text_of(30, 1), 3)
    req = types.SimpleNamespace(extend_range=types.SimpleNamespace(start=0, end=60), origin_input_ids=text_of(300, 9))
    x.s.pass_ready([req])
    assert ex.held is not None and x.lead.holds
    x.s.pass_ready(())
    assert ex.held is None and not x.lead.holds
    x.s.pass_ready([req])
    short = types.SimpleNamespace(extend_range=types.SimpleNamespace(start=0, end=20), origin_input_ids=text_of(20, 9))
    x.s.pass_ready([short])
    assert ex.held is None and not x.lead.holds
    short.output_ids = text_of(280, 10)                      # (a short question whose long answer had to wait and is read anew goes through all cards)
    x.s.pass_ready([short])
    assert ex.held is not None and x.lead.holds
    x.s.pass_ready(())
    assert ex.held is None and not x.lead.holds
    waited, rest = [], R.host_rest
    monkeypatch.setattr(R, "host_rest", lambda drv, seconds: (waited.append(seconds), rest(drv, seconds))[1])
    for _ in range(3):
        x.s.pass_ready([req])
    assert waited == [0.02, 0.02, 0.0]                       # (twice for a prompt, then it is only looked at)
    x.s.pass_ready(()), x.s.pass_ready([req])
    assert waited[3:] == [0.02]                              # (another one of the same length is waited for again)
    x.lead.runs = True                                       # (a prompt is computed beside the scheduler's loop, which goes on asking)
    x.s.pass_ready(())
    assert ex.held is not None and x.lead.holds
    x.lead.runs = False
    x.s.pass_ready(())
    assert ex.held is None


def test_a_host_card_that_loses_experts_ends_the_server(piped):
    from flliper.srt.formhp_pd_line import CardLost
    from flliper.srt.formhp_pd_place import NotBack

    x = piped()

    def done():
        raise NotBack("3 experts are not where they were")

    x.here.done = done
    with pytest.raises(CardLost, match="3 experts"):
        asks(x, text_of(300, 1))
    assert x.books.said[-1] == "shut"


@pytest.mark.parametrize("rank, block", [(3, 3), (1, 4), (4, 6), (2, 7)])
def test_a_card_that_fails_does_not_cost_the_answer(piped, rank, block, caplog, monkeypatch):
    """The prompt goes on in the host's own pieces from the last whole one, which stands as if nothing had happened, and the next prompts go that way altogether."""
    x = piped()
    tools = next(t for t in x.cards if t.rank == rank)
    plain, seen = tools.weights, []

    def weights(order, blocks, room):
        assert block in blocks
        stage = plain(order, blocks, room)
        run = stage.run

        def fails(seg, p, parts, supply):
            seen.append(p.piece)
            if p.piece == 2:
                raise RuntimeError("a fault of the card")
            return run(seg, p, parts, supply)

        stage.run = fails
        return stage

    tools.weights = weights
    ids = text_of(304, 3)
    with caplog.at_level(logging.WARNING):
        asks(x, ids, pieces=(60, 50))
    assert seen[-1] == 2 and x.lead.off and "a fault of the card" in x.lead.off and x.middle.count["pieces"] > 0
    monkeypatch.setenv(TOOLS.ENV_CUT, "0:11")
    one = piped()
    asks(one, ids)
    assert set(x.stood) <= set(one.stood) and len(x.stood) <= 2
    for pos in x.stood:
        same(x.stood[pos], one.stood[pos])
    asks(x, text_of(300, 8), 5)
    assert x.lead.count["prompts"] == 1 and x.rest == [True, False]


def test_five_slow_prompts_in_a_row_and_the_pipeline_rests(caplog):
    """One of them costs the pipeline nothing: the prompt goes on in this card's own pieces, as wide as before, and the next one may be tried. Five in a row and it rests, twice as long when the prompt behind the rest is given
    up as well, ten minutes at the most; one that is through and all is as it was. MUTANTS: counted since the start (it rests after some days, though nearly every prompt was through); off until the next start."""
    from flliper.srt.formhp_pd_line import LineFailed

    slow, now = [True], [1000.0]

    def run(*_a):
        if slow[0]:
            raise LineFailed("card 3: piece 0, block 3: not done after 10.0 s", False, True)
        return "the tail"

    lead = types.SimpleNamespace(count={"prompts": 0, "tokens": 0, "given up": 0}, in_a_row=0, m=types.SimpleNamespace(give_back=lambda: None), host=object(), _run=run, most=102, limit=102, off="",
                                 clock=lambda: now[0], until=0.0, rest=0.0, narrow=0.0, whose="rid", quit=None)
    order, st = types.SimpleNamespace(width=102, pieces=((0, 102, 0),)), types.SimpleNamespace(pos=0)
    ask = lambda: PD.Lead._all_of_it(lead, order, st, None, None, None, None, [False])                                 # noqa: E731
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            slow[0] = True
            assert [ask() for _ in range(PD.SLOW - 1)] == [False] * 4 and lead.in_a_row == 4 and not lead.until
            slow[0] = False
            assert ask() is True and lead.in_a_row == 0
        slow[0] = True
        assert [(ask(), lead.until) for _ in range(5)] == [(False, 0.0)] * 4 + [(False, 1060.0)]
        for rest in (120.0, 240.0, 480.0, 600.0, 600.0):
            now[0] = lead.until
            assert ask() is False and lead.until == now[0] + rest
        assert not lead.off and lead.most == 102 and lead.quit == (102, "rid", 0)
        slow[0], now[0] = False, lead.until
        assert ask() is True and (lead.in_a_row, lead.rest) == (0, 0.0)
        slow[0] = True
        assert [ask() for _ in range(5)] == [False] * 5 and lead.until == now[0] + 60.0
    assert lead.count == {"prompts": 31, "tokens": 408, "given up": 27} and "5 in a row, 17 of 20 since the start" in caplog.text and "no prompt is tried for 120 s" in caplog.text


def test_a_prompt_that_was_given_up_is_not_tried_again(piped, caplog):
    """A card without room for a prompt has none a pass later: every try cost a second and more, and five tries of one prompt were five prompts in a row, behind which no other one was asked about for as long as the server ran.
    The log has a line for it and no stack: nothing is broken. MUTANT (no word of whose prompt it was): the prompt is tried in front of every pass, or another one as long is not tried either."""
    from flliper.srt.formhp_pd_room import RoomRefused

    x, asked = piped(width=80), []
    tools = x.cards[0]

    def refuse(order, blocks, *_a):
        asked.append(order.prompt)
        raise RoomRefused("9059 MiB do not fit")

    room, tools.room = tools.room, refuse
    with caplog.at_level(logging.INFO):
        asks(x, text_of(304, 1), pieces=(60, 50, 40))
    assert "has no room for prompt 1: 9059 MiB do not fit" in caplog.text and not [r for r in caplog.records if r.exc_info]
    assert len(asked) == 1 and x.lead.count["given up"] == x.lead.in_a_row == 1 and not x.lead.off
    whose = x.lead.quit[1]
    assert whose is not None and x.lead.quit == (304, whose, 0)
    a, b = (types.SimpleNamespace(rid=r) for r in (whose, "another"))
    assert [x.lead.order(at, 304, req=a) for at in (0, 60, 110)] == [None] * 3 and x.lead.order(0, 304, req=b) is not None and x.lead.order(0, 306, req=a) is not None
    tools.room = room
    asks(x, text_of(304, 2))
    assert x.lead.count["tokens"] == 304 and x.lead.in_a_row == 0


@pytest.fixture
def carded(monkeypatch):
    """A middle on a card, as far as its memory goes: ``did`` = what was asked of torch, in order; ``stream`` = the one that computes; a pool holds what ``segs`` says."""
    from flliper.srt import formhp_pf_overlap, formhp_pfpool

    x = types.SimpleNamespace(did=[], stream=types.SimpleNamespace(cuda_stream=7, synchronize=lambda: None))
    pool = lambda: x.did.append("a pool") or types.SimpleNamespace(segs=[], bytes=5252 << 20)                            # noqa: E731
    monkeypatch.setattr(torch.cuda, "MemPool", pool), monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: x.stream), monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda _pool, _card: (x.did.append("in it"), contextlib.nullcontext())[1])
    monkeypatch.setattr(formhp_pf_overlap, "_prewarm_thread", lambda card, s: x.did.append(("cuBLAS", card, s.cuda_stream)) or {"ws_mib": 8.125, "drv_mib": 0.0, "ms": 1.0})
    monkeypatch.setattr(formhp_pfpool, "_pool_snapshot", lambda p: p.segs), monkeypatch.setattr(formhp_pfpool, "_pool_bytes", lambda p: p.bytes)
    x.m = object.__new__(PD.Middle)
    x.m.__dict__.update(card="cuda:0", pool=None, _left=[], _blas=set(), supply=None, req=None, count={}, _book=lambda _n: None)
    return x


def test_cublas_has_its_memory_before_the_pieces_have_theirs(carded):
    """What the first product of a thread on a stream gets it keeps for good. MUTANTS: behind the pool (it stands in the pieces' memory, which cannot go back); once a server (another stream, or another thread, gets its own)."""
    x, m = carded, carded.m

    def prompt():
        x.did.clear()
        with m.own_memory():
            pass
        with m.own_memory():
            pass
        m.give_back()
        assert m.pool is None and not m._left
        return list(x.did)

    assert prompt() == [("cuBLAS", 0, 7), "a pool", "in it", "in it"]
    assert prompt() == ["a pool", "in it", "in it"]
    x.stream.cuda_stream = 9
    assert prompt() == [("cuBLAS", 0, 9), "a pool", "in it", "in it"] and prompt() == ["a pool", "in it", "in it"]
    got = []
    other = threading.Thread(target=lambda: got.append(prompt()))
    other.start(), other.join()
    assert got == [[("cuBLAS", 0, 9), "a pool", "in it", "in it"]]
    assert not torch.backends.cuda.is_built() or hasattr(torch._C, "_cuda_getCurrentBlasHandle")                          # (what the real one asks for it with: this torch has it)


def test_what_stands_in_the_pieces_memory_is_named_and_never_becomes_more(carded, caplog):
    """5 252 MiB stayed with 8 of them behind a prompt that was given up, and nobody could say whose. The next prompt is computed in the very same memory. MUTANT (a new pool beside it): the card has room for two of them."""
    x, m = carded, carded.m
    with m.own_memory():
        m.pool.segs = [{"blocks": [{"state": "inactive", "size": 5 << 30}, {"state": "active_allocated", "size": 8 << 20, "requested_size": 8519680}, {"state": "active_allocated", "size": 4096, "requested_size": 4000,
                                                                                                                                                     "frames": [{"filename": "/a/who.py", "line": 7, "name": "keeps"}]}]}]
    stuck = m.pool
    with caplog.at_level(logging.WARNING):
        m.give_back()
    assert "for the next one: 5252 MiB, 2 block(s): 8519680 B (as much as cuBLAS gets), 4000 B by who.py:7 keeps" in caplog.text
    assert m.pool is None and m._left == [stuck] and m._pool_bytes() == 5252 << 20 and m.nothing_left() == 1
    x.did.clear()
    with m.own_memory():
        assert m.pool is stuck and x.did == ["in it"] and not m._left
    m.give_back()
    assert m._left == [stuck]
    stuck.segs = []
    assert m.nothing_left() == 0 and m._pool_bytes() == 0
    stuck.segs = None                                        # (a snapshot nobody can read is no reason for a prompt to fail)
    assert "cannot be read" in PD.Middle._stands(stuck)


def test_a_card_says_how_wide_a_piece_may_be_however_long_its_reasons_are(piped):
    """127 tokens of 29 311 were too many, and the card said so behind 300 characters of layers it had to leave out: the host read the first 250. RED before: the next prompt came as wide as this one."""
    from flliper.srt.formhp_pd_room import RoomRefused

    x = piped(width=152)
    tools = x.cards[1]

    def refuse(order, blocks, *_a):
        if order.width > 102:
            raise RoomRefused(f"9059 MiB do not fit; left out: {({l: 'a landed expert waits for his switch' for l in range(20, 40)})}; 102 tokens would fit", 102)
        return CardTools.room(tools, order, blocks)

    tools.room = refuse
    asks(x, text_of(304, 5))
    assert x.lead.most == 102 and not x.lead.off and x.lead.count["given up"] == 1
    asks(x, text_of(304, 6))
    assert x.lead.count == {"prompts": 2, "tokens": 304, "given up": 1}


@pytest.mark.parametrize("why, off", [(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), False), (RuntimeError("a fault of the program"), True)])
def test_no_memory_for_this_card_s_own_part_is_no_defect(piped, monkeypatch, why, off):
    """Its ring and its tables are made in front of the line. RED before: the pipeline was off until the next start, whatever it was."""
    x = piped(width=152)                                     # (three quarters of it still hold the prompt's end, 69 tokens that have to lie in one piece)

    def fails(*_a):
        raise why

    run = PD.Lead._run
    monkeypatch.setattr(PD.Lead, "_run", fails)
    asks(x, text_of(304, 1))
    assert bool(x.lead.off) == off and x.lead.count["given up"] == 1 and x.lead.most == (152 if off else 114)
    monkeypatch.setattr(PD.Lead, "_run", run)
    asks(x, text_of(304, 2))
    assert (x.lead.count["tokens"] == 304) != off


def test_narrow_pieces_are_not_for_good(reckons):
    """A card had no room, and the next pieces are narrow. In such pieces the line is the slower way for every prompt, so none went through it, and only one that did made them wider: the pipeline was off without a word. MUTANT
    (wider behind a prompt that is through, not otherwise): nobody goes through all cards an hour later either."""
    now = [1000.0]
    reckons.clock = lambda: now[0]
    assert reckons.order(0, 357503) is not None
    reckons.most, reckons.narrow = 6144, 1060.0
    assert reckons.order(0, 357503) is None
    now[0] = 1060.0
    assert reckons.order(0, 357503) is not None and reckons.most == reckons.limit


def test_while_it_rests_no_prompt_is_asked_about(reckons):
    now = [1000.0]
    reckons.clock, reckons.until = lambda: now[0], 1060.0
    assert reckons.order(0, 357503) is None
    now[0] = 1060.0
    assert reckons.order(0, 357503) is not None


def test_a_card_without_room_gets_narrower_pieces(piped):
    x = piped(width=152)
    tools = x.cards[1]

    def refuse(order, blocks, *_a):
        if order.width > 102:
            raise S.StageRefused("4096 MiB do not fit; 102 tokens would fit")
        return CardTools.room(tools, order, blocks)

    tools.room = refuse
    asks(x, text_of(304, 5))
    assert x.lead.most == 102 and not x.lead.off and x.lead.count["given up"] == 1 and x.middle.count["pieces"] > 0
    asks(x, text_of(304, 6))
    assert x.lead.count == {"prompts": 2, "tokens": 304, "given up": 1}


def test_a_prompt_that_is_given_up_under_way(piped, monkeypatch):
    """The scheduler's own thread computes it: the client's word is found in the intake between two steps, and stays there for the scheduler. No defect: the next long prompt goes through all cards again."""
    from flliper.srt import formhp_pd_line as L
    from flliper.srt import formhp_scheduler_hooks as HK
    from flliper.srt.managers.io_struct import AbortReq

    monkeypatch.setattr(L, "ASK_S", 0.0)
    x, came = piped(), []
    receiver = types.SimpleNamespace(look_ahead=lambda: list(came))
    monkeypatch.setitem(HK.INTAKE, "receiver", receiver)
    commit = x.lead.make

    def make():
        host = commit()
        done = host.line.home.commit

        def then(st, p):
            done(st, p)
            if p.piece == 1:
                came.append(AbortReq(rid=x.req.rid))

        host.line.home.commit = then
        return host

    x.lead.make = make
    asks(x, text_of(300, 1))
    assert x.lead.count == {"prompts": 1, "tokens": 0, "given up": 0} and not x.lead.off and len(x.stood) == 2 and len(came) == 1
    came.clear()
    x.line.home.commit = lambda st, p, c=ST.Home.commit: c(x.line.home, st, p)
    asks(x, text_of(300, 2))
    assert x.lead.count["tokens"] == 300 and x.rest == [True, False] * 2


def test_which_prompts_go_through_all_cards(piped, monkeypatch):
    x = piped(width=80)
    lead, owed = x.lead, x.text.owed(x.middle.last)
    assert owed == 69
    o = lead.order(0, 400)
    assert [n for _a, n, _t in o.pieces] == [80] * 5 and o.pieces[-1][2] == owed and o.width == 80 and o.prompt == 1 and TOOLS.cut_text(o.plan.cut) == CUT
    assert o.plan.parts["place"] == 1.0 and S.order_of(S.order_text(o)).plan.parts["place"] == 1.0
    monkeypatch.setenv("FLLIPER_FORMHP_PD_PLACE", "0")
    assert lead.order(0, 400).plan.parts["place"] == 0.0
    assert lead.order(0, 400).prompt == 3                                                     # (every order has a number of its own)
    assert lead.order(1, 401) is None and lead.order(0, 80) is None                           # a place inside a group; a single piece
    monkeypatch.setenv(TOOLS.ENV, "1")
    assert lead.order(0, 160) is None and lead.order(0, 400) is not None                      # (not in fewer than three pieces; where the times cannot be reckoned it is taken)
    monkeypatch.setenv(TOOLS.ENV, "0")
    assert lead.order(0, 400) is None
    monkeypatch.setenv(TOOLS.ENV, "2"), monkeypatch.setenv(TOOLS.ENV_CUT, "0:3 1:2")
    with pytest.raises(ValueError):
        lead.order(0, 400)
    monkeypatch.setenv(TOOLS.ENV, "2"), monkeypatch.setenv(TOOLS.ENV_CUT, CUT)
    cards = types.SimpleNamespace(pipeline_rests=lambda: out[0])
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_cards", cards)
    for out in ([True], [False]):                            # (a partner card is out of the running server: the others compute the prompt the ordinary way)
        assert (lead.order(0, 400) is None) == out[0]
    lead.off = "a defect"
    assert lead.order(0, 400) is None


def checkpoint():
    """The sizes of the model that is served, without a weight of it."""
    c = small(dict(layers=40, hidden=5120, experts=384, top_k=6, head_dim=512, index_dim=128, index_topk=512, ratios=(0, 0) + (2,) * 18 + (1,) * 20, kv_sources=(2, 8, 14, 20), index_sources=(2, 8, 14, 20, 24, 28, 32, 36),
                   candidate_layer=20, engram_layers=(1, 14), window=128, max_positions=1 << 20))
    text = types.SimpleNamespace(cfg=c, back=8, owed=lambda l: 1 + 8 + (c.layers - l) * (c.window - 1))
    return PD.Middle(text, None, None, None, line=lambda: None)


def tables():
    """As in a server that has run for a while: of a block 19 experts on the 5090, 41 a 3080, 33 a V100, the others in RAM."""
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier

    row = [TIER_HOST] * 19 + [peer_tier(0)] * 41 + [peer_tier(1)] * 41 + [peer_tier(2)] * 33 + [peer_tier(3)] * 33
    return torch.tensor([row + [TIER_CPU] * (384 - len(row))] * 40), None, None


@pytest.fixture
def reckons(monkeypatch):
    """The lead of a server with the sizes and the rates of the real one."""
    monkeypatch.setenv(TOOLS.ENV, "1"), monkeypatch.setattr(PD, "store_tables", tables)
    for name in (TOOLS.ENV_CUT, TOOLS.ENV_ROWS, TOOLS.ENV_PLACES, "FLLIPER_FORMHP_PD_PLACE", "FLLIPER_PDV100_LOAD"):
        monkeypatch.delenv(name, raising=False)
    return checkpoint().lead


def test_the_reckoning_meets_what_was_measured(reckons, monkeypatch):
    """A prompt of 100 962 tokens in five pieces, nobody moved in for it: 22.4 s to the end of its lower blocks on the cards."""
    monkeypatch.setenv(TOOLS.ENV, "2"), monkeypatch.setenv(TOOLS.ENV_ROWS, "20480"), monkeypatch.setenv("FLLIPER_FORMHP_PD_PLACE", "0")
    o = reckons.order(0, 100962)
    even = reckons._plan(o.plan.cut, 20480, lambda asked: L.split(0, 100962, 20480, 2, 2549), 0, 100962, 0)
    assert even.parts["pieces"] == 5 and abs(even.seconds - 22.4) < 1.5 and o.plan.seconds <= even.seconds, (even, o.plan)


@pytest.mark.parametrize("place", ["0", "3"])
def test_a_prompt_goes_the_faster_way(reckons, monkeypatch, place):
    """By the server's own reckoning (FLLIPER_FORMHP_PD_LINE=1): what is short, or as fast on the host's card alone, does not go through all cards. Alone 100 962 tokens took 20.5 s to the first token, 150 902 29.5 and
    357 503 70.0, some 2.3 s of these before and behind the lower blocks."""
    monkeypatch.setenv("FLLIPER_FORMHP_PD_PLACE", place)
    for whole, alone in ((100962, 20.5), (150902, 29.5), (357503, 70.0)):
        assert abs(reckons._other(0, whole) - (alone - 2.3)) < 0.08 * alone, (whole, reckons._other(0, whole))
    said = {}
    for whole in (15000, 60000, 100000, 120000, 200000, 357503, 1000000):
        o = reckons.order(0, whole)
        monkeypatch.setenv(TOOLS.ENV, "2")
        all_cards = reckons.order(0, whole)
        monkeypatch.setenv(TOOLS.ENV, "1")
        said[whole] = o is not None, all_cards and round(all_cards.plan.seconds, 1), round(reckons._other(0, whole), 1)
        if all_cards is not None and len(all_cards.pieces) >= PD.LINE_PIECES:
            through = all_cards.plan.seconds * reckons.longer[len(all_cards.pieces) <= PD.FEW] + reckons._passed(whole)      # (and the runtime's passes behind it, which find their tokens computed)
            assert (o is not None) == (through < all_cards.plan.parts["other_s"]), said
    assert not said[15000][0] and not said[60000][0] and not said[100000][0] and said[357503][0] and said[1000000][0], said
    assert said[200000][0] == (place == "3"), said
    much = {"0": 0.95, "3": 0.88}[place]
    assert said[357503][1] < much * said[357503][2] and said[1000000][1] < much * said[1000000][2], said


@pytest.mark.parametrize("first, whole, width, k, took, home", [(0, 357503, 32504, 11, 48.6, 3560), (65004, 357503, 32504, 9, 41.1, 3525), (0, 99634, 19930, 5, 19.7, 3011), (0, 151053, 21582, 7, 27.8, 3027)])
def test_the_reckoning_meets_prompts_of_every_length(reckons, first, whole, width, k, took, home):
    """What prompts took through all cards by the first cut, with experts that move in: the whole of it, and the host's card a piece. A piece of 20 000 tokens takes that card nearly as long as one of 32 500, for as many
    experts come. RED before, when its time went by the tokens: 99 634 were reckoned at 17.0 s, and between 110 000 and 170 000 a prompt went through all cards where the host's card alone is as fast or faster. (151 053 took
    29.1: a card's first turn had something to compile, 1.4 s.)"""
    plan = reckons._plan(TOOLS.cut_of(PD.CUT), width, lambda asked: L.split(first, whole, width, 2, 2549), first, whole, 3)
    assert plan.parts["pieces"] == k and abs(plan.seconds / took - 1) < 0.05 and abs(1e3 * plan.parts["card0_s"] / home - 1) < 0.07, (plan.seconds, took, plan.parts)


def test_a_prompt_the_cards_are_no_faster_with_stays(reckons, monkeypatch):
    """99 707 tokens took 19.9 s through all cards and 18.2 on the host's card alone. What prompts take here moves that, for few pieces and for many by themselves."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    o, long = reckons.order(0, 99707), reckons.order(0, 357503)
    assert len(o.pieces) <= PD.FEW and o.plan.seconds > o.plan.parts["other_s"], (o.plan.seconds, o.plan.parts["other_s"])
    monkeypatch.setenv(TOOLS.ENV, "1")
    assert reckons.order(0, 99707) is None and reckons.order(0, 357503) is not None
    nothing = types.SimpleNamespace(ms={})
    for _ in range(4):
        reckons.learn(o, nothing, [], 0.7 * o.plan.seconds)
    assert reckons.longer[True] < 0.73 and reckons.longer[False] == 1.0 and reckons.order(0, 99707) is not None
    for _ in range(6):
        reckons.learn(long, nothing, [], 9.0 * long.plan.seconds)
    assert 1.45 < reckons.longer[False] <= 1.5 and reckons.order(0, 357503) is None


@pytest.fixture
def ggufs(monkeypatch):
    """... with GGUF experts, two pieces on a partner card (``scripts/serve``), and as many experts of a block on the cards as they had when it was measured."""
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier

    row = [TIER_HOST] * 48 + [peer_tier(0)] * 61 + [peer_tier(1)] * 61 + [peer_tier(2)] * 45 + [peer_tier(3)] * 45
    for name in (TOOLS.ENV_CUT, TOOLS.ENV_ROWS, "FLLIPER_FORMHP_PD_PLACE", "FLLIPER_PDV100_LOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(TOOLS.ENV, "1"), monkeypatch.setenv(TOOLS.ENV_PLACES, "2"), monkeypatch.setattr(PD.form, "gguf", lambda: True)
    monkeypatch.setenv(TOOLS.ENV_STAY, "0")                  # (they come with every piece: what was measured then)
    monkeypatch.setattr(PD, "store_tables", lambda: (torch.tensor([row + [TIER_CPU] * (384 - len(row))] * 40), None, None))
    return checkpoint().lead


@pytest.mark.parametrize("whole, width, took", [(102499, 8038, 15.9), (102472, 14852, 14.1), (226227, 8134, 35.0)])
def test_the_ordinary_way_beside_gguf_experts_starts_as_measured(ggufs, whole, width, took):
    """From the first pass to the end of the last one, the pauses between them included. MUTANT (the times of EXL3 experts): twice as long, and every long prompt goes through all cards."""
    assert abs(ggufs.m.paces.ever(whole, 0, width) / took - 1) < 0.06


def test_beside_gguf_experts_a_prompt_takes_the_way_that_was_faster(ggufs, monkeypatch):
    """102 499 tokens: 14.4 s through all cards and 14.1 in passes of 14 852 tokens, as the start script has them; 226 227 tokens: 28.3 s against 35.0 in passes of 8 134.
    (In passes of 8 038 the shorter one took as long as through all cards, 16.6 and 16.5 s to the first token: nothing is said about it.) In passes of 16 160 nobody has measured them: some 29 s by what passes that wide took, close enough for the first prompts to decide. By how wide the passes are, not by a number of tokens."""
    took, asked = {102499: 14.4, 226227: 28.3}, {}
    monkeypatch.setenv(TOOLS.ENV, "2")
    for whole, s in took.items():
        o = asked[whole] = ggufs.order(0, whole)
        assert abs(o.plan.seconds * ggufs.longer[len(o.pieces) <= PD.FEW] / s - 1) < 0.1, (whole, o.plan.seconds, len(o.pieces), TOOLS.cut_text(o.plan.cut))
    monkeypatch.setenv(TOOLS.ENV, "1")
    for whole, width, through in ((102499, 14852, False), (226227, 8134, True), (226227, 16160, True)):
        ggufs.comes(0, whole, None, width)
        assert (ggufs.next is not None) == through and ggufs.m.width == width, (whole, width, ggufs._other(0, whole))


def test_the_other_way_is_reckoned_in_passes_as_wide_as_this_prompt_s(ggufs):
    """MUTANT (by the last prompt's): one of 300 tokens went before, 102 499 in passes of 300 would take minutes, and they go through all cards."""
    ggufs.m.next_piece(0, 300, width=300)
    assert ggufs.m.width == 300 and ggufs.order(0, 102499) is not None
    ggufs.comes(0, 102499, None, 14852)
    assert ggufs.next is None


MIB = 1 << 20


@pytest.fixture
def staying(ggufs, monkeypatch):
    """... that stay on the cards for the length of a prompt: what the partner cards have to give is what they gave when it was measured, with their experts' way out and back through the RAM."""
    from flliper.srt import formhp_pd_room as R

    monkeypatch.delenv(TOOLS.ENV_STAY)
    stage = {f"{a}:{e}": ((316 + 144 + 128 + 280 + 108 * (e - a)) * MIB, 0.145 * MIB, 140.0, 700.0) for a in range(1, 20) for e in range(a + 1, min(19, a + 6) + 1)}
    ggufs.gives = {r: R.Gives([(n * MIB, n * MIB * 98 // 100)] * 20, 10_000 * MIB, stage) for r, n in {1: 468, 2: 468, 3: 361, 4: 361}.items()}
    monkeypatch.setattr(TOOLS, "gives", lambda r: ggufs.gives[r])
    monkeypatch.setattr(ggufs, "_keeps", lambda blocks, width, _room: 600 - (width - 12800) // 100), monkeypatch.setattr(ggufs, "_room_here", lambda: 6600 * MIB)
    ggufs.m.card = "a card"
    yield ggufs
    ggufs.m.card = None


def test_beside_experts_that_stay_the_line_is_planned_for_every_prompt(staying, monkeypatch):
    """No cut made by hand, a width of its own, and through all cards wherever that was the slower way before."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    for whole, most in ((102499, 13.5), (226227, 24.5)):
        o = staying.order(0, whole)
        kept = {r: o.plan.parts[f"kept{r}"] for r in range(5)}
        print(whole, f"{o.plan.seconds:.1f} s", TOOLS.cut_text(o.plan.cut), len(o.pieces), "pieces of", o.plan.width, kept, {k: round(v, 2) for k, v in o.plan.parts.items()})
        assert o is not None and o.plan.parts["stay"] == 1.0 and o.plan.parts["place"] == 0.0 and o.plan.seconds * staying.longer[len(o.pieces) <= PD.FEW] < min(most, o.plan.parts["other_s"]) and all(kept.values())
        assert sum(p[1] for p in o.pieces) == whole and o.plan.cut[0].rank == 0 and o.plan.cut[-1].end == 20 and max(p[1] for p in o.pieces) == o.plan.width
    assert not staying.told


def test_beside_experts_that_stay_both_lengths_go_through_all_cards(staying):
    """102 499 tokens took 15.3 s to the first token in passes of 14 850, the fastest way there was."""
    for whole, width in ((102499, 14852), (226227, 8134), (226227, 16160)):
        staying.comes(0, whole, None, width)
        assert staying.next is not None, (whole, width, staying._other(0, whole))


def test_less_ram_for_them_makes_the_prompt_longer_and_no_word_from_a_card_no_defect(staying, monkeypatch):
    much = staying.order(0, 226227).plan
    staying.gives = {r: g._replace(stock=0) for r, g in staying.gives.items()}
    none = staying.order(0, 226227).plan
    assert none.seconds > much.seconds + 0.5 and none.parts["kept1"] < much.parts["kept1"]
    staying.gives = dict.fromkeys(range(5))
    quiet = staying.order(0, 226227)
    assert quiet is None or quiet.plan.parts.get("kept1", 0.0) == 0.0
    monkeypatch.setattr(staying, "_keeps", lambda *_a: -1)
    monkeypatch.setenv(TOOLS.ENV, "2")
    o = staying.order(0, 226227)                             # (no width fits: as before, experts come with every piece)
    assert o is not None and "stay" not in o.plan.parts and not staying.told


def test_what_this_card_keeps_is_what_its_books_leave(ggufs, monkeypatch):
    """By the sizes of its own part, asked once for so many blocks and a line from there: the same as asked for every width."""
    from flliper.srt import formhp_vram_ledger
    from flliper.srt.models import deepseek_v41_stage as M

    m, per = ggufs.m, 6_912_000
    m.text.device = torch.device("cpu")
    m.card, m.store, m.kernel = "a card", types.SimpleNamespace(bytes=(per - 1000, 1000)), types.SimpleNamespace(bytes=300 * MIB)
    monkeypatch.setattr(m, "_open", lambda: None), monkeypatch.setattr(m, "_stays_free", lambda: 656 * MIB)
    monkeypatch.setattr(formhp_vram_ledger, "current", lambda: types.SimpleNamespace(room_for_lent=lambda _name: 7300))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _c=None: (9000 * MIB, 32607 * MIB)), monkeypatch.setattr(m, "_pool_bytes", lambda: 0)
    try:
        room = ggufs._room_here()
        assert room == 7300 * MIB, "as :meth:`Lead._run` takes it: what stays free is off the driver's bytes"
        home, asked = M.Home(m.text), []
        real = home.bytes
        monkeypatch.setattr(M.Home, "bytes", lambda self, *a: asked.append(1) or real(*a))
        for blocks in ((0, 1, 2, 8, 9, 14, 15, 16, 17, 18, 19), (0, 1, 2, 8, 14, 19)):
            for width in (8192, 12800, 20480, 25088):
                left = (room - ggufs._takes(home, m.kernel, blocks, width, 200_000)) // per
                assert abs(ggufs._keeps(blocks, width, room) - max(0, left - PD.STAY_RING)) <= 2, (blocks, width, left)
        assert len(asked) == 2 * 4 + 2 * 2
        assert ggufs._keeps((0, 1, 2), 25088, 900 * MIB) == -1
    finally:
        m.card = None


def test_a_cut_somebody_asks_for_is_taken(staying, monkeypatch):
    monkeypatch.setenv(TOOLS.ENV_CUT, "0:3 2:3 4:2 0:1 3:3 0:3 1:4 0:1"), monkeypatch.setenv(TOOLS.ENV_ROWS, "10752"), monkeypatch.setenv(TOOLS.ENV, "2")
    o = staying.order(0, 102499)
    assert TOOLS.cut_text(o.plan.cut) == "0:3 2:3 4:2 0:1 3:3 0:3 1:4 0:1" and o.plan.width <= 10752 and o.plan.parts["stay"] == 1.0


def test_what_the_cards_took_is_learned_without_the_first_piece(staying, monkeypatch, caplog):
    """It waits for the experts that stay; the other pieces say what a card computes."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    from flliper.srt.formhp_pd_stage import turns

    o = staying.order(0, 226227)
    k, cut, lag = len(o.pieces), o.plan.cut, int(o.plan.parts["lag"])

    def report(f):
        ms = {}
        for r in (1, 2, 3, 4):
            each = f * 1e3 * o.plan.parts[f"card{r}_s"]
            ms[r] = [[0.0, 5000.0 if not i else each, 0.0, 0.0] for i in range(k)]
        mine = [p for p, _s in turns(cut, k, 0, lag=lag)]
        n = len(mine) // k
        return types.SimpleNamespace(ms=ms), [types.SimpleNamespace(card={"streams": 9000.0 if not p else 1e3 * o.plan.parts["card0_s"] / n, "received": 70.0}) for p in mine]

    was = dict(staying.rates[PD.STAYING].scale)
    for _ in range(6):
        staying.learn(o, *report(1.2))
    now = staying.rates[PD.STAYING].scale
    assert now["3080"] / was["3080"] > 1.15 and now["v100"] / was["v100"] > 1.15 and abs(now["5090"] / was["5090"] - 1) < 1e-6
    assert staying.rates[False].scale == PD.first_rates(False).scale                            # (another book)
    assert staying.order(0, 226227).plan.seconds > o.plan.seconds
    ms, turns_ = report(1.0)
    ms.ms = {r: [[0.0, 1000.0, 500.0, 250.0]] * k for r in ms.ms}
    with caplog.at_level("INFO"):
        staying.learn(o, ms, turns_, 30.0)
    for i, t in enumerate(turns_):
        t.card["Engram's rows"] = 40.0
    was = dict(staying.rates[PD.STAYING].scale)
    for _ in range(6):
        staying.learn(o, ms, turns_)
    assert staying.rates[PD.STAYING].scale["5090"] > was["5090"]                                  # (the host's card computes nothing while it stands for them)
    share = round(150 * k / 30.0)                            # (what a card computed of the prompt's time, and what it stood for experts, are two numbers)
    assert f"card 1 {share} / card 2 {share} / card 3 {share} / card 4 {share} % of the prompt's 30.0 s" in caplog.text


def test_the_pieces_are_the_ones_that_were_reckoned(reckons, monkeypatch):
    monkeypatch.setenv(TOOLS.ENV, "2")
    for whole in (90001, 100962, 150902, 357503, 357504, 640007):
        o = reckons.order(0, whole)
        assert len(o.pieces) == o.plan.parts["pieces"] and max(n for _a, n, _t in o.pieces) == o.width == o.plan.width, whole


def test_experts_that_move_in_and_cards_that_are_slower(reckons, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PD_PLACE", "0")
    without = reckons.order(0, 357503).plan
    monkeypatch.setenv("FLLIPER_FORMHP_PD_PLACE", "3")
    moved = reckons.order(0, 357503).plan
    assert moved.parts["ram_link_s"] < 0.75 * without.parts["ram_link_s"] and moved.seconds < without.seconds and moved.parts["place"] and not without.parts["place"]
    for _ in range(20):                                      # (the pipeline's cards turn out to be three times slower: the prompt goes another way)
        for label in ("5090", "3080", "v100"):
            reckons.rates[True].note(label, 100.0, 300.0)
    assert reckons.order(0, 357503) is None
    monkeypatch.setenv(TOOLS.ENV, "2")
    assert reckons.order(0, 357503) is not None


def test_two_places_a_card_let_the_partner_cards_have_more_blocks(reckons, monkeypatch):
    """With one place a card home waits for whoever is still at a piece; with two it does something else meanwhile (``parts["lag"]``), and the cut that gives the partner cards 12 blocks is worth it."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    more = "0:3 3:2 4:3 0:1 1:4 0:2 2:3 0:2"
    took = {}
    for cut in (PD.CUT, more):
        for places in ("1", "2"):
            monkeypatch.setenv(TOOLS.ENV_CUT, cut), monkeypatch.setenv(TOOLS.ENV_PLACES, places)
            p = reckons.order(0, 357503).plan
            took[cut, places] = p.seconds
            assert p.parts["places"] == float(places) and (places == "2" or p.parts["lag"] == 0)
    assert took[more, "2"] < 0.95 * took[PD.CUT, "1"] and took[more, "2"] < 0.9 * took[more, "1"] and took[PD.CUT, "2"] <= took[PD.CUT, "1"], took


def test_the_plan_picks_the_cut_where_cards_have_two_places(reckons, monkeypatch):
    """Nobody has named a cut: with one place a card it is the first one, with two the fastest of those that give the partner cards more or shorter runs, and it depends on how long the prompt is."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    text = lambda o: TOOLS.cut_text(o.plan.cut)                                               # noqa: E731
    one = {n: reckons.order(0, n) for n in (100962, 357503)}
    monkeypatch.setenv(TOOLS.ENV_PLACES, "2")
    two = {n: reckons.order(0, n) for n in (100962, 357503)}
    assert {text(o) for o in one.values()} == {PD.CUT} and all(text(o) in PD.CUTS for o in two.values())
    assert two[357503].plan.seconds < 0.93 * one[357503].plan.seconds and two[100962].plan.seconds < 0.95 * one[100962].plan.seconds, {n: (one[n].plan.seconds, two[n].plan.seconds) for n in one}
    monkeypatch.setenv(TOOLS.ENV_CUT, PD.CUT)
    assert text(reckons.order(0, 357503)) == PD.CUT


def test_no_prompt_goes_through_all_cards_beside_a_decode(reckons, monkeypatch):
    """RED before: nobody asked, and with FLLIPER_FORMHP_PREFILL_FIRST=0 a decode may compute beside a prompt, whose blocks' experts live in the rows of the upper blocks' meanwhile."""
    asked = lambda: [monkeypatch.setenv(TOOLS.ENV, level) or reckons.order(0, 357503) is not None for level in ("1", "2")]                 # noqa: E731
    assert asked() == [True, True]
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    assert asked() == [False, False]
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "1")
    assert asked() == [True, True], "in front of every prompt"


def test_a_prompt_that_goes_another_way_is_not_reckoned_again(reckons, monkeypatch):
    """The server asks in front of every pass that has something left to compute."""
    reckoned, plan = [], PD.Lead._plan
    monkeypatch.setattr(PD.Lead, "_plan", lambda *a, **k: (reckoned.append(1), plan(*a, **k))[1])
    assert reckons.order(0, 100962) is None and len(reckoned) == 1
    assert reckons.order(15404, 100962) is None and reckons.order(30808, 100962) is None and len(reckoned) == 1
    assert reckons.order(0, 357503) is not None and len(reckoned) == 2


def went(o, off=1.0, seconds=None):
    """What :meth:`Lead.learn` is told of a prompt whose cards took ``off`` times (a number, or one a kind of card) as long as they were reckoned at."""
    import numpy as np

    n, f = len(o.pieces), (lambda rank: off.get(PD.LABELS[rank], 1.0)) if isinstance(off, dict) else (lambda rank: off)
    of = lambda rank: n * sum(s.rank == rank for s in o.plan.cut)                              # noqa: E731
    each = lambda rank: [f(rank) * 1e3 * o.plan.parts[f"card{rank}_s"] * n / of(rank)] * of(rank)                             # noqa: E731
    ms = {r: np.array([[5.0, 0.4 * t, 0.5 * t, 0.1 * t, 0.0, 2.0, 3.0, 7.0] for t in each(r)]) for r in (1, 2, 3, 4)}
    own = [types.SimpleNamespace(card={"dense": 0.5 * t, "experts": 0.4 * t, "waiting": 0.1 * t, "received": 4.0}) for t in each(0)]
    return o, types.SimpleNamespace(ms=ms), own, o.plan.seconds if seconds is None else seconds


def test_prompts_teach_the_rates_and_no_single_one_does(reckons, monkeypatch):
    """Three prompts in which the 3080s took twice as long, and that is how long they take. The other kinds stay, and so does the book of prompts nobody moves in for."""
    monkeypatch.setenv(TOOLS.ENV, "2")
    lead = reckons
    o, rates = lead.order(0, 100962), lead.rates[True]
    before, slow = dict(rates.scale), {"3080": 2.0}
    was = lead._plan(o.plan.cut, 25088, lambda _asked: o.pieces, 0, 100962, 3).seconds
    lead.learn(*went(o, slow, lead._walked(o, slow)))
    assert rates.scale == before and lead.longer == PD.first_longer()
    for _ in range(4):
        o = lead.order(0, 100962)
        f = {"3080": 2.0 * before["3080"] / rates.scale["3080"]}
        lead.learn(*went(o, f, lead._walked(o, f)))
    assert abs(rates.scale["3080"] / before["3080"] - 2.0) < 0.05 and all(abs(rates.scale[c] / before[c] - 1.0) < 0.01 for c in ("v100", "5090"))
    assert abs(lead.longer[True] - 1.0) < 0.02 and lead.rates[False].scale == PD.TOGETHER[False]                              # (what the cards took says all of it)
    assert lead._plan(o.plan.cut, 25088, lambda _asked: o.pieces, 0, 100962, 3).seconds > was
    now = dict(rates.scale)
    lead.learn(o, types.SimpleNamespace(ms={1: went(o)[1].ms[1][:2]}), [])                    # (a report that lacks turns teaches nothing)
    assert rates.scale == now


@pytest.mark.parametrize("whole", [175000, 357503])
def test_a_bad_hour_does_not_keep_prompts_away_for_good(reckons, monkeypatch, caplog, whole):
    """Only prompts that go through all cards teach. One that took twice as long changes nothing. After several the others go another way, and so many of them later the pipeline is asked again by the first times: if it still
    is as slow, twice as many go by before the next time. RED before: one prompt that took a third longer, and none went through any more until the server was started again."""
    lead = reckons
    slow = lambda: lead.learn(*went(o, 2.0 * PD.TOGETHER[True]["5090"] / lead.rates[True].scale["5090"], lead._walked(o, {})))         # noqa: E731 -- (all cards twice as slow as in the beginning)
    o = lead.order(0, whole)
    slow()
    again = lead.order(0, whole)
    assert again is not None and abs(again.plan.seconds / o.plan.seconds - 1) < 1e-6
    n = 1
    while o is not None:
        o = lead.order(0, whole)
        if o is not None:
            slow()
            n += 1
    assert 2 <= n <= 4
    gone, times = 1, []
    with caplog.at_level(logging.INFO):
        while len(times) < 2:
            assert all(lead.order(0, whole + 2 * gone - 2) is None for _ in range(PD.AGAIN))                                  # (one prompt counts once, however often it is asked about)
            o = lead.order(0, whole + 2 * gone)              # (another prompt)
            if o is None:
                gone += 1
                continue
            times.append(gone)
            assert abs(o.plan.seconds / lead._plan(o.plan.cut, 0, lambda _a: o.pieces, 0, whole, 3, 1, [2 * o.width], PD.first_rates(True)).seconds - 1) < 0.01
            while o is not None:                             # (it is as slow as before)
                slow()
                o = lead.order(0, whole)
            gone = 1
    assert times == [PD.AGAIN - 1, 2 * PD.AGAIN - 1] and "it is asked again by the first times" in caplog.text


def test_a_prompt_that_never_was_the_faster_one_is_not_asked_again(reckons, monkeypatch):
    assert all(reckons.order(0, 100000 + 2 * i) is None for i in range(3 * PD.AGAIN)) and reckons.past == 0


def test_a_prompt_tries_what_nobody_has_taken_for_long(reckons):
    """The pipeline is the faster way by a tenth (by more than a quarter, ``Paces.AT_MOST``, nobody tries), and every long prompt has gone it: one of them tries the other (``Paces.lets``). That is no word against what the pipeline's prompts have taught, and it is noted whose try it is."""
    m, req, whole = reckons.m, object(), 357503
    m.tried = None
    order = reckons.order(0, whole, req=req)
    assert order is not None and m.tried is None
    share = (0.9 * reckons._other(0, whole, req) - reckons._passed(whole)) / order.plan.seconds          # (a tenth, whatever cut and places the plan has by now)
    reckons.longer = dict.fromkeys(reckons.longer, share)
    for left in m.paces.left.values():
        left.gap = 60
    assert reckons.order(0, whole, req=req) is None and m.tried[0] is req and m.tried[1] in ("cards", "pieces") and reckons.past == 0
    assert reckons.refused == (whole, 0)
    m.tried = None
    for left in m.paces.left.values():
        left.spent = 60
    assert reckons.order(0, whole, req=req) is not None and m.tried is None


def test_the_cut_of_the_checkpoint_keeps_the_sources_at_home():
    """The first cut: 20 lower blocks, every source with its search, the Engram blocks and the last ones on the host's card, one segment a partner card, of blocks that read."""
    cut = TOOLS.cut_of(PD.CUT)
    ratios, sources = (0, 0) + (2,) * 18 + (1,) * 20, (2, 8, 14, 20)
    assert cut[-1].end == 20 and cut[0].rank == cut[-1].rank == 0
    away = [s for s in cut if s.rank]
    assert sorted(s.rank for s in away) == [1, 2, 3, 4]
    for s in away:
        assert all(b not in sources and b not in (1, 14) and ratios[b] == 2 for b in range(s.first, s.end))
    assert TOOLS.cut_text(cut) == PD.CUT
    for bad in ("", "0:0", "1", "-1:3"):
        with pytest.raises(ValueError):
            TOOLS.cut_of(bad)
