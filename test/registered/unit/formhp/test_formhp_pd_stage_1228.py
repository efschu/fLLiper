# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the service of a stage (formhp_pd_stage): cards as threads and as processes, whose blocks count (pd_stage_toy_1228), with everything that may go wrong in between: a card that refuses, fails, stands still or
dies at any step, a prompt the user breaks off, the next one right behind it, a host that dies. An answer is right or there is none, and no byte comes to a place that has been given back."""
import importlib
import json
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import threading
import time
import types

import pd_stage_toy_1228 as T
import pytest
import torch

from flliper.srt import formhp_pd_stage as S
from flliper.srt.formhp_pd_plan import Plan, Segment

PARTNERS = (1, 2, 3, 4)


# ---- the order of the turns
def stands_still(cut, pieces, order, fetches):
    """Every card works through its list, get, put, done, with ONE place a segment; ``fetches``: what comes to home stays where it was computed until home gets it. -> where the cards stand for good, None = they come through."""
    lists = {}
    for r in {s.rank for s in cut}:
        lists[r] = [op for k, s in order(r) for op in ([("get", k, s)] if s else []) + ([("put", k, s + 1)] if s + 1 < len(cut) else []) + ([("done", k, s)] if s else [])]
    at, there, full, got = dict.fromkeys(lists, 0), set(), {}, set()
    while True:
        moved = False
        for r, ops in lists.items():
            while at[r] < len(ops):
                op, k, s = ops[at[r]]
                far = fetches and cut[s].rank == 0
                if op == "get":
                    if (k, s) not in there:
                        break
                    if far:
                        got.add((k, s))
                        full.pop(s - 1, None) if cut[s - 1].rank else None
                elif op == "put":
                    if not far:
                        if s in full:
                            break
                        full[s] = k
                    there.add((k, s))
                elif not far and not (fetches and s + 1 < len(cut) and cut[s + 1].rank == 0 and (k, s + 1) not in got):
                    full.pop(s, None)
                at[r] += 1
                moved = True
        if all(at[r] == len(ops) for r, ops in lists.items()):
            return None
        if not moved:
            return {r: ops[at[r]] for r, ops in lists.items() if at[r] < len(ops)}


@pytest.mark.parametrize("fetches", [False, True])
def test_one_place_a_card_is_enough(fetches):
    rng = random.Random(3)
    cuts = [T.CUT.cut]
    for _ in range(150):                                                                        # (home feeds and ends; every other card has one run of blocks, anywhere between)
        ranks = [0]
        for r in rng.sample(range(1, 6), rng.randint(1, 5)):
            ranks += [r] + [0] * rng.randint(0, 1)
        ranks += [0] * (ranks[-1] != 0)
        cuts.append(T.plan([(r, 1) for r in ranks]).cut)
    for cut in cuts:
        for pieces in (1, 2, 3, 5, 8, 17):
            assert stands_still(cut, pieces, lambda r: S.turns(cut, pieces, r), fetches) is None
            everyone = sorted(t for r in {s.rank for s in cut} for t in S.turns(cut, pieces, r))
            assert everyone == [(k, s) for k in range(pieces) for s in range(len(cut))]


def test_the_order_is_not_a_matter_of_taste():
    cut, n, beat = T.CUT.cut, 8, (0, 0, 1, 2, 2, 3, 4)
    mine = lambda r, key: sorted(((k, s) for k in range(n) for s, seg in enumerate(cut) if seg.rank == r), key=key)          # noqa: E731
    assert stands_still(cut, n, lambda r: mine(r, lambda t: (t[0] + beat[t[1]], -t[1])), True) is None
    assert stands_still(cut, n, lambda r: mine(r, lambda t: (t[0] + beat[t[1]], t[1])), True)                                # what is furthest on last
    assert stands_still(cut, n, lambda r: mine(r, lambda t: (sum(t), -t[1])), True)                                          # home's own segments counted as beats


def test_an_order_is_what_it_was():
    o = T.order(7, 9)
    assert S.order_of(S.order_text(o)) == o and S.writers(o.plan.cut, 1, 0) == [3] and S.writers(o.plan.cut, 3, 0) == [0]
    most = T.order(1, S.TURNS // 7)._replace(pieces=tuple((10**7 + k, 10**5, 0) for k in range(S.TURNS // 7)))
    assert len(S.order_text(most)) < S.ORDER


# ---- one process
@pytest.fixture
def here(tmp_path):
    """The five cards as threads of this process. ``x.wrong([..])`` = the script (:class:`pd_stage_toy_1228.Script`)."""
    x = types.SimpleNamespace(script=tmp_path / "script", said=[], services={}, path=tmp_path / "board")
    x.places = T.Places(tmp_path / "places", len(T.CUT.cut))
    x.board = S.Board.create(str(x.path), 5)
    x.tools = T.Tools(x.places.path, 0, x.script)
    x.stages = S.Stages(x.board, x.said.append)
    x.wrong = lambda lines: x.script.write_text(json.dumps(lines))
    x.start = lambda **k: x.services.update({r: T.card(x.path, x.places.path, x.script, r, aside=str(tmp_path / "alone") if r in (3, 4) else None, **k) for r in PARTNERS})
    yield x
    for s in x.services.values():
        assert s.end(5.0)


def all_back(x):
    return all(int(x.board.words[r][S.STATE]) == S.FREE and s.now is None for r, s in x.services.items()) and all(x.places.whole(s) for s in range(1, 7))


def test_prompts_one_right_behind_the_other(here, caplog):
    here.start()
    with caplog.at_level("INFO"):
        for n in range(1, 6):
            o = T.order(n, pieces=(6, 1, 9, 2, 14)[n - 1])
            got, report = T.line(here.stages, here.tools, o)
            assert T.right(o, got) and not report.silent and all_back(here)
            assert {r: len(ms) for r, ms in report.ms.items()} == dict.fromkeys(PARTNERS, len(o.pieces)) and all((ms[:, -1] > 0).all() and (ms >= 0).all() for ms in report.ms.values())
    for s in here.services.values():
        assert s.tools.log == ["room", "ring back", "weights back", "room back", "left"] * 5
    assert here.said == [True, False] * 5 and here.stages.count == {"prompts": 5, "failed": 0} and not here.stages.off
    lines = [r.getMessage() for r in caplog.records if "tokens in" in r.getMessage()]
    assert len(lines) == 5 and all(f"card {r} [" in lines[0] for r in PARTNERS) and "received" in lines[0]


@pytest.mark.parametrize("what,again,word", [("no room", True, "room: the experts have it"), ("oom", True, "OutOfMemoryError"), ("a hole in the table", False, "a hole in the table")])
@pytest.mark.parametrize("where,which", [("room", 0), ("weights", 0), ("block", 206), ("put", 3)])
def test_a_card_that_does_not_do_its_part(here, where, which, what, again, word):
    if what == "no room" and where != "room":
        pytest.skip("only a room is refused")
    here.start()
    here.wrong([[where, 1, 2, which, what, 0]])
    good, bad = T.order(1), T.order(2)
    assert T.right(good, T.line(here.stages, here.tools, good)[0])
    t0 = time.monotonic()
    got, report = T.line(here.stages, here.tools, bad)
    assert got is None and report.failed.startswith("card 1: ") and word in report.failed and not report.silent and time.monotonic() - t0 < 3 and all_back(here)
    assert bool(here.stages.off) == (not again) and here.said == [True, False] * 2
    next_ = T.order(3)
    got, report = T.line(here.stages, here.tools, next_)
    assert T.right(next_, got) if again else got is None and all(not s.now for s in here.services.values())


@pytest.mark.parametrize("at", [(0, 0), (2, 0), (1, 3), (0, 6), (5, 6)])
def test_the_user_breaks_a_prompt_off(here, at):
    here.start(slow=0.002)
    for n in range(1, 7, 2):
        got, report = T.line(here.stages, here.tools, T.order(n), "the user has gone", at)
        assert got is None and report.failed == "the user has gone" and not report.silent and all_back(here) and not here.stages.off
        o = T.order(n + 1)
        assert T.right(o, T.line(here.stages, here.tools, o)[0]) and all_back(here)


def test_the_server_ends_while_a_stage_computes(here):
    here.start()
    here.wrong([["block", 2, 1, 210, "sleep", 0.3]])
    threading.Timer(0.15, lambda: here.services[2].end(0.0)).start()
    got, report = T.line(here.stages, here.tools, T.order(1, 40))
    assert got is None and "the server ends" in report.failed and not report.silent and all_back(here)


def test_a_round_that_does_not_leave_the_card(here):
    def free(_s):
        raise RuntimeError("the card's next round waits on it still")

    here.start(free=free)
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and "the round leaves the card: RuntimeError: the card's next round waits on it still" in report.failed and here.stages.off and here.said == [True, False]
    assert all(s.tools.log == ["left"] for s in here.services.values())


def test_a_card_that_fails_between_two_looks_does_not_stand(here, monkeypatch):
    here.start()
    here.wrong([["room", 1, 1, 0, "a hole in the table", 0.0]])
    check = here.stages.check

    def slow():                                                                                 # (when this look is over the card has failed and closed)
        check()
        time.sleep(0.3)

    monkeypatch.setattr(here.stages, "check", slow)
    with pytest.raises(S.StageFailed, match="a hole in the table"):
        here.stages.open(T.order(1))
    assert not here.stages.close().silent


def test_whose_word_counts(here):
    """A card that is gone cannot say so; those that gave up because of it can, and may have done it before the host looks."""
    o, w = T.order(1), here.board.words
    here.stages.order, here.board.head[S.SEQ] = o, 1
    for r in PARTNERS:
        w[r][S.TAKEN], w[r][S.PROMPT], w[r][S.STATE], w[r][S.BEAT], w[r][S.PID], w[r][S.BORN], w[r][S.AGAIN] = 1, 1, S.RUNS, time.monotonic_ns(), os.getpid(), S.born(os.getpid()), 1
    here.stages.check()
    w[1][S.RESULT], w[1][S.WHEN], w[4][S.PID] = -2, 5, 2**22 + 1
    with pytest.raises(S.StageFailed, match="card 4: its process is gone") as e:
        here.stages.check()
    assert not e.value.again
    w[3][S.RESULT], w[3][S.WHEN], w[3][S.AGAIN] = -1, 9, 0
    here.board.say(3, S.WHY, "a hole in the table")
    with pytest.raises(S.StageFailed, match="card 3: a hole in the table") as e:
        here.stages.check()
    assert not e.value.again
    here.stages.order = None


def test_experts_that_come_home_from_a_slow_disk_do_not_cost_the_prompt(here, monkeypatch, caplog):
    """At its very end. MUTANTS (so many seconds, whatever is read; the host waits no longer than it ever does): a prompt that was through is given up, or a card counts as lost that was still reading."""
    assert S.home_s(0, 4) == S.CLOSE_S and S.home_s(4 * 10**9, 4) == S.CLOSE_S + 160                    # (four cards, 4 GB each, 100 MB/s for all of them together)
    monkeypatch.setattr(S, "CLOSE_S", 1.0)
    here.start()
    here.services[2].tools.owes = lambda _room: 3 * 10**8                                                 # (1 + 12 s)
    here.wrong([["give back", 2, 1, 0, "sleep", 2.6], ["give back", 1, 2, 0, "sleep", 2.6]])
    close = here.stages.close
    here.stages.close = lambda quiet: close(quiet, waits[0])
    waits, o = [0.6], T.order(1)
    with caplog.at_level("INFO"):
        got, report = T.line(here.stages, here.tools, o)
    waits[0] = 20.0                                          # (long enough for the card's own word on a machine that does much else)
    assert T.right(o, got) and not report.failed and not report.silent and not here.stages.off and all_back(here), report.failed
    assert "card 2: its room went back in " in caplog.text and "0.28 GiB were to be read, 13 s were allowed" in caplog.text
    got, report = T.line(here.stages, here.tools, T.order(2))                                             # (nothing was to be read: its time is every step's)
    assert "card 1: closing: room: not done after" in report.failed and not report.silent and not here.stages.off      # (too slow this once)


def test_a_card_without_a_service(here, monkeypatch):
    monkeypatch.setattr(S, "THERE_S", 0.2)
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and "has no service" in here.stages.off and here.said == [] and not report.silent


def test_a_card_that_loses_experts_in_opening(here):
    here.start()
    here.wrong([["room", 2, 1, 0, "lost", 0]])
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and report.lost == (2,) and "did not come home" in report.failed and "did not come home" in here.stages.off and here.services[2].tools.log == ["left"]


def test_a_card_whose_experts_are_not_back(here):
    here.start()
    here.wrong([["give back", 2, 1, 0, "3 expert(s) did not come home", 0]])
    o = T.order(1)
    got, report = T.line(here.stages, here.tools, o)
    assert got is None and report.lost == (2,) and report.silent == [2] and "not given back: room: RuntimeError: 3 expert(s) did not come home" in here.stages.off
    assert here.said == [True, False] and all(here.places.whole(s) for s in (1, 2, 4))
    here.places.at[5][:] = T.LIVES


@pytest.mark.parametrize("what", ["for a while", "nobody knows"])
def test_somebody_still_writes_into_a_cards_ring(here, what):
    """Its room is not given back before that is over; where nobody can say whether it is, not at all, and the card must not compute another round."""
    said, back = [], []

    def ends():
        said.append(time.monotonic())
        if len(said) == 3 or len(said) > 3 and time.monotonic() - said[2] < 0.3:
            raise RuntimeError("2 experts are still being written into this card's ring: its memory can be nobody else's" if what == "for a while" else "CUDA error: unknown")

    here.start()
    tools = here.services[1].tools
    tools.ends, give = ends, tools.give_back
    tools.give_back = lambda room: (back.append(time.monotonic()), give(room))
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and here.stages.off and report.failed.startswith("card 1: piece 2: nobody writes into the ring any more: RuntimeError: ")
    if what == "for a while":
        assert back[0] - said[2] >= 0.3 and not report.lost and not report.silent and all_back(here)
    else:
        assert not back and report.lost == (1,) and report.silent == [1] and "its experts stay out" in here.board.said(1, S.WHY) and all(here.places.whole(s) for s in (1, 4, 5))


def test_what_the_room_says_and_when_it_is_back(here, monkeypatch):
    """A card gives its room back behind its own last piece, while the ones behind it still compute; the others may ask for its experts until all are through."""
    class Room(list):
        home = {"seconds": 1.25, "experts": 310.0}

    room, at = T.Tools.room, {}
    monkeypatch.setattr(T.Tools, "room", lambda self, *a: Room(room(self, *a)))
    monkeypatch.setattr(T.Tools, "leave", lambda self: at.setdefault(self.rank, time.monotonic_ns()))
    here.start()
    here.wrong([["block", 0, 1, 517, "sleep", 0.3]])
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert T.right(T.order(1), got) and all(report.back[r] < -0.2 for r in (1, 3, 4)) and set(report.back) == set(report.home) == set(PARTNERS) and report.home[4] == {"seconds": 1.25, "experts": 310.0}
    assert all(at[r] - int(here.board.words[r][S.BACK]) > 0.2e9 for r in (1, 3, 4))                  # (2 is in front of home, whose toy computes where the piece lies)


def test_a_wrong_packet_ends_the_prompt(here, monkeypatch):
    here.start()
    put = T.Link.put
    monkeypatch.setattr(T.Link, "put", lambda self, p, *a, **k: put(self, p._replace(first=p.first + 1) if self.s == 2 and p.piece == 3 else p, *a, **k))
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and "piece 3 for segment 2 should be" in report.failed and here.stages.off and all_back(here)


# ---- a card's own order of things
class Stream:
    """A card that is behind its host: what is launched is done when somebody waits."""

    def __init__(self, log):
        self.log, self.n = log, 0

    def record_event(self):
        self.n += 1
        return types.SimpleNamespace(synchronize=lambda n=self.n: self.log.append(f"through with {n}"), query=lambda: True)

    def wait_event(self, ev): ...

    def synchronize(self):
        self.log.append("through")


def alone(tmp_path, log, aside=None, rank=3):
    places = T.Places(tmp_path / "places", 7)
    tools = T.Tools(places.path, rank, tmp_path / "script")
    tools.log = log
    return S._Alone(tools, 16), S.Board(bytearray(S.Board.nbytes(rank + 1)), rank + 1), aside


def test_what_waits_for_the_card_and_when(tmp_path, monkeypatch):
    """No V100 lets the other one compute while its card does, its experts come while it stands aside, and nothing else waits for the card between the first piece and the last."""
    log = []
    aside = S.Aside(str(tmp_path / "alone"), 3)
    take, leave = aside.take, aside.leave
    aside.take, aside.leave = lambda *a: (take(*a), log.append("alone")), lambda: (log.append("not alone"), leave())
    tools, b, _ = alone(tmp_path, log)
    tools.tools.begins = lambda: log.append("begin")
    run = T.Model.run
    monkeypatch.setattr(T.Model, "run", lambda self, *a: (log.append("compute"), run(self, *a))[1])
    s = S.Service(b, 3, tools, stream=Stream(log), home=3, aside=aside)
    cut = (Segment(3, 3, 5),)
    S._Prompt(s, S.StageOrder(Plan(cut, 16), 16, 4, 1, ((0, 16, 0), (16, 16, 4)))).go()
    piece = ["begin", "alone", "compute", "through", "not alone"]
    assert b.said(3, S.WHY) == "" and log == ["room", "alone", "through", "not alone", "through", *piece, *piece, "through", "through", "ring back", "weights back", "room back", "left", "through"]


@pytest.mark.parametrize("through", [True, False])
def test_a_card_says_quiet_when_its_last_copy_is_out(tmp_path, through):
    """Not before: on that word its neighbour gives a room back into which the copy goes. And one that does not know it keeps its own room, too."""
    log = []
    tools, b, _ = alone(tmp_path, log)
    s = S.Service(b, 3, tools.tools, home=3)
    now = S._Prompt(s, S.StageOrder(Plan((Segment(3, 3, 5),), 16), 16, 4, 7, ((0, 16, 0),)))

    def close(_seconds):
        log.append(("copies are on their way", int(s.words[S.QUIET])))
        if not through:
            raise TimeoutError("the link is not through")

    now.room, now.links = [3], {3: types.SimpleNamespace(close=close)}
    now.close(True)
    assert log[0] == ("copies are on their way", 0) and int(s.words[S.QUIET]) == (7 if through else 0)
    assert log[1:] == (["room back", "left"] if through else ["left"]) and int(s.words[S.STATE]) == (S.FREE if through else S.LOST)


def test_a_card_is_rehearsed(tmp_path, monkeypatch):
    log, path = [], str(tmp_path / "board")
    tools, _b, _a = alone(tmp_path, log)
    monkeypatch.setattr(S, "_HERE", dict(S._HERE)), monkeypatch.setattr(S, "board_path", lambda: path), monkeypatch.setattr(S, "free_of_rounds", lambda _s: None)
    assert S.rehearse() is None and S._HERE["service"] is None
    S.wanted(lambda: tools.tools, 3)
    ran, run = [], T.Model.run
    monkeypatch.setattr(T.Model, "run", lambda self, seg, p, *a: (ran.append((seg.first, seg.end, p.piece, p.n, p.tail)), run(self, seg, p, *a))[1])
    assert S.rehearse() == "" and log == ["room", "ring back", "weights back", "room back", "left"] and not S.here()
    assert sorted(ran) == [(3, 4, 0, 2048, 0), (3, 4, 1, 2048, 64), (8, 10, 0, 2048, 0), (8, 10, 1, 2048, 64)]
    assert S._HERE["service"].end(5.0)


@pytest.mark.parametrize("where", ["room", "block", "tools"])
def test_a_card_whose_rehearsal_failed_refuses(tmp_path, monkeypatch, where):
    path, tools = str(tmp_path / "board"), alone(tmp_path, [], rank=1)[0].tools
    (tmp_path / "script").write_text(json.dumps([[where, 1, 0 if where == "block" else 1, 3 if where == "block" else 0, "no such launch", 0]]))
    monkeypatch.setattr(S, "_HERE", dict(S._HERE)), monkeypatch.setattr(S, "board_path", lambda: path)
    S.wanted(lambda: tools if where != "tools" else (_ for _ in ()).throw(RuntimeError("no such launch")), 1)
    assert "no such launch" in S.rehearse()
    b = S.Board.create(path, 2)
    stages = S.Stages(b)
    with pytest.raises(S.StageFailed, match="no such launch") as e:
        stages.open(T.order(1, p=T.plan([(0, 1), (1, 2), (0, 1)])))
    assert not e.value.again and not stages.close().silent and stages.off
    assert S._HERE["service"].end(5.0)


def test_times_by_the_cards_own_marks():
    assert S.sorted_out({"received": 5.0, "dense": 1.0, "attention": 2.0, "experts": 7.0, "waiting": 3.0, "host": 0.5, "aside": 4.0}) == {"received": 5.0, "dense": 3.0, "experts": 7.0, "waited": 3.5, "aside": 4.0}


def test_a_v100_stands_aside_where_somebody_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: {0: (7, 0), 1: (8, 6)}[torch.device(d).index]), monkeypatch.delenv("FLLIPER_PDV100_LOAD", raising=False)
    path = str(tmp_path / "board")
    assert S.aside_of(path, 1, "cuda:1") is None and S.aside_of(path, 1, None) is None
    a, b = S.aside_of(path, 3, "cuda:0"), S.aside_of(path, 4, "cuda:0")
    board = S.Board(bytearray(S.Board.nbytes(5)), 5)
    (tmp_path / "load.mode").write_text("alone")
    a.take(board, lambda: None, 1.0)
    for word in ("alone", "soft"):
        (tmp_path / "load.mode").write_text(word)
        with pytest.raises(TimeoutError, match="another V100 computes"):
            b.take(board, lambda: None, 0.05)
    for word in ("", "free", "nonsense"):                                      # (a word that is none of the three is the default)
        (tmp_path / "load.mode").write_text(word)
        b.take(board, lambda: None, 0.05)
    a.leave(), b.leave()


def test_every_partner_card_is_rehearsed_at_the_boot(monkeypatch):
    """One way for a 3080 and a V100: both are ranks of the world and come through the warm round in front of their first one."""
    from flliper.srt import formhp_pd_here, formhp_pd_tools, runtime_context
    from flliper.srt import formhp_peer_warm as PW

    asked, ran = [], []
    monkeypatch.setattr(PW, "_device_index", lambda _d: 0), monkeypatch.setattr(torch.cuda, "is_available", lambda: True), monkeypatch.setattr(PW, "wait_swap_engine", lambda *_a: "ready")
    monkeypatch.setattr(PW, "torch_ops", lambda _d: ["bytes"]), monkeypatch.setattr(torch.cuda, "device", lambda _d: PW._Null()), monkeypatch.setattr(PW, "_free_mib", lambda _d: 500.0)
    monkeypatch.setattr(formhp_pd_here, "rehearse", lambda: None), monkeypatch.setattr(runtime_context, "get_server_args", lambda: types.SimpleNamespace(model_path="/m"))
    monkeypatch.setattr(formhp_pd_tools, "wanted_here", lambda d, rank, dev: (asked.append((d, rank, dev)), True)[1]), monkeypatch.setattr(S, "rehearse", lambda: (ran.append(1), "no room")[1])
    monkeypatch.setenv(formhp_pd_tools.ENV, "0")
    assert PW.warm_first_launches(rank=3)["stage"] is None and not asked and not ran
    monkeypatch.setenv(formhp_pd_tools.ENV, "1")
    st = PW.warm_first_launches(rank=3)
    assert st["stage"] == "no room" and st["ops"] == ["bytes", "stage:FAILED"] and st["state"] == "warm" and asked == [("/m", 3, torch.device("cuda", 0))] and ran == [1]
    assert PW.warm_first_launches()["stage"] is None and len(ran) == 1


def test_what_is_loaded_on_a_v100():
    """Its interpreter lacks packages the server's arguments and the experts' layers ask for: nothing of the pipeline loads them by being imported."""
    names = ["formhp_pd_stage", "formhp_pd_tools", "formhp_pd_here", "formhp_pd_help", "formhp_pd_plan", "formhp_pdv100_load"]
    code = (f"import importlib, sys\nfor n in {names}: importlib.import_module('flliper.srt.' + n)\n"
            "print([m for m in sys.modules if m.startswith(('flliper.srt.server_args', 'flliper.srt.layers', 'flliper.srt.models', 'jsonschema'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr[-2000:]


@pytest.mark.parametrize("arch,kind", [("MistralLarge5ForCausalLM", ("ml5", "/m")), ("LlamaForCausalLM", None), ("", None)])
def test_a_family_brings_its_own_kind(tmp_path, monkeypatch, arch, kind):
    from flliper.srt import formhp_pd_tools as PT

    monkeypatch.setitem(sys.modules, "flliper.srt.models.ml5_stage", types.SimpleNamespace(kind=lambda d: ("ml5", d.replace(str(tmp_path), "/m"))))
    monkeypatch.setattr("flliper.srt.models.ml5_stage", sys.modules["flliper.srt.models.ml5_stage"], raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch] if arch else None}))
    assert PT.kind_of(str(tmp_path)) == kind and PT.Kind(None, 1, 2, 3, 4).shards == 2


def test_a_family_whose_stages_nobody_has_written(tmp_path, monkeypatch):
    """No pipeline there, and nothing a start would report as a failure; a fault inside the stages is one."""
    from flliper.srt import formhp_pd_tools as PT

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["MistralLarge5ForCausalLM"]}))
    for lost, says in (("flliper.srt.models.ml5_stage", None), ("something_else", ModuleNotFoundError)):
        def importing(name, *_a, lost=lost):
            raise ModuleNotFoundError(f"No module named {lost!r}", name=lost)

        monkeypatch.setattr(importlib, "import_module", importing)
        if says is None:
            assert PT.kind_of(str(tmp_path)) is None
        else:
            with pytest.raises(says):
                PT.kind_of(str(tmp_path))


def test_a_family_whose_blocks_do_not_all_have_experts():
    from flliper.srt import formhp_pd_tools as PT

    said = []
    sup = types.SimpleNamespace(begin=lambda b, *a: said.append(("begin", b)), lay=lambda b, *a: said.append(("lay", b, *a)), add=lambda b, *a: said.append(("add", b, *a)))
    kind = PT.Kind(None, 1, 2, 3, 6, shards=1, layers={1: 0, 2: 1, 4: 2})
    own = kind.numbered(types.SimpleNamespace(**vars(sup)))
    own.begin(range(1, 5)), own.lay(2, "x"), own.add(4, "y"), own.begin([0, 3])
    assert said == [("begin", [0, 1, 2]), ("lay", 1, "x"), ("add", 2, "y"), ("begin", [])] and kind.tables == 3
    every = PT.Kind(None, 1, 2, 3, 6)
    assert every.numbered(sup) is sup and every.layers_of(range(2, 4)) == [2, 3] and every.tables == 6


def test_a_card_that_is_called_off_in_front_of_its_room_never_takes_it(here, monkeypatch, tmp_path):
    """A busy machine: between its order and its room a card does not run for a second, and another one is too slow meanwhile. Its experts have stayed where they are, and the next prompt goes through all cards."""
    monkeypatch.setattr(S, "WEIGHTS_S", 0.4)
    late = {2: lambda _s: time.sleep(1.0)}
    here.services.update({r: T.card(here.path, here.places.path, here.script, r, aside=str(tmp_path / "alone") if r in (3, 4) else None, free=late.get(r)) for r in PARTNERS})
    here.wrong([["weights", 1, 1, 0, "sleep", 2.5]])
    got, report = T.line(here.stages, here.tools, T.order(1))
    assert got is None and "card 1: " in report.failed and "not done after 0." in report.failed and not report.silent and not here.stages.off
    assert "room" not in here.services[2].tools.log and all_back(here)
    got, report = T.line(here.stages, here.tools, T.order(2))
    assert T.right(T.order(2), got), report.failed


# ---- five processes
class Rig:
    def __init__(self, tmp, slow=0.002, limits=None, aside=True, log=None):
        self.tmp, self.args = tmp, (slow, str(tmp / "alone") if aside else None, log, limits or {})
        self.places = T.Places(tmp / "places", len(T.CUT.cut))
        self.board = S.Board.create(str(tmp / "board"), 5)
        self.tools = T.Tools(self.places.path, 0, tmp / "script", slow)
        self.stages, self.cards = S.Stages(self.board), {}
        for r in PARTNERS:
            self.start(r)

    def start(self, r):
        slow, aside, log, limits = self.args
        p = multiprocessing.get_context("spawn").Process(target=T.card_process, args=(str(self.tmp / "board"), self.places.path, str(self.tmp / "script"), r, slow, aside if r in (3, 4) else None, log, limits, r), daemon=True)
        p.start()
        self.cards[r] = p

    def there(self):
        """All services stand by (their processes load for some seconds)."""
        until = time.monotonic() + 90
        while not all(self.board.there(r) for r in PARTNERS):
            assert time.monotonic() < until
            time.sleep(0.01)
        return self

    def wrong(self, lines):
        (self.tmp / "script").write_text(json.dumps(lines))

    def back(self, ranks=PARTNERS):
        return all(int(self.board.words[r][S.STATE]) == S.FREE for r in ranks) and all(self.places.whole(s) for s, seg in enumerate(T.CUT.cut) if seg.rank in ranks)

    def end(self):
        for p in self.cards.values():
            p.kill()
            p.join()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "THERE_S", 60.0)
    made = []
    yield lambda **k: (made.append(Rig(tmp_path, **k)), made[-1])[1]
    for r in made:
        r.end()


def test_many_prompts_through_five_processes(rig):
    x, rng = rig(), random.Random(1)
    n = 0
    for _ in range(12):
        n += 1
        o = T.order(n, rng.randint(1, 9), rng.randint(1, 60))
        if rng.random() < 0.4:
            turns = S.turns(o.plan.cut, len(o.pieces), 0)
            got, report = T.line(x.stages, x.tools, o, "off", rng.choice(turns))
            assert got is None and report.failed == "off"
        else:
            got, report = T.line(x.stages, x.tools, o)
            assert T.right(o, got), report.failed
        assert x.back() and not report.silent and not x.stages.off


@pytest.mark.parametrize("where,which", [("weights", 0), ("block", 207), ("put", 2), ("close", 0)])
def test_a_card_that_stands_still(rig, where, which):
    """Longer than its step may take: it cannot say so itself, its second thread does, or whoever waits for it. The others are free at once but for those it may still write to: they keep their rooms until it is back.
    It was too slow this once: the next prompt goes through all cards again."""
    x = rig(slow=0.0, limits={"BLOCK_S": 0.4, "WEIGHTS_S": 0.4, "PIECE_S": 1.2, "CLOSE_S": 0.4}).there()
    x.wrong([[where, 1, 1, which, "sleep", 2.5]])
    t0 = time.monotonic()
    got, report = T.line(x.stages, x.tools, T.order(1))
    assert "card 1: " in report.failed and ("not done after 0." in report.failed or "goes on behind block 7 for" in report.failed) and got is None and not x.stages.off
    assert 2.0 < time.monotonic() - t0 < 8 and x.back() and not report.silent                   # (it has come back meanwhile)
    o = T.order(2)
    got, report = T.line(x.stages, x.tools, o)
    assert T.right(o, got), report.failed


def test_a_card_that_never_comes_back_is_named(rig):
    x = rig(slow=0.0, limits={"PIECE_S": 4.0}).there()                                           # (long enough for all that goes well in front of it, on a busy machine too)
    x.wrong([["put", 3, 1, 2, "sleep", 60]])
    got, _report = None, None
    close = x.stages.close
    x.stages.close = lambda quiet: close(quiet, 5.0)                                            # (all of it passes: two of them do not come back)
    got, report = T.line(x.stages, x.tools, T.order(1))
    assert got is None and report.silent == [1, 3] and "piece 2" in report.failed and "card 3: piece 2 goes on behind block 3 for" in report.failed and x.stages.off and x.stages.owed   # (1 has the place 3 writes to)
    assert x.back((2, 4)) and not x.places.whole(2)
    x.cards[3].kill()                                                                           # (its copies go with it: now the place is nobody's)
    until = time.monotonic() + 5
    while not x.back((1, 2, 4)):
        assert time.monotonic() < until
        time.sleep(0.01)


@pytest.mark.parametrize("where,which", [("room", 0), ("block", 409), ("put", 1)])
def test_a_card_that_dies(rig, where, which):
    x = rig(slow=0.0).there()
    x.wrong([[where, 4, 1, which, "die", 0]])
    t0 = time.monotonic()
    got, report = T.line(x.stages, x.tools, T.order(1))
    assert got is None and "card 4: its process is gone" in report.failed and not report.silent and report.lost == (4,) and x.back((1, 2, 3)) and x.stages.off and time.monotonic() - t0 < 20


def host_process(tmp, slow):
    x = types.SimpleNamespace(board=S.Board.create(os.path.join(tmp, "board"), 5))
    S.THERE_S = 60.0
    stages, tools, n = S.Stages(x.board), T.Tools(os.path.join(tmp, "places"), 0, os.path.join(tmp, "script"), slow), 0
    while True:
        n += 1
        T.line(stages, tools, T.order(n, 9))


def test_the_host_dies_and_another_one_comes(rig, tmp_path):
    x = rig()
    ctx = multiprocessing.get_context("spawn")
    for k in range(2):
        host = ctx.Process(target=host_process, args=(str(tmp_path), 0.002), daemon=True)
        host.start()
        time.sleep(0.2)
        until = time.monotonic() + 240
        while True:                                                                             # (its board stands, and a prompt of its is under way)
            assert time.monotonic() < until
            b = S.Board(str(tmp_path / "board"))
            if int(b.head[S.PID]) == host.pid and int(b.head[S.SEQ]) >= 2 and int(b.words[2][S.DONE]) >= 2:
                break
            time.sleep(0.001)
        os.kill(host.pid, signal.SIGKILL)
        host.join()
        while not all(int(b.words[r][S.STATE]) == S.FREE for r in PARTNERS):
            assert time.monotonic() < until
            time.sleep(0.01)
        assert all(x.places.whole(s) for s in (1, 2, 4, 5))
    x.board = S.Board.create(str(tmp_path / "board"), 5)
    x.stages = S.Stages(x.board)
    o = T.order(10**6)                                                                          # (the toy's links outlive a host)
    assert T.right(o, T.line(x.stages, x.tools, o)[0]) and x.back()


@pytest.mark.parametrize("aside", [True, False])
def test_the_two_v100s_never_compute_at_once(rig, tmp_path, aside):
    log, rng = str(tmp_path / "when"), random.Random(5)
    x = rig(slow=0.0, aside=aside, log=log)
    x.wrong([["block", r, n, 100 * k + b, "sleep", 0.02 * rng.random()] for r, b in ((3, 3), (4, 9)) for n in range(1, 5) for k in range(25)])
    for n in range(1, 5):
        o = T.order(n, 25, 8)
        assert T.right(o, T.line(x.stages, x.tools, o)[0])
    a, b = ([tuple(map(int, l.split())) for l in open(f"{log}-{r}")] for r in (3, 4))
    both = sum(p < v and u < q for p, q in a for u, v in b)
    assert len(a) == len(b) == 100 and (both == 0) == aside
