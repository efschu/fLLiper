# SPDX-License-Identifier: Apache-2.0
"""The exchange of experts under a server that goes on computing (the world: ``swap_rounds_world_1228``): five processes, real bytes, a checksum at every read, fixed halts instead of waiting.

What has to hold, whatever the exchange does: every expert is computed by one card in every round, out of a row that holds his bytes. So a row that is loaded anew is nobody's on every rank, from the round its last expert
has left it until the new one is there, and no round that is launched already reads it; a copy that breaks leaves it to nobody; whoever is written over has his bytes at home, where every rank's table names him; and a row
of a V100 keeps its memory until everybody who copies out of it is through.

``WRONG`` turns the order round on purpose, one thing at a time: the world has to see it."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import swap_rounds_world_1228 as W  # noqa: E402

from flliper.srt import formhp_table_gate as TG  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

H, C, L, E, OWN, LENT = W.H, W.C, W.L, W.E, W.OWN, W.LENT
ORDERS = ("copies first", "rounds first", "by lot")
#: the exchange's switches: all of them on, one of them off, all of them off, the code's defaults (where a test does not say it, the file's environment does)
SWITCHES = {"RECORD_FIRST": "FLLIPER_FORMHP_RECORD_FIRST", "RAM_FAR": "FLLIPER_FORMHP_RAM_FAR", "PEER_RAM_LANE": "FLLIPER_FORMHP_PEER_RAM_LANE", "RAM_ONE_JOB": "FLLIPER_FORMHP_RAM_ONE_JOB"}


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    c = W.Partners(tmp_path_factory.mktemp("five") / "file")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def _clean():
    yield
    TG.reset_for_tests()


def _off(mp, off):
    for k, name in SWITCHES.items():
        if off == "the defaults":
            mp.delenv(name, raising=False)
        else:
            mp.setenv(name, "0" if off in (k, "all of them") else "1")


def _topics(seed=1, every=40, n=14):
    """A new topic every ``every`` rounds."""
    rng, topics = np.random.default_rng(seed), [np.random.default_rng(100 * seed + i).permutation(E)[:n] for i in range(16)]
    return lambda i: W.asked(rng, topics[i // every])


def _fields():
    """(The counts here are of single copies, one a field, and were taken with EXL3's six.)"""
    return len(W.FIELDS[0]) / 6


def _busy(w):
    """The premise: the exchange was at work all the time, in the lent rows too, and copies were written while rounds stood on the card."""
    S = BX.STATS
    assert w.d.control.n_sent > 20 and S.get("lent_fills", 0) > 10 and S.get("lent_outs", 0) > 10 and w.card.n_into > 100 * _fields(), (w.d.control.n_sent, S.get("lent_fills"), S.get("lent_outs"), w.card.n_into)


@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("off, order", [(off, order) for off in ("none", "the defaults", "all of them") for order in ORDERS] + [(off, "by lot") for off in SWITCHES])
def test_every_round_finds_every_expert_once_and_whole(monkeypatch, cards, off, order, late):
    _off(monkeypatch, off)
    w = W.Server(monkeypatch, cards, order=order, late=late)
    w.run(_topics(), 160)
    _busy(w)
    assert order != "copies first" or w.card.n_under > 50 * _fields()
    w.quiet()


WHO = ("a prompt", "the K/V", "PF2b", "the pipeline")
MOMENTS = ("ordered", "under way", "there", "the switch is open")


def _moment(w, moment):
    """True where the exchange stands at that point with a load into a lent row (or, for the open switch, with somebody who leaves one)."""
    into = [f for f in w.bx.flights if any(int(t) == H and int(r) >= OWN for t, _l, r in f.rows)]
    if moment == "ordered":
        return bool(into) and bool(w.card.hand.jobs)
    if moment == "under way":
        return any(w.bx._state(f) == "wait" for f in into) and not w.card.hand.jobs
    if moment == "there":
        return any(w.bx._state(f) == "ready" for f in into)
    return w.d.job is not None and any(int(m[2]) == H and int(m[3]) >= OWN for m in w.d.job.moves)


@pytest.mark.parametrize("moment", MOMENTS)
@pytest.mark.parametrize("who", WHO)
@pytest.mark.parametrize("off", ["none", "the defaults", "all of them"])
def test_somebody_takes_rows_while_the_exchange_is_at_work(monkeypatch, cards, off, who, moment):
    """The rows an exchange had in hand are somebody else's at once, and what he writes there is nobody's expert."""
    _off(monkeypatch, off)
    w, ask, met = W.Server(monkeypatch, cards, order="by lot", seed=3), _topics(2, 25), []
    act = {"a prompt": w.prompt, "the K/V": lambda: w.kv_grows(ask(w.n)), "PF2b": lambda: w.pf2b(ask(w.n)), "the pipeline": w.pipeline}[who]
    for i in range(220):
        due = len(met) < 4 and i > 12 + 30 * len(met)
        w.card.hand.held = due and moment == "ordered"               # (the thread has not come to it yet)
        w.round(ask(i))
        held, w.card.hand.held = w.card.hand.held, False
        if due and _moment(w, moment):
            met.append(i)
            assert not held or w.card.hand.jobs
            act()
            if who == "the K/V":
                w.run(lambda _i: ask(i), 6)
                w.lend.grow(LENT, "a decode")
    assert len(met) >= 2, "the moment never came"
    _busy(w)
    w.quiet()


@pytest.mark.parametrize("stops, refuses", [(None, 0), (None, 4), (3, 3), (0, 7)])
@pytest.mark.parametrize("order", ORDERS)
def test_a_copy_that_breaks_leaves_the_row_to_nobody(monkeypatch, cards, order, stops, refuses):
    """Some fields are written, the next one the card does not take. Whoever lay there has gone home before, the one who was to come stays where he is, and the row is used again."""
    _off(monkeypatch, "none")
    w, ask, seen, heard = W.Server(monkeypatch, cards, order=order, seed=5), _topics(3), [], []

    def hear():
        """What the exchange has heard of so far: a group that had set out has failed, or the step that was sending somebody out broke off (a record of the ring is refused right there, and nobody has set out)."""
        heard.append(BX.STATS["failed_groups"] + BX.STATS.get("ram_exchange_errors", 0))

    def breaks():
        hear()
        w.card.engine_stops, w.card.refuses = stops, refuses

    def after():
        l, r = w.card.broken[-1]
        assert w.nobody_in(l, r), f"row {r} of layer {l} is somebody's right behind the copy that broke"
        seen.append((l, r))

    for k in range(3):
        w.once("behind the launch", lambda k=k: w.n > 20 + 30 * k, breaks)
        w.once("", lambda k=k: len(w.card.broken) > k, after)
    again = set()
    for i in range(170):
        w.round(ask(i))
        again |= {x for x in seen if not w.nobody_in(*x)}
    hear()
    assert len(seen) == 3 and again == set(seen)
    assert len(heard) == 4 and all(b > a for a, b in zip(heard, heard[1:])), f"a copy broke and the exchange has not heard of it: {heard}"
    w.quiet()


@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("off", ["none", "all of them"])
def test_whoever_has_lost_his_home_keeps_his_row(monkeypatch, cards, off, late):
    """A lent row's expert goes home without a copy, so his row in the RAM must still be his. Where it is not, before he is chosen or between the choice and the switch, he stays where he is: nobody is loaded into his row.
    Once the switch is open the RAM row is nobody else's to take."""
    _off(monkeypatch, off)
    w, ask, S = W.Server(monkeypatch, cards, order="copies first", late=late, seed=9), _topics(5, 20), BX.STATS
    out, n, open_ = {}, [], []

    def before():
        for e in sorted(w.lend.standby[0]):
            if w.lend.standby[0][e][0] == C:
                w.take_home(0, e)
                out[(0, e)] = int(np.asarray(w.tabs.slot_of)[0, e])
        n.append(len(out))

    def leaving():
        return [m for f in w.bx.flights for m in f.moves if int(m[2]) == H and int(m[3]) >= OWN and int(m[4]) == C and (int(m[0]), int(m[1])) not in out]

    def between():
        for l, e, _t, row, _c, _r in leaving():
            w.take_home(l, e)
            out[(l, e)] = row

    def opened():
        for l, e, t, row, c, r in w.d.job.moves:
            if t == H and row >= OWN and c == C:
                open_.append(r in set(w.d._spares(l, C, set())) - set(w.bx.reserved().get((C, l), ())))

    w.once("behind the launch", lambda: w.n == 10, before)
    w.once("behind the scan", lambda: w.n > 30 and bool(leaving()), between)
    w.once("", lambda: w.n > 60 and w.d.job is not None and any(m[2] == H and m[3] >= OWN and m[4] == C for m in w.d.job.moves), opened)
    for i in range(140):
        w.round(ask(i))
        T, SL = np.asarray(w.tabs.tier_of), np.asarray(w.tabs.slot_of)
        for (l, e), row in out.items():
            assert T[l, e] == H and SL[l, e] == row, f"round {w.n}: layer {l} expert {e} has left row {row} of the 5090 for a home he has not got any more"
    assert n and len(out) > n[0] > 0 and S.get("lent_no_standby", 0) > 0 and w.d.skips.get("bufswap_flip_cpu_unbacked", 0) > 0 and S["lent_outs"] > 5      # both cases came, the others went on
    assert open_ and not any(open_)


@pytest.mark.parametrize("way, begun", [(way, True) for way in W.WAYS_OUT] + [("the RAM", False), ("another card", False)], ids=lambda x: x if isinstance(x, str) else "under way" if x else "still in the line")
def test_he_leaves_a_v100_while_he_is_copied_out_of_his_row(monkeypatch, cards, way, begun):
    """The host has dropped the group and sends him another way. His row's memory goes with him there: not before the copy that runs is through, and one that has not begun does not begin any more."""
    _off(monkeypatch, "none")
    w, ask, met = W.Server(monkeypatch, cards, order="copies first", seed=11), _topics(6), {}

    def go():
        (l, e), met["n"] = w.one_on(), w.n
        v = int(np.asarray(w.tabs.tier_of)[l, e])
        met["who"], met["row"] = (l, e), (v, l, int(np.asarray(w.tabs.slot_of)[l, e]))
        cards.all(W.HOLD, W.STAND)
        if not begun and way == "another card":
            for t in (W.P1, W.P2):
                cards.ask(t, W.HOLD, W.DEAF), cards.answer(t)                    # (the 3080 has not said that its row is clear)
        cards.ask(v, W.LOCKED, int(way.endswith("registered"))), cards.answer(v)
        if not begun and way == "the RAM":                                       # (every page-locked row is taken)
            others = []
            while len(others) < 4:
                x = w.one_on((v,), but=[(l, e), *others])
                others.append(x)
                w.order_out(way, *x)
        met["cmds"], met["came"] = w.order_out(way, l, e)
        cards.all(W.POLL, 0), cards.all(W.POLL, 0)                               # the orders are taken, the copies stand
        assert w.board.status(*met["cmds"][-1])[0] == W.LN.PENDING
        w.goes_another_way(l, e)

    w.once("behind the late look", lambda: w.n > 15 and w.d.job is None and not w.bx.switched and w.d.state == w.d.IDLE and w.one_on() is not None, go)
    w.once("", lambda: "cmds" in met and all(w.board.status(*c)[0] != W.LN.PENDING for c in met["cmds"]), lambda: met.update(whole=met["came"]() == W.SUM[met["who"]]))     # (before anybody is given the row)
    gone = 0
    for i in range(100):
        w.round(ask(i))
        if met and not gone and w.used and w.sh.seen[0, w.used % W.DEEP][met["who"]] == 1:
            gone = w.n                                                           # the processor has computed him, he has left on every card: whoever has not copied yet does it now
            assert begun or way != "another card" or w.board.status(*met["cmds"][-1])[0] == W.LN.PENDING
            cards.all(W.HOLD, 0)
    st = [w.board.status(*c)[0] for c in met["cmds"]]
    assert gone and st == [W.LN.DONE if begun else W.LN.FAIL] * len(st) and met["whole"] == begun
    w.quiet()


@pytest.mark.parametrize("card", [W.V1, W.V2])
def test_a_copy_breaks_just_when_the_record_makes_a_home_of_it(monkeypatch, cards, card):
    """The host is wrong about a load of a V100: it switches before the card has answered, and the load comes to nothing. The card has half an expert in the row. Nobody computes with him: the card refuses the record, and the
    host says so by name before a result of that round is used."""
    from flliper.srt.layers.moe import formhp_control as FC

    _off(monkeypatch, "none")
    w, ask, met = W.Server(monkeypatch, cards, order="copies first", seed=13), _topics(7), []
    real = w.bx._state

    def state(f):
        if any(x.kind == "peer" and x.seat == W.SEAT[card] and x.ring_id == W.LN.RING_RAM_IN for x in f.loads) and f.moves and w.n > 15:
            met.append(w.n)
            return "ready"
        return real(f)

    def turn():
        cards.ask(card, W.HOLD, W.STAND), cards.answer(card)
        cards.ask(card, W.BREAK, 99), cards.answer(card)
        monkeypatch.setattr(w.bx, "_state", state)

    w.once("behind the launch", lambda: w.n > 15, turn)
    with pytest.raises(FC.FormhpControlError):
        w.run(ask, 120)
        raise RuntimeError("nobody said anything")
    assert met and w.bad and not any("does not hold" in b for b in w.bad)                    # (he is nobody's in that round: the others have the record, this card has not)
    assert all(int(b.split()[1]) > w.used for b in w.bad)


def _no_wait(w, mp):
    """The copies of the 5090 stand behind nothing."""
    mp.setattr(W.Line, "wait_stream", lambda self, other: None)
    mp.setattr(W.Line, "wait_event", lambda self, ev: None if self is not w.card.rounds else self.q.append(("wait", ev)))


def _before_the_record(w, mp):
    """The next expert's copy begins when it is decided that the one in the row leaves."""
    real = w.bx._leave

    def leave(moves):
        for l, _e, _t, r, _c, _to in moves:
            T, R = np.asarray(w.tabs.tier_of), np.asarray(w.tabs.cpu_row)
            e = int(np.flatnonzero(T[l] == C)[0])
            w.bx._ram_in().land(l, e, H, int(R[l, e]), r)
        return real(moves)

    mp.setattr(w.bx, "_leave", leave)


def _not_there_yet(w, mp):
    """A group for the 5090 switches when its copies are ordered."""
    real = w.bx._state
    mp.setattr(w.bx, "_state", lambda f: "ready" if all(x.kind == "host" for x in f.loads) and not f.p2p_down else real(f))


def _home_written_over(w, mp):
    """Somebody writes into the RAM row a lent row's expert came from, and no book hears of it."""
    def spoil():
        for l, d in w.lend.standby.items():
            for _e, (_t, r) in d.items():
                w.sh.put(C, l, r, W.GONE)
    w.blind = True                                                    # (the world looks at the standbys by itself: here it has to find it in a round)
    w.once("behind the scan", lambda: w.n > 30, spoil)


def _back_after_a_break(w, mp):
    """The copy breaks, and the table names the one who lay there before again."""
    last = {}

    def edit(real=w._edit):
        def f(m, cells, non_blocking=False):
            for l, e, t, _s, _r in np.asarray(cells, np.int64).reshape(-1, 5).tolist():
                if t == C and int(np.asarray(w.live.tier_of)[l, e]) == H:
                    last[(l, int(np.asarray(w.live.slot_of)[l, e]))] = e
            return real(m, cells, non_blocking)
        return f

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    mp.setattr(SC, "apply_cells", edit())
    w.once("behind the launch", lambda: w.n > 25, lambda: setattr(w.card, "refuses", 4))

    def again():
        l, r = w.card.broken[-1]
        w.card.T[l, last[(l, r)]], w.card.S[l, last[(l, r)]] = H, r
    w.once("", lambda: bool(w.card.broken) and w.card.broken[-1] in last, again)


def _round(d):
    def f(w, mp):
        """A partner takes the record over a round too early, or too late."""
        real = w.ctl.send

        def turn():                                                  # (once the records go out beside the rounds, and nobody asks a card for its word any more)
            mp.setattr(w.ctl, "send", lambda cells, fp, **k: real(cells, fp, **{**k, "stamp": int(k["stamp"]) + d} if k.get("stamp") else k))
            mp.setattr(w.TG, "accept", lambda *_a, **_k: None)
            mp.setattr(w.ctl, "verify", lambda **_k: True)

        w.once("before the tick", lambda: w.d.commit_ev_stats.get("own_stream", 0) > 3 and w.ctl.acked(), turn)
    return f


WRONG = {"the copies wait for no round": (_no_wait, "copies first"), "the copy begins before the record": (_before_the_record, "copies first"), "at home before the bytes": (_not_there_yet, "rounds first"),
         "the home is written over": (_home_written_over, "copies first"), "back in the row behind a break": (_back_after_a_break, "copies first"),
         "a partner a round early": (_round(-1), "copies first"), "a partner a round late": (_round(1), "copies first")}


@pytest.mark.parametrize("what", list(WRONG))
def test_the_world_sees_a_wrong_order(monkeypatch, cards, what):
    _off(monkeypatch, "none")
    turn, order = WRONG[what]
    w = W.Server(monkeypatch, cards, order=order, seed=7)
    turn(w, monkeypatch)
    with pytest.raises(AssertionError) as got:
        w.run(_topics(4, 25), 160)
        raise RuntimeError(f"{what}: nobody noticed")
    assert w.bad, got.value
