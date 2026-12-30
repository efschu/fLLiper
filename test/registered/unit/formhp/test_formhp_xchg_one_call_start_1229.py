# SPDX-License-Identifier: Apache-2.0
"""The exchange's one call (formhp_xchg_plan) with all that a start of DeepSeek-V4.1 has, and what it says where the steps decide.

The worlds it was written with (test_formhp_xchg_plan_1229) have the 5090's lent rows, but none of the partner cards' (formhp_partner_lend). A start has: 37 rows in two layers of each 3080, 17 in two layers of each V100. Some of
them are always reserved, the empty rows themselves or the RAM rows of the experts who live in them; the call took that for a prompt that takes rows back, so on the cards the steps decided every single scan, and nothing said
so. :class:`Start` has those rows, the chain of the 5090 and the 3080s with the V100s outside of it, the exchange's own budget and its own way from card to card. Every row's bytes are looked at behind every round: whoever
lives in a lent row still has his in RAM, and what a prompt staged in an empty one stays there."""

from __future__ import annotations

import ast
import inspect
import os
import textwrap
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_order_broken_1229 as TB
import test_formhp_partner_lend_1225 as TP
import test_formhp_xchg_plan_1229 as TX
from test_formhp_xchg_plan_1229 import C, H, P1, P2, V1, V2, _clean, _library  # noqa: F401

from flliper.srt import formhp_graph_window as GW
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_partner_lend as PL
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_xchg_batch as XB
from flliper.srt.layers.moe import formhp_xchg_plan as XP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

TR, SEAT = TX.TR, TX.TR.SEAT
TAILS = {P1: (0, 1), P2: (2, 0), V1: (1, 2), V2: (0, 2)}                     # two layers a card, as at a start: a layer has the lent rows of two cards or three


class _Partners:
    """Rows of the partner cards lent, over a world of played cards: experts out of the RAM live there in a decode, a prompt's staging lies there while one is read."""

    def _lend(self, mp, loaders):
        by = {}
        for t, ls in TAILS.items():
            for l in ls:
                first = self.caps[(l, t)]
                self.caps[(l, t)] = first + TP.N
                self.cards[(l, t)] = np.concatenate([self.cards[(l, t)], np.full(TP.N, TP.GARBAGE, np.int32)])
                by.setdefault(t, {})[l] = (first, TP.N)
        self.stats = np.zeros((5, PC.N_ST))
        self.on_card = {t: TP.Card(self, t, v) for t, v in by.items()}
        for p, t in zip(loaders, SEAT):
            c, was = self.on_card[t], p.booked
            c.tie(p)

            def booked(cmd, c=c, was=was):
                if was is not None:
                    was(cmd)
                if cmd.ring_id not in (LN.RING_RAM_OUT, LN.RING_P2P_OUT):
                    sh = c.data._shadow
                    for k in [k for k, r in sh.items() if (k[0], r) == (cmd.layer, cmd.dst_row)]:      # (whoever had landed there before is written over: PeerSwapData._shadow_invalidate)
                        del sh[k]
                    sh[(cmd.layer, cmd.expert)] = cmd.dst_row
            p.booked = booked
        self.d.control = NS(late_expert_open=lambda s, l, e: False, lazy_seats=frozenset({SEAT[V2]}), n_sent=0, acked_nowait=lambda: True, layout=NS(max_cells=1024))
        lanes, _rows = self.bx._p2p_ctx()                                    # (the stand-ins of the lanes; whether there is a way is the exchange's own question)
        lanes.paths.reason = lambda a, b: "a stand-in's cards"
        self.d.mailbox.bar = lanes
        mp.delattr(self.bx, "_p2p_ctx")
        self.partner = PL.PartnerLend(self.d, by, stats=lambda t: self.stats[1 + SEAT[t]])
        mp.setitem(PL._ST, "lend", self.partner)
        for k, v in (("QUIET_S", 0.0), ("AGAIN_S", 0.0), ("FILL_S", 1.0), ("WAIT_S", 60.0)):      # (nothing by the clock on the wall)
            mp.setattr(PL, k, v)
        self.reading, self.lived = False, 0

    def commit(self):
        p, job, cells = self.partner, self.d.job, np.asarray(self.d.job.ring_cells, np.int64).tolist()
        home = p.job is not None and int(getattr(job, "id", -1)) == p.job
        out = [m for m in job.moves if int(m[3]) in p.rows.get((int(m[2]), int(m[0])), ())]
        assert home or not out, f"the exchange sends somebody out of a lent row: {out}"
        super().commit()
        PL.note_moves(job.moves)
        for c in self.on_card.values():
            c.mail.append(cells)
            c.apply()

    def round(self, R):
        if not self.reading:
            try:
                PL.tick(False, lambda: 0, True)
            except TB.Broken:                                                # (in front of what it catches itself: formhp_scheduler_hooks asks it at every pass of the server's loop)
                pass
        super().round(R)

    def boundary(self):
        d = self.d
        if d.job is not None:
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            self.commit()
        else:
            SC.CascadeSwapDriver._advance(d)
        for p in self.peers * 4:
            p.poll()

    def prompt(self, rows=1000, torn=False):
        """Whoever lives in the lent rows of a partner card goes home, the cards stage in all of them; the decode goes on beside the prompt. ``torn``: orders have broken off. A card with somebody in there who waits for a switch
        that will not come stages in its free memory, and there the host may hand it no more than its small ring."""
        PL.tick(True, lambda: rows, False)
        PL.before_prefill(rows, self.boundary)
        said, self.staged = {t for t in TAILS if self.partner.theirs(t)}, {t for t, c in self.on_card.items() if c.stage_pass(TP.N)}
        assert said <= self.staged and (torn or said == set(TAILS)), f"the host hands out the experts for passes that stage in the lent rows of {said}, they do on {self.staged}: {[c.why for c in self.on_card.values()]}"
        self.reading = True
        self.check()

    def read(self):
        self.reading = False

    def check(self):
        super().check()
        p = self.__dict__.get("partner")
        if p is None:
            return
        T, S = np.asarray(self.tables.tier_of), np.asarray(self.tables.slot_of)
        for (t, l), b in p.book.items():
            for e, (r, h) in b.items():
                assert (int(T[l, e]), int(S[l, e])) == (t, r)
                got = self.d.store.cpu[l][h].gu.numpy()[:4].view(np.int32)[0]
                assert got == TR.name_of(l, e), f"layer {l}: expert {e} lives in a lent row of card {t} and goes home to the RAM row {h}, there lies {got}"
                self.lived += 1
        if self.reading:
            for (t, l), rows in p.rows.items():
                assert t not in self.staged or (self.cards[(l, t)][rows.start:rows.stop] == TP.GARBAGE).all(), f"layer {l}, card {t}: somebody came into the rows a prompt stages in"
        bad = {k: p.n[k] for k in ("unasked", "strays", "overwritten") if p.n[k]}
        assert not bad and not p.stray and p.off == "", (bad, p.stray, p.off)


class Start(_Partners, TX.Lending):
    """.. and rows of the 5090 lent; the 5090 copies between its rows and the 3080s' itself, the V100s change places over the RAM."""

    def __init__(self, mp):
        super().__init__(mp)
        self._lend(mp, self.peers)


class _Crossing(TX.Crossing):
    """Its round with the switch as a step of its own."""

    def commit(self):
        d, job = self.d, self.d.job
        T, S, R = self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
        for l, e, t, s, r in np.asarray(job.ring_cells, np.int64).tolist():
            T[l][e], S[l][e], R[l][e] = t, s, r
        for own in (False, True):
            for l, e, st, sa, dt, da in job.moves:
                row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                if row >= 0:
                    d.holder.setdefault(int(l), {})[row] = int(e)
        self.tables.gen += 1
        d.job, d.state = None, d.IDLE

    def round(self, R):
        d = self.d
        d._replay_tick = True
        if d.job is not None:
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            self.commit()
        else:
            SC.CascadeSwapDriver._advance(d)
        d._replay_tick = False
        PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.n_round = self.__dict__.get("n_round", 0) + 1
        self.ex.heat += 1e-6
        self.bx.after_launch()
        for p in self.peers:
            p.poll()
        self.check()


class StraightStart(_Partners, _Crossing):
    """.. and the V100s and the 3080s change places straight from card to card, as in the server; no row of the 5090 is lent."""

    def __init__(self, mp):
        super().__init__(mp)
        self._lend(mp, next(x.cell_contents for x in self.peers[0].poll.__closure__ if isinstance(x.cell_contents, list)))


def _life(mp, how, *, make=Start, rounds=30, seed=3, beside=True):
    """Three topics, a prompt in front of each: the first third of a topic's rounds goes on beside it. -> ([round] every move that set out, the tables at the end, scans, how many of them were decided in one call, the world)."""
    mp.setenv(XP.ENV, how)
    mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
    mp.setenv(PM.RULE_ENV, "share")                                          # (as DeepSeek-V4.1's row in formhp_model_switches has it)
    mp.setattr(GW, "tick_beside", lambda: beside)
    w, rng, clock, seen, keep, out = make(mp), np.random.default_rng(seed), TX._Clock(), set(), [], []
    mp.setattr(time, "monotonic", clock)
    w.bx.cpu_first_budget_s = w.bx.take_budget_s = 0.0
    w.bx._ram_rf.pool = TX._AtOnce()
    n0 = {k: BX.STATS.get(k, 0) for k in ("xchg_scans", "xchg_one_call", "xchg_one_call_not")}
    for a, b in ((24, 44), (4, 24), (14, 40)):
        w.prompt()
        for i in range(rounds):
            if i == rounds // 3:
                w.read()
            clock.next()
            R = np.zeros((TR.L_, TR.E_))
            for l in range(TR.L_):
                R[l, rng.choice(np.arange(a, b), 8, replace=False)] = 1.0
                R[l, rng.integers(0, TR.E_, 2)] += 1.0
            w.round(R)
            new = [f for f in w.bx.flights + w.bx.switched if id(f) not in seen]
            seen.update(map(id, new)), keep.extend(new)
            out.append(sorted(tuple(map(int, m)) for f in new for m in f.moves))
    scans, one, no = (BX.STATS.get(k, 0) - v for k, v in n0.items())
    return NS(out=out, tables=[np.asarray(x).copy() for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row)], scans=scans, one=one, no=no, w=w)


@pytest.mark.parametrize("make", [Start, StraightStart], ids=["rows of the 5090 lent", "card to card"])
@pytest.mark.parametrize("beside", [True, False], ids=["the tick beside the round", ""])
@pytest.mark.parametrize("seed", [3, 4])
def test_a_start_s_scans_are_decided_in_one_call(monkeypatch, caplog, make, beside, seed):
    """MUTANT (``scan`` leaves it to the steps while the partner cards' lent rows reserve anything): not one scan in one call. With the switch off the same experts change places in every round."""
    before, got = dict(BX.STATS), []
    for how in ("1", "0"):
        TX._reset(before)
        caplog.clear()
        with pytest.MonkeyPatch.context() as mp, caplog.at_level("INFO"):
            mp.setitem(LR._INSTALLED, "lend", None)
            mp.setattr(LR.LendRows, "_book", lambda self: None)
            x = _life(mp, how, make=make, seed=seed, beside=beside)
            x.straight = BX.STATS.get("order_straight", 0)
            x.said = [r.getMessage() for r in caplog.records if r.getMessage().startswith(XP.MARK)]
            got.append(x)
    TX._reset(before)
    a, b = got
    assert a.scans > 60 and a.one > 0.8 * a.scans and a.one + a.no == a.scans, (a.scans, a.one, a.no, a.said)
    assert b.one == 0 and b.no == b.scans, (b.scans, b.no)
    assert sum(XP.MARK + " ON: " in s for s in a.said) == 1 and not any(" ON: " in s for s in b.said)
    assert sum(s.startswith(f"{XP.MARK} not used: {XP.ENV}=0 (") for s in b.said) >= 1, b.said
    assert a.w.partner.n["filled"] > 40 and a.w.lived > 500 and a.w.partner.n["backs"] >= 2, dict(a.w.partner.n)
    assert sum(map(len, a.out)) > 150 and a.straight == b.straight and (a.straight > 5) == (make is StraightStart), (a.straight, b.straight)
    for i, (x, y) in enumerate(zip(a.out, b.out)):
        assert x == y, i
    assert all(np.array_equal(x, y) for x, y in zip(a.tables, b.tables))


class SlowStart(TB._Slow, Start):
    def __init__(self, mp, seed=0):
        super().__init__(mp)
        self.slow(mp, self.peers, seed)


class SlowStraightStart(TB._Slow, StraightStart):
    def __init__(self, mp, seed=0):
        super().__init__(mp)
        self.slow(mp, next(x.cell_contents for x in self.peers[0].poll.__closure__ if isinstance(x.cell_contents, list)), seed)


@pytest.mark.parametrize("how", ["1", "0"], ids=["one call", "the steps"])
@pytest.mark.parametrize("make", [SlowStraightStart, SlowStart], ids=["card to card", "rows of the 5090 lent"])
def test_an_exception_at_any_line_beside_the_partner_cards_lent_rows(monkeypatch, make, how):
    """The test of test_formhp_order_broken_1229 in the world of a start: experts live in the partner cards' lent rows, a prompt takes them back in every topic and stages there while the exchange goes on."""
    def beside(w, n):
        if n % 40 == 10:
            w.prompt(torn=True)
        elif n % 40 == 20:
            w.read()
    w, _lines = TB.any_line(monkeypatch, make, how, files=(*TB.ORDERS, PL), beside=beside)
    assert w.partner.n["filled"] > 40 and w.lived > 500
    w.prompt()                                                               # (all four cards stage in their lent rows again)


@pytest.mark.parametrize("gone", ["the rows", "who lives there"])
def test_without_the_book_of_the_lent_rows_it_goes_wrong(monkeypatch, gone):
    """What keeps the call out of those rows is the scan's book alone (``BufSwapHost.reserved``) and that whoever lives there does not move (``PartnerLend.fix``): without either the world of the test above breaks."""
    if gone == "the rows":
        monkeypatch.setattr(PL.PartnerLend, "reserved", lambda self: {})
    else:
        monkeypatch.setattr(PL.PartnerLend, "fix", lambda self, movable: None)
    monkeypatch.setattr(LR.LendRows, "_book", lambda self: None)
    with pytest.raises(AssertionError, match="lent row|a prompt stages in|unasked|strays|overwritten"):
        _life(monkeypatch, "1")


@pytest.mark.parametrize("lends", [False, True], ids=["", "rows of the 5090 lent"])
def test_no_order_goes_to_a_reserved_row_or_moves_who_lives_in_one(lends):
    """The last rows of some partner cards are lent, here and there one of them is empty. Told of them, the call orders nobody into one and nobody out of one; not told, it does both."""
    rng, wrong = np.random.default_rng(7 + lends), {True: 0, False: 0}
    orders = {True: 0, False: 0}
    for _ in range(200):
        x = TX._any_state(rng, 11, 64, True, lends)
        (L, _E), U = x["T"].shape, len(TX.CODES)
        lent = {(l, u, int(x["cap"][l, u]) - 1 - i) for l in range(L) for u in range(1, U) if rng.random() < 0.4 for i in range(int(rng.integers(1, 3)))}
        lives = {(l, u, int(x["SL"][l, e])): e for l in range(L) for u, t in enumerate(TX.CODES) for e in np.flatnonzero(x["T"][l] == t).tolist()}
        there = {(l, lives[(l, u, r)]) for l, u, r in lent if (l, u, r) in lives}
        empty = sorted((l * U + u, r) for l, u, r in lent if (l, u, r) not in lives)
        for told in (True, False):
            k = dict(x, movable=x["movable"].copy(), ready=x["ready"].copy())
            if told:
                for l, e in there:
                    k["movable"][l, e] = False
                k["cell"], k["row"] = x["cell"] + [c for c, _r in empty], x["row"] + [r for _c, r in empty]
            for o in XP.decide(**k)[0].tolist():
                _kind, l, hot, _a, _ra, u, r, cold, _ca, _rc, v, rv = o
                orders[told] += 1
                wrong[told] += (l, u, r) in lent or (l, v, rv) in lent or (l, hot) in there or (l, cold) in there
    assert wrong[True] == 0 and wrong[False] > 100 and orders[True] > 500, (wrong, orders)


# ------------------------------------------------------------------------------------------------------------------------------------------ why the steps decide
def _said(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(XP.MARK + " not used: ")]


def test_every_scan_the_steps_decide_has_a_reason_that_is_said(monkeypatch, caplog):
    """Once when it holds for the first time, and once a minute how often each did; the line of the exchange counts them."""
    w, scan = TX._one_scan(monkeypatch)
    bx, d = w.bx, w.d
    assert scan()
    n, clock = BX.STATS.get("xchg_one_call_not", 0), time.monotonic
    cases = [(f"{XP.ENV}=0", lambda mp: mp.setenv(XP.ENV, "0")), ("2 buffer rows a layer and card", lambda mp: mp.setattr(BS, "BUFFER_ROWS", 2)),
             (f"the exchange with the RAM goes by another rank ({RR.RULE_ENV})", lambda mp: mp.setenv(RR.RULE_ENV, "looks")), (f"the 5090 goes by another rank ({PM.RULE_ENV}=looks)", lambda mp: mp.setenv(PM.RULE_ENV, "looks")),
             ("no direct way between the 5090 and a 3080", lambda mp: mp.setattr(bx, "_p2p_ctx", lambda: None)), ("this start's exchange has no step with the RAM", lambda mp: mp.setattr(bx._ram_rf, "on", False)),
             (f"{XB.ENV_ON}=0", lambda mp: mp.setenv(XB.ENV_ON, "0")), ("the 5090 may begin 1 exchanges a scan, it has 3 layers", lambda mp: mp.setattr(bx._promo_budget, "per_scan", lambda n: 1)),
             ("a card of the chain is slower than the 3080s", lambda mp: mp.setattr(BX, "_chain_of", lambda _d: NS(t3080=(P1, P2), v100=(V1, V2)))),
             ("a card is out of the running server", lambda mp: mp.setattr(d, "cpu_rows_passing", {0: {7}}, raising=False)), ("FLLIPER_FORMHP_PROMO_NATIVE=0", lambda mp: mp.setattr(PM, "native_on", lambda: False)),
             ("the library is being built", lambda mp: (mp.setitem(PM._NATIVE, "lib", None), mp.setitem(PM._NATIVE, "done", True), mp.setitem(PM._NATIVE, "why", ""))),
             ("there is no library (RuntimeError: make not found)", lambda mp: (mp.setitem(PM._NATIVE, "lib", None), mp.setitem(PM._NATIVE, "done", True), mp.setitem(PM._NATIVE, "why", "RuntimeError: make not found"))),
             ("a round of the C++ decode RUN has its own share of the thread", lambda mp: (mp.setattr(d, "_run_tick", True, raising=False), mp.setenv(XB.ENV_RUN, "100000")))]
    no_v100 = ("this start's exchange has no step with the RAM", "a card of the chain is slower than the 3080s")
    with caplog.at_level("INFO"):
        for i, (why, how) in enumerate(cases):
            caplog.clear()
            with monkeypatch.context() as mp:
                how(mp)
                for _ in range(3):
                    assert not scan(turns=0 if why in no_v100 else 1), why
            assert [s.startswith(f"{XP.MARK} not used: {why} (1 scans)") or f"; {why} (1 scans)" in s for s in _said(caplog)] == [True], (why, _said(caplog))
            assert BX.STATS["xchg_one_call_not"] - n == 3 * (i + 1) and scan(), why
        caplog.clear()
        clock.t += XP.SAY_S
        monkeypatch.setenv(XP.ENV, "0")
        assert not scan()
    said = _said(caplog)
    assert len(said) == 1 and f"{cases[-1][0]} (2 scans)" in said[0] and f"{XP.ENV}=0 (1 scans)" in said[0] and "| 1 scans decided in one call since the last such line, " in said[0], said
    assert "xchg_one_call_not=" in bx.line()


def test_rows_on_their_way_back_and_tables_that_are_not_taken_are_said(monkeypatch, caplog):
    monkeypatch.setattr(LR.LendRows, "_book", lambda self: None)
    w, scan = TX._one_scan(monkeypatch, make=TX.Lending)
    assert scan()
    with caplog.at_level("INFO"):
        w.lend.draining = True
        assert not scan()
        w.lend.draining = False
        with monkeypatch.context() as mp:
            mp.setenv(XP.LH.ENV, "0")
            assert not scan()
        with monkeypatch.context() as mp:
            mp.setattr(XP, "decide", lambda **k: None)
            assert not scan()
    said = _said(caplog)
    assert [s[len(XP.MARK) + len(" not used: "):].split(" (")[0] for s in said] == ["the 5090's lent rows are on their way back", f"{XP.LH.ENV}=0", "the library did not take the tables"], said


def test_no_way_out_of_the_scan_is_silent():
    """Three functions of a day stayed off on the cards and nothing said so. Whoever leaves ``scan`` to the steps gives a reason."""
    f = ast.parse(textwrap.dedent(inspect.getsource(XP.scan))).body[0]
    inner = {id(n) for g in ast.walk(f) if isinstance(g, (ast.FunctionDef, ast.Lambda)) and g is not f for n in ast.walk(g)}
    outs = [n for n in ast.walk(f) if isinstance(n, ast.Return) and id(n) not in inner]
    rest = [n for n in outs if not (isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "no" and n.value.args)]
    assert len(outs) > 10 and rest == [f.body[-1]] and isinstance(rest[0].value, ast.Tuple), [ast.unparse(n) for n in rest]      # (.. and it does not fall off its end either)
    call = [ln for ln in inspect.getsource(BX.BufSwapHost._scan_now).splitlines() if "got_ = " in ln]
    assert len(call) == 1 and "XP.not_used(" in call[0], call
