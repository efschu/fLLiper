# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SAME-AGAIN: the passes of a long prompt between its first and its last take the width and the room worked out for one of them, until something changes.

Real are the hook in front of a pass (``chunk_fit_width``) with the tree and the matcher behind it, the sizing object with its width, its room, its measurement and its booking, the household and the pass
pool's accounts. The card is a sum, a pass is a number of rows that has been read."""
from __future__ import annotations

import importlib.util
import inspect
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_kvstream as kvs
from flliper.srt import formhp_pdconc as pdc
from flliper.srt import formhp_peer_vram as pv
from flliper.srt import formhp_pf2b_exec as pf2b
from flliper.srt import formhp_pf2b_switches as switches
from flliper.srt import formhp_pfpool as pool
from flliper.srt import formhp_piece as piece
from flliper.srt import formhp_same_again as SA
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt import formhp_vram_haus as VH
from flliper.srt import formhp_vram_ledger as led
from flliper.srt.layers.moe import formhp_cold_stream as cold
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _file(name):
    spec = importlib.util.spec_from_file_location("_same_again_" + name[:-3], pathlib.Path(__file__).with_name(name))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


AG, SL = _file("test_formhp_match_again_1224.py"), _file("test_formhp_soft_line_1224.py")
MIB, LV = 1 << 20, SL.LV
LONG = 200_000


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (SA.ENV, H.SHORT_REST_ENV, cf.SMALL_PASS_ROOM_ENV, cf.SOFT_LINE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_WHOLE_REST", "0")
    for m, names in ((kvs, ("_STAGE", "_ASTAT", "_WAY")), (pool, ("_CTX", "_EMPTY", "_LASTPASS", "STATS", "_PASS", "_LEND"))):      # what the hook tells the pass stays in this file
        for name in names:
            monkeypatch.setattr(m, name, dict(getattr(m, name)))
    monkeypatch.setattr(pool, "_OUTSIDE", [])
    SA._REC["rec"] = None
    SA.PROMPT.clear()
    cf.PASS_LESS.update(n=0, low_mib=None)
    yield
    SA._REC["rec"] = None
    SA.PROMPT.clear()
    cf._ACTIVE_FIT[:] = []
    VH.reset_for_tests()


class Prompt:
    """A prompt read piece by piece, the way the scheduler does it: the hook gives the width, the pass runs, its rows are the request's prefix."""

    def __init__(self, monkeypatch, tokens=LONG, free=2600.0, price=lambda r: 420.0 + 0.11 * r, base=16384):
        self.w = SL.World(monkeypatch, 126, free, price_of=price)
        self.fit, self.srv, self.base = self.w.fit, AG.Server(), base
        self.s = self.srv.s
        self.s._formhp_chunk_fit = self.fit
        self.s.chunked_req, self.asked, self.booked, self.lowest = None, [], [], 1e9
        self.req = AG.Req(range(tokens), "long")
        self.s.waiting_queue.append(self.req)
        decide, book = cf.ChunkFit.decide, cf.ChunkFit._book_pass
        monkeypatch.setattr(self.fit, "decide", lambda *a, **k: self.asked.append(self.s.forward_ct) or decide(self.fit, *a, **k))
        monkeypatch.setattr(self.fit, "_book_pass", lambda *a: self.booked.append((self.s.forward_ct, a[1], a[2])) or book(*a))

    @property
    def done(self):
        return len(self.req.prefix_indices)

    def runs(self, rows):
        """The pass of ``rows`` rows."""
        self.s.forward_ct += 1
        self.fit.note_forward(self.s.forward_ct, rows)
        self.lowest = min(self.lowest, self.w.card.free() - self.w.price_of(rows))
        self.req.prefix_indices = range(self.done + rows)
        self.s.chunked_req = self.req if self.done < len(self.req.origin_input_ids) else None
        SA.note_end(self.s)

    def piece(self):
        """-> (rows, was it worked out)."""
        n = len(self.asked)
        rows = min(H.chunk_fit_width(self.s, self.base), len(self.req.origin_input_ids) - self.done)
        if self.s.waiting_queue and self.s.waiting_queue[0] is self.req:
            self.s.waiting_queue.pop(0)
        self.runs(rows)
        return rows, len(self.asked) > n

    def rest(self):
        out = []
        while self.done < len(self.req.origin_input_ids):
            out.append(self.piece())
        return out


def _going(monkeypatch, **k):
    """A prompt whose third piece went like its second."""
    p = Prompt(monkeypatch, **k)
    assert [p.piece()[1] for _ in range(3)] == [True, True, False]
    return p


# ---- worked out once -------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tokens,free", [(LONG, 2600.0), (LONG, 9000.0), (524_915, 2600.0), (60_001, 2600.0), (8 * 16384, 9000.0)])
def test_the_same_pieces_and_two_thirds_of_the_decisions_gone(monkeypatch, tokens, free):
    with monkeypatch.context() as m:
        m.setenv(SA.ENV, "0")
        ever = Prompt(m, tokens, free).rest()
    p = Prompt(monkeypatch, tokens, free)
    now = p.rest()
    assert len(now) == len(ever) and sum(r for r, _ in now) == tokens and all(d for _, d in ever)
    assert len({r for r, _ in now[1:-1]}) == 1 and max(abs(a - b) for (a, _), (b, _) in zip(now[:-1], ever[:-1])) <= 64, "equal parts of what is left: a page less now and then, worked out each time"
    assert [d for _, d in now] == [True, True] + [False] * (len(now) - 3) + [True], "its first, the first that is a piece of a half-read prompt, its last"
    assert p.lowest >= 400.0


def test_every_piece_is_booked_and_booked_the_same(monkeypatch):
    p = Prompt(monkeypatch)
    now = p.rest()
    per_pass = {}
    for ct, rows, eff in p.booked:
        per_pass[ct] = (rows, eff)
    assert len(per_pass) == len(now) and len(set(list(per_pass.values())[1:-1])) == 1, "a pass's booking ends with the pass: the next one's is made anew"


def test_every_piece_is_measured_and_what_it_teaches_counts(monkeypatch):
    p = _going(monkeypatch)
    seen = []
    monkeypatch.setattr(p.fit, "_peaks", lambda torch, watch: seen.append(p.s.forward_ct) or (0, 0))
    p.piece()
    p.piece()
    assert len(seen) == 2
    p.fit._peaks = lambda torch, watch: (9 * 1024 * MIB, 9 * 1024 * MIB)                 # a pass took far more than ever: another price
    assert p.piece()[1] is True and SA.PROMPT["why"].get("another price") == 1


def test_what_the_coming_pass_reads_of_its_decision_is_its_own(monkeypatch):
    p, prefix, left, reqs = _going(monkeypatch), [], [], []
    monkeypatch.setattr(pool, "set_pass_prefix", prefix.append)
    monkeypatch.setattr(kvs, "set_pass", left.append)
    monkeypatch.setattr(kvs, "set_pass_requests", reqs.append)
    at = p.done
    rows, worked = p.piece()
    assert not worked and prefix == [at] and left == [LONG - at] and [tuple(r) for r in reqs[0]] == [(at, LONG - at)]
    assert p.fit.pass_rest == LONG - at and p.fit.last_width == rows and p.fit._pend is None, "launched: nothing is pending"


def test_the_room_is_not_handed_back_in_front_of_it(monkeypatch):
    p = _going(monkeypatch)
    H.chunk_fit_width(p.s, p.base)
    assert p.fit._pending_decision_rows() > 0


# ---- pieces wider than the scheduler's (FORMHP-PIECE) ----------------------------------------------------------------------------------------------------
def _wide(monkeypatch, tokens=60_000, asked=6144):
    """The scheduler's piece is 4 096 rows; a prompt that is alone is read in pieces of up to ``asked``."""
    monkeypatch.setenv(piece.ENV, str(asked))
    monkeypatch.setattr(piece, "not_ready", lambda rows: None)                           # (its ranges have run)
    monkeypatch.setattr(piece, "STATE", dict(piece.STATE, base=0, cap=0, why=None))
    monkeypatch.setattr(piece, "TOOK", type(piece.TOOK)(maxlen=piece.TOOK.maxlen))
    p = Prompt(monkeypatch, tokens, base=4096)
    p.s.running_batch.reqs.clear()                                                       # (nobody writes)
    return p


def test_pieces_wider_than_the_schedulers_are_worked_out_once_too(monkeypatch):
    """Each of them was worked out: they were held against the scheduler's piece, which none of them is as narrow as."""
    now = _wide(monkeypatch).rest()
    wide = now[1][0]
    assert 4096 < wide <= 6144 and {r for r, _ in now[1:-1]} == {wide}
    assert [d for _, d in now] == [True, True] + [False] * (len(now) - 3) + [True] and SA.PROMPT == {}


@pytest.mark.parametrize("what", ["the switch goes back", "somebody writes", "the table is not read that far"])
def test_a_wide_piece_ends_with_what_allowed_it(monkeypatch, what):
    p = _wide(monkeypatch)
    assert [p.piece()[1] for _ in range(3)] == [True, True, False]
    if what == "the switch goes back":
        monkeypatch.setenv(piece.ENV, "0")
    elif what == "somebody writes":
        p.s.running_batch.reqs.append(object())
    else:
        monkeypatch.setattr(H, "pass_table_read", lambda sched: 1000)
    rows, worked = p.piece()
    assert worked and rows <= 4096 and SA.PROMPT["why"].get("the scheduler's piece") == 1


# ---- worked out anew -------------------------------------------------------------------------------------------------------------------------------------
OTHERS, NEXT = "others or the room", "not that pass's next"


@pytest.mark.parametrize("what,why", [("a request comes", OTHERS), ("one that waited goes", OTHERS), ("one more runs", OTHERS), ("somebody decoded", OTHERS), ("a pass of somebody else", NEXT),
                                      ("the experts come back", OTHERS), ("expert rows are lent", OTHERS), ("a kept room", OTHERS), ("the user keeps memory", OTHERS), ("a pipeline is prepared", OTHERS),
                                      ("a pipeline runs", OTHERS), ("beside the seats", OTHERS), ("it began anew", NEXT), ("another prompt", "nothing to go by yet"), ("it ran narrower", NEXT),
                                      ("the scheduler's piece", "the scheduler's piece"), ("the card has less", "the card has less"), ("a partner card has less", "a partner card has less"),
                                      ("its K/V has no place", "another place for its K/V"), ("it cannot be told", "ZeroDivisionError: division by zero"), ("the switch", "the switch")])
def test_something_has_changed(monkeypatch, what, why):
    p = Prompt(monkeypatch)
    other = AG.Req(AG.text(AG.SHARED + 300, 700_000), "short")
    if what == "one that waited goes":
        p.srv.comes(other)
    assert [p.piece()[1] for _ in range(3)] == [True, True, False]
    s, ex = p.s, p.w.ex
    if what == "a request comes":
        p.srv.comes(other)
    elif what == "one that waited goes":
        s.waiting_queue.clear()
    elif what == "one more runs":
        s.running_batch.reqs.append(object())
    elif what == "somebody decoded":
        monkeypatch.setattr(cf, "DECODE_SEQ", [cf.DECODE_SEQ[0] + 1])
    elif what == "a pass of somebody else":
        s.forward_ct += 1
    elif what == "the experts come back":
        ex._handback = object()
    elif what == "expert rows are lent":
        ex.transient = LV * MIB
    elif what == "a kept room":
        monkeypatch.setattr(p.fit, "_decide_seq", p.fit._decide_seq + 1)
    elif what == "the user keeps memory":
        monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 512 * MIB)
    elif what == "a pipeline is prepared":
        monkeypatch.setattr(pf2b, "attempt_in_prep", lambda: True)
    elif what == "a pipeline runs":
        monkeypatch.setattr(pf2b, "run_ready", lambda: True)
    elif what == "beside the seats":
        monkeypatch.setattr(pdc, "side_read_active", lambda: True)
    elif what == "it began anew":
        p.req.prefix_indices = range(0)
    elif what == "another prompt":
        again = AG.Req(range(LONG), "long")
        again.prefix_indices = p.req.prefix_indices
        s.chunked_req = p.req = again
    elif what == "it ran narrower":
        p.fit._ran = (p.fit._ran[0], p.fit._ran[1] - 64)
    elif what == "the scheduler's piece":
        p.base = 4096
    elif what == "the card has less":
        p.w.card.beside += 2000.0
    elif what == "a partner card has less":
        monkeypatch.setattr(pv, "cap_rows", lambda rows, page, **k: (4096, " peer1 binds 4096 rows", "peer1"))
    elif what == "its K/V has no place":
        monkeypatch.setattr(kvs, "arena_admitted", lambda: 7)
    elif what == "it cannot be told":
        monkeypatch.setattr(p.fit, "_have", lambda: 1 / 0)
    elif what == "the switch":
        monkeypatch.setenv(SA.ENV, "0")
    if what in ("the experts come back", "expert rows are lent"):
        monkeypatch.setattr(p.fit, "room", lambda *a, **k: None)
    rows, worked = p.piece()
    first = {"the first": 1, "nothing to go by yet": 1}
    assert worked and rows <= 16384 and SA.PROMPT["why"] == (first if what == "another prompt" else {**first, why: 1})


def test_a_little_less_is_what_the_decision_left_over(monkeypatch):
    """The K/V of a model that keeps it on the card grows with each pass: worked out anew when that has used up what the decision left over, not at every pass. ds41-1227: down to the hard line, not to the last
    byte -- the pass takes its need of what the driver has, and 400 MiB stay free beside it."""
    p = _going(monkeypatch)
    rec = SA._REC["rec"]
    over = p.w.card.free() - rec["need"] / MIB - cf.hard_line_mib()
    assert rec["spare"] // MIB > 100 and over > 2
    p.w.card.beside += int(over) - 1
    assert p.piece()[1] is False
    p.w.card.beside += 2
    assert p.piece()[1] is True


def test_more_room_counts_when_it_saves_a_pass(monkeypatch):
    dear = dict(price=lambda r: 300.0 + 2.0 * r, free=5000.0)                             # the card bounds the width
    p = _going(monkeypatch, **dear)
    rows = SA._REC["rec"]["rows"]
    assert rows < 8192
    p.w.card.beside -= 10.0                                                              # (ten MiB are 5 rows: no pass fewer)
    assert p.piece()[1] is False
    p.w.card.beside -= 2500.0
    wider, worked = p.piece()
    assert worked and wider > rows and SA.PROMPT["why"]["the card has more"] == 1
    p = _going(monkeypatch, free=9000.0)                                                  # already the widest there is
    p.w.card.beside -= 2500.0
    assert p.piece()[1] is False


def test_a_room_that_is_only_now_being_lent_a_window_a_fresh_pool_and_a_price_nobody_measured_are_nothing_to_go_by(monkeypatch):
    p = _going(monkeypatch)
    fit = p.fit
    assert fit.again_note() is not None
    for name, value in (("last_room_grow", True), ("_vw", {"pred": 1}), ("_decided_drop", True), ("sample", None), ("_last", None)):
        with monkeypatch.context() as m:
            m.setattr(fit, name, value)
            assert fit.again_note() is None, name


def test_a_decision_that_fails_leaves_nothing_behind(monkeypatch, caplog):
    p = _going(monkeypatch)
    monkeypatch.setattr(p.fit, "again_note", lambda: 1 / 0)
    p.srv.comes(AG.Req(AG.text(AG.SHARED + 300, 700_000), "short"))
    assert p.piece()[1] and SA._REC["rec"] is None and "nothing is kept of this pass: ZeroDivisionError" in caplog.text


# ---- the allocator's cache ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spare,empties", [(0, False), (-1, True)])
def test_the_cache_stays_where_such_a_pass_fits_beside_it_to_the_byte(monkeypatch, spare, empties):
    """Free on the card: what the pass before took from the driver, its context buffer, what others were promised, 400 MiB."""
    p = _going(monkeypatch)
    asked = []
    need = 700 + 60 + (30 + 50 + 256) + 400
    monkeypatch.setattr(pool, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(pool, "request_empty", lambda want, why="", keep=False: asked.append((want, keep)))
    monkeypatch.setattr(pool, "last_pass", lambda: {"id": 5, "own_peak": 1700 * MIB, "res_start": 1000 * MIB, "rows": 1})
    monkeypatch.setattr(pool, "small_pass_reading", lambda: None)
    monkeypatch.setattr(pool, "qsa_logits_bytes", lambda rows, end: 60 * MIB)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 30 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (50 * MIB, 256 * MIB))
    monkeypatch.setattr(p.fit, "_have", lambda: SA._REC["rec"]["have"])
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch: 90 * MIB)                          # (of the cache some whole segments come back)
    monkeypatch.setattr(pool, "pinned_general_bytes", lambda torch=None: 80 * MIB)
    monkeypatch.setattr(cf, "_driver_free", lambda torch: (need * MIB + spare, 32000 * MIB))
    p.fit._pool_pass_id0 = 4
    assert p.piece()[1] is False and asked == [(empties, True)]
    monkeypatch.setattr(pool, "last_pass", lambda: {"id": 6, "own_peak": 1000 * MIB, "res_start": 1000 * MIB, "rows": 1})
    asked.clear()
    assert p.piece()[1] is False and asked == [(empties, True)], "that one found the cache: what the pass before it took still counts"
    monkeypatch.setattr(pool, "last_pass", lambda: {"id": 7, "own_peak": 1000 * MIB, "res_start": 1000 * MIB, "rows": 1})
    monkeypatch.setattr(pool, "pinned_general_bytes", lambda torch=None: 90 * MIB)
    assert p.piece()[1] is (spare < 0), "nothing of the cache comes back and a byte is missing: the pass before it is no measure any more (ds41-1227)"


def test_nobody_measured_what_it_takes_from_the_driver_then_its_price_counts(monkeypatch):
    p = _going(monkeypatch)
    asked = []
    monkeypatch.setattr(pool, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(pool, "request_empty", lambda want, why="", keep=False: asked.append(want))
    monkeypatch.setattr(pool, "qsa_logits_bytes", lambda rows, end: 0)
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch: 90 * MIB)
    monkeypatch.setattr(pool, "pinned_general_bytes", lambda torch=None: 80 * MIB)
    monkeypatch.setattr(p.fit, "_have", lambda: SA._REC["rec"]["have"])
    need = SA._REC["rec"]["need"]
    for spare, empties in ((0, False), (-1, True)):
        monkeypatch.setattr(cf, "_driver_free", lambda torch, spare=spare: (need + 400 * MIB + spare, 32000 * MIB))
        assert p.piece()[1] is False
        assert asked.pop() is empties


def test_a_pass_that_kept_the_cache_teaches_the_price_nothing(monkeypatch, caplog):
    import contextlib

    import torch

    caplog.set_level("INFO")
    log = []
    for name, value in (("on", lambda: True), ("shared_on", lambda: False), ("_eligible_rows", lambda rows: True), ("_capturing", lambda: False), ("_pass_route", lambda: contextlib.nullcontext(object()))):
        monkeypatch.setattr(pool, name, value)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append(("empty_cache",)))

    def runs(want, keep):
        if want is not None:
            pool.request_empty(want, keep=keep)
        with pool.pass_scope(4096, True):
            pass
        pool._LASTPASS["res_start"] = 1000 * MIB
        pool.note_outside(1400 * MIB, 0)
        return pool._LASTPASS["kept_cache"], len(pool._OUTSIDE), [r.getMessage() for r in caplog.records if "FORMHP-PFPOOL PASS" in r.getMessage()][-1]

    kept, known, line = runs(True, False)
    assert (kept, known) == (0, 1) and " emptied=1 " in line
    log.clear()
    kept, known, line = runs(False, True)
    assert (kept, known) == (1, 1) and " emptied=0 cache_kept=1 " in line and ("empty_cache",) not in log
    kept, known, line = runs(None, False)
    assert (kept, known) == (0, 2) and "cache_kept" not in line, "the word is for one pass: a short one behind it asks for nothing"
    kept, known, line = runs(False, False)
    assert (kept, known) == (0, 3) and "cache_kept" not in line
    kept, known, line = runs(True, True)
    assert (kept, known) == (0, 4) and " emptied=1 " in line, "emptied is not kept"


# ---- one line a prompt ---------------------------------------------------------------------------------------------------------------------------------------
def _lines(caplog):
    return [r.getMessage() for r in caplog.records if "FORMHP-SAME-AGAIN PROMPT" in r.getMessage()]


def test_the_prompts_line(monkeypatch, caplog):
    caplog.set_level("INFO")
    p, k = Prompt(monkeypatch), 0
    while p.s.chunked_req is not None or p.done == 0:
        rows = min(H.chunk_fit_width(p.s, p.base), LONG - p.done)
        if p.s.waiting_queue:
            p.s.waiting_queue.pop(0)
        SA.note_pause(100.0 + 10 * k)
        SA.note_pause(7.0)                                                              # (a second window of the same pass is no pause)
        SA.note_pieces(40 + k, 11 * (k % 2), 12)
        k += 1
        assert _lines(caplog) == []
        p.runs(rows)
    line, = _lines(caplog)
    assert k == p.s.forward_ct - 7 and f"rid=long tokens={LONG} cached=0 passes={k} planned=3 " in line
    pauses = [100.0 + 10 * i for i in range(1, k)]                                       # (nothing stands in front of its first pass: that is the queue's)
    assert f"pause_ms={sum(pauses):.0f} " in line and f"pause_ms_max={max(pauses):.0f} " in line and f"kv_pieces=41..{39 + k} " in line
    assert f"kv_ahead={sum(11 * (i % 2) for i in range(1, k))}/{12 * (k - 1)}" in line and "worked out: the first 1, nothing to go by yet 1, the last 1;" in line and SA.PROMPT == {}


def test_a_short_prompt_gets_none_and_one_that_is_gone_ends_with_the_next_pass(monkeypatch, caplog):
    caplog.set_level("INFO")
    Prompt(monkeypatch, tokens=30_000).rest()
    assert _lines(caplog) == [] and SA.PROMPT == {}
    p = _going(monkeypatch)
    p.piece()
    p.s.chunked_req = None                                                               # aborted between two pieces
    SA.note_end(p.s)
    assert len(_lines(caplog)) == 1 and "passes=4 planned=2 " in _lines(caplog)[0]


def test_where_the_clocks_are_read(monkeypatch):
    """The pause is the prefill clock's, the end the scheduler's behind the pass; nothing of it is asked while no prompt is half read."""
    seen = []
    monkeypatch.setattr(SA, "note_pause", seen.append)
    clock = next(c for c in vars(cold).values() if inspect.isclass(c) and "begin_window" in vars(c) and "since_prev_ms" in inspect.getsource(c))
    src = inspect.getsource(clock.begin_window)
    assert src.index("self._reset()") < src.index("note_pause(since)")
    ends = []
    monkeypatch.setattr(SA, "note_end", ends.append)
    extend = types.SimpleNamespace(is_extend=lambda: True)
    H.pfdense_end("sched", types.SimpleNamespace(forward_mode=extend, extend_num_tokens=1))
    H.pfdense_end("sched", types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False), extend_num_tokens=0))
    assert ends == ["sched"]


def test_the_switch(monkeypatch):
    assert SA.on() and SA.ENV in switches.NAMES
    monkeypatch.setenv(SA.ENV, "0")
    assert not SA.on()
    p = Prompt(monkeypatch)
    assert all(d for _, d in p.rest()) and SA._REC["rec"] is None


def test_the_booking_of_a_pass_is_the_one_a_decision_makes(monkeypatch):
    """One place books: the decision and the pass that is like it."""
    held = []
    monkeypatch.setattr(led, "hold", lambda name, mib, lent=False, **k: held.append((name, round(mib, 3), lent)))
    p = Prompt(monkeypatch)
    for _ in range(5):
        p.piece()
    passes = [h for h in held if h[0] == cf.CHUNK_HOLD_NAME and h[1] > 0]
    assert len({h[1] for h in passes[-3:]}) == 1 and all(h[2] for h in passes)
