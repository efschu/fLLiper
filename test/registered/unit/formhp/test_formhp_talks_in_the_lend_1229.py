# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS beside the lend, whole questions: the conversations' tables are registered with formhp_kv_index_vmm as the server does it, the lend is the real one (formhp_lend_rows.LendRows over formhp_lend_vmm), and both are
called by the scheduler's hooks in their order. A merge can bring a new question into the lend that the tables have no answer to, and git sees no conflict: here the first prompt fails. (test_who_the_lend_asks_1229 asks every
model, where it is there.) CPU only: the card is the driver of bytes of test_formhp_talks_pages_1228, so whoever writes into a page of somebody else is seen."""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_talks_pages_1228 as TT  # noqa: E402
from flliper.srt import formhp_kv_index_vmm as KI  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as SH  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_talks_pages_1228 import BOOT, CHUNK, G, LAYERS, card  # noqa: E402,F401 -- card: fixture

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB, HOST, PEER = 1 << 20, 0, 1
#: what the lend leaves free by its lines (the plan's and the exchange's staging): this card is so much larger than the pages it is played with
LINES = LR.PLAN_LINE_MIB + LR.STAGING_MIB


class Exchange:
    """The exchange's face for the lend: an expert of a partner card goes into every lent row, and home to where it came from, by its bytes."""

    IDLE = "idle"

    def __init__(self, h, z):
        self.h, self.z, self.job, self.state, self.next_job, self.executor, self.n, self.who = h, z, None, "idle", 7, None, 0, {}

    def bufswap_flip(self, moves):
        self.moves, self.job = list(moves), types.SimpleNamespace(id=self.next_job)
        self.next_job += 1
        return True

    def step(self, _drv=None):
        """The switch is through: every expert that went home did so with its own bytes in the row until now."""
        if self.job is not None:
            assert self.right()
            self.z.note_moves([(la, e, HOST, self.z.lent_row.get(la, {}).get(e, -1), tier, row) for la, e, _h, _r, tier, row in self.moves])
            self.who, self.job = {k: e for k, e in self.who.items() if self.z.lent_row.get(k[0], {}).get(e) == k[1]}, None

    def _bytes(self, la, row, e):
        return [(*self.h.row(la, row, f), 1 + (17 * e + i) % 250) for i, f in enumerate(self.h.rb)]

    def fill(self):
        for la in range(LAYERS):
            taken = set(self.z.lent_row.get(la, {}).values())
            for row in range(BOOT, min(BOOT + self.z.lent_levels(), self.z.bound(la))):
                if row not in taken:
                    self.n += 1
                    for va, n, v in self._bytes(la, row, self.n):
                        self.h.card.write(va, np.full(n, v, np.uint8))
                    self.who[la, row] = self.n
                    self.z.note_moves([(la, self.n, PEER, 1000 + self.n, HOST, row)])

    def right(self):
        return all((self.h.card.read(va, n) == v).all() for (la, row), e in self.who.items() for va, n, v in self._bytes(la, row, e))


class Server:
    """The scheduler's turns around both."""

    def __init__(self, card, monkeypatch, spare):  # noqa: F811
        self.h = h = TT.House(card)
        KI.reset_for_tests()
        KI.install(h.t)
        self.z = z = LR.LendRows(h.lend, pass_post_mib=0.0)
        self.x, self.need, self.now = Exchange(h, z), None, 1000.0
        self.sched = types.SimpleNamespace(waiting_queue=[], running_batch=types.SimpleNamespace(reqs=[]), chunked_req=None, last_batch=None, max_running_requests=2)
        card.room = card.held() + TT.TK.size_of(TT.PARTS) // G + spare
        monkeypatch.setitem(LR._INSTALLED, "lend", z)
        monkeypatch.setenv(LR.REST_ENV, "0")
        monkeypatch.setattr(LR, "_mono", lambda: self.now)
        monkeypatch.setattr(LR, "decode_line_mib", lambda: LR.PLAN_LINE_MIB)
        monkeypatch.setattr(LR, "driver_free_mib", lambda: LINES + (card.room - card.held()) * G / MIB - LR._kv_owed_mib())
        monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: self.x)
        monkeypatch.setattr(SH, "_advance", self.x.step)
        monkeypatch.setattr(VL, "held_mib", lambda name: self.need)

    def turn(self):
        waits, self.now = bool(self.sched.waiting_queue), self.now + 0.01
        KI.tick(self.sched)
        LR.tick(self.x, prefill_waits=waits, need_mib=self.need if waits else None, decoded=not waits)
        self.x.step()
        self.x.fill()
        assert self.x.right(), "a page of an expert was somebody else's"

    def question(self, tokens, seed, pass_pages=4):
        """One comes while nobody computes; its keys and rows are written, its rounds run."""
        h, r = self.h, types.SimpleNamespace(rid=f"q{seed}", origin_input_ids=list(range(tokens)))
        self.need = pass_pages * G / MIB
        self.sched.waiting_queue.append(r)
        for _ in range(3):
            self.turn()
        SH._lend_before_prefill()
        assert (h.card.room - h.card.held()) * G / MIB + h.p.free_bytes() / MIB >= self.need, "the pass has its room"
        talk = h.t.take()
        self.sched.waiting_queue.clear()
        self.sched.running_batch.reqs.append(r)
        h.t.open(talk, tokens), h.t.lost(talk)                       # (another conversation than the last one there: every row is written)
        mine = range(0, tokens, CHUNK)
        for c in mine:
            h.says(talk, c, c + CHUNK, seed)
        self.need = None
        for i in range(12):
            h.t.grow(talk, min(TT.MOST, tokens + 6 * (i + 1)))
            self.turn()
            assert all(h.stands(talk, c, c + CHUNK, seed) for c in mine), "a row of the conversation was somebody else's"
        lent = self.z.lent_levels()
        self.sched.running_batch.reqs.clear()
        h.t.close(talk, fence=())
        self.now += 2 * LR.HEIGHT_WINDOW_DEFAULT_S                    # (the next question comes when the lend has forgotten what this one took)
        return lent


@pytest.mark.parametrize("spare", [6, 20, 40])
def test_whole_questions_with_the_real_lend(card, monkeypatch, caplog, spare):  # noqa: F811
    """Short and long ones in turn, on a card with little room and with much. MUTANT (the lend reads what the tables do not have): no level is ever lent, or the first prompt ends the server."""
    s = Server(card, monkeypatch, spare)
    with caplog.at_level("WARNING"):
        for _ in range(6):
            s.turn()
        first = s.z.lent_levels()
        assert first > 0, "nobody computes, and no expert has the room"
        lent = [s.question(tokens, seed) for seed, tokens in enumerate((500, 7000, 3000, 7900, 1200), 1)]
        for _ in range(6):
            s.turn()
    assert lent[0] > 0 and s.z.lent_levels() >= lent[4] > 0, "the experts have what a conversation leaves"
    if spare < 40:                                                   # (else there is room for both)
        assert min(lent) < first and s.z.stats["backs"] > 0 and s.x.n > LAYERS * first, "the long ones take it from them, and they come again"
    assert not s.z.disabled and s.h.t.late == 0
    assert not [x.getMessage() for x in caplog.records if "Error" in x.getMessage() or "DEFECT" in x.getMessage() or x.exc_info]
    KI.reset_for_tests()


def test_every_word_for_others_has_an_answer(card, monkeypatch):  # noqa: F811
    """Also one that is asked for the first time in some later merge."""
    s = Server(card, monkeypatch, 20)
    s.h.t.open(0, 3000)
    said = {}
    for name, f in vars(KI).items():
        if inspect.isfunction(f) and f.__module__ == KI.__name__ and not name.startswith("_") and name != "reset_for_tests" and '_STATE["arena"]' in inspect.getsource(f):
            if all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in inspect.signature(f).parameters.values()):
                said[name] = f()
    assert len(said) >= 5 and all(v >= 0 for k, v in said.items() if "_mib" in k or "_bytes" in k), said
    KI.reset_for_tests()
