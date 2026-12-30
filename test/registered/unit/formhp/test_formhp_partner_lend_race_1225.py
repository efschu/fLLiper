# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND): the proof series of the device without one -- an answer, and right behind it or a few milliseconds later the next prompt, while the
lent rows are being filled, are full, or go home.

Every partner card is two threads here, as its process is on the device: one serves what comes in the order it came (records, rounds, passes), one takes the loads. The bytes of a load arrive some time after it
was ordered. A round reads its experts at its beginning and at its end, by the card's own map; a pass looks at what it staged once more before it lets go of the rows. The host waits for nobody it does not wait
for on the device: the ticks go on while a pass still runs."""

import collections
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch
from test_formhp_partner_lend_1225 import FULL, N, Lent
from test_formhp_ram_rule_1225 import (C, E_, H, L_, P1, P2, SEAT, V1, V2, _clean, _lookups, name_of)  # noqa: F401

from flliper.srt import formhp_partner_lend as PL
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_lent_stage as LS
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


class Process:
    """A partner card. ``lent`` = its side of the lent rows (None: this card lends none)."""

    def __init__(self, w, tier, seed):
        self.w, self.tier, self.lent = w, tier, w.on_card.get(tier)
        self.T, self.S = (self.lent.T, self.lent.S) if self.lent is not None else (w.tables.tier_of.copy(), w.tables.slot_of.copy())
        self.rng, self.slow = np.random.default_rng(seed), 3.0 if tier == V2 else 1.0
        self.q, self.taken, self.why, self.staged, self.wrong = queue.Queue(), 0, collections.Counter(), 0, []
        self.lock = self.lent.lock if self.lent is not None else threading.Lock()
        self.dma, self.stop = ThreadPoolExecutor(2), threading.Event()
        self.loader = w.peers[SEAT[tier]]
        self.loader.land = self._land
        if self.lent is not None:
            ask = self.lent._why_not
            self.lent._why_not = lambda: (lambda y: (self.why.update([" ".join(w_ for w_ in y.split() if not w_.isdigit()) or "its own"]), y)[1])(ask())
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._serve, self._load)]
        for t in self.threads:
            t.start()

    def nap(self, ms=0.6):
        time.sleep(float(self.rng.random()) * ms * 1e-3 * self.slow)

    def _land(self, l, e, r, b, rid):
        done, wait = threading.Event(), float(self.rng.random()) * 2e-3 * self.slow

        def run():
            time.sleep(wait)
            self.w._card(self.tier, l, r, b, rid)
            done.set()

        self.dma.submit(run)
        return NS(query=done.is_set)

    def _load(self):
        while not self.stop.is_set():
            try:
                with self.lock:
                    self.loader.poll()
            except Exception as exc:  # noqa: BLE001
                self.wrong.append(f"loader of card {self.tier}: {type(exc).__name__}: {exc}")
                return
            time.sleep(2e-4)

    def _serve(self):
        while True:
            kind, arg, done = self.q.get()
            if kind == "end":
                return
            try:
                getattr(self, "_" + kind)(arg)
            except Exception as exc:  # noqa: BLE001
                self.wrong.append(f"card {self.tier}: {type(exc).__name__}: {exc}")
            done.set()

    def _record(self, cells):
        self.nap()
        with self.lock:
            for l, e, t, s, _r in cells:
                self.T[l][e], self.S[l][e] = t, s
                if t == self.tier and self.lent is not None:
                    self.lent.data._shadow.pop((l, e), None)
            if self.lent is not None:
                self.lent.note_cells(cells)
        self.taken += 1

    def _mine(self, where):
        for l in range(L_):
            for e in np.flatnonzero(self.T[l] == self.tier):
                got = self.w.cards[(l, self.tier)][self.S[l, e]]
                assert got == name_of(l, e), f"{where}: layer {l} expert {e} in row {self.S[l, e]}: {got}"

    def _round(self, _arg):
        self._mine("a round begins")
        self.nap()
        self._mine("a round ends")

    def _pass(self, seq):
        """Two windows of a prefill pass: what it staged is what it computes with, and its own experts are what they were."""
        lent, own = self.lent, 0
        for win in range(2):
            got = lent.raw(N - 1, (4,), (4,)) if lent is not None else None
            mark = -(seq * 10 + win + 1)
            if got is not None:
                a = got[0].view(torch.int32)
                a.fill_(mark)
                own += 1
            self.nap()
            if got is not None:
                assert (a == mark).all(), f"pass {seq}: a load wrote over what it had staged: {a.tolist()}"
            self._mine(f"pass {seq}")
        if lent is not None:
            assert lent.leave() == (own == 2)
        self.staged += own == 2


class Rig(Lent):
    def __init__(self, mp, seed):
        super().__init__(mp)
        self.seq, self.recs, self.late_cells = 0, 0, collections.deque()
        self.d.control = NS(late_expert_open=self._late_open, lazy_seats=frozenset({SEAT[V2]}), n_sent=0, acked_nowait=self._acked, layout=NS(max_cells=1024))
        self.cards_ = {t: Process(self, t, seed + t) for t in SEAT}

    def _acked(self, but=()):
        return all(p.taken >= self.recs for t, p in self.cards_.items() if t not in but)

    def _late_open(self, seat, l, e):
        while self.late_cells and self.cards_[V2].taken >= self.late_cells[0][0]:
            self.late_cells.popleft()
        return int(seat) == SEAT[V2] and any((int(l), int(e)) in c for _n, c in self.late_cells)

    def send(self, kind, arg=None):
        done = {t: threading.Event() for t in self.cards_}
        for t, p in self.cards_.items():
            p.q.put((kind, arg, done[t]))
        return lambda: all(ev.wait(20.0) for ev in done.values())

    def boundary(self):
        """A round's end on the host: its tables change as the record goes out (one at a time, the slow card's answer is not waited for), the cards take it over when they come to it."""
        d = self.d
        if d.job is not None:
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            job, T, S, C_ = d.job, self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
            cells = np.asarray(job.ring_cells, np.int64).tolist()
            for l, e, t, s, r in cells:
                T[l][e], S[l][e], C_[l][e] = t, s, r
            for own in (False, True):
                for l, e, st, sa, dt, da in job.moves:
                    row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                    if row >= 0:
                        d.holder.setdefault(int(l), {})[row] = int(e)
            d.control.n_sent += 1
            self.recs += 1
            self.late_cells.append((self.recs, {(int(c[0]), int(c[1])) for c in cells}))
            SC.CascadeSwapDriver._note_vacated(d, job)
            d.job, d.state = None, d.IDLE
            PL.note_moves(job.moves)
            self.send("record", cells)
        elif self._acked(but=(V2,)):
            SC.CascadeSwapDriver._advance(d)

    def decode(self, R):
        PL.tick(False, int, True)
        self.d._replay_tick = True
        self.boundary()
        self.d._replay_tick = False
        done = self.send("round")
        PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.bx.after_launch()
        assert done()

    def idle(self, s):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < s:
            PL.tick(False, int, False)
            self.boundary()
            time.sleep(1e-4)

    def prompt(self, rows, wait):
        PL.tick(True, lambda: rows, False)
        self.boundary()
        PL.before_prefill(rows, self.boundary)
        self.seq += 1
        done = self.send("pass", self.seq)
        if wait:
            assert done()

    def still(self):
        """Everything that is on its way has come through."""
        assert self.send("round")()
        t0 = time.perf_counter()
        while (self.lend.flying() or self.bx.flights or self.d.job is not None or not self._acked()) and time.perf_counter() - t0 < 10.0:
            self.boundary()
            time.sleep(5e-4)
        assert self.send("round")()
        assert not self.wrong(), self.wrong()[:3]
        for c in self.on_card.values():
            c.mail.clear()
        self.check()

    def wrong(self):
        return [x for p in self.cards_.values() for x in p.wrong]

    def close(self):
        for p in self.cards_.values():
            p.stop.set()
            p.q.put(("end", None, None))
        for p in self.cards_.values():
            for t in p.threads:
                t.join(10.0)
            p.dma.shutdown()


def series(w, rng, groups, prompts=6):
    """An answer, then the same kind of prompt again and again, right behind the last one or some milliseconds later."""
    for g in range(groups):
        lo = int(rng.integers(0, E_ - 20))
        for _ in range(int(rng.integers(1, 10))):
            w.decode(_lookups(rng, np.arange(lo, lo + 20)))
        for _ in range(prompts):
            w.idle(float(rng.choice((0.0, 0.0, 0.0005, 0.001, 0.002, 0.004, 0.012))))
            rows = int(rng.choice((4096, 4096, 4096, 150)))
            for _k in range(int(rng.integers(1, 3))):
                w.prompt(rows, wait=bool(rng.integers(0, 2)))
            if rng.integers(0, 2):
                w.decode(_lookups(rng, np.arange(lo, lo + 20)))
        if g % 5 == 4:
            w.still()
    w.still()


@pytest.fixture
def rig(monkeypatch):
    for k in (PL.ENV_FILL, PL.ENV_ROWS, PL.ENV_RING, PL.ENV):
        monkeypatch.delenv(k, raising=False)
    made = []

    def make(seed):
        made.append(Rig(monkeypatch, seed))
        return made[-1]

    yield make
    for w in made:
        w.close()


@pytest.mark.parametrize("seed", [int(s) for s in os.environ.get("LEIHE_SAAT", "1,2,3").split(",")])
def test_the_devices_proof_series(rig, seed):
    w, rng = rig(seed), np.random.default_rng(seed)
    series(w, rng, 25)
    n, cards = w.lend.n, {t: p for t, p in w.cards_.items() if p.lent is not None}
    why = sum((p.why for p in cards.values()), collections.Counter())
    # the series did go through every state it is for: rows of its own, somebody there, a load ordered / under way / landed and not switched, a load that waited for a pass, a late card
    assert all(p.staged > 20 for p in cards.values()) and n["backs"] > 20 and n["filled"] > 5 * FULL, (n, why)
    print({t: (p.staged, dict(p.lent.n), dict(p.why)) for t, p in cards.items()}, dict(n), "wait ms", round(max(w.lend.wait_ms), 1))
    assert why["experts live there"] > 0 and sum(v for k, v in why.items() if "load" in k or "landed" in k) > 0 and sum(p.lent.n["held"] for p in cards.values()) > 0, why
    assert not (n["strays"] or n["overwritten"] or n["unasked"] or n["raised"] or BX.STATS.get("partner_lost_groups") or BX.STATS.get("failed_groups")), (dict(n), BX.STATS.get("failed_groups"))
    for _ in range(200):                                          # and nothing is stuck: a decode fills every row again
        w.decode(_lookups(rng, np.arange(24, 44)))
        if w.lend.experts() == FULL:
            break
    w.still()
    assert w.lend.experts() == FULL


@pytest.mark.parametrize("off", ["_why_not", "hold"])
def test_the_series_finds_a_missing_lock(rig, off, monkeypatch):
    """Without the card's look before it stages, or without the loads' wait for the pass, the same series computes with wrong bytes."""
    for c in (LS.LentStage,):
        monkeypatch.setattr(c, off, (lambda self: "") if off == "_why_not" else (lambda self, cmd: False))
    w = rig(7)
    with pytest.raises(AssertionError):
        series(w, np.random.default_rng(7), 60)
