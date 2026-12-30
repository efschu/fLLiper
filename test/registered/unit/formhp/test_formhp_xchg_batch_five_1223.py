# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (Qwen: a 5090, two 3080s, two V100s, the rounds in the C++ decode RUN): the exchange for every layer in one step (formhp_xchg_batch.many), in front of the loop.


THE WORLD (:class:`Five`): the real executor, driver, scan, lane board and card loaders; a RUN's tick a round (``tick_run``), a switch in effect LAG rounds after it went out (the held post at a round
head), a direct copy there after a round, a record that is not in the V100s' small ring after two. Every row of every card has a content; whatever lands on a live home, comes out of a row with somebody
else in it, or becomes a home without its bytes is a violation by name.

  * in step with the loop: the same traffic, the same start, one clock for both (:func:`_clock`) -- after every round the same exchanges are on their way and the tables are the same, cell by cell; one
    exchange that is another one is noticed in its round;
  * what can go wrong half way leaves no lease, no hold and no free row a card may still write into;
  * a round's budget puts a scan off once, never twice, and lets one landing through in any case;
  * two buffer rows a layer and card (FLLIPER_FORMHP_BUFFER_ROWS): twice the exchanges on their way, no expert in two of them."""
from __future__ import annotations

import collections
import math
import os
import sys
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.moe import formhp_xchg_batch as XB  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

L, E, K, LAG = 8, 48, 6, 3
H, P1, P2, CPU, VA, VB = 0, 1, 2, 3, 4, 5
HELD = {H: 11, P1: 13, P2: 12, VA: 8, VB: 4}
FREE = {H: 1, P1: 1, P2: 1, VA: 1, VB: 6}                                  # the x2 V100 has places to spare, as in the operation
CAP = {t: HELD[t] + FREE[t] for t in HELD}
CARDS = tuple(HELD)
NOBODY = -7
WORLDS = []


class Ring:
    """What the exchange asks of a form store: who is here is leased, who is not is read in the background (two rounds)."""

    def __init__(self, w, places=None):
        self.w, self.places, self.here, self.reading, self.cb = w, places, collections.OrderedDict(), {}, {}
        self.leased, self.holds, self.missing = collections.Counter(), [], set()

    def has(self, l, e):
        return True

    def pump(self):
        for k in sorted(k for k, r in self.reading.items() if r <= self.w.now):      # (which record goes first when the ring is full does not hang on who asked in what order)
            del self.reading[k]
            self.here[k] = 1
            for f in self.cb.pop(k, ()):
                f(k)
            while len(self.here) > self.places:
                self.here.popitem(last=False)

    def ready_or_prefetch(self, keys):
        if self.places is None:
            return True
        miss = [k for k in keys if k not in self.here]
        for k in miss:
            self.reading.setdefault(k, self.w.now + 2)
        return not miss

    def in_ring(self, keys):
        return self.places is None or all(k in self.here for k in keys)

    def notify_when_read(self, keys, cb):
        got = [k for k in keys if k in self.reading]
        for k in got:
            self.cb.setdefault(k, []).append(cb)
        return got

    def lease(self, keys):
        out = []
        for k in keys:
            assert self.places is None or k in self.here, "a lease of a record that is not in the ring: the server's thread would read the file"
            out.append(None if k in self.missing else (0, 64))
            self.leased[k] += int(k not in self.missing)
        return out

    def hold(self, l, e, h):
        assert self.leased[(l, e)] > 0
        self.leased[(l, e)] -= 1
        self.holds.append(h)

    def release_now(self, l, e):
        assert self.leased[(l, e)] > 0
        self.leased[(l, e)] -= 1


class Five:
    def __init__(self, monkeypatch, *, batch="1", seed=0, run_ms="1000000", places=60, lane=32, held=None, even="0"):
        for k, v in {"FLLIPER_FORMHP_PROMO_TRACE": "0", "FLLIPER_FORMHP": "1", XB.ENV_ON: batch, XB.ENV_RUN: run_ms, "FLLIPER_FORMHP_BUFSWAP_TAKE_MS": "0",
                     PM.EVEN_ENV: even}.items():                              # (which of the two 3080s takes an expert: test_formhp_promo_even_1223; here the order the cases were made with)
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("FLLIPER_FORMHP_AHEAD_COPY", os.environ.get("FLLIPER_FORMHP_AHEAD_COPY", "0"))      # the exchange alone, launch for launch; the copies ahead of it: test_formhp_ahead_copies_1223
        self.mp, self.now, self.bad, self.jobs, self.age, self.batch = monkeypatch, 0, [], {}, 0, batch
        rng = np.random.default_rng(seed)
        held = held or HELD
        self.tabs = TierTables.initial(L, E, {**held, CPU: 0}, order=np.stack([rng.permutation(E) for _ in range(L)]))
        s = SC.CascadeSettings.from_env()
        self.ex = SC.CascadeExecutor(self.tabs, s.executor_config(s.class_pairs(), tier_class=tier_class_table(4, ranks=(0, 0, 1, 2))), s, top_k=K)
        self.rows = {t: np.full((L, CAP[t]), NOBODY) for t in CARDS}
        for l in range(L):
            for e in range(E):
                self.rows[int(self.tabs.tier_of[l, e])][l, int(self.tabs.slot_of[l, e])] = e
        self.rings = {LN.RING_MARLIN: Ring(self), LN.RING_ONECAT: Ring(self, places)}
        w = self

        class Lanes:
            def has_seat(self, seat):
                return int(seat) in (0, 1)

            def cross_async(self, seat, items, blocks, *, down):
                hd = max(HANDLES, default=0) + 1
                HANDLES[hd] = NS(w=w, due=w.now + 1, seat=int(seat), down=bool(down), items=np.asarray(items, int).reshape(-1, 5).tolist(), done=False)
                return hd

            def cross_note(self, seat, down, dev, info):
                return 1

        live = ExpertTierMap(torch.from_numpy(np.asarray(self.tabs.tier_of).astype(np.uint8)), torch.from_numpy(np.asarray(self.tabs.slot_of).astype(np.int16)),
                             torch.from_numpy(np.asarray(self.tabs.cpu_row).astype(np.int32)))
        blk = NS(w13=np.zeros((CAP[H], 1)), w13_weight=NS(device=None))
        mb = NS(slots=64, codec=NS(nbytes=64), xfer=collections.Counter(), bar=Lanes(), vlanes={}, n_seats=4, path="")
        store = NS(host=NS(blocks={l: blk for l in range(L)}), mover=NS(device=None, convert_label="", d2h_pinned=0, d2h_pageable=0, d2h_calls=0), cpu=None, bar=None)
        ctl = NS(n_sent=0, layout=NS(max_cells=1024), expected_fp=None, stamp_forbidden=None, acked=lambda: True, acked_nowait=lambda: True, verify=lambda block=True: True,
                 posted_refusal=lambda *a, **k: "", send=lambda *a, **k: None)
        self.d = SC.CascadeSwapDriver(self.ex, NS(next_layer=0, round_no=1, replay_done_event=None), ctl, live, mb, store, seat_of_tier={P1: 0, P2: 1, VA: 2, VB: 3}, settings=s, device=None)
        for l in range(L):
            for t in (P1, P2, VA, VB):
                self.d._caps[(l, t)] = CAP[t]
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(5, lane) // 8, np.int64), 5, lane, create=True, own=True)      # (four cards and the 5090's own engine, as formhp_construct makes it)
        self.copies = []
        self.bx = self.d._bufswap = BX.BufSwapHost(self.d, self.board, self.rings, v100_tiers=(VA, VB), host_land=self.land_5090)
        self.bx.probe_rows = 0
        zero = np.zeros(64, np.uint8)
        self.peers = [LN.SeatLoader(self.board, i, {LN.RING_P2P_BOOK: zero[:0], LN.RING_MARLIN: zero, LN.RING_ONECAT: zero}, lambda l, e, r, src, rid, t=t: self.landed(t, l, e, r, rid))
                      for i, t in enumerate((P1, P2, VA, VB))]
        self.d._launch = self._launch
        self.ex._promo = PM.Counters(L, E, K)
        self.launched = collections.Counter()
        self.bound = [CAP[H]] * L                                             # the 5090's rows that are memory: the K/V takes some and gives them back
        self.d.slot_bound = lambda l: self.bound[int(l)]
        p = np.random.default_rng(1000 + seed).random((6, L, E)) ** 7 + 1e-4
        self.p = p / p.sum(2, keepdims=True)
        self.rng = np.random.default_rng(2000 + seed)

    # -- the cards ------------------------------------------------------------------------------------------------------------------------------------
    def home(self, t, l, r):
        hit = np.flatnonzero((np.asarray(self.tabs.tier_of)[l] == t) & (np.asarray(self.tabs.slot_of)[l] == r))
        return int(hit[0]) if hit.size else NOBODY

    def write(self, t, l, e, r, what):
        if not 0 <= r < (CAP[t] if t != H else self.bound[l]):
            self.bad.append(f"{what}: row {r} of card {t}, layer {l}: not its memory")
        elif self.home(t, l, r) != NOBODY:
            self.bad.append(f"{what} of expert {e} onto row {r} of card {t}, layer {l}: the live home of {self.home(t, l, r)}")
        else:
            self.rows[t][l, r] = e

    def landed(self, t, l, e, r, rid):
        l, e, r = int(l), int(e), int(r)
        if rid == LN.RING_P2P_BOOK:
            if int(self.rows[t][l, r]) != e:
                self.bad.append(f"card {t} books row {r} of layer {l} for {e}: it holds {int(self.rows[t][l, r])}")
        else:
            self.write(t, l, e, r, "a ring load")
        return None

    def land_5090(self, l, e, r):
        c = NS(due=self.now + 1, done=False)

        def query():
            return c.done

        c.query, c.synchronize, c.go = query, lambda: None, (int(l), int(e), int(r))
        self.copies.append(c)
        return c

    def pump(self):
        self.now += 1
        for r in self.rings.values():
            if r.places is not None:
                r.pump()
        for h in HANDLES.values():
            if h.w is self and not h.done and h.due <= self.now:
                src, dst = (H, h.seat + 1) if h.down else (h.seat + 1, H)
                for l, e, s, _l, d in h.items:
                    if int(self.rows[src][l, s]) != e:
                        self.bad.append(f"copied row {s} of card {src}, layer {l}, for {e}: it holds {int(self.rows[src][l, s])}")
                    self.write(dst, l, e, d, "a direct copy")
                h.done = True
        for c in self.copies:
            if not c.done and c.due <= self.now:
                self.write(H, c.go[0], c.go[1], c.go[2], "a landing on the 5090")
                c.done = True
        for p in self.peers:
            p.poll()

    # -- the RUN ----------------------------------------------------------------------------------------------------------------------------------------
    def _launch(self, job):
        self.d.job, self.d.state, self.age = job, self.d.STAGING_UP, 0

    def commit(self):
        job = self.d.job
        SC.CascadeSwapDriver._flip_local_and_send(self.d, job)
        self.d.job, self.d.state = None, self.d.IDLE
        for l, e, _s, _sr, t, r in job.moves:
            if int(self.rows[t][l, r]) != e:
                self.bad.append(f"expert {e} of layer {l} is at home in row {r} of card {t}: it holds {int(self.rows[t][l, r])}")

    def tick(self, now=0):
        d = self.d

        def body(grant=True):
            if d.job is not None:
                self.age += 1
                d.ticks += 1
                if self.age < LAG:
                    SC.CascadeSwapDriver._bufswap_inflight_tick(d)
                    return
                self.commit()
            else:
                d.ticks += 1
            SC.CascadeSwapDriver._advance(d)

        d._run_hold_commit, d.tick = True, body
        before = {id(f) for f in self.bx.flights}
        d.tick_run()
        new = [m for f in self.bx.flights if id(f) not in before for m in f.moves]
        for m in new:
            self.launched[(m[2], m[4])] += 1
        return new

    def counts(self, t):
        return np.stack([np.bincount(self.rng.choice(E, 4 * K, p=self.p[t % 6, l]), minlength=E) for l in range(L)]).astype(np.float64)

    def round(self, R):
        self.pump()
        self.ex._take_windows = 1
        self.ex.observe_rows(R)
        return self.tick()

    def check(self):
        assert not self.bad, self.bad[:4]
        T, S = np.asarray(self.tabs.tier_of), np.asarray(self.tabs.slot_of)
        for l in range(L):
            for t in CARDS:
                r = S[l][T[l] == t]
                assert len(set(r.tolist())) == r.size and (r >= 0).all() and (r < CAP[t]).all()
        rows = [(t, l, r) for f in self.bx.flights + self.bx.switched for t, l, r in f.rows]
        assert len(rows) == len(set(rows)), "one row for two loads"
        es = [(m[0], m[1]) for f in self.bx.flights + self.bx.switched for m in f.moves]
        assert len(es) == len(set(es)), "one expert in two exchanges"
        assert not self.d.skips.get("bufswap_errors") and not BX.STATS.get("many_errors")


HANDLES = {}


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    HANDLES.clear()
    for k, v in list(BX.STATS.items()):
        BX.STATS[k] = type(v)() if isinstance(v, (int, float)) else v
    PM._native_lib(wait=True)
    monkeypatch.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: NS(t3080=(P1, P2), v100=(VA, VB)))
    monkeypatch.setattr(se, "async_done", lambda hd: True if HANDLES[hd].done else None)
    monkeypatch.setattr(se, "async_wait", lambda hd: True)
    monkeypatch.setattr(se, "async_info", lambda hd: {})
    monkeypatch.setattr(se, "async_release", lambda hd: None)
    yield


def _moves(w):
    return sorted(m for f in w.bx.flights for m in f.moves), sorted(m for f in w.bx.switched for m in f.moves)


ROUND_S = 0.02


def _clock(monkeypatch, *worlds):
    """One clock for all ``worlds``, by hand ([0] = now, s): it stands still in a round (and never on one of the exchange's 50 ms marks).

    By the machine's clock the second of two worlds is always the later one, and the exchange decides by the time as well: a record that is being read for longer than ``RING_PENDING_MAX_S`` (2 s) is asked for
    again. When a full machine stood still between the two for longer than that (28.12.2026, twice), one of them asked again, the other waited on, and they were no longer in step -- without a wrong row in either."""
    now = [math.floor(time.monotonic()) + 0.005]
    for name in ("monotonic", "perf_counter"):
        monkeypatch.setattr(BX.time, name, lambda: now[0])
    for w in worlds:
        monkeypatch.setattr(w.ex, "clock", lambda: now[0])                   # (the heat's: bound when the module was read)
    return now


def _in_step(monkeypatch, a, b, rounds, between=None, late=lambda i: 0.0):
    n, now = 0, _clock(monkeypatch, a, b)
    for i in range(rounds):
        now[0] += ROUND_S + late(i)
        R = a.counts(i // 60)
        if between is not None:
            between(i)
        monkeypatch.setenv(XB.ENV_ON, "0")
        x = a.round(R)
        monkeypatch.setenv(XB.ENV_ON, "1")
        y = b.round(R)
        assert sorted(x) == sorted(y), (i, sorted(set(x) ^ set(y))[:6])
        assert _moves(a) == _moves(b)
        n += len(x)
        a.check()
        b.check()
        assert np.array_equal(a.tabs.tier_of, b.tabs.tier_of) and np.array_equal(a.tabs.slot_of, b.tabs.slot_of)
    return n


@pytest.mark.parametrize("only", ["1", "0"])
def test_without_the_direct_lane_those_exchanges_are_the_loops(monkeypatch, only):
    """5090 <-> 3080 without a direct lane: not at all, and said so (the operation), or from the rings as before (the switch off) -- as the loop decides it."""
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", only)
    a, b = Five(monkeypatch, seed=1, batch="0"), Five(monkeypatch, seed=1, batch="1")
    a.bx._p2p_ctx = b.bx._p2p_ctx = lambda: None
    _in_step(monkeypatch, a, b, 120)
    pair = {(P1, H), (P2, H), (H, P1), (H, P2)} & set(b.launched)
    assert BX.STATS.get("batches", 0) == 0 and BX.STATS["ring_groups"] > 5
    assert (not pair and BX.STATS["xchg_no_direct"] > 0) if only == "1" else len(pair) == 4


@pytest.mark.parametrize("memo", [0.0, 1e9])
@pytest.mark.parametrize("rows", [1, 2])
def test_in_step_while_the_kv_takes_rows_and_gives_them_back(monkeypatch, rows, memo):
    """A layer whose buffer row the K/V took, one with a free place more: the loop's; every other layer goes on in the batch. ``memo`` 1e9 = the scan's estimate never hears of it."""
    monkeypatch.setattr(BS, "BUFFER_ROWS", rows)
    a, b = Five(monkeypatch, seed=2, batch="0"), Five(monkeypatch, seed=2, batch="1")
    a.bx.CAP_MEMO_S = b.bx.CAP_MEMO_S = memo
    rng, took, gave = np.random.default_rng(5), [0], [0]

    def kv(i):
        if i % 4 != 3:
            return
        order = rng.permutation(L).tolist()
        if i % 8 == 3:                                                     # its last row, where nobody lives in it and nobody is on the way there
            for l in [l for l in order if a.bound[l] > CAP[H] - 5 and a.home(H, l, a.bound[l] - 1) == NOBODY and a.bound[l] - 1 not in a.bx.reserved().get((H, l), ())][:3]:
                a.bound[l] = b.bound[l] = a.bound[l] - 1
                took[0] += 1
        else:
            for l in [l for l in order if a.bound[l] < CAP[H]][:2]:
                a.bound[l] = b.bound[l] = a.bound[l] + 1
                gave[0] += 1

    n = _in_step(monkeypatch, a, b, 300, kv)
    S = BX.STATS
    assert took[0] > 5 and gave[0] > 5 and n > 300 and S["batches"] > 40
    assert S["xchg_buffer_restores"] > 1 and S["xchg_up_free"] > 0           # both kinds of the loop's own work came up


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("seed", range(3))
def test_in_step_with_the_loop(monkeypatch, seed, rows):
    """The same exchanges at the same round, five topics long."""
    monkeypatch.setattr(BS, "BUFFER_ROWS", rows)
    a, b = Five(monkeypatch, seed=seed, batch="0"), Five(monkeypatch, seed=seed, batch="1")
    n = _in_step(monkeypatch, a, b, 300)
    S = BX.STATS
    assert n > 400 and S["batches"] > 60 and S["ring_groups"] > 15          # the premise: both ways of a batch were used, all the time
    assert {(P1, H), (P2, H), (H, P1), (H, P2)} <= set(b.launched) and any(t in (VA, VB) for k in b.launched for t in k)
    for w in (a, b):
        for r in w.rings.values():
            assert not +r.leased


@pytest.mark.parametrize("rows", [1, 2])
def test_in_step_while_records_are_read_for_longer_than_the_limit(monkeypatch, rows):
    """Every third round comes later than ``RING_PENDING_MAX_S``, for both worlds: what is being read is asked for a second time. The same exchanges all the same, and no row is wrong (:meth:`Five.check`)."""
    monkeypatch.setattr(BS, "BUFFER_ROWS", rows)
    a, b = Five(monkeypatch, seed=1, batch="0"), Five(monkeypatch, seed=1, batch="1")
    was, again = BX.BufSwapHost._pending, collections.Counter()

    def pending(self, keys):
        got = was(self, keys)
        again[id(self)] += int(not got and any((int(l), int(e)) in self.__dict__.get("_ring_pending", {}) for l, e in keys))
        return got

    monkeypatch.setattr(BX.BufSwapHost, "_pending", pending)
    n = _in_step(monkeypatch, a, b, 240, late=lambda i: (BX.BufSwapHost.RING_PENDING_MAX_S + 0.5) * (i % 3 == 2))
    assert n > 300 and min(again[id(w.bx)] for w in (a, b)) > 15             # the premise: the exchange went on, and either world asked again
    for w in (a, b):
        for r in w.rings.values():
            assert not +r.leased


@pytest.mark.parametrize("what", ["another victim", "another row", "one less"])
def test_an_exchange_that_is_not_the_loops_is_noticed_in_its_round(monkeypatch, what):
    """What the comparison is worth. ONE exchange of the batch, the first one after round 100 that can be, is another one than the loop's: a legal one, whose bytes are right. The two part in that very round."""
    monkeypatch.setattr(BS, "BUFFER_ROWS", 2)
    a, b = Five(monkeypatch, seed=1, batch="0"), Five(monkeypatch, seed=1, batch="1")
    real, done = XB._fly, []

    def other(bx, m, n):
        T, S = np.asarray(b.tabs.tier_of), np.asarray(b.tabs.slot_of)
        for i in range(n):                                                    # m[i]: who goes up; m[n + i]: who goes down for him
            l, to = int(m[i, 0]), int(m[i, 4])
            away = {x[1] for f in bx.flights + bx.switched for x in f.moves if x[0] == l} | {int(m[i, 1]), int(m[n + i, 1])}
            taken = {r for f in bx.flights + bx.switched for t, y, r in f.rows if (t, y) == (to, l)} | set(S[l][T[l] == to].tolist()) | {int(m[i, 5])}
            if what == "another victim":
                for e in np.flatnonzero(T[l] == to).tolist():
                    if e not in away:
                        m[n + i, 1], m[n + i, 3] = e, S[l, e]
                        return True
            elif what == "another row":
                for r in range(CAP[to]):
                    if r not in taken:
                        m[i, 5] = r
                        return True
        return False

    def fly(bx, STATS, flight, load, ctx, seat, m, l):
        n = len(l)
        if b.now > 100 and not done:
            m = m.copy()
            if what == "one less" and n > 1:
                m, l = np.delete(m, [0, n], 0), l[1:]
                done.append(b.now - 1)
            elif other(bx, m, n):
                done.append(b.now - 1)
        return real(bx, STATS, flight, load, ctx, seat, m, l)

    monkeypatch.setattr(XB, "_fly", fly)
    with pytest.raises(AssertionError) as red:
        _in_step(monkeypatch, a, b, 300)
    assert done and str(red.value).startswith(f"({done[0]}, ")


def _run(w, n, topic=0, each=60, check=True):
    for i in range(n):
        w.round(w.counts(topic + i // each))
        if check:
            w.check()


def _drain(w, n=12):
    w.bx._xchg_measure_hold = lambda: True
    for _ in range(n):
        w.round(np.zeros((L, E)) + 1e-9)
    assert not w.bx.flights and not w.bx.switched and w.d.job is None


def test_an_expert_on_its_way_is_not_taken_again_whatever_the_rule_says(monkeypatch):
    monkeypatch.setattr(BS, "BUFFER_ROWS", 2)
    real, named = PM.pick, [0]

    def pick(c, T, movable, *a, **k):
        pk = real(c, T, np.ones_like(movable), *a, **k)                    # the rule names whom it likes, also one that is under way
        named[0] += int(sum(bool(pk.ok[l]) and not (movable[l, int(pk.hot[l])] and movable[l, int(pk.cold[l])]) for l in range(L)))
        return pk

    monkeypatch.setattr(PM, "pick", pick)
    w = Five(monkeypatch, seed=1)
    _run(w, 150)
    assert named[0] > 20


# ------------------------------------------------------------------------------------------------------------------------------------ what can go wrong half way
def test_a_record_nobody_can_read_gives_the_other_half_back(monkeypatch):
    w = Five(monkeypatch, seed=1)
    _run(w, 40)
    ring = w.rings[LN.RING_ONECAT]
    ring.missing = {(l, e) for l in range(L) for e in range(0, E, 2)}
    _run(w, 80, topic=2)
    assert BX.STATS["lease_miss"] > 0 and BX.STATS["ring_groups"] > 0
    for r in w.rings.values():
        assert not +r.leased, "a slot of a ring stays leased for a group that never went out"
    ring.missing = set()
    _run(w, 60, topic=3)
    _drain(w)
    w.check()


@pytest.mark.parametrize("where", ["post", "hold", "landing"])
def test_an_error_half_way_leaves_nothing_behind(monkeypatch, where):
    w = Five(monkeypatch, seed=2)
    _run(w, 30)
    boom = [0]

    def once(real):
        def f(*a, **k):
            if boom[0] == 0 and BX.STATS.get("ring_groups", 0) >= 3 and not (where == "post" and int(a[1][0, 3]) == LN.RING_P2P_BOOK):      # (a batch's bookings are not this way's)
                boom[0] = 1
                raise RuntimeError("half way")
            return real(*a, **k)
        return f

    if where == "post":
        w.board.post_rows = once(w.board.post_rows)
    elif where == "hold":
        w.rings[LN.RING_ONECAT].hold = once(w.rings[LN.RING_ONECAT].hold)
    else:
        w.bx.host_land = once(w.bx.host_land)
    asked, post = [], w.board.post_rows
    tier = {i: t for i, t in enumerate((P1, P2, VA, VB))}

    def posted(s, c):
        first = post(s, c)
        asked.extend((int(s), first + j, int(x[0]), int(x[2])) for j, x in enumerate(np.asarray(c)))
        return first

    w.board.post_rows = posted
    for i in range(150):
        w.round(w.counts(2 + i // 40))
        rows = [(t, l, r) for f in w.bx.flights + w.bx.switched for t, l, r in f.rows]
        assert not w.bad and len(rows) == len(set(rows))
        asked = [x for x in asked if w.board.status(x[0], x[1])[0] == LN.PENDING]
        assert all((tier[s], l, r) in rows for s, _q, l, r in asked), "a row its card may still be writing into is free"
    assert boom == [1] and BX.STATS["many_errors"] == 1 and not w.d.skips.get("bufswap_errors")
    for r in w.rings.values():
        assert not +r.leased
    n = BX.STATS["ring_groups"]
    _run(w, 60, topic=5, check=False)
    assert BX.STATS["ring_groups"] > n and not w.bad                       # ... and the exchange goes on
    _drain(w)


@pytest.mark.parametrize("lane", [3, 2])
def test_a_full_lane_takes_what_fits(monkeypatch, lane):
    """A lane with less room than a batch has rows for its card books them in parts: nothing waits for a room that never comes."""
    w = Five(monkeypatch, seed=0, lane=lane)
    most = 0
    for i in range(200):
        w.round(w.counts(i // 60))
        w.check()
        most = max([most] + [int((f.batch.moves[f.batch.layers.size:, 4] == t).sum()) for f in w.bx.flights if f.batch is not None for t in (P1, P2)])
    assert most > lane and BX.STATS["xchg_p2p_book_waits"] > 0, most         # the premise
    assert BX.STATS["board_full"] > 0 and BX.STATS["ring_groups"] > 5
    _drain(w)


def test_a_row_vacated_by_a_record_not_yet_acked_is_not_loaded_by_its_card(monkeypatch):
    w = Five(monkeypatch, seed=1)
    seen = []
    w.d._vacated = (0, set())
    w.d.vacated_unsettled = lambda t, l, r: seen.append((t, l, r)) or (t == VA and w.now % 4 != 0)
    real = w.board.post_rows
    w.board.post_rows = lambda s, c: (_ for _ in ()).throw(AssertionError("a load onto the x16 V100 while the row's record is out")) if int(s) == 2 and w.now % 4 != 0 else real(s, c)
    monkeypatch.setattr(SC.CascadeSwapDriver, "_note_vacated", lambda self, job: None)
    for i in range(160):
        w.round(w.counts(i // 40))
    assert seen and BX.STATS["launch_vacated_waits"] > 0 and not w.bad and not BX.STATS.get("many_errors") and not w.d.skips.get("bufswap_errors")
    assert all(t != H for t, _l, _r in seen)                               # the 5090's own copies order themselves behind the round


# ------------------------------------------------------------------------------------------------------------------------------------------------- the budget
def test_a_round_of_the_run_puts_its_scan_off_once_and_never_twice(monkeypatch):
    w = Five(monkeypatch, seed=1, run_ms="0.0001")
    scans, last, twice = [], 0, 0
    for i in range(200):
        s0, d0 = BX.STATS["xchg_scans"], BX.STATS.get("round_defers", 0)
        w.round(w.counts(i // 60))
        did, off = BX.STATS["xchg_scans"] > s0, BX.STATS.get("round_defers", 0) > d0
        assert not (did and off)
        twice += int(off and last)
        last = off
        scans.append(did)
    w.check()
    S = BX.STATS
    assert twice == 0 and S["round_defers"] > 60 and sum(scans) > 60
    assert S["run_n"] == 200 and S["run_over"] == 200 and S["run_ms_max"] > 0 and S["run_ms_sum"] >= S["run_ms_max"]
    assert S["batches"] > 10 and any(k == (VA, H) or k == (VB, H) for k in w.launched)      # one landing a scan in any case: no expert starves on a V100
    assert all(f" {k}=" in w.bx.line() for k in ("run_n", "run_ms_sum", "run_ms_max", "run_over", "round_defers", "ring_groups"))


@pytest.mark.parametrize("takes, fit", [(400.0, 2), (2000.0, 1)])
def test_landings_beyond_the_time_wait_and_every_layer_has_its_turn(monkeypatch, takes, fit):
    """The 5090's own landings are copies issued on the server's thread: as many a scan as fit, the others at the next -- and not the low layers first every time."""
    held = {H: 11, P1: 13, P2: 12, VA: 6, VB: 6}
    monkeypatch.setattr(BX, "XCHG_EXACT_EVERY", 10 ** 9)                   # (the scan without the estimate is the loop's: it looks at the clock itself)
    monkeypatch.setattr(sys.modules[__name__], "LAG", 1)                   # a layer is through with its exchange before eight scans of one landing are over
    w = Five(monkeypatch, seed=1, run_ms="900000", places=10 ** 6, held=held)
    monkeypatch.setattr(w.d, "vacated_unsettled", lambda *a: False, raising=False)
    T = np.asarray(w.tabs.tier_of)
    hot = {l: np.flatnonzero(T[l] == VA)[:5].tolist() for l in range(L)}    # five experts of the x16 V100 in every layer are the ones a new topic wants
    w.p[:] = 1e-6
    for l in range(L):
        w.p[:, l, hot[l]] = 1.0
    w.p /= w.p.sum(-1, keepdims=True)
    real, per, layers = w.bx.host_land, [], []

    def slow(l, e, r):
        per[-1] += 1
        layers.append(int(l))
        return real(l, e, r)

    w.bx.host_land = slow
    for i in range(60):
        per.append(0)
        w.bx._land_s = takes                                               # "a landing takes 400 seconds" of a scan's 900: two of them fit; of one that does not there is one all the same
        w.round(w.counts(0))
        w.check()
    first = layers[:L]
    assert max(per) == fit and BX.STATS["land_defers"] > 0
    assert sorted(first) == list(range(L)), first                          # eight landings, eight layers: nobody has a second one before everybody had the first


# --------------------------------------------------------------------------------------------------------------------------------------------- two buffer rows
def test_two_buffer_rows_are_two_exchanges_a_layer_and_come_down_by_themselves(monkeypatch):
    def run(rows):
        monkeypatch.setattr(BS, "BUFFER_ROWS", rows)
        w = Five(monkeypatch, seed=4)
        most, n = 0, 0
        for i in range(240):
            n += len(w.round(w.counts(i // 60)))
            w.check()
            c = collections.Counter(int(l) for f in w.bx.flights + w.bx.switched if f.xchg for l in ({m[0] for m in f.moves}))
            most = max(most, max(c.values(), default=0))
        return w, n, most

    w1, n1, most1 = run(1)
    w2, n2, most2 = run(2)
    assert most1 == 1 and most2 == 2 and n2 > 1.4 * n1, (n1, n2)
    _drain(w2)
    T = np.asarray(w2.tabs.tier_of)
    free = {t: [CAP[t] - int((T[l] == t).sum()) for l in range(L)] for t in CARDS}
    assert all(free[t] == [2] * L for t in CARDS), free                    # the second row of every card came from its coldest expert's way down to the V100 with places to spare


def test_without_places_to_spare_a_second_row_is_not_taken_from_anybodys_first(monkeypatch):
    monkeypatch.setattr(BS, "BUFFER_ROWS", 2)
    held = {H: 11, P1: 13, P2: 12, VA: 4, VB: 8}                           # the x2 V100 holds one row free as well
    monkeypatch.setitem(CAP, VB, 9)
    monkeypatch.setitem(CAP, VA, 5)
    w = Five(monkeypatch, seed=4, held=held)
    _run(w, 120)
    assert BX.STATS.get("xchg_buffer_restores", 0) == 0 and sum(w.launched.values()) > 50


def test_the_log_says_which_way_holds(monkeypatch, caplog):
    w = Five(monkeypatch, seed=1)
    with caplog.at_level("INFO"):
        for on in ("1", "1", "0"):
            monkeypatch.setenv(XB.ENV_ON, on)
            w.bx._plain_memo = None
            assert XB.plain(w.bx) is None
    said = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP BATCH" in r.getMessage()]
    assert len(said) == 2 and "BATCH at the boundary: the 5090's rows follow the K/V" in said[0] and "BATCH off: " + XB.ENV_ON + "=0" in said[1], said


def test_the_default_is_one_row(monkeypatch):
    monkeypatch.delenv(BS.BUFFER_ROWS_ENV, raising=False)
    assert BS._rows_from_env() == 1
    for v, want in (("2", 2), ("0", 1), ("9", 4), ("x", 1)):
        monkeypatch.setenv(BS.BUFFER_ROWS_ENV, v)
        assert BS._rows_from_env() == want
