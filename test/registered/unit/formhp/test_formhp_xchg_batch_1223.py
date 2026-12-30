# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the exchange for every layer in one step, behind the round's launch (formhp_xchg_batch, CascadeSwapDriver.flip_batch).


THE WORLD: the real executor, driver, buffer-swap executor, lane board and 3080 loaders. The cards are stand-ins with a sense of time (:class:`Cards`): the 5090's compute stream is
a queue worked off in order (rounds layer by layer, table edits, event marks), up to two rounds behind the host; each 3080 has its own copy of the map and applies a record at a
round boundary, never before the round it is stamped for; every row has a content; a copy lands as soon as the event it waits for is through -- also in the middle of a round.
In every layer of every round EVERY expert is read the way the cards read it. A row overwritten too early, a card that switched a round early or late, a copy out of a row that
holds somebody else: a wrong read, by name.

The fork (FLLIPER_ML5_WINDOW_FORK) adds nothing to this order: the tables, the request and every read of an expert row stay on the compute stream, and an event behind the replay
covers both branches (formhp_window_fork). The record's own protocol -- prefill in between, idle, late, another batch size -- is test_formhp_flip_record_stream_1222's."""
from __future__ import annotations

import collections
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_devorder as DO  # noqa: E402
from flliper.srt import formhp_residency as RES  # noqa: E402
from flliper.srt import formhp_table_gate as TG  # noqa: E402
from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.moe import formhp_xchg_batch as XB  # noqa: E402
from flliper.srt.layers.moe.formhp_swaps import TierTables  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E, K = 4, 24, 6
H, A, B = 0, 1, 2                                                          # the 5090 and the two 3080s
HELD = {H: 6, A: 9, B: 9}
ROWS = {t: n + 1 for t, n in HELD.items()}                                 # one more a card and layer: the buffer row
NOBODY = -7


class Stream:
    def __init__(self, cards, own=False):
        self.cards, self.own, self.cuda_stream = cards, own, 0x300 if own else 0x200

    def query(self):
        return self.own or not self.cards.q

    def synchronize(self):
        self.cards.host_waits += int(not self.query())
        self.cards.step(len(self.cards.q))

    def wait_event(self, ev):
        assert ev.done                                                     # (the records' stream is never behind anything here)


class Cards:
    def __init__(self, tabs, eager, seed):
        T, S = np.asarray(tabs.tier_of).astype(int), np.asarray(tabs.slot_of).astype(int)
        self.T, self.S = T.copy(), S.copy()                                # what the 5090's kernels read: edited in the order of its stream
        self.map = {t: (T.copy(), S.copy()) for t in (A, B)}               # each 3080's own copy
        self.rows = {t: np.full((L, n), NOBODY) for t, n in ROWS.items()}
        for l in range(L):
            for e in range(E):
                self.rows[T[l, e]][l, S[l, e]] = e
        self.q, self.copies, self.inbox, self.n_acked = collections.deque(), [], None, 0
        self.booked = {A: {}, B: {}}
        self.wrong, self.sent, self.host_waits, self.reads = [], [], 0, 0
        self.next_round, self.eager, self.rng, self.now = 1, eager, np.random.default_rng(seed), 0.0
        self.main, self.records = Stream(self), Stream(self, own=True)
        self.cur = self.main

    # -- the 5090's compute stream --------------------------------------------------------------------------------------------------------------------
    def launch(self, r):
        self.q.append(("begin", r))
        self.q.extend(("layer", r, l) for l in range(L))
        self.q.append(("end", r))

    def edit(self, cells):
        self.q.append(("edit", np.asarray(cells, int).reshape(-1, 5).copy()))

    def under_way(self):
        return sum(o[0] == "end" for o in self.q)

    def step(self, n=1):
        for _ in range(n):
            if not self.q:
                break
            op = self.q.popleft()
            self.now += 1.0
            getattr(self, "_" + op[0])(*op[1:])
            self.land()

    def _begin(self, r):
        self.boundary(r)

    def _layer(self, r, l):
        for e in range(E):
            self.reads += 1
            t, s = int(self.T[l, e]), int(self.S[l, e])
            if t != H:
                T, S = self.map[t]
                if T[l, e] != t:
                    self.wrong.append(f"round {r} layer {l}: the 5090 asks card {t} for expert {e}, that card does not have it")
                    continue
                s = int(S[l, e])
            got = int(self.rows[t][l, s])
            if got != e:
                self.wrong.append(f"round {r} layer {l}: row {s} of card {t} should hold expert {e}, it holds {got}")

    def _end(self, r):
        self.next_round = r + 1
        if self.eager:
            self.boundary(r + 1)

    def _edit(self, cells):
        for l, e, t, s, _ in cells.tolist():
            self.T[l, e], self.S[l, e] = t, s

    def _mark(self, ev):
        ev.done, ev.at = True, self.now

    # -- the 3080s ------------------------------------------------------------------------------------------------------------------------------------
    def boundary(self, r):
        """Between two rounds: the record in the inbox, if it is due before round ``r``."""
        if self.inbox is None or self.inbox[1] > r:
            return
        seq, _stamp, cells = self.inbox
        for t, (T, S) in self.map.items():
            for l, e, tier, slot, _ in cells.tolist():
                if tier == t and self.booked[t].pop((l, e), None) != slot:
                    self.wrong.append(f"card {t} switches to row {slot} of layer {l} for expert {e}: its loader never booked it")
                T[l, e], S[l, e] = tier, slot
        self.n_acked, self.inbox = seq, None

    def gate(self, t, l, r):
        return True                                                        # the 3080's look at the row's scales

    def book(self, t, l, e, r):
        if int(self.rows[t][l, r]) != e:
            self.wrong.append(f"card {t} books row {r} of layer {l} for expert {e}: it holds {int(self.rows[t][l, r])}")
        self.booked[t][(l, e)] = r

    def idle(self):
        self.step(len(self.q))
        self.land(True)
        self.boundary(self.next_round)

    # -- card to card ---------------------------------------------------------------------------------------------------------------------------------
    def copy(self, seat, items, down):
        mark = Event(self)
        mark.record()                                                      # submit_moves_async: behind everything queued on the compute stream now
        self.copies.append(NS(mark=mark, tier=seat + 1, items=np.asarray(items, int).tolist(), down=down, done=False))
        return len(self.copies)

    def land(self, always=False):
        for c in self.copies:
            if c.done or not c.mark.done or (not always and self.rng.random() < 0.3):
                continue
            src, dst = (H, c.tier) if c.down else (c.tier, H)
            for l, e, s, _l, d in c.items:
                if int(self.rows[src][l, s]) != e:
                    self.wrong.append(f"copied row {s} of card {src} layer {l} for expert {e}: it holds {int(self.rows[src][l, s])}")
                self.rows[dst][l, d] = e
            c.done = True


class Event:
    def __init__(self, cards):
        self.cards, self.done, self.at = cards, True, cards.now

    def record(self, st=None):
        self.at = self.cards.now
        if not (st or self.cards.cur).own:
            self.done = False
            self.cards.q.append(("mark", self))

    def query(self):
        return self.done

    def synchronize(self):
        self.cards.host_waits += int(not self.done)
        self.cards.step(next((i + 1 for i, o in enumerate(self.cards.q) if o == ("mark", self)), 0))
        assert self.done, "an event nobody recorded on the stream: the host would wait for ever"

    def elapsed_time(self, other):
        return other.at - self.at


class _Cuda:
    def __init__(self, cards):
        self.cards = cards

    def is_available(self):
        return True

    def current_stream(self, dev=None):
        return self.cards.cur

    def Event(self, blocking=False, enable_timing=False):  # noqa: N802
        return Event(self.cards)

    def stream(self, st):
        import contextlib

        @contextlib.contextmanager
        def on():
            old, self.cards.cur = self.cards.cur, st
            try:
                yield
            finally:
                self.cards.cur = old

        return on()


class _Torch:
    """formhp_swap_cascade's ``torch`` with the stand-in cards behind ``torch.cuda``."""

    def __init__(self, cards):
        self.cuda = _Cuda(cards)

    def __getattr__(self, name):
        return getattr(torch, name)


class Control:
    layout, expected_fp, gate, after_send, lazy_seats, stamp_forbidden = NS(max_cells=1024), None, None, None, frozenset(), None

    def __init__(self, cards):
        self.cards, self.n_sent, self.stamp_off = cards, 0, 0

    def acked(self):
        return self.cards.n_acked == self.n_sent

    acked_nowait = acked

    def preflight(self, n):
        return None if self.acked() else "the record before is not acked"

    def verify(self, block=True):
        return True

    def send(self, cells, fp, kind=None, job=None, stamp=0, round_ack=False):
        assert self.acked() and kind == FC.KIND_COMMIT
        self.n_sent += 1
        self.cards.inbox = (self.n_sent, int(stamp) + (self.stamp_off if stamp else 0), np.asarray(cells, int).reshape(-1, 5).copy())
        self.cards.sent.append((int(stamp), len(cells)))
        return self.n_sent


def _env(monkeypatch, batch="1"):
    for k, v in {"FLLIPER_FORMHP_PROMO_TRACE": "0", "FLLIPER_FORMHP_BUFSWAP_GAIN_GATE": "0", XB.ENV_ON: batch, "FLLIPER_FORMHP": "1", PM.PRICE_ENV: "0"}.items():      # (many exchanges: the price is test_formhp_promo_price_1223's)
        monkeypatch.setenv(k, v)


def _build(monkeypatch, cards_of, counts=None, seed=0):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(E) for _ in range(L)])
    tabs = TierTables.initial(L, E, counts or {**HELD, 3: 0}, order=order)
    s = SC.CascadeSettings.from_env()
    ex = SC.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=K)
    cards = cards_of(tabs)

    class Lanes:
        def has_seat(self, seat):
            return True

        def cross_async(self, seat, items, blocks, *, down):
            return cards.copy(int(seat), items, bool(down))

        def cross_note(self, seat, down, dev, info):
            return 1

    monkeypatch.setattr(se, "async_done", lambda hd: True if cards.copies[hd - 1].done else None)
    monkeypatch.setattr(se, "async_wait", lambda hd: cards.copies[hd - 1].mark.synchronize() or cards.land(True) or True)
    monkeypatch.setattr(se, "async_info", lambda hd: {})
    monkeypatch.setattr(se, "async_release", lambda hd: None)
    live = ExpertTierMap(torch.from_numpy(np.asarray(tabs.tier_of).astype(np.uint8)), torch.from_numpy(np.asarray(tabs.slot_of).astype(np.int16)),
                         torch.from_numpy(np.asarray(tabs.cpu_row).astype(np.int32)))
    blk = NS(w13=np.zeros((ROWS[H], 1)), w13_weight=NS(device=None))
    blocks = {l: blk for l in range(L)}
    mb = NS(slots=16, codec=NS(nbytes=64), xfer=collections.Counter(), bar=Lanes(), vlanes={}, n_seats=2, path="")
    store = NS(host=NS(blocks=blocks), mover=NS(device=None, convert_label="", d2h_pinned=0, d2h_pageable=0, d2h_calls=0), cpu=None, bar=None)
    host = NS(next_layer=0, round_no=1, replay_done_event=None)
    d = SC.CascadeSwapDriver(ex, host, Control(cards), live, mb, store, seat_of_tier={A: 0, B: 1}, settings=s, device=None)
    for l in range(L):
        d._caps[(l, A)], d._caps[(l, B)] = ROWS[A], ROWS[B]
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 16) // 8, np.int64), 2, 16, create=True)
    bx = d._bufswap = BX.BufSwapHost(d, board, {}, v100_tiers=(), host_land=None)
    bx.probe_rows = 0
    peers = [LN.SeatLoader(board, i, {LN.RING_P2P_BOOK: np.zeros(0, np.uint8)}, lambda l, e, r, src, rid: None, gate=lambda l, r, t=i + 1: cards.gate(t, int(l), int(r)),
                           booked=lambda c, t=i + 1: cards.book(t, int(c.layer), int(c.expert), int(c.dst_row))) for i in (0, 1)]
    return NS(d=d, bx=bx, ex=ex, cards=cards, host=host, peers=peers, board=board, tabs=tabs)


class World:
    def __init__(self, monkeypatch, *, depth=2, eager=True, seed=0, batch="1", topics=5, pace=1):
        _env(monkeypatch, batch)
        for k, v in list(BX.STATS.items()):
            BX.STATS[k] = type(v)() if isinstance(v, (int, float)) else v
        w = _build(monkeypatch, lambda tabs: Cards(tabs, eager, seed), seed=seed)
        self.__dict__.update(w.__dict__)
        cards = self.cards
        monkeypatch.setattr(SC, "torch", _Torch(cards))
        monkeypatch.setattr(DO, "own_stream", lambda dev, priority="default": cards.records)
        self.d.live_map = NS(tier_of=NS(device=NS(type="cuda")))
        monkeypatch.setattr(SC, "apply_cells", lambda live, cells, non_blocking=False: cards.edit(cells))
        monkeypatch.setattr(SC, "tier_map_digest", lambda *a, **k: b"12345678")
        TG.install(self.d.control, lambda: self.host.round_no)
        self.depth, self.pace, self.rng, self.n, self.prefill = depth, pace, np.random.default_rng(100 + seed), 0, False
        self.bx._in_prefill = lambda: self.prefill
        p = self.rng.random((topics, L, E)) ** 8 + 1e-4
        self.p = p / p.sum(2, keepdims=True)

    def traffic(self, t):
        return np.stack([np.bincount(self.rng.choice(E, 8 * K, p=self.p[t, l]), minlength=E) for l in range(L)]).astype(np.float64)

    def jitter(self):
        self.cards.step(int(self.rng.integers(0, 1 + self.pace)))          # ``pace`` 1: the cards are the slow ones, two rounds behind; L + 2: they have caught up
        for p in self.peers:
            p.poll()

    def launch(self):
        while self.cards.under_way() >= self.depth:                        # the host waits for a result, not for the exchange
            self.cards.step()
        self.jitter()

    def round(self, counts=None):
        """One captured decode round of the host: the tick, the launch, the counters of an earlier round, what is left for behind the launch."""
        self.launch()
        self.d.tick_deferred()
        self.jitter()
        r = self.host.round_no
        self.cards.launch(r)
        self.host.round_no = r + 1                                         # (after_replay: the cursor moves before the hook runs)
        self.jitter()
        self.ex._take_windows = 1
        self.ex.observe_rows(self.traffic((self.n // 25) % len(self.p)) if counts is None else counts)
        self.d.after_launch()
        self.n += 1

    def pass_(self):
        """A prefill pass: a round of the cursor without a replay tick and without the hook."""
        self.launch()
        self.prefill = True
        self.d.tick()
        self.cards.launch(self.host.round_no)
        self.host.round_no += 1
        self.prefill = False

    def idle(self, n=1):
        for _ in range(n):
            self.cards.idle()
            for p in self.peers:
                p.poll()
            self.d.tick()

    def finish(self):
        self.bx._xchg_measure_hold = lambda: True                          # no new exchange; what is under way ends
        for _ in range(16):
            self.idle()
        self.cards.idle()
        T, S = np.asarray(self.tabs.tier_of).astype(int), np.asarray(self.tabs.slot_of).astype(int)
        assert not self.bx.flights and not self.bx.switched
        for X, Y in [(self.cards.T, self.cards.S), *self.cards.map.values()]:
            assert np.array_equal(X, T) and np.array_equal(Y, S)
        assert all(self.cards.rows[T[l, e]][l, S[l, e]] == e for l in range(L) for e in range(E))
        assert self.d.disabled is None and not self.d.skips.get("bufswap_errors") and not self.d.skips.get("batch_books_errors")


def _until(cond, do, n=400):
    for _ in range(n):
        if cond():
            return
        do()
    raise AssertionError("it never came to that")


@pytest.fixture(autouse=True)
def _clean():
    yield
    TG.reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------- the order on the cards
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("depth, eager, pace", [(2, True, 1), (2, False, 1), (2, True, L + 2), (2, False, L + 2), (1, True, 1), (3, False, 1)])
def test_every_round_reads_the_right_expert_however_far_the_cards_are_behind(monkeypatch, depth, eager, pace, seed):
    w = World(monkeypatch, depth=depth, eager=eager, seed=seed, pace=pace)
    behind = 0
    for _ in range(250):
        w.round()
        behind += int(w.cards.under_way() == depth)
    assert (behind > 200) == (pace == 1)                                                         # the premise: slow cards are as far behind as they may be
    assert not w.cards.wrong, w.cards.wrong[:4]
    S = BX.STATS
    assert w.d.control.n_sent > 40 and S["batches"] > 40 and S["switched_groups"] > 60           # the premise: the exchange was busy all the time
    assert S["groups"] == S["xchg_launched"] and not S["failed_groups"] and not S["switch_refused"] and not S.get("stale_groups")
    assert w.cards.host_waits == 0, "the round thread waited for the cards"
    assert all(stamp > 0 for stamp, _n in w.cards.sent)                                          # every switch went out beside a running round, stamped for the next one
    cs = w.d.commit_ev_stats
    assert cs["own_stream"] == w.d.control.n_sent and cs.get("rec_beside", 0) > 20 and not cs.get("rec_behind") and not cs.get("rec_judge_errors")
    w.finish()


def test_prefill_idle_and_the_last_round_between_two_switches(monkeypatch):
    w = World(monkeypatch, seed=5)
    for i in range(240):
        w.round()
        if i % 7 == 3:
            for _ in range(int(w.rng.integers(1, 4))):
                w.pass_()
        if i % 31 == 11:
            w.idle(int(w.rng.integers(1, 5)))
    assert not w.cards.wrong, w.cards.wrong[:4]
    assert BX.STATS["batches"] > 30 and BX.STATS["prefill_skips"] > 0
    assert any(stamp == 0 for stamp, _n in w.cards.sent) and any(stamp > 0 for stamp, _n in w.cards.sent)      # (a boundary without a round: the unstamped way)
    w.finish()


def _mutant(monkeypatch, name):
    if name in ("stamp a round early", "stamp a round late"):
        return lambda w: setattr(w.d.control, "stamp_off", -1 if "early" in name else 1)
    if name == "a copy that waits for nothing":
        return lambda w: monkeypatch.setattr(Cards, "copy", _copy_at_once)
    if name == "the table edit at once":
        return lambda w: monkeypatch.setattr(SC, "apply_cells", lambda live, cells, non_blocking=False: w.cards._edit(np.asarray(cells, int).reshape(-1, 5)))
    raise AssertionError(name)


def _copy_at_once(self, seat, items, down):
    self.copies.append(NS(mark=Event(self), tier=seat + 1, items=np.asarray(items, int).tolist(), down=down, done=False))
    self.land(True)
    return len(self.copies)


@pytest.mark.parametrize("name", ["stamp a round early", "stamp a round late", "a copy that waits for nothing", "the table edit at once"])
def test_mutants_of_the_order_are_wrong_reads(monkeypatch, name):
    apply = _mutant(monkeypatch, name)
    w = World(monkeypatch, seed=1)
    apply(w)
    for _ in range(150):
        w.round()
    assert w.cards.wrong, f"{name}: nobody noticed"


def test_a_taker_that_is_not_the_exchange_waits_for_the_last_round_of_the_old_table(monkeypatch):
    """A K/V grow right behind a switch: the 5090's rows are its own once :meth:`yield_to_kv` returned -- the round that still reads them must be over by then."""

    def run(w):
        for _ in range(200):
            w.round()
            if w.bx.switched and w.cards.under_way():
                m = np.concatenate([f.batch.moves for f in w.bx.switched])
                gone = m[(m[:, 2] == H)]
                assert w.d.yield_to_kv(protect=False) is None
                keep = {(l, r): w.cards.rows[H][l, r] for l, r in zip(gone[:, 0].tolist(), gone[:, 3].tolist())}
                for k in keep:
                    w.cards.rows[H][k] = NOBODY                            # the new owner writes at once
                w.cards.step(len(w.cards.q))
                return gone.shape[0]
        raise AssertionError("no switch with a round under way")

    w = World(monkeypatch, seed=2)
    assert run(w) > 0 and not w.cards.wrong and w.cards.host_waits >= 1
    monkeypatch.setattr(SC.CascadeSwapDriver, "_fence_batch", lambda self, always=False: None)
    w = World(monkeypatch, seed=2)
    run(w)
    assert w.cards.wrong, "MUTANT without the event: the row went while the round read it"


def test_a_row_its_card_refuses_takes_the_whole_batch_back_and_the_exchange_goes_on(monkeypatch):
    w = World(monkeypatch, seed=3)
    refused = []

    def gate(t, l, r):
        if len(refused) < 3 and BX.STATS["batches"] >= 6 * (len(refused) + 1):
            refused.append((t, l, r))
            return False
        return True

    w.cards.gate = gate
    for _ in range(220):
        w.round()
    S = BX.STATS
    assert len(refused) == S["batch_book_fails"] == S["failed_groups"] == 3 and not S["switch_refused"]
    assert not w.cards.wrong, w.cards.wrong[:4]                            # a switch to a row its card did not book would be one
    assert 25 < w.d.control.n_sent <= S["batches"] - 3 - len(w.bx.flights)      # (one record carries every batch that is ready)
    w.finish()


@pytest.mark.parametrize("what", ["a source moved", "a source in another row", "a destination taken", "nothing"])
def test_a_batch_whose_experts_somebody_else_moved_meanwhile_does_not_switch(monkeypatch, what):
    w = World(monkeypatch, seed=2)
    _until(lambda: w.bx.flights, w.round)
    f = w.bx.flights[0]
    _until(lambda: w.bx._state(f) == "ready", lambda: (w.cards.idle(), [p.poll() for p in w.peers]))      # the cards alone: nobody asks the driver
    m = f.batch.moves[0]                                                   # (layer, expert, from card, from row, to card, to row): one that goes up
    T, S = w.tabs.tier_of, w.tabs.slot_of
    if what == "a source moved":
        T[m[0], m[1]] = 3 - int(m[2])
    elif what == "a source in another row":
        S[m[0], m[1]] = int(m[3]) + 1
    elif what == "a destination taken":
        e = next(e for e in range(E) if e not in f.batch.moves[f.batch.moves[:, 0] == m[0], 1] and int(T[m[0], e]) == H)
        S[m[0], e] = int(m[5])
    w.tabs.touch()
    n, before = w.d.control.n_sent, [np.asarray(x).copy() for x in (T, S)]
    moved = w.bx.switch([f])
    if what == "nothing":
        assert moved == len(f.moves) and w.d.control.n_sent == n + 1
        return
    assert not XB.valid(w.bx, [f]) and moved == 0 and w.d.control.n_sent == n and BX.STATS["stale_groups"] == 1 and f not in w.bx.flights
    assert all(np.array_equal(a, np.asarray(b)) for a, b in zip(before, (T, S))) and w.d.disabled is None


def test_the_boundary_of_another_taker_gets_the_event_too(monkeypatch):
    w = World(monkeypatch, seed=2)
    _until(lambda: w.bx.switched and w.d.__dict__.get("_batch_ev") is not None and not w.d._batch_ev.query(), w.round)
    w.d._fence_batch()                                                     # the exchange's own boundary: nothing to wait for
    assert w.d._batch_ev is not None and not w.d._commit_pending
    w.d._peer_room_req = {A: {"state": "want-out"}}
    w.d._fence_batch()
    assert w.d.__dict__.get("_batch_ev") is None and len(w.d._commit_pending) == 1


# ------------------------------------------------------------------------------------------------------------------------------------ the effect
def _settle(w, counts, n=120):
    for _ in range(n):
        w.round(counts)
    return {(l, e) for l in range(L) for e in range(E) if int(w.tabs.tier_of[l, e]) == H}


def test_the_batch_brings_the_same_experts_up_as_one_group_a_layer(monkeypatch):
    rng = np.random.default_rng(9)
    counts = np.stack([rng.permutation(np.r_[np.full(6, 5.0), np.full(18, 1.0)]) for _ in range(L)])
    counts *= 8 * K / counts.sum(1, keepdims=True)
    got = {}
    for batch in ("1", "0"):
        w = World(monkeypatch, seed=3, batch=batch)
        got[batch] = _settle(w, counts)
        assert not w.cards.wrong, w.cards.wrong[:4]
        assert (BX.STATS.get("batches", 0) > 0) == (batch == "1")
        w.finish()
    want = {(l, int(e)) for l in range(L) for e in np.argsort(-counts[l])[:6]}
    assert got["1"] == got["0"] == want


def test_a_round_that_switched_puts_the_launch_off_by_one_round_when_it_does_not_fit(monkeypatch):
    monkeypatch.setenv(XB.ENV_MS, "0.000001")
    w = World(monkeypatch, seed=4)
    both = deferred = 0
    for _ in range(200):
        s0, g0, f0 = BX.STATS["switched_groups"], BX.STATS["groups"], BX.STATS.get("round_defers", 0)
        w.round()
        sw, la, df = BX.STATS["switched_groups"] > s0, BX.STATS["groups"] > g0, BX.STATS.get("round_defers", 0) > f0
        both += int(sw and la)
        if df:
            deferred += 1
            assert sw and not la                                           # only behind a switch, and never twice in a row: the next round launches
    S = BX.STATS
    assert deferred > 10 and both == 0 and S["batches"] > 20 and not w.cards.wrong
    assert S["round_n"] >= 190 and S["round_over"] > 0 and S["round_ms_max"] > 0 and S["round_ms_sum"] >= S["round_ms_max"]
    line = w.bx.line()
    assert all(f" {k}=" in line for k in ("round_ms_sum", "round_ms_max", "round_n", "round_over", "round_defers", "batches"))
    monkeypatch.setenv(XB.ENV_MS, "1000")
    n = BX.STATS["round_defers"]
    for _ in range(100):
        w.round()
    assert BX.STATS["round_defers"] == n                                   # room for both: both in one round


def test_an_exchange_the_last_round_put_off_asks_for_no_boundary_at_rest(monkeypatch):
    """nemochonk-1224: the last round before a rest puts its launch off; nothing scans until the next round, so nothing has to wake for it. The 95B, 24.12.2026: a boundary every 2 ms that did nothing and asked for the
    next one, 205 a second for as long as nobody asked anything. MUTANT: ``more`` = ``_xchg_more`` as it was."""
    from flliper.srt.layers.moe import formhp_cascade_wake as CW

    monkeypatch.setenv(XB.ENV_MS, "0.000001")
    w = World(monkeypatch, seed=4)
    asked = []
    monkeypatch.setattr(CW, "arm_deadline", lambda s, kind: asked.append(kind) or True)

    def put_off():
        n = BX.STATS.get("round_defers", 0)
        w.round()
        return BX.STATS.get("round_defers", 0) > n

    _until(put_off, lambda: None)
    assert w.bx._xchg_more and asked                                       # an exchange is due, and while something is under way the executor does ask for its boundary
    w.idle(16)                                                             # what is under way ends
    assert not w.bx.flights and not w.bx.switched
    asked.clear()
    w.idle(50)                                                             # (a control message, an acknowledgement: a boundary comes now and then)
    assert asked == [] and w.bx._xchg_more
    g = BX.STATS["groups"]
    _until(lambda: BX.STATS["groups"] > g, w.round, n=3)                   # and the exchange is not lost: the next rounds take it
    assert not w.cards.wrong, w.cards.wrong[:4]
    w.finish()


@pytest.mark.parametrize("behind, scanned, asks", [(False, True, 1), (True, False, 1), (True, True, 0)])
def test_the_rest_of_an_exchange_asks_only_where_a_boundary_may_scan(monkeypatch, behind, scanned, asks):
    """Without the scan behind the launch (``behind``), or before it ran in this round, a boundary does take the rest: it is asked for as before. MUTANTS: ``more`` always, ``more`` never."""
    from flliper.srt.layers.moe import formhp_cascade_wake as CW

    asked = []
    monkeypatch.setattr(CW, "arm_deadline", lambda s, kind: asked.append(kind) or True)
    fake = NS(flights=[], _xchg_more=True, _plan_res=None, _held_host=[], after_launch_on=behind, _round_scanned=scanned, _ram_on=lambda: False)
    BX.BufSwapHost._wake_soon(fake)
    assert len(asked) == asks and BX.BufSwapHost._tick_scan_ok(fake) is bool(asks)
    fake.flights = [object()]                                              # something under way is waited for in any case
    BX.BufSwapHost._wake_soon(fake)
    assert len(asked) == asks + 1


@pytest.mark.parametrize("ram, due, want", [(True, True, [BX.IDLE_STEP_S]), (True, False, []), (False, True, []), (None, True, [])])
def test_where_the_ram_exchange_scans_at_rest_the_rest_is_asked_for_at_its_pace(monkeypatch, ram, due, want):
    """The 422B's ticks scan at rest, IDLE_STEP_S apart (_tick_scan_ok): there the rest of an exchange is asked for at that pace, never every 2 ms. MUTANT: the rest left out of the reasons."""
    from flliper.srt.layers.moe import formhp_cascade_wake as CW

    asked = []
    monkeypatch.setattr(CW, "arm_deadline", lambda s, kind: asked.append(s) or True)
    monkeypatch.setattr(BX.AC, "wants", lambda bx: False)
    fake = NS(flights=[], switched=[], _xchg_more=due, _plan_res=None, _held_host=[], after_launch_on=True, _round_scanned=True, _ram_rf=None if ram is None else NS(on=ram, run=0))
    BX.BufSwapHost._wake_soon(fake)
    assert asked == want


def test_the_switch_works_while_the_server_runs_and_the_log_says_which_way_it_is(monkeypatch, caplog):
    """An arm of a measurement: the old way and the new one in the same boot, with exchanges under way at the change."""
    from flliper.srt import formhp_pf2b_switches as SW

    assert {XB.ENV_ON, XB.ENV_MS, XB.ENV_RUN} <= set(SW.NAMES) and XB.on() and XB.round_ms() == 0.5 and XB.run_ms() == 5.0
    caplog.set_level("INFO", logger=XB.logger.name)
    w = World(monkeypatch, seed=9)
    n = []
    for arm in ("1", "0", "1", "0"):
        monkeypatch.setenv(XB.ENV_ON, arm)
        w.bx.__dict__.pop("_plain_memo", None)                             # (asked again within a second)
        b, g = BX.STATS.get("batches", 0), BX.STATS["groups"]
        for _ in range(60):
            w.round()
        n.append((BX.STATS.get("batches", 0) - b, BX.STATS["groups"] - g))
    assert n[0][0] > 5 and n[2][0] > 5 and n[1][0] == n[3][0] == 0 and all(g > 10 for _b, g in n), n
    assert not w.cards.wrong, w.cards.wrong[:4]
    said = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP BATCH" in r.getMessage()]
    assert [" on:" in x for x in said] == [True, False, True, False] and XB.ENV_ON + "=0" in said[1]
    w.finish()


@pytest.mark.parametrize("why", ["switch off", "an expert in host RAM", "a V100 seat", "the channel is held", "a RUN of the C++ loop", "ring landings allowed", "a refused row", "a K/V ladder"])
def test_everything_else_goes_the_way_it_went(monkeypatch, why):
    w = World(monkeypatch, seed=6)
    assert XB.plain(w.bx) is not None
    w.bx.__dict__.pop("_plain_memo")
    if why == "switch off":
        monkeypatch.setenv(XB.ENV_ON, "0")
    elif why == "an expert in host RAM":
        w.tabs.tier_of[1, 3] = 3
    elif why == "a V100 seat":
        w.d.external_seats = {4: 2}
    elif why == "the channel is held":
        w.d.hold = True
    elif why == "a RUN of the C++ loop":
        w.d._run_hold_commit = True
    elif why == "ring landings allowed":
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", "0")
    elif why == "a K/V ladder":
        w.d.slot_bound = lambda l: ROWS[H]
    else:
        w.d._slotq = {A: {(0, 1)}}
    assert XB.plain(w.bx) is None and XB.launch(w.bx, BX.STATS, BX._Flight, BX._Load) is None
    if why == "a RUN of the C++ loop":
        assert w.d.flip_batch(np.zeros((2, 6), np.int64), [(0,) * 6] * 2) is None


def test_a_layer_without_its_buffer_row_is_the_old_ways(monkeypatch):
    w = World(monkeypatch, seed=6)
    T = np.asarray(w.tabs.tier_of)
    e = int(np.flatnonzero(T[2] == A)[0])
    w.tabs.tier_of[2, e], w.tabs.slot_of[2, e] = H, ROWS[H] - 1 if ROWS[H] - 1 not in np.asarray(w.tabs.slot_of)[2][T[2] == H] else HELD[H]
    w.tabs.touch()
    first, count = XB._free(XB.plain(w.bx), w.tabs)
    assert count[H, 2] == 0 and XB.launch(w.bx, BX.STATS, BX._Flight, BX._Load) is None


# --------------------------------------------------------------------------------------------------------------------------------- the error path
def test_a_refused_record_takes_the_hosts_table_back_a_torn_one_does_not_and_neither_passes_for_a_plan_error(monkeypatch):
    """Refused in front of the first card's put: no card has heard of it, the host's table is the one it was, its job is dropped by name and the exchange goes on (CascadeSwapDriver._undone_drop). Raised behind it: a card may
    have the new table, and the server ends by name."""
    for exc, back, put in ((FC.FormhpPublishBusy("busy"), True, 0), (FC.FormhpControlError("more cells than a record holds"), True, 0), (RuntimeError("the second card's put"), False, 1)):
        w = World(monkeypatch, seed=7)
        for _ in range(12):
            w.round()
        def send(*a, _e=exc, _n=put, **k):
            w.d.control.n_sent += _n                                              # (HostControl counts its record in front of the first put)
            raise _e

        real, w.d.control.send = w.d.control.send, send
        n, before, ended = w.d.control.n_sent + put, None, None
        for _ in range(12):
            before = [np.asarray(x).copy() for x in (w.tabs.tier_of, w.tabs.slot_of)] if w.d.disabled is None else before
            try:
                w.round()
            except FC.FormhpCommitTorn as e:                                    # the host's table has changed and the cards' has not, or half of theirs: no round behind it
                ended = e
                break
        assert (ended is None) == back and bool(FC.TORN) != back, "a record that may be at the cards already ends the server by name"
        assert (w.d.disabled is None) == back and w.d.control.n_sent == n and w.d.job is None and w.d.state == w.d.IDLE
        assert bool(w.d.skips.get("undone_drop")) == back and not w.d.skips.get("out_closed"), "a torn record is neither dropped as if nobody had it nor closed as if everybody had"
        assert not w.d.skips.get("plan_error_recovered") and not w.d.skips.get("bufswap_errors")
        same = all(np.array_equal(a, np.asarray(b)) for a, b in zip(before, (w.tabs.tier_of, w.tabs.slot_of)))
        assert same == back
        if back:                                                                    # .. and the next one goes out: every card has the host's table then, and every row its expert
            w.d.control.send = real
            for _ in range(12):
                w.round()
            assert w.d.control.n_sent > n
            w.finish()


def test_the_books_of_a_switch_never_stop_the_exchange(monkeypatch):
    monkeypatch.setattr(SC.CascadeSwapDriver, "_batch_books", lambda *a, **k: 1 / 0)
    w = World(monkeypatch, seed=8)
    for _ in range(80):
        w.round()
    assert w.d.skips["batch_books_errors"] == w.d.control.n_sent > 5 and w.d.disabled is None and not w.cards.wrong


def test_what_a_switch_books(monkeypatch):
    w = World(monkeypatch, seed=8)
    j0, m0 = w.d.jobs_done, w.d.flip_totals["moves"]
    for _ in range(80):
        w.round()
    n = w.d.control.n_sent
    cells = sum(k for _s, k in w.cards.sent)
    assert w.d.jobs_done - j0 == n and w.d.flip_totals["moves"] - m0 == cells == BX.STATS["switched_moves"]
    assert sum(w.d.dir_totals.values()) == cells and len(w.d._recent_moves) == min(cells, 4096)
    ex = w.ex
    T = np.asarray(w.tabs.tier_of)
    up = np.asarray(ex.last_dir)[:L, :E] == 1
    assert (T[up] == H).all() and ex.applied_moves == cells
    assert (np.asarray(ex.last_from)[:L, :E][up] > 0).all() and (np.asarray(ex.last_route)[:L, :E][up] >= 0).all()


# ------------------------------------------------------------------------------------------------------------------------------- the parts, one by one
def _free_slots_loop(b, seat):
    nxt, n = b._next_seq[int(seat)], 0
    for i in range(b.cap):
        k = (nxt + i) % b.cap
        old = int(b._cmd(seat, k)[LN.C_SEQ])
        if old == 0 or int(b._done(seat, k)[LN.D_SEQ]) == old:
            n += 1
        else:
            break
    return n


def test_the_lane_board_in_rows_is_the_lane_board_command_by_command():
    rng = np.random.default_rng(11)
    x, y = (LN.LaneBoard(np.zeros(LN.bytes_needed(2, 16) // 8, np.int64), 2, 16, create=True) for _ in "xy")
    open_ = []
    for i in range(400):
        s = int(rng.integers(0, 2))
        assert x.free_slots(s) == y.free_slots(s) == _free_slots_loop(x, s)
        n = int(rng.integers(1, 9))
        c = np.zeros((n, 7), np.int64)
        c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 6] = rng.integers(0, 4, n), rng.integers(0, 24, n), rng.integers(0, 9, n), LN.RING_P2P_BOOK, i
        if n > x.free_slots(s):
            with pytest.raises(LN.LaneError):
                y.post_rows(s, c)
        else:
            seqs, first = x.post(s, [tuple(r) for r in c.tolist()]), y.post_rows(s, c)
            assert seqs == list(range(first, first + n))
            open_.append((s, first, n))
        assert np.array_equal(x.w, y.w)
        for j in range(int(rng.integers(0, 9))):                           # the cards answer, mostly in order, now and then with a FAIL
            for seat in (0, 1):
                todo = sorted((int(x._cmd(seat, k)[LN.C_SEQ]), k) for k in range(x.cap) if int(x._cmd(seat, k)[LN.C_SEQ]) and int(x._done(seat, k)[LN.D_SEQ]) != int(x._cmd(seat, k)[LN.C_SEQ]))
                if todo:
                    seq, k = todo[0 if rng.random() < 0.7 else int(rng.integers(0, len(todo)))]
                    for b in (x, y):
                        b._done(seat, k)[LN.D_STATUS] = LN.FAIL if (i + j) % 5 == 0 else 1
                        b._done(seat, k)[LN.D_SEQ] = seq
        for s_, first, n_ in open_[-6:]:
            st = [x.status(s_, first + q)[0] for q in range(n_)]
            assert y.answers(s_, first, n_) == (st.count(LN.PENDING), st.count(LN.FAIL))


def test_the_occupancy_of_the_tables_is_kept_for_a_generation():
    rng = np.random.default_rng(12)
    t = TierTables.initial(L, E, {H: 6, A: 8, B: 7, 3: 3}, order=np.stack([rng.permutation(E) for _ in range(L)]))

    def plain():
        out = {}
        for l in range(L):
            for e in range(E):
                if int(t.slot_of[l, e]) >= 0:
                    out[(int(t.tier_of[l, e]), l, int(t.slot_of[l, e]))] = e
        return out

    for _ in range(5):
        o = t.occupied()
        assert {tuple(int(q) for q in k): int(o[tuple(k)]) for k in np.argwhere(o >= 0)} == plain() and t.occupied() is o
        l, (a, b) = int(rng.integers(0, L)), rng.choice(np.flatnonzero(np.asarray(t.slot_of)[0] >= 0), 2, replace=False)
        for x in (t.tier_of, t.slot_of):
            x[l, a], x[l, b] = int(x[l, b]), int(x[l, a])
        t.touch()


def _bytes_of(fields, moves):
    out = set()
    for f in fields:
        for m in moves[moves["group"] == f["group"]]:
            out.add((int(f["src_base"]) + int(m["src_slot"]) * int(f["src_stride"]), int(f["dst_base"]) + int(m["dst_slot"]) * int(f["dst_stride"]), int(f["per"])))
    return out


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("down", [True, False])
def test_the_copies_of_rows_are_the_copies_item_by_item(monkeypatch, seat, down):
    import test_formhp_directnative_1029 as DN

    from flliper.srt.layers.moe import formhp_swap_direct as sd

    host, peers = DN._host(), DN._peers()
    lanes = sd.DirectLanes.in_process(peers)
    items = [(0, 5, 1, 0, 2), (0, 6, 2, 0, 0), (1, 7, 0, 1, 1), (2, 4, 1, 2, 2)]
    want, got = lanes._cross_plan(seat, items, host, down), lanes._cross_plan(seat, np.asarray(items, np.int64), host, down)
    if want is None:
        assert got is None
        pytest.skip("the moves path does not take these blocks here")
    assert _bytes_of(want[2], want[3]) == _bytes_of(got[2], got[3]) and len(want[3]) == len(got[3]) == 4
    kept, near, far, asked = lanes._cross_table(seat, host, down), host[1], lanes.ptr, []
    lanes.ptr = lambda *a: asked.append(a) or far(*a)
    monkeypatch.setattr(sd, "CROSS_SIG_S", 60.0)
    assert all(lanes._cross_table(seat, host, down) is kept for _ in range(4)) and len(asked) == len(host)      # the jobs of one flush: the addresses once
    lanes.ptr = far
    monkeypatch.setattr(sd, "CROSS_SIG_S", 0.0)                            # the next one: an arena that moved, a 3080's region mapped anew -- the old addresses are nobody's
    f0 = sd._fields()[0]
    moved = getattr(near, f0).clone()
    old = getattr(near, f0)
    setattr(near, f0, moved)
    again = lanes._cross_table(seat, host, down)
    assert again is not kept and int(moved.data_ptr()) in (again[2]["src_base"] if down else again[2]["dst_base"]).tolist()
    setattr(near, f0, old)
    was = lanes._cross_table(seat, host, down)
    lanes.ptr = lambda s, l, f, k: far(s, l, f, k) + (4096 if l == 2 else 0)
    again, end = lanes._cross_table(seat, host, down), "dst_base" if down else "src_base"
    assert again is not was and np.array_equal(again[2][end] - was[2][end], np.where(was[2]["group"] == 2, 4096, 0))
    lanes.ptr = far
    want, got = lanes._cross_plan(seat, items, host, down), lanes._cross_plan(seat, np.asarray(items, np.int64), host, down)
    assert _bytes_of(want[2], want[3]) == _bytes_of(got[2], got[3])
    for bad in ([(0, 5, 1, 1, 2)], [(0, 5, 1, 0, 999)], [(0, 5, 999, 0, 1)], [(0, 5, 1, 0, 2), (0, 6, 2, 0, 2)], [(0, 5, -1, 0, 2)]):
        with pytest.raises(RuntimeError):
            lanes._cross_plan(seat, np.asarray(bad, np.int64), host, down)


def test_the_round_clock_names_the_switch_behind_the_launch(monkeypatch):
    """FORMHP-DSTEP ``v_switch``: the switch by itself in every round it goes behind the launch, nothing of the kind on the way of before (it stands in v_tick there)."""
    from flliper.srt import formhp_dstep as D

    marks = []
    monkeypatch.setattr(D, "mark", lambda name: marks.append(name))
    w = World(monkeypatch, seed=1)
    went = 0
    for _ in range(40):
        s0, m0 = BX.STATS["switched_groups"], len(marks)
        w.round(w.traffic(0))
        if BX.STATS["switched_groups"] > s0:
            went += 1
            assert marks[m0:] == ["v_switch"]
    assert went >= 5 and set(marks) == {"v_switch"} and len(marks) <= int(BX.STATS["round_n"])
    marks.clear()
    monkeypatch.setenv(XB.ENV_ON, "0")
    w.bx._plain_memo = None
    for _ in range(10):
        w.round(w.traffic(0))
    assert not marks[2:]


def test_only_the_rule_in_force_counts(monkeypatch):
    for rule in ("estimate", "looks"):
        monkeypatch.setenv(PM.RULE_ENV, rule)
        w = World(monkeypatch, seed=1)
        for _ in range(5):
            w.ex._take_windows = 1
            w.ex.observe_rows(w.traffic(0))
        c = PM.counters_of(w.ex)
        assert (c.looks.sum() > 0) == (rule == "looks")
        assert (PM.estimate_of(w.ex, c).total.sum() > 0) == (rule == "estimate")


def test_the_residency_line_comes_every_ten_seconds_and_counts_every_switch(monkeypatch):
    r = RES.Residency(NS(), NS(), every=2, emit=lambda s: None)
    tried = []

    def line(job):
        tried.append(job)
        r.lines += 1

    r._line = line
    for i in range(10):
        r.on_commit(3, i, line=i in (1, 6))
    assert tried == [1, 6] and r.jobs_total == 10 and r.moves == 30
    now = [1000.0]
    monkeypatch.setattr(SC, "time", NS(time=lambda: now[0], monotonic=SC.time.monotonic, perf_counter=SC.time.perf_counter))
    w = World(monkeypatch, seed=8)
    w.d._residency, tried[:] = r, []
    for i in range(160):
        now[0] += 0.5
        w.round()
    assert 6 <= len(tried) <= 9 and w.d.control.n_sent > 2 * len(tried) and r.jobs_total == 10 + w.d.control.n_sent


def _valid_world(rng, lent):
    """A placement no two experts share a row of -- on cards, in host RAM, and lent (they keep their 5090 row under a code of their own)."""
    order, at = [], {}
    T, S, C = np.empty((3, 12), np.int64), np.empty((3, 12), np.int64), np.full((3, 12), -1)
    for l in range(3):
        for e in range(12):
            t = int(rng.choice([H, A, B, 3] + ([lent] if lent is not None else [])))
            k = (l, H if t == lent else t)
            r = at[k] = at.get(k, -1) + 1
            T[l, e], S[l, e], C[l, e] = t, (r if t != 3 else -1), (r if t == 3 else -1)
            order.append((l, e))
    return TierTables(T, S, C)


def _stale_verdicts(monkeypatch, fn, seed=21):
    """The vectorised check on real tables (they carry :meth:`TierTables.occupied`) against the loop move by move: how often they differ."""
    rng, bad, clean = np.random.default_rng(seed), 0, 0
    for i in range(1500):
        lent = 9 if i % 3 else None
        t, flip, inplace = _valid_world(rng, lent), bool(i % 2), bool(i % 5)
        mv = []
        for _ in range(int(rng.integers(1, 6))):
            l, e = int(rng.integers(0, 3)), int(rng.integers(0, 12))
            src = int(t.cpu_row[l, e]) if int(t.tier_of[l, e]) == 3 else int(t.slot_of[l, e])
            mv.append((l, e, int(t.tier_of[l, e]), src + int(rng.random() < 0.1), int(rng.choice([H, A, B])), int(rng.integers(0, 5))))
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "1" if inplace else "0")
        with monkeypatch.context() as m:
            m.setattr(SC, "_stale_moves_none", lambda *a, **k: None)
            loop = SC.stale_moves(t, mv, flip=flip, lent=lent)
        bad += int(fn(t, mv, flip=flip, lent=lent, inplace=inplace) != (not loop))
        clean += int(not loop)
    assert 150 < clean < 1350, clean
    return bad


def test_the_stale_check_over_the_occupancy_gives_the_loops_verdicts(monkeypatch):
    assert _stale_verdicts(monkeypatch, SC._stale_moves_none) == 0


@pytest.mark.parametrize("old, new", [
    ("        if lent is not None and 0 <= int(lent) < occ.shape[0]:\n", "        if False:\n"), ("        hit = (who >= 0) & (who != e)\n", "        hit = who >= 0\n"),
    ("        return not (flip and not inplace) and bool(", "        return bool("), ("np.isin(l[hit] * E + who[hit], l * E + e).all())", "np.isin(who[hit], e).all())"),
    ("        who = np.where(in_, occ[np.where(in_, dt, 0), l, da_], -1)\n", "        who = np.full(n, -1)\n")], ids=["lent", "the mover itself", "in place", "the layer", "nobody asked"])
def test_mutants_of_the_check_over_the_occupancy(monkeypatch, old, new):
    import inspect

    src = inspect.getsource(SC._stale_moves_none)
    assert src.count(old) == 1, old
    ns = dict(SC.__dict__)
    exec(src.replace(old, new), ns)
    assert _stale_verdicts(monkeypatch, ns["_stale_moves_none"]) > 0


def test_the_free_rows_are_kept_up_and_read_again_now_and_then(monkeypatch):
    monkeypatch.setattr(XB, "REBUILD", 5)
    w = World(monkeypatch, seed=2)
    reads = []
    real = TierTables.occupied
    monkeypatch.setattr(TierTables, "occupied", lambda self: reads.append(1) or real(self))
    for _ in range(120):
        w.round()
        p = w.bx._plain_memo[1]
        if p.rows is not None and p.rows[0] == w.tabs.gen:
            occ = real(w.tabs)
            for t in (H, A, B):
                for l in range(L):
                    free = [r for r in range(ROWS[t]) if r >= occ.shape[2] or occ[t, l, r] < 0]
                    assert free == [int(p.rows[1][t, l])] and int(p.rows[2][t, l]) == 1
    assert BX.STATS["batches"] > 20 and 2 <= len(reads) < BX.STATS["batches"] and not BX.STATS.get("batch_not_empty")


def test_a_row_that_is_not_free_is_never_written(monkeypatch):
    """The kept free rows are wrong (a writer that did not bump the generation): nothing is copied, they are read anew, the exchange goes on."""
    w = World(monkeypatch, seed=2)
    for _ in range(30):
        w.round()
    w.bx._xchg_measure_hold = lambda: True
    _until(lambda: not (w.bx.flights or w.bx.switched), w.idle)
    del w.bx._xchg_measure_hold
    assert BX.STATS["batches"] > 0
    p = XB.plain(w.bx)
    XB._free(p, w.tabs)
    g, first, count, t, k = p.rows
    bad = first.copy()
    bad[H] = [int(np.asarray(w.tabs.slot_of)[l][np.asarray(w.tabs.tier_of)[l] == H][0]) for l in range(L)]
    p.rows = (g, bad, count, t, k)
    n = len(w.cards.copies)
    counts = np.zeros((L, E))
    for l in range(L):
        counts[l, np.flatnonzero(np.asarray(w.tabs.tier_of)[l] != H)[:6]] = 8.0
    for _ in range(40):
        if BX.STATS.get("batch_not_empty", 0):
            break
        assert len(w.cards.copies) == n
        w.round(counts)
    assert BX.STATS.get("batch_not_empty", 0) == 1 and len(w.cards.copies) == n and p.rows is None
    for _ in range(60):
        w.round(counts)
    assert len(w.cards.copies) > n and not w.cards.wrong
    assert BS.BUFFER_ROWS == 1
