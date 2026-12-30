# SPDX-License-Identifier: Apache-2.0
"""ds41-1227: the thread of a member card (a V100) does not wait for its card any more (FLLIPER_FORMHP_STAGED_FLAG_CALLBACK, FLLIPER_FORMHP_STAGED_ROWS_DIRECT).

  * An answer's word never comes before the answer. WHY IT WAITED (``fenced_flags``, 19.12.2026): a word the stream itself writes is another engine's than the payload's copy, on the V100 it was in the host's
    memory first, and the host card read the header of the previous layer. A host function of the driver runs when the copies in front of it are over, as an event's wait returns then.
  * The card reads a request out of the registered window itself. The host writes the next one into the slot the moment it sees "your slot is free": that word goes out behind the card's copy.
  * A place on the card is filled again behind the last kernel that reads the rows in it.

The card here is a play of streams: whatever may run next is drawn by lot, a copy goes in two halves, and what it has written is on its way until something behind it asks for it (an event, a callback, not a word
the stream writes). The host is as quick as can be: it reads an answer and writes over a slot at the first sight of the word that allows it. The transport's code is the real one.
"""

from __future__ import annotations

import ctypes
import os
import random
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt.layers.moe import formhp_exchange as EX
from flliper.srt.layers.moe import formhp_pfcpp as PF
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

N = 2 * ft.BULK_BYTES                                       # a request's rows, and an answer
SLOTS, W = 2, 4096 + 2 * 2 * N                              # words first, then the slots of the requests (rank 1's window) or of the answers (rank 0's)
ARRIVE, FREE = (lambda s: 64 * s), (lambda s: 1024 + 64 * s)
SLOT = lambda s: 4096 + s * N  # noqa: E731


def _bytes(ptr, n):
    return ctypes.string_at(ptr, n)


class Card:
    def __init__(self, seed):
        self.rng, self.streams, self.now, self.host = random.Random(seed), [], None, lambda: False

    def step(self):
        """One thing that may happen next happens. False = nothing can."""
        able = [s.run for s in self.streams if s.ops and s.ops[0][1]()] + [s.land for s in self.streams if s.posted]
        if able and (self.rng.random() < 0.8 or not self.host()):
            self.rng.choice(able)()
            return True
        return self.host() or bool(able)

    def some(self):
        for _ in range(self.rng.choice((0, 0, 1, 3, 9))):
            self.step()

    def until(self, what):
        for _ in range(100000):
            if what():
                return
            self.step()
        raise AssertionError("stuck")


class Stream:
    """``ops`` run in their order. What a copy has written is ``posted``: it lands in its order as well, but later, and the stream goes on meanwhile."""

    card = None

    def __init__(self, device=None):
        self.ops, self.posted, self.device = [], [], torch.device("cpu")
        Stream.card.streams.append(self)
        self.cuda_stream = len(Stream.card.streams)

    def push(self, part, able=lambda: True):
        """``part()`` -> True when the op is over."""
        self.ops.append((part, able))

    def run(self):
        if self.ops[0][0]():
            self.ops.pop(0)

    def land(self):
        self.posted.pop(0)()

    def copy(self, dst, src, n):
        half, at = n // 2, [0]

        def part():
            a, b = (0, half) if at[0] == 0 else (half, n)
            got = _bytes(src + a, b - a)                     # read now, there later
            self.posted.append(lambda: ctypes.memmove(dst + a, got, len(got)))
            at[0] += 1
            return at[0] == 2

        self.push(part)

    def behind(self, fn):
        """A callback: it is called when all that was written in front of it is there."""
        self.push(lambda: (fn(), True)[-1], lambda: not self.posted)

    def record_event(self):
        ev = Event()
        ev.record(self)
        return ev

    def wait_event(self, ev):
        self.push(lambda: True, lambda: ev.over)

    def wait_stream(self, other):
        self.wait_event(other.record_event())

    def synchronize(self):
        Stream.card.until(lambda: not self.ops and not self.posted)


class Event:
    """Over when the writes in front of it are there; the stream it was recorded on does not wait for that."""

    def __init__(self, **_):
        self.over = True

    def record(self, stream=None):
        self.over = False
        st = stream or Stream.card.now
        st.push(lambda: (st.posted.append(lambda: setattr(self, "over", True)), True)[-1])

    def query(self):
        return self.over

    def synchronize(self):
        Stream.card.until(lambda: self.over)


class OnCard:
    """A tensor of the processor that says it is on the card (an answer: made by a kernel, so its bytes are there when that has run)."""

    def __init__(self, n):
        self.data, self.device = torch.zeros(n, dtype=torch.uint8), types.SimpleNamespace(type="cuda")

    def numel(self):
        return self.data.numel()

    def element_size(self):
        return 1

    def data_ptr(self):
        return self.data.data_ptr()

    def reshape(self, *_):
        return self

    view = reshape


def _play(monkeypatch, seed, rounds=9, word=None, passes=9):
    """``rounds`` sub-chunks through the real transport, ``passes`` to a pass. ``word`` = how the word behind a payload is written, None = as a callback. -> what the host saw wrong."""
    card = Stream.card = Card(seed)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: card.now)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    card.now = Stream()
    win = torch.zeros(2 * W, dtype=torch.uint8)
    base = win.data_ptr()
    t = ft.HostStagedExchangeTransport(types.SimpleNamespace(tensor=win, pinned=True, layout=types.SimpleNamespace(span=lambda dst, off, n: (dst * W + off, dst * W + off + n))), 1,
                                       device=torch.device("cpu"), fenced_flags=True)
    t._proof = True

    def handed(handle):
        return next(s for s in card.streams if s.cuda_stream == handle)

    def copy(dst, src, n, handle):
        handed(handle).copy(dst, src, n)
        card.some()
        return True

    def behind(ptr, v, stream, dev, how=None):
        assert how == "hostfunc"                             # never the switch's choice: that may be the stream's own write
        put = lambda: ctypes.memmove(ptr, int(v).to_bytes(4, "little"), 4)  # noqa: E731
        s = handed(stream)
        s.behind(put) if word is None else s.push(lambda: (put(), True)[-1])
        card.some()
        return "hostfunc"

    monkeypatch.setattr(ft, "_memcpy_async", copy)
    monkeypatch.setattr(PF, "stream_flag", behind)
    monkeypatch.setattr(DO, "own_stream", Stream)
    read = lambda rank, off: int.from_bytes(_bytes(base + rank * W + off, 4), "little")  # noqa: E731
    wrong, sent, seen = [], [0], [0]

    def host():
        """The other side: the next request goes into its slot as soon as that is free, an answer is read as soon as its word is there."""
        k = sent[0]
        if k < rounds and (k < SLOTS or read(0, FREE(k % SLOTS)) >= k - SLOTS + 1):
            win[W + SLOT(k % SLOTS): W + SLOT(k % SLOTS) + N] = k + 1
            win[W + ARRIVE(k % SLOTS): W + ARRIVE(k % SLOTS) + 4].view(torch.uint32).fill_(k + 1)
            sent[0] += 1
            return True
        k = seen[0]
        if k < rounds and read(0, ARRIVE(k % SLOTS)) >= k + 1:
            got = set(_bytes(base + SLOT(k % SLOTS), N))
            if got != {3 * (k + 1)}:
                wrong.append((k, sorted(got)))
            seen[0] += 1
            return True
        return False

    card.host = host
    held = []
    for k in range(rounds):                                  # the serve loop of the member card (FormhpPeerRuntime._serve)
        s = k % SLOTS
        card.until(lambda: read(1, ARRIVE(s)) == k + 1)
        rows = t.rows_onto(SLOT(s), N, torch.device("cpu"), N)
        if rows is None:
            rows = win[W + SLOT(s): W + SLOT(s) + N].clone()
            if not t.store_flag(0, FREE(s), k + 1):
                t.set_flag(0, FREE(s), k + 1)
        else:
            t.rows_read(0, FREE(s), k + 1)
        answer = OnCard(N)
        turns = [card.rng.choice((1, 12, 40))]               # (a sub-chunk's kernels take longer than its copies, and the last of them reads the rows, too)

        def kernels(rows=rows, a=answer, turns=turns):
            turns[0] -= 1
            return turns[0] <= 0 and (a.data.copy_(rows * 3), True)[-1]

        card.now.push(kernels)
        t.rows_done()
        card.some()
        card.until(lambda: seen[0] > k - SLOTS)              # (the answer's slot is free again: asked when the answer is on its way, not before the request is taken)
        t.stage(answer)
        t.put(0, answer.data_ptr(), N, SLOT(s))
        t.set_flag(0, ARRIVE(s), k + 1)
        held.append(answer)
        if k % passes == passes - 1:
            t.rows_close()
            assert t._rows is None
    card.until(lambda: seen[0] == rounds)
    return wrong, t.stats


SEEDS = range(24)


@pytest.mark.parametrize("rows", ["1", "0"])
def test_no_word_is_ahead_of_what_it_speaks_of(monkeypatch, rows):
    monkeypatch.setenv(ft.ROWS_ENV, rows)
    for seed in SEEDS:
        wrong, stats = _play(monkeypatch, seed)
        assert not wrong and stats.get("fenced_flags", 0) == 0          # right, and the thread never waited for its card
        assert stats["behind_flags"] == (18 if rows == "1" else 9) and stats.get("rows_direct", 0) == (9 if rows == "1" else 0)


def test_a_pass_leaves_nothing_on_the_card(monkeypatch):
    """The places go back behind its last sub-chunk, whatever the card still has to compute; the next pass takes new ones, over the same stream."""
    for seed in SEEDS:
        wrong, stats = _play(monkeypatch, seed, passes=2)
        assert not wrong and stats["rows_direct"] == 9
    assert sum(isinstance(s, Stream) for s in Stream.card.streams) == 3                    # the computing one, the answers', the rows'


def test_a_word_the_stream_writes_is(monkeypatch):
    """The reason of 19.12. in this play: the same words, written by the stream itself."""
    monkeypatch.setenv(ft.ROWS_ENV, "0")
    assert any(_play(monkeypatch, seed, word="stream")[0] for seed in SEEDS)


def test_a_slot_given_back_before_the_card_has_read_it_is_seen(monkeypatch):
    monkeypatch.setattr(ft.HostStagedExchangeTransport, "rows_read", lambda self, dst, off, v: self._store(self.windows.layout.span(dst, off, 4)[0], v))
    assert any(_play(monkeypatch, seed)[0] for seed in SEEDS)


def test_a_place_filled_again_under_the_kernel_is_seen(monkeypatch):
    take = ft._Rows.take

    def careless(self, src, n):
        self.used = [None, None]
        return take(self, src, n)

    monkeypatch.setattr(ft._Rows, "take", careless)
    assert any(_play(monkeypatch, seed)[0] for seed in SEEDS)


def test_a_sub_chunk_that_ended_in_an_exception_holds_its_place(monkeypatch):
    monkeypatch.setattr(ft.HostStagedExchangeTransport, "rows_done", lambda self: None)      # nobody says that the rows are through
    for seed in SEEDS:
        assert not _play(monkeypatch, seed)[0]


@pytest.mark.parametrize("off", [ft.CALLBACK_ENV, "proof"])
def test_switched_off_or_unproven_it_waits_as_before(monkeypatch, off):
    if off == "proof":
        init = ft.HostStagedExchangeTransport.__init__
        monkeypatch.setattr(ft.HostStagedExchangeTransport, "_proved", lambda self: False)
        assert init is ft.HostStagedExchangeTransport.__init__
    else:
        monkeypatch.setenv(off, "0")
    for seed in SEEDS:
        wrong, stats = _play(monkeypatch, seed)
        assert not wrong and stats.get("behind_flags", 0) == 0 == stats.get("rows_direct", 0) and stats["fenced_flags"] >= 9


# ---- the proof on the card, and the exchange -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word,why", [(None, ""), ("stream", "the word was there before its payload"), ("never", "no word within a second")])
def test_the_proof_sees_a_card_whose_words_overtake(monkeypatch, word, why, caplog):
    card = Stream.card = Card(5)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: card.now)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(ft, "PROOF_BYTES", 1 << 16)
    card.now = Stream()
    t = ft.HostStagedExchangeTransport(types.SimpleNamespace(tensor=torch.zeros(64, dtype=torch.uint8), pinned=True, layout=None), 1, device=torch.device("cpu"), fenced_flags=True)
    st = t.stream
    clock = [0.0]
    monkeypatch.setattr(ft, "time", types.SimpleNamespace(perf_counter=lambda: (card.step(), clock.__setitem__(0, clock[0] + 1e-3), clock[0])[-1]))

    def behind(ptr, v, stream, dev, how=None):
        put = lambda: ctypes.memmove(ptr, int(v).to_bytes(4, "little"), 4)  # noqa: E731
        if word is None:
            st.behind(put)
        elif word == "stream":
            st.push(lambda: (put(), True)[-1])
        return how

    monkeypatch.setattr(ft, "_memcpy_async", lambda dst, src, n, h: (st.copy(dst, src, n), True)[-1])
    monkeypatch.setattr(PF, "stream_flag", behind)
    fill = torch.Tensor.fill_
    monkeypatch.setattr(torch.Tensor, "fill_", lambda self, v: (st.synchronize() if self.numel() == 1 << 16 else None, fill(self, v))[-1])
    with caplog.at_level("INFO"):
        assert t._proved() is (not why) and t._proved() is (not why)
    said = [r.getMessage() for r in caplog.records if "FORMHP-STAGED-WORD" in r.getMessage()]
    assert len(said) == 1 and (why in said[0]) and ((" on, " in said[0]) == (not why))


def test_small_words_go_as_before(monkeypatch):
    """A decode round's answer is a few KB: the thread's own wait is shorter than a callback."""
    monkeypatch.setattr(ft, "BULK_BYTES", 64 << 20)
    for seed in range(4):
        wrong, stats = _play(monkeypatch, seed)
        assert not wrong and stats.get("behind_flags", 0) == 0 and stats["fenced_flags"] == 9


def test_the_switch_file_turns_both():
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert {ft.CALLBACK_ENV, ft.ROWS_ENV} <= set(NAMES)


def test_who_gives_the_slot_back():
    said = []
    tr = types.SimpleNamespace(rows_read=lambda *a: said.append(("card", a)), store_flag=lambda *a: said.append(("thread", a)) or True, rows_done=lambda: said.append(("done",)))
    ex = types.SimpleNamespace(geometry=types.SimpleNamespace(host_rank=0, host_req_consumed_flag=lambda s: 100 + s), transport=tr, rows_device="card", rows_direct=True,
                               _write_flag=lambda *a: said.append(("flag", a)))
    tr.rows_close = lambda: said.append(("close",))
    cls = next(c for c in vars(EX).values() if isinstance(c, type) and "_request_read" in vars(c))
    cls._request_read(ex, 1, 7)
    cls.rows_done(ex)
    cls._request_read(ex, 1, 8)                              # not direct any more: the thread has copied it
    tr.store_flag = lambda *a: False
    cls._request_read(ex, 0, 9)
    cls.rows_close(ex)
    ex.rows_device = None                                    # nobody asked for the card (a 3080, another serve loop)
    cls._request_read(ex, 0, 10)
    cls.rows_done(ex)
    cls.rows_close(ex)
    assert said == [("card", (0, 101, 7)), ("done",), ("thread", (0, 101, 8)), ("flag", (0, 100, 9)), ("close",), ("flag", (0, 100, 10))]


# ---- on the metal: KK=-kon_the_card -----------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") == "", reason="needs a card")
def test_on_the_card(monkeypatch):
    """Sub-chunks of 20 MB through one card, a quick host beside it; right with every switch, and the times of both ways."""
    import threading

    import numpy as np

    n, rounds, dev = 20 << 20, 60, torch.device("cuda", 0)
    w = 4096 + 2 * n
    slot = lambda s: 4096 + s * n  # noqa: E731
    win = torch.zeros(2 * w, dtype=torch.uint8).pin_memory()
    a = win.numpy()
    word = lambda rank, off: a[rank * w + off: rank * w + off + 4].view(np.uint32)  # noqa: E731
    m = torch.randn(4096, 4096, device=dev).half()
    for both in ("1", "0"):
        monkeypatch.setenv(ft.CALLBACK_ENV, both)
        a[:] = 0
        t = ft.HostStagedExchangeTransport(types.SimpleNamespace(tensor=win, pinned=True, layout=types.SimpleNamespace(span=lambda d, o, k: (d * w + o, d * w + o + k))), 1, device=dev, fenced_flags=True)
        wrong = []

        def host():
            sent = seen = 0
            while seen < rounds:
                if sent < rounds and (sent < 2 or word(0, FREE(sent % 2))[0] >= sent - 1):
                    a[w + slot(sent % 2): w + slot(sent % 2) + n] = sent % 80 + 1
                    word(1, ARRIVE(sent % 2))[0] = sent + 1
                    sent += 1
                if word(0, ARRIVE(seen % 2))[0] >= seen + 1:
                    got = a[slot(seen % 2): slot(seen % 2) + n]
                    if got[0] != 3 * (seen % 80 + 1) or got[-1] != got[0] or not (got[::257] == got[0]).all():
                        wrong.append(seen)
                    seen += 1

        th = threading.Thread(target=host)
        th.start()
        t0 = time.perf_counter()
        for k in range(rounds):
            s = k % 2
            while word(1, ARRIVE(s))[0] != k + 1:
                pass
            rows = t.rows_onto(slot(s), n, dev, n)
            if rows is None:
                rows = win[w + slot(s): w + slot(s) + n].clone()
                t.store_flag(0, FREE(s), k + 1) or t.set_flag(0, FREE(s), k + 1)
                rows = rows.to(dev)
            else:
                t.rows_read(0, FREE(s), k + 1)
            for _ in range(6):
                m @ m
            answer = rows * 3
            t.rows_done()
            t.stage(answer)
            t.put(0, answer.data_ptr(), n, slot(s))
            t.set_flag(0, ARRIVE(s), k + 1)
        th.join(20)
        assert not th.is_alive() and not wrong, wrong[:5]
        print(f"\nway={'the card itself, callbacks' if both == '1' else 'through the thread, it waits'}: {(time.perf_counter() - t0) / rounds * 1e3:.1f} ms a sub-chunk, {t.stats}")
