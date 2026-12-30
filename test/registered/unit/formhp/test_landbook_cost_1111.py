# SPDX-License-Identifier: Apache-2.0
"""formhp-landbook-1111 (review 2, the reviewer's measurement of the REAL chunk saw-tooth taken over as the COST PIN): per chunk 4 seats x ~10 MiB land and the
chunk's PendFree ticket frees them as one block 0..5 chunks later; the book value swings ~40 MiB per chunk and crossed a 32 MiB step line every time (~768 ledger posts and
~13 ms of Python per round). v3 books ONCE PER CHUNK, rounds UP, rises at once and falls only by hysteresis (> 2 steps) or exactly at the round end / by the idle check.
Acceptance: <= ~1 ms of Python per round and <= ~10 ledger posts per round in the settled state, never a booking below what is in flight, no phantom post after the last free.
CPU only; runs through box_pytest.sh, serial."""
from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_pendfree as pf
from flliper.srt import formhp_vram_ledger as vl
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_vramledger_1029 import FakeMem, _booking

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CHUNKS = 384                  # per round (the reviewer's figures)
CHUNK_BYTES = 40 << 20        # 4 seats x ~10 MiB
ROUND_BUDGET_MS = 2.0         # acceptance "about 1 ms per round", with headroom for the shared (slower) test host
NAME = fx.DEVCOLLECT_LAND_BOOK_NAME


def _ledger(monkeypatch):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(step=256), mem=FakeMem())
    # nemochonk-1224: since formhp-verein-1111 a plain hold asks the card first, 0.65 ms on the device. These tests had died on it (no card to ask) and nobody was left to say that a wide pass of the
    # Qwen paid it some 250 times. The question costs here what it costs there, so a landing that asks breaks the budget.
    monkeypatch.setattr(led, "_scope_avail_mib", lambda name: time.sleep(0.00065) or 1e6)
    for i in range(12):
        led.hold(f"scope{i}", 100.0)
    monkeypatch.setitem(vl._CARD, "ledger", led)
    return led


def _round(b, lag):
    held = []
    for _ in range(CHUNKS):
        b.chunk_begin(CHUNK_BYTES)
        held.append(CHUNK_BYTES)
        if len(held) > lag:                       # the poll lets the chunk lag chunks ago go (as one block, the chunk's ticket)
            b.chunk_free(held.pop(0))
    while held:
        b.chunk_free(held.pop(0))
    b.refresh()                                   # the round's end


@pytest.mark.parametrize("lag", [0, 1, 5])
def test_real_sawtooth_costs_about_a_millisecond_and_a_handful_of_posts(monkeypatch, lag):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    _round(b, lag)                                # warm-up round (the ramp)
    best, posts = 1e9, 1 << 30
    for _ in range(3):
        p0 = b.posts
        t0 = time.perf_counter()
        _round(b, lag)
        best = min(best, (time.perf_counter() - t0) * 1e3)
        posts = min(posts, b.posts - p0)
    print(f"REAL lag={lag}: {best:.2f} ms per round, ledger posts per round={posts}")
    assert best <= ROUND_BUDGET_MS, f"{best:.2f} ms per round on the host"
    assert posts <= 10, f"{posts} ledger posts per round in the settled state"
    assert led.scopes.get(NAME) is None and b.inflight_bytes == 0


def test_the_post_never_books_less_than_is_in_flight(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    held = []
    for i in range(200):
        b.chunk_begin(CHUNK_BYTES)
        held.append(CHUNK_BYTES)
        if len(held) > 3:
            b.chunk_free(held.pop(0))
        assert led.scopes.get(NAME, 0.0) >= b.inflight_bytes / float(1 << 20), f"booked LESS than in flight at chunk {i}"
    posted = led.scopes.get(NAME)
    assert posted % fx.LAND_BOOK_STEP_MIB == 0 and posted <= b.inflight_bytes / float(1 << 20) + 2 * fx.LAND_BOOK_STEP_MIB + fx.LAND_BOOK_STEP_MIB


def test_an_empty_book_is_settled_by_the_ledgers_reader_not_at_the_free(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    posts = b.posts
    b.chunk_free(CHUNK_BYTES)
    assert led.scopes.get(NAME) is not None and b.posts == posts, "the free that emptied the book dropped the post at once (the next chunk is ms away: flapping)"
    led.hard_room_mib("some-other-scope")           # a reader: the PULL hook settles the empty book first
    assert led.scopes.get(NAME) is None, "the post stands after the last free for a reader (phantom booking)"
    b.chunk_begin(CHUNK_BYTES)                      # and the next chunk books again
    assert led.scopes.get(NAME) is not None


def test_lendable_mib_pulls_too(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    b.chunk_free(CHUNK_BYTES)
    led.lendable_mib()
    assert led.scopes.get(NAME) is None


def test_a_non_empty_book_keeps_its_post_for_the_reader(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    posted = led.scopes.get(NAME)
    led.hard_room_mib("x")
    assert led.scopes.get(NAME) == posted


def test_the_pull_does_not_deadlock_inside_the_books_own_post(monkeypatch):
    """chunk_begin posts under the book lock and asks hard_room_mib -> the pull -> settle(): it must skip (non-blocking), not wait for the lock it is under."""
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    done = []
    t = threading.Thread(target=lambda: (b.chunk_begin(CHUNK_BYTES), done.append(1)), daemon=True)
    t.start()
    t.join(5.0)
    assert done == [1], "deadlock: settle() waited for the lock chunk_begin holds"


def test_no_clock_thread_is_started(monkeypatch):
    led = _ledger(monkeypatch)
    before = threading.active_count()
    b = fx._LandBook()
    for _ in range(50):
        b.chunk_begin(CHUNK_BYTES)
        b.chunk_free(CHUNK_BYTES)
    assert threading.active_count() == before, "a thread was started (the Timer is gone)"


class _Done:
    def query(self):
        return True


def test_stale_post_after_the_last_free_is_dropped_through_the_pendfree_poll_and_the_reader(monkeypatch):
    """The whole path: the chunk's ticket holds the payload, the round ends, the poll drops it LATER -> on_free -> chunk_free -> the next reader settles."""
    led = _ledger(monkeypatch)
    q = pf.PendFree(event_factory=lambda s: _Done(), capturing=lambda: False)
    monkeypatch.setattr(pf, "on", lambda: True)
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    tk = q.hold([torch.empty(8)], [object()], on_free=lambda: b.chunk_free(CHUNK_BYTES))
    tk.release(poll="none")
    b.refresh()                                   # the round's end while the payload is still held
    assert led.scopes.get(NAME) is not None
    q.poll()                                      # PendFree lets it go AFTER the round end
    led.hard_room_mib("x")
    assert led.scopes.get(NAME) is None and b.inflight_bytes == 0


def test_mutant_without_the_pull_registration_leaves_the_phantom_post(monkeypatch):
    led = _ledger(monkeypatch)
    monkeypatch.setattr(vl, "register_pull", lambda fn: None)                      # MUTANT
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    b.chunk_free(CHUNK_BYTES)
    led.hard_room_mib("x")
    assert led.scopes.get(NAME) is not None, "the mutant must keep the phantom post (else the pull tests above prove nothing)"


def test_deferred_free_is_held_to_the_round_end_and_the_reader_does_not_drop_it(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()
    b.chunk_begin(CHUNK_BYTES)
    b.defer_free(CHUNK_BYTES)                       # a chunk without a ticket: torch parks the free
    led.hard_room_mib("x")                          # the reader must NOT settle a book with deferred bytes
    assert led.scopes.get(NAME) is not None and b.inflight_bytes == CHUNK_BYTES
    b.refresh()                                     # the round's end releases it exactly
    assert led.scopes.get(NAME) is None and b.inflight_bytes == 0


def test_mutant_without_hysteresis_posts_on_every_swing(monkeypatch):
    led = _ledger(monkeypatch)
    orig = fx._LandBook._post_locked
    monkeypatch.setattr(fx._LandBook, "_post_locked", lambda self, mib, exact: orig(self, mib, True))   # MUTANT: every fall is exact
    b = fx._LandBook()
    _round(b, 1)
    p0 = b.posts
    _round(b, 1)
    assert b.posts - p0 > 100, "the no-hysteresis mutant must post per swing (else the posts<=10 assertion above proves nothing)"


def test_the_ledger_is_called_under_the_book_lock_and_the_room_only_on_a_rise_in_source():
    import inspect

    for fn in (fx._LandBook.chunk_begin, fx._LandBook.chunk_free, fx._LandBook.refresh):
        src = inspect.getsource(fn)
        assert src.index("with self._lock:") < src.index("self._post_locked("), fn.__name__
    post = inspect.getsource(fx._LandBook._post_locked)
    assert post.index("if not rising or target <= 0.0:") < post.index("hard_room_mib(") and post.index("self._last_warn < 10.0") < post.index("hard_room_mib(")
    assert "weakref.finalize" not in inspect.getsource(fx._LandBook) and ".finalize(" not in inspect.getsource(fx.FormhpExchangeV2._collect_chunk_device)


def test_concurrent_chunks_end_at_zero(monkeypatch):
    led = _ledger(monkeypatch)
    b = fx._LandBook()

    def work():
        for _ in range(500):
            b.chunk_begin(CHUNK_BYTES)
            b.chunk_free(CHUNK_BYTES)

    ths = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    b.refresh()
    assert b.inflight_bytes == 0 and b.begins == b.frees == 3000 and led.scopes.get(NAME) is None
