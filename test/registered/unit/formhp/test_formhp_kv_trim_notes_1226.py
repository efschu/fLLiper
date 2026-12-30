# SPDX-License-Identifier: Apache-2.0
"""main-1226: host K/V rows that lose their memory are named by no note any more (formhp_hostkv._drop_noted).

A store notes the rows it wrote; the next decode round reads those of them that are on the card anew, out of the host copy. A request that ends without a round (one token; a prompt given up while it was read) leaves its
notes standing. When the K/V level falls their rows lose their memory, and the next question's first round read them: an MMU fault on the card, Xid 13 in ``resolve_many_kernel``.

The kernels are the server's own source on the processor, both forms of the look-up: on many blocks and on one. A row that loses its memory gets a pattern nothing else has: what a round reads of it stands on the card
behind it. Once the memory is really taken away (mprotect), in a process of its own, which a read of it ends with SIGSEGV, as it ended the card's work."""
from __future__ import annotations

import ctypes
import functools
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt import formhp_hostkv as hk
from flliper.srt import formhp_kvstream as ks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

ks._pool_class()                                          # loads the classes now: a case that stands in for a card must not be the first to do it

RB, ROWS, SLOTS, G = 528, 40_000, 1100, 1 << 16           # bytes a row, rows of the pool, blocks on the card, the piece a mapping comes in
LOW = 4_096                                               # tokens the level falls to
_C = ctypes.CDLL(None, use_errno=True)
_C.mmap.restype, _C.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_C.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
NONE, READ_WRITE, PRIVATE_ANONYMOUS = 0, 3, 0x22


GONE = 0xEE                                                # (the cells of these tests hold 0 .. 250 at random)


class Memory:
    """The driver of the staged host copy, on this process's own memory. ``real``: a row without memory cannot be read; otherwise it holds the pattern."""

    def __init__(self, real=False):
        self.log, self.real = [], real

    device = staticmethod(lambda ordinal=None: 0)
    attr = staticmethod(lambda attr, dev: 0)
    granularity = staticmethod(lambda device, loc: G)

    def reserve(self, size, align):
        p = _C.mmap(None, int(size) + (1 << 21), NONE if self.real else READ_WRITE, PRIVATE_ANONYMOUS, -1, 0)
        return (p + (1 << 21) - 1) & ~((1 << 21) - 1)

    def create(self, size, device, loc):
        return int(size)

    def map(self, ptr, size, handle, offset=0):
        assert not self.real or _C.mprotect(ptr, size, READ_WRITE) == 0
        ctypes.memset(ptr, 0, size)

    def unmap(self, ptr, size):
        self.log.append(("unmap", int(ptr), int(size)))
        ctypes.memset(ptr, GONE, size)
        assert not self.real or _C.mprotect(ptr, size, NONE) == 0

    def __getattr__(self, name):                            # set_access_host, release, address_free
        return lambda *a, **k: None


def _bytes(ptr, n):
    return torch.frombuffer((ctypes.c_ubyte * n).from_address(ptr), dtype=torch.uint8)


class Server:
    """One attention layer of a pool with its host copy in stages, the level of the K/V, and what a request does to both."""

    def __init__(self, monkeypatch, many, real=False):
        monkeypatch.setenv("FLLIPER_FORMHP_KVS_MANY", "1" if many else "0")
        monkeypatch.setattr(ks, "_MANY_OFF", [None])
        hk.reset_for_tests()
        monkeypatch.setattr(hk, "_attach_konto", lambda: None)
        hk.set_worker_inline(True)
        self.driver = Memory(real)
        host = [hk.alloc_host_staged((ROWS, RB), ROWS, driver=self.driver, as_tensor=_bytes)[0] for _ in range(2)]
        self.host, self.ls = host, ks.LayerStream(*host, *(torch.zeros(SLOTS * 4, RB, dtype=torch.uint8) for _ in range(2)), SLOTS)
        assert self.ls.sim and ks.many_on() == bool(many)
        self.pool = _Pool(self.ls)
        if hasattr(hk, "note_maps"):                         # (the state before knew nothing of it)
            hk.note_maps(self.pool)
        self.g = torch.Generator().manual_seed(7)

    def read_prompt(self, first, n):
        """A pass writes ``n`` new cells from row ``first`` on, and notes them."""
        k, v = (torch.randint(0, 251, (n, RB), dtype=torch.uint8, generator=self.g) for _ in range(2))
        self.ls.append(torch.arange(first, first + n, dtype=torch.int32), k, v)

    def round(self, first, n):
        """A decode round over the cells ``first .. first + n``. Right when what the card has of them is the host copy's, and it has read no row that had no memory."""
        rows = torch.arange(first, first + n, dtype=torch.int32).reshape(1, n)
        at = self.ls.resolve(rows).reshape(-1).long()
        assert not any(bool((a == GONE).all(-1).any()) for a in (self.ls.arena_k, self.ls.arena_v)), "a round has read rows that have no memory any more"
        return bool((at >= 0).all()) and all(torch.equal(a[at], h[first: first + n]) for a, h in ((self.ls.arena_k, self.host[0]), (self.ls.arena_v, self.host[1])))

    def level(self, tokens):
        hk.after_cap(tokens, 64)

    def mapped(self):
        return hk.mapped_rows()


class _Pool:
    """The real pool's own two answers over one map."""

    def __init__(self, ls):
        self.layer_streams = [ls]

    def __getattr__(self, name):
        if name not in ("maps_used", "drop_noted"):
            raise AttributeError(name)
        return functools.partial(getattr(ks._pool_class(), name), self)


@pytest.fixture(autouse=True)
def _fresh():
    yield
    hk.reset_for_tests()
    hk.set_worker_inline(False)
    ks._reset_for_tests()


def both_kernels(case):
    """The case with a new server, once with each kernel of the look-up."""
    @pytest.mark.parametrize("many", [True, False], ids=["many blocks", "one block"])
    @functools.wraps(case, assigned=("__name__", "__doc__"), updated=())
    def test(monkeypatch, many):
        case(Server(monkeypatch, many))
    del test.__wrapped__
    return test


HIGH = 30_000                                                # a row the lower level has no memory for


def _an_earlier_session(s):
    """Its rows lie on the card: a note for one of them makes the next round read it anew."""
    s.read_prompt(HIGH, 600)
    assert s.round(HIGH, 600)


@both_kernels
def test_requests_of_one_token_then_the_level_falls_then_a_long_prompt(s):
    _an_earlier_session(s)
    for _ in range(4):
        s.read_prompt(HIGH, 600)                             # a prompt into the rows the session before gave back; its one token ends it, no round follows
    s.level(LOW)
    assert s.mapped() < HIGH
    s.read_prompt(0, 3000)
    assert s.round(0, 3000)
    assert s.round(0, 3000) and s.round(0, 3000)


@both_kernels
def test_a_prompt_given_up_while_it_is_read_then_the_level_falls_then_the_next_question(s):
    _an_earlier_session(s)
    s.read_prompt(HIGH - 2000, 2000)                         # two pieces of a prompt; whoever asked is gone before the third
    s.read_prompt(HIGH, 2000)
    s.level(LOW)
    s.read_prompt(100, 40)
    assert s.round(100, 40)
    assert s.round(100, 40)


@both_kernels
def test_what_a_session_that_goes_on_has_on_the_card_is_right_behind_the_trim(s):
    """Its cells are fetched once more, and new ones keep coming."""
    s.read_prompt(0, 2000)
    _an_earlier_session(s)
    assert s.round(0, 2000)
    s.read_prompt(HIGH, 600)
    s.level(LOW)
    s.read_prompt(2000, 64)
    assert s.round(0, 2064) and s.round(0, 2064)


@both_kernels
def test_a_row_that_belongs_to_another_session_by_then_is_read_as_that_session_wrote_it(s):
    """The level falls and rises again, the rows go to somebody else: a note is no more than "read this row anew", and what is read is what stands there now."""
    _an_earlier_session(s)
    s.read_prompt(HIGH, 600)
    s.level(LOW)
    hk.before_cap(ROWS - 200, 64)
    assert s.mapped() >= HIGH + 600
    s.read_prompt(HIGH, 600)                                 # the new owner
    assert s.round(HIGH, 600) and s.round(HIGH, 600)


@both_kernels
def test_a_trim_that_takes_nothing_tells_nobody(s):
    _an_earlier_session(s)
    before = int(s.ls.ctl[18])
    s.level(ROWS - 64)
    assert int(s.ls.ctl[18]) == before == 0 and not s.driver.log


@both_kernels
def test_the_hosts_giver_takes_only_rows_nobody_was_ever_given(s):
    """Host RAM runs short: what is given back lies above every row that was asked for, no note can name it -- and it waits for nobody."""
    _an_earlier_session(s)
    s.level(LOW)
    s.read_prompt(0, 64)
    assert s.round(0, 64) and s.round(0, 64)
    hk.before_cap(2 * LOW, 64)
    top = s.mapped()
    s.read_prompt(LOW + 100, 200)
    hk.give_prefetch(1 << 30)
    assert 2 * LOW <= s.mapped() <= top and s.round(LOW + 100, 200)


class Card:
    """Two streams of a card: what is launched waits in its stream, an event stands behind it, and who waits for the event lets that stream get there."""

    def __init__(self, monkeypatch, forward=True):
        self.todo, self.now, card = {"forward": [], "planner": []}, "planner", self
        self.log = []

        class On:
            def __init__(self, st):
                self.st = st

            def __enter__(self):
                self.was, card.now = card.now, self.st.name

            def __exit__(self, *a):
                card.now = self.was

        class Event:
            def record(self):
                self.on, self.at = card.now, len(card.todo[card.now])

            def synchronize(self):
                card.log.append(("wait", self.on))
                for _ in range(self.at):
                    card.todo[self.on].pop(0)()

        sched = SimpleNamespace(forward_stream=SimpleNamespace(name="forward") if forward else None)
        monkeypatch.setattr(hk, "_sched", lambda: sched)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "stream", On)
        monkeypatch.setattr(torch.cuda, "Event", Event)

    def launch(self, fn, stream=None):
        self.todo[stream or self.now].append(fn)

    def go(self):
        for q in self.todo.values():
            while q:
                q.pop(0)()


def _the_level_falls_beside_a_round(monkeypatch, many, forward):
    """``forward`` False: the word and the event stand on the planner's stream."""
    s = Server(monkeypatch, many)
    s.read_prompt(0, 2000)
    _an_earlier_session(s)
    assert s.round(0, 2000)
    s.read_prompt(HIGH, 600)                                 # one token, no round
    card = Card(monkeypatch)
    told, s.pool.drop_noted = s.pool.drop_noted, lambda: card.launch(told) or 1
    if not forward:
        def planners_alone():
            s.pool.drop_noted()
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
            return 1

        monkeypatch.setattr(hk, "_drop_noted", planners_alone)
    right = []

    def running():
        word, s.ls.ctl[18] = int(s.ls.ctl[18]), 0            # it looked for the word when it began: one that comes now is the next round's
        right.append(s.round(0, 2000))
        s.ls.ctl[18] = word

    card.launch(running, "forward")                          # on the card since before the level falls, and going to read the notes
    s.level(LOW)
    assert s.mapped() < HIGH
    card.launch(lambda: right.append(s.round(0, 2000)), "forward")           # and the round behind it
    card.go()
    assert right == [True, True]


@pytest.mark.parametrize("many", [True, False], ids=["many blocks", "one block"])
def test_the_level_falls_while_a_round_is_on_the_card(monkeypatch, many):
    """The memory goes behind that round."""
    _the_level_falls_beside_a_round(monkeypatch, many, True)


@pytest.mark.parametrize("many", [True, False], ids=["many blocks", "one block"])
def test_a_trim_that_waits_for_the_planners_stream_alone_is_seen(monkeypatch, many):
    """What the case above is worth: with the word and the event on the planner's stream, where they stood, the memory is gone before the round reads the notes."""
    with pytest.raises(AssertionError, match="rows that have no memory"):
        _the_level_falls_beside_a_round(monkeypatch, many, False)


def test_a_prefix_that_is_still_fetched_ahead_keeps_its_rows(monkeypatch):
    """A prompt is given up while its next layer's prefix comes on a stream of its own; the memory goes behind that copy as well."""
    from flliper.srt import formhp_devorder as do

    s = Server(monkeypatch, True)
    _an_earlier_session(s)
    card, seen = Card(monkeypatch), []
    card.todo["ahead"] = []

    def record_event():
        ev = torch.cuda.Event()
        ev.on, ev.at = "ahead", len(card.todo["ahead"])
        return ev

    where = torch.device("cuda", 0)
    hk._sched().forward_stream.device = where
    monkeypatch.setattr(do, "_NAMED_STREAMS", {(0, "kvs-roll"): SimpleNamespace(name="ahead", record_event=record_event)})
    card.launch(lambda: seen.append(bool((s.host[0][HIGH: HIGH + 600] == GONE).all(-1).any())), "ahead")
    s.level(LOW)
    assert seen == [False] and s.mapped() < HIGH
    assert do.stream_if_made(where, "nobody made this one") is None and do.stream_if_made(None, "kvs-roll") is None


def test_nothing_is_held_while_the_page_thread_waits_for_the_card(monkeypatch):
    """Whoever needs rows at once maps them himself meanwhile: neither the books' lock nor the mapping's is taken."""
    import threading

    s, seen = Server(monkeypatch, True), []
    _an_earlier_session(s)
    Card(monkeypatch)
    st, real = hk._STAGE, torch.cuda.Event.synchronize

    def synchronize(self):
        free = []
        t = threading.Thread(target=lambda: free.extend(bool(l.acquire(timeout=5)) and (l.release() or True) for l in (st.lock, st.map_lock)))
        t.start(); t.join()
        seen.append((self.on, free, not s.driver.log))
        real(self)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", synchronize)
    s.level(LOW)
    assert ("forward", [True, True], True) in seen and all(f == [True, True] for _o, f, _u in seen) and s.driver.log, seen


def test_maps_that_cannot_be_told_keep_their_rows(monkeypatch):
    s = Server(monkeypatch, True)
    _an_earlier_session(s)

    def broken():
        raise RuntimeError("request_drop failed (CUDA error 999)")

    s.pool.drop_noted = broken
    top = s.mapped()
    s.level(LOW)
    assert s.mapped() == top and not s.driver.log and any("WARN trim failed" in x for x in hk.LINES)


@pytest.mark.parametrize("many", [True, False], ids=["many blocks", "one block"])
def test_with_the_memory_really_gone(many):
    """The first case once more, in a process of its own: a row without memory cannot be read there."""
    r = subprocess.run([sys.executable, os.path.abspath(__file__), str(int(many))], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "right" in r.stdout, (signal.Signals(-r.returncode).name if r.returncode < 0 else r.returncode, r.stdout[-300:], r.stderr[-1500:])


def test_the_starts_first_level_falls_before_anybody_has_used_a_map(monkeypatch):
    """Behind the self-test, which puts its map back: no round has run, the stream of the rounds is not known, and the rows go."""
    s = Server(monkeypatch, True)
    _an_earlier_session(s)                                   # (the self-test's own cells)
    s.ls.reset(force=True)
    Card(monkeypatch, forward=False)
    s.level(LOW)
    assert s.mapped() < HIGH and s.driver.log and not any("WARN" in x for x in hk.LINES)


def test_before_the_rounds_stream_is_known_nothing_is_taken_that_a_map_may_name(monkeypatch):
    s = Server(monkeypatch, True)
    _an_earlier_session(s)
    Card(monkeypatch, forward=False)
    top = s.mapped()
    s.level(LOW)
    assert s.mapped() == top and not s.driver.log and any("is not known yet" in x for x in hk.LINES)


def test_every_pool_with_a_host_copy_is_told():
    import inspect

    src = inspect.getsource(ks._pool_class())
    assert src.count("_hostkv.note_maps(self)") == 1 and src.index("self.layer_streams.append(") < src.index("_hostkv.note_maps(self)")
    trim = inspect.getsource(hk.HostKvStage.trim_rows)
    assert trim.index("_drop_noted()") < trim.index("self.driver.unmap(")
    whole = inspect.getsource(hk)
    assert whole.count("self.driver.unmap(") == 4            # a region that goes for good, two mappings that failed half way, and the trim: rows somebody had go through the last one alone


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as _mp:
        _s = Server(_mp, sys.argv[1] == "1", real=True)
        _an_earlier_session(_s)
        _s.read_prompt(HIGH, 600)
        _s.level(LOW)
        _s.read_prompt(0, 3000)
        print("right" if _s.round(0, 3000) else "wrong", flush=True)
        os._exit(0)
