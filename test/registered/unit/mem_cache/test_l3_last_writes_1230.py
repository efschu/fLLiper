# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3-LAST (mem_cache/l3_last_writes): a server ends right behind a very long prompt, and there is no room, or no time, for all of it. What gets to the disk is the beginning of the conversation used last, whole sections of
it, up to a state somebody can go on from; the store stays within its limit, and nothing goes for it.

The server is the one of test_l2_room_1226: the real prefix tree, the real pools over arenas in shared memory, the real store with its writer's pass and its evictor. States are files of an arena of their own, as on the metal."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import time
import types
from collections import deque
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import l3_final_drain as FD  # noqa: E402
from flliper.srt.mem_cache import l3_last_writes as LAST  # noqa: E402
from flliper.srt.mem_cache import l3_secured as l3s  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
L3_ASYNC_REAL = True                                                                     # (the scheduler's forms of l3_secured, not the bench's writing ones)


def _load(name):
    spec = importlib.util.spec_from_file_location("_last_" + name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


H = _load("test_l2_room_1226")
B, PAGES, PASS, PAGE = H.B, H.PAGES, H.PASS, H.PAGE
pytestmark = H.pytestmark
host = H.host
A, C, D = "chatcmpl-a", "chatcmpl-c", "chatcmpl-d"
STATE = 8192
EVERY = 3                                                                                # passes from one state to the next
SECTION = EVERY * PAGES * (B.KV_TOTAL + B.Q_TOTAL) + STATE


class End:
    """Who has computed something and is ended at once. ``places``: pages host RAM has room for."""

    def __init__(self, host, tmp_path, places=280, state=STATE, blocks=False):
        self.h, self.state = host(places=places), state
        h, be = self.h, self.h.be
        self.be = be
        self.states = be._arenas[state] = ShmArena(str(tmp_path / "ram" / "state.bin"), state, 64)
        l3s.register_backend(self.states, be), l3s.arrays(self.states, create=True)
        be._l3wb_anchor_min_bytes = lambda: state
        urc._PDFLIP_ARMED_TREES.add(h.tree)
        self.texts, self.ev, be._l3_used = {}, be._evictor, deque()
        if blocks:
            return
        # the store counts what a file takes on the disk. A server's are whole blocks (test_with_the_sizes_of_a_server), these have 32 and 64 bytes, and would be 4096 each to it
        ev, many = self.ev, self.ev.commit_many
        ev._allocated_size = lambda st: st.st_size
        ev.commit_many = lambda pages: many([(k, new, when, size if size < 0 else os.stat(ev._path_for_stem(k)).st_size) for k, new, when, size in pages])

    def says(self, rid, n, passes, written=False):
        text = self.texts[rid] = H._text(n, passes)
        self.h.ask(rid, text, seconds=0)
        self.h.end(rid)
        for k in range(EVERY, passes + 1, EVERY):
            B._put(self.states, self.stem(self.h.names[rid][k * PAGES - 1]), self.state, 0)
        if written:
            self.h.rests(60.0)
            assert self.on(rid) == [True] * passes * PAGES and self.states_of(rid) == list(range(EVERY, passes + 1, EVERY))

    def stem(self, name):
        return self.be._get_suffixed_key(f"{name}.mamba")

    def on(self, rid):
        """Of each page of it: is it on the disk, with its index page?"""
        return [all(os.path.exists(self.be._existing_path(self.be._get_suffixed_key(x))) for x in (name, f"{name}.{H.PoolName.QSA_INDEXER}")) for name in self.h.names[rid]]

    def states_of(self, rid):
        """Behind which passes there is a state on the disk."""
        return [k for k in range(EVERY, len(self.h.names[rid]) // PAGES + 1, EVERY) if os.path.exists(self.be._existing_path(self.stem(self.h.names[rid][k * PAGES - 1])))]

    def full(self, room, monkeypatch):
        """The store is one of several with one limit, the others may have older files, and nobody looks through them any more. ``room`` bytes are left."""
        ev = self.ev
        with ev._lock:
            lies = ev._directory_bytes_locked()
        ev.set_limits(max_size_bytes=lies + room)
        monkeypatch.setattr(ev, "_pot", types.SimpleNamespace(known=True, may_give=lambda: True, others=lambda: True, stop=types.SimpleNamespace(set=lambda: None), own=types.SimpleNamespace(order=None, blind=False, looks=0, more=lambda: [])))
        monkeypatch.setattr(ev, "_pot_ended", True)
        monkeypatch.setattr(FD, "LOOK_SHARE", 0.0)

    def within(self):
        with self.ev._lock:
            return self.ev._directory_bytes_locked() <= self.ev.max_size_bytes

    def ends(self, seconds=20.0, **kw):
        return FD.drain_backend(self.be, (kw["clock"] if kw else time.monotonic)() + seconds, **kw)


@pytest.fixture
def server(host, tmp_path, monkeypatch):
    yield lambda **kw: End(host, tmp_path, **kw)
    urc._PDFLIP_ARMED_TREES.clear()


def _cuts(caplog):
    return [r.getMessage() for r in caplog.records if f"{LAST.MARK} CUT" in r.getMessage()]


def test_a_very_long_prompt_and_a_full_store(server, monkeypatch, caplog):
    """Its last pages lie in front of its first ones in host RAM: those had the places somebody else has given up. RED before: all states went first, all of the index behind them, then the pages by their places: the end of the
    prompt, and of its beginning what was left."""
    s = server()
    s.says(A, 1, 9, written=True)
    s.says(C, 2, 30)
    assert not any(s.on(C)) and not s.states_of(C)
    s.full(4 * SECTION + SECTION // 2, monkeypatch)
    got = s.ends()
    there = s.on(C)
    assert there == [True] * 4 * EVERY * PAGES + [False] * 6 * EVERY * PAGES and s.states_of(C) == [3, 6, 9, 12]
    assert s.within() and all(s.on(A)) and s.states_of(A) == [3, 6, 9] and got["stopped"] == "full" and not got["refused"]
    assert len(_cuts(caplog)) == 1 and f"the first {12 * PASS} of the {30 * PASS} tokens" in _cuts(caplog)[0] and "%.2f GB behind them" % (6 * SECTION / 1e9) in _cuts(caplog)[0]


def test_with_the_sizes_of_a_server(server, monkeypatch, caplog):
    """Qwen3.8-Flash-Next's: 811 008 bytes a page, 49 152 its index, 115 458 048 a state, whole blocks all of them. So the store counts by its own rule here, what the files take on the disk, and it is what the sections were reckoned with."""
    page, index, state = 811008, 49152, 115458048
    monkeypatch.setattr(B, "KV_TOTAL", page)
    monkeypatch.setattr(B, "Q_TOTAL", index)

    def to_host(h, _card, places, card, _io, pool_transfers=None):
        """(H.Host._to_host, with the rows at the beginning of a page that size.)"""
        rows = h.rows[torch.as_tensor(card).long()].contiguous()
        for k, first in enumerate(torch.as_tensor(places).view(-1, H.PAGE)[:, 0].tolist()):
            place, row = (first - H.STAGING) // H.PAGE, rows[k * H.PAGE: (k + 1) * H.PAGE].numpy()
            ctypes.memmove(h.kv.slot_ptr(place), row.ctypes.data, row.nbytes)
            name, half = h.kv.slot_stem(place).removesuffix(B.SFX), torch.zeros(index, dtype=torch.uint8)
            h.copied[name] += 1
            h.index.write([h.be._get_suffixed_key(f"{name}.{H.PoolName.QSA_INDEXER}")], [index], [((0, index),)], [half.data_ptr()])

    monkeypatch.setattr(H.Host, "_to_host", to_host)
    s, section = server(places=100, state=state, blocks=True), EVERY * PAGES * (page + index) + state
    s.says(C, 2, 9)
    s.full(2 * section + section // 2, monkeypatch)
    with s.ev._lock:
        was = s.ev._directory_bytes_locked()
    s.ends()
    files = [p.stat() for p in Path(s.be.file_path).rglob("*.bin")]
    assert s.on(C) == [True] * 2 * EVERY * PAGES + [False] * EVERY * PAGES and s.states_of(C) == [3, 6]
    with s.ev._lock:
        assert s.ev._directory_bytes_locked() - was == 2 * section == sum(x.st_blocks * 512 for x in files) == sum(x.st_size for x in files)
    assert s.within() and len(_cuts(caplog)) == 1 and f"the first {6 * PASS} of the {9 * PASS} tokens" in _cuts(caplog)[0] and "%.2f GB behind them" % (section / 1e9) in _cuts(caplog)[0]


def test_room_is_looked_for_once_if_there_is_time(server, monkeypatch, caplog):
    """MUTANT: again for every section."""
    s, asked = server(), []
    s.says(C, 2, 30)
    s.full(SECTION, monkeypatch)
    monkeypatch.setattr(FD, "LOOK_SHARE", 0.4)

    def look(n, seconds):
        asked.append(n)
        assert 7 < seconds <= 8
        s.ev.set_limits(max_size_bytes=s.ev.max_size_bytes + 4 * SECTION)

    monkeypatch.setattr(s.ev, "last_look", look)
    s.ends()
    assert asked == [9 * SECTION] and s.states_of(C) == [3, 6, 9, 12, 15] and s.within() and len(_cuts(caplog)) == 1


def test_where_everything_fits_everything_is_written(server, monkeypatch, caplog):
    s = server()
    s.says(A, 1, 9, written=True)
    s.says(C, 2, 31)                                                                     # (a pass behind its last state)
    s.full(12 * SECTION, monkeypatch)
    got = s.ends()
    assert all(s.on(C)) and len(s.states_of(C)) == 10 and got["stopped"] == "done" and got["pending"] == 0 and not _cuts(caplog)


def test_the_conversation_used_last_comes_first(server, monkeypatch, caplog):
    """Of the other one goes what still fits. What both begin with is there once."""
    s = server(places=600)
    s.says(C, 2, 15)
    s.says(D, 3, 12)
    s.full(6 * SECTION + 100, monkeypatch)
    s.ends()
    assert all(s.on(D)) and s.on(C) == [True] * 2 * EVERY * PAGES + [False] * 3 * EVERY * PAGES and s.states_of(C) == [3, 6] and s.within()
    assert len(_cuts(caplog)) == 1 and f"the first {6 * PASS} of the {15 * PASS} tokens" in _cuts(caplog)[0]


@pytest.mark.parametrize("sections", [0, 1, 4])
def test_the_seconds_are_over_before_everything_is_written(server, monkeypatch, caplog, sections):
    """Whenever that is, whatever is there can be gone on with up to its last state."""
    s, now = server(), [0.0]
    s.says(A, 1, 9, written=True)
    s.says(C, 2, 30)
    s.full(40 * SECTION, monkeypatch)
    written = s.be.l3_write_behind_pass

    def slow(**kw):
        got = written(**{**kw, "slice_s": 0})
        now[0] += 1.0
        return got

    monkeypatch.setattr(s.be, "l3_write_behind_pass", slow)
    got = s.ends(seconds=sections, clock=lambda: now[0])
    assert got["stopped"] == "deadline" and s.states_of(C) == [EVERY * (k + 1) for k in range(sections)]
    assert s.on(C) == [True] * sections * EVERY * PAGES + [False] * (10 - sections) * EVERY * PAGES
    assert len(_cuts(caplog)) == 1 and "seconds" in _cuts(caplog)[0] and f"the first {sections * EVERY * PASS} of" in _cuts(caplog)[0]


def test_a_tree_nobody_can_read_costs_only_the_order(server, monkeypatch, caplog):
    """The signal may come in the middle of its work. Then the last writes are those there always were."""
    s = server()
    s.says(C, 2, 30)
    monkeypatch.setattr(LAST, "_paths", lambda be: iter([None]))
    got = s.ends()
    assert got["stopped"] == "done" and all(s.on(C)) and len(s.states_of(C)) == 10 and s.be._l3wb_only is None and [r for r in caplog.records if "in order raised" in r.getMessage()]


def test_what_has_its_copy_already_is_not_written_again(server, monkeypatch):
    """The conversation goes on: only what is new of it has no copy."""
    s = server(places=600)
    s.says(C, 2, 9, written=True)
    text, was = H._text(2, 15), s.on(C)
    s.h.ask(C, text, seconds=0)
    s.h.end(C)
    names = s.h.names[C]
    for k in (12, 15):
        B._put(s.states, s.stem(names[k * PAGES - 1]), STATE, 0)
    parts = [(tokens, [(p.begin, p.end, p.bytes) for p in some]) for tokens, some in LAST.sections(s.be)]
    assert was == [True] * 72 and parts == [(15 * PASS, [(9 * PASS, 12 * PASS, SECTION), (12 * PASS, 15 * PASS, SECTION)])]
    s.full(SECTION, monkeypatch)
    s.ends()
    assert s.states_of(C) == [3, 6, 9, 12] and sum(s.on(C)) == 12 * PAGES


def test_only_the_places_of_the_section_that_is_next(server):
    s, new = server(), torch.arange(5).numpy()
    arena, slots = s.states, torch.tensor([3, 5, 8, 9, 11]).numpy()
    assert LAST.only(arena, slots, new, None) is new
    assert LAST.only(arena, slots, new, {id(arena): [5, 11]}).tolist() == [1, 4] and not LAST.only(arena, slots, new, {}).shape[0]
