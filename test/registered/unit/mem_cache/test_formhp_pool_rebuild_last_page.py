# SPDX-License-Identifier: Apache-2.0
"""FORMHP-POOL-REBUILD: the page whose write ends just as wrong ones are taken off the disk goes, too.

A page is on the list of what this server has written, or it is under way: who takes back asks for both, one behind the other. Between the note that it is written and the moment its write counted as ended it was on
both. He was told to ask again (it is being written), saw that its write had ended, asked no more and said that nothing was left: the page stayed on the disk under a good name. The store's own bookkeeping
(``LRUFileEvictor``), real files, the write on a thread of its own."""
from __future__ import annotations

import importlib.util
import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pool_rebuild as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_of_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D = _load("test_formhp_pool_rebuild_disk_1225")
_fresh = D._fresh                                                              # (the fixture)
NAME = "late" + D.SUFFIX


class Write(threading.Thread):
    """A write that ends slowly: it stands behind the note that its page is written until :meth:`go` (one second at most)."""

    def __init__(self, store, monkeypatch):
        super().__init__(daemon=True)
        self.store, self.there, self.on, real = store, threading.Event(), threading.Event(), R.note_written

        def note(store, name, written=True):
            got = real(store, name, written)
            if threading.current_thread() is self and not self.there.is_set():
                self.there.set()
                self.on.wait(1.0)
            return got

        monkeypatch.setattr(R, "note_written", note)
        self.start()
        assert self.there.wait(5)

    def run(self):
        D._write(self.store, NAME)

    def go(self):
        self.on.set()
        self.join(5)
        assert not self.is_alive()


@pytest.mark.parametrize("ends", ["behind the first question", "behind the last"])
def test_taken_back_while_its_write_ends(tmp_path, monkeypatch, ends):
    s = D._store(tmp_path)
    D._write(s, "before" + D.SUFFIX)
    w, real = Write(s, monkeypatch), s.drop_named

    def drop_named(names, lock=False):
        got = real(names, lock=lock)
        if ends == "behind the first question":
            w.go()
        return got

    monkeypatch.setattr(s, "drop_named", drop_named)
    got = R.take_back(0.0)
    w.go()
    monkeypatch.undo()
    assert not D._files(s) and got == (2, 0) and not s._lru and not s.in_flight() and not R._LATE
    D._write(s, NAME)                                                          # the next page of this name is one like any other
    assert D._files(s) == {NAME} and R.note_written(s, NAME) == ""


def test_the_lists_are_made_anew_while_its_write_ends(tmp_path, monkeypatch):
    h, _talks = D._two_owners(tmp_path)
    names = set(D._noted(h.disk))
    w = Write(h.disk, monkeypatch)
    D._found(h)
    steps = [h.tick(100.0)]
    w.go()
    while not steps[-1] and len(steps) < 5:
        steps.append(h.tick(100.0 + 0.1 * len(steps)))
    assert steps[-1] is True and not (names | {NAME}) & D._files(h.disk) and not R._LATE and not D._noted(h.disk)
    assert R.status()["files"] == len(names) + 1


class Store:
    """A store whose pages are what the list says; ``writing``: those somebody is writing."""

    def __init__(self, *writing):
        self.writing, self.gone = list(writing), []

    def in_flight(self):
        return list(self.writing)

    def drop_named(self, names, lock=False):
        done = [n for n in names if n not in self.writing]
        self.gone += done
        return done, [n for n in names if n in self.writing]


def test_a_page_that_is_written_once_more_and_stays_so_is_said_to_be_left():
    """It is on the list, so its file is a wrong one, and this write may leave it there (it finds the file and writes nothing)."""
    s = Store("x")
    for name in ("a", "x", "b"):
        R.note_written(s, name)
    assert R.take_back(0.0) == (2, 1) and s.gone == ["a", "b"] and set(R._LATE) == {"x"}
    s.writing.clear()
    assert R.note_written(s, "x", False) == ""                                 # (the file was there)
    assert R.take_back(0.0)[1] == 0 and "x" in s.gone


def test_where_nothing_is_deleted_the_second_question_locks_too(monkeypatch):
    """The lists had not been counted and right once in this start: the files stay on the disk under a name nobody reads."""
    s, asked, looks = Store("x"), [], [["x"], []]
    s.in_flight = lambda: looks.pop(0)

    def drop_named(names, lock=False):
        asked.append((names, lock))
        return ([], names) if len(asked) == 1 else (names, [])

    s.drop_named = drop_named
    R.note_written(s, "x")
    monkeypatch.setitem(R._ST, "files", "lock")
    assert R.take_back(0.0) == (1, 0) and asked == [(["x"], True), (["x"], True)] and not R._LATE


def test_a_disk_that_did_not_let_go_is_asked_once_more():
    s, refused = Store(), []

    def drop_named(names, lock=False):
        k = len(names) if refused else 1
        refused.append(names[k:])
        s.gone += names[:k]
        return names[:k], names[k:]

    s.drop_named = drop_named
    for name in "abc":
        R.note_written(s, name)
    assert R.take_back(0.0) == (3, 0) and s.gone == ["a", "b", "c"] and refused == [["b", "c"], []]


def test_a_page_found_on_the_disk_by_the_write_that_was_under_way_goes(tmp_path):
    """The lists are made anew while a page that this server wrote is being written once more; that write finds the file there and leaves it."""
    h, _talks = D._two_owners(tmp_path)
    D._write(h.disk, NAME)
    assert h.disk.reserve(NAME, 512, key=NAME, owner_writes_whole_file=False)
    D._found(h)
    assert h.tick(100.0) is False and R.closed() and D._noted(h.disk) == [NAME]
    h.disk.commit(NAME, written=False)
    assert D._files(h.disk) >= {NAME} and h.tick(100.1) is True and NAME not in D._files(h.disk) and not R._LATE and not D._noted(h.disk)


def test_a_write_that_hangs_does_not_keep_the_door_closed_for_ever(tmp_path):
    h, _talks = D._two_owners(tmp_path)
    D._write(h.disk, NAME)
    assert h.disk.reserve(NAME, 512, key=NAME, owner_writes_whole_file=False)
    D._found(h)
    assert h.tick(100.0) is False and h.tick(100.0 + R.HELD_S / 2) is False and R.closed()
    assert h.tick(100.0 + R.HELD_S) is True and not R.closed() and set(R._LATE) == {NAME}
    h.disk.commit(NAME)                                                        # it is judged when it ends
    assert NAME not in D._files(h.disk) and not R._LATE


@pytest.mark.parametrize("cap", [10 ** 9, 0], ids=["a cap", "no cap"])
def test_a_page_enters_everything_or_nothing(tmp_path, cap):
    """The same bookkeeping as before in one step: line, index, LRU, and no longer under way."""
    from flliper.srt.mem_cache.storage.file.l3_index import L3Index

    s = D._store(tmp_path, cap=cap)
    s.l3_index = L3Index(str(tmp_path / "idx"), cap=1 << 10)
    D._write(s, NAME, b"\5" * 700)
    lines = [ln.split(" ") for ln in open(s._journal.path).read().split("\n")[1:-1]]
    size = s._allocated_size(os.stat(tmp_path / (NAME + ".bin")))
    assert [(x[0], int(x[2]), x[3]) for x in lines] == [("R", 700, NAME), ("C", size, NAME)] and s.l3_index.has([NAME]) == [True] and not s._pending_writes
    assert dict(s._lru) == ({NAME: size} if cap else {}) and s._total_bytes == (size if cap else 0) and not s._lock.locked()
    os.remove(tmp_path / (NAME + ".bin"))
    assert s.reserve("gone" + D.SUFFIX, 512, key="gone" + D.SUFFIX, owner_writes_whole_file=False)
    s.commit("gone" + D.SUFFIX)                                                # its file went meanwhile: no line says that it landed
    assert open(s._journal.path).read().count("\nC ") == 1 and not s._pending_writes and not s._lock.locked()
