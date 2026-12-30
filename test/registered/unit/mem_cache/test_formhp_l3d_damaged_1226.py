# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: a damaged file does not stand in the way of its page.

Its length, its header or its checksum is not what was written: the read fails and the request computes its prompt, that was so before. But the file stayed and the index named it. So the page computed instead was not written, because one of
that name was there, and the next return failed at the same place, every one of every conversation that shares the page. Now the file goes: into ``locked/``, or, where that would be more than a little, off the disk.

Real here: the tree, the store, its files, its native index, reads and writes (test_formhp_l3d_1221's server); several starts on one folder. CPU only."""
from __future__ import annotations

import contextlib
import ctypes
import os
import struct
import threading
from array import array

import numpy as np
import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt.managers.schedule_batch import Req
from flliper.srt.sampling.sampling_params import SamplingParams
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_l3d_1221 import P, _check_rows, _counters_sane, _no_tier_left_behind, _Server, _session, _turn  # noqa: F401 -- with its fixture (autouse)
from test_formhp_l3d_kept_files_1225 import before  # noqa: F401 -- a fixture: the build before
from test_formhp_l3d_pool_rebuild_1226 import _files, _size

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

TRACKS, MORE = ((64, 64), (130, 128), (200, 192)), [7001 + i for i in range(40)]
OTHER = [3000 + (i * 29) % 613 for i in range(200)]
WHILE, NEXT = "while the server runs", "found by the next start"
#: what is hurt, how, what the read says of it
HURT = {
    "a page": ("page", lambda path: _flip(path, L3.PAGE_HDR + 5), "page crc32c mismatch"),
    "a page's header": ("page", lambda path: _flip(path, struct.calcsize("<8sIIIIIQI")), "page header does not match its key"),
    "a page cut short": ("page", lambda path: _cut(path, 0.5), "page read status [2]"),
    "a page of nothing": ("page", lambda path: _cut(path, 0), "page read status [2]"),
    "a page with more behind it": ("page", lambda path: _cut(path, 2), "page read status [2]"),
    "a state": ("state", lambda path: _flip(path, L3.STATE_HDR + 5), "state crc32c mismatch"),
    "a state's header": ("state", lambda path: _flip(path, struct.calcsize("<8sIIIIIQIIQI4Q")), "state header does not match the lookup"),
    "a state cut short": ("state", lambda path: _cut(path, 0.5), {WHILE: "state read status 2", NEXT: "state header does not match the lookup"}),
    "a state of nothing": ("state", lambda path: _cut(path, 0), {WHILE: "state read status 2", NEXT: "state header does not match the lookup"}),
}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "l3").mkdir()
    return tmp_path / "l3" / "nc-direct"


def _path(st, kind, said, deep):
    """The file of the conversation's fourth page, or of its state at ``deep``, where this store looks for it."""
    hexes = L3.page_hexes(array("q", said), len(said) // P, P, None)
    if kind == "page":
        return st.page_path(hexes[3])
    j, tail = deep // P, deep % P
    return st.state_path(hexes[j - 1], tail, L3.state_key(hexes[j - 1], said[j * P: deep])[:16])


def _flip(path, at):
    with open(path, "r+b") as f:
        f.seek(at)
        b = f.read(1)[0]
        f.seek(at)
        f.write(bytes([b ^ 0x40]))


def _cut(path, share):
    """What a crash may leave: the name is there, the end of the file is not."""
    os.truncate(path, int(os.path.getsize(path) * share))


def _plan(s, rid, prompt):
    """A request arrives and its read is planned -> the job, not read yet."""
    req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = req.multimodal_inputs = None
    s.l3.on_arrival(req)
    if s.l3.lookup_q:
        s.l3._run_lookup(s.l3.lookup_q.popleft())
    s.l3.service(s.sched)
    return s.l3.restore_q.popleft()


def _read(s, rj):
    """... read, as the read thread does it, and taken in by the scheduler."""
    try:
        s.l3._restore(rj)
        rj.ok = True
    except Exception as exc:  # noqa: BLE001 -- the read thread's way
        rj.ok, rj.why = False, f"{type(exc).__name__}: {exc}"
    s.l3.done_q.append(rj)
    s.l3.service(s.sched)
    assert not s.l3.holds(rj.req)
    return rj


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if "DAMAGED FILE" in r.getMessage()]


@pytest.mark.parametrize("build, when", [("this build's", WHILE), ("this build's", NEXT), ("of the build before", NEXT)])
@pytest.mark.parametrize("what", list(HURT))
def test_a_damaged_file_goes_and_what_is_computed_instead_is_written_and_comes_back(monkeypatch, root, caplog, what, build, when, before):  # noqa: F811
    kind, hurt, why = HURT[what]
    with before() if build != "this build's" else contextlib.nullcontext(monkeypatch) as m:
        s1, prompt, out, states = _session(m, root)
        said, deep = list(prompt) + list(out), max(states)
        path = _path(s1.l3.store, kind, said, deep)
    name, key, first = os.path.basename(path), os.path.relpath(path, root), _files(root)
    right = first[key][1]
    if when == NEXT:
        hurt(path)
    s2 = _Server(monkeypatch, root)
    st = s2.l3.store
    if when == WHILE:
        hurt(path)
    damaged = _files(root)[key][1]
    with caplog.at_level("INFO"):
        _req, _lk, rj = s2.arrive_and_restore("b-arrive", said + MORE)
    assert not rj.ok and (why if isinstance(why, str) else why[when]) in rj.why
    # nobody reads it any more, and it is there for who wants to look at it
    now = _files(root)
    assert key not in now and now.pop(f"locked/{name}")[1] == damaged and now == {k: v for k, v in first.items() if k != key}
    assert _lines(caplog) == [f"FORMHP-L3D DAMAGED FILE {name}: its length, its header or its checksum is not what was written -- put aside in locked/, where nobody reads it"]
    assert st.bytes_used() == _size(root), "it counts against the budget"
    # the request computes its prompt: the same page or state once more, under this build's name
    assert len(s2.req("b", said + MORE).prefix_indices) == 0
    _turn(s2, "c", prompt, out, TRACKS)
    assert s2.drain_persist() >= 1
    again, hdr = _path(st, kind, said, deep), L3.PAGE_HDR if kind == "page" else L3.STATE_HDR
    assert os.path.splitext(again)[1] == (L3.PAGE_EXT if kind == "page" else L3.STATE_EXT) and os.path.splitext(again)[0] == os.path.splitext(path)[0]
    with open(again, "rb") as f:
        new, was = f.read()[hdr:], right[hdr:]
    ids, at = (0, 0) if kind == "page" else (8 * (deep % P), L3._align(8 * (deep % P), 64))      # (a state: its last tokens, then its rows and numbers; whatever the buffer held lies in between and behind them)
    end = st.geo.page_payload if kind == "page" else st.geo.state_body(deep % P)
    assert new[:ids] == was[:ids] and new[at:end] == was[at:end] and end > at
    assert st.bytes_used() == _size(root) and _start_reads(monkeypatch, root, said + MORE).d == deep


def _start_reads(monkeypatch, root, talk):
    """The next start on this folder reads the conversation back."""
    s = _Server(monkeypatch, root)
    _req, _lk, rj = s.arrive_and_restore("n-arrive", talk)
    assert rj.ok, rj.why
    _check_rows(s, s.req("n", talk), talk, rj.d)
    assert s.l3.store.bytes_used() == _size(root) and s.l3.store.census["locked"] == 1
    return rj


@pytest.mark.parametrize("what, status", [("a page", 1), ("a page", 3), ("a page", 4), ("a state", 1), ("a state", 3), ("a state", 4)])
def test_a_read_that_fails_takes_no_file_away(monkeypatch, root, caplog, what, status):
    """No such file, bytes that did not come, an error of the disk: the file was never seen, and the next read may well succeed."""
    _s1, prompt, out, states = _session(monkeypatch, root)
    talk, files, s2 = list(prompt) + list(out) + MORE, _files(root), _Server(monkeypatch, root)
    with monkeypatch.context() as m:
        if what == "a page":
            m.setattr(s2.l3.nat, "restore_pages", lambda paths, *a, **k: (3, [0, 0, 0, status] + [7] * (len(paths) - 4)))
        else:
            m.setattr(s2.l3.nat, "read_files", lambda paths, *a, **k: ([status] * len(paths), [0] * len(paths)))
        _req, _lk, rj = s2.arrive_and_restore("b-arrive", talk)
    assert not rj.ok and "status" in rj.why
    assert _files(root) == files and not _lines(caplog)
    _req, _lk, rj = s2.arrive_and_restore("c-arrive", talk)
    assert rj.ok and rj.d == max(states)
    _check_rows(s2, s2.req("c", talk), talk, rj.d)


@pytest.mark.parametrize("what, status, why", [("a page", 6, "crc32c mismatch"), ("a page", 5, "does not match its key"), ("a page", 2, "status [2]"), ("a state", 0, "crc32c mismatch"), ("a state", 2, "status 2")])
def test_what_was_wrong_once_and_is_right_when_it_is_read_again_is_no_damaged_file(monkeypatch, root, caplog, what, status, why):
    _s1, prompt, out, states = _session(monkeypatch, root)
    talk, files, s2 = list(prompt) + list(out) + MORE, _files(root), _Server(monkeypatch, root)
    real = s2.l3.nat.read_files

    def on_the_way(paths, bufs, lens, *a, **k):
        real(paths, bufs, lens, *a, **k)
        ctypes.c_uint8.from_address(int(bufs[0]) + L3.STATE_HDR + 5).value ^= 0x40
        return [status], [0]

    with monkeypatch.context() as m:
        if what == "a page":
            m.setattr(s2.l3.nat, "restore_pages", lambda paths, *a, **k: (3, [0, 0, 0, status] + [7] * (len(paths) - 4)))
        else:
            m.setattr(s2.l3.nat, "read_files", on_the_way)
        _req, _lk, rj = s2.arrive_and_restore("b-arrive", talk)
    assert not rj.ok and why in rj.why and _files(root) == files
    assert len(_lines(caplog)) == 1 and _lines(caplog)[0].endswith("-- right when it was read again: it stays")
    assert s2.arrive_and_restore("c-arrive", talk)[2].d == max(states)


def test_who_has_planned_to_read_it_as_well_computes_too_and_nobody_else_does(monkeypatch, root, caplog):
    """Three reads are planned, two of them want the damaged page. The first finds it, the second finds nothing there; the third is another conversation's and comes back."""
    s1, prompt, out, states = _session(monkeypatch, root)
    _turn(s1, "o", OTHER, [9002], ((64, 64), (200, 192)))
    assert s1.drain_persist() >= 1
    said, s2 = list(prompt) + list(out), _Server(monkeypatch, root)
    st = s2.l3.store
    path = _path(st, "page", said, 0)
    _flip(path, L3.PAGE_HDR + 5)
    free = s2.allocator.available_size()
    jobs = [_plan(s2, "a", said + MORE), _plan(s2, "b", said[:140] + MORE), _plan(s2, "c", OTHER + [9002] + MORE)]
    assert jobs[0].d == max(states) and jobs[1].d < 140 and jobs[1].hexes[3] == jobs[0].hexes[3] != jobs[2].hexes[3]
    first, second, third = [_read(s2, rj) for rj in jobs]
    assert "page crc32c mismatch" in first.why and "page read status [1]" in second.why and not first.ok and not second.ok
    assert third.ok, third.why
    _check_rows(s2, s2.req("d", OTHER + [9002] + MORE), OTHER + [9002] + MORE, third.d)
    assert len(_lines(caplog)) == 1 and st.bytes_used() == _size(root) and s2.allocator.available_size() == free - third.d
    _counters_sane(s2.cache)
    # both had read it before one of them put it aside
    s2.l3._put_aside(path, st.geo.page_file, lambda at: False)
    assert _lines(caplog)[1].endswith("-- it was gone already") and st.bytes_used() == _size(root)


def test_little_is_kept_of_them(monkeypatch, root, caplog):
    s1, prompt, out, _states = _session(monkeypatch, root)
    st, said = s1.l3.store, list(prompt) + list(out)
    paths = [st.page_path(h) for h in L3.page_hexes(array("q", said), 5, P, None)]
    size, first = st.geo.page_file, _files(root)

    def away(k):
        s1.l3._put_aside(paths[k], size, lambda at: False)
        left = _files(root)
        assert not os.path.exists(paths[k]) and st.bytes_used() == _size(root)
        return f"locked/{os.path.basename(paths[k])}" in left, _lines(caplog)[-1].rsplit(" -- ", 1)[1]

    kept, gone = (True, "put aside in locked/, where nobody reads it"), (False, "off the disk")
    st.budget = 200 * size                                       # a hundredth: two of them
    assert [away(0), away(1), away(2)] == [kept, kept, gone]
    st.budget = 1000 * size
    monkeypatch.setattr(L3, "DAMAGED_KEEP", 3 * size - 1)
    assert away(3) == gone
    monkeypatch.setattr(L3, "DAMAGED_KEEP", 3 * size)
    assert away(4) == kept
    assert len(_files(root)) == len(first) - 2


@pytest.mark.parametrize("what", ["a page", "a state"])
def test_a_file_the_disk_does_not_let_go_of_ends_nothing_but_the_read(monkeypatch, root, caplog, what):
    _s1, prompt, out, states = _session(monkeypatch, root)
    said, s2 = list(prompt) + list(out), _Server(monkeypatch, root)
    kind, hurt, why = HURT[what]
    path = _path(s2.l3.store, kind, said, max(states))
    hurt(path)
    with monkeypatch.context() as m:
        m.setattr(L3.os, "rename", lambda *a: (_ for _ in ()).throw(PermissionError(13, "read-only")))
        _req, _lk, rj = s2.arrive_and_restore("b-arrive", said + MORE)
    assert not rj.ok and why in rj.why and os.path.exists(path)
    assert len(_lines(caplog)) == 1 and "-- it stays (PermissionError" in _lines(caplog)[0]
    _turn(s2, "b", prompt, out, TRACKS)                          # the server goes on
    assert s2.drain_persist() >= 1


def test_a_file_gets_its_name_when_its_last_byte_is_written(root, tmp_path):
    """What the length can be judged by: a file under its own name that is too short is none somebody is writing at this moment. A reader looks all the time while a big one is written again and again."""
    from flliper.srt.mem_cache.storage.file import l3d_native as nat

    size, path = 8 << 20, str(tmp_path / "big.s3")
    raw = np.zeros(size + 4096, dtype=np.uint8)
    at = (int(raw.ctypes.data) + 4095) // 4096 * 4096
    seen, stop = set(), threading.Event()

    def look():
        while not stop.is_set():
            try:
                seen.add(os.path.getsize(path))
            except FileNotFoundError:
                seen.add(None)

    t = threading.Thread(target=look)
    t.start()
    try:
        for odd in (0, 1) * 6:                                   # (an even length goes past the page cache, an odd one through it)
            assert nat.write_files([path], [path + ".part"], [at], [size - odd])[0] == [0]
            assert os.path.getsize(path) == size - odd
            os.unlink(path)
    finally:
        stop.set()
        t.join(20)
    assert seen <= {None, size, size - 1} and None in seen


def test_a_file_that_ends_before_its_header_is_not_looked_into(monkeypatch, root):
    """There are no bytes to look at: neither the last state's, which still lie in the buffer, nor whatever follows in memory."""
    s1, prompt, out, states = _session(monkeypatch, root)
    path = _path(s1.l3.store, "state", list(prompt) + list(out), max(states))
    os.truncate(path, 100)
    s2, looked, real = _Server(monkeypatch, root), [], ctypes.string_at
    monkeypatch.setattr(ctypes, "string_at", lambda at, size=-1: looked.append(size) or real(at, size))
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", list(prompt) + list(out) + MORE)
    assert not rj.ok and "state header does not match the lookup" in rj.why and not looked and not os.path.exists(path)
