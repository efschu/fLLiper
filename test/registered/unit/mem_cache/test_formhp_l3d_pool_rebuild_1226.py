# SPDX-License-Identifier: Apache-2.0
"""FORMHP-POOL-REBUILD beside the store of a model without the hierarchical cache (FORMHP-L3D): what this server wrote there since page lists and state slots were last right goes, or, where they had not been right once in
this start, is locked: it lies in ``locked/``, where nobody looks for a page or a state. Files of other starts, and those that were there when this one came to write them, stay as they are.

The rule is formhp_pool_rebuild's, the same as for the other store (test_formhp_pool_rebuild_disk_1225). Here: the real tree, the real files, two and three starts over one folder (the harness of test_formhp_l3d_1221).
CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import os
import re
import types

import pytest

from flliper.srt import formhp_l3d as L3  # noqa: E402
from flliper.srt import formhp_pool_rebuild as RB

from test_formhp_l3d_1221 import P, _check_rows, _counters_sane, _no_tier_left_behind, _Server, _session, _turn  # noqa: F401 -- the fixture is autouse here too

MORE = [7001 + i for i in range(90)]
ANSWER = [9101, 9102, 9103, 9104]
OTHER = [3000 + (i * 29) % 613 for i in range(200)]
BOTH = ("pages", "states")
KINDS = pytest.mark.parametrize("counted", [BOTH, (), ("pages",), ("states",)], ids=["both counted", "nothing counted", "the pages alone", "the states alone"])


@pytest.fixture(autouse=True)
def _fresh_rebuild(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_POOL_REBUILD", "1")
    RB.reset_for_tests()
    yield
    RB.reset_for_tests()


@pytest.fixture
def root(tmp_path):
    (tmp_path / "l3").mkdir()
    return tmp_path / "l3" / "nc-direct"


def _files(root, sub=""):
    """{path below the folder: (inode, bytes)} of pages and states"""
    return {str(p.relative_to(root)): (p.stat().st_ino, p.read_bytes()) for p in sorted((root / sub).rglob("*")) if p.is_file() and p.parent != root}


def _size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and p.parent != root)


def _start(monkeypatch, root):
    RB.reset_for_tests()                                                                 # (another process)
    return _Server(monkeypatch, root)


def _sched(s):
    return types.SimpleNamespace(tree_cache=s.cache, req_to_token_pool=s.pool, token_to_kv_pool_allocator=s.allocator, waiting_queue=[], running_batch=None, last_batch=None, chunked_req=None,
                                 is_fully_idle=lambda: True, idle_blockers=lambda: [])


def _count(what=BOTH):
    for x in what:
        RB.note_clean(x)


def _noted(s):
    return [n for _t, n in RB._NEW[id(s.l3.store)][1]]


def _talk(monkeypatch, root, counted):
    """The first start writes a conversation. The second one goes on with it and has one of its own, behind a count of its lists (``counted``). -> (the second server, the first one's files, its own, the first conversation as it stands now, how deep the first one's
    part of it reaches)"""
    _s1, prompt, out, _states = _session(monkeypatch, root)
    first = _files(root)
    s2 = _start(monkeypatch, root)
    talk = list(prompt) + list(out) + MORE
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", talk)
    assert rj is not None and rj.ok
    _count(counted)
    s2.finish(s2.req("b", talk), talk, ANSWER, (len(talk) + len(ANSWER)) // P * P)
    s2.write_states()
    _turn(s2, "c", OTHER, [9002], ((64, 64), (200, 192)))
    assert s2.drain_persist() >= 2
    mine = {k: v for k, v in _files(root).items() if k not in first}
    assert len(mine) > 12 and sorted(_noted(s2)) == sorted(os.path.basename(k) for k in mine) and {k: v for k, v in _files(root).items() if k in first} == first
    return s2, first, mine, talk + ANSWER, rj.d


@KINDS
def test_a_finding_takes_back_what_this_start_wrote_and_nothing_else(monkeypatch, root, caplog, counted):
    s2, first, mine, talk, deep = _talk(monkeypatch, root, counted)
    st, drop = s2.l3.store, counted == BOTH
    assert RB.lost("a page twice")
    with caplog.at_level("INFO"):
        assert RB.tick(_sched(s2)) is True and not RB.closed()
    left = _files(root)
    assert {k: left.pop(k) for k in first} == first                                      # the first start's are as they were, byte for byte
    assert left == ({} if drop else {f"locked/{os.path.basename(k)}": v for k, v in mine.items()})
    assert st.bytes_used() == _size(root) and not st.in_flight() and not _noted(s2)
    how = "off the disk \\(the lists were last counted and right at \\S+Z\\)" if drop else "LOCKED on the disk: no server reads them any more, nothing was deleted \\(the lists had not been counted and right once in this start\\)"
    assert re.findall(rf"; (\d+) file\(s\) this server wrote from \S+Z to \S+Z {how}", caplog.text) == [str(len(mine))] and RB.status()["files"] == len(mine)
    # what comes next in this server: the first start's part is read, its own is computed again and stored again
    _req, _lk, rj = s2.arrive_and_restore("d-arrive", talk + MORE)
    assert rj.ok and rj.d == deep
    _check_rows(s2, s2.req("d", talk + MORE), talk + MORE, deep)
    assert s2.arrive_and_restore("e-arrive", OTHER + MORE)[2] is None                     # nothing of its own conversation is found
    _turn(s2, "e", OTHER, [9002], ((64, 64), (200, 192)))
    assert s2.drain_persist() >= 1
    anew = {k for k in _files(root) if k not in first and not k.startswith("locked/")}
    assert anew and anew < set(mine)
    # the next start: it reads what stands at its place, counts the locked ones and takes them first when it needs room
    s3 = _start(monkeypatch, root)
    st3 = s3.l3.store
    assert s3.verdict == "match" and st3.census["locked"] == (0 if drop else len(mine)) and st3.bytes_used() == _size(root) and st3.census["old_states"] == 0 and st3.census["old_bytes"] == 0
    _req, _lk, rj = s3.arrive_and_restore("f-arrive", OTHER + [9002] + MORE)
    assert rj.ok
    _check_rows(s3, s3.req("f", OTHER + [9002] + MORE), OTHER + [9002] + MORE, rj.d)
    if not drop:
        names, locked = {k for k in _files(root) if not k.startswith("locked/")}, len(mine)
        while locked:
            st3.budget = st3.bytes_used() - 1
            s3.l3._evict()
            now = {k for k in _files(root) if k.startswith("locked/")}
            assert len(now) < locked and ({k for k in _files(root) if not k.startswith("locked/")} == names or not now)
            locked = len(now)


def test_what_stood_there_at_the_last_count_stays(monkeypatch, root, caplog):
    """The lists were right behind the last write: nothing on the disk is in question, and the line says so."""
    s2, _first, _mine, _text, _deep = _talk(monkeypatch, root, ())
    _count()
    before = _files(root)
    RB.lost("a page twice")
    with caplog.at_level("INFO"):
        assert RB.tick(_sched(s2)) is True
    assert _files(root) == before and "; no file on the disk that this server wrote since (the lists were last counted and right at " in caplog.text
    _req, _lk, rj = s2.arrive_and_restore("d-arrive", OTHER + [9002] + MORE)
    assert rj.ok
    _check_rows(s2, s2.req("d", OTHER + [9002] + MORE), OTHER + [9002] + MORE, rj.d)


def test_a_store_nobody_wrote_to_is_known_all_the_same(monkeypatch, root):
    _start(monkeypatch, root)
    RB.lost("a page twice")
    assert "no file on the disk that this server wrote since" in RB._said_files()


def test_a_file_that_was_there_already_is_not_ours(monkeypatch, root):
    """Another process on the same folder was faster: this one computed the same pages, met them there and wrote nothing."""
    slow = _start(monkeypatch, root)
    _session(monkeypatch, root)                                                          # (another server: both have opened the empty folder)
    before = _files(root)
    RB.reset_for_tests()
    L3._L3D = slow.l3
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    _turn(slow, "a", prompt, [9001, 9002, 9003, 9004, 9005, 9006], ((64, 64), (130, 128), (200, 192)))
    assert slow.drain_persist() >= 1
    assert _files(root) == before and id(slow.l3.store) not in RB._NEW and slow.l3.stats["pages_written"] == 0
    RB.lost("a page twice")
    assert RB.tick(_sched(slow)) is True and _files(root) == before and RB.status()["files"] == 0


@pytest.mark.parametrize("counted", [BOTH, ()], ids=["counted", "not counted yet"])
@pytest.mark.parametrize("at", ["a state", "a batch of pages"])
@pytest.mark.parametrize("in_time", [True, False], ids=["in time", "later than the door waits"])
def test_a_write_under_way_is_judged_when_it_ends(monkeypatch, root, caplog, at, counted, in_time):
    """Its bytes were taken from the card before the lists were made anew: what the writer brings afterwards is read by nobody. (A state gets its name behind the pages in front of it: until then it is under way, and one
    that never gets there is given up.)"""
    s = _start(monkeypatch, root)
    _count(counted)
    _turn(s, "a", OTHER, [9002], ((64, 64), (200, 192)))
    real, seen, pages = s.l3.nat.write_files, [], []

    def write(finals, parts, bufs, lens, **how):
        ext = os.path.splitext(finals[0].removesuffix(".part"))[1]
        if not seen and ext == (L3.STATE_EXT if at == "a state" else L3.PAGE_EXT):
            seen.extend(s.l3.store.in_flight())
            pages.extend(os.path.basename(f) for f in finals if f.endswith(L3.PAGE_EXT))
            assert {os.path.basename(f).removesuffix(".part") for f in finals} <= set(seen) and {n for n in seen if n.endswith(L3.PAGE_EXT)} == set(pages)
            RB.lost("a page twice")
            assert RB.tick(_sched(s), now=100.0) is False and RB.closed() and set(RB._LATE) == set(seen)      # it is waited for ...
            assert in_time or RB.tick(_sched(s), now=100.0 + RB.HELD_S) is True and not RB.closed() and set(RB._LATE) == set(seen)      # ... for a while
        return real(finals, parts, bufs, lens, **how)

    monkeypatch.setattr(s.l3.nat, "write_files", write)
    s.l3._run_persist(s.l3.persist_q.popleft())
    monkeypatch.setattr(s.l3.nat, "write_files", real)
    assert seen and not RB._LATE and not s.l3.store.in_flight() and not _noted(s)
    assert at == "a batch of pages" or s.l3.stats["persist_void"] == 1                   # (its pages come behind its states: they were not taken any more)
    assert RB.closed() is in_time and (not in_time or RB.tick(_sched(s), now=100.1) is True and not RB.closed())
    left = _files(root)
    assert {os.path.basename(k) for k in left} == (set() if counted else set(pages)) and all(k.startswith("locked/") for k in left)
    assert caplog.text.count("1 more file " + ("off the disk" if counted else "LOCKED")) == len(pages) and bool(pages) == (at == "a batch of pages")
    assert s.l3.store.bytes_used() == _size(root) and s.l3.store.idx.count() == 0 and not s.l3.store.states
    s.l3.service(s.sched)
    _counters_sane(s.cache)
    _turn(s, "b", OTHER, [9002], ((64, 64), (200, 192)))                                 # the same names again, computed with right lists
    assert s.drain_persist() >= 1 and set(seen) <= {os.path.basename(k) for k in _files(root) if not k.startswith("locked/")} and set(seen) <= set(_noted(s))


def test_a_job_that_fails_leaves_no_name_behind(monkeypatch, root):
    s = _start(monkeypatch, root)
    _turn(s, "a", OTHER, [9002], ((64, 64), (200, 192)))
    monkeypatch.setattr(s.l3, "_gather_pages", lambda *a: (_ for _ in ()).throw(RuntimeError("a row that is not there")))
    s.drain_persist()
    assert s.l3.stats["persist_failed"] >= 1 and not s.l3.store.in_flight() and all(n.endswith(L3.STATE_EXT) for n in _noted(s))


def test_while_the_lists_are_lost_nothing_is_written_and_nothing_is_read(monkeypatch, root):
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s = _start(monkeypatch, root)
    _turn(s, "a", OTHER, [9002], ((64, 64), (200, 192)))
    before, free = _files(root), s.allocator.available_size()
    RB.lost("a page twice")
    assert s.drain_persist() >= 1 and s.l3.stats["persist_void"] >= 1 and _files(root) == before and not _noted(s)      # the locks of the queued turns went back
    req, lk, rj = s.arrive_and_restore("b-arrive", list(prompt) + list(out) + MORE)
    assert lk is not None and rj is None and not s.l3.holds(req) and s.allocator.available_size() == free


@pytest.mark.parametrize("lets_go_of", [0, 2])
def test_a_disk_that_does_not_let_go_is_asked_again(monkeypatch, root, lets_go_of):
    s2, first, _mine, _text, _deep = _talk(monkeypatch, root, BOTH)
    st, names, real, got = s2.l3.store, _noted(s2), os.unlink, []

    def refuse(path, *a, **k):
        if len(got) >= lets_go_of:
            raise PermissionError(13, "read-only", path)
        got.append(path)
        real(path, *a, **k)

    monkeypatch.setattr(os, "unlink", refuse)
    if lets_go_of:
        assert st.drop_named(names) == (names[:2], names[2:])
        names = names[2:]
    with pytest.raises(PermissionError):
        st.drop_named(names)
    monkeypatch.setattr(os, "unlink", real)
    assert st.drop_named(names) == (names, []) and st.drop_named(names) == ([], []) and _files(root) == first and st.bytes_used() == _size(root)


def test_a_page_locked_twice_leaves_both_files(monkeypatch, root):
    s = _start(monkeypatch, root)
    for k in range(3):
        _turn(s, f"t{k}", OTHER, [9002], ((64, 64), (200, 192)))
        assert s.drain_persist() >= 1
        names = _noted(s)
        RB._CLEAN.update(pages=None, states=None)
        RB.lost("a page twice")
        assert RB.tick(_sched(s)) is True and not RB.closed()
    left = {os.path.basename(k) for k in _files(root)}
    assert names and left == {n + x for n in names for x in ("", ".1", ".2")} and s.l3.store.bytes_used() == _size(root)
    assert _start(monkeypatch, root).l3.store.census["locked"] == 3 * len(names)
