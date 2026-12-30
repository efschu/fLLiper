# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: what the build before wrote to the disk is read as well, and that build never takes this one's files for its own.

Both are right, so nothing is computed again after a change of builds. But this state has parts that have not run on a card: whoever goes back has to find his own files and none of ours. So this build writes under
endings of its own, reads both, and writes nothing again that is there under either.

Real here: the tree, the store, its files, its native index and its reads and writes (test_formhp_l3d_1221's server); several starts on one folder. The build before is this one with the endings it had."""
from __future__ import annotations

import os

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_l3d_1221 import _check_rows, _no_tier_left_behind, _Server, _session, _turn  # noqa: F401 -- with its fixture (autouse)
from test_formhp_l3d_old_files_1225 import _files

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
MORE, NEW, KEPT = [7001 + i for i in range(40)], (L3.PAGE_EXT, L3.STATE_EXT), (L3.KEPT_PAGE_EXT, L3.KEPT_STATE_EXT)


@pytest.fixture
def before(monkeypatch):
    """The build before, for as long as the block runs: it writes and reads the KEPT endings, and knows no others but the ones it does not read any more."""
    import contextlib

    @contextlib.contextmanager
    def as_it_was():
        with monkeypatch.context() as m:
            m.setattr(L3, "PAGE_EXT", KEPT[0])
            m.setattr(L3, "STATE_EXT", KEPT[1])
            m.setattr(L3, "KEPT_PAGE_EXT", ".nobodys")
            m.setattr(L3, "KEPT_STATE_EXT", ".nobodys")
            yield m
    return as_it_was


def _ends(root, exts):
    return {k: v for k, v in _files(root).items() if k.endswith(exts)}


def _comes_back(monkeypatch, root, talk, at):
    s = _Server(monkeypatch, root)
    _req, lk, rj = s.arrive_and_restore("b", talk)
    assert lk is not None and lk.answer is not None and rj.ok, rj and rj.why
    assert rj.d == at
    _check_rows(s, s.req("c", talk), talk, rj.d)
    return s


@pytest.fixture
def theirs(monkeypatch, tmp_path, before):
    """One turn of a conversation by the build before. -> (folder, its files, what was said, the deepest state)"""
    (tmp_path / "l3").mkdir()
    root = tmp_path / "l3" / "nc-direct"
    with before() as m:
        _s, prompt, out, states = _session(m, root)
    got = _files(root)
    assert got and all(k.endswith(KEPT) for k in got) and L3.PAGE_EXT not in KEPT and L3.STATE_EXT not in KEPT
    return root, got, list(prompt) + list(out), max(states)


def test_a_conversation_of_the_build_before_comes_back(monkeypatch, theirs):
    root, files, said, deepest = theirs
    s = _comes_back(monkeypatch, root, said + MORE, deepest)
    c, pages = s.l3.store.census, _ends(root, KEPT[0])
    assert (c["pages"], c["kept_pages"]) == (len(pages),) * 2 and c["states"] == c["kept_states"] == len(files) - len(pages) and not c["old_bytes"] and s.verdict == "match"
    assert s.l3.store.bytes_used() == sum(map(len, files.values())) and _files(root) == files


def test_its_next_turn_is_written_under_this_builds_endings_and_nothing_twice(monkeypatch, theirs, before):
    root, files, said, _deepest = theirs
    s, talk = _Server(monkeypatch, root), said + MORE
    _turn(s, "a", talk, [9101, 9102, 9103], ((64, 64), (130, 128), (len(talk), len(talk) // 64 * 64)))
    deep = max(d for d, _sid in s.path_states())
    assert s.drain_persist() >= 1
    now = _files(root)
    mine = {k: v for k, v in now.items() if k not in files}
    assert {k: v for k, v in now.items() if k in files} == files and mine and all(k.endswith(NEW) for k in mine)
    assert not {os.path.splitext(k)[0] for k in mine} & {os.path.splitext(k)[0] for k in files}      # a page or a state that is there under the old ending is not written again
    s = _comes_back(monkeypatch, root, talk + [9101, 9102, 9103, 5], deep)                            # pages of both builds behind one another, the state on top is this one's
    assert s.l3.store.census["kept_pages"] == len(_ends(root, KEPT[0])) < s.l3.store.census["pages"] == len(_ends(root, (KEPT[0], NEW[0])))
    with before() as m:                                                                               # back to the build before
        s = _comes_back(m, root, talk, _deepest)
        assert s.l3.store.census["pages"] == len(_ends(root, KEPT[0])) and s.l3.store.census["states"] == len(_ends(root, KEPT[1]))
        assert all(not p.endswith(NEW) for p in s.l3.store.evict_plan()[0])
    assert _files(root) == now


def test_both_builds_wrote_the_same_page(monkeypatch, theirs, before):
    """There and back and there again: a page and a state lie under both endings. This build reads its own, the other's twin counts and goes first."""
    root, files, said, deepest = theirs
    twins = [k for k in sorted(files) if k.endswith(KEPT[0])][:2] + [k for k in sorted(files) if k.endswith(KEPT[1])][:1]
    for k in twins:
        stem, ext = os.path.splitext(k)
        (root / (stem + NEW[KEPT.index(ext)])).write_bytes(files[k])
        (root / k).write_bytes(bytes(len(files[k])))                                                 # (read, it would be found out)
    s = _comes_back(monkeypatch, root, said + MORE, deepest)
    st = s.l3.store
    assert st.census["kept_pages"] == len(_ends(root, KEPT[0])) - 2 and st.census["pages"] == len(_ends(root, KEPT[0])) and st.census["old_states"] == 3
    assert st.bytes_used() == sum(map(len, _files(root).values())) and not {k for k in st.kept_pages if st.page_path_k(k) in {str(root / t) for t in twins}}
    st.budget = st.bytes_used() - 1
    monkeypatch.setattr(st, "min_free", 0)
    paths, _n, _b = st.evict_plan()
    assert set(paths[:3]) == {str(root / k) for k in twins}


def test_what_goes_is_named_as_it_lies_there(monkeypatch, theirs):
    """Eviction to the last byte: every file of both builds is named once, by its own ending, and forgotten."""
    root, files, said, _deepest = theirs
    s, talk = _Server(monkeypatch, root), said + MORE
    _turn(s, "a", talk, [9101], ((64, 64), (len(talk), len(talk) // 64 * 64)))
    s.drain_persist()
    st, gone = s.l3.store, []
    st.min_free = 0
    while st.bytes_used() > 0:
        st.budget = max(0, st.bytes_used() - 1)
        paths, n, _b = st.evict_plan()
        assert n == len(paths) >= 1
        gone += paths
    assert sorted(gone) == sorted(str(root / k) for k in _files(root)) and not st.kept_pages and not st.kept_states and not st.states and st.idx.count() == 0
    k = L3.key64(os.path.basename(gone[0]).split(".")[0]) if gone[0].endswith((KEPT[0], NEW[0])) else 7
    assert st.page_path_k(k).endswith(NEW[0])                                                         # written again it is this build's


def test_a_kept_state_that_gives_way_to_a_new_one_is_not_looked_for_under_the_old_ending(monkeypatch, theirs):
    root, _files_, _said, _deepest = theirs
    st = _Server(monkeypatch, root).l3.store
    fh, tail, sk = next(iter(st.kept_states))
    assert st.state_path(fh, tail, sk).endswith(KEPT[1])
    st.note_state(fh, tail, "f" * 16, 4096)                                                          # (another one at the same place: both are there)
    assert (fh, tail, sk) in st.kept_states and st.state_path(fh, tail, "f" * 16).endswith(NEW[1]) and set(st.states[fh]) >= {(tail, sk), (tail, "f" * 16)}
    st.note_state(fh, tail, sk, 4096)
    assert (fh, tail, sk) not in st.kept_states and st.state_path(fh, tail, sk).endswith(NEW[1])


def test_the_endings_are_six_different_ones():
    if nat.lib() is None:
        pytest.skip(f"native helper unavailable ({nat.failure()})")
    assert len({*NEW, *KEPT, L3.OLD_PAGE_EXT, L3.OLD_STATE_EXT}) == 6
