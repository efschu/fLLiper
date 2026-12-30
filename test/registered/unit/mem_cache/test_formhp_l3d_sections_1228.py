# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: what leaves the disk leaves it from anchor to anchor, the last section of a conversation first, and what is left can be gone on from: also where conversations share the beginning of a section, where a
state goes alone, and where the server is ended in the middle of a write, a renewal or an eviction.

The tree, the jobs of the write thread and the read are the real ones (the stand-ins of test_formhp_l3d_1221); the clock is the test's. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import gc
import os
import random
import time
from array import array

import pytest
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.mem_cache import l3_final_drain as FD
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from test_formhp_l3d_1221 import P, _check_rows, _no_tier_left_behind, _Server, _turn  # noqa: F401 -- (the fixture)

HOUR, DAY = 3600, 86400


class Clock:
    """The time as :mod:`formhp_l3d` sees it."""

    def __init__(self, monkeypatch, now=1_800_000_000):
        self.now = now
        monkeypatch.setattr(L3, "time", self)

    def time(self):
        return self.now

    def time_ns(self):
        return int(self.now * 10**9)

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch):
    yield Clock(monkeypatch)
    RB.reset_for_tests()
    gc.collect()                                              # (the buffers of every server the test has started)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "l3").mkdir()
    return tmp_path / "l3" / "nc-direct"


def tokens_of(seed, n):
    return [1000 + (i * 37 + seed * 101) % 911 for i in range(n)]


def talk(server, rid, tokens, chunks=(64, 128, 192)):
    """A turn whose passes end at ``chunks``: a state there, and one at the end of the answer."""
    _turn(server, rid, tokens, [9001, 9002, 9003], tuple((c, c) for c in chunks if c < len(tokens)) + ((len(tokens), len(tokens) // P * P),))
    server.drain_persist()
    return list(tokens) + [9001, 9002, 9003]


def on_disk(root):
    """({page's 16 hex: its file}, {(floor, rest, key): its file})"""
    pages = {e.name.split(".")[0]: e for e in (root / "kv").rglob("*" + L3.PAGE_EXT)}
    states = {}
    for e in (root / "st").glob("*" + L3.STATE_EXT):
        fh, tail, sk = e.name[: -len(L3.STATE_EXT)].split("_")
        states[fh, int(tail), sk] = e
    return pages, states


def path_of(tokens):
    """(the path's pages, {depth: the name a state there has})"""
    hexes = L3.page_hexes(array("q", tokens), len(tokens) // P, P, None)
    floors = [L3.root_hex(None), *hexes]
    return hexes, {d: (floors[d // P], d % P, L3.state_key(floors[d // P], array("q", tokens[d // P * P: d]))[:16]) for d in range(1, len(tokens) + 1)}


def anchors_on_disk(root, tokens):
    _hexes, names = path_of(tokens)
    states = on_disk(root)[1]
    return [d for d, name in names.items() if name in states]


def nothing_is_broken(root, talks):
    """Whoever finds a state finds every page in front of it. -> the pages no state needs"""
    pages, states = on_disk(root)
    needed, known = set(), set()
    for tokens in talks:
        hexes, names = path_of(tokens)
        for d, name in names.items():
            if name in states:
                known.add(name)
                mine = [h[:16] for h in hexes[: d // P]]
                gone = [i for i, h in enumerate(mine) if h not in pages]
                assert not gone, f"the state at {d} of {len(tokens)} tokens is there, and of its {len(mine)} pages {gone} are not"
                needed.update(mine)
    assert known == set(states), "(a state of nobody the test knows)"
    return set(pages) - needed


def evict_one(server):
    """As little as possible has to go. -> how many files went"""
    st, n = server.l3.store, sum(map(len, on_disk(server.root)))
    st.budget = st.bytes_used() - 1
    server.l3._evict()
    return n - sum(map(len, on_disk(server.root)))


def boot(monkeypatch, root):
    RB.reset_for_tests()                                      # (it keeps the store of every start of this process)
    s = _Server(monkeypatch, root)
    s.root = root
    return s


def comes_back(monkeypatch, root, tokens):
    """A server that has nothing in its memory goes on with the conversation: from its last state on the disk, with every byte of it. -> how deep"""
    s = boot(monkeypatch, root)
    nxt = list(tokens) + [7001 + i for i in range(40)]
    _req, _lk, rj = s.arrive_and_restore("next", nxt)
    if rj is None:
        return 0
    assert rj.ok, rj.why
    r = s.req("goes on", nxt)
    assert len(r.prefix_indices) == rj.d
    _check_rows(s, r, nxt, rj.d)
    return rj.d


# ------------------------------------------------------------------------------------------------------------------------------------------------- one conversation, two
def test_the_files_of_a_section_have_one_time_and_the_deeper_section_the_older_one(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 200))
    hexes, names = path_of(a)
    pages, states = on_disk(root)
    depths = anchors_on_disk(root, a)
    assert depths[:3] == [64, 128, 192] and len(depths) == 4 and len(pages) == depths[-1] // P
    for d in depths:
        st = states[names[d]].stat()
        assert st.st_mtime_ns == L3.when_of(clock.now, d) and st.st_atime_ns == st.st_mtime_ns - 10**9
    for i, h in enumerate(hexes[: depths[-1] // P]):
        assert pages[h[:16]].stat().st_mtime_ns == L3.when_of(clock.now, min(d for d in depths if d >= (i + 1) * P)), i
    assert L3.when_of(clock.now, 64) > L3.when_of(clock.now, 128) > L3.when_of(clock.now - 1, 1)


def test_sections_go_whole_from_the_rear_and_the_older_conversation_first(monkeypatch, clock, root):
    """RED before: the files went one by one by their second, in it the states first and then the pages by their names: the first eviction left holes in the front."""
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 200))
    clock.now += 60
    b = talk(s, "b", tokens_of(2, 230))
    left = [(anchors_on_disk(root, a), anchors_on_disk(root, b))]
    while sum(map(len, left[-1])):
        assert evict_one(s) > 0
        assert not nothing_is_broken(root, [a, b]), "a section's pages have gone with its state"
        left.append((anchors_on_disk(root, a), anchors_on_disk(root, b)))
        if len(left) in (2, 4):
            assert (comes_back(monkeypatch, root, a), comes_back(monkeypatch, root, b)) == tuple(x[-1] if x else 0 for x in left[-1])
            L3._L3D = s.l3
    for (a0, b0), (a1, b1) in zip(left, left[1:]):
        assert a1 == a0[: len(a1)] and b1 == b0[: len(b1)] and (b1 == b0 or not a1), "from the rear, and nothing of the younger one before the older one has gone"
    assert len(left) > 4 and on_disk(root) == ({}, {})


@pytest.mark.parametrize("restart", (False, True))
@pytest.mark.parametrize("first", ("a", "b"))
def test_two_conversations_part_in_the_middle_of_a_section(monkeypatch, clock, root, first, restart):
    """Both need pages 8 and 9, behind the state at 128. Whichever was used longer ago goes, the other one stays whole."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 165)
    a, b = start + tokens_of(3, 35), start + tokens_of(4, 47)
    talks = {}
    for name, t in (("a", a), ("b", b), *((("a", a),) if first == "b" else ())):
        clock.now += 2 * HOUR
        s = boot(monkeypatch, root) if restart else s
        s.arrive_and_restore(f"{name} {clock.now}", t)
        talks[name] = talk(s, f"{name} {clock.now}", t)
    ha, hb = path_of(talks["a"])[0], path_of(talks["b"])[0]
    assert ha[:10] == hb[:10] and ha[10] != hb[10]
    if restart:
        s = boot(monkeypatch, root)
    other = "b" if first == "a" else "a"
    whole = anchors_on_disk(root, talks[other])
    while anchors_on_disk(root, talks[first])[-1] > 128:
        assert evict_one(s) > 0
        assert not nothing_is_broken(root, talks.values())
    assert anchors_on_disk(root, talks[first]) == [64, 128] and anchors_on_disk(root, talks[other]) == whole and whole[-1] > 200
    assert comes_back(monkeypatch, root, talks[other]) == whole[-1] and comes_back(monkeypatch, root, talks[first]) == 128


@pytest.mark.parametrize("restart", (False, True))
def test_the_pages_of_a_state_that_goes_alone_stay_as_long_as_somebody_needs_them(monkeypatch, clock, root, restart):
    """The state at 128 is damaged: the pages in front of it are the later ones' too, and with the last of those they go."""
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 200))
    name = path_of(a)[1][128]
    assert s.l3.store.drop_named([on_disk(root)[1][name].name])[0]
    if restart:
        s = boot(monkeypatch, root)
    assert anchors_on_disk(root, a)[:2] == [64, 192]
    seen = []
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        assert not nothing_is_broken(root, [a]), "and nobody's pages are left behind"
        seen.append(anchors_on_disk(root, a))
    assert seen[-2:] == [[64], []] and not on_disk(root)[0]


def test_the_younger_one_of_two_loses_its_state_and_the_older_one_keeps_the_pages(monkeypatch, clock, root):
    """MUTANT (the pages go to the next state that lies DEEPER): the older conversation's last state lies less deep than the lost one, and its section would go from under it."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 165)
    a = talk(s, "a", start + tokens_of(3, 15), chunks=(64, 128))
    clock.now += 2 * HOUR
    b = talk(s, "b", start + tokens_of(4, 60), chunks=(64, 128))
    lost = [d for d in anchors_on_disk(root, b) if d > 128]
    names, states = path_of(b)[1], on_disk(root)[1]
    assert s.l3.store.drop_named([states[names[d]].name for d in lost])[0]
    clock.now += HOUR
    c = talk(s, "c", tokens_of(9, 100))
    assert max(anchors_on_disk(root, a)) > 160 > max(anchors_on_disk(root, b))
    while max(anchors_on_disk(root, a)) > 128:
        assert evict_one(s) > 0
        nothing_is_broken(root, [a, b, c])
    assert not nothing_is_broken(root, [a, b, c]), "what only the lost state needed has gone by now"
    assert anchors_on_disk(root, c)


def test_two_states_at_the_same_place_are_both_there(monkeypatch, clock, root):
    """As long a rest behind the same page, other tokens in it. RED before: the second one was read, and the first one's file stayed for ever: no lookup found it and no eviction."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 192)
    a = talk(s, "a", start + [501, 502, 503, 504, 505], chunks=(64, 128))
    b = talk(s, "b", start + [601, 602, 603, 604, 605], chunks=(64, 128))
    assert len({k[:2] for k in on_disk(root)[1]}) < len(on_disk(root)[1])
    for again in (False, True):
        s = boot(monkeypatch, root) if again else s
        assert s.l3.store.bytes_used() == sum(e.stat().st_size for part in on_disk(root) for e in part.values())
    assert comes_back(monkeypatch, root, a) == anchors_on_disk(root, a)[-1] > 192 and comes_back(monkeypatch, root, b) == anchors_on_disk(root, b)[-1] > 192
    L3._L3D = s.l3
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        assert not nothing_is_broken(root, [a, b])


@pytest.mark.parametrize("locked", (True, False))
@pytest.mark.parametrize("deeper", (True, False))
def test_a_lost_page_that_one_of_two_writes_again_stays_for_the_other(monkeypatch, clock, root, deeper, locked):
    """Page 8 is damaged and goes; both conversations need it, and no state of both lies behind it. a comes back within the hour and writes it. RED before: with the time of a's own section, and after a restart it went before
    b's states did (``deeper``: a's next state lies deeper than b's)."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 165)
    far, near = start + tokens_of(3, 80), start + tokens_of(4, 20)
    a = talk(s, "a", far if deeper else near, chunks=(64, 128))
    clock.now += 300
    b = talk(s, "b", near if deeper else far, chunks=(64, 128))
    page = path_of(a)[0][8][:16]
    assert page == path_of(b)[0][8][:16] and s.l3.store.drop_named([on_disk(root)[0][page].name], lock=locked, voids=False)[0]
    clock.now += 300
    s = boot(monkeypatch, root)
    a = talk(s, "a again", a + [7001], chunks=(64, 128))
    assert page in on_disk(root)[0] and not nothing_is_broken(root, [a, b])
    s = boot(monkeypatch, root)
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        assert nothing_is_broken(root, [a, b]) <= {page}, "(it may outlive its section, up to the next older state's)"
    assert not on_disk(root)[0]


def test_a_new_conversation_that_writes_a_lost_page_does_not_know_who_needs_it(monkeypatch, clock, root):
    """Nothing behind the page is on its own path: what was put aside says that it was lost, also to the next server."""
    s = boot(monkeypatch, root)
    start = tokens_of(1, 150)
    b = talk(s, "b", start + tokens_of(3, 90), chunks=(64, 128))
    page = path_of(b)[0][8][:16]
    clock.now += HOUR // 2
    assert s.l3.store.put_aside(on_disk(root)[0][page].name, 4096).startswith("put aside")
    s = boot(monkeypatch, root)
    assert L3.key64(path_of(b)[0][8]) in s.l3.store.lost
    c = talk(s, "c", start + tokens_of(4, 60), chunks=(64, 128))
    assert L3.key64(path_of(b)[0][8]) not in s.l3.store.lost and on_disk(root)[0][page].stat().st_mtime_ns == L3.when_of(clock.now, 9 * P)
    s = boot(monkeypatch, root)
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        assert nothing_is_broken(root, [b, c]) <= {page}
    assert not on_disk(root)[0]


def test_reading_leaves_the_sign_that_a_time_is_ours(monkeypatch, clock, root):
    """The access time lies a second before the other one: just then a disk with relatime, which is what Linux does, notes the next read. RED before: every page and the state that were read had lost it, and at the next start
    they went by their age, the states of the conversation before its first page."""
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 400), chunks=(64, 128, 192, 256, 320))
    clock.now += 600
    assert comes_back(monkeypatch, root, a) > 400
    with open(next(iter(on_disk(root)[0].values())), "rb", opener=L3._quietly) as f:         # (how a damaged file is looked at once more)
        f.read()
    assert all(e.stat().st_atime_ns == e.stat().st_mtime_ns - 10**9 for part in on_disk(root) for e in part.values())


# ------------------------------------------------------------------------------------------------------------------------------------------------- the times
def test_the_times_on_the_disk_are_renewed_once_an_hour_and_the_order_outlives_the_server(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    said = []
    was = nat.touch
    monkeypatch.setattr(nat, "touch", lambda paths, whens: said.append(len(paths)) or was(paths, whens))
    a = talk(s, "a", tokens_of(1, 200))
    clock.now += 10
    b = talk(s, "b", tokens_of(2, 200))
    del said[:]
    for _ in range(3):                                        # answers out of the card's memory: the disk is not read, the conversation is used all the same
        clock.now += HOUR // 4
        a = talk(s, "a", a + [7001 + clock.now % 97], chunks=())
    assert not sum(said), "within the hour no file is touched"
    clock.now += HOUR // 2
    a = talk(s, "a", a + [7001], chunks=())
    assert sum(said) >= 200 // P
    s = boot(monkeypatch, root)                               # and what the next server reads is that a was used last
    evict_one(s)
    assert anchors_on_disk(root, a)[-1] > 200 > anchors_on_disk(root, b)[-1]
    assert not nothing_is_broken(root, [a, b])


def test_at_the_end_of_the_server_the_conversation_used_last_is_written_first(monkeypatch, clock, root):
    """Its seconds may be over before everything is written: then the oldest is what is missing, and the times of files that are there come last of all. RED before: the oldest went first, and the times in front of it."""
    s = boot(monkeypatch, root)
    there = [talk(s, f"there{n}", tokens_of(10 + n, 200)) for n in range(2)]
    for t in there:
        clock.now += 2 * HOUR
        hexes = path_of(t)[0]
        used = s.l3.store.anchors(hexes, array("q", t), None, len(t))
        s.l3.touch_q.append((hexes[: used[-1][0] // P], used, clock.now))
    talks = [tokens_of(n, 200) + [9001] for n in range(3)]
    for n, t in enumerate(talks):
        clock.now += 1
        _turn(s, f"talk{n}", t[:-1], t[-1:], ((64, 64), (200, 192)))
    jobs, seconds, done = len(s.l3.persist_q), [0.0], []
    persist, touch = s.l3._run_persist, s.l3._run_touch
    monkeypatch.setattr(clock, "monotonic", lambda: seconds[0], raising=False)
    monkeypatch.setattr(s.l3, "_run_persist", lambda job: (persist(job), done.append(job.rid), seconds.__setitem__(0, seconds[0] + 1)))
    monkeypatch.setattr(s.l3, "_run_touch", lambda hexes, *a: (touch(hexes, *a), done.append(hexes[0]), seconds.__setitem__(0, seconds[0] + 1)))
    s.l3._l3wb_stop.set()
    s.l3._run_touches()
    assert jobs >= 6 and not done, "the write thread leaves the times alone when the server ends"

    def ends(within):
        return FD.drain_backend(s.l3, seconds[0] + within, clock=lambda: seconds[0])

    got = ends(jobs - done.count("talk0") - 2)
    assert got["stopped"] == "deadline" and got["pending"] == 4 and {*done} >= {"talk2", "talk1"} and sorted(done, reverse=True) == done
    whole_ones = [len(t) - 1 in anchors_on_disk(root, t) for t in talks]
    assert whole_ones[1:] == [True, True] and not nothing_is_broken(root, [*there, *talks])
    got = ends(100)
    assert got["stopped"] == "done" and got["pending"] == 0 and done[jobs:] == [path_of(t)[0][0] for t in reversed(there)] and done[:jobs] == sorted(done[:jobs], reverse=True)
    assert all(len(t) - 1 in anchors_on_disk(root, t) for t in talks) and not nothing_is_broken(root, [*there, *talks])
    pages = on_disk(root)[0]
    assert [pages[path_of(t)[0][0][:16]].stat().st_mtime_ns // 10**9 - clock.now for t in there] == [-2 * HOUR - 3, -3]


def test_what_was_read_from_the_disk_is_young_before_it_is_read(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 200))
    clock.now += 10
    b = talk(s, "b", tokens_of(2, 200))
    clock.now += 10
    s = boot(monkeypatch, root)
    s.arrive_and_restore("back", a + [7001 + i for i in range(40)])
    evict_one(s)
    assert anchors_on_disk(root, b) == [64, 128, 192] and anchors_on_disk(root, a)[-1] > 200
    clock.now += 2 * HOUR
    s.l3.touch_q.append((*list(s.l3.touch_q)[-1][:2], clock.now))
    s.l3._run_touches()
    pages, states = on_disk(root)
    assert {states[path_of(a)[1][d]].stat().st_mtime_ns // 10**9 for d in anchors_on_disk(root, a)} == {clock.now} == {pages[h[:16]].stat().st_mtime_ns // 10**9 for h in path_of(a)[0][:12]}


def test_files_of_the_builds_before_go_by_their_age_and_get_a_time_when_they_are_used(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    a, b = talk(s, "a", tokens_of(1, 200)), talk(s, "b", tokens_of(2, 200))
    old = clock.now - DAY
    for k, e in enumerate(e for part in on_disk(root) for e in part.values()):
        ns = old * 10**9 + (10**9 - 1 - 128 if k % 3 else 5 * k)             # (some look as if they were of a section that ends at 128)
        os.utime(e, ns=(ns, ns))
    s = boot(monkeypatch, root)
    assert s.l3.store.census["alone"] == 0, "nobody takes them for the rest of a section"
    s.arrive_and_restore("a", a)
    a = talk(s, "a", a + [7001], chunks=())
    while anchors_on_disk(root, b):
        assert evict_one(s) > 0
    s = boot(monkeypatch, root)
    pages, states = on_disk(root)
    assert anchors_on_disk(root, a)[:3] == [64, 128, 192] and all(h[:16] in pages for h in path_of(a)[0][:12])
    assert {states[path_of(a)[1][d]].stat().st_mtime_ns for d in (64, 128, 192)} == {L3.when_of(clock.now, d) for d in (64, 128, 192)}


@pytest.mark.parametrize("ns", (0, 5, 10**9 - 1 - 128, None))
def test_files_of_one_time_do_not_go_all_at_once(monkeypatch, clock, root, ns):
    """The first start on a store of the builds before: any number of its files may have the same time (the kernel's clock goes on every few ms only). What goes is what the budget asks for, and one file more at the most;
    of a section of ours (``ns`` None) its rest. MUTANT (whatever is as old goes as well): everything goes."""
    s = boot(monkeypatch, root)
    for k in range(4):
        talk(s, str(k), tokens_of(k + 1, 200))                # (all in one second)
    files = [e for part in on_disk(root) for e in part.values()]
    for e in files if ns is not None else ():
        os.utime(e, ns=((clock.now - DAY) * 10**9 + ns,) * 2)
    s = boot(monkeypatch, root)
    st, large = s.l3.store, max(e.stat().st_size for e in files)
    whole = st.bytes_used()
    st.budget = whole - 5 * 4096
    want = 5 * 4096 + st.budget // 10                         # (the store's own margin, as it always was)
    rest = large if ns is not None else large * 4 + 4 * 4 * 4096                              # (four conversations end at the same depth in the same second: four sections)
    s.l3._evict()
    gone = whole - st.bytes_used()
    assert want <= gone <= want + rest < whole / 2 and gone == whole - sum(e.stat().st_size for part in on_disk(root) for e in part.values())


# ------------------------------------------------------------------------------------------------------------------------------------------------- the server is ended
class Ended(BaseException):
    pass


class Fuse:
    """The server is ended behind ``left`` more files that were written, named, renewed or taken off."""

    def __init__(self, monkeypatch):
        self.left = None
        write, touch, unlink, rename = nat.write_files, nat.touch, nat.unlink, os.rename

        def one(call):
            if self.left is not None:
                if self.left <= 0:
                    raise Ended()
                self.left -= 1
            return call()

        def files(finals, parts, bufs, lens, fsync=False, whens=None):
            out = [one(lambda i=i: write(finals[i:i + 1], parts[i:i + 1], bufs[i:i + 1], lens[i:i + 1], fsync, whens and whens[i:i + 1])) for i in range(len(finals))]
            return [s for st, _d in out for s in st], [d for _s, dr in out for d in dr]

        monkeypatch.setattr(nat, "write_files", files)
        monkeypatch.setattr(nat, "touch", lambda paths, whens: sum(one(lambda p=p, w=w: touch([p], [w])) for p, w in zip(paths, whens)))
        monkeypatch.setattr(nat, "unlink", lambda paths: sum(one(lambda p=p: unlink([p])) for p in paths))
        monkeypatch.setattr(L3.os, "rename", lambda a, b: one(lambda: rename(a, b)))


@pytest.mark.parametrize("seed", range(12))
def test_whatever_happens_in_whatever_order_no_state_loses_a_page(monkeypatch, clock, root, seed):
    """Conversations that share beginnings of any length, states at any depth, uses at any time, evictions, states that go alone, servers ended at any file. After every step each state on the disk has every page in front
    of it, the index knows what lies there, and no page has a time of its own; at the end nothing is left behind."""
    dice, fuse = random.Random(seed), Fuse(monkeypatch)
    s = boot(monkeypatch, root)
    s.l3.batch_pages = 5
    talks, count = [tokens_of(0, 3 * P)], {"ended": 0, "evicted": 0, "alone": 0, "lost": 0}

    def again():
        nonlocal s
        fuse.left = None
        s = boot(monkeypatch, root)
        s.l3.batch_pages = 5
        count["alone"] += s.l3.store.census["alone"]

    def use():
        t = dice.choice(talks)
        if len(talks) < 9 and dice.random() < 0.5:            # (somebody parts from it, or it goes on)
            t = t[: dice.randrange(1, len(t) + 1)] + tokens_of(len(talks) + 10, dice.randrange(5, 200))
        elif len(t) < 700:
            t = t + tokens_of(dice.randrange(1000), dice.randrange(1, 90))
        talks.append(t)
        ends = sorted({len(t), *(dice.randrange(1, len(t) + 1) for _ in range(dice.randrange(0, 4)))})
        job = L3.PersistJob("r", array("q", t), None, [torch.arange(len(t))], len(t), [(d, torch.tensor([1])) for d in ends], [], [])
        s.l3._persist(job)

    def read():
        """(What a restore says of the conversation: :meth:`L3D._restore`, and the write thread behind it.)"""
        t, st = dice.choice(talks), s.l3.store
        hexes = path_of(t)[0]
        with st.lock:
            used = st.anchors(hexes, array("q", t), None, len(t))
            if used:
                hexes = hexes[: used[-1][0] // P]
                st.used([L3.key64(h) for h in hexes], used, clock.now)
                s.l3.touch_q.append((hexes, used, clock.now))
        s.l3._run_touches()

    for _step in range(80):
        clock.now += dice.choice((0, 0, 1, 30, HOUR // 2, 2 * HOUR, DAY))
        st = s.l3.store
        st.budget = 1 << 30                                   # (far more than is ever there. Not more than the disk has: a part of it is kept free there as well, and all would go for that behind every turn)
        fuse.left = dice.randrange(0, 40) if dice.random() < 0.35 else None
        what = dice.random()
        try:
            if what < 0.5:
                use()
            elif what < 0.6:
                read()
            elif what < 0.85:
                st.budget = max(0, st.bytes_used() - dice.randrange(1, 60) * 4096)
                s.l3._evict()
                count["evicted"] += 1
            elif what < 0.95:
                states = on_disk(root)[1]
                if states:
                    fuse.left = None
                    st.drop_named([dice.choice(sorted(states.values())).name])
                    count["lost"] += 1
            else:
                again()
        except Ended:
            count["ended"] += 1
            nothing_is_broken(root, talks)                    # (as the disk is at this very moment)
            again()
        nothing_is_broken(root, talks)
        st = s.l3.store
        pages, states = on_disk(root)
        with st.lock:
            assert {"%016x" % int(k) for k in st.idx.all()[0]} == set(pages) and {(fh, *at) for fh, ent in st.states.items() for at in ent} == set(states)
            st._settle()
            assert set(st.idx.all()[1].tolist()) <= {0, *(w for ent in st.states.values() for _nb, w in ent.values())}
    assert count["evicted"] > 5 and count["ended"] > 1, count
    fuse.left = None
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        nothing_is_broken(root, talks)
    for _ in on_disk(root)[0]:                                # (pages without a state are older than everything else and count. Of them no more goes than is asked for, a page at least: as many steps as there are pages are enough)
        assert evict_one(s) > 0 or not on_disk(root)[0]
    assert not on_disk(root)[0] and s.l3.store.bytes_used() == 0, "nobody's pages are left behind"


def whole(root, talks):
    """{name of a state that has every page in front of it: those pages}"""
    pages, states = on_disk(root)
    out = {}
    for tokens in talks:
        hexes, names = path_of(tokens)
        for d, name in names.items():
            mine = {h[:16] for h in hexes[: d // P]}
            if name in states and mine <= set(pages):
                out[name] = mine
    return out


@pytest.mark.parametrize("seed", range(8))
def test_an_eviction_breaks_nobody_also_where_single_pages_are_lost(monkeypatch, clock, root, seed):
    """As above, in small steps of time, and now and then a page is found damaged and put aside: whoever was whole in front of an eviction, a restart or an end in the middle is whole behind it, or gone."""
    dice, fuse, talks = random.Random(1000 + seed), Fuse(monkeypatch), [tokens_of(0, 3 * P)]
    s = boot(monkeypatch, root)
    for _step in range(80):
        clock.now += dice.choice((0, 0, 1, 30, 400))
        st = s.l3.store
        st.budget = 1 << 40
        before, what = whole(root, talks), dice.random()
        fuse.left = dice.randrange(0, 40) if dice.random() < 0.3 else None
        try:
            if what < 0.5:
                t = dice.choice(talks)
                if len(talks) < 9 and dice.random() < 0.5:
                    t = t[: dice.randrange(1, len(t) + 1)] + tokens_of(len(talks) + 10, dice.randrange(5, 200))
                elif len(t) < 700:
                    t = t + tokens_of(dice.randrange(1000), dice.randrange(1, 90))
                talks.append(t)
                ends = sorted({len(t), *(dice.randrange(1, len(t) + 1) for _ in range(dice.randrange(0, 4)))})
                s.l3._persist(L3.PersistJob("r", array("q", t), None, [torch.arange(len(t))], len(t), [(d, torch.tensor([1])) for d in ends], [], []))
            elif what < 0.8:
                st.budget = max(0, st.bytes_used() - dice.randrange(1, 60) * 4096)
                s.l3._evict()
            elif what < 0.88 and on_disk(root)[0]:
                fuse.left, before = None, {}
                st.put_aside(dice.choice(sorted(on_disk(root)[0].values())).name, 4096)
            else:
                raise Ended()
        except Ended:
            fuse.left = None
            s = boot(monkeypatch, root)
        pages, states = on_disk(root)
        assert not [n for n, mine in before.items() if n in states and not mine <= set(pages)], _step


def test_a_state_has_no_name_before_every_page_in_front_of_it(monkeypatch, clock, root):
    """A page cannot be written (the disk is full): the states behind it are not there either, those in front of it are."""
    s = boot(monkeypatch, root)
    s.l3.batch_pages = 1
    a = tokens_of(1, 200)
    bad = path_of(a)[0][9][:16]
    write = nat.write_files
    monkeypatch.setattr(nat, "write_files", lambda finals, *a_, **k: ([4], [0]) if bad in finals[0] else write(finals, *a_, **k))
    named = []
    rename = os.rename
    monkeypatch.setattr(L3.os, "rename", lambda x, y: named.append(sorted(on_disk(root)[0])) or rename(x, y))
    a = talk(s, "a", a)
    assert anchors_on_disk(root, a) == [64, 128] and s.l3.stats["states_dropped"] == 2 and not [e for e in os.listdir(root / "st") if ".part" in e]
    assert all(h[:16] in pages for pages, d in zip(named, (64, 128)) for h in path_of(a)[0][: d // P])
    rest = nothing_is_broken(root, [a])
    assert rest == {h[:16] for h in path_of(a)[0][8: len(a) // P]} - {bad}
    assert comes_back(monkeypatch, root, a) == 128
    st = s.l3.store
    st.budget = st.bytes_used() - 1
    assert {os.path.basename(p)[:16] for p in st.evict_plan()[0][: len(rest)]} == rest, "what nobody can use goes first"
