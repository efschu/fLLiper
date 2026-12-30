# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D, a store that is not this server's alone: a build before has used it in between, another server uses it at the same time, or somebody has put files of his own into it.

The tree, the jobs of the write thread and the read are the real ones (the stand-ins of test_formhp_l3d_1221), the clock is the test's. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import fcntl
import os

import numpy as np
import pytest

from flliper.srt import formhp_l3d as L3
from test_formhp_l3d_1221 import P, _no_tier_left_behind  # noqa: F401 -- (the fixture)
from test_formhp_l3d_sections_1228 import (DAY, HOUR, anchors_on_disk, boot, clock, comes_back, evict_one, nothing_is_broken, on_disk, path_of, root, talk,  # noqa: F401 -- (fixtures among them)
                                           tokens_of)


def used_by_a_build_before(root, tokens, clock, read=None):
    """It has gone on from the conversation until now: its states have the time of now. The pages keep theirs, however long ago that is: with a turn every some minutes each of them is known to have been used within the hour. ``read``: it
    had the conversation from the disk to begin with, at this time, and all of its files had it then."""
    pages, states = on_disk(root)
    hexes, names = path_of(tokens)
    if read is not None:
        for i, h in enumerate(h for h in hexes if h[:16] in pages):
            os.utime(pages[h[:16]], ns=(read * 10**9 + 1000 * i,) * 2)
    for i, d in enumerate(anchors_on_disk(root, tokens)):
        os.utime(states[names[d]], ns=(clock.now * 10**9 + i,) * 2)


@pytest.mark.parametrize("later", (60, HOUR // 2, HOUR - 1, 8 * HOUR))
@pytest.mark.parametrize("read", (False, True))
def test_a_conversation_a_build_before_has_used_since_is_the_youngest(monkeypatch, clock, root, later, read):
    """RED before: no state had the pages' time any more, so they went by the time of the next older conversation, or by the one the disk gave them hours ago -- the conversation just used was the first to lose its pages, and its states stood
    there without them."""
    s = boot(monkeypatch, root)
    b = talk(s, "b", tokens_of(2, 200))
    clock.now += DAY
    a = talk(s, "a", tokens_of(1, 200))
    c = talk(s, "c", tokens_of(3, 200))
    clock.now += HOUR
    used_by_a_build_before(root, c, clock, clock.now if read else None)    # (one that was used as well, but not as long)
    clock.now += later
    used_by_a_build_before(root, a, clock, clock.now - later if read else None)
    s = boot(monkeypatch, root)
    whole = anchors_on_disk(root, a)
    said, n = dict(s.l3.store.census), len(on_disk(root)[0])
    for other in (b, c):
        while anchors_on_disk(root, other):
            assert evict_one(s) > 0
            nothing_is_broken(root, [a, b, c])
            assert anchors_on_disk(root, a) == whole or other is c, "(the two that were used in one hour are not told apart)"
        if other is b:
            assert comes_back(monkeypatch, root, a) == whole[-1]
            s = boot(monkeypatch, root)
    while on_disk(root)[1]:                                                # (and when it is its turn no state is left without its pages, nor a page behind)
        assert evict_one(s) > 0
        nothing_is_broken(root, [a, b, c])
    while on_disk(root)[0]:
        assert evict_one(s) > 0
    assert said["renewed"] >= n // 3 and said["alone"] == 0


def test_a_conversation_that_grew_for_hours_with_a_build_before_stays_whole(monkeypatch, clock, root):
    """A turn every 20 minutes: each page has the time it was written, eight hours from the first to the last, and every state that of now."""
    s = boot(monkeypatch, root)
    b = talk(s, "b", tokens_of(2, 100))
    a = talk(s, "a", tokens_of(1, 330), chunks=tuple(range(P, 330, P)))
    pages, (hexes, _names) = on_disk(root)[0], path_of(a)
    start = clock.now
    for i, h in enumerate(h for h in hexes if h[:16] in pages):
        os.utime(pages[h[:16]], ns=((start + 20 * 60 * i) * 10**9 + 7,) * 2)
    clock.now = start + 20 * 60 * len(pages)
    used_by_a_build_before(root, a, clock)
    for h in path_of(b)[0]:                                                # (the other one was used last somewhere in between)
        if h[:16] in pages:
            os.utime(pages[h[:16]], ns=((start + 3 * HOUR) * 10**9 + 9,) * 2)
    names, states = path_of(b)[1], on_disk(root)[1]
    for d in anchors_on_disk(root, b):
        os.utime(states[names[d]], ns=((start + 3 * HOUR) * 10**9 + 10 + d,) * 2)
    s, whole = boot(monkeypatch, root), anchors_on_disk(root, a)
    while anchors_on_disk(root, b):
        assert evict_one(s) > 0
        nothing_is_broken(root, [a, b])
        assert anchors_on_disk(root, a) == whole
    assert comes_back(monkeypatch, root, a) == whole[-1]


def test_pages_it_shares_with_an_older_conversation_stay_for_both(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    start = tokens_of(1, 165)
    a = talk(s, "a", start + tokens_of(3, 35))
    clock.now += HOUR // 2
    b = talk(s, "b", start + tokens_of(4, 47))
    c = talk(s, "c", tokens_of(9, 100))
    clock.now += HOUR // 2
    names, states = path_of(a)[1], on_disk(root)[1]
    own = max(anchors_on_disk(root, a))
    os.utime(states[names[own]], ns=(clock.now * 10**9,) * 2)             # (a build before has used a, whose last state only a has)
    s = boot(monkeypatch, root)
    while on_disk(root)[1]:
        assert evict_one(s) > 0
        nothing_is_broken(root, [a, b, c])


def test_the_times_pages_go_by():
    T, D = 1_800_000_000, 1000
    at = lambda sec, depth=D: L3.when_of(T + sec, depth)  # noqa: E731
    theirs = lambda sec: (T + sec) * L3.SEC + 5  # noqa: E731
    got = lambda page, *states: int(L3.settled(np.array([page], dtype=np.int64), [w for w, _p in states], [p for _w, p in states])[0])  # noqa: E731
    assert got(at(0), (at(0), at(0)), (at(-50), -1)) == at(0)              # its state is there
    assert got(at(0), (at(-50), -1), (at(9), at(9))) == at(-50)            # it went alone: the next older one, also when a younger one of ours is near
    assert got(at(0), (at(9), at(9))) == 0
    for later in (60, 3601, 8 * HOUR):                                     # a build before has gone on from the state whose last page this is, or one of the same turn
        assert got(at(0), (at(-50), -1), (theirs(later), at(0))) == theirs(later) == got(theirs(0), (theirs(later), theirs(0)))
        assert got(at(0), (at(0), at(0)), (theirs(later), at(-3)), (theirs(600), at(0))) == max(theirs(later), theirs(600))
    assert got(at(0), (at(-50), -1), (theirs(9000), at(-3602))) == at(-50)  # (more than an hour behind that page: it was not there)
    assert got(at(0), (at(-50), -1), (theirs(9000), at(9))) == theirs(9000)  # (renewed in one go, the beginning of the conversation first)
    assert got(at(0), (at(-50), -1), (theirs(9000), at(62))) == at(-50)
    assert got(at(0), (at(-50), -1), (theirs(9000), -1)) == at(-50)        # (nobody knows the state's last page)
    assert got(theirs(0), (at(-50), -1), (theirs(-9), theirs(-20))) == theirs(0)
    assert got(at(0), (theirs(-3), theirs(-9))) == theirs(-3)


def test_the_latest_of_many_states_speaks(n=300):
    rng = np.random.default_rng(3)
    pages = np.sort(rng.integers(0, 20 * HOUR, 2000)) * L3.SEC + 7
    lasts = rng.choice(pages, n)
    states = lasts + rng.integers(-HOUR, 9 * HOUR, n) * L3.SEC
    got = L3.settled(pages, states, lasts)
    hour = L3.TOUCH_STALE_S * L3.SEC
    for t, w in zip(pages.tolist(), got.tolist()):
        assert w == max([t, *(s for s, p in zip(states.tolist(), lasts.tolist()) if s > p and p - L3.TOUCH_TAKES_S * L3.SEC <= t <= p + hour)])


def _half_written(root, tokens):
    """What another server has under way: a page, a state on its way to the disk, and one that is there and waits for its name."""
    names = path_of(tokens)[1]
    fh, tail, sk = names[70]
    out = [root / "kv" / "ab" / f"ab{'0' * 14}{L3.PAGE_EXT}.part", root / "st" / f"{fh}_{tail}_{sk}{L3.STATE_EXT}.part.part", root / "st" / f"{'c' * 64}_3_{'d' * 16}{L3.STATE_EXT}.part"]
    for p in out:
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x" * 100)
    return out


def test_a_second_server_leaves_what_the_first_one_has_under_way(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 100))
    halves = _half_written(root, a)
    first = s.l3.store.held
    second = boot(monkeypatch, root)
    assert all(p.exists() for p in halves) and second.l3.store.census["parts_removed"] == 0 and anchors_on_disk(root, a)
    for f in (first, second.l3.store.held):
        f.close()
    boot(monkeypatch, root)
    assert not any(p.exists() for p in halves) and anchors_on_disk(root, a), "(alone again: nobody will finish them)"


def test_a_server_that_starts_waits_until_the_other_one_has_taken_stock(monkeypatch, clock, root):
    s = boot(monkeypatch, root)
    f, alone = L3.hold(str(root))
    assert f is not None and not alone, "the first one holds it"
    f.close()
    s.l3.store.held.close()
    f, alone = L3.hold(str(root))
    assert alone
    with open(root / L3.HELD, "rb") as g, pytest.raises(BlockingIOError):
        fcntl.flock(g, fcntl.LOCK_SH | fcntl.LOCK_NB)
    fcntl.flock(f, fcntl.LOCK_SH)
    g, alone = L3.hold(str(root))
    assert g is not None and not alone
    f.close()
    g.close()


def test_what_is_not_called_like_a_file_of_ours_stays_and_does_not_count(monkeypatch, clock, root, tmp_path):
    s = boot(monkeypatch, root)
    a = talk(s, "a", tokens_of(1, 100))
    page = next(iter(on_disk(root)[0].values()))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / f"ff{'1' * 14}{L3.PAGE_EXT}").write_bytes(page.read_bytes())
    (root / "locked").mkdir()
    ours = root / "locked" / f"{'9' * 16}{L3.PAGE_EXT}.1"
    ours.write_bytes(b"z" * 50)
    odd = [root / "kv" / "notes.part", root / "kv" / "ab" / "download.part", root / "kv" / "ab" / f"ab{'0' * 14}.partial", elsewhere / f"ff{'0' * 14}{L3.PAGE_EXT}.part", root / "st" / "backup.part", root / "st" / "x.part.s2",
           root / "locked" / "letter.txt", root / "locked" / f"{'9' * 16}{L3.PAGE_EXT}.old"]
    for p in odd:
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"y" * 100)
    os.symlink(elsewhere, root / "kv" / "ff")
    os.symlink(page, root / "locked" / f"{'8' * 16}{L3.PAGE_EXT}")
    used = s.l3.store.bytes_used()
    s.l3.store.held.close()
    s = boot(monkeypatch, root)
    st = s.l3.store
    assert all(p.exists() for p in odd) and st.census["locked"] == 1 and st.bytes_used() == used + 50 and len(st.idx.all()[0]) == len(on_disk(root)[0])
    while on_disk(root)[1]:
        assert evict_one(s) > 0
    assert not ours.exists() and all(p.exists() for p in odd) and (elsewhere / f"ff{'1' * 14}{L3.PAGE_EXT}").exists() and a
