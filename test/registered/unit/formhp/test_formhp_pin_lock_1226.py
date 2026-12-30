# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PIN-LOCK (qwen-1226): which memory of a server is locked for the kernel, in what steps, by which rank; that no page is made for it; and that it goes again.

Real are the parsing, the arithmetic of the parts, ``mlock2`` / ``munlock`` on a file of /dev/shm and the tokens (abstract sockets). Stood in for is what CUDA says of an address: no card here."""
from __future__ import annotations

import errno
import inspect
import logging
import mmap
import os
import random
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pin_lock as pl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
S = pl.STEP
MAPS = b"""55d0c0a00000-55d0c0b00000 r-xp 00000000 fd:01 1311 /usr/bin/python3.12
7f0000000000-7f0100000000 rw-s 00000000 00:1a 4711                       /dev/shm/nc-lauf.1/formhp-swaps-7.bufswap-marlin
7f0200000000-7f0280000000 rw-s 00000000 00:01 33                         /memfd:formhp-peercold (deleted)
7f0300000000-7f0302000000 rw-s 00000000 00:01 91                         /dev/zero (deleted)
7f0302000000-7f0304000000 rw-p 00000000 00:00 0
7f0400000000-7f0410000000 r--s 00000000 00:1a 4712                       /dev/shm/nc-lauf.1/read-only
7f0500000000-7f0510000000 rw-s 00000000 00:06 512                        /dev/nvidia0
7f0600000000-7f0610000000 rw-s 00000000 103:02 77                        /mnt/fast/table.bin
7f0700000000-7f0700001000 rw-s 40000000 00:15 9                          anon_inode:[eventfd]
7f0800000000-7f0810000000 rw-p 00000000 00:1a 4713                       /dev/shm/nc-lauf.1/a-private-copy
"""


def test_only_writable_shared_memory_without_a_disk_behind_it():
    got = pl.areas(MAPS)
    assert [(hex(a.start), a.end - a.start, a.token) for a in got] == [("0x7f0000000000", 1 << 32, "00:1a:4711"), ("0x7f0200000000", 1 << 31, "00:01:33"), ("0x7f0300000000", 32 << 20, "")]
    assert got[1].name == "/memfd:formhp-peercold (deleted)"


def test_the_arithmetic_of_the_parts():
    rnd = random.Random(1226)
    for _ in range(400):
        x, y = ({p for a in [rnd.randrange(60)] for p in range(a, a + rnd.randrange(1, 9))} | {p for a in [rnd.randrange(60)] for p in range(a, a + rnd.randrange(1, 9))} for _ in range(2))
        jx, jy = pl.joined((p, p + 1) for p in x), pl.joined((p, p + 1) for p in y)
        points = lambda parts: {p for a, b in parts for p in range(a, b)}  # noqa: E731
        assert points(jx) == x and all(b < c for (_a, b), (c, _d) in zip(jx, jx[1:]))
        assert points(pl.common(jx, jy)) == x & y
        a, b = sorted(rnd.sample(range(70), 2))
        assert points(pl.without(a, b, jx)) == set(range(a, b)) - x


class _World:
    """A process's shared mappings: {start: (size, inode, pinned)}."""

    def __init__(self):
        self.now = 1000.0
        self.areas, self.locked, self.unlocked, self.naps, self.asked, self.rc = {}, [], [], [], [], 0
        self.taken = {}
        self.holes, self.brought = set(), []                                                 # pages that do not exist; what was brought in (address, size)

    def exists(self, a, n):
        return bytes(0 if x in self.holes else 1 for x in range(a, a + n, pl.PAGE))

    def maps(self):
        return b"".join(b"%x-%x rw-s 00000000 00:1a %d   %s\n" % (a, a + n, ino, b"/dev/shm/x%d" % ino if ino else b"/dev/zero (deleted)") for a, (n, ino, _p) in sorted(self.areas.items()))

    def pinned(self, addr):
        self.asked.append(addr)
        return any(a <= addr < a + n and (p is True or addr in p) for a, (n, _i, p) in ((a, (v[0], v[1], v[2] or ())) for a, v in self.areas.items()))

    def lock(self, a, n):
        if self.rc:
            return self.rc
        self.locked.append((a, n))
        return 0

    def token(self, t):
        if self.taken.get(t):
            return None
        self.taken[t] = True
        return types.SimpleNamespace(close=lambda: self.taken.pop(t))

    def make(self, rank=0):
        return pl.PinLock(rank, maps=self.maps, pinned=self.pinned, lock=self.lock, unlock=lambda a, n: self.unlocked.append((a, n)) or 0, token=self.token, sleep=self.naps.append, clock=lambda: self.now,
                          exists=self.exists, bring_in=lambda a, n: self.brought.append((a, n)) or 0)


@pytest.fixture()
def w():
    return _World()


def test_in_steps_with_a_breath_between_and_once(w):
    w.areas = {S * 100: (3 * S + 4096, 7, True), S * 200: (4096, 0, True), S * 300: (S, 8, False)}
    p = w.make()
    got = p.look()
    assert w.locked == [(S * 100, S), (S * 101, S), (S * 102, S), (S * 103, 4096), (S * 200, 4096)] and w.naps == [pl.PAUSE_S] * 5
    assert (got["areas"], got["steps"], got["bytes"]) == (2, 5, 3 * S + 8192) == (2, 5, p.bytes())
    assert p.look()["steps"] == 0 and len(w.locked) == 5


def test_an_arena_pinned_here_and_there_counts(w):
    w.areas = {S * 100: (16 * S, 7, {S * 100 + 16 * S * 5 // 8})}
    assert w.make().look()["bytes"] == 16 * S
    assert len(w.asked) == 6, "it stops asking at the first that is"


def test_what_grows_gets_its_lock_what_goes_takes_it_along(w):
    w.areas = {S * 100: (2 * S, 7, True), S * 200: (S, 9, True)}
    p = w.make()
    p.look()
    w.locked.clear()
    w.areas = {S * 100: (5 * S, 7, True)}
    assert p.look()["bytes"] == 3 * S and w.locked == [(S * 102, S), (S * 103, S), (S * 104, S)]
    assert p.held == [(S * 100, S * 105)] and list(w.taken) == ["00:1a:7"], "the file that is mapped no longer is anybody's again"
    w.areas = {S * 100: (S, 7, True), S * 104: (S, 7, True)}
    assert p.look()["steps"] == 0 and p.held == [(S * 100, S * 101), (S * 104, S * 105)]


def test_one_rank_a_file_and_rank_0_first(w):
    w.areas = {S * 100: (S, 7, True), S * 200: (S, 0, True)}
    peer, host = w.make(1), w.make(0)
    assert peer.look()["bytes"] == S and w.locked == [(S * 200, S)], "its own memory at once, a file later"
    assert host.look()["bytes"] == 2 * S
    w.now += pl.OTHERS_S
    assert peer.look()["steps"] == 0, "rank 0 has it"
    host.let_go()
    assert peer.look()["bytes"] == S and not w.taken.get("none")
    assert host.look()["bytes"] == S and host.held == [(S * 200, S * 201)]


def test_a_refusal_is_said_once_and_ends_it(w, caplog):
    w.areas, w.rc = {S * 100: (4 * S, 7, True), S * 200: (S, 8, True)}, 12
    p = w.make()
    with caplog.at_level(logging.WARNING, logger=pl.logger.name):
        assert p.look()["bytes"] == 0 and p.look()["bytes"] == 0
    assert len([r for r in caplog.records if "refused" in r.getMessage()]) == 1 and "errno 12" in caplog.text and p.held == []
    w.rc = 0
    p.let_go()
    assert p.look()["bytes"] == 5 * S, "the switch, off and on, tries it again"


# -- the thread ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _drive(w, p, monkeypatch, turns, up=True, allowed=0, at=None, locked=lambda: 99.0):
    monkeypatch.setattr(pl, "_sysctl", lambda n: {"compact_unevictable_allowed": allowed, "compaction_proactiveness": 20}[n])
    monkeypatch.setattr(pl, "_meminfo", lambda: {"Mlocked": locked(), "Shmem": 74.0, "MemAvailable": 20.0})
    seen = []

    def sleep(s):
        w.now += s
        seen.append(p.bytes())
        if at:
            at(len(seen))

    pl._run(p, lambda: up, clock=lambda: w.now, sleep=sleep, turns=turns)
    return seen


def test_the_switch_in_both_directions(w, monkeypatch, caplog):
    w.areas = {S * 100: (2 * S, 7, True)}
    monkeypatch.delenv(pl.MARK.replace("FORMHP-", "FLLIPER_FORMHP_").replace("-", "_"), raising=False)
    p = w.make()
    with caplog.at_level(logging.INFO, logger=pl.logger.name):
        seen = _drive(w, p, monkeypatch, 30, at=lambda n: monkeypatch.setenv("FLLIPER_FORMHP_PIN_LOCK", "0" if 10 <= n < 20 else "1"))
    assert seen[:5] == [0] * 5 and seen[6:10] == [2 * S] * 4 and seen[10:20] == [0] * 10 and seen[20:] == [2 * S] * 10
    assert w.unlocked == [(S * 100, S), (S * 101, S)] and w.taken == {"00:1a:7": True}
    lines = [r for r in caplog.records if pl.MARK in r.getMessage()]
    assert [r.levelno for r in lines] == [logging.INFO] * 3, [r.getMessage() for r in lines]
    assert "32 MiB in 1 areas" in lines[0].getMessage() and "vm.compact_unevictable_allowed=0: the kernel's compaction steps over them" in lines[0].getMessage() and "off: 32 MiB let go" in lines[1].getMessage()


def test_switched_on_again_rank_0_is_first_again(w, monkeypatch):
    """On e1d660cac9 a partner's rank took the 38 GiB ring behind an off and on: 57 of 71 GiB were locked, for a page counts only where the rank has touched it."""
    w.areas = {S * 100: (S, 7, True), S * 200: (S, 0, True)}
    peer, host = w.make(1), w.make(0)
    w.now = 1000.0
    host.look()
    switch = lambda n: (host.let_go() if n == 700 else None, monkeypatch.setenv("FLLIPER_FORMHP_PIN_LOCK", "0" if 700 <= n < 705 else "1"))  # noqa: E731
    seen = _drive(w, peer, monkeypatch, 800, at=switch)
    assert set(seen[10:700]) == {S} and set(seen[700:705]) == {0}
    assert set(seen[705:705 + int(pl.AGAIN_S)]) == {S} and seen[-1] == 2 * S, "its own memory at once, the file when rank 0 has had its time, and not only at a look five minutes later"
    peer.let_go()
    seen = _drive(w, host, monkeypatch, 720, at=lambda n: monkeypatch.setenv("FLLIPER_FORMHP_PIN_LOCK", "0" if 700 <= n < 705 else "1"))
    assert seen[705] == 2 * S, "rank 0 waits for nobody"


def test_where_the_host_moves_locked_pages_too_it_says_that_it_brings_nothing(w, monkeypatch, caplog):
    w.areas = {S * 100: (S, 7, True)}
    with caplog.at_level(logging.INFO, logger=pl.logger.name):
        _drive(w, w.make(), monkeypatch, 8, allowed=1)
    (r,) = [r for r in caplog.records if pl.MARK in r.getMessage()]
    assert r.levelno == logging.WARNING and "vm.compact_unevictable_allowed=1" in r.getMessage() and "change nothing there" in r.getMessage()


def test_what_exists_is_brought_in_and_a_hole_is_not(w):
    a = S * 100
    w.areas = {a: (2 * S, 7, True)}
    w.holes = {a + 3 * pl.PAGE, a + 4 * pl.PAGE} | set(range(a + S, a + 2 * S, pl.PAGE))
    p = w.make()
    p.look()
    assert w.locked == [(a, S), (a + S, S)] and w.brought == [(a, 3 * pl.PAGE), (a + 5 * pl.PAGE, S - 5 * pl.PAGE)]
    assert p.there() == S - 2 * pl.PAGE and p.bytes() == 2 * S
    w.brought.clear()
    p.again()
    assert w.brought == [(a, 3 * pl.PAGE), (a + 5 * pl.PAGE, S - 5 * pl.PAGE)]


@pytest.mark.parametrize("helps", [True, False])
def test_the_log_says_what_is_locked_and_brings_in_what_is_missing(w, monkeypatch, caplog, helps):
    """Marked is not locked: 38.0 GiB of the ring were marked on e1d660cac9, 29.3 locked. The host's own figure says it."""
    a, half = S * 100, 32 * S / pl.GIB
    w.areas = {a: (64 * S, 7, True)}
    p = w.make()
    is_locked = lambda: 2 * half if w.now < 1100 or (helps and len(w.brought) > 64) else half  # noqa: E731
    with caplog.at_level(logging.INFO, logger=pl.logger.name):
        _drive(w, p, monkeypatch, 150, locked=is_locked)
    said = [r for r in caplog.records if pl.MARK in r.getMessage()]
    assert said[0].levelno == logging.INFO and "1.0 GiB in 1 areas" in said[0].getMessage() and "of which 1.0 GiB exist and have to be locked" in said[0].getMessage() and "Mlocked 1.0 -> 1.0 GiB" in said[0].getMessage()
    assert {r.levelno for r in said[1:]} == {logging.WARNING} and "only 0.5 GiB are locked on this host, 1.0 GiB exist in this rank's areas: brought in once more, now " in said[1].getMessage()
    if helps:
        assert len(said) == 2 and said[1].getMessage().endswith("now 1.0 GiB") and len(w.brought) == 128
    else:
        assert len(said) >= 3 and all("still takes what is missing" in r.getMessage() for r in said[1:])


def test_a_little_less_than_what_exists_is_no_alarm(w, monkeypatch, caplog):
    w.areas = {S * 100: (64 * S, 7, True)}
    with caplog.at_level(logging.INFO, logger=pl.logger.name):
        _drive(w, w.make(), monkeypatch, 60, locked=lambda: 0.96)
        assert len(caplog.records) == 1
        w.taken.clear()
        _drive(w, w.make(), monkeypatch, 8, locked=lambda: 0.94)
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.INFO, logging.WARNING]


def test_not_before_cuda_is_up_and_seldom_later(w, monkeypatch):
    w.areas = {S * 100: (S, 7, True)}
    looks = []
    real = w.maps
    w.maps = lambda: looks.append(w.now) or real()
    assert _drive(w, w.make(), monkeypatch, 20, up=False)[-1] == 0 and not looks
    w.now = 5000.0
    _drive(w, w.make(), monkeypatch, 1500)
    assert looks[0] == 5005.0 and [round(b - a) for a, b in zip(looks, looks[1:])] == [20] * 30 + [300] * 2, "often while it grows, seldom behind that"


def test_a_failure_is_said_and_the_thread_goes_on(w, monkeypatch, caplog):
    w.areas = {S * 100: (S, 7, True)}
    p = w.make()
    real, n = p.look, []
    p.look = lambda: n.append(1) or (_ for _ in ()).throw(OSError("no maps")) if not n else real()
    with caplog.at_level(logging.WARNING, logger=pl.logger.name):
        _drive(w, p, monkeypatch, 320)
    assert "OSError: no maps" in caplog.text and p.bytes() == S


# -- the kernel ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _smaps(start, key):
    at = False
    for ln in open("/proc/self/smaps"):
        if "-" in ln.split(" ", 1)[0]:
            at = int(ln.split("-", 1)[0], 16) == start
        elif at and ln.startswith(key + ":"):
            return int(ln.split()[1]) << 10


@pytest.fixture()
def shm():
    path = f"/dev/shm/pin-lock-test-{os.getpid()}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL)
    try:
        os.ftruncate(fd, 2 << 20)
        mm = mmap.mmap(fd, 2 << 20)
        yield types.SimpleNamespace(fd=fd, mm=mm, path=path)
        mm.close()
    finally:
        os.close(fd), os.unlink(path)


def test_what_is_there_is_locked_and_no_page_is_made_for_a_hole(shm, monkeypatch):
    shm.mm[: 256 << 10] = b"x" * (256 << 10)
    had = os.fstat(shm.fd).st_blocks
    (a,) = [a for a in pl.areas(pl._maps()) if a.name == shm.path]
    assert a.end - a.start == 2 << 20 and a.token.endswith(":%d" % os.fstat(shm.fd).st_ino)
    p = pl.PinLock(pinned=lambda addr: a.start <= addr < a.end)
    got = p.look()
    if p.refused:
        pytest.skip(f"the memlock limit of this container is too small (errno {p.refused})")
    assert got["bytes"] == 2 << 20 and _smaps(a.start, "Locked") == 256 << 10 and os.fstat(shm.fd).st_blocks == had, "the hole stays a hole"
    shm.mm[1 << 20] = 1
    assert _smaps(a.start, "Locked") == (256 << 10) + 4096, "what comes later is locked as it comes"
    if not isinstance(p.tokens[a.token], pl._NoToken):                                       # (a container may forbid sockets)
        assert pl.PinLock(pinned=lambda addr: a.start <= addr < a.end).look()["steps"] == 0, "the token: one of them has it"
    assert p.let_go() == 2 << 20 and _smaps(a.start, "Locked") == 0 and shm.mm[0] == ord("x")
    q = pl.PinLock(pinned=lambda addr: a.start <= addr < a.end)
    assert q.look()["bytes"] == 2 << 20
    q.let_go()


def test_a_page_the_kernel_took_out_of_the_tables_is_locked_all_the_same(shm):
    """As reclaim leaves it: the page exists, this process has it no longer in its tables. ONFAULT alone locks nothing of it."""
    import ctypes

    shm.mm[: 1 << 20] = b"x" * (1 << 20)
    had = os.fstat(shm.fd).st_blocks
    (a,) = [a for a in pl.areas(pl._maps()) if a.name == shm.path]
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    assert libc.madvise(a.start, 1 << 20, 4) == 0 and _smaps(a.start, "Rss") == 0                # MADV_DONTNEED on a shared file: out of the tables, still there
    p = pl.PinLock(pinned=lambda addr: a.start <= addr < a.end)
    p.look()
    if p.refused:
        pytest.skip(f"the memlock limit of this container is too small (errno {p.refused})")
    assert _smaps(a.start, "Rss") == 1 << 20 == _smaps(a.start, "Locked") == p.there() and os.fstat(shm.fd).st_blocks == had, "and no page more than there was"
    assert p.bytes() == 2 << 20
    p.let_go()


def test_a_hole_punched_into_a_locked_file_gives_its_pages_back_and_madvise_does_not(shm):
    """The two ways to give shared memory back while it stays mapped: the arenas punch holes. ``MADV_DONTNEED`` / ``MADV_REMOVE`` the kernel refuses on a locked area, so whoever used them would keep the memory."""
    import ctypes

    shm.mm[: 1 << 20] = b"x" * (1 << 20)
    (a,) = [a for a in pl.areas(pl._maps()) if a.name == shm.path]
    p = pl.PinLock(pinned=lambda addr: a.start <= addr < a.end)
    p.look()
    if p.refused:
        pytest.skip(f"the memlock limit of this container is too small (errno {p.refused})")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for advice in (4, 9):                                                                    # MADV_DONTNEED, MADV_REMOVE
        assert libc.madvise(a.start, 1 << 20, advice) == -1 and ctypes.get_errno() == errno.EINVAL
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
    assert libc.fallocate(shm.fd, 0x01 | 0x02, 0, 512 << 10) == 0                            # KEEP_SIZE | PUNCH_HOLE
    assert os.fstat(shm.fd).st_blocks * 512 == 512 << 10 == _smaps(a.start, "Locked") and shm.mm[0] == 0 and shm.mm[600 << 10] == ord("x")
    p.let_go()


#: who gives memory back with madvise, and why none of it is ever locked
GIVES_BACK = {
    "srt/layers/moe/formhp_swap_cascade.py": "the reserve's rows in private memory; a row in the shared one is kept (_arena_pinned)",
    "srt/models/qwen4_exp_ple_table.py": "the table's file on the disk",
    "srt/formhp_talks_ram.py": "a store's rows in private memory of its own (_Plain)",
    "srt/model_loader/gguf_shards.py": "the checkpoint's files on the disk",
}


def test_nobody_gives_shared_memory_back_with_madvise():
    """Red here: a new caller of ``MADV_DONTNEED`` / ``MADV_REMOVE`` / ``MADV_FREE``. On memory of its own process or of a file on the disk that is fine: enter it above. On a shared area it fails as soon as the area is locked:
    punch a hole into the file (``ShmArena.punch_hole``) or unmap it."""
    import ast
    import pathlib
    import re

    import flliper

    root, word, found = pathlib.Path(flliper.__file__).parent, re.compile(r"MADV_(DONTNEED|REMOVE|FREE)"), set()
    for f in root.rglob("*"):
        if f.suffix not in (".py", ".c", ".cc", ".cpp", ".h", ".cu", ".cuh") or "MADV_" not in (text := f.read_text(errors="replace")):
            continue
        if f.suffix != ".py":
            hit = word.search(re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S))
        else:
            tree = ast.parse(text)
            said = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}      # (docstrings)
            words = (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in said else ""
                     for n in ast.walk(tree))
            hit = any(word.search(w) for w in words if len(w) < 40)                          # (a message that names it is longer)
        if hit:
            found.add(str(f.relative_to(root)))
    assert found == set(GIVES_BACK), (sorted(found - set(GIVES_BACK)), sorted(set(GIVES_BACK) - found))


@pytest.mark.parametrize("where, no, want", [("bind", errno.EADDRINUSE, None), ("bind", errno.EACCES, pl._NoToken), ("socket", errno.EACCES, pl._NoToken)])
def test_a_token_that_is_taken_and_one_that_cannot_be_had(monkeypatch, where, no, want):
    closed = []

    class Sock:
        def __init__(self, *a):
            if where == "socket":
                raise OSError(no, "no")

        def bind(self, name):
            assert name == "\0formhp-pin-lock/00:1a:7"
            raise OSError(no, "no")

        def close(self):
            closed.append(1)

    monkeypatch.setattr(pl.socket, "socket", Sock)
    got = pl._take_token("00:1a:7")
    assert (got is None if want is None else isinstance(got, want)) and len(closed) == (where == "bind")
    if got is not None:
        got.close()


def test_what_cuda_says_of_an_address(monkeypatch):
    def fn(buf, addr):
        buf[0:4] = {4096: 1, 8192: 0, 12288: 2}.get(addr.value, 1).to_bytes(4, "little")
        return 0 if addr.value < 16384 else 1                                                # (a refusal leaves whatever was in the buffer)

    import ctypes

    monkeypatch.setitem(pl._CUDA, "fn", fn), monkeypatch.setitem(pl._CUDA, "buf", ctypes.create_string_buffer(256))
    assert [pl.pinned_by_cuda(a) for a in (4096, 8192, 12288, 16384)] == [True, False, False, False], "page-locked host memory; not registered; a card's; unknown"


# -- the calls --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_every_rank_of_a_form_b_server_starts_it_once(monkeypatch):
    from flliper.srt.managers import scheduler as sch

    src = inspect.getsource(sch.Scheduler)
    assert src.index("mem_rank.start(") < src.index("if envs.FLLIPER_FORMHP.get():\n            from flliper.srt import formhp_pin_lock") < src.index("formhp_pin_lock.start(_mr)")
    ran = []
    monkeypatch.setattr(pl, "_THREAD", [])
    monkeypatch.setattr(pl, "_run", lambda p, up: ran.append((p._files_from > 1e-9 + pl.time.monotonic(), up)))
    assert pl.start(3) and not pl.start(3)
    pl._THREAD[0].join(5)
    assert ran == [(True, pl._cuda_up)] and pl._THREAD[0].daemon and pl._THREAD[0].name == "formhp-pin-lock"
