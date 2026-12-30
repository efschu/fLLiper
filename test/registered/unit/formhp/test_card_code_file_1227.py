"""srt/card_code_file.py: the cards' programs in this process's memory become a file mapping -- the same bytes at the same address, writable, and the C library may do with the block what it likes."""

import ctypes
import mmap
import os
import random
import re
import struct
import threading
import time

import pytest

from flliper.srt import card_code_file as F

C = ctypes.CDLL(None)
for name in ("malloc", "calloc", "realloc", "aligned_alloc"):
    getattr(C, name).restype = ctypes.c_void_p
C.malloc.argtypes, C.calloc.argtypes, C.aligned_alloc.argtypes = [ctypes.c_size_t], [ctypes.c_size_t] * 2, [ctypes.c_size_t] * 2
C.realloc.argtypes, C.free.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p]


def program(size, seed=0, machine=190, whole=True):
    """An ELF image: header, two sections, the section table at its end."""
    body = bytearray(random.Random(seed).randbytes(size))
    shoff = size - 3 * 64
    body[:64] = b"\x7fELF\x02\x01\x01\x41\x08" + bytes(7) + struct.pack("<HHIQQQIHHHHHH", 2, machine, 1, 0, 0, shoff, 0, 64, 56, 0, 64, 3, 1)
    for i, (kind, at, n) in enumerate(((0, 0, 0), (3, 64, 512), (1, 1024, shoff - 1024 if whole else size))):
        body[shoff + i * 64:shoff + (i + 1) * 64] = struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, at, n, 0, 0, 1, 0)
    return bytes(body)


def put(img, shift=0, alloc=C.malloc):
    p = alloc(len(img) + shift + 64)
    ctypes.memmove(p + shift, img, len(img))
    return p, p + shift


def mapped(a):
    """The mapping an address lies in: (start, end, inode)."""
    for z in open("/proc/self/maps"):
        w = z.split()
        x, y = (int(v, 16) for v in w[0].split("-"))
        if x <= a < y:
            return x, y, int(w[4])


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv(F.DIR_ENV, str(tmp_path))
    monkeypatch.setattr(F, "_file_system", lambda dev: "ext4")          # (the test box may have its temporary directory in memory)
    monkeypatch.setattr(F, "QUIET_S", 0.05)
    yield
    if F._FILE:                                                          # a rank does this once; here the freed blocks go back to plain memory for the next test
        ino, ranges, lib = os.fstat(F._FILE[0]).st_ino, [], F._libc()
        with open("/proc/self/maps") as f:
            for z in f:
                w = z.split()
                if int(w[4]) == ino:
                    ranges.append([int(x, 16) for x in w[0].split("-")])
        # The copy lies outside the C heap, and nothing is allocated between its two ends: a block of its own can be cut out of the very range that is replaced (a freed program) and is lost with it.
        aside = mmap.mmap(-1, max((y - x for x, y in ranges), default=1))
        at = ctypes.addressof(ctypes.c_char.from_buffer(aside))
        for x, y in ranges:
            ctypes.memmove(at, x, y - x)
            assert lib.mmap(x, y - x, 3, 0x32, -1, 0) == x                                            # MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED
            ctypes.memmove(x, at, y - x)
    for fd in F._FILE:
        os.close(fd)
    F._FILE.clear()
    F._MOVED.clear()
    F._END[0] = 0


def test_whole_programs_are_found_wherever_they_lie_and_nothing_else():
    good = [put(program(700_001, 1)), put(program(700_001, 1), 8), put(program(1_500_000, 2), 128), put(program(3_000_000, 3), 24)]
    arena = []
    t = threading.Thread(target=lambda: arena.append(put(program(400_000, 4))))         # another arena of the C library
    t.start()
    t.join()
    bad = [put(program(900_000, 5, machine=62)), put(program(900_000, 6, whole=False)), put(program(900_000, 7)[:500_000]), put(program(100_000, 8))]     # the processor's, torn, cut off, small
    mem = F._Self()
    got = F.find_images(mem, True)
    mem.close()
    want = {(a, n) for (_, a), n in zip(good + arena, (700_001, 700_001, 1_500_000, 3_000_000, 400_000))}
    assert want <= set(got) and not {a for _, a in bad} & {a for a, _ in got}
    for p, _ in good + arena + bad:
        C.free(p)


def test_the_bytes_stay_and_the_memory_goes():
    imgs = [program(6_000_000 + 4096 * i + i, 10 + i) for i in range(5)]
    at = [put(m, 8 * (i % 3)) for i, m in enumerate(imgs)]
    before = F._own_mib()
    n, size = F.run()
    assert n >= 5 and size >= 5 * 5_990_000 and before - F._own_mib() > 25                            # 28.6 MiB of programs
    assert F.back_mib() < 1.0
    ctypes.string_at(at[3][1] + 8192, 3_000_000)
    assert 2.5 < F.back_mib() < 4.0                                                                   # what somebody reads again is seen
    for (_, a), m in zip(at, imgs):
        assert mapped(a + 100_000)[2] != 0 and ctypes.string_at(a, len(m)) == m
    assert F.run() == (0, 0)                                                                          # they are not found twice
    p, a = at[2]
    ctypes.memmove(a + 50_000, b"changed", 7)                                                         # a private copy of the page
    assert ctypes.string_at(a, len(imgs[2])) == imgs[2][:50_000] + b"changed" + imgs[2][50_007:]
    assert all(ctypes.string_at(x, len(m)) == m for i, ((_, x), m) in enumerate(zip(at, imgs)) if i != 2)
    pid = os.fork()
    if pid == 0:
        os._exit(0 if ctypes.string_at(at[0][1], len(imgs[0])) == imgs[0] else 1)
    assert os.waitpid(pid, 0)[1] == 0
    q = C.realloc(at[1][0], len(imgs[1]) * 2)                                                         # the C library moves it, or makes it longer
    assert ctypes.string_at(q + 8, len(imgs[1])) == imgs[1]
    ctypes.memset(q, 7, len(imgs[1]) * 2)
    for x in (q, *(p for i, (p, _) in enumerate(at) if i != 1)):
        C.free(x)
    z = [C.calloc(1, 6_000_000) for _ in range(6)]                                                    # the same addresses again, perhaps: empty
    assert all(ctypes.string_at(x, 6_000_000) == bytes(6_000_000) for x in z)
    for x in z:
        C.free(x)


def test_what_changed_between_the_two_looks_stays_memory():
    m = program(2_000_000, 30)
    p, a = put(m)
    t = threading.Timer(0.2, lambda: ctypes.memmove(a + 1_000_000, b"later", 5))
    t.start()
    n, size = F.move([(a, len(m))], quiet_s=0.4)
    assert n == 0 and size < 1_000_000 and mapped(a + 1_000_000)[2] == 0
    assert ctypes.string_at(a, len(m)) == m[:1_000_000] + b"later" + m[1_000_005:]
    C.free(p)


def test_readers_never_see_anything_else():
    """Threads that read the addresses while they are switched get the bytes, always."""
    m = program(12_000_000, 34)
    p, a = put(m)
    end, bad, reads = threading.Event(), [], [0]

    def read(at):
        want = m[at:at + 65536]
        while not end.is_set():
            reads[0] += 1
            if ctypes.string_at(a + at, 65536) != want:
                bad.append(at)

    ts = [threading.Thread(target=read, args=(200_000 + 2_300_000 * i,)) for i in range(5)]
    for t in ts:
        t.start()
    try:
        n, size = F.move([(a, len(m))], quiet_s=0.05)
    finally:
        end.set()
        for t in ts:
            t.join()
    assert (n, bad) == (1, []) and size > 11_900_000 and reads[0] > 50
    F.check()
    C.free(p)


def test_a_file_that_lies_does_no_harm(monkeypatch):
    """Where the file does not hold what the memory held, the memory stays."""
    m = program(2_000_000, 31)
    p, a = put(m)
    true = os.pwrite
    monkeypatch.setattr(F.os, "pwrite", lambda fd, v, o: true(fd, bytes(v)[:1_000_000] + bytes(len(v) - 1_000_000), o))
    n, size = F.move([(a, len(m))], quiet_s=0.0)
    F.check()
    assert n == 0 and 0 < size < 1_000_000 and mapped(a + 100_000)[2] != 0 and mapped(a + 1_500_000)[2] == 0
    assert ctypes.string_at(a, len(m)) == m
    C.free(p)


def test_no_room_no_directory_no_disk(monkeypatch, tmp_path, caplog):
    m = program(2_000_000, 32)
    p, a = put(m)
    monkeypatch.setenv(F.DIR_ENV, str(tmp_path / "missing"))
    assert F.run() is None and "stay in the memory" in caplog.text
    monkeypatch.setenv(F.DIR_ENV, str(tmp_path))
    monkeypatch.setattr(F, "_file_system", lambda dev: "tmpfs")
    assert F.run() is None and "memory itself" in caplog.text
    assert mapped(a + 1_000_000)[2] == 0 and ctypes.string_at(a, len(m)) == m
    monkeypatch.setenv(F.ENV, "0")
    assert F.after_boot() is False
    C.free(p)


def test_a_doubt_ends_the_rank_before_it_says_ready(monkeypatch):
    """What cannot be undone is not hidden: a mapping that is not where it should be, or a switch the kernel refused half way, is an error of its own -- everything else is a line in the log."""
    m = program(2_000_000, 35)
    p, a = put(m)
    monkeypatch.setattr(F, "_driver_here", lambda: True)
    true = F._libc

    class Lib:
        memcmp = true().memcmp

        def mmap(self, *args):
            return 0

    monkeypatch.setattr(F, "_libc", Lib)
    with pytest.raises(F.CardCodeError, match="mmap"):
        F.after_boot()
    monkeypatch.setattr(F, "_libc", true)
    assert ctypes.string_at(a, len(m)) == m
    n, size = F.move([(a, len(m))], quiet_s=0.0)
    F.check()
    F._MOVED[-1] = F._MOVED[-1]._replace(offset=F._MOVED[-1].offset + 4096)
    with pytest.raises(F.CardCodeError, match="do not show"):
        F.check()
    F._MOVED[-1] = F._MOVED[-1]._replace(offset=F._MOVED[-1].offset - 4096, size=F._MOVED[-1].size + 8 * 4096)
    with pytest.raises(F.CardCodeError, match="do not show"):
        F.check()
    assert ctypes.string_at(a, len(m)) == m
    C.free(p)


def test_once_and_only_with_a_driver(monkeypatch, caplog):
    ran = []
    monkeypatch.setattr(F, "run", lambda: ran.append(1) or (0, 0))
    monkeypatch.setattr(F, "NOTE_S", 0.01)
    monkeypatch.setattr(F, "_driver_here", lambda: False)
    assert F.after_boot() is False and ran == []
    monkeypatch.setattr(F, "_driver_here", lambda: True)
    with caplog.at_level("INFO"):
        assert F.after_boot() is True and ran == [1]
        time.sleep(0.1)
    assert ran == [1] and "have been read again" in caplog.text


def test_the_check_for_the_cards_finds_what_it_should(monkeypatch):
    """srt/card_code_check on the CPU, with an image that stands for the driver's: it passes, and a kernel that calculates something else after the move does not."""
    import torch

    from flliper.srt import card_code_check as K
    from flliper.srt import rank_template_check as R

    monkeypatch.setattr(R, "expert", lambda torch, behind, dev: (torch.ones(3), 0.0))
    p, a = put(program(2_000_000, 36))
    text = K.one(False, "cpu")
    assert text.startswith("ok, ") and "8 of 8 kernels equal bit for bit" in text and mapped(a + 1_000_000)[2] != 0
    q, _ = put(program(2_000_000, 37))
    n = iter(range(100))
    monkeypatch.setattr(R, "expert", lambda torch, behind, dev: (torch.ones(3) + (next(n) >= 2), 0.0))
    with pytest.raises(RuntimeError, match="expert: other bits after the move"):
        K.one(False, "cpu")
    with pytest.raises(RuntimeError, match="no program of the card found"):
        K.one(False, "cpu")
    C.free(p)
    C.free(q)


def test_every_rank_does_it_before_it_says_ready():
    src = open(os.path.join(os.path.dirname(F.__file__), "managers", "scheduler.py"), encoding="utf-8").read()
    a, b = src.index("card_code_file.after_boot()"), src.index("pipe_writer.send(scheduler.get_init_info())")
    assert 0 < b - a < 300 and len(re.findall(r"card_code_file\.after_boot\(\)", src)) == 1
