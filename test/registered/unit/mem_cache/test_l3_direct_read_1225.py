# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (L3-DIRECT): the disk store is read past the page cache, as the store of the Mistral models is -- and never gives another byte, another status or a page less than the buffered read.

* pages of any length, extents at odd places, targets at odd addresses, files that end inside a block, are missing or too short: byte for byte and status for status the buffered read;
* a filesystem that refuses O_DIRECT, one that refuses a read, a read that ends early or comes in pieces (a C stand-in for ``pread``): the page comes the buffered way and is not counted as direct;
* the store's fill and the index pages go this way, the switches turn it while the server runs, the log counts.
"""
from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import random
import shutil
import subprocess
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.storage.file import pageio
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
B = 4096


def _other(name):
    spec = importlib.util.spec_from_file_location("_d_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _direct_here(d):
    p = os.path.join(d, "probe")
    with open(p, "wb") as f:
        f.write(b"x" * B)
    try:
        os.close(os.open(p, os.O_RDONLY | os.O_DIRECT))
        return True
    except OSError:
        return False
    finally:
        os.unlink(p)


@pytest.fixture
def disk(tmp_path):
    """A directory whose filesystem takes O_DIRECT."""
    for d in (str(tmp_path), "/var/tmp", os.getcwd()):
        if os.access(d, os.W_OK):
            t = tempfile.mkdtemp(prefix="l3direct", dir=d)
            if _direct_here(t):
                yield t
                shutil.rmtree(t)
                return
            shutil.rmtree(t)
    pytest.skip("NOT RUN: no filesystem here takes O_DIRECT")


def _pio():
    pio = pageio.load()
    assert pio is not None and pio.has_read_mt and pio._has_read_direct
    return pio


def _write(d, name, data):
    p = os.path.join(d, name)
    with open(p, "wb") as f:
        f.write(data)
    return p


def _case(d, rng, n=60):
    """Files, demanded sizes and extents of a batch: whole pages, odd ones, wrong ones."""
    paths, totals, exts = [], [], []
    for i in range(n):
        size = rng.choice([B, 2 * B, 5 * B, rng.randrange(1, 9 * B), rng.randrange(1, B), 0])
        what = rng.random()
        p = _write(d, f"f{i}", rng.randbytes(size)) if what > 0.06 else os.path.join(d, f"no{i}")
        paths.append(p)
        totals.append(-1 if rng.random() < 0.1 else size + (rng.random() < 0.05))
        e = []
        for _ in range(rng.randrange(1, 5)):
            off = rng.choice([0, B * rng.randrange(0, 5), rng.randrange(0, max(1, size))])
            top = max(0, size - off) + (rng.randrange(1, 50) if rng.random() < 0.04 else 0)          # now and then behind the end
            e.append((off, rng.choice([top, min(top, B), rng.randrange(0, top + 1)])))
        exts.append(tuple(e))
    return paths, totals, exts


def _read(pio, case, direct, threads, odd, went=None):
    paths, totals, exts = case
    lens = [sum(n for _o, n in e) for e in exts]
    raw = np.full(sum(lens) + (len(lens) + 2) * (2 * B), 0xEE, dtype=np.uint8)
    at, ptrs = -int(raw.ctypes.data) % B, []
    for i, n in enumerate(lens):
        ptrs.append(int(raw.ctypes.data) + at + (odd[i] if odd else 0))
        at += (n + 2 * B - 1) // B * B
    st = pio.read_pages_mt(paths, totals, exts, ptrs, False, threads, direct=direct, went_direct=went)
    base = int(raw.ctypes.data)
    return st, [bytes(raw[p - base: p - base + n]) if s == 0 else None for p, n, s in zip(ptrs, lens, st)], raw, ptrs, lens


@pytest.mark.parametrize("seed", range(12))
def test_the_same_bytes_and_the_same_statuses(disk, seed):
    rng = random.Random(seed)
    case = _case(disk, rng)
    odd = [rng.choice([0, 0, 1, 64, 511, 4095]) for _ in case[0]]
    went = []
    a = _read(_pio(), case, False, 7, odd)
    b = _read(_pio(), case, True, 7, odd, went)
    assert a[0] == b[0] and a[1] == b[1] and {0, 1, 3} <= set(a[0]) | {3}
    assert [w for w, s in zip(went, b[0]) if s == 0].count(True) == b[0].count(0) > 30, "every page that could come, came directly"
    assert not any(w for w, s in zip(went, b[0]) if s != 0)
    raw, ptrs, lens, base = b[2], b[3], b[4], int(b[2].ctypes.data)              # nothing beside a target was touched
    keep = np.ones(len(raw), dtype=bool)
    for p, n in zip(ptrs, lens):
        keep[p - base: p - base + n] = False
    assert bool((raw[keep] == 0xEE).all())


def test_a_page_larger_than_the_reader_s_buffer(disk):
    data = random.Random(3).randbytes((9 << 20) + 77)
    p = _write(disk, "big", data)
    for off, n, odd in ((0, len(data), 0), (5, len(data) - 5, 3), (B, 8 << 20, 0), ((4 << 20) - 1, (4 << 20) + 2, 8)):
        went = []
        st, out, *_ = _read(_pio(), ([p], [len(data)], [((off, n),)]), True, 1, [odd], went)
        assert st == [0] and out[0] == data[off: off + n] and went == [True]


@pytest.mark.parametrize("touch", [False, True])
def test_the_age_of_a_page_that_was_read(disk, touch):
    """The eviction goes by it: a page read for a conversation is young again."""
    data = random.Random(8).randbytes(3 * B)
    paths = [_write(disk, f"t{i}", data) for i in range(3)]
    for p in paths:
        os.utime(p, (1, 1))
    bufs, went = [ctypes.create_string_buffer(3 * B) for _ in paths], []
    st = _pio().read_pages_mt(paths, [3 * B] * 3, [((0, 3 * B),)] * 3, [ctypes.addressof(b) for b in bufs], touch, 2, direct=True, went_direct=went)
    assert st == [0] * 3 and went == [True] * 3 and all(b.raw[:3 * B] == data for b in bufs)
    assert [os.stat(p).st_mtime > 1 for p in paths] == [touch] * 3


def test_a_filesystem_without_o_direct():
    """/proc takes none: the page comes all the same."""
    with pytest.raises(OSError):
        os.open("/proc/version", os.O_RDONLY | os.O_DIRECT)
    went = []
    st, out, *_ = _read(_pio(), (["/proc/version"], [-1], [((0, 6),)]), True, 1, [0], went)
    assert st == [0] and out[0] == b"Linux " and went == [False]


# ---- pread as a filesystem may answer it --------------------------------------------------------------------------------------------------------------------------------------
SHIM = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
static int mode_ = 0; static long calls_ = 0, direct_ = 0;
void shim(int m) { mode_ = m; calls_ = direct_ = 0; }
long shim_direct(void) { return direct_; }
static ssize_t shim_pread(int fd, void *b, size_t n, off_t o) {
    long c = calls_++;
    if (!(fcntl(fd, F_GETFL) & O_DIRECT)) return pread(fd, b, n, o);
    direct_++;
    if (mode_ == 1) { errno = EINVAL; return -1; }                      /* refused */
    if (mode_ == 2 && c % 3 == 2) { errno = EINVAL; return -1; }        /* refused in the middle of a page */
    if (mode_ == 3) return pread(fd, b, n > 4096 ? 4096 : n, o);        /* block by block */
    if (mode_ == 4) return c % 2 ? pread(fd, b, n, o) : (errno = EINTR, -1);
    if (mode_ == 5) return 0;                                           /* nothing, though there is something */
    if (mode_ == 6) { errno = EIO; return -1; }
    if (mode_ == 7 && (((uintptr_t)b | n | (uintptr_t)o) % 4096)) { errno = EINVAL; return -1; }        /* as XFS: whole blocks only, in memory, on the disk and in length */
    return pread(fd, b, n, o);
}
#define pread shim_pread
#include "%s"
"""


@pytest.fixture(scope="module")
def shim():
    d = tempfile.mkdtemp()
    src, so = os.path.join(d, "s.c"), os.path.join(d, "s.so")
    with open(src, "w") as f:
        f.write(SHIM.replace("%s", pageio._SRC))
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so, src], check=True)
    lib = ctypes.CDLL(so)
    lib.shim_direct.restype = ctypes.c_long
    yield pageio.PageIO(lib), lib
    shutil.rmtree(d)


@pytest.mark.parametrize("mode, came", [(0, "all"), (1, "none"), (2, "some"), (3, "all"), (4, "all"), (5, "none"), (6, "none"), (7, "all")],
                         ids=["as it is", "refused", "refused in the middle", "block by block", "interrupted", "ends at once", "an error of the device", "whole blocks only"])
def test_whatever_the_filesystem_answers_the_page_is_right(disk, shim, mode, came):
    pio, lib = shim
    rng = random.Random(mode)
    case = _case(disk, rng)
    odd = [rng.choice([0, 0, 0, 9]) for _ in case[0]]
    lib.shim(0)
    want = _read(pio, case, False, 1, odd)
    lib.shim(mode)
    went = []
    got = _read(pio, case, True, 1, odd, went)
    assert got[0] == want[0] and got[1] == want[1] and lib.shim_direct() > 0
    n = sum(w for w, s, b in zip(went, got[0], want[1]) if s == 0 and b)
    of = sum(1 for s, b in zip(got[0], want[1]) if s == 0 and b)
    assert {"all": n == of, "none": n == 0, "some": 0 < n < of}[came], (n, of)


# ---- the store ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
S = _other("test_storeread_1023")


def _fill(tmp, n=200, missing=()):
    import pathlib

    be, stems, _ = S._real_store(pathlib.Path(tmp), n, missing=missing)
    arena = S._Arena()
    out = hs.HiCacheFile.arena_fill_from_disk(be, arena, stems, S.PAGE)
    assert [o is None for o in out] == [i in missing for i in range(n)]
    assert all(int(arena.buf[s][0]) == i % 251 and int(arena.buf[s][-1]) == i % 251 for i, s in enumerate(out) if s is not None)


def test_the_fill_goes_past_the_page_cache_and_says_so(disk, caplog, monkeypatch):
    with caplog.at_level(logging.INFO):
        _fill(os.path.join(disk, "a"), missing={7})
        monkeypatch.setenv(hs.L3_READ_DIRECT_ENV, "0")
        _fill(os.path.join(disk, "b"))
    lines = [m for m in caplog.messages if "L3->L2 fill" in m]
    assert "direct=199/199" in lines[0] and "GB/s=" in lines[0] and "direct=0/200" in lines[1]
    assert not [m for m in caplog.messages if "took the page cache" in m]


def test_a_store_on_a_filesystem_that_refuses_is_named(disk, caplog, shim, monkeypatch):
    pio, lib = shim
    lib.shim(1)
    monkeypatch.setattr(pageio, "load", lambda: pio)
    monkeypatch.setattr(hs, "_BUFFERED_N", [0])
    with caplog.at_level(logging.INFO):
        for k in range(6):
            _fill(os.path.join(disk, str(k)))
    said = [r for r in caplog.records if "took the page cache" in r.getMessage()]
    assert len(said) == 4 and said[0].levelno == logging.WARNING and "200 of 200 reads" in said[0].getMessage() and hs.L3_READ_DIRECT_ENV + "=0" in said[0].getMessage()


def test_the_index_pages_are_shared_out_among_the_readers(disk, monkeypatch):
    pio, calls = _pio(), []
    real_mt, real = pio.read_pages_mt, pio.read_pages
    monkeypatch.setattr(pio, "read_pages_mt", lambda *a, **k: (calls.append(("mt", a[5], k["direct"])), real_mt(*a, **k))[1])
    monkeypatch.setattr(pio, "read_pages", lambda *a: (calls.append(("one", 1, False)), real(*a))[1])
    rng = random.Random(1)
    paths, totals, exts = _case(disk, rng)
    lens = [sum(n for _o, n in e) for e in exts]

    def go(n):
        bufs = [ctypes.create_string_buffer(max(1, x)) for x in lens[:n]]
        st = hs._read_windows(pio, paths[:n], totals[:n], exts[:n], [ctypes.addressof(b) for b in bufs], False)
        return list(st), [b.raw[:x] if s == 0 else None for b, x, s in zip(bufs, lens, st)]

    want = go(3)[0], go(60)
    assert calls == [("one", 1, False), ("mt", 16, True)], "a handful by one reader"
    calls.clear()
    monkeypatch.setenv(hs.L3_READ_DIRECT_ENV, "0")
    monkeypatch.setenv(hs.L3_READ_THREADS_ENV, "5")
    assert go(60) == want[1]
    monkeypatch.setenv(hs.L3_READ_THREADS_ENV, "1")
    assert go(60) == want[1]
    assert calls == [("mt", 5, False), ("one", 1, False)]
    assert want[0] == want[1][0][:3]
