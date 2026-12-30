"""formhp-pledirect-1027 PLE-DIRECT: the pread workers read the PLE table O_DIRECT.

Before: every worker opened the table files ``os.O_RDONLY`` (qwen4_exp_ple_pread_worker line 372 at e763a3426), so each
row read went through the page cache (formb105 / formb45: page cache ~96 GB beside the boot). Now the files are opened
O_DIRECT, a row's aligned 4 KiB block (two at a block boundary) is read into a per-thread bounce buffer and the row
copied out; a filesystem that refuses O_DIRECT is named on stderr and read buffered. The tests run on real files in the
temp dir (ZFS on this rig: O_DIRECT supported) and on /dev/shm (tmpfs: refused).
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import contextlib
import importlib.util as _ilu
import io
import mmap
import tempfile
import types
import unittest
from array import array

import torch

from flliper.srt.environ import envs
from flliper.srt.models import qwen4_exp_ple_prefetch as pf
from flliper.srt.models import qwen4_exp_ple_pread_worker as wk
from flliper.srt.models import qwen4_exp_ple_table as pt
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

_H32 = os.path.join(os.path.dirname(__file__), "test_qwen4_exp_ple_prefetch_h32.py")
_spec = _ilu.spec_from_file_location("_h32_helpers_direct", _H32)
h32 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(h32)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _direct_ok(path):
    try:
        os.close(os.open(path, os.O_RDONLY | os.O_DIRECT))
        return True
    except OSError:
        return False


class _Files(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "t.bin")
        self.data = os.urandom(3 * wk.DIRECT_ALIGN + 1234)  # EOF off the block grid
        with open(self.path, "wb") as fh:
            fh.write(self.data)
        if not _direct_ok(self.path):
            self.skipTest(f"{self.tmp.name}: no O_DIRECT on this filesystem")

    def tearDown(self):
        self.tmp.cleanup()


class TestOpen(_Files):
    def test_direct_where_the_filesystem_takes_it(self):
        fd, direct = wk._open_table(self.path, True)
        try:
            self.assertTrue(direct)
            self.assertTrue(os.O_DIRECT & _fl(fd))
        finally:
            os.close(fd)

    def test_switch_off_opens_buffered(self):
        fd, direct = wk._open_table(self.path, False)
        try:
            self.assertFalse(direct)
            self.assertFalse(os.O_DIRECT & _fl(fd))
        finally:
            os.close(fd)

    def test_tmpfs_refusal_is_named_and_read_buffered(self):
        if not os.path.isdir("/dev/shm"):
            self.skipTest("no /dev/shm")
        with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
            p = os.path.join(d, "t.bin")
            with open(p, "wb") as fh:
                fh.write(self.data)
            if _direct_ok(p):
                self.skipTest("/dev/shm takes O_DIRECT here")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                fd, direct = wk._open_table(p, True)
            os.close(fd)
            self.assertFalse(direct)
            self.assertIn("PLE-PREAD-DIRECT refused on", err.getvalue())


def _fl(fd):
    import fcntl

    return fcntl.fcntl(fd, fcntl.F_GETFL)


class TestRowReader(_Files):
    def _reader(self, rb):
        fd, direct = wk._open_table(self.path, True)
        self.addCleanup(os.close, fd)
        self.assertTrue(direct)
        return wk._RowReader([fd], [direct], rb)

    def test_rows_on_off_and_across_the_block_grid_and_at_eof(self):
        rb = 320
        r = self._reader(rb)
        offs = [0, 100, wk.DIRECT_ALIGN - 160, wk.DIRECT_ALIGN - 1, 2 * wk.DIRECT_ALIGN + 3900,
                len(self.data) - rb]
        buf = memoryview(bytearray(rb * len(offs)))
        for i, off in enumerate(offs):
            self.assertEqual(r.row(buf, i * rb, 0, off), rb, off)
            self.assertEqual(bytes(buf[i * rb : (i + 1) * rb]), self.data[off : off + rb], off)
        r.close()

    def test_a_row_past_eof_is_a_short_read(self):
        rb = 320
        r = self._reader(rb)
        buf = memoryview(bytearray(rb))
        self.assertEqual(r.row(buf, 0, 0, len(self.data) - rb + 1), -1)
        r.close()

    def test_rows_of_one_block_cost_one_read(self):
        rb = 160
        r = self._reader(rb)
        calls = []
        real = os.preadv

        def counting(fd, bufs, off, *a):
            calls.append(off)
            return real(fd, bufs, off, *a)

        buf = memoryview(bytearray(rb * 20))
        os.preadv = counting
        try:
            for j in range(20):  # 20 x 160 B = 3200 B: all inside block 0
                self.assertEqual(r.row(buf, j * rb, 0, 200 + j * rb), rb)
        finally:
            os.preadv = real
        self.assertEqual(calls, [0])
        self.assertEqual(bytes(buf), self.data[200 : 200 + 20 * rb])
        r.close()

    def test_every_read_is_aligned(self):
        rb = 320
        r = self._reader(rb)
        seen = []
        real = os.preadv

        def checking(fd, bufs, off, *a):
            mv = bufs[0]
            addr = _addr(mv)
            seen.append((off % wk.DIRECT_ALIGN, len(mv) % wk.DIRECT_ALIGN, addr % wk.DIRECT_ALIGN))
            return real(fd, bufs, off, *a)

        buf = memoryview(bytearray(rb))
        os.preadv = checking
        try:
            for off in (7, 4000, 8191, 9000):
                r.row(buf, 0, 0, off)
        finally:
            os.preadv = real
        self.assertTrue(seen)
        self.assertEqual(set(seen), {(0, 0, 0)})
        r.close()

    def test_a_row_larger_than_a_block_is_refused(self):
        fd, _ = wk._open_table(self.path, True)
        self.addCleanup(os.close, fd)
        with self.assertRaises(ValueError):
            wk._RowReader([fd], [True], wk.DIRECT_ALIGN + 1)


def _addr(mv):
    import ctypes

    return ctypes.addressof(ctypes.c_char.from_buffer(mv))


class TestWorkersEndToEnd(CustomTestCase):
    """The pread worker PROCESSES with the switch on and off: the same bytes as the serial gather."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.table = h32._table(self.tmp.name)
        if not _direct_ok(self.table.shard_files[0]):
            self.skipTest("no O_DIRECT in the temp dir")

    def tearDown(self):
        self.tmp.cleanup()

    def test_switch_on_and_off_read_the_serial_bytes(self):
        ids = torch.randint(0, 300, (700,), generator=torch.Generator().manual_seed(9))
        outs = []
        for on in (True, False):
            with envs.FLLIPER_QWEN4_PLE_PREAD_DIRECT.override(on):
                g = pf.PlePrefetchGather(pt.PleCheckpointPreadGather(self.table, min_rows=16, workers=4),
                                         self.table, h32._identity_hasher, procs=2, threads=3)
                try:
                    out = torch.empty((ids.numel(), h32.DIM), dtype=torch.bfloat16)
                    g.gather_into(ids, out)
                    outs.append(out)
                finally:
                    g.close()
        self.assertTrue(h32._same(outs[0], outs[1]))
        self.assertTrue(h32._same(outs[0], h32._serial(self.table, ids)))

    def test_switch_is_on_by_default(self):
        self.assertTrue(envs.FLLIPER_QWEN4_PLE_PREAD_DIRECT.get())

    def test_direct_read_leaves_the_page_cache_alone(self):
        # a fresh file nobody read buffered: after the direct gather its pages are not resident (mincore)
        path = os.path.join(self.tmp.name, "cold.bin")
        size = 64 * wk.DIRECT_ALIGN
        with open(path, "wb") as fh:
            fh.write(os.urandom(size))
            fh.flush()
            os.fsync(fh.fileno())
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        if _resident(path, size) is None:
            self.skipTest("mincore unavailable")
        before = _resident(path, size)
        dfd, direct = wk._open_table(path, True)
        try:
            self.assertTrue(direct)
            r = wk._RowReader([dfd], [True], 320)
            buf = memoryview(bytearray(320))
            for k in range(0, size - 320, 997):
                self.assertEqual(r.row(buf, 0, 0, k), 320)
            r.close()
        finally:
            os.close(dfd)
        after = _resident(path, size)
        self.assertLessEqual(after, before, (before, after))


class TestNativeReader(_Files):
    """formhp-pledirect2-1027 PLE-NATIVE: basalt's reader (qwen4_exp_ple_direct_reader.cpp) through ctypes."""

    def setUp(self):
        super().setUp()
        self.so = pf.native_reader_lib()
        if self.so is None:
            self.skipTest("no compiler: PLE-NATIVE is off here")

    def _native(self, rb, cache_rows=0, qd=8):
        r = wk._NativeReader(self.so, [self.path], rb, qd, cache_rows)
        self.addCleanup(r.close)
        return r

    def _gather(self, r, offs, rb):
        buf = mmap.mmap(-1, max(4096, rb * len(offs)))
        self.addCleanup(buf.close)
        keys = array("q", [(0 << wk.KEY_SHIFT) | o if o >= 0 else -1 for o in offs])
        dst = array("q", range(len(offs)))
        rc = r.gather(wk._NativeReader.address(buf), keys, dst)
        return rc, bytes(buf[: rb * len(offs)])

    def test_rows_across_pages_eof_and_zero_rows(self):
        rb = 320
        r = self._native(rb)
        offs = [0, 100, wk.DIRECT_ALIGN - 160, wk.DIRECT_ALIGN - 1, 2 * wk.DIRECT_ALIGN + 3900, len(self.data) - rb, -1]
        rc, got = self._gather(r, offs, rb)
        self.assertEqual(rc, 0)
        for i, o in enumerate(offs):
            want = bytes(rb) if o < 0 else self.data[o : o + rb]
            self.assertEqual(got[i * rb : (i + 1) * rb], want, o)

    def test_rows_of_one_page_cost_one_read_and_the_cache_serves_repeats(self):
        rb = 160
        r = self._native(rb, cache_rows=4096)
        offs = [200 + j * rb for j in range(20)]  # all inside page 0
        rc, got = self._gather(r, offs, rb)
        self.assertEqual(rc, 0)
        self.assertEqual(got, self.data[200 : 200 + 20 * rb])
        s1 = r.stats()
        self.assertEqual((s1[0], s1[1], s1[3]), (20, 0, 1))  # 20 rows, no hit, ONE page read
        rc, got2 = self._gather(r, offs, rb)
        self.assertEqual((rc, got2), (0, got))
        s2 = r.stats()
        self.assertEqual((s2[1] - s1[1], s2[3] - s1[3]), (20, 0))  # every row from the cache, no read

    def test_a_row_past_eof_is_an_error_not_bytes(self):
        r = self._native(320)
        rc, _ = self._gather(r, [len(self.data) - 100], 320)
        self.assertNotEqual(rc, 0)

    def test_workers_read_through_the_native_reader(self):
        with tempfile.TemporaryDirectory() as d:
            table = h32._table(d)
            if not _direct_ok(table.shard_files[0]):
                self.skipTest("no O_DIRECT in the temp dir")
            ids = torch.randint(0, 300, (900,), generator=torch.Generator().manual_seed(4))
            err = io.StringIO()
            g = pf.PlePrefetchGather(pt.PleCheckpointPreadGather(table, min_rows=16, workers=4), table,
                                     h32._identity_hasher, procs=2, threads=3)
            try:
                out = torch.empty((ids.numel(), h32.DIM), dtype=torch.bfloat16)
                g.gather_into(ids, out)
            finally:
                g.close()
            self.assertTrue(h32._same(out, h32._serial(table, ids)))
            del err

    def test_a_missing_library_falls_back_to_the_python_reader(self):
        with self.assertRaises(OSError):
            wk._NativeReader(os.path.join(self.tmp.name, "nope.so"), [self.path], 320, 4, 0)


class TestStreamWake(CustomTestCase):
    """formhp-plewake-1027 PLE-WAKE: the round announcement rides the GPU stream (a native host function writes it into
    the workers' pipes after the mailbox copies landed) -- byte-identical to ``ping``; refused -> the post pings itself."""

    class _Lib:
        def __init__(self, rc):
            self.rc, self.calls = rc, []

        def ple_dr_post_note(self, stream, fds, nfds, msg, n):
            self.calls.append((stream.value, [fds[i] for i in range(nfds)], bytes(msg[:n]) if isinstance(msg, bytes) else msg))
            return self.rc

    def _procs(self):
        p = pf.PlePreadProcs.__new__(pf.PlePreadProcs)
        p._procs = [types.SimpleNamespace(stdin=types.SimpleNamespace(fileno=lambda i=i: 40 + i)) for i in range(3)]
        p._sent = []
        p._send = lambda i, kind, seq, slot, n, arg, payload=None: p._sent.append(
            (i, pf._REQ.pack(kind, seq, slot, n, arg)))
        return p

    def test_the_stream_note_is_the_ping_message_to_every_worker(self):
        lib = self._Lib(0)
        p = self._procs()
        old = list(pf._NOTE_LIB)
        pf._NOTE_LIB[:] = [lib]
        try:
            self.assertTrue(p.ping_on_stream(0xABC, 0, 1, 77, 5, 4, 3))
            p.ping(0, 1, 77, 5, 4, 3)
        finally:
            pf._NOTE_LIB[:] = old
        (stream, fds, msg), = lib.calls
        self.assertEqual((stream, fds), (0xABC, [40, 41, 42]))
        self.assertEqual({m for _i, m in p._sent}, {msg})  # the same 28 bytes ping writes, to the same workers
        self.assertEqual([i for i, _m in p._sent], [0, 1, 2])

    def test_a_refused_note_or_no_stream_is_not_posted(self):
        p = self._procs()
        old = list(pf._NOTE_LIB)
        try:
            pf._NOTE_LIB[:] = [self._Lib(5)]   # EIO: e.g. a capturing stream
            self.assertFalse(p.ping_on_stream(0xABC, 0, 0, 1, 1, 4))
            pf._NOTE_LIB[:] = [None]           # no library
            self.assertFalse(p.ping_on_stream(0xABC, 0, 0, 1, 1, 4))
            pf._NOTE_LIB[:] = [self._Lib(0)]
            self.assertFalse(p.ping_on_stream(0, 0, 0, 1, 1, 4))  # no stream (CPU tensors)
        finally:
            pf._NOTE_LIB[:] = old

    def test_the_switch_is_on_by_default(self):
        self.assertTrue(envs.FLLIPER_QWEN4_PLE_STREAM_WAKE.get())


def _resident(path, size):
    """Resident pages of ``path`` (mincore over a read-only mapping); None when unavailable."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fd = os.open(path, os.O_RDONLY)
        try:
            # a private (copy-on-write) mapping: writable for ctypes, never written, so mincore reports the file pages
            m = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
        finally:
            os.close(fd)
        try:
            n = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * n)()
            arr = (ctypes.c_char * size).from_buffer(m)
            try:
                if libc.mincore(ctypes.c_void_p(ctypes.addressof(arr)), ctypes.c_size_t(size), vec) != 0:
                    return None
            finally:
                del arr
            return sum(v & 1 for v in vec)
        finally:
            m.close()
    except (OSError, AttributeError, ValueError, TypeError):
        return None


if __name__ == "__main__":
    unittest.main()
