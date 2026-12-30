"""fnFL2 H32: the PLE pread gather's worker PROCESS (stdlib only, run as a script).

Started by :class:`flliper.srt.models.qwen4_exp_ple_prefetch.PlePreadProcs` as
``python -I -S <this file>`` -- no site-packages, no torch, no flliper import --
so its RSS is the interpreter's and its GIL is its own. Why a process and not a
thread: the pread gather is one Python ``preadv`` per row, and 32 threads of it
in the scheduler process starve the scheduler thread of the GIL. Measured on
this rig (desk, 24.09., 262144 rows x 320 B, ARC-warm, 32 threads): a torch-op
loop of 20000 small ops takes 0.054 s alone and 1.495 s while the threaded
gather runs beside it (x28); with the same gather in a child process it takes
0.060 s. A gather overlapped with the forward therefore has to leave the
process.

Protocol (little endian, over stdin/stdout pipes):

* start: ``<I`` length + JSON ``{"files": [...], "slot_fds": [...],
  "row_bytes": int, "threads": int, "delay_s": float, "direct": bool, ...}``;
  reply ``<I`` 0x504C4531. ``direct`` (formhp-pledirect-1027): the table files
  are read O_DIRECT through a per-thread aligned bounce buffer -- no row of the
  table enters the page cache; only the index lives in system RAM.
* request: ``<IQIIQ`` (kind, seq, slot, n, arg) + payload.
  - kind 1 GATHER: payload = n x int64 destination rows, then n x int64 keys;
    key = (file index << 48) | byte offset, key < 0 = a zero row. Every row is
    ``row_bytes`` bytes, written at ``dest * row_bytes`` of slot ``slot``.
    ``arg`` > 0 = rows per thread task (fnFL2 H40), 0 = the default split.
  - kind 2 MAP: (re)map slot ``slot`` at ``arg`` bytes (the owner has already
    sized the memfd with ftruncate).
  - kind 3 QUIT.
  - kind 4 AUTO (fnFL2 H73): payload = ``n`` bytes of JSON, this worker's
    share of the decode stage in slot ``slot`` that it fills ON ITS OWN
    (:class:`AutoStage`): layout offsets, its index among the workers, the
    n-gram hash constants and the shard -> (file, offset) map.
  - kind 5 ROUND (fnFL2 H73): "the device posts round ``seq`` into the
    mailbox of part ``arg >> 32`` (0 = the verify round, 1 = the next round's
    bonus rows)"; ``n`` = requests, ``arg & 0xFFFF`` = tokens per request in
    the mailbox, ``(arg >> 16) & 0xFFFF`` = the verify width (bonus part).
    NO reply: the owner never waits on a round.
* reply to every request but ROUND: ``<QiId`` (seq, status, rows, seconds);
  status 0 = ok, otherwise an errno-like code (-1 = short read).

EOF on stdin (the owner died) ends the process.
"""

import json
import mmap
import os
import struct
import sys
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor

REQ = struct.Struct("<IQIIQ")
REP = struct.Struct("<QiId")
HELLO = 0x504C4531
KIND_GATHER = 1
KIND_MAP = 2
KIND_QUIT = 3
#: fnFL2 H73: configure / announce the autonomous decode stage (AutoStage)
KIND_AUTO = 4
KIND_ROUND = 5
PART_VERIFY = 0
PART_BONUS = 1
KEY_SHIFT = 48
KEY_MASK = (1 << KEY_SHIFT) - 1
_MASK64 = (1 << 64) - 1
_SIGN64 = 1 << 63
#: fnFL2 H73: int64 words per worker in the stage's stats block, and their meaning
STATS_WORDS = 16
(ST_LAST, ST_ROUNDS, ST_READ, ST_STAGE_NS, ST_STAGE_MAX_NS, ST_POLL_NS, ST_REUSED,
 ST_MISSED, ST_ERRORS, ST_BONUS_ROUNDS, ST_BONUS_READ) = range(11)
_PR_SET_TIMERSLACK = 29


def _read_exact(fd, n):
    parts = []
    while n:
        b = os.read(fd, min(n, 1 << 20))
        if not b:
            return None
        parts.append(b)
        n -= len(b)
    return b"".join(parts)


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        k = os.write(fd, view)
        view = view[k:]


#: formhp-pleahead-1027 PLE-QD: a task of at least this many rows announces its pages first (decode-sized tasks of
#: tens of rows read exactly as before)
WILLNEED_MIN_ROWS = 64
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _willneed(rb, fds, keys, lo, hi):
    """formhp-pleahead-1027 PLE-QD: POSIX_FADV_WILLNEED for every page rows ``lo..hi`` touch (keys sorted by the owner:
    one call per new page). The kernel queues the reads and returns; the preads after it then wait on pages already in
    flight -- the device sees the task's whole page set at once instead of one read per thread. Best effort: an fadvise
    that fails changes nothing but the queue depth."""
    last_f, last_p = -1, -1
    mask = ~(_PAGE - 1)
    for j in range(lo, hi):
        k = keys[j]
        if k < 0:
            continue
        f = k >> KEY_SHIFT
        off = k & KEY_MASK
        p0 = off & mask
        p1 = (off + rb - 1) & mask
        if f == last_f and p0 <= last_p:
            if p1 <= last_p:
                continue
            p0 = last_p + _PAGE
        try:
            os.posix_fadvise(fds[f], p0, p1 - p0 + _PAGE, os.POSIX_FADV_WILLNEED)
        except OSError:
            return
        last_f, last_p = f, p1


#: formhp-pledirect-1027 PLE-DIRECT: O_DIRECT alignment of offset, length and buffer address (OpenZFS 2.3 / XFS on
#: this rig; the same constant as ``vision_rank_stage.DIRECT_ALIGN``), and the per-thread bounce buffer (a row of
#: <= 4 KiB spans at most two blocks)
DIRECT_ALIGN = 4096
_BOUNCE_BYTES = 2 * DIRECT_ALIGN


def _open_table(path, direct):
    """(fd, is_direct). O_DIRECT first, so
    the table's rows never enter the page cache; a filesystem that refuses it (tmpfs: EINVAL) falls back to a buffered
    fd, NAMED on stderr (the boot log) -- never silent."""
    flag = getattr(os, "O_DIRECT", 0)
    if direct and flag:
        try:
            return os.open(path, os.O_RDONLY | flag), True
        except OSError as exc:
            if exc.errno not in (22, 95):  # EINVAL / EOPNOTSUPP
                raise
            sys.stderr.write(
                f"PLE-PREAD-DIRECT refused on {path} ({exc}) -- this worker reads it BUFFERED (page cache)\n"
            )
    return os.open(path, os.O_RDONLY), False


class _RowReader:
    """formhp-pledirect-1027 PLE-DIRECT: one table row into ``buf[d : d + rb]``. On a buffered fd a plain ``preadv``
    (as before); on an O_DIRECT fd the aligned block(s) around the row go into this thread's bounce buffer (an
    anonymous mmap: page-aligned) and the row is copied out of it. The last block read is kept per thread, so rows the
    owner sorted into one block cost one read."""

    def __init__(self, fds, direct, rb):
        self.fds = fds
        self.direct = list(direct)
        self.rb = int(rb)
        self.any_direct = any(self.direct)
        if self.any_direct and self.rb > DIRECT_ALIGN:
            raise ValueError(f"PLE-DIRECT: row of {self.rb} B exceeds one {DIRECT_ALIGN} B block")
        self._tls = threading.local()

    def _bounce(self):
        t = self._tls
        if getattr(t, "mv", None) is None:
            t.map = mmap.mmap(-1, _BOUNCE_BYTES)
            t.mv = memoryview(t.map)
            t.key = None  # (file, block start, bytes valid)
        return t

    def row(self, buf, d, f, off):
        rb = self.rb
        if not self.direct[f]:
            return os.preadv(self.fds[f], [buf[d : d + rb]], off)
        t = self._bounce()
        a = off & ~(DIRECT_ALIGN - 1)
        key = t.key
        if key is None or key[0] != f or key[1] != a or key[2] < off - a + rb:
            b = (off + rb + DIRECT_ALIGN - 1) & ~(DIRECT_ALIGN - 1)
            t.key = None
            got = os.preadv(self.fds[f], [t.mv[: b - a]], a)
            if got < off - a + rb:
                return got if got < 0 else -1
            t.key = key = (f, a, got)
        s = off - a
        buf[d : d + rb] = t.mv[s : s + rb]
        return rb

    def close(self):
        """Only the calling thread's bounce buffer (the others go with their threads)."""
        t = self._tls
        if getattr(t, "mv", None) is not None:
            t.mv.release()
            t.map.close()
            t.mv = None


class _NativeReader:
    """formhp-pledirect2-1027 PLE-NATIVE: basalt's table reader (qwen4_exp_ple_direct_reader.cpp, MIT) through ctypes --
    O_DIRECT page reads on a pool of native threads (queue depth ``qd``), pages deduplicated, a bounded row cache.
    ctypes drops the GIL for the call. One call per gather / per auto-stage round, never one per row."""

    def __init__(self, so_path, paths, rb, qd, cache_rows):
        import ctypes

        self._ct = ctypes
        lib = ctypes.CDLL(so_path)
        lib.ple_dr_open.restype = ctypes.c_void_p
        lib.ple_dr_open.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_uint32, ctypes.c_int,
                                    ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
        lib.ple_dr_gather.restype = ctypes.c_int
        lib.ple_dr_gather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.ple_dr_close.argtypes = [ctypes.c_void_p]
        lib.ple_dr_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        arr = (ctypes.c_char_p * len(paths))(*[p.encode() for p in paths])
        err = ctypes.c_int(0)
        h = lib.ple_dr_open(arr, len(paths), int(rb), int(qd), int(cache_rows), ctypes.byref(err))
        if not h:
            raise OSError(err.value or 5, f"ple_dr_open failed on {paths[:1]}")
        self._lib, self._h, self.rb, self.qd, self.cache_rows = lib, h, int(rb), int(qd), int(cache_rows)

    @staticmethod
    def address(mm):
        """The base address of a writable mapping (the ctypes view is dropped at once: no buffer export stays)."""
        import ctypes

        c = ctypes.c_char.from_buffer(mm)
        a = ctypes.addressof(c)
        del c
        return a

    def gather(self, base_addr, keys, dst_rows):
        """keys / dst_rows: array('q'); row j -> base_addr + dst_rows[j] * row_bytes. Returns 0 or an errno."""
        n = len(keys)
        if n == 0:
            return 0
        kp, _ = keys.buffer_info()
        dp, _ = dst_rows.buffer_info()
        return int(self._lib.ple_dr_gather(self._h, kp, dp, n, base_addr))

    def stats(self):
        out = (self._ct.c_uint64 * 8)()
        self._lib.ple_dr_stats(self._h, out)
        return list(out)

    def close(self):
        if self._h:
            self._lib.ple_dr_close(self._h)
            self._h = None


def _read_rows(buf, rb, fds, dest, keys, lo, hi, zero, willneed=False, reader=None):
    if willneed and hi - lo >= WILLNEED_MIN_ROWS:
        _willneed(rb, fds, keys, lo, hi)
    for j in range(lo, hi):
        k = keys[j]
        d = dest[j] * rb
        if k < 0:
            buf[d : d + rb] = zero
            continue
        if reader is None:
            got = os.preadv(fds[k >> KEY_SHIFT], [buf[d : d + rb]], k & KEY_MASK)
        else:
            got = reader.row(buf, d, k >> KEY_SHIFT, k & KEY_MASK)
        if got != rb:
            return -1
    return 0


def _wrap64(x):
    """int64 two's-complement wrap-around (torch's int64 multiply)."""
    x &= _MASK64
    return x - (1 << 64) if x & _SIGN64 else x


def row_ids(rows, mult, sizes, offsets, hpn, n, eos):
    """fnFL2 H73: ``ple_verify_row_ids`` of ``qwen4_exp_ple_decode_pread``, stdlib
    only (this process imports neither torch nor flliper): ``[history (n-1) |
    tokens]`` per request -> the gather's row ids, token-major, bigram heads
    then trigram heads per token. The desk tests hold it equal to the model's
    ``_hash_contexts``."""
    out = []
    for row in rows:
        for j in range(len(row) - n + 1):
            i = j + n - 1
            shifted = [row[i]]
            broken = False
            for s in range(1, n):
                v = row[i - s]
                if broken or v == eos:
                    broken = True
                    v = eos
                shifted.append(v)
            for ngram in range(2, n + 1):
                mix = _wrap64(shifted[0] * mult[0])
                for pos in range(1, ngram):
                    mix ^= _wrap64(shifted[pos] * mult[pos])
                start = (ngram - 2) * hpn
                for h in range(start, start + hpn):
                    out.append(mix % sizes[h] + offsets[h])
    return out


def _token_mixes(vals, base, i, mult, n, eos):
    """formhp-plecpu-1027: the n-gram mixes of ONE token -- ``vals[base + i]`` is its window's last position, the window
    reaches ``n - 1`` back inside the request's row (``base`` = the row's start). ``out[g]`` is the mix of the
    ``(g + 2)``-gram: the XOR of the shifted positions' products, taken incrementally (``mix_g = mix_(g-1) ^ product``),
    value for value what :func:`row_ids` builds per n-gram."""
    shifted = [vals[base + i]]
    broken = False
    for s in range(1, n):
        v = vals[base + i - s]
        if broken or v == eos:
            broken = True
            v = eos
        shifted.append(v)
    mix = _wrap64(shifted[0] * mult[0])
    out = []
    for pos in range(1, n):
        mix ^= _wrap64(shifted[pos] * mult[pos])
        out.append(mix)
    return out


def own_row_ids(vals, bs, cols, mult, sizes, offsets, hpn, n, eos, p, P, cap, width=None):
    """formhp-plecpu-1027 (PLE-CPU): the ``(position, row id)`` pairs of THIS worker's stage positions only.

    Before, each of the ``P`` workers hashed EVERY window of the round in pure Python (:func:`row_ids`) and then dropped
    the positions ``r % P != p`` -- the hashing P-fold redundant (~0.2-0.4 ms per process and part, two parts a round).
    Position ``r`` of the verify part is head ``h = r % H`` of token ``t = r // H`` (``H = (n - 1) * hpn`` heads per
    token), token ``t`` is window ``t % T`` of request ``t // T`` (``T = cols - n + 1``); only the tokens that own a
    position of this worker are hashed, and one token's mixes serve all of its heads. Same pairs, same order
    (increasing ``r``), same values as ``row_ids`` + the ``r % P == p and r < cap`` filter -- the desk tests hold them
    byte-equal.

    ``width`` None = the verify part: returns ``(total ids of the round, pairs)``. ``width`` given = the bonus part: the
    id of request ``i`` head ``h`` goes to the NEXT verify row's position ``(i * width) * H + h``; returns ``(0, pairs)``.
    Needs ``cols >= n`` (the caller checks it)."""
    H = (n - 1) * hpn
    T = cols - n + 1
    pairs = []
    if width is None:
        total = bs * T * H
        limit = min(total, cap)
        for t in range(-(-limit // H) if H else 0):
            lo = t * H
            r0 = lo + (p - lo) % P
            if r0 >= lo + H or r0 >= limit:
                continue
            i, j = divmod(t, T)
            mixes = _token_mixes(vals, i * cols, j + n - 1, mult, n, eos)
            for r in range(r0, min(lo + H, limit), P):
                h = r - lo
                pairs.append((r, mixes[h // hpn] % sizes[h] + offsets[h]))
        return total, pairs
    for i in range(bs):
        # the token that ``row_ids`` puts at flat index ``i * H + h`` is token ``i`` of the round's flat token order
        ti, tj = divmod(i, T)
        mixes = None
        for h in range(H):
            r = (i * width) * H + h
            if r % P != p or r >= cap:
                continue
            if mixes is None:
                mixes = _token_mixes(vals, ti * cols, tj + n - 1, mult, n, eos)
            pairs.append((r, mixes[h // hpn] % sizes[h] + offsets[h]))
    return 0, pairs


def _timer_slack_ns(ns):
    """Sleep granularity of this process (the default slack is 50 us, longer
    than the stage's poll interval). Best effort."""
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_TIMERSLACK, int(ns), 0, 0, 0)
    except (OSError, AttributeError):
        pass


class AutoStage:
    """fnFL2 H73: this worker's share of a decode stage the workers fill ON
    THEIR OWN -- no request per row from the owner, no reply.

    The device posts a round into a mailbox of the (shared, page-locked) stage:
    the token windows ``[history | tokens]`` of every request, then -- a
    second copy, ordered behind the first on the same stream -- the round's
    number into the part's ``flag`` word. The owner announces the round with a
    ROUND request (no payload); this worker polls ``flag`` until it reaches the
    round, hashes the windows (``row_ids``), and reads the rows of ITS stage
    positions (position ``r`` belongs to worker ``r % procs``, always the same
    one, so no two workers ever write one row) straight into the stage: id -1,
    bytes, id -- the id after its bytes, as H40. A position whose id already
    names the wanted row is kept (the bonus rows pre-staged by part 1, or the
    same n-gram again). Part 0 then publishes ``done[index] <- round``; the
    device's gate lets the gather read the stage once every worker did.

    Stats (int64 words at ``stats_off + 8 * STATS_WORDS * index``, read by the
    owner's proof line): last round, rounds, rows read, stage ns (flag seen ->
    done), max stage ns, poll ns (announced -> flag seen), rows kept, rounds
    missed (the flag did not reach the round in time, or a newer round had
    overwritten the mailbox), read errors, bonus rounds, bonus rows read.
    """

    def __init__(self, cfg, buf, rb, threads, reader=None, native=None, base_addr=0):
        n_bytes = len(buf)
        self.reader = reader  # formhp-pledirect-1027 PLE-DIRECT (_RowReader); None = plain preadv
        # formhp-pledirect2-1027 PLE-NATIVE (_NativeReader) + the slot mapping's address; None = the Python readers
        self.native = native
        self.base_addr = int(base_addr)

        def q(off, count):
            off = int(off)
            if off < 0 or off % 8 or off + 8 * count > n_bytes:
                raise ValueError(f"auto stage field at {off} (+{count} words) outside the slot")
            return buf[off : off + 8 * count].cast("q")

        self._views = []
        self.p = int(cfg["index"])
        self.P = max(1, int(cfg["procs"]))
        if not 0 <= self.p < self.P:
            raise ValueError(f"auto stage index {self.p} of {self.P}")
        self.cap = int(cfg["capacity"])
        self.rb = int(rb)
        self.buf = buf
        self.threads = max(1, int(threads))
        self.ctx_cap = int(cfg["ctx_cap"])
        if self.cap * self.rb > int(cfg["ids_off"]):
            raise ValueError("auto stage rows overlap the ids")
        self.ids = q(cfg["ids_off"], self.cap)
        self.done = q(cfg["done_off"], self.P)
        self.flag = (q(cfg["flag_off"], 1), q(cfg["flag_bonus_off"], 1))
        self.ctx = (q(cfg["ctx_off"], self.ctx_cap), q(cfg["ctx_bonus_off"], self.ctx_cap))
        self.stats = q(int(cfg["stats_off"]) + 8 * STATS_WORDS * self.p, STATS_WORDS)
        self._views = [self.ids, self.done, *self.flag, *self.ctx, self.stats]
        h = cfg["hash"]
        self.mult = [int(x) for x in h["mult"]]
        self.sizes = [int(x) for x in h["sizes"]]
        self.offsets = [int(x) for x in h["offsets"]]
        self.hpn = int(h["hpn"])
        self.ngram = int(h["ngram"])
        self.eos = int(h["eos"])
        self.heads = (self.ngram - 1) * self.hpn
        self.lo, self.hi = int(cfg["vocab"][0]), int(cfg["vocab"][1])
        self.shard_rows = int(cfg["shard_rows"])
        self.shard_off = [int(x) for x in cfg["shard_offsets"]]
        self.shard_file = [int(x) for x in cfg["shard_file"]]
        if len(self.shard_off) != len(self.shard_file) or self.shard_rows <= 0:
            raise ValueError("auto stage shard map is inconsistent")
        self.poll_s = (float(cfg["poll_us"]) / 1e6, float(cfg["poll_bonus_us"]) / 1e6)
        self.deadline_ns = int(float(cfg["deadline_ms"]) * 1e6)
        self.seq = [0, 0]
        # own positions at or above this bound hold no id (hygiene only:
        # a stale (id, bytes) pair is still a true pair)
        self.high = 0

    def release(self):
        for v in self._views:
            v.release()
        self._views = []

    def _read_part(self, part, fds):
        buf, rb, sid = self.buf, self.rb, self.ids
        sr, soff, sfile = self.shard_rows, self.shard_off, self.shard_file
        reader = self.reader
        if reader is not None and reader.any_direct:
            # PLE-DIRECT: (file, offset) order, so rows of one block share its read
            part = sorted(part, key=lambda x: (sfile[x[1] // sr], soff[x[1] // sr] + (x[1] - (x[1] // sr) * sr) * rb))
        for r, gid in part:
            s = gid // sr
            d = r * rb
            off = soff[s] + (gid - s * sr) * rb
            if reader is None:
                got = os.preadv(fds[sfile[s]], [buf[d : d + rb]], off)
            else:
                got = reader.row(buf, d, sfile[s], off)
            if got != rb:
                return -1
            sid[r] = gid  # the id AFTER its bytes
        return 0

    def _read(self, todo, pool, fds):
        if not todo:
            return 0
        if self.native is not None and self.base_addr:
            # PLE-NATIVE: the round's rows in ONE call (pages deduplicated, the native pool's queue depth); every id goes
            # in after ALL the bytes are in -- the id after its bytes, as H40
            sr, soff, sfile, rb = self.shard_rows, self.shard_off, self.shard_file, self.rb
            keys = array("q")
            dst = array("q")
            for r, gid in todo:
                s = gid // sr
                keys.append((sfile[s] << KEY_SHIFT) | (soff[s] + (gid - s * sr) * rb))
                dst.append(r)
            rc = self.native.gather(self.base_addr, keys, dst)
            if rc == 0:
                sid = self.ids
                for r, gid in todo:
                    sid[r] = gid
            return rc
        per = max(1, -(-len(todo) // self.threads))
        futs = [
            pool.submit(self._read_part, todo[a : a + per], fds)
            for a in range(0, len(todo), per)
        ]
        err = 0
        for f in futs:
            try:
                rc = f.result()
            except OSError as exc:
                rc = exc.errno or 5
            if rc and not err:
                err = rc
        return err

    def round(self, part, seq, bs, cols, width, pool, fds):
        if part not in (PART_VERIFY, PART_BONUS) or seq <= self.seq[part]:
            return
        st = self.stats
        t0 = time.monotonic_ns()
        flag = self.flag[part]
        end = t0 + self.deadline_ns
        poll = self.poll_s[part]
        f = flag[0]
        while f < seq and time.monotonic_ns() < end:
            time.sleep(poll)
            f = flag[0]
        k = bs * cols
        if f != seq or bs <= 0 or cols < self.ngram or k > self.ctx_cap:
            st[ST_MISSED] += 1  # never posted in time, overtaken, or a foreign shape
            return
        t_seen = time.monotonic_ns()
        vals = self.ctx[part][:k].tolist()
        if flag[0] != seq:  # the next round's post landed while this one was read
            st[ST_MISSED] += 1
            return
        P, p, cap = self.P, self.p, self.cap
        # formhp-plecpu-1027 PLE-CPU: only THIS worker's positions are hashed (before: every window by every worker,
        # then ``r % P != p`` dropped them) -- the bonus part: the NEXT verify row starts with this bonus, position
        # (i * width) * H + h
        n_ids, pos_ids = own_row_ids(
            vals, bs, cols, self.mult, self.sizes, self.offsets, self.hpn, self.ngram, self.eos, p, P, cap,
            width=None if part == PART_VERIFY else width,
        )
        sid, lo, hi = self.ids, self.lo, self.hi
        todo = []
        kept = 0
        top = 0
        for r, gid in pos_ids:
            if r + 1 > top:
                top = r + 1
            if lo <= gid < hi:
                if sid[r] == gid:
                    kept += 1
                else:
                    sid[r] = -1
                    todo.append((r, gid))
            else:
                sid[r] = -1
        if part == PART_VERIFY:
            n = min(n_ids, cap)
            for r in range(n + (p - n) % P, self.high, P):
                sid[r] = -1
            self.high = n
        elif top > self.high:
            self.high = top
        err = self._read(todo, pool, fds)
        self.seq[part] = seq
        if err:
            st[ST_ERRORS] += 1
        st[ST_REUSED] += kept
        if part == PART_BONUS:
            st[ST_BONUS_ROUNDS] += 1
            st[ST_BONUS_READ] += len(todo)
            return
        self.done[p] = seq  # this worker's rows of round ``seq`` are in
        t1 = time.monotonic_ns()
        st[ST_LAST] = seq
        st[ST_ROUNDS] += 1
        st[ST_READ] += len(todo)
        st[ST_STAGE_NS] += t1 - t_seen
        if t1 - t_seen > st[ST_STAGE_MAX_NS]:
            st[ST_STAGE_MAX_NS] = t1 - t_seen
        st[ST_POLL_NS] += t_seen - t0


def _place_self(cfg):
    """formhp-pinning-1027: the owner hands over the cpus the CPU tier does NOT hold (``cfg["cpus"]``) and a nice value
    (``cfg["nice"]``); this process takes them BEFORE it starts a thread, so the python pool, the native readers and the
    bounce buffers' threads all inherit them. Linux affinity / nice are per thread: new threads inherit the creating
    (main) thread's. ``cpus`` absent / null (nothing reserved in the owner) = nothing changes. Never fatal; named on stderr."""
    cpus = cfg.get("cpus")
    nice = int(cfg.get("nice") or 0)
    parts = []
    if cpus:
        try:
            want = sorted({int(c) for c in cpus} & set(os.sched_getaffinity(0)))
            if want:
                os.sched_setaffinity(0, want)
                parts.append(f"cpus={want}")
            else:
                # formhp-schedcore-1104 (H4 review F1): started by the pinned scheduler-main, this process inherited its own core
                # (e.g. [15, 31]) and none of the given cpus is in it -- take them as given; the kernel checks them against the
                # cpuset (EINVAL -> "affinity refused", named below)
                want = sorted({int(c) for c in cpus})
                try:
                    os.sched_setaffinity(0, want)
                    parts.append(f"cpus={want} (inherited affinity left)")
                except OSError as exc:
                    parts.append(f"cpus unchanged (none of the given cpus is allowed here: {exc})")
        except (OSError, AttributeError, ValueError) as exc:
            parts.append(f"affinity refused ({exc})")
    if nice and cpus:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, max(os.getpriority(os.PRIO_PROCESS, 0), nice))
            parts.append(f"nice={os.getpriority(os.PRIO_PROCESS, 0)}")
        except (OSError, AttributeError) as exc:
            parts.append(f"nice refused ({exc})")
    if parts:
        sys.stderr.write(f"FORMHP-BG-PIN PLE pread worker pid={os.getpid()} {' '.join(parts)}\n")
    return parts


def main():
    fin = sys.stdin.fileno()
    fout = sys.stdout.fileno()
    raw = _read_exact(fin, 4)
    if raw is None:
        return 0
    cfg = json.loads(_read_exact(fin, struct.unpack("<I", raw)[0]))
    rb = int(cfg["row_bytes"])
    _place_self(cfg)  # formhp-pinning-1027: before any thread of this process exists
    # formhp-pledirect-1027 PLE-DIRECT (cfg "direct", FLLIPER_QWEN4_PLE_PREAD_DIRECT): the table files O_DIRECT
    opened = [_open_table(p, bool(cfg.get("direct"))) for p in cfg["files"]]
    fds = [fd for fd, _ in opened]
    direct = [d for _, d in opened]
    reader = _RowReader(fds, direct, rb) if any(direct) else None
    if cfg.get("fadv_random"):
        # formhp-pleahead-1027 PLE-QD: a row is 160-320 B at a random offset -- readahead around it only costs
        # device bandwidth and page cache (best effort; an O_DIRECT fd has no readahead)
        for fd, d in opened:
            if d:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except (OSError, AttributeError):
                pass
    # PLE-DIRECT: WILLNEED fills the page cache -- never on O_DIRECT descriptors
    willneed = bool(cfg.get("willneed")) and hasattr(os, "posix_fadvise") and not any(direct)
    # formhp-pledirect2-1027 PLE-NATIVE: basalt's reader (native threads, page dedup, row cache) when the owner built it
    native = None
    if cfg.get("native_so") and any(direct):
        try:
            native = _NativeReader(cfg["native_so"], list(cfg["files"]), rb, int(cfg.get("native_qd", 32)),
                                   int(cfg.get("native_cache_rows", 0)))
            sys.stderr.write(f"PLE-NATIVE worker pid={os.getpid()} qd={native.qd} row_cache={native.cache_rows} "
                             f"files={len(fds)} (basalt reader: O_DIRECT, pages deduplicated)\n")
        except (OSError, AttributeError, TypeError) as exc:
            sys.stderr.write(f"PLE-NATIVE off in worker pid={os.getpid()}: {exc} -- the Python O_DIRECT reader serves\n")
            native = None
    slot_fds = [int(f) for f in cfg["slot_fds"]]
    threads = max(1, int(cfg.get("threads", 8)))
    delay_s = float(cfg.get("delay_s", 0.0))
    maps = [None] * len(slot_fds)
    views = [None] * len(slot_fds)
    autos = [None] * len(slot_fds)  # fnFL2 H73
    addrs = [0] * len(slot_fds)  # PLE-NATIVE: each mapped slot's base address
    zero = bytes(rb)
    pool = ThreadPoolExecutor(max_workers=threads)
    _write_all(fout, struct.pack("<I", HELLO))
    while True:
        head = _read_exact(fin, REQ.size)
        if head is None:
            return 0
        kind, seq, slot, n, arg = REQ.unpack(head)
        if kind == KIND_QUIT:
            if native is not None:
                s = native.stats()
                sys.stderr.write(f"PLE-NATIVE worker pid={os.getpid()} rows={s[0]} cache_hits={s[1]} zero={s[2]} "
                                 f"page_reads={s[3]} bytes={s[4]} read_ms={s[5] / 1e6:.1f} gather_ms={s[6] / 1e6:.1f} "
                                 f"calls={s[7]}\n")
                native.close()
            _write_all(fout, REP.pack(seq, 0, 0, 0.0))
            return 0
        if kind == KIND_ROUND:
            # fnFL2 H73: no reply -- the owner never waits on a round
            if 0 <= slot < len(autos) and autos[slot] is not None:
                autos[slot].round(
                    (arg >> 32) & 0xFF, seq, n, arg & 0xFFFF, (arg >> 16) & 0xFFFF, pool, fds
                )
            continue
        if kind == KIND_AUTO:
            raw = _read_exact(fin, n) if n else b""
            if raw is None:
                return 0
            status = 0
            try:
                if autos[slot] is not None:
                    autos[slot].release()
                    autos[slot] = None
                if views[slot] is None:
                    raise ValueError("auto stage on an unmapped slot")
                autos[slot] = AutoStage(json.loads(raw), views[slot], rb, threads, reader, native, addrs[slot])
                _timer_slack_ns(1000)
            except (ValueError, KeyError, TypeError, IndexError):
                status = 22  # EINVAL
            _write_all(fout, REP.pack(seq, status, 0, 0.0))
            continue
        if kind == KIND_MAP:
            if autos[slot] is not None:
                # fnFL2 H73: its views pin the old mapping
                autos[slot].release()
                autos[slot] = None
            addrs[slot] = 0
            if views[slot] is not None:
                views[slot].release()
                maps[slot].close()
                views[slot] = maps[slot] = None
            if arg:
                maps[slot] = mmap.mmap(slot_fds[slot], int(arg), mmap.MAP_SHARED,
                                       mmap.PROT_READ | mmap.PROT_WRITE)
                views[slot] = memoryview(maps[slot])
                if native is not None:
                    addrs[slot] = _NativeReader.address(maps[slot])
            _write_all(fout, REP.pack(seq, 0, 0, 0.0))
            continue
        payload = _read_exact(fin, 16 * n) if n else b""
        if payload is None:
            return 0
        t0 = time.monotonic()
        dest = array("q")
        dest.frombytes(payload[: 8 * n])
        keys = array("q")
        keys.frombytes(payload[8 * n :])
        status = 0
        buf = views[slot]
        if n and (buf is None or (max(dest) + 1) * rb > len(buf)):
            status = 22  # EINVAL: slot not mapped or too small
        elif n and native is not None and addrs[slot]:
            # PLE-NATIVE: the whole gather in one call (the native pool's queue depth, pages deduplicated, row cache)
            status = native.gather(addrs[slot], keys, dest)
        elif n:
            # fnFL2 H40: ``arg`` > 0 is the rows per thread task -- a
            # decode-sized gather (tens of rows) spreads over the threads
            # instead of landing whole on one of them
            step = int(arg) if arg else max(256, (n + threads - 1) // threads)
            futs = [
                pool.submit(_read_rows, buf, rb, fds, dest, keys, lo, min(n, lo + step), zero, willneed, reader)
                for lo in range(0, n, step)
            ]
            for f in futs:
                try:
                    rc = f.result()
                except OSError as exc:
                    rc = exc.errno or 5
                if rc and not status:
                    status = rc
        if delay_s:
            # desk tests only: a gather that takes a known time
            time.sleep(delay_s)
        _write_all(fout, REP.pack(seq, status, n, time.monotonic() - t0))


if __name__ == "__main__":
    sys.exit(main())
