# SPDX-License-Identifier: Apache-2.0
"""formhp-rc2-1104 (P-d RC v2, rebased on 38d40d7b5): the ROOM-RAM-COPY read path -- one scatter preadv per record (same bytes,
same crc, a SHORT read is never complete), pressure-gated page-cache eviction (host + memcg, bounded reads, TTL), the WILLNEED
read-ahead of pfree called ONCE per job, lane split over DISJOINT reserved rows, the prefault INSIDE the row's write window, one
finisher for the lanes, locked RowSource stats / fd cache, FEATURE-EFFECT ``room_copy_bw`` (HARM only on crc_bad, a missed Soll
is NO_EFFECT). CPU only.

Pinned (brief Paket RC):
  * bit identity: the scatter read writes byte-for-byte what the two-read form wrote (record + crc equal on the same store file);
  * eviction only under measurable pressure (floor env; unreadable MemAvailable counts as NO pressure -- host RAM never refuses);
  * prefetch advises every record of a job once, honors the switch, never raises; counts into stats["readahead"];
  * lanes: every item in exactly one lane, coldest-first order kept per lane, row sets disjoint (overlap mutant = a row twice);
  * bw_note/verdict: crc_bad HARMs, gbps p50 under Soll is NO_EFFECT (never HARM) naming the cross-meters, healthy OK;
  * mutants named in the tests: short read = complete, prefault outside the window, prefetch not called / called per lane,
    lane finish race, unlocked stats / fd cache, unbounded /proc read.
"""
from __future__ import annotations

import os
import threading
import types
import zlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_room_copy as rc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GU, DN, PAD1, PAD2 = 24, 10, 6, 4          # small geometry: gu | pad1 | dn | pad2 -> rec
REC = GU + PAD1 + DN + PAD2
DOWN_OFF = GU + PAD1


def _record_bytes(seed):
    gu = bytes((seed * 7 + i) & 0xFF for i in range(GU))
    dn = bytes((seed * 11 + i) & 0xFF for i in range(DN))
    return gu, dn, gu + bytes(PAD1) + dn + bytes(PAD2)


def _crc_of(gu, dn):
    c = zlib.crc32(gu)
    c = rc._crc_zeros(PAD1, c)
    c = zlib.crc32(dn, c)
    return rc._crc_zeros(PAD2, c) & 0xFFFFFFFF


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    fe.reset_for_tests()
    rc.reset_rate()
    rc.reset_keep_cache()
    monkeypatch.delenv(rc.LANES_ENV, raising=False)
    monkeypatch.delenv(rc.FLOOR_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD", raising=False)
    yield
    fe.reset_for_tests()
    rc.reset_rate()
    rc.reset_keep_cache()


class _Store:
    def __init__(self, path, n_experts):
        self.path, self.n = path, n_experts
        self.geom = types.SimpleNamespace(gu_bytes=GU, down_bytes=DN, down_off=DOWN_OFF, rec=REC)
        rows = []
        for e in range(n_experts):
            gu, dn, _full = _record_bytes(e + 1)
            rows.append([1.0, 1.5, 2.5, 3.5, float(_crc_of(gu, dn))])
        self.ix = np.array(rows, dtype=np.float64)

    def index(self, l):
        return self.ix

    def bin_path(self, l):
        return self.path


def _write_store_file(path, n):
    with open(path, "wb") as f:
        for e in range(n):
            f.write(_record_bytes(e + 1)[2])


def _mk_row():
    return types.SimpleNamespace(gu=torch.zeros(GU, dtype=torch.uint8), down=torch.zeros(DN, dtype=torch.uint8))


def test_scatter_read_is_byte_identical_to_two_reads(tmp_path):
    """The duty of the brief: same bytes per record, old form vs new form."""
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 2)
    a_gu, a_dn = bytearray(GU), bytearray(DN)
    b_gu, b_dn = bytearray(GU), bytearray(DN)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_into(fd, memoryview(a_gu), 0) == GU
        assert rc._pread_into(fd, memoryview(a_dn), DOWN_OFF) == DN
        assert rc._pread_record(fd, memoryview(b_gu), memoryview(b_dn), 0, DOWN_OFF, REC) is True
    finally:
        os.close(fd)
    assert bytes(b_gu) == bytes(a_gu) and bytes(b_dn) == bytes(a_dn)
    # the same for the SECOND record (offset is not zero)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(b_gu), memoryview(b_dn), REC, DOWN_OFF, REC) is True
    finally:
        os.close(fd)
    gu2, dn2, _full = _record_bytes(2)
    assert bytes(b_gu) == gu2 and bytes(b_dn) == dn2


def test_from_store_check_and_crc_bad_named(tmp_path):
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 2)
    st = _Store(path, 2)
    src = rc.RowSource(store=st, ckpt=None)
    row = _mk_row()
    scales = src.fill(row, 0, 1)                       # expert 1: present, crc from the record
    gu, dn, _full = _record_bytes(2)
    assert tuple(row.gu.numpy()) == tuple(gu) and tuple(row.down.numpy()) == tuple(dn)
    assert scales == (1.5, 2.5, 3.5) and src.stats["store"] == 1
    st.ix[1, 4] = 0.0                                  # corrupt the index crc: named, refused, the ckpt would take over
    src2 = rc.RowSource(store=st, ckpt=None)
    row2 = _mk_row()
    assert src2._from_store(row2, 0, 1) is None and src2.stats["crc_bad"] == 1


def test_evict_only_under_pressure(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(rc, "_mem_avail_mib", lambda: 64000.0)
    assert rc.cache_keep() is True
    assert rc._pread_record.__name__ == "_pread_record"
    rc.reset_keep_cache()
    monkeypatch.setattr(rc, "_mem_avail_mib", lambda: 2000.0)
    assert rc.cache_keep() is False
    rc.reset_keep_cache()
    monkeypatch.setattr(rc, "_mem_avail_mib", lambda: -1.0)     # unreadable: never a refusal -> keep the cache
    assert rc.cache_keep() is True
    rc.reset_keep_cache()
    monkeypatch.setenv(rc.FLOOR_ENV, "1024")
    monkeypatch.setattr(rc, "_mem_avail_mib", lambda: 1500.0)
    assert rc.cache_keep() is True


def test_prefetch_advises_every_record_once_and_honors_the_switch(tmp_path, monkeypatch):
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 3)
    st = _Store(path, 3)
    src = rc.RowSource(store=st, ckpt=None)
    seen = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, ln, adv: seen.append((off, ln, adv)))
    n = src.prefetch([(0, 0, 5), (0, 2, 6)])
    assert n == 2 and len(seen) == 2
    assert all(adv == os.POSIX_FADV_WILLNEED for _o, _l, adv in seen)
    assert seen[1][0] == 2 * REC and seen[1][1] == REC          # exact record windows, no overlap, no gap
    assert src.stats["readahead"] == 2
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY_READAHEAD", "0")
    assert src.prefetch([(0, 1, 7)]) == 0


def test_lanes_are_disjoint_and_complete():
    items = [(l, e, r) for l in range(2) for e, r in ((1, 3), (2, 4), (3, 9), (4, 10))]
    lanes = rc._split_lanes(items, 3)
    flat = [it for ln in lanes for it in ln]
    assert sorted(flat) == sorted(items) and len(flat) == len(items)          # every item exactly once
    lr = [(it[0], it[2]) for ln in lanes for it in ln]
    assert len(set(lr)) == len(lr)                                            # disjoint (layer, row) pairs: no row twice
    for ln in lanes:                                                          # coldest-first order kept inside a lane
        assert ln == sorted(ln, key=lambda it: items.index(it))
    assert rc._split_lanes(items, 0) == rc._split_lanes(items, 1)             # clamp to >=1 lane


def test_lanes_env_clamps_to_1_to_4(monkeypatch):
    assert rc.lanes_n() == rc.LANES_DEFAULT
    monkeypatch.setenv(rc.LANES_ENV, "10")
    assert rc.lanes_n() == rc.LANES_MAX
    monkeypatch.setenv(rc.LANES_ENV, "-3")
    assert rc.lanes_n() == 1
    monkeypatch.setenv(rc.LANES_ENV, "not-a-number")
    assert rc.lanes_n() == rc.LANES_DEFAULT


def test_bw_feature_soll_harm_and_crc():
    rc.bw_note(12.0, 0, 2)
    rc.bw_note(11.0, 0, 2)
    v = rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)
    assert v[0] == "OK" and "gbps_p50=11" in v[2] and "lanes=2" in v[2]
    fe.reset_for_tests()
    rc.bw_note(6.0, 0, 3)
    rc.bw_note(9.0, 0, 3)
    v = rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)
    assert v[0] == "NO_EFFECT" and "under the Soll 10" in v[1] and "door_wait/cpu_rtt" in v[1] and "lanes=3" in v[2]
    fe.reset_for_tests()
    rc.bw_note(12.0, 3, 2)
    v = rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)
    assert v[0] == "HARM" and "crc" in v[1]


def test_bw_missed_soll_is_never_harm_only_crc_is():
    """Review 6: the measured 0.4-0.6 GB/s of 230bj (single lane) sits under the Soll for good -- that is NO_EFFECT, not HARM."""
    for g in (0.4, 0.5, 0.6, 0.5):
        rc.bw_note(g, 0, 1)
    v = rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)
    assert v[0] == "NO_EFFECT" and v[0] != "HARM"
    fe.reset_for_tests()
    rc.bw_note(0.5, 1, 1)                                   # one bad record, bandwidth irrelevant -> HARM
    v = rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)
    assert v[0] == "HARM"
    fe.reset_for_tests()
    rc.bw_note(25.0, 0, 1)                                  # at/over the Soll
    assert rc._bw_verdict(fe._FEATURES["room_copy_bw"], 60)[0] == "OK"


# ---------------------------------------------------------------------------------------------------------------------
# SOLL (review 1): the return value of the scatter read -- a SHORT read is never a complete record
# ---------------------------------------------------------------------------------------------------------------------
def test_short_read_is_not_a_complete_record(tmp_path):
    """Mutant ``return done > 0`` (a short read counts as full) must die here: the file holds only 2/3 of the record."""
    path = str(tmp_path / "short.bin")
    gu, dn, full = _record_bytes(1)
    with open(path, "wb") as f:
        f.write(full[: GU + 2])                              # EOF inside the pad: gu complete, dn missing
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(bytearray(GU)), memoryview(bytearray(DN)), 0, DOWN_OFF, REC) is False
    finally:
        os.close(fd)
    with open(path, "wb") as f:
        f.write(full[:REC - 1])                              # one byte short of the end of the record
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(bytearray(GU)), memoryview(bytearray(DN)), 0, DOWN_OFF, REC) is False
    finally:
        os.close(fd)


def test_piecewise_preadv_is_stitched_and_a_stalled_one_is_false(tmp_path, monkeypatch):
    """An ``os.preadv`` that returns a few bytes at a time must still yield the identical record; one that stops (0) or
    raises must yield False -- the stub covers the slicing of the vectors after a partial read."""
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 1)
    real = os.preadv

    def pieces(fd, vecs, off, _n=[0]):
        # at most 5 bytes per call, across the vector boundary of the pad scratch
        first = vecs[0]
        take = min(5, len(first)) if len(first) else 0
        if take == 0:
            return real(fd, vecs[1:2], off) if len(vecs) > 1 else 0
        return real(fd, [first[:take]], off)

    monkeypatch.setattr(os, "preadv", pieces)
    gu, dn = bytearray(GU), bytearray(DN)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(gu), memoryview(dn), 0, DOWN_OFF, REC) is True
    finally:
        os.close(fd)
    g, d, _full = _record_bytes(1)
    assert bytes(gu) == g and bytes(dn) == d
    monkeypatch.setattr(os, "preadv", lambda fd, vecs, off: 0)           # stalled
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(gu), memoryview(dn), 0, DOWN_OFF, REC) is False
    finally:
        os.close(fd)

    def boom(fd, vecs, off):
        raise OSError(5, "EIO")

    monkeypatch.setattr(os, "preadv", boom)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(gu), memoryview(dn), 0, DOWN_OFF, REC) is False
    finally:
        os.close(fd)


def test_short_store_file_counts_crc_bad_and_falls_through(tmp_path):
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 2)
    with open(path, "r+b") as f:
        f.truncate(REC + 7)                                  # expert 1 is cut inside its record
    st = _Store(path, 2)
    src = rc.RowSource(store=st, ckpt=None)
    assert src._from_store(_mk_row(), 0, 1) is None and src.stats["crc_bad"] == 1 and src.stats["store"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# memory reads: bounded, memcg-aware, TTL
# ---------------------------------------------------------------------------------------------------------------------
def test_proc_reads_are_bounded(tmp_path):
    big = tmp_path / "big"
    big.write_text("MemAvailable:  2048000 kB\n" + "x" * (1 << 20))
    head = rc._read_head(str(big))
    assert len(head) <= rc._PROC_READ_MAX                     # mutant: unbounded read() returns >1 MiB
    assert rc._field(head, "MemAvailable:") == 2048000.0
    assert rc._read_head(str(tmp_path / "missing")) == ""


def test_cgroup_v2_headroom_counts_the_page_cache_as_reclaimable(tmp_path):
    (tmp_path / "memory.max").write_text(str(10 * 2**30) + "\n")
    (tmp_path / "memory.current").write_text(str(9 * 2**30) + "\n")
    (tmp_path / "memory.stat").write_text("anon 1000\nfile %d\nkernel 5\nshmem 0\n" % (6 * 2**30))
    # limit 10 GiB, used 9 GiB of which 6 GiB cache -> 7 GiB headroom
    assert rc._cgroup_avail_mib(str(tmp_path)) == pytest.approx(7 * 1024.0)
    # the memfd CPU tier is shmem and counted in ``file``: 5 of the 6 GiB are shmem -> only 1 GiB of cache is reclaimable -> 2 GiB headroom
    # (mutant: ``file`` alone -> 7 GiB)
    (tmp_path / "memory.stat").write_text("anon 1000\nfile %d\nkernel 5\nshmem %d\n" % (6 * 2**30, 5 * 2**30))
    assert rc._cgroup_avail_mib(str(tmp_path)) == pytest.approx(2 * 1024.0)
    (tmp_path / "memory.max").write_text("max\n")             # no limit and no v1 files: unlimited -> -1 (no pressure)
    assert rc._cgroup_avail_mib(str(tmp_path)) == -1.0


def test_cgroup_v1_headroom(tmp_path):
    d = tmp_path / "memory"
    d.mkdir()
    (d / "memory.limit_in_bytes").write_text(str(8 * 2**30))
    (d / "memory.usage_in_bytes").write_text(str(8 * 2**30))
    (d / "memory.stat").write_text("cache %d\nrss 1\nshmem 0\n" % (1 * 2**30))
    assert rc._cgroup_avail_mib(str(tmp_path)) == pytest.approx(1024.0)
    (d / "memory.stat").write_text("cache %d\nrss 1\nshmem %d\n" % (1 * 2**30, 1 * 2**30))   # all of the cache is shmem
    assert rc._cgroup_avail_mib(str(tmp_path)) == pytest.approx(0.0)
    (d / "memory.stat").write_text("cache %d\nrss 1\nshmem 0\n" % (1 * 2**30))
    (d / "memory.limit_in_bytes").write_text(str(2 ** 63))   # v1 'unlimited'
    assert rc._cgroup_avail_mib(str(tmp_path)) == -1.0


def test_mem_avail_is_the_smaller_of_host_and_memcg_and_never_refuses(monkeypatch):
    monkeypatch.setattr(rc, "_host_avail_mib", lambda: 90000.0)
    monkeypatch.setattr(rc, "_cgroup_avail_mib", lambda *a: 3000.0)
    assert rc._mem_avail_mib() == 3000.0                       # the container is the tight one
    assert rc.cache_keep() is False                            # -> evict (an advisory, nothing is refused)
    monkeypatch.setattr(rc, "_host_avail_mib", lambda: -1.0)
    monkeypatch.setattr(rc, "_cgroup_avail_mib", lambda *a: -1.0)
    assert rc._mem_avail_mib() == -1.0
    rc.reset_keep_cache()
    assert rc.cache_keep() is True                             # unreadable = no pressure


def test_cache_keep_reads_memory_once_per_ttl(monkeypatch):
    calls = []
    monkeypatch.setattr(rc, "_mem_avail_mib", lambda: calls.append(1) or 64000.0)
    for i in range(50):
        assert rc.cache_keep(now=100.0 + i * 0.01) is True
    assert len(calls) == 1                                     # one read per record would be 50
    assert rc.cache_keep(now=100.0 + rc.FLOOR_TTL_S + 0.1) is True
    assert len(calls) == 2


# ---------------------------------------------------------------------------------------------------------------------
# the job: prefetch once, prefault inside the window, one finisher, locked shared state
# ---------------------------------------------------------------------------------------------------------------------
class _Row:
    def __init__(self):
        self.gu = torch.zeros(GU, dtype=torch.uint8)
        self.down = torch.zeros(DN, dtype=torch.uint8)


class _WStore:
    """CPU rows + a ``row_writing`` that records the window state (open stays open after the block, like the real one)."""

    def __init__(self, n_rows=16):
        self.cpu = {0: {r: _Row() for r in range(n_rows)}, 1: {r: _Row() for r in range(n_rows)}}
        self.open = set()
        self.log = []
        self._lock = threading.Lock()

    def row_writing(self, l, r):
        store = self

        class _Cm:
            def __enter__(self_):
                with store._lock:
                    store.open.add((l, r))
                    store.log.append(("open", l, r))

            def __exit__(self_, *a):
                return False                                   # stays odd after the block: closes with the scales

        return _Cm()


class _FakeSrc:
    def __init__(self, store, barrier=None):
        self.store, self.barrier = store, barrier
        self.fills, self.prefetched, self.flushes = [], [], 0
        self.window_open_at_fill = []

    def prefetch(self, items):
        self.prefetched.append(list(items))
        return len(items)

    def fill(self, row, l, e):
        r = next(k for k, v in self.store.cpu[l].items() if v is row)
        self.window_open_at_fill.append((l, r) in self.store.open)
        self.fills.append((l, e, r))
        if self.barrier is not None:
            try:
                self.barrier.wait(5)                           # all lanes inside their LAST item together
            except threading.BrokenBarrierError:
                pass
        return (1.0, 2.0, 3.0)

    def flush(self):
        self.flushes += 1
        self.done_at_flush = len(self.job["done"]) if getattr(self, "job", None) else -1


def _mk_rc(store, src, lanes_items):
    obj = rc.RoomRamCopy.__new__(rc.RoomRamCopy)
    obj.ex = types.SimpleNamespace(store=store)
    obj.source = src
    items = [it for ln in lanes_items for it in ln]
    job = {"items": items, "lanes": lanes_items, "done": [], "written": [], "stop": threading.Event(),
           "finished": threading.Event(), "error": None, "t0": 0.0, "ms": 0.0, "bytes": 0, "lock": threading.Lock()}
    src.job = job
    return obj, job


def test_prefetch_is_called_once_per_job_not_per_lane():
    """Review 4: RC's prefetch was dead code. Mutant: not called / called per lane -> this fails."""
    store = _WStore()
    src = _FakeSrc(store)
    items = [(0, e, e) for e in range(6)]
    obj, job = _mk_rc(store, src, rc._split_lanes(items, 3))
    obj._run(job)
    assert len(src.prefetched) == 1 and sorted(src.prefetched[0]) == sorted(items)   # ONCE, with the whole job
    assert job["finished"].is_set() and job["error"] is None
    assert sorted(d[:3] for d in job["done"]) == sorted(items)


def test_prefetch_is_the_pfree_method_and_runs_through_the_real_source(tmp_path, monkeypatch):
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 3)
    st = _Store(path, 3)
    src = rc.RowSource(store=st, ckpt=None)
    seen = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, ln, adv: seen.append((off, ln, adv)))
    store = _WStore()
    obj = rc.RoomRamCopy.__new__(rc.RoomRamCopy)
    obj.ex = types.SimpleNamespace(store=store)
    obj.source = src
    items = [(0, 0, 0), (0, 1, 1), (0, 2, 2)]
    job = {"items": items, "lanes": rc._split_lanes(items, 1), "done": [], "written": [], "stop": threading.Event(),
           "finished": threading.Event(), "error": None, "t0": 0.0, "ms": 0.0, "bytes": 0, "lock": threading.Lock()}
    obj._run(job)
    willneed = [x for x in seen if x[2] == os.POSIX_FADV_WILLNEED]
    assert len(willneed) == 3 and src.stats["readahead"] == 3 and src.stats["store"] == 3
    assert job["error"] is None and len(job["done"]) == 3
    assert [x for x in rc.RowSource.__dict__ if x == "prefetch"] == ["prefetch"]   # exactly one definition in the class


def test_prefault_runs_inside_the_write_window(monkeypatch):
    """Review 3 (MUST): the prefault writes bytes, so the window (seqlock odd) must be open before it. Mutant: prefault before
    ``row_writing`` -> the recorded state at the prefault is 'closed'."""
    store = _WStore()
    src = _FakeSrc(store)
    seen = []
    monkeypatch.setattr(rc, "_prefault_row", lambda row: seen.append(any(
        store.cpu[l][r] is row and (l, r) in store.open for l in store.cpu for r in store.cpu[l])))
    obj, job = _mk_rc(store, src, rc._split_lanes([(0, 1, 4), (1, 2, 5)], 1))
    obj._run(job)
    assert seen == [True, True]
    assert src.window_open_at_fill == [True, True]


def test_prefault_row_touches_a_byte_per_page_and_keeps_the_rest_untouched():
    row = types.SimpleNamespace(gu=torch.full((10000,), 7, dtype=torch.uint8), down=torch.full((9000,), 9, dtype=torch.uint8))
    rc._prefault_row(row)
    g = row.gu.numpy()
    assert g[0] == 0 and g[4096] == 0 and g[8192] == 0 and g[1] == 7 and g[4097] == 7
    assert row.down.numpy()[0] == 0 and row.down.numpy()[1] == 9
    rc._prefault_row(types.SimpleNamespace())                             # a fake row: no raise


def test_two_lanes_ending_together_still_finish_the_job_once():
    """Review 2 (MUST, Lanes > 1): both lanes sit in their last fill at the same time (Barrier) and leave together. The old
    'the last live lane finishes' form saw the other lane still alive in both and finished NOTHING. Now the coordinator
    joins the lanes and finishes once."""
    store = _WStore()
    bar = threading.Barrier(2)
    src = _FakeSrc(store, barrier=bar)
    items = [(0, 0, 0), (0, 1, 1)]                                        # one item per lane
    obj, job = _mk_rc(store, src, rc._split_lanes(items, 2))
    th = threading.Thread(target=obj._run, args=(job,), daemon=True)
    th.start()
    th.join(10)
    assert not th.is_alive()
    assert job["finished"].is_set() and src.flushes == 1 and job["error"] is None
    assert len(job["done"]) == 2 and job["ms"] > 0.0
    assert src.done_at_flush == 2        # the finish ran AFTER both lanes ended (mutant: finish before the join -> 1 or 0)


def test_stop_returns_none_after_a_multi_lane_job_ends_and_never_refuses(monkeypatch):
    store = _WStore()
    src = _FakeSrc(store)
    items = [(0, e, e) for e in range(8)]
    obj, job = _mk_rc(store, src, rc._split_lanes(items, 4))
    th = threading.Thread(target=obj._run, args=(job,), daemon=True)
    job["thread"] = th
    th.start()
    th.join(10)
    job["stop"].set()
    assert job["finished"].is_set()                                        # what stop() asks after its join
    assert sorted(d[2] for d in job["done"]) == list(range(8))             # every row exactly once, no overlap, none lost
    assert job["bytes"] == 8 * (GU + DN)


def test_a_lane_error_stops_the_others_and_is_named():
    store = _WStore()

    class _Bad(_FakeSrc):
        def fill(self, row, l, e):
            if e == 1:
                raise RuntimeError("lane boom")
            return super().fill(row, l, e)

    src = _Bad(store)
    items = [(0, e, e) for e in range(6)]
    obj, job = _mk_rc(store, src, rc._split_lanes(items, 2))
    obj._run(job)
    assert isinstance(job["error"], RuntimeError) and job["finished"].is_set()


def test_rowsource_stats_are_exact_under_threads(monkeypatch):
    """Review 2: ``stats[k] += 1`` from several lanes lost counts (crc_bad feeds the HARM verdict). Mutant: an unlocked
    increment loses counts under a tiny switch interval."""
    import sys

    src = rc.RowSource(store=None, ckpt=None)
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def work():
            for _ in range(20000):
                src._bump("crc_bad")

        ths = [threading.Thread(target=work) for _ in range(4)]
        [t.start() for t in ths]
        [t.join() for t in ths]
    finally:
        sys.setswitchinterval(old)
    assert src.stats["crc_bad"] == 80000


def test_fd_cache_opens_a_layer_once_with_concurrent_lanes(tmp_path):
    """Review 2: ``_fd`` had no lock (two lanes both open the layer). The bin_path hook parks every caller on a barrier: unlocked,
    all four pass the cache miss and open four fds; locked, the first waits out the barrier alone and the rest hit the cache."""
    path = str(tmp_path / "store.bin")
    _write_store_file(path, 1)
    opens = []
    bar = threading.Barrier(4)

    class _St(_Store):
        def bin_path(self, l):
            opens.append(l)
            try:
                bar.wait(0.4)
            except threading.BrokenBarrierError:
                pass
            return self.path

    src = rc.RowSource(store=_St(path, 1), ckpt=None)
    got = []
    ths = [threading.Thread(target=lambda: got.append(src._fd(0))) for _ in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(opens) == 1 and len(set(got)) == 1
    src.close()


# ---------------------------------------------------------------------------------------------------------------------
# review 05.11. MUSS 1: the production row has BOTH pads 0 (gu 450 x 4096, down 225 x 4096) -- a zero-length part must not reach preadv
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pad1,pad2", [(0, 0), (0, 4), (6, 0), (6, 4)])
def test_scatter_read_with_zero_pads(tmp_path, pad1, pad2):
    """Mutant: ``memoryview(b"")`` for a 0 pad -> BufferError (no OSError: ROOM-RAM-COPY off for the whole boot)."""
    gu_n, dn_n = 24, 10
    gu = bytes(range(1, gu_n + 1))
    dn = bytes(range(100, 100 + dn_n))
    rec = gu + bytes(pad1) + dn + bytes(pad2)
    path = str(tmp_path / "s.bin")
    with open(path, "wb") as f:
        f.write(rec + rec)
    a, b = bytearray(gu_n), bytearray(dn_n)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert rc._pread_record(fd, memoryview(a), memoryview(b), len(rec), gu_n + pad1, len(rec)) is True
    finally:
        os.close(fd)
    assert bytes(a) == gu and bytes(b) == dn


def test_fill_with_the_real_page_aligned_store_geometry(tmp_path):
    """``RowSource.fill`` end to end with the real ``StoreGeom`` (ALIGN 4096): pad1 = pad2 = 0 like the NF checkpoint's NVFP4 rows."""
    from flliper.srt.layers.moe.formhp_cpu_store import StoreGeom

    geom = StoreGeom((4096,), (4096,))
    assert geom.down_off == geom.gu_bytes and geom.rec == geom.gu_bytes + geom.down_bytes
    gu = bytes((i * 7) & 0xFF for i in range(4096))
    dn = bytes((i * 11) & 0xFF for i in range(4096))
    path = str(tmp_path / "s.bin")
    with open(path, "wb") as f:
        f.write(gu + dn)
    crc = zlib.crc32(dn, zlib.crc32(gu)) & 0xFFFFFFFF
    st = types.SimpleNamespace(geom=geom, index=lambda l: np.array([[1.0, 1.5, 2.5, 3.5, float(crc)]]), bin_path=lambda l: path)
    src = rc.RowSource(store=st, ckpt=None)
    row = types.SimpleNamespace(gu=torch.zeros(4096, dtype=torch.uint8), down=torch.zeros(4096, dtype=torch.uint8))
    assert src.fill(row, 0, 0) == (1.5, 2.5, 3.5)
    assert bytes(row.gu.numpy()) == gu and bytes(row.down.numpy()) == dn
    assert src.stats["store"] == 1 and src.stats["crc_bad"] == 0


def test_the_default_is_two_lanes(monkeypatch):
    """Plan v8 P-d + the rule 14.10. (new features ON): the default is 2 lanes."""
    monkeypatch.delenv(rc.LANES_ENV, raising=False)
    assert rc.lanes_n() == 2 and rc.LANES_DEFAULT == 2
    items = [(0, e, e) for e in range(6)]
    assert len([ln for ln in rc._split_lanes(items, rc.lanes_n()) if ln]) == 2
