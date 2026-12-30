# SPDX-License-Identifier: Apache-2.0
"""bench_l3d_restore_links_1221.py -- the restore chain's CPU links at the operation's page geometry on a real NVMe (line l3).
Not a test of the suite (the
name does not start with test_): run it explicitly, e.g. pytest_fern.sh l3 <tree> -q -s test/.../bench_l3d_restore_links_1221.py.

Writes N page files of the operation's geometry (8 attention layers x 64 tokens x (2 x 272 + 132) B = 340 KiB) under L3D_BENCH_DIR (default
/t/l3d_bench, the box's NVMe) and reads them back batch by batch into a host copy of 65 536 rows, twice: the V1 way (4 O_DIRECT readers,
one batch after the other, the page check one Python call per page, the scatter on one thread) and the V2 way (8 readers that also take the
crc32c, the next batch read while this one is scattered, ONE check call per batch, the scatter split by layer over 4 threads) -- each once
alone and once beside a thread that keeps the GIL busy in Python (the scheduler's main thread in the server: every native call that drops
the GIL waits up to the 5 ms switch interval to get it back)."""
import ctypes
import mmap
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from flliper.srt.mem_cache.storage.file import l3d_native as nat

L, P, ROW_KV, ROW_IDX = 8, 64, 272, 132
PAYLOAD = L * P * (2 * ROW_KV + ROW_IDX)
HDR = 512
FILE = (HDR + PAYLOAD + 4095) // 4096 * 4096
N = int(os.environ.get("L3D_BENCH_PAGES", "640"))         # ~ a 40k-token restore
BATCH = max(1, int(os.environ.get("L3D_BENCH_BATCH_MIB", "64")) * 2**20 // FILE)     # formhp_l3d: 64 MiB of pages per batch
ROWS = 65536


def _anon(nbytes):
    mm = mmap.mmap(-1, (nbytes + 4095) // 4096 * 4096)
    return mm, ctypes.addressof(ctypes.c_char.from_buffer(mm))


@pytest.fixture(scope="module")
def pages():
    assert nat.lib() is not None, nat.failure()
    root = os.environ.get("L3D_BENCH_DIR", "/t/l3d_bench")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    paths = [os.path.join(root, f"{i % 256:02x}", f"{i:016x}.p") for i in range(N)]
    keep, waddr = _anon(FILE)
    payload = np.random.default_rng(1).integers(0, 255, PAYLOAD, dtype=np.uint8)
    ctypes.memmove(waddr + HDR, payload.ctypes.data, PAYLOAD)
    crc = nat.crc32c(waddr + HDR, PAYLOAD)
    keys = []
    for i in range(0, N, 64):
        chunk = paths[i:i + 64]
        bufs = []
        for j in range(len(chunk)):
            k = (i + j).to_bytes(32, "little")
            keys.append(k)
            mm, a = _anon(FILE)
            ctypes.memmove(a, waddr, FILE)
            hdr = b"L3DPAGE1" + np.array([1, P, L, ROW_KV, ROW_IDX], dtype="<u4").tobytes() + np.array([PAYLOAD], dtype="<u8").tobytes() \
                + np.array([crc], dtype="<u4").tobytes() + k + np.array([0], dtype="<u8").tobytes()
            ctypes.memmove(a, hdr, len(hdr))
            bufs.append((mm, a))
        st, _dr = nat.write_files(chunk, [p + ".part" for p in chunk], [a for _mm, a in bufs], [FILE] * len(chunk))
        assert all(x == 0 for x in st), st
    yield paths, keys, crc
    shutil.rmtree(root, ignore_errors=True)


def _run(paths, keys, crc, v2: bool):
    lib = nat.lib()
    kb = [np.zeros((ROWS, ROW_KV), dtype=np.uint8) for _ in range(L)]
    vb = [np.zeros((ROWS, ROW_KV), dtype=np.uint8) for _ in range(L)]
    kbase = nat.u64_array([int(a.ctypes.data) for a in kb])
    vbase = nat.u64_array([int(a.ctypes.data) for a in vb])
    idx_stage = np.zeros(L * BATCH * P * ROW_IDX, dtype=np.uint8)
    slots = np.random.default_rng(2).permutation(ROWS).astype(np.int64)
    bufs2 = [_anon(BATCH * FILE) for _ in range(2)]
    tm = {"read_wait": 0.0, "check": 0.0, "scatter": 0.0}
    batches = [(a, min(len(paths), a + BATCH)) for a in range(0, len(paths), BATCH)]
    pool = ThreadPoolExecutor(max_workers=1)

    def read(k):
        a, b = batches[k]
        base = bufs2[k % 2 if v2 else 0][1]
        bb = [base + (i - a) * FILE for i in range(a, b)]
        if v2:
            st, crcs = nat.read_files_crc(paths[a:b], bb, [FILE] * (b - a), 8, HDR, PAYLOAD)
        else:
            st, _dr = nat.read_files(paths[a:b], bb, [FILE] * (b - a), 4, touch=False)
            crcs = None
        assert all(x == 0 for x in st), st
        return bb, crcs

    t_all = time.monotonic()
    fut = pool.submit(read, 0)
    row = 0
    for k, (a, b) in enumerate(batches):
        t = time.monotonic()
        bb, crcs = fut.result()
        tm["read_wait"] += time.monotonic() - t
        fut = pool.submit(read, k + 1) if (v2 and k + 1 < len(batches)) else None
        t = time.monotonic()
        if v2:
            st = nat.check_pages(bb, b"".join(keys[a:b]), P, L, ROW_KV, ROW_IDX, PAYLOAD, HDR, crcs)
            assert not any(st), st
        else:
            for x, key in zip(bb, keys[a:b]):        # the V1 check: header in Python, the crc one native call per page
                h = ctypes.string_at(x, 80)
                assert h[:8] == b"L3DPAGE1" and h[40:72] == key
                assert nat.crc32c(x + HDR, PAYLOAD) == crc
        tm["check"] += time.monotonic() - t
        t = time.monotonic()
        n = (b - a) * P
        sel = np.ascontiguousarray(slots[(row + np.arange(n)) % ROWS])
        ptrs = nat.ptrs([x + HDR for x in bb])
        if v2:
            rc = lib.l3d_scatter_rows_mt(L, P, ptrs, 0, n, sel.ctypes.data_as(nat.I64P), kbase, vbase, ROW_KV,
                                         ctypes.c_void_p(int(idx_stage.ctypes.data)), ROW_IDX, 4)
        else:
            rc = lib.l3d_scatter_rows(L, P, ptrs, 0, n, sel.ctypes.data_as(nat.I64P), kbase, vbase, ROW_KV,
                                      ctypes.c_void_p(int(idx_stage.ctypes.data)), ROW_IDX)
        assert rc == n
        row += n
        tm["scatter"] += time.monotonic() - t
        if not v2 and k + 1 < len(batches):
            fut = pool.submit(read, k + 1)
    pool.shutdown()
    return time.monotonic() - t_all, tm


def _run_v3(paths, keys, crc, threads=8):
    """Basalt's mechanism (formhp_l3d since l3d3): per batch ONE call -- 8 readers, each its own aligned buffer, read O_DIRECT + check +
    copy the rows into the host copy and the index rows into a staging per page; the next batch on the helper while this thread would
    move the index rows (nothing to move here: the bench has no card)."""
    kb = [np.zeros((ROWS, ROW_KV), dtype=np.uint8) for _ in range(L)]
    vb = [np.zeros((ROWS, ROW_KV), dtype=np.uint8) for _ in range(L)]
    kbase = nat.u64_array([int(a.ctypes.data) for a in kb])
    vbase = nat.u64_array([int(a.ctypes.data) for a in vb])
    stages = [np.zeros(L * BATCH * P * ROW_IDX, dtype=np.uint8) for _ in range(2)]
    allsl = np.ascontiguousarray(np.random.default_rng(2).permutation(ROWS)[: len(paths) * P].astype(np.int64))
    tm = {"read_wait": 0.0, "pages": 0.0}
    batches = [(a, min(len(paths), a + BATCH)) for a in range(0, len(paths), BATCH)]
    pool = ThreadPoolExecutor(max_workers=1)

    def run(k):
        a, b = batches[k]
        t = time.perf_counter()
        rc, st = nat.restore_pages(paths[a:b], FILE, b"".join(keys[a:b]), P, L, ROW_KV, ROW_IDX, PAYLOAD, HDR, [0] * (b - a), [P] * (b - a),
                                   [i * P for i in range(b - a)], int(allsl.ctypes.data) + 8 * a * P, kbase, vbase,
                                   int(stages[k % 2].ctypes.data), (b - a) * P, threads)
        assert rc == b - a, (rc, st)
        return time.perf_counter() - t

    t_all = time.monotonic()
    fut = pool.submit(run, 0)
    for k in range(len(batches)):
        t = time.monotonic()
        tm["pages"] += fut.result()
        tm["read_wait"] += time.monotonic() - t
        fut = pool.submit(run, k + 1) if k + 1 < len(batches) else None
    pool.shutdown()
    return time.monotonic() - t_all, tm


def _hog(stop):
    x = 0
    while not stop.is_set():
        x += 1


def test_restore_v1_against_v2(pages):
    paths, keys, crc = pages
    mib = len(paths) * FILE / 2**20
    print(f"\nL3D-BENCH {len(paths)} pages x {FILE / 1024:.0f} KiB = {mib:.0f} MiB, batch {BATCH} pages")
    for hog in (False, True):
        for ver in ("V1", "V2", "V3", "V1", "V2", "V3"):
            stop = threading.Event()
            th = threading.Thread(target=_hog, args=(stop,), daemon=True) if hog else None
            if th:
                th.start()
                time.sleep(0.05)
            try:
                wall, tm = _run_v3(paths, keys, crc) if ver == "V3" else _run(paths, keys, crc, ver == "V2")
            finally:
                stop.set()
                if th:
                    th.join()
            print(f"L3D-BENCH {ver} {'GIL busy' if hog else 'GIL free'}: {mib / wall:6.0f} MiB/s ({wall * 1e3:5.0f} ms) | "
                  + " ".join(f"{k}={v * 1e3:.0f} ms" for k, v in tm.items()))


def test_the_real_restore_per_link_beside_a_busy_gil(monkeypatch, tmp_path):
    """The real L3D._restore on the CPU harness (12 pages of the harness geometry, one page per batch: 12 batches), once with the GIL free
    and once beside a thread that keeps it busy: what a link costs extra under the busy GIL, divided by ~5 ms (the switch interval), is
    how often that link hands the GIL back per restore -- the count a bigger batch or fewer calls cut."""
    import test_formhp_l3d_1221 as T

    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = T._session(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    print()
    for hog in (False, True, False, True):
        s2 = T._Server(monkeypatch, root)
        s2.l3.batch_pages = 1
        stop = threading.Event()
        th = threading.Thread(target=_hog, args=(stop,), daemon=True) if hog else None
        if th:
            th.start()
            time.sleep(0.05)
        try:
            _req, _lk, rj = s2.arrive_and_restore(f"b{int(hog)}", nxt)
        finally:
            stop.set()
            if th:
                th.join()
        assert rj is not None and rj.ok, rj and rj.why
        print(f"L3D-HARNESS {'GIL busy' if hog else 'GIL free'}: total={rj.read_ms:6.1f} ms | "
              + " ".join(f"{k}={v:.1f}" for k, v in sorted(rj.tm.items())))


def test_the_arrival_lookup_cost_on_the_scheduler_thread():
    """What the arrival's disk question costs the scheduler thread for a prompt the card does not cover (asked at
    the arrival, a miss never holds): the page-hash chain over the request's limit (native) + the key list + the index run."""
    from flliper.srt import formhp_l3d as L3

    idx = nat.KeyIndex(1 << 16) if hasattr(nat, "KeyIndex") else None
    print()
    for n in (8192, 60000, 262144):
        toks = list(np.random.default_rng(3).integers(0, 150000, n))
        from array import array

        t = array("q", toks)
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            hexes = L3.page_hexes(t, (n - 2) // 64, 64, None)
            keys = [L3.key64(h) for h in hexes]
            if idx is not None:
                idx.run(keys)
            best = min(best, time.perf_counter() - t0)
        print(f"L3D-ARRIVAL n={n:6d} pages={len(hexes):5d}: hash chain + keys + run = {best * 1e3:.2f} ms (best of 5)")
