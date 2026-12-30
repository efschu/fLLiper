# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-L3-CHECK): a recurrent state read back from the disk is checked in ONE pass over its bytes, by several threads.

Start 16g2 (7a43071145), 24.12.2026: a question that comes back to a conversation waited 98 to 361 ms for its state, 82 of 116 questions of the agent set. pd-v100 on that very disk: the file is in memory in
34 ms, buffered or not. The rest were three passes over its 115 MB on one thread: the CRC of the file, a CRC a layer, every number finite. What is checked and what happens to a state that fails stays as it was."""
from __future__ import annotations

import os
import random
import shutil
import sys
import threading
import types
import zlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import test_l3_state_finite_1102 as W
from flliper.srt.mem_cache import hicache_storage as hs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
KINDS = {"f4": np.float32, "f2": np.float16, "bf16": np.uint16}


def test_the_joined_crc_is_zlibs():
    r = random.Random(5)
    for _ in range(400):
        d = os.urandom(r.randint(0, 6000))
        p = [0, *sorted(r.randint(0, len(d)) for _ in range(r.randint(0, 7))), len(d)]
        assert hs.crc32_joined((zlib.crc32(d[a:b]), b - a) for a, b in zip(p, p[1:])) == zlib.crc32(d)


def _any(r, gap=False):
    """A layout of one to nine layers with one to three extents each, in any order over the blob, and the blob with some numbers that are none."""
    ext = [[(random.Random(r.random()).choice(list(KINDS)), 4 * r.randint(1, 900)) for _ in range(r.randint(1, 3))] for _ in range(r.randint(1, 9))]
    flat = [(l, i) for l, es in enumerate(ext) for i in range(len(es))]
    r.shuffle(flat)
    at, off = {}, 0
    for l, i in flat:
        at[(l, i)], off = off, off + ext[l][i][1] + (4 if gap and (l, i) == flat[-1] and len(flat) > 1 else 0)
    total = off
    buf = np.frombuffer(np.random.default_rng(r.randint(0, 1 << 30)).standard_normal(total // 4 + 1).astype(np.float32).tobytes()[:total], np.uint8).copy()
    layout = [[(at[(l, i)], n, 0, k) for i, (k, n) in enumerate(es)] for l, es in enumerate(ext)]
    for es in layout:
        for o, n, _z, k in es:
            v = buf[o: o + n].view(KINDS[k])
            if k == "bf16":
                v[(v & 0x7F80) == 0x7F80] = 0x3F80
            else:
                v[~np.isfinite(v)] = 1.0
            if r.random() < 0.25:
                v[r.randrange(v.size)] = {"f4": np.nan, "f2": np.inf, "bf16": 0xFF80}[k]
    return layout, total, buf


@pytest.mark.parametrize("seed", range(40))
def test_it_says_what_the_one_thread_said_and_the_crc_of_the_whole(seed, monkeypatch):
    r = random.Random(seed)
    layout, total, buf = _any(r)
    monkeypatch.setattr(hs, "_STATE_LAYOUTS", {total: layout})
    got, was = hs.state_check_mt(memoryview(buf), total, r.choice([2, 5, 8])), hs.state_check(memoryview(buf), total)
    assert got.pop("crc32") == zlib.crc32(buf) and got == was
    assert hs.state_check_mt(memoryview(buf), total + 4, 8) is None                       # no layout: nothing is said


def test_bytes_the_layout_does_not_name_leave_the_crc_to_the_one_thread(monkeypatch):
    for seed in range(20):
        layout, total, buf = _any(random.Random(seed), gap=True)
        monkeypatch.setattr(hs, "_STATE_LAYOUTS", {total: layout})
        n = sum(e[1] for es in layout for e in es)
        assert (hs.state_check_mt(memoryview(buf), total, 4)["crc32"] is None) == (n < total)


# ---- the read itself ---------------------------------------------------------------------------------------------------------------------------------------------------------------

class _Slots(W._Arena):
    """... that a fill reads into: claimed slots become complete, or go back."""

    def __init__(self, n):
        super().__init__([bytes(W.TOTAL)] * n)
        self.done, self.freed = [], []

    def slot_ptr(self, slot):
        return int(self.buf[int(slot)].ctypes.data)

    def complete_slots(self, slots, gens, _ext):
        self.done += list(slots)
        return [1] * len(slots)

    def free_if_gen(self, slots, _gens, reason=""):
        self.freed += list(slots)
        return [1] * len(slots)


def _read(tmp_path, monkeypatch, change=None, seen=None):
    """Two states with their sidecars on the disk, read back by the real fill -> (what the fill delivers, arena, store folder, the lists)."""
    fake, root, ev = W._store(tmp_path, monkeypatch)
    blobs = [W._blob(1), W._blob(2)]
    stems = ["a.mamba_M", "b.mamba_M"]
    for st, b in zip(stems, blobs):
        p = root / (st + ".bin")
        p.write_bytes(b)
        hs.l3_csum_write(str(p), zlib.crc32(b), W.TOTAL, extra={"finite": True})
    if change:
        change(root / "b.mamba_M.bin")
    fake._fill_read_paths = lambda ss: [str(root / (s + ".bin")) for s in ss]
    fake._l3_read_with_progress = lambda arena, pio, todo, paths, total, ptrs: (list(pio.read_pages(paths, [total] * len(paths), [((0, total),)] * len(paths), ptrs, True)), 1)
    arena, out, stats = _Slots(2), [None, None], {"filled": 0, "todo": 0, "threads": 0}
    hs.HiCacheFile._arena_fill_read_todo(fake, arena, [(0, 0, 1, stems[0]), (1, 1, 1, stems[1])], W.TOTAL, out, stats)
    return out, arena, root, blobs


def _nan(p):
    b = W._blob(2, poison_layer=3)
    p.write_bytes(b)
    hs.l3_csum_write(str(p), zlib.crc32(b), W.TOTAL)                                        # its CRC is right: only the numbers say it


def _bit(p):
    b = bytearray(p.read_bytes())
    b[W.PER + 5] ^= 1
    p.write_bytes(bytes(b))


def _no_side(p):
    os.unlink(str(p) + hs.L3_CSUM_SUFFIX)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (pageio)")
@pytest.mark.parametrize("threads", ["1", "8"])
@pytest.mark.parametrize("change, second, aside", [(None, True, None), (_nan, False, hs.L3_STATE_BAD_SUFFIX), (_bit, False, hs.L3_CSUM_BAD_SUFFIX), (_no_side, True, None)])
def test_what_comes_back_is_the_same_with_one_thread_and_with_eight(tmp_path, monkeypatch, threads, change, second, aside):
    monkeypatch.setenv(hs.L3_CHECK_THREADS_ENV, threads)
    out, arena, root, blobs = _read(tmp_path, monkeypatch, change)
    assert out == [0, 1 if second else None] and arena.done == ([0, 1] if second else [0]) and arena.freed == ([] if second else [1])
    assert bytes(arena.buf[0]) == blobs[0] and (not second or bytes(arena.buf[1]) == blobs[1])
    left = sorted(x.name for x in root.iterdir() if x.name.startswith("b.mamba"))
    assert (("b.mamba_M.bin" in left) is second) and (aside is None or any(x.endswith(aside) for x in left)), left


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (pageio)")
def test_one_pass_over_the_bytes_and_the_switch(tmp_path, monkeypatch):
    n, who = {"crc": 0}, set()
    real = zlib.crc32

    def crc32(b, *a):
        n["crc"] += len(b)
        who.add(threading.current_thread().name.split("_")[0])
        return real(b, *a)

    monkeypatch.setattr(zlib, "crc32", crc32)
    (tmp_path / "x").mkdir(), (tmp_path / "y").mkdir()
    base = 2 * W.TOTAL                                                                      # (what this test writes)
    monkeypatch.delenv(hs.L3_CHECK_THREADS_ENV, raising=False)
    assert hs.l3_check_threads() == 8
    _read(tmp_path / "x", monkeypatch)
    assert n["crc"] == base + 2 * W.TOTAL and "l3-check" in who
    n["crc"] = 0
    monkeypatch.setenv(hs.L3_CHECK_THREADS_ENV, "1")
    _read(tmp_path / "y", monkeypatch)
    assert n["crc"] == base + 2 * 2 * W.TOTAL                                               # as it was: the file, then layer by layer
    monkeypatch.setenv(hs.L3_CHECK_THREADS_ENV, "viele")
    assert hs.l3_check_threads() == 8
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert hs.L3_CHECK_THREADS_ENV in NAMES


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (pageio)")
def test_a_check_that_fails_by_itself_leaves_it_to_the_one_thread(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(hs, "state_check_mt", lambda *a: 1 / 0)
    out, arena, _root, _b = _read(tmp_path, monkeypatch, _bit)
    assert out == [0, None] and arena.freed == [1] and any("FORMHP-L3-CHECK" in r.getMessage() for r in caplog.records)
