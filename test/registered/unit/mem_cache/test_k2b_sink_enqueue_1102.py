# SPDX-License-Identifier: Apache-2.0
"""K2B-1102 point 4b: the claim-room sink costs the scheduler thread nothing -- its scheduler side only reads the
write-behind's record and queues; the disk write and its CRC (``HiCacheFile.arena_secure_to_disk``, zlib.crc32 at
~5 GB/s = ~23 ms per 115 MiB anchor) run on the write-behind / hand-over threads.

State at 006d2e3f1 (established, not changed here): every production caller of ``arena_secure_to_disk`` on the
claim / clock / drop path already uses the scheduler form (S109b/S109d/S109-A2/A3: ``l3_secured.check`` /
``verify_candidates`` / ``ArenaMambaPoolHost._secure_before_drop`` / ``_arena_evict_to_disk`` -> ``hand_over``); the
writer forms (``*_now``) have no production caller. This module pins that down with a guard and MEASURES the
scheduler side while a 40 ms CRC / copy stand-in runs in the background. CPU only, the real C arena.
"""
from __future__ import annotations

import os
import shutil
import statistics
import threading
import time
import zlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.mem_cache import l3_secured as L3S  # noqa: E402

L3_ASYNC_REAL = True   # keep the scheduler forms (the conftest seam would swap in the writer forms)
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc (real C arena)")


def _arena(tmp_path, n):
    from test_s109_backup_wall_aux_leaves_1020 import _unreferenced_full_arena

    return _unreferenced_full_arena(tmp_path, n)   # its backend's arena_secure_to_disk / _stat_stems RAISE


class _Background:
    """The writer thread's 40 ms rounds: ``crc`` = zlib.crc32 over a 115 MiB anchor-sized buffer (the sink's CRC,
    GIL released by zlib), ``dma`` = a GIL-free wait (sleep-poll) like the copier's C++ wait."""

    def __init__(self, mode):
        self.mode, self.stop, self.rounds = mode, threading.Event(), 0
        self.buf = memoryview(np.ones(115 << 20, dtype=np.uint8)) if mode == "crc" else None
        self.t = threading.Thread(target=self._run, daemon=True, name="k2b-sink-standin")

    def _run(self):
        while not self.stop.is_set():
            t_end = time.perf_counter() + 0.040
            while time.perf_counter() < t_end:
                if self.buf is not None:
                    zlib.crc32(self.buf)
                else:
                    time.sleep(0.0002)
            self.rounds += 1

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join(5.0)


def _q(xs):
    s = sorted(xs)
    return statistics.median(s), s[int(0.9 * len(s)) - 1], s[-1]


@pytest.mark.parametrize("mode", ["dma", "crc"])
def test_sink_scheduler_side_is_enqueue_only_and_under_one_ms(tmp_path, mode):
    """The claim's room (``_evict_for_claim``: the clock over a FULL arena whose COMPLETE pages have no L3 copy yet)
    and the clock's sink check (``verify_candidates``) never call the writer (its stand-in RAISES), queue the pages for
    the write-behind, and cost < 1 ms each while a 40 ms CRC / wait runs in the background. Pre-S109d (the writer
    form ``verify_candidates_now`` in the scheduler thread) this raised: the sink wrote + CRC'd inline."""
    p, arena, slots = _arena(tmp_path, 256)
    cands = [(int(s), 0, 0, int(arena.slot_bytes)) for s in slots]
    claim, verify = [], []
    with _Background(mode) as bg:
        time.sleep(0.05)
        for _ in range(30):
            t0 = time.perf_counter()
            assert p._evict_for_claim(arena, 4) == 0, "no page has an L3 copy: nothing freed, nothing written"
            claim.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            res = L3S.verify_candidates(arena, cands, p._backend, writer="claim_room")
            verify.append((time.perf_counter() - t0) * 1e3)
            assert res["written"] == 0 and res["uncopied"] == len(cands)
            time.sleep(0.005)
        assert bg.rounds >= 3, "the background stand-in must run throughout"
    assert set(getattr(arena, "_l3wb_urgent", set())) == set(slots), "every uncopied page is queued for the write-behind"
    mc, pc, xc = _q(claim[2:])
    mv, pv, xv = _q(verify[2:])
    print("K2B sink scheduler-side ms [%s]: claim-room median=%.3f p90=%.3f max=%.3f | verify median=%.3f p90=%.3f "
          "max=%.3f (256-slot full arena, background rounds=%d)" % (mode, mc, pc, xc, mv, pv, xv, bg.rounds))
    assert pc < 1.0 and pv < 1.0, (claim, verify)


def test_the_writer_form_on_the_scheduler_thread_is_caught(tmp_path, monkeypatch):
    """The guard is live: the pre-S109d form (the writer's ``verify_candidates_now``) on the scheduler path reaches
    the sink -- whose stand-in raises."""
    p, arena, slots = _arena(tmp_path, 8)
    monkeypatch.setattr(L3S, "verify_candidates", L3S.verify_candidates_now)
    with pytest.raises(AssertionError, match="no L3 write"):
        L3S.verify_candidates(arena, [(int(s), 0, 0, int(arena.slot_bytes)) for s in slots], p._backend)
