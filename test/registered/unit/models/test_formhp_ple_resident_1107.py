"""formhp-pleresident-1107 (FORMHP-PLE-RESIDENT / FORMHP-PLE-WARM): the pages of the checkpoint-mapped PLE table are resident when the GPU reads them.

Cause (gpucore.789 / .1286 / .788, rev 2e8632409d / 31ddc0f8b5): the GPU's first HMM read of a COLD page of the 50 GB file mapping is the Xid 13 / 31 in
``_gather_ple_embedding_gated_kernel`` (block 340 in the first two cores, block 15 in the third: the seeded PF-graph reference gather, rows 84032667 and
307465031 of 320 M, file offsets 13445643090 and 49194821330, inside the table and the file). Fix: the mapping is locked / populated where it is made,
every HMM-bound eager gather warms its pages on the host first (waits), a census thread says what is resident. Nothing touches the GPU kernels or a capture.

Pinned: row -> page arithmetic, the cold set and its populate (injected mincore / madvise, deterministic), the lock slices and the populate fallback,
the fully-locked fast path (no read of the ids), the call site in ``_gather_rows`` (before the kernel, never for an armed verify round, never in a
capture), the census line, a real-syscall smoke test on a temp file, the switches (default ON)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import logging
import mmap
import tempfile
import threading
import time
import types
from unittest import mock

import numpy as np
import pytest
import torch

from flliper.srt import formhp_ple_resident as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

PAGE = R.PAGE
ROWB = 160


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from flliper.srt import formhp_capture_gate as G

    # the pre-M1 tests inject mincore / madvise on made-up addresses: no real mlock there (the M1 tests below switch the budget on explicitly)
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", "0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)      # the desk has no device: the fake CUDA ids below must not ask the driver
    R.reset_for_tests()
    G.reset_for_tests()
    yield
    R.reset_for_tests()
    G.reset_for_tests()


def _table(bases, shard_rows=1000, total=4000):
    return types.SimpleNamespace(bases=list(bases), shard_rows=shard_rows, total_rows=total, row_bytes=ROWB)


def test_row_pages_follow_the_shard_base_and_the_row_stride():
    t = _table([10 * PAGE + 100, 500 * PAGE + 4000])
    pages = R.row_pages(t, np.array([0, 25, 1000, 1001, 7, 99999, -3]), 0, 2000)
    # row 0: [10P+100, +159]; row 25: 10P+100+4000 = 10P+4100 -> page 11; row 1000 = shard 1 row 0: 500P+4000 .. +159 crosses into page 501; ids out of range name nothing
    assert pages.tolist() == sorted({10 * PAGE, 11 * PAGE, 500 * PAGE, 501 * PAGE, (500 * PAGE + 4000 + 160) // PAGE * PAGE,
                                     (10 * PAGE + 100 + 7 * ROWB) // PAGE * PAGE})
    assert R.row_pages(t, np.array([5000]), 0, 2000).size == 0


def test_warm_populates_exactly_the_cold_pages_and_waits_for_them():
    t = _table([0x100000, 0x900000])
    cold = {0x100000, 0x101000}
    seen = []

    def fake_mincore(addr, n, vec):
        vec[0] = 0 if int(addr.value) in cold else 1
        return 0

    def fake_madvise(addr, n, adv):
        seen.append((int(addr.value), int(n.value), int(adv.value)))
        cold.discard(int(addr.value))      # the populate makes it resident
        return 0

    ids = np.array([0, 25, 1000])         # pages 0x100000, 0x101000 (row 25 at +4000 -> 0x100fa0..0x101040), 0x900000
    st = R.warm_rows(t, ids, vocab_start=0, vocab_end=4000, mincore=fake_mincore, madvise=fake_madvise)
    assert st["cold_before"] == 2 and st["populated"] == 2 and st["still_cold"] == 0 and st["pages"] == 3 and st["warm_ms"] >= 0
    assert sorted(a for a, _n, _adv in seen) == [0x100000, 0x101000]
    assert all(n == PAGE and adv == R.MADV_POPULATE_READ for _a, n, adv in seen)
    assert R.WARM["calls"] == 1 and R.WARM["cold_before"] == 2 and R.WARM["still_cold"] == 0


def test_a_page_the_populate_could_not_make_resident_is_still_cold_and_logged_as_a_warning(caplog):
    t = _table([0x100000])
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        st = R.warm_rows(t, np.array([0]), vocab_start=0, vocab_end=1000, mincore=lambda a, n, v: (v.__setitem__(0, 0) or 0), madvise=lambda a, n, adv: 1)
    assert st["cold_before"] == 1 and st["populated"] == 0 and st["still_cold"] == 1
    msg = [r for r in caplog.records if "FORMHP-PLE-WARM" in r.getMessage()]
    assert msg and msg[0].levelno == logging.WARNING and "still_cold=1" in msg[0].getMessage() and "cold_before=1" in msg[0].getMessage()


def test_a_warm_table_costs_one_mincore_per_page_and_no_populate():
    t = _table([0x100000])
    calls = []
    st = R.warm_rows(t, np.arange(0, 30), vocab_start=0, vocab_end=1000, mincore=lambda a, n, v: (v.__setitem__(0, 1) or 0), madvise=lambda *a: calls.append(a) or 0)
    assert st["cold_before"] == 0 and calls == [] and st["pages"] >= 1


def test_pin_locks_in_slices_then_populates_what_the_lock_refused(monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "lock")
    monkeypatch.setattr(R, "SLICE_BYTES", 4 * PAGE)
    locks, pops = [], []

    def ml(addr, n):
        locks.append(int(n.value))
        return 0 if len(locks) <= 2 else -1          # the third slice is refused (RLIMIT_MEMLOCK)

    st = R.pin_resident(0x400000, 10 * PAGE, "x", mlock=ml, madvise=lambda a, n, adv: pops.append((int(a.value), int(n.value))) or 0)
    assert st["locked"] == 8 * PAGE and st["populated"] == 2 * PAGE and st["mode"] == "lock+populate"
    assert pops == [(0x400000 + 8 * PAGE, 2 * PAGE)]  # the rest, from where the lock stopped
    assert R._PIN["locked"] == 8 * PAGE


def test_pin_default_warm_never_locks_or_populates_the_whole_file(monkeypatch):
    monkeypatch.delenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", raising=False)
    assert R.mode() == "warm"
    st = R.pin_resident(0x400000, 8 * PAGE, "x", mlock=lambda *a: pytest.fail("no whole-file lock by default"),
                        madvise=lambda *a: pytest.fail("no whole-file populate by default"))
    assert st["locked"] == 0 and st["populated"] == 0 and R._PIN["mode"] == "warm"
    R.register("f", 0x400000, 8 * PAGE)
    assert R.warm_enabled() and R.warm_needed()          # the gathers still warm their own pages


def test_pin_all_locked_populate_mode_and_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "lock")
    monkeypatch.setattr(R, "SLICE_BYTES", 4 * PAGE)
    st = R.pin_resident(0x400000, 8 * PAGE, "x", mlock=lambda a, n: 0, madvise=lambda *a: 0)
    assert st["mode"] == "lock" and st["locked"] == 8 * PAGE and st["populated"] == 0
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "populate")
    st = R.pin_resident(0x400000, 8 * PAGE, "x", mlock=lambda a, n: pytest.fail("no lock in populate mode"), madvise=lambda *a: 0)
    assert st["mode"] == "populate" and st["populated"] == 8 * PAGE
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "off")
    st = R.pin_resident(0x400000, 8 * PAGE, "x", mlock=lambda *a: pytest.fail("off"), madvise=lambda *a: pytest.fail("off"))
    assert st["locked"] == 0 and st["populated"] == 0


def test_a_fully_locked_table_needs_no_warm_and_no_read_of_the_ids():
    R.register("f", 0x400000, 8 * PAGE)
    assert R.warm_needed()                                  # registered, not locked: warm
    R._PIN.update(locked=8 * PAGE)
    assert not R.warm_needed() and R.WARM["locked_skips"] == 1


def test_real_syscalls_on_a_temp_file_pin_sample_and_warm(monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_TABLE_RESIDENT", "lock")
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(os.urandom(2 * 1024 * 1024))
        path = f.name
    try:
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        addr, n = int(mm.ctypes.data), int(mm.shape[0])
        R.register(path, addr, n)
        st = R.pin_resident(addr, n, "tmp")
        assert st["locked"] + st["populated"] >= n - PAGE or st["errno"] != 0     # locked, populated, or a named refusal
        s = R.sample()
        assert s["total"] == n and (s["resident"] == -1 or s["resident"] >= n - PAGE)
        t = _table([addr], shard_rows=2 * 1024 * 1024 // ROWB - 1, total=2 * 1024 * 1024 // ROWB - 1)
        w = R.warm_rows(t, np.arange(0, 6000, 7), vocab_start=0, vocab_end=t.total_rows)
        assert w["still_cold"] == 0 and w["pages"] > 100
        line = R._CLOCK.line("boot")
        assert "FORMHP-PLE-RESIDENT boot: resident_mib=" in line and "locked_mib=" in line and "pin=" in line
        del mm
    finally:
        os.unlink(path)


class _Plain:
    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        return lambda *a, **k: self.calls.append("kernel")


def _gather(stager, pread=None, calls=None):
    from flliper.srt.models import qwen4_exp as q

    calls = [] if calls is None else calls
    emb = types.SimpleNamespace(
        embedding_dim=160, _ckpt_backend=True, _ckpt_pread=pread, _ckpt_prefetcher=None, _decode_stager=stager, _block_d=256,
        shard_indices=types.SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=4000))
    table = types.SimpleNamespace(bases_on=lambda d: None, shard_rows=1000, dtype=torch.bfloat16, embedding_dim=160, total_rows=4000, bases=[1], row_bytes=ROWB)
    ids = torch.arange(8, dtype=torch.int64)
    out = torch.empty(8, 160, dtype=torch.bfloat16)
    with mock.patch.object(q, "_gather_ple_embedding_from_shards_kernel", _Plain(calls)), \
            mock.patch.object(R, "warm_needed", lambda: True), \
            mock.patch.object(R, "warm_gather", lambda *a, **k: calls.append("warm")):
        q.Qwen4ExpPinnedHostEmbedding._gather_rows(emb, table, ids, out, 256)
    return calls


def test_the_gather_warms_before_the_hmm_kernel_and_not_for_an_armed_verify_round():
    assert _gather(None) == ["warm", "kernel"]                                                   # before the kernel
    armed = types.SimpleNamespace(verify_armed=True, launch=lambda *a, **k: False)
    assert _gather(armed) == ["kernel"]                                                           # the staged round: its rows are the stage's
    idle = types.SimpleNamespace(verify_armed=False, launch=lambda *a, **k: False)
    assert _gather(idle) == ["warm", "kernel"]


def test_a_gather_in_the_pread_range_does_not_warm_the_mapping():
    class P:
        def wants(self, ids):
            return True

        def gather_into(self, *a, **k):
            return a[1]

    assert _gather(None, pread=P()) == []


def test_source_wiring_and_switches():
    import pathlib

    src = pathlib.Path(R.__file__).resolve().parents[0].joinpath("models", "qwen4_exp.py").read_text()
    i = src.index("def _gather_rows(")
    body = src[i: src.index("    def allocate_output(", i)]
    assert body.index("_res.warm_gather(") < body.index("pread.gather_into(") < body.index("_gather_ple_embedding_from_shards_kernel[")
    assert ".cpu()" not in body[: body.index("pread.gather_into(")]        # M2: the call site itself reads nothing back; host_ids() does, gated
    tab = pathlib.Path(R.__file__).resolve().parents[0].joinpath("models", "qwen4_exp_ple_table.py").read_text()
    j = tab.index("def map_ple_table_from_checkpoint(")
    assert tab.index("_res.pin_resident(", j) < tab.index("header, data_start = headers[path]", j)        # at the mmap, not in the gather path
    from flliper.srt.environ import envs

    assert str(envs.FLLIPER_QWEN4_PLE_TABLE_RESIDENT.get()) == "warm" and envs.FLLIPER_QWEN4_PLE_WARM_BEFORE_GATHER.get() is True
    assert float(envs.FLLIPER_QWEN4_PLE_RESIDENT_EVERY_S.get()) == 60.0 and envs.FLLIPER_QWEN4_PLE_RESIDENT_REPAIR.get() is True
    srcm = pathlib.Path(R.__file__).read_text()
    assert "synchronize()" not in srcm and "torch.cuda.Stream(" not in srcm and "cuda.Event(" not in srcm      # no stream, no event of its own: nothing for a capture to leave unjoined


def test_m1_m2_switches_are_on_by_default(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", raising=False)
    monkeypatch.delenv("FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS", raising=False)
    assert int(envs.FLLIPER_QWEN4_PLE_WARM_LOCK_MIB.get()) == 1024 and int(envs.FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS.get()) == 8192
    import resource

    monkeypatch.setattr(R, "_memlock_limit", lambda: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))       # the rig's container: memlock unlimited
    assert R.lock_budget_pages() == 1024 * (1 << 20) // PAGE
    monkeypatch.setattr(R, "_memlock_limit", lambda: (8 << 20, 8 << 20))                                      # a finite limit: half of it, never beyond what mlock would refuse
    assert R.lock_budget_pages() == (4 << 20) // PAGE


def test_the_census_thread_logs_at_boot_and_repairs_an_unlocked_cold_mapping(monkeypatch, caplog):
    calls = []
    R._PIN.update(mode="warm")
    monkeypatch.setattr(R, "sample", lambda: {"resident": 4 * PAGE, "total": 8 * PAGE, "cold": 4 * PAGE, "locked": 0, "mincore_ms": 1.0})
    monkeypatch.setattr(R, "repair", lambda limit_bytes=0: pytest.fail("warm mode never re-reads the whole file"))
    assert "pin=warm" in R._CLOCK.line("periodic")
    R._PIN.update(mode="populate")
    monkeypatch.setattr(R, "repair", lambda limit_bytes=0: calls.append(1) or 4 * PAGE)
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        line = R._CLOCK.line("periodic")
    assert calls == [1] and "repaired_mib=0" in line or "cold_mib=" in line
    assert "FORMHP-PLE-RESIDENT periodic" in line


# ----------------------------------------------------------------------------------------------------------------------------------
# M1 (formhp-plewarm-lock-1107): the pages of a gather are LOCKED in a budgeted LRU -- still_cold 0, oldest unlocked, mlock refusal named
# ----------------------------------------------------------------------------------------------------------------------------------
class _Sys:
    """Fake mincore / madvise / mlock / munlock over a set of resident and a set of locked pages."""

    def __init__(self, cold=(), mlock_rc=0, errno_=0, evict_unlocked=False):
        self.cold = set(cold)
        self.locked = set()
        self.ml, self.mu, self.pop = [], [], []
        self.mlock_rc, self.errno_ = mlock_rc, errno_

    def mincore(self, addr, n, vec):
        vec[0] = 0 if int(addr.value) in self.cold else 1
        return 0

    def madvise(self, addr, n, adv):
        self.pop.append(int(addr.value))
        self.cold.discard(int(addr.value))
        return 0

    def mlock(self, addr, n):
        if self.mlock_rc:
            ctypes.set_errno(self.errno_)
            return self.mlock_rc
        a, ln = int(addr.value), int(n.value)
        self.ml.append((a, ln // PAGE))
        self.locked.update(a + k * PAGE for k in range(ln // PAGE))
        return 0

    def munlock(self, addr, n):
        a, ln = int(addr.value), int(n.value)
        self.mu.append((a, ln // PAGE))
        self.locked.difference_update(a + k * PAGE for k in range(ln // PAGE))
        return 0


def _lock_env(monkeypatch, mib=1024, runs=8192):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", str(mib))
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_WARM_LOCK_RUNS", str(runs))


def _pages(*idx, base=0x100000):
    return np.array([base + i * PAGE for i in idx], dtype=np.int64)


def test_runs_of_coalesces_adjacent_pages():
    assert R.runs_of(_pages(0, 1, 2, 5, 7, 8)) == [(0x100000, 3), (0x100000 + 5 * PAGE, 1), (0x100000 + 7 * PAGE, 2)]
    assert R.runs_of(np.zeros(0, dtype=np.int64)) == []


def test_a_warmed_gather_is_locked_and_still_cold_is_zero(monkeypatch):
    _lock_env(monkeypatch)
    t = _table([0x100000])
    sysm = _Sys(cold={0x100000, 0x101000})
    st = R.warm_rows(t, np.array([0, 25]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise, mlock=sysm.mlock, munlock=sysm.munlock)
    assert st["cold_before"] == 2 and st["still_cold"] == 0                       # read in, then held
    assert st["locked_new"] == st["pages"] == 2 and st["locked_pages"] == 2 and st["evicted"] == 0 and st["lock_failed"] == 0
    assert sysm.ml == [(0x100000, 2)] and sysm.locked == {0x100000, 0x101000}     # ONE mlock for the run of two pages
    assert R.lock_state()["locked_pages"] == 2


def test_the_budget_unlocks_the_oldest_gathers_never_the_current_one(monkeypatch):
    _lock_env(monkeypatch)
    monkeypatch.setattr(R, "lock_budget_pages", lambda: 4)
    sysm = _Sys()
    a, b, c = _pages(0, 1, 2), _pages(10, 11, 12), _pages(20, 21, 22)
    r = R.lock_gather(a, mlock=sysm.mlock, munlock=sysm.munlock)
    assert r["locked_new"] == 3 and r["evicted"] == 0 and sysm.mu == []
    r = R.lock_gather(b, mlock=sysm.mlock, munlock=sysm.munlock)                   # 6 > 4: the oldest gather goes
    assert r["evicted"] == 3 and sysm.mu == [(0x100000, 3)] and sysm.locked == set(int(p) for p in b) and r["pages"] == 3
    r = R.lock_gather(c, mlock=sysm.mlock, munlock=sysm.munlock)
    assert r["evicted"] == 3 and sysm.locked == set(int(p) for p in c)
    big = _pages(*range(100, 110))                                                  # one gather above the budget: kept whole (the budget is a planning target)
    r = R.lock_gather(big, mlock=sysm.mlock, munlock=sysm.munlock)
    assert r["locked_new"] == 10 and sysm.locked == set(int(p) for p in big) and r["pages"] == 10


def test_a_page_a_newer_gather_touched_survives_the_eviction_of_the_older_one(monkeypatch):
    _lock_env(monkeypatch)
    monkeypatch.setattr(R, "lock_budget_pages", lambda: 4)
    sysm = _Sys()
    R.lock_gather(_pages(0, 1, 2), mlock=sysm.mlock, munlock=sysm.munlock)
    r = R.lock_gather(_pages(2, 10, 11), mlock=sysm.mlock, munlock=sysm.munlock)    # page 2 reused: already locked, now owned by the newer gather
    assert r["locked_new"] == 2                                                    # only 10, 11 are new mlock work
    assert r["evicted"] == 2 and sysm.locked == {0x100000 + 2 * PAGE, 0x100000 + 10 * PAGE, 0x100000 + 11 * PAGE}   # 0 and 1 unlocked, 2 kept
    assert not any(a <= 0x100000 + 2 * PAGE < a + n * PAGE for a, n in sysm.mu)


def test_the_runs_cap_bounds_the_vma_splits(monkeypatch):
    _lock_env(monkeypatch, runs=3)
    sysm = _Sys()
    R.lock_gather(_pages(0, 2, 4), mlock=sysm.mlock, munlock=sysm.munlock)         # 3 runs
    r = R.lock_gather(_pages(10, 12), mlock=sysm.mlock, munlock=sysm.munlock)      # +2 runs > 3: the older gather's runs go
    assert r["evicted"] == 3 and r["runs"] == 2 and sysm.locked == {0x100000 + 10 * PAGE, 0x100000 + 12 * PAGE}


def test_an_mlock_refusal_is_named_the_pages_stay_populated_and_locking_rests(monkeypatch, caplog):
    _lock_env(monkeypatch)
    t = _table([0x100000])
    sysm = _Sys(cold={0x100000}, mlock_rc=-1, errno_=12)
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        st = R.warm_rows(t, np.array([0]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise, mlock=sysm.mlock, munlock=sysm.munlock)
    assert st["still_cold"] == 0 and st["populated"] == 1 and sysm.pop == [0x100000]     # POPULATE read it in; the gather never stops
    assert st["lock_failed"] == 1 and st["lock_errno"] == 12 and st["locked_new"] == 0
    msgs = [r.getMessage() for r in caplog.records]
    assert any("mlock refused" in m and "ENOMEM" in m and "errno=12" in m for m in msgs)
    assert any(r.levelno == logging.WARNING and "lock_failed=1" in r.getMessage() for r in caplog.records)
    # rests 10 s: the next gather does not call mlock again
    sysm.mlock_rc = 0
    r2 = R.lock_gather(_pages(5), mlock=sysm.mlock, munlock=sysm.munlock, now=time.monotonic() + 1.0)
    assert r2["locked_new"] == 0 and r2["failed"] == 1 and sysm.ml == []
    r3 = R.lock_gather(_pages(5), mlock=sysm.mlock, munlock=sysm.munlock, now=time.monotonic() + 11.0)
    assert r3["locked_new"] == 1


def test_a_refusal_with_older_gathers_held_releases_them_and_retries_once(monkeypatch):
    _lock_env(monkeypatch)                                                  # budget far above: the refusal is the host's limit (RLIMIT_MEMLOCK / max_map_count)
    sysm = _Sys()
    real_ml = sysm.mlock

    def limited(addr, n):
        if len(sysm.locked) + int(n.value) // PAGE > 3:                     # the limit allows 3 locked pages
            ctypes.set_errno(12)
            return -1
        return real_ml(addr, n)

    R.lock_gather(_pages(0, 1, 2), mlock=limited, munlock=sysm.munlock)
    r = R.lock_gather(_pages(10, 11), mlock=limited, munlock=sysm.munlock)
    assert r["failed"] == 0 and r["errno"] == 0 and r["locked_new"] == 2    # the older gather was released, the retry took the pages
    assert r["evicted"] == 3 and sysm.locked == {0x100000 + 10 * PAGE, 0x100000 + 11 * PAGE}


def test_budget_zero_is_populate_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_QWEN4_PLE_WARM_LOCK_MIB", "0")
    sysm = _Sys(cold={0x100000})
    st = R.warm_rows(_table([0x100000]), np.array([0]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise,
                     mlock=lambda *a: pytest.fail("budget 0 = no lock"), munlock=lambda *a: pytest.fail("no unlock"))
    assert st["still_cold"] == 0 and st["locked_new"] == 0 and st["locked_pages"] == 0


def test_the_warm_line_is_rate_limited_and_carries_locked_pages_budget_and_evicted(monkeypatch, caplog):
    _lock_env(monkeypatch)
    t = _table([0x100000])
    sysm = _Sys()
    R.WARM["last_log"] = time.monotonic()                        # a line was just written
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        for _ in range(5):
            sysm.cold = {0x100000}                               # cold pages every time, but warmed (still_cold 0): no line flood
            R.warm_rows(t, np.array([0]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise, mlock=sysm.mlock, munlock=sysm.munlock)
    assert [r for r in caplog.records if "FORMHP-PLE-WARM rows=" in r.getMessage()] == []
    R.WARM["last_log"] = time.monotonic() - 31.0                 # 30 s later: one line
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        R.warm_rows(t, np.array([0]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise, mlock=sysm.mlock, munlock=sysm.munlock)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PLE-WARM rows=" in r.getMessage()]
    assert len(lines) == 1 and "locked_pages=" in lines[0] and "budget=" in lines[0] and "evicted=" in lines[0] and "still_cold=0" in lines[0]
    sysm.cold = {0x100000}                                       # still_cold > 0 logs at once, whatever the clock says
    sysm.madvise = lambda *a: 1
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        R.warm_rows(t, np.array([0]), vocab_start=0, vocab_end=1000, mincore=sysm.mincore, madvise=sysm.madvise, mlock=sysm.mlock, munlock=sysm.munlock)
    assert any("FORMHP-PLE-WARM rows=" in r.getMessage() and r.levelno == logging.WARNING and "still_cold=1" in r.getMessage() for r in caplog.records)


def test_real_mlock_on_a_temp_file_locks_the_gather_and_unlocks_the_oldest(monkeypatch, capsys):
    _lock_env(monkeypatch, mib=1)
    nbytes = 64 * 1024 * 1024
    with tempfile.NamedTemporaryFile(delete=False) as f:
        chunk = os.urandom(1 << 20)
        for _ in range(nbytes >> 20):
            f.write(chunk)
        path = f.name
    try:
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        addr = int(mm.ctypes.data)
        rows = nbytes // ROWB - 1
        t = _table([addr], shard_rows=rows, total=rows)
        rng = np.random.default_rng(7)
        t0 = time.perf_counter()
        w = R.warm_rows(t, rng.integers(0, rows, 1024), vocab_start=0, vocab_end=rows)
        ms = (time.perf_counter() - t0) * 1000.0
        assert w["still_cold"] == 0 and w["pages"] > 900
        refused = w["lock_failed"] > 0
        if not refused:                                                    # real mlock worked here (RLIMIT_MEMLOCK / CAP_IPC_LOCK)
            assert w["locked_new"] == w["pages"] and w["lock_runs"] > 0
            before = R.lock_state()["locked_pages"]
            w2 = None
            for seed in (8, 9):                                             # 1 MiB budget = 256 pages: every further gather unlocks the older ones
                w2 = R.warm_rows(t, np.random.default_rng(seed).integers(0, rows, 1024), vocab_start=0, vocab_end=rows)
            assert w2["evicted"] > 0 and R.lock_state()["locked_pages"] <= w2["pages"] + 1 and before >= w["pages"]
        print(f"PLE-WARM-COST pages={w['pages']} total_warm_ms={ms:.2f} lock_runs={w['lock_runs']} lock_failed={w['lock_failed']} errno={w['lock_errno']}")
        del mm
    finally:
        os.unlink(path)


# ----------------------------------------------------------------------------------------------------------------------------------
# M2 (formhp-plewarm-capture-1107): no D2H + sync for the warm-up beside ANY capture of the process
# ----------------------------------------------------------------------------------------------------------------------------------
class _DevIds:
    """Stands for a CUDA int tensor: ``.cpu()`` is the D2H + sync; it records what the capture gate looked like at that moment."""

    is_cuda = True

    def __init__(self, gate, ids=(0, 1, 2)):
        self.gate, self.ids, self.cpu_calls = gate, torch.tensor(list(ids), dtype=torch.int64), []

    def detach(self):
        return self

    def cpu(self):
        self.cpu_calls.append({"capture_active": self.gate.capture_active(), "readers": self.gate._readers})
        return self.ids


def _gate():
    from flliper.srt import formhp_capture_gate as G

    return G.CAPTURE_GATE


def test_without_a_capture_the_ids_are_read_back_as_a_gate_reader():
    g = _gate()
    d = _DevIds(g)
    ids, why = R.host_ids(d)
    assert why == "d2h" and ids.tolist() == [0, 1, 2]
    assert d.cpu_calls == [{"capture_active": False, "readers": 1}]            # the D2H ran as a READER of the gate: a capture starting now waits for it
    h = torch.tensor([3, 4])
    ids, why = R.host_ids(h)
    assert why == "host" and ids.tolist() == [3, 4]


def test_a_capture_on_this_stream_or_held_by_this_thread_reads_nothing_back(monkeypatch):
    g = _gate()
    d = _DevIds(g)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert R.host_ids(d) == (None, "capture on this stream") and d.cpu_calls == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    g.acquire_writer()
    try:
        assert R.host_ids(d) == (None, "capture held by this thread") and d.cpu_calls == []
    finally:
        g.release_writer()


def _hold_capture(g, hold_s):
    started, done = threading.Event(), threading.Event()

    def run():
        g.acquire_writer()                                                    # the recorder thread: another thread, another stream
        started.set()
        time.sleep(hold_s)
        g.release_writer()
        done.set()

    th = threading.Thread(target=run, name="fake-recorder")
    th.start()
    assert started.wait(2.0)
    return th, done


def test_another_threads_capture_makes_the_readback_wait_until_it_ended_never_run_beside_it():
    g = _gate()
    d = _DevIds(g)
    th, done = _hold_capture(g, 0.25)
    t0 = time.monotonic()
    ids, why = R.host_ids(d)
    th.join()
    assert why == "d2h" and ids.tolist() == [0, 1, 2]
    assert time.monotonic() - t0 >= 0.2                                       # it waited for the capture
    assert len(d.cpu_calls) == 1 and d.cpu_calls[0]["capture_active"] is False   # the D2H ran AFTER the capture ended, not beside it
    assert g.counters["waited_readers"] == 1 and "ple-warm ids D2H" in g.describe_named()


def test_a_capture_that_outlives_the_gates_reader_bound_skips_the_warm_up_named(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_GATE_READER_S", "0.05")
    g = _gate()
    d = _DevIds(g)
    R.register("f", 0x400000, 8 * PAGE)
    th, done = _hold_capture(g, 0.4)
    with mock.patch.object(R, "warm_rows", lambda *a, **k: pytest.fail("no warm-up (no read-back) beside a running capture")), \
            caplog.at_level(logging.INFO, logger=R.logger.name):
        out = R.warm_gather(_table([0x400000]), d, vocab_start=0, vocab_end=1000)
    th.join()
    assert out is None and d.cpu_calls == []                                  # not ONE .cpu() while the capture ran
    assert R.WARM["capture_skips"] == 1 and g.counters["overrun"] == 1
    assert any("FORMHP-PLE-WARM skipped" in r.getMessage() and "another thread still active" in r.getMessage() for r in caplog.records)


def test_warm_gather_warms_once_the_capture_is_over():
    g = _gate()
    d = _DevIds(g, ids=(0, 25))
    R.register("f", 0x100000, 8 * PAGE)
    seen = []
    th, done = _hold_capture(g, 0.15)
    with mock.patch.object(R, "warm_rows", lambda table, ids, **k: seen.append((ids.tolist(), k["ids_ms"] >= 100.0)) or {"ok": 1}):
        out = R.warm_gather(_table([0x100000]), d, vocab_start=0, vocab_end=1000)
    th.join()
    assert out == {"ok": 1} and seen == [([0, 25], True)]                     # warmed with the ids read after the capture; the wait is in ids_ms
    assert d.cpu_calls[0]["capture_active"] is False and R.WARM["capture_skips"] == 0


def test_the_read_back_lives_in_host_ids_under_the_gate_and_nowhere_else_in_the_module():
    import inspect

    src = inspect.getsource(R)
    assert src.count(".cpu()") == 1
    body = inspect.getsource(R.host_ids)
    assert body.index("gate.foreign(") < body.index(".cpu()") and body.index("is_current_stream_capturing()") < body.index("gate.foreign(")
    assert body.index("held_by_me()") < body.index("gate.foreign(")
    from flliper.srt import formhp_capture_gate as G

    assert hasattr(G.CaptureGate, "capture_active")
