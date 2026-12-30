# SPDX-License-Identifier: Apache-2.0
"""formhp-hostmem-1027 FORMHP-HOSTMEM: the Form B host's RAM per minute split by cause. CPU only.

Repro (formb75 boot_..._753fd0c404_1026_225716.D.log, PDFLIP-MEM-RANK role=TP0): malloc_use_mib 970 -> 48734 -> 68940 ->
68848 -> 118001, malloc_free_mib <= 618, pin_torch_held_mib <= 770, shmem ~26 GB flat: ONE malloc number, no owner.
"""

import logging
import mmap

import torch

from flliper.srt import formhp_hostmem as hm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
GIB = 1 << 30


class _Fake:
    """A process whose readers the test drives: malloc (heap / mmapped chunks), status, pinned, regions."""

    def __init__(self):
        self.heap_use = 500 * MIB
        self.heap_free = 50 * MIB
        self.mmap_n = 100
        self.mmap_bytes = 400 * MIB
        self.anon = 15 * GIB
        self.shmem = 26 * GIB
        self.swap = 0
        self.held = 700 * MIB
        self.regs = {}
        self.trims = 0
        self.t = 0.0
        self.census_calls = 0

    def mallinfo(self):
        return {"heap_use": self.heap_use, "heap_free": self.heap_free, "mmap_n": self.mmap_n,
                "mmap_bytes": self.mmap_bytes, "arena": self.heap_use + self.heap_free, "keep": 0}

    def status(self):
        return {"rss": self.anon + self.shmem, "anon": self.anon, "shmem": self.shmem, "swap": self.swap, "threads": 206}

    def pinned(self):
        return self.held, 4209 * MIB

    def regions(self):
        return dict(self.regs)

    def trim(self):
        self.trims += 1
        self.heap_free = 10 * MIB
        return True

    def census(self):
        self.census_calls += 1
        return {"n": 3, "bytes": 3 * GIB, "top": [("uint8[2764800]", 3, 3 * GIB)], "owner": "X._keep", "cost_ms": 1.0}

    def sampler(self, **kw):
        return hm.HostMemSampler(mallinfo=self.mallinfo, status=self.status, pinned=self.pinned, regions=self.regions,
                                 census=self.census, trim=self.trim, clock=lambda: self.t, **kw)


def test_mmap_growth_named_with_chunk_fingerprint():
    """formb75, one minute: +49 GB malloc in use. When it is big blocks, the line names mmap_chunks and the size
    of ONE new block (2.64 MiB = a ggml expert), not just a total."""
    f = _Fake()
    s = f.sampler(census_bytes=0)
    s.sample()
    n_new = 18600
    f.mmap_n += n_new
    f.mmap_bytes += n_new * 2768896
    f.anon += n_new * 2768896
    f.t += 60
    line = s.sample()
    assert "grew=mmap_chunks:+" in line, line
    assert "new_chunk_mib=2.64" in line, line
    assert f"mmap_chunks=+{n_new}/" in line, line


def test_heap_growth_and_pinned_growth_are_told_apart():
    f = _Fake()
    s = f.sampler(census_bytes=0)
    s.sample()
    f.heap_use += 3 * GIB
    f.anon += 3 * GIB
    f.t += 60
    assert "grew=heap_use:+3072MiB" in s.sample()
    f.held += 5 * GIB
    f.shmem += 5 * GIB
    f.t += 60
    line = s.sample()
    assert "grew=pinned_cache:+5120MiB" in line or "grew=shmem:+5120MiB" in line, line
    assert "pinned=+5120" in line, line


def test_flat_minute_is_flat_and_regions_are_subtracted():
    """One minute: anon +5.2 GB with malloc flat = the KV RESERVE rows a demotion wrote (mmap, not malloc)."""
    f = _Fake()
    f.regs = {"kv_reserve": (0, 16 * GIB)}
    s = f.sampler(census_bytes=0)
    s.sample()
    f.regs = {"kv_reserve": (5 * GIB, 16 * GIB)}
    f.anon += 5 * GIB
    f.t += 60
    line = s.sample()
    assert "grew=regions:+5120MiB" in line, line
    assert "anon_other=+0" in line, line
    assert "kv_reserve=5120/16384" in line, line
    f.t += 60
    assert "grew=flat" in s.sample()


def test_trim_only_above_the_free_bound():
    f = _Fake()
    s = f.sampler(census_bytes=0, trim_bytes=1 * GIB)
    s.sample()
    assert f.trims == 0
    f.heap_free = 2 * GIB
    f.t += 60
    line = s.sample()
    assert f.trims == 1 and "malloc_trim(ok) heap_free 2048->10" in line, line


def test_census_runs_on_growth_and_at_most_once_per_period():
    f = _Fake()
    s = f.sampler(census_bytes=4 * GIB, census_every_s=600)
    s.sample()  # the base
    for _ in range(3):
        f.mmap_bytes += 5 * GIB
        f.mmap_n += 2000
        f.t += 60
        s.sample()
    assert f.census_calls == 1, f.census_calls  # +5 GB -> census; the next two minutes are inside the 600 s period
    assert "owner_of_top=X._keep" in s.last_census_line
    f.t += 600
    f.mmap_bytes += 5 * GIB
    s.sample()
    assert f.census_calls == 2


class _Holder:
    def __init__(self):
        self.kept = []


def test_real_census_names_the_holder():
    h = _Holder()
    for _ in range(4):
        h.kept.append(torch.empty(3 * MIB, dtype=torch.uint8))
    c = hm.torch_cpu_census(top=3)
    assert c is not None
    names = [t[0] for t in c["top"]]
    assert any(n.startswith("uint8[3145728]") for n in names), names
    grp = next(t for t in c["top"] if t[0].startswith("uint8[3145728]"))
    assert grp[1] >= 4 and grp[2] >= 4 * 3 * MIB
    assert "list" in c["owner"], c["owner"]
    del h


def test_real_mallinfo_follows_retained_buffers():
    """The real glibc reader: 64 retained 2.64 MiB buffers raise malloc in use by >= their bytes (heap or mmapped)."""
    a = hm.read_mallinfo()
    if a is None:
        return  # no glibc mallinfo2 (musl): the line prints -1, nothing to check
    keep = [torch.empty(2764800, dtype=torch.uint8).fill_(1) for _ in range(64)]
    b = hm.read_mallinfo()
    grown = (b["heap_use"] + b["mmap_bytes"]) - (a["heap_use"] + a["mmap_bytes"])
    assert grown >= 64 * 2764800 * 0.95, grown
    del keep


def test_regions_resident_bytes_from_smaps():
    hm.clear_regions()
    mm = mmap.mmap(-1, 64 * MIB, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    assert hm.register_region("test_region", mm, len(mm))
    r0 = hm.read_regions()["test_region"]
    for off in range(0, 32 * MIB, 4096):
        mm[off] = 1
    r1 = hm.read_regions()["test_region"]
    assert r1[1] == 64 * MIB
    assert r1[0] - r0[0] >= 30 * MIB, (r0, r1)
    s1 = hm.read_regions_smaps()["test_region"]  # the fallback agrees with mincore (no swap here)
    assert abs(s1[0] - r1[0]) <= 4 * MIB, (s1, r1)
    hm.clear_regions()
    mm.close()


def test_line_never_raises_on_broken_readers(caplog):
    def boom():
        raise RuntimeError("x")

    s = hm.HostMemSampler(mallinfo=lambda: None, status=lambda: {}, pinned=lambda: (-1, -1), regions=lambda: {},
                          census=boom, trim=lambda: False, clock=lambda: 0.0)
    with caplog.at_level(logging.INFO):
        s.sample()
        s.sample()
    assert "malloc=-1" in s.last_line


def test_swap_tuner_histories_are_rolling_windows():
    """formhp_swap_tune: every round appended 8 B to each of three histories for the whole boot and every median sorted
    all of it. Now the last HISTORY_KEEP rounds (trimmed at 2x): bounded, and the medians are still measured."""
    from flliper.srt.layers.moe import formhp_swap_tune as st

    t = st.SwapTuner.__new__(st.SwapTuner)
    from array import array

    t._tick_dt, t._busy_dt, t._idle_dt, t._spans = array("d"), array("d"), array("d"), array("d")
    t._busy_prev, t.busy_rounds, t.idle_rounds, t._t_last_tick, t.rounds = False, 0, 0, None, 0
    t.lookups_fn = None
    now = 0.0
    for i in range(50_000):
        now += 0.03 if i % 2 else 0.02
        t.on_tick(now, busy=bool(i % 2))
        t.on_clock({"span_ms": 25.0})
    for arr in (t._tick_dt, t._busy_dt, t._idle_dt, t._spans):
        assert len(arr) <= 2 * st.HISTORY_KEEP, len(arr)
    b, i = t.round_medians()
    assert abs(b - 0.02) < 1e-9 and abs(i - 0.03) < 1e-9, (b, i)


def test_kv_elastic_changes_list_is_bounded():
    """HostKvElastic._done kept every Change of the boot; now the last CHANGES_KEEP (the tests read changes[-1])."""
    from flliper.srt import formhp_kv_elastic as ke

    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.changes = []
    ex.counters = {"grow": 0, "shrink": 0, "promoted": 0, "demoted": 0, "converted": 0, "moved": 0}
    ex.gdn = None
    ex.host_slots = lambda: 0
    for n in range(3 * ke.CHANGES_KEEP):
        ex._done(ke.Change("fill", 1, 1, 1, 1, promoted=n, ms=0.1))
    assert len(ex.changes) == ke.CHANGES_KEEP
    assert ex.changes[-1].promoted == 3 * ke.CHANGES_KEEP - 1
    assert ex.counters["promoted"] == sum(range(3 * ke.CHANGES_KEEP))


def test_growth_path_1000x_named_then_flat_with_real_readers():
    """The CPU repro of the growth shape (formb75: few Python objects, tens of GB of malloc): 1000 staged 2.64 MiB expert
    copies kept -> the real line names the growth with the chunk size; the same path 1000x with the copy released (the
    fixed form) -> malloc in use is flat."""
    if hm.read_mallinfo() is None:
        return
    s = hm.HostMemSampler(regions=lambda: {}, census_bytes=0)
    s.sample()
    kept = [torch.empty(2764800, dtype=torch.uint8).fill_(i % 251) for i in range(1000)]
    line = s.sample()
    assert "grew=mmap_chunks:+" in line or "grew=heap_use:+" in line, line
    m1 = hm.read_mallinfo()
    kept.clear()
    for i in range(1000):
        t = torch.empty(2764800, dtype=torch.uint8).fill_(i % 251)
        del t
    m2 = hm.read_mallinfo()
    in_use = lambda m: m["heap_use"] + m["mmap_bytes"]  # noqa: E731
    assert in_use(m1) - in_use(m2) >= 1000 * 2764800 * 0.95, (in_use(m1), in_use(m2))
    line = s.sample()
    # released: never a growth verdict (glibc may keep the freed chunks as heap_free -- the sample's malloc_trim gives the
    # pages back -- or munmap them at once)
    assert "grew=flat" in line or "grew=shrank:" in line, line


def test_scheduler_tick_starts_one_thread_with_the_rank_role(monkeypatch, caplog):
    import time as _t

    monkeypatch.setenv("FLLIPER_FORMHP_HOSTMEM_EVERY_S", "0.05")
    monkeypatch.setattr(hm, "_THREAD", None)
    monkeypatch.setattr(hm, "_TRIED", [False])
    monkeypatch.setattr(hm, "_STOP", hm.threading.Event())
    with caplog.at_level(logging.INFO, logger=hm.logger.name):
        hm.scheduler_tick("TP0")
        th = hm._THREAD
        assert th is not None and th.is_alive()
        hm.scheduler_tick("TP0")
        assert hm._THREAD is th  # once per process
        _t.sleep(0.3)
        hm._STOP.set()
        th.join(timeout=2)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-HOSTMEM role=TP0")]
    assert len(lines) >= 2, lines
    assert "| d: " in lines[-1]


def test_427_the_idle_poke_runs_every_few_seconds_the_line_stays_per_minute(monkeypatch):
    """formhp-hostkonto-reserve-1130 (427): device Z1E55 -- MemAvailable swung around the floor in 6-s steps, the
    per-minute poke fell on a crest. The poke has its own period; the per-minute line keeps its cadence."""
    from flliper.srt import formhp_hostmem as hm

    class Stop:
        def __init__(self, n):
            self.n, self.steps = n, []

        def wait(self, step):
            self.steps.append(step)
            self.n -= 1
            return self.n < 0

    calls = {"sample": 0, "poke": 0}
    st = Stop(24)                                            # 24 steps of 5 s = 2 minutes
    hm.run_loop(st, 60.0, lambda: calls.__setitem__("sample", calls["sample"] + 1),
                lambda: calls.__setitem__("poke", calls["poke"] + 1), poke_s=5.0)
    assert calls == {"sample": 2, "poke": 24} and set(st.steps) == {5.0}
    # poke period 0 = with the line only (the (426) form); a raising sample never ends the thread
    calls = {"sample": 0, "poke": 0}
    st = Stop(3)

    def bad_sample():
        calls["sample"] += 1
        raise RuntimeError("x")

    hm.run_loop(st, 60.0, bad_sample, lambda: calls.__setitem__("poke", calls["poke"] + 1), poke_s=0.0)
    assert calls == {"sample": 3, "poke": 3} and set(st.steps) == {60.0}
    # a poke period above the line's period never slows the line
    st = Stop(2)
    hm.run_loop(st, 10.0, lambda: None, lambda: None, poke_s=30.0)
    assert set(st.steps) == {10.0}
    monkeypatch.delenv("FLLIPER_FORMHP_KV_RESERVE_HOST_POKE_S", raising=False)
    assert hm.poke_period_s() == 5.0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_RESERVE_HOST_POKE_S", "0")
    assert hm.poke_period_s() == 0.0
