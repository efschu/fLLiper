# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q7): the lazily committed RESERVE rows take their first write in ordinary pages, not in 2 MiB pages.

Boot 8eff6d0d80 (23.12.) died in its warm phase: the seats' hold moved 816 experts of the 5090 down into rows nobody had written yet, and that took 169 s on the scheduler thread
(FORMHP-KVELASTIC grow ... converted=816 ... down_ms=169039.7; 0.6-0.8 s for the same 816 rows on 07.12. and 18.12.). The rows' mapping asked for huge pages; with the host's THP
defrag=madvise the first write of each compacted memory synchronously, behind 60 GiB of pinned pages, and found nothing.

The box these tests run on has unfragmented memory: the old form is fast here too. So the host of 23.12. is modelled -- a mapping advised for huge pages pays 0.1 s for the first write of each 2 MiB
page (207 ms for a row of 2.6 MiB, as measured) -- and the way itself is the real one: the real builder, the real store's write, 816 rows of the model's real size."""
from __future__ import annotations

import mmap
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML  # noqa: E402

LAYERS, PER_LAYER = 48, 17                      # the hold of 23.12.: 816 experts, the uniform depth 138 -> 121
GU, DOWN = (1280, 40, 36), (2560, 10, 36)       # one NVFP4 expert of Qwen3.8-Flash-Next: 2 764 800 bytes
TWO = 2 << 20
LIMIT_S = 20.0                                  # the warm phase's request gives up after 180 s, a healthy hold took 0.6-0.8 s on the rig


class TooSlow(AssertionError):
    pass


def _old_form(nbytes):
    """The mapping as it was until 23.12."""
    mm = mmap.mmap(-1, int(nbytes), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    mm.madvise(mmap.MADV_HUGEPAGE)
    return mm


@pytest.fixture
def host_of_2312(monkeypatch):
    """Every mapping made here is remembered with its last huge-page advice."""
    made = []

    class Map(mmap.mmap):
        def madvise(self, option, *a):
            if option in (mmap.MADV_HUGEPAGE, mmap.MADV_NOHUGEPAGE):
                self.huge = option == mmap.MADV_HUGEPAGE
            return super().madvise(option, *a)

    def new(*a, **k):
        m = Map(*a, **k)
        m.huge, m.base = False, None
        made.append(m)
        return m

    monkeypatch.setattr(mmap, "mmap", new)
    monkeypatch.setattr(ke, "_ef_cur", lambda: types.SimpleNamespace(ops=types.SimpleNamespace(cpu_row_shapes=lambda layer: (GU, DOWN))))
    return made


def _hold(limit_s=LIMIT_S, layers=LAYERS, per_layer=PER_LAYER, page_s=0.1):
    """The copy-down of the seats' hold: every row built by the real builder, written by the real store. -> seconds. TooSlow at the limit, so a red run ends too."""
    cpu = {}
    for l in range(layers):
        assert ke.append_reserve_rows_layer(cpu, l, per_layer) == per_layer
    store = sc.HostSwapStore(types.SimpleNamespace(blocks={}), cpu)
    staged = ExpertGGML(torch.randint(0, 256, GU, dtype=torch.uint8), torch.randint(0, 256, DOWN, dtype=torch.uint8), 1.0, 1.0, 1.0)
    t0, seen = time.monotonic(), set()
    for l in range(layers):
        for r in range(per_layer):
            e = cpu[l][r]
            if e._reserve_map.huge:                      # the host of 23.12.
                for t in (e.gu, e.down):
                    for p in range(t.data_ptr() // TWO, (t.data_ptr() + t.numel() - 1) // TWO + 1):
                        if p not in seen:
                            seen.add(p)
                            time.sleep(page_s)
            store.write(ke.TIER_CPU, l, r, staged)
            if time.monotonic() - t0 > limit_s:
                raise TooSlow(f"{l * per_layer + r + 1} of {layers * per_layer} rows in {limit_s} s")
    s = time.monotonic() - t0
    e = cpu[layers - 1][per_layer - 1]
    assert torch.equal(e.gu, staged.gu) and torch.equal(e.down, staged.down) and ke.door_visible(e)
    return s


def _vma(addr):
    """(VmFlags, AnonHugePages kB, Rss kB) of the mapping ``addr`` lies in."""
    here, out = False, {}
    with open("/proc/self/smaps") as f:
        for ln in f:
            head = ln.split()[0]
            if "-" in head and not head.endswith(":"):
                lo, hi = (int(x, 16) for x in head.split("-"))
                if here:
                    break
                here = lo <= addr < hi
            elif here:
                out[head[:-1]] = ln.split()[1:]
    return out["VmFlags"], int(out["AnonHugePages"][0]), int(out["Rss"][0])


def test_816_rows_go_down_within_the_time_limit(host_of_2312):
    s = _hold()
    assert len(host_of_2312) == LAYERS and not any(m.huge for m in host_of_2312)
    assert s < LIMIT_S


def test_mutant_the_old_mapping_runs_into_the_limit(host_of_2312, monkeypatch):
    """The same run with the mapping as it was: 0.1 s a page, the rate of 23.12. (a smaller limit: 816 rows would take 110 s)."""
    monkeypatch.setattr(ke, "lazy_row_mapping", _old_form)
    with pytest.raises(TooSlow):
        _hold(limit_s=3.0)


def test_the_kernel_itself_sees_no_huge_page_advice():
    """Against the real kernel, without the model: the flags of the mapping and the pages that came."""
    for build, want, not_want in ((ke.lazy_row_mapping, "nh", "hg"), (_old_form, "hg", "nh")):
        mm = build(8 * TWO)
        t = torch.frombuffer(mm, dtype=torch.uint8)
        t.fill_(1)
        flags, huge_kb, rss_kb = _vma(t.data_ptr())
        if want not in flags and not os.path.exists("/sys/kernel/mm/transparent_hugepage/enabled"):
            pytest.skip("this kernel has no transparent huge pages")
        assert want in flags and not_want not in flags, (build.__name__, flags)
        assert rss_kb >= 8 * 2048
        if want == "nh":
            assert huge_kb == 0


def test_both_builders_take_the_same_mapping(monkeypatch):
    """The boot's rows (append_reserve_rows) and the rows a grow adds later (append_reserve_rows_layer)."""
    asked = []
    real = ke.lazy_row_mapping
    monkeypatch.setattr(ke, "lazy_row_mapping", lambda n: asked.append(n) or real(n))
    monkeypatch.setattr(ke, "_ef_cur", lambda: types.SimpleNamespace(ops=types.SimpleNamespace(cpu_row_shapes=lambda layer: ((4, 1, 36), (2, 1, 36)))))
    import flliper.srt.formhp_construct as fc
    monkeypatch.setattr(fc, "_layer_order", lambda tables, l, tier: list(range(3)))
    cpu = {}
    ke.append_reserve_rows(cpu, types.SimpleNamespace(tier_of=torch.zeros((2, 8)).numpy()))
    assert [len(cpu[l]) for l in (0, 1)] == [3, 3] and len(asked) == 2
    assert ke.append_reserve_rows_layer(cpu, 1, 2) == 2 and len(asked) == 3
    rec = ke._row_stride(4 * 36, 2 * 36)
    assert asked == [ke.reserve_map_bytes(3, rec)] * 2 + [ke.reserve_map_bytes(2, rec)]


def test_no_mapping_of_the_elastic_module_asks_for_huge_pages():
    src = open(ke.__file__, encoding="utf-8").read()
    assert ".madvise(_mmap.MADV_HUGEPAGE)" not in src and src.count("_mmap.mmap(") == 1


def test_a_slow_copy_down_is_named_with_the_kernels_counters(monkeypatch, caplog):
    now = {"compact_stall": 5000, "compact_fail": 4100, "pswpout": 7}
    monkeypatch.setattr(ke, "kernel_memory_counts", lambda: dict(now))
    before = {"compact_stall": 3400, "compact_fail": 2500, "pswpout": 7}
    with caplog.at_level("WARNING", logger=ke.logger.name):
        assert not ke.say_slow_copy_down(816, 600.7, before, "seat-hold")      # 18.12.
        assert not ke.say_slow_copy_down(816, 2500.0, before, "seat-hold")     # slow, 3 ms a row: a busy host, not this
        assert not ke.say_slow_copy_down(0, 9000.0, before, "seat-hold")
        assert not caplog.records
        assert ke.say_slow_copy_down(816, 169039.7, before, "seat-hold")       # 23.12.
    m = caplog.records[-1].getMessage()
    assert "SLOW COPY-DOWN rows=816" in m and "ms_per_row=207.2" in m and "why=seat-hold" in m
    assert "compact_stall=+1600" in m and "compact_fail=+1600" in m and "pswpout" not in m


def test_the_kernels_counters_are_readable_here():
    c = ke.kernel_memory_counts()
    assert c and all(isinstance(v, int) for v in c.values()) and "pgmajfault" in c


def test_the_grow_asks_for_the_line(monkeypatch):
    """The grow hands its converted rows, its time and its reason over (the elastic world of test_formhp_kv_elastic_1026)."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from test_formhp_lendrows_1102 import short_world

    said = []
    monkeypatch.setattr(ke, "say_slow_copy_down", lambda *a: said.append(a) or False)

    def rows(cpu, l, n):
        for _ in range(int(n)):
            cpu.setdefault(int(l), []).append(types.SimpleNamespace(v=-1.0, _reserve=True, _arena=None, _filled=False))
        return int(n)

    monkeypatch.setattr(ke, "append_reserve_rows_layer", rows)
    w = short_world()
    ch = w.ex.grow(7000)
    assert ch is not None and said and said[0][0] == ch.converted > 0 and said[0][1] >= 0.0 and said[0][2]
