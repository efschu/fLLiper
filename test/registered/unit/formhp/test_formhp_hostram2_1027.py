# SPDX-License-Identifier: Apache-2.0
"""formhp-hostram2-1027: the Form B host's RAM -- what holds it, and a ledger that books it in the right kernel class. CPU only.

Measured on formb94 (5e3fb5873, boot_..._5e3fb5873b_1027_092407.D.log, TP0 FORMHP-HOSTMEM / PDFLIP-MEM-RANK):
  * glibc's mmapped chunks 6544 -> 27024 -> 33168 MiB (+2 blocks avg 10240 MiB, then +6144 at an
    unchanged count) while the one census (the next was rate-limited) saw 406 MiB of torch CPU tensors;
  * kv_reserve=8106 MiB stayed committed from the fill to the release, every grow standby=0 converted=N;
  * nf_formb_waechter_ext compared shmem 26.3 GiB against "total - rank_processes" = 48.3 and anon 40.2 against 12.0: the
    RESERVE rows (host_copies) are a private anonymous mapping (RssAnon), the pinned cache / HiCache pinned posts are shmem.

Pinned here: every ledger post in exactly one class, the classes sum to the total (peak and boot); the RESERVE release
defaults; the census rate default; ``big_anon_maps`` lists an untouched numpy / torch block and names the torch one.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_hostmem as fhm
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


def _formb94_plan():
    g = fp.QWEN38_FLASH_NEXT_GEOMETRY
    return types.SimpleNamespace(geometry=g, slots=(129, 139, 139), cold_gib=12.98)


def test_repro_formb94_every_post_in_exactly_one_class_and_the_classes_sum_to_the_total():
    led = fp.host_ram_ledger(_formb94_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0,
                             host_copies_gib=15.94)
    it, cls = led["items_gib"], led["classes"]
    assert set(cls) == set(it) and set(cls.values()) <= set(fp.LEDGER_CLASSES)
    # the RESERVE rows are RssAnon of TP0 (mmap MAP_PRIVATE|MAP_ANONYMOUS), never shmem
    assert cls["host_copies_gib"] == "anon" and cls["rank_processes_gib"] == "anon"
    for k in ("cold_experts_gib", "hicache_l2_gib", "mailbox_gib", "pinned_cache_gib", "hicache_pinned_gib", "exchange_gib",
              "swap_pin_ring_gib"):
        assert cls[k] == "shmem", k
    assert cls["ple_table_gib"] == "file"
    bc, bb = led["by_class_gib"], led["boot_by_class_gib"]
    # formhp-ankerwalk-1104 (F1): the STATE-FINITE ring joins the shmem class as its own standing post -- derived from
    # this plan geometry's layer count, the same helper the ledger uses (one source, like the scledger rule).
    from flliper.srt.mem_cache import state_finite as _sfin
    ring = _sfin.ring_host_gib(layers=int(fp.QWEN38_FLASH_NEXT_GEOMETRY.num_layers))
    assert it["state_finite_ring_gib"] == pytest.approx(ring)
    assert cls["state_finite_ring_gib"] == "shmem"
    assert sum(bc.values()) == pytest.approx(led["total_gib"])
    assert sum(bb.values()) == pytest.approx(led["boot_gib"])
    # formb94's line: total 60.27 = anon 27.94 (12.00 + 15.94) + shmem 32.33 (12.98 + 8 + 1 + 6 + 4.11 + 0.24); the watcher's
    # old "shmem = total - rank_processes" = 48.27 carried the 15.94 anon RESERVE bound. formhp-cpuswap-1026 (newer post
    # than formb94): + the swap's pinned staging ring, 0.5 GiB cudaHostAlloc = shmem, booked at boot
    assert bc["anon"] == pytest.approx(12.0 + 15.94)
    # regr-1031: the swap mailbox books 2 GiB since d2a0fa831 (formhp-swapfast2-1027 part 3b, intended; formb94 had 1 GiB)
    assert bc["shmem"] == pytest.approx(12.98 + 8.0 + 2.0 + 6.0 + 4.11 + 0.24 + 0.5 + ring)
    assert led["total_gib"] - it["rank_processes_gib"] == pytest.approx(bc["shmem"] + 15.94)
    # formhp-lendcopy2-1030: the room RAM copy's standing share of the 15.94 is committed from the first tick (anon, at boot)
    assert bb["anon"] == pytest.approx(12.0 + it.get("room_ram_copy_gib", 0.0)) and bb["shmem"] == pytest.approx(12.98 + 8.0 + 2.0 + 4.11 + 0.24 + 0.5 + ring)


def test_ple_class_follows_the_backend():
    assert fp.ledger_class("ple_table_gib", "checkpoint") == "file"
    assert fp.ledger_class("ple_table_gib", "file") == "file"
    assert fp.ledger_class("ple_table_gib", "pinned") == "shmem"
    assert fp.ledger_class("ple_table_gib", None) == "shmem"
    led = fp.host_ram_ledger(_formb94_plan(), ple_gib=None, ple_backend="pinned", pinned_cache_gib=6.0)
    assert led["by_class_gib"]["shmem"] >= 47.68


def test_the_plan_line_prints_the_classes_for_the_watcher():
    import re

    led = fp.host_ram_ledger(_formb94_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0)
    line = ("  host RAM ledger: " + ", ".join(f"{k}={v:.2f}" for k, v in led["items_gib"].items())
            + " | by class: " + ", ".join(f"ledger_{c}_gib={led['by_class_gib'][c]:.2f}" for c in fp.LEDGER_CLASSES))
    d = {k: float(v) for k, v in re.findall(r"(\w+_gib)=([0-9.]+)", line)}  # the watcher's own parse
    assert d["ledger_anon_gib"] == pytest.approx(led["by_class_gib"]["anon"], abs=0.01)
    assert d["ledger_shmem_gib"] == pytest.approx(led["by_class_gib"]["shmem"], abs=0.01)
    # the source line of the real plan text carries the same keys
    import inspect

    assert "ledger_{c}_gib" in inspect.getsource(fp) and "ledger_{c}_boot_gib" in inspect.getsource(fp)


def test_reserve_release_defaults_give_back_within_seconds():
    assert ke.reserve_release_s() == 5.0 and ke.reserve_release_every_s() == 5.0


def test_census_rate_default_is_one_minute():
    s = fhm.HostMemSampler(mallinfo=lambda: None, status=lambda: {}, pinned=lambda: (-1, -1), regions=lambda: {},
                    census=lambda: None, trim=lambda: False)
    assert s.census_every_s == 60.0


def _span_of(got, addr):
    """The block holding ``addr`` -- or starting <= 2 MiB after it (numpy's MADV_HUGEPAGE splits a small head VMA off)."""
    for i, (lo, sz, lab) in enumerate(got["spans"]):
        if lo - (2 << 20) <= addr < lo + sz:
            return sz, lab, got["resident"][i]
    return None


def test_big_anon_maps_lists_untouched_blocks_and_names_the_torch_one():
    n = 320 * MIB
    a = np.empty(n, dtype=np.uint8)  # malloc above the mmap threshold, untouched: an anonymous block, no RSS
    got = fhm.big_anon_maps(min_bytes=256 * MIB, top=256)
    sp = _span_of(got, int(a.ctypes.data))
    assert sp is not None and sp[0] >= n - (2 << 20) and sp[1] == "?"  # not a torch tensor: numpy / C / C++
    assert 0 <= sp[2] < (8 << 20)  # untouched: virtual only
    a[: 64 << 20] = 1
    sp = _span_of(fhm.big_anon_maps(min_bytes=256 * MIB, top=256), int(a.ctypes.data))
    assert sp[2] >= (60 << 20)  # the touched 64 MiB are resident
    t = torch.empty(n + 16 * MIB, dtype=torch.uint8)
    ptr = int(t.untyped_storage().data_ptr())
    got = fhm.big_anon_maps(min_bytes=256 * MIB, owned=[(ptr, n + 16 * MIB, "uint8[T]")], top=256)
    sp = _span_of(got, ptr)
    assert sp is not None and sp[0] >= n + 16 * MIB and sp[1] == "uint8[T]"
    assert got["n"] >= 1 and got["bytes"] >= sp[0]
    del a, t


def test_big_anon_maps_skips_named_mappings_and_registered_regions(tmp_path):
    p = tmp_path / "maps"
    p.write_text(
        "7f0000000000-7f0040000000 rw-p 00000000 00:00 0 \n"                       # 1 GiB anonymous
        "7f0040000000-7f0080000000 rw-s 00000000 00:01 5 /memfd:formhp-peercold\n"  # named: shmem file
        "7f0080000000-7f00c0000000 rw-p 00000000 00:00 0 \n"                       # 1 GiB anonymous, registered below
        "7f00c0000000-7f00c1000000 rw-p 00000000 00:00 0 \n")                      # 16 MiB: too small
    fhm._REGIONS.pop("t_reg", None)
    try:
        fhm._REGIONS["t_reg"] = [(0x7F0080000000, 0x7F00C0000000)]
        got = fhm.big_anon_maps(min_bytes=256 * MIB, path=str(p))
    finally:
        fhm._REGIONS.pop("t_reg", None)
    assert got["n"] == 1 and got["bytes"] == 1 << 30 and got["top"] == [(1 << 30, "?")]
