# SPDX-License-Identifier: Apache-2.0
"""formhp-scledger-1104: the FORMHP-STATECACHE host RAM joins the host-RAM ledger as one named post of its own
class "driver" (review 1104 S-M1). CPU only.

Boot 055626 (boot_weg2_dkrnfnvfp4bbar1sw311040556_658d3f7c34_1104_055626.D.log) names the bytes: FORMHP-GDN
post "pinned host RAM 9.281 GiB for 88 snapshot/checkpoint ids ... x 108.00 MiB", born line "ids 0..7 in VRAM
864.0 MiB, ids 8..95 in pinned host RAM (NUMA 0) 9504.0 MiB" -- 88 host ids x (36 GDN layers x 3 MiB) = 9504 MiB on the
boot geometry (hot ids 0..7, 96 tensor ids, 2 MiB VMM granule). The audit 1103 measured these driver pages in NONE of
the meminfo/memcg counters -- hence their own ledger class, and the watchman takes them out of the total span instead
of folding them into anon/shmem/file (where they would mask real growth up to their size). Pinned here: the derived
path reads the planned GDN post's own host_bytes (formhp_gdn_state), the explicit numbers price the same product, the
ledger books it in exactly the driver class, and the watchman's hostram-total bound excludes it.
"""

from __future__ import annotations

import importlib.util
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_plan as fp
from flliper.srt.formhp_gdn_state import GdnGeometry, GdnStatePost
from flliper.srt.formhp_statecache import StateCacheGeom
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
WATCHER = "/srv/flliper/gpu-arb/devtools/nf_formb_waechter_ext.py"


def _boot_geometry_kwargs():
    # the boot's own numbers: 36 layers, 96 tensor ids (padding included), 3 MiB per layer and slot, hot ids 0..7
    return dict(layers=36, slots=96, layer_slot_bytes=3 * MIB, hot_slots=7, granule=2 * MIB)


def _boot_gdn_post():
    # the planned post as formhp_construct holds it: 6 seats x 4 slots + 64 anchors (1048576 / 16384) + 7 align ids
    geom = GdnGeometry(layers=36, slot_bytes=111 * MIB, ssm_slot_bytes=108 * MIB, conv_slot_bytes=3 * MIB,
                       spec_row_bytes=0, ssm_dtype="f4", conv_dtype="f4")
    return GdnStatePost(geom, 6, 4, 16384, 1048576, statecache=StateCacheGeom(hot_slots=7), align_slots=7)


def test_the_helper_prices_the_boot_host_bytes_from_the_runs():
    got = fp.statecache_host_gib(**_boot_geometry_kwargs())
    # 88 host ids x 108 MiB = 9504 MiB -- identical to the boot's "ids 8..95 in pinned host RAM ... 9504.0 MiB"
    assert got == pytest.approx(9504.0 / 1024.0)


def test_the_derived_path_reads_the_planned_post_host_bytes(monkeypatch):
    # S-S1: ONE source -- the post's own host_bytes (split_bytes(plan_runs(...))), not a second derivation
    post = _boot_gdn_post()
    assert post.host_bytes == 9504 * MIB  # the real GdnStatePost, boot geometry
    from flliper.srt import formhp_construct as fc

    monkeypatch.setattr(fc, "get_process_boot", lambda: (types.SimpleNamespace(gdn_post=post), "boot-tag"))
    assert fp.statecache_host_gib() == pytest.approx(9504.0 / 1024.0)
    assert fp.statecache_host_gib() == pytest.approx(post.host_bytes / (1024.0 ** 3))


def test_mutants_move_the_price_with_the_geometry():
    base = fp.statecache_host_gib(**_boot_geometry_kwargs())
    # hot ids 0..8: one more hot id -> ceil(27 MiB / 2 MiB) = 14 VRAM granules per layer -> host 9360 MiB
    hot8 = fp.statecache_host_gib(layers=36, slots=96, layer_slot_bytes=3 * MIB, hot_slots=8, granule=2 * MIB)
    # one tensor id more (97): half the layers' hot ranges start half a granule off -> host 9576 MiB
    one_more = fp.statecache_host_gib(layers=36, slots=97, layer_slot_bytes=3 * MIB, hot_slots=7, granule=2 * MIB)
    assert hot8 == pytest.approx(9360.0 / 1024.0)
    assert one_more == pytest.approx(9576.0 / 1024.0)
    assert len({base, hot8, one_more}) == 3


def _stub_plan():
    return types.SimpleNamespace(geometry=fp.QWEN38_FLASH_NEXT_GEOMETRY, slots=(129, 139, 139), cold_gib=12.98,
                                 ledger_bytes=())


def test_the_ledger_books_the_driver_class_and_keeps_the_other_classes_like_for_like():
    led = fp.host_ram_ledger(_stub_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0,
                             host_copies_gib=15.94, gdn_statecache_host_gib=fp.statecache_host_gib(**_boot_geometry_kwargs()))
    it, cls = led["items_gib"], led["classes"]
    assert it["gdn_statecache_host_gib"] == pytest.approx(9504.0 / 1024.0)
    # S-M1: NOT anon (the driver pages are in no Rss/memcg counter) -- their own class, in LEDGER_CLASSES
    assert cls["gdn_statecache_host_gib"] == "driver"
    assert "driver" in fp.LEDGER_CLASSES
    assert set(cls) == set(it) and set(cls.values()) <= set(fp.LEDGER_CLASSES)
    bc = led["by_class_gib"]
    assert bc["driver"] == pytest.approx(9504.0 / 1024.0)
    assert bc["anon"] >= led["boot_by_class_gib"]["anon"]
    assert led["total_gib"] == pytest.approx(sum(it.values()))
    assert bc["anon"] + bc["shmem"] + bc["file"] + bc["driver"] == pytest.approx(led["total_gib"])


def test_without_boot_state_the_post_stays_unbooked(monkeypatch):
    from flliper.srt import formhp_construct as fc

    monkeypatch.setattr(fc, "get_process_boot", lambda: None)
    led = fp.host_ram_ledger(_stub_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0,
                             host_copies_gib=15.94)
    assert "gdn_statecache_host_gib" not in led["items_gib"]
    # same item set as an explicit "nothing to book" call -- the neighbors' exact totals keep their shape
    led0 = fp.host_ram_ledger(_stub_plan(), ple_gib=None, ple_backend="checkpoint", pinned_cache_gib=6.0,
                              host_copies_gib=15.94, gdn_statecache_host_gib=0.0)
    assert led["items_gib"].keys() == led0["items_gib"].keys()


def test_the_watchman_takes_the_driver_post_out_of_the_total_span():
    if not os.path.exists(WATCHER):
        pytest.skip("watchman not on this host")
    spec = importlib.util.spec_from_file_location("nf_formb_waechter_ext", WATCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import inspect

    src = inspect.getsource(mod.CauseWatch._mem)
    if "ledger_driver_gib" not in src:
        pytest.skip("watcher hunks not applied on this host yet")
    alarms = []
    cw = mod.CauseWatch(alarm=lambda key, text, **kw: alarms.append((key, text)))
    cw.serving = True
    # a FORMHP-PLAN ledger line as report() prints it: total 76.28 = anon 27 + shmem 40 + file 0 + driver 9.28
    cw._plan("host RAM ledger: rank_processes_gib=12.00 -> total 76.28 GiB of 125.7 | by class: "
             "ledger_anon_gib=27.00, ledger_shmem_gib=40.00, ledger_file_gib=0.00, ledger_driver_gib=9.28 (peak), "
             "ledger_anon_boot_gib=20.00, ledger_shmem_boot_gib=40.00, ledger_file_boot_gib=0.00, "
             "ledger_driver_boot_gib=9.28 (at boot)")
    # measured RSS classes (no counter holds the driver pages): anon 32 + shmem 46 + file 0 = 78 GiB
    cw._mem("PDFLIP-MEM-RANK role=TP0 pid=833 up_s=700 rss_mib=79872.0 anon_mib=32768.0 shmem_mib=47104.0 "
            "file_mib=0.0 lck_mib=0.0 swap_mib=0.0 rss_peak_mib=79872.0", 1000.0)
    over = [t for k, t in alarms if k == "hostram-total-ueber"]
    assert over, alarms  # 78 is above the ledger WITHOUT the driver share: [60.0..67.0], dev +11.0 > 10
    assert "[60.0..67.0]" in over[0]  # the bound excludes the driver bytes -- not the inflated [60.0..76.28]
