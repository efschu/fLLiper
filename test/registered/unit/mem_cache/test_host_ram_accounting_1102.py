# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-hostram-1102 (Qwen-11): the host RAM of a KV-streamed Form B boot -- what the L2 tier costs and what the ledger books.

Three things are pinned, all of them arithmetic on REAL figures off the running boots (no device needed):

1. (dropped with the rejected arena shrink, strand 5, 02.11.) ``kv_arena_slots`` -- the KV-width shm arena. Without streaming it is today's expression, byte for byte. With FORMHP-KVSTREAM the pool's own
   pinned host copy already carries the K/V of every attention layer with identity layout, so the arena is a SECOND byte copy of the SAME
   coverage and takes only its staging range; the mamba blob and the QSA index widths keep their old count (they are not in the streamed copy).
   Coverage parity is checked from the two figures the boot itself logs: KV arena 16384 slots x 64-token pages = 1,048,576 tokens against the
   host copy's 1,048,640 rows.
2. ``kv_stream_host_gib`` -- the pinned host copy is BOOKED in the host RAM ledger, and it is computed from the boot geometry + server args to the
   same 12.00 GiB the boot's own ``FORMHP-KVSTREAM ON`` line prints (boot ..._1102_193243.D.log). Before this the ledger stopped at 62.51 GiB
   while the container charged ~75 GiB, and the difference was exactly this copy.
3. ``host_ram_ledger`` with the post: it is a STANDING shmem post (in the boot total as well as the peak), and without it the total is smaller by
   exactly its GiB -- so a reader can reconcile the ledger against ``/proc/meminfo`` and ``docker stats`` without guessing.

CPU only (CUDA_VISIBLE_DEVICES=). Short test, shared lock /tmp/q1_pytest.lock."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# measured on the running boot boot_weg2_dkrnfnvfp4bbar1sw311021932_862730a3c3_1102_193243.D.log
KV_PAGE_BYTES = 786432          # "[arena] ...arena-786432.bin: 16384 slots x 786432 bytes = 12.21 GiB"
KV_PAGE_TOKENS = 64             # --page-size 64
BLOB_BYTES = 115458048          # "[arena] ...arena-115458048.bin: 64 slots x ... = 6.89 GiB"
INDEX_BYTES = 49152             # "[arena] ...arena-49152.bin: 16384 slots x ... = 0.78 GiB"
POOL_ROWS = 1048640             # FORMHP-KVSTREAM ON: "... for 1048640 rows x 12 layers"
MAX_TOTAL_TOKENS = 1048576
PAGE_SIZE = 64


def _plan():
    """A plan stub with exactly the attributes ``host_ram_ledger`` reads."""
    geo = SimpleNamespace(num_layers=48, expert_layer_bytes=2 * 1024 * 1024)
    return SimpleNamespace(ledger_bytes=(), cold_gib=15.94, slots=[111], geometry=geo)


def _ledger(**kw):
    from flliper.srt.formhp_plan import host_ram_ledger

    args = dict(
        host_ram_gib=125.7,
        hicache_l2_gib=8.0,
        rank_processes_gib=12.0,
        mailbox_gib=2.0,
        pinned_cache_gib=6.0,
        swap_pin_ring_gib=0.5,
        hicache_pinned_gib=4.11,
        exchange_gib=0.24,
        room_ram_copy_gib=11.66,
        ple_backend="checkpoint",
    )
    args.update(kw)
    return host_ram_ledger(_plan(), None, **args)


def test_host_copy_gib_matches_the_boons_own_line():
    """``host_copy_gib`` equals what FORMHP-KVSTREAM ON prints: 12.00 GiB for 1048640 rows x 12 layers.

    The exact product is 12.000732421875 GiB -- the printed 12.00 is that value at two decimals, and the pool's rows carry the page padding
    (MAX_TOTAL_TOKENS + PAGE_SIZE), which is why the figure is not exactly 12."""
    from flliper.srt.formhp_kvstream import host_copy_gib

    assert host_copy_gib(12, 512, POOL_ROWS) == pytest.approx(12.000732421875, abs=1e-9)
    assert f"{host_copy_gib(12, 512, POOL_ROWS):.2f}" == "12.00"
    # the same product the arena page width is made of: per token per layer (K+V) = 1024 B
    assert host_copy_gib(12, 2 * 256 * 1, POOL_ROWS) == pytest.approx(12.000732421875, abs=1e-9)
    # without the page padding the product is exactly 12 GiB (12288 B x 2**20 rows): the printed excess is the +64 padded rows, not a rounding
    assert host_copy_gib(12, 512, MAX_TOTAL_TOKENS) == pytest.approx(12.0, abs=1e-12)


def test_kv_stream_host_gib_from_geometry_and_server_args(monkeypatch):
    """The booking the ledger gets is computed from THIS boot's geometry + args: the WHOLE copy (12.00 GiB) when the host
    copy boots pinned, the BOOT-STAGE prefix only when the staged form (formhp-hostram-1111) is on -- the staged form
    maps rows [boot stage + 2 pages) at boot, everything above it follows the KV stage by event."""
    import flliper.srt.formhp_hostkv as hk
    import flliper.srt.formhp_kv_elastic as ke
    import flliper.srt.formhp_kvstream as kvs
    import flliper.srt.formhp_model_geometry as fmg
    from flliper.srt.formhp_kvstream import host_copy_gib
    from flliper.srt.formhp_plan import kv_stream_host_gib

    hk.reset_for_tests()          # (re)read the staged switch after the env of THIS test

    geo = SimpleNamespace(kind="geometry", attn_layers=12, kv_heads=2, head_dim=256)
    monkeypatch.setattr(fmg, "_BOOT_GEO", geo)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=MAX_TOTAL_TOKENS, page_size=PAGE_SIZE,
                                                kv_cache_dtype="fp8_e4m3"))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")       # nemochonk-1219 (k23): the build stages only with a stage form -- the K/V ladder of group D
    assert kvs.wanted() is True
    # staged (default ON): boot rows = boot stage + 2 pages, capped at the pool rows -- same source as _host_copy_boot_rows
    boot_rows = min(MAX_TOTAL_TOKENS + PAGE_SIZE, int(ke.boot_tokens()) + 2 * PAGE_SIZE)
    assert kv_stream_host_gib() == pytest.approx(host_copy_gib(12, 512, boot_rows), abs=1e-9)
    # a bf16 cache doubles the cell -- the itemsize comes from the args, not from a constant
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=MAX_TOTAL_TOKENS, page_size=PAGE_SIZE,
                                                kv_cache_dtype="bfloat16"))
    assert kv_stream_host_gib() == pytest.approx(2 * host_copy_gib(12, 512, boot_rows), abs=1e-9)
    # unstaged (FLLIPER_FORMHP_KV_HOST_STAGED=0): the whole copy stands from the boot -> the printed 12.00 GiB again
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=MAX_TOTAL_TOKENS, page_size=PAGE_SIZE,
                                                kv_cache_dtype="fp8_e4m3"))
    monkeypatch.setenv("FLLIPER_FORMHP_KV_HOST_STAGED", "0")
    hk.reset_for_tests()                                # drop the cached switch value
    assert kv_stream_host_gib() == pytest.approx(12.0, abs=0.01)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=MAX_TOTAL_TOKENS, page_size=PAGE_SIZE,
                                                kv_cache_dtype="bfloat16"))
    assert kv_stream_host_gib() == pytest.approx(24.0, abs=0.02)
    # k23: staged switch ON but Form B without a group has no stage form -- the build pins the whole copy, the plan prices it
    monkeypatch.delenv("FLLIPER_FORMHP_KV_HOST_STAGED")
    monkeypatch.delenv("FLLIPER_PDFLIP_GROUP")
    hk.reset_for_tests()
    assert kv_stream_host_gib() == pytest.approx(24.0, abs=0.02)
    # switched off: nothing is booked
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")
    assert kv_stream_host_gib() == 0.0


def test_ledger_books_the_stream_as_a_standing_shmem_post():
    """With the copy booked the total rises by exactly its GiB, the boot total too (a standing post), and the class is shmem."""
    from flliper.srt.formhp_plan import LEDGER_CLASSES, ledger_class

    without = _ledger(kv_stream_gib=0.0)
    with_it = _ledger(kv_stream_gib=12.0)
    assert "kv_stream_gib" not in without["items_gib"]
    assert with_it["items_gib"]["kv_stream_gib"] == pytest.approx(12.0)
    assert pytest.approx(with_it["total_gib"] - without["total_gib"], abs=1e-9) == 12.0
    assert pytest.approx(with_it["boot_gib"] - without["boot_gib"], abs=1e-9) == 12.0
    assert ledger_class("kv_stream_gib") == "shmem"
    assert "kv_stream_gib" in LEDGER_CLASSES or ledger_class("kv_stream_gib") in LEDGER_CLASSES
    # the shmem class total carries it, so a watcher comparing classes matches meminfo's Shmem
    assert pytest.approx(with_it["by_class_gib"]["shmem"] - without["by_class_gib"]["shmem"], abs=1e-9) == 12.0


def test_ledger_default_reads_the_same_inputs(monkeypatch):
    """``kv_stream_gib=None`` derives from geometry + args -- a caller that does not pass the number still gets it booked."""
    import flliper.srt.formhp_kvstream as kvs
    import flliper.srt.formhp_model_geometry as fmg

    geo = SimpleNamespace(kind="geometry", attn_layers=12, kv_heads=2, head_dim=256)
    monkeypatch.setattr(fmg, "_BOOT_GEO", geo)
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args",
                        lambda: SimpleNamespace(max_total_tokens=MAX_TOTAL_TOKENS, page_size=PAGE_SIZE,
                                                kv_cache_dtype="fp8_e4m3"))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1")
    assert kvs.wanted() is True
    got = _ledger()                      # no kv_stream_gib passed
    assert got["items_gib"]["kv_stream_gib"] == pytest.approx(12.0, abs=0.01)


# formhp-hostram2-1102 (strand 5): the L2 arenas booked at their REAL size, measured when they are mapped
def test_l2_arena_gib_planned_before_the_bind_then_measured(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(fp, "_L2_ARENAS", {})
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_GIB", "12")
    gib, src = fp.l2_arena_gib()
    assert gib == pytest.approx(12.0) and src.startswith("planned")
    # boot 225624: KV 16384 x 786432, QSA indexer 16384 x 49152, Mamba 64 x 115458048
    fp.note_l2_arena("/dev/shm/x/arena-786432.bin", 16384 * KV_PAGE_BYTES)
    fp.note_l2_arena("/dev/shm/x/arena-49152.bin", 16384 * INDEX_BYTES)
    tot = fp.note_l2_arena("/dev/shm/x/arena-115458048.bin", 64 * BLOB_BYTES)
    gib, src = fp.l2_arena_gib()
    assert src == "measured" and gib == pytest.approx(tot)
    assert tot == pytest.approx((16384 * KV_PAGE_BYTES + 16384 * INDEX_BYTES + 64 * BLOB_BYTES) / 2**30)  # 19.63 without slot headers


def test_ledger_books_the_measured_l2_arenas_by_default(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(fp, "_L2_ARENAS", {"/dev/shm/x/arena-786432.bin": 16384 * KV_PAGE_BYTES, "/dev/shm/x/arena-115458048.bin": 64 * BLOB_BYTES})
    got = _ledger(hicache_l2_gib=None, kv_stream_gib=0.0)
    assert got["items_gib"]["hicache_l2_gib"] == pytest.approx((16384 * KV_PAGE_BYTES + 64 * BLOB_BYTES) / 2**30)
    fixed = _ledger(hicache_l2_gib=8.0, kv_stream_gib=0.0)  # an explicit value still wins
    assert fixed["items_gib"]["hicache_l2_gib"] == pytest.approx(8.0)


@pytest.mark.parametrize("on, l2, pinned", [(False, 0.0, 0.0), (True, 8.0, 4.11), (None, 8.0, 4.11)])
def test_l2_posts_only_with_the_hierarchical_cache(monkeypatch, on, l2, pinned):
    """A server without the hierarchical cache maps no arena and pins no host pool: 12.1 GiB booked, none of it there (422B boot, 26.12.). None = the
    server args are not up: booked as before."""
    import types

    from flliper.srt import formhp_plan as fp
    from flliper.srt import runtime_context as rc

    def args():
        if on is None:
            raise RuntimeError("not up")
        return types.SimpleNamespace(enable_hierarchical_cache=on)

    monkeypatch.setattr(fp, "_L2_ARENAS", {})
    monkeypatch.delenv("FLLIPER_HICACHE_ARENA_GIB", raising=False)
    monkeypatch.setattr(rc, "get_server_args", args)
    it = _ledger(hicache_l2_gib=None, hicache_pinned_gib=None, kv_stream_gib=0.0)["items_gib"]
    assert it["hicache_l2_gib"] == pytest.approx(l2) and it.get("hicache_pinned_gib", 0.0) == pytest.approx(pinned)


def test_kv_cache_elem_bytes_from_the_torch_dtype():
    """Review 84 (2b): the byte width from the resolved dtype -- an int8 cache is 1 byte, not 2."""
    from flliper.srt.formhp_plan import kv_cache_elem_bytes

    assert kv_cache_elem_bytes("fp8_e4m3") == 1 and kv_cache_elem_bytes("int8") == 1
    assert kv_cache_elem_bytes("bfloat16") == 2 and kv_cache_elem_bytes("auto", 2) == 2 and kv_cache_elem_bytes("float32") == 4
