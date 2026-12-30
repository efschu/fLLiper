# SPDX-License-Identifier: Apache-2.0
"""formhp-vram-1107 (boot 230v5r
``boot_weg2_dkrnfnvfp4bbar1sw311071008_31ddc0f8b5_1107_100841.D.log``): who holds the 5090's cache and its non-torch bytes.

MEASURED in that log (host card, FORMHP-VRAMLEDGER / FORMHP-POOLS / PDFLIP-TAG-POOL):
  * ``outside-torch`` read 84 / 694 / 856 / 1198 / 1106 / 1014 / 890 / 1350 / 1018 / 892 / 1472 -- while ``outside + chunk room lent`` stood at
    1469 / 1584 / 1618 / 1624 / 1532 / 1532 / 1536 / 1536 / 1536 / 1538 / 1538: the lend moves bytes from outside-torch into torch's reserved, the true
    non-torch holding is ~1.54 GiB (SELFTEST phase growth: context 758 + modules 132 + attention workspaces 262 + capture 356 + serve ~28);
  * the cache (1.55 .. 2.06 GiB) = general 0.52 .. 1.0 GiB (whole 72 .. 576 returnable, split ~445 pinned beside live blocks) + private pools 0.78 .. 1.0 GiB
    (graph pools: decode 159 + prefill graph 114 + commit graphs 202; tag pools: the sixteen weights bands, ``inactive_gib`` 0.02-0.04 each = 0.37 GiB that
    ``empty_cache`` can never return and no post books);
  * the UNBOOKED delta (+109 .. +646) follows the general cache's returnable part.
Pinned: the owner split of the private pools (FORMHP-POOLS), the ledger's DECOMP text (ex-lent outside-torch + cache by owner, on every host line),
the Form B weight-chunk default (one tag pool instead of sixteen, switchable).
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pool_census as pc  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.pdflip import formhp_launch as fl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
TAGA, TAGB, GR, EARLY = (0, 20), (0, 10), (0, 22), (0, 1)


def _seg(pool, total, active, stream=1, expandable=False):
    return {"device": 0, "stream": stream, "total_size": total * MIB, "allocated_size": active * MIB, "active_size": active * MIB,
            "segment_pool_id": pool, "is_expandable": expandable, "blocks": []}


@pytest.fixture(autouse=True)
def _fresh():
    pc.reset_for_tests()
    saved = dict(pc.ORIGINS)
    pc.ORIGINS.clear()
    pc.ORIGINS[TAGA] = "pdflip_memory_saver.py:3509 tag_mem_pool < pdflip_memory_saver.py:4362 weights_region"
    pc.ORIGINS[TAGB] = "pdflip_memory_saver.py:3509 tag_mem_pool < pdflip_memory_saver.py:4407 weight_chunk_scope"
    pc.ORIGINS[GR] = "pool.py:110 get_or_create_global_graph_memory_pool < decode_cuda_graph_runner.py:1456 _capture_unhooked"
    yield
    pc.ORIGINS.clear()
    pc.ORIGINS.update(saved)
    pc.reset_for_tests()


SEGS = [
    _seg((0, 0), 400, 100),        # general: 300 free in a segment with a live block -> split
    _seg((0, 0), 100, 0),          # general: a wholly free segment -> whole
    _seg(TAGA, 1000, 944),         # tag pool, 56 free
    _seg(TAGB, 1400, 1362),        # tag pool, 38 free
    _seg(GR, 600, 441),            # graph pool, 159 free
    _seg(EARLY, 1500, 1462),       # made before the hooks: 38 free
]


def test_private_free_bytes_are_split_by_owner_kind():
    rows = pc.pool_rows(SEGS, 0)
    k = pc.private_by_kind(rows)
    assert k["tag"] == {"pools": 2, "reserved": 2400 * MIB, "free": 94 * MIB}
    assert k["graph"] == {"pools": 1, "reserved": 600 * MIB, "free": 159 * MIB}
    assert k["early"] == {"pools": 1, "reserved": 1500 * MIB, "free": 38 * MIB}
    assert pc.kind_of([r for r in rows if r["label"] == "general"][0]) == "general"
    txt = pc.kinds_text(rows)
    assert txt.startswith("private free 291 MiB = tag 94 (2 pools") and "graph 159 (1 pools" in txt and "early 38 (1 pools" in txt
    assert pc.kinds_text([r for r in rows if r["label"] == "general"]) == "-"


def test_the_savers_own_region_is_no_graph_pool():
    """nemochonk-1224: the makers as the Qwen's log of 24.12.2026 names them. Pool 0.1 holds the K/V ring and the states; under "graph" it made the recordings look 2,376 MiB underbooked. MUTANT: as it was."""
    row = lambda origin: {"label": "graph", "origin": origin}  # noqa: E731
    assert pc.kind_of(row("entrypoint.py:85 __init__ < entrypoint.py:76 _ensure_initialized < entrypoint.py:24 region")) == "tag"
    assert pc.kind_of(row("pdflip_memory_saver.py:3675 tag_pool_scope < pdflip_memory_saver.py:4362 weights_region")) == "tag"
    assert pc.kind_of(row("formhp_commit_graph.py:310 _pool < formhp_commit_graph.py:355 capture")) == "graph"


def test_the_pools_line_carries_the_owner_split(caplog):
    import logging

    with caplog.at_level(logging.INFO):
        pc.sample(SEGS, 0, now=1000.0)
    msg = [r.getMessage() for r in caplog.records if "FORMHP-POOLS unallocated" in r.getMessage()]
    assert msg and "by owner (formhp-vram-1107): private free 291 MiB = tag 94" in msg[0]


class _Mem:
    def __init__(self, total, free, alloc, reserved):
        self.t, self.f, self.a, self.r = total, free, alloc, reserved

    def free_total(self):
        return int(self.f * MIB), int(self.t * MIB)

    def stats(self):
        return int(self.a * MIB), int(self.r * MIB), int(self.r * MIB)


def _led(mem):
    booking = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0,
                             remainder_note="", side_mib={})
    return vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=booking, key="k", boot="t", mem=mem, clock=lambda: 1000.0)


def test_decomp_adds_the_lent_room_back_to_outside_torch():
    """230v5r: raw outside-torch 1350 with 186 MiB lent -> 1536 (the 1.54 GiB the phase growth says)."""
    mem = _Mem(total=32111, free=32111 - 32362 + 496, alloc=28844, reserved=30516)   # used 32362 incl. driver-reserved 496
    led = _led(mem)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 186.0, lent=True)      # (lent room, as formhp_kv_elastic books it; a plain hold asks the card first since formhp-verein-1111)
    s = led._sample()
    d = led.decomp_text(s)
    assert "outside-torch ex-lent-room 1536 (raw 1350 + room lent 186" in d
    assert "outside-torch ex-lent-room" in led._split(s, None)       # the line every host reading carries


def test_decomp_names_the_cache_by_census_owner():
    pc.sample(SEGS, 0, now=pc.STATE["t"] + 1e6 if False else 1000.0, log=False)
    mem = _Mem(total=32111, free=700, alloc=28844, reserved=30516)
    led = _led(mem)
    d = led.decomp_text(led._sample())
    assert "cache by census" in d and "general 400 (whole 100 returnable, split 300 pinned beside live blocks)" in d and "tag 94" in d


def test_decomp_is_silent_without_lend_and_census_and_never_raises():
    led = _led(_Mem(total=32111, free=700, alloc=100, reserved=200))
    assert led.decomp_text(led._sample()) == ""
    led.mem = types.SimpleNamespace()      # a reader that raises: the instrument says nothing
    assert led.decomp_text(object()) == ""


def test_peer_lines_do_not_carry_the_host_decomp():
    booking = vl.CardBooking(card=1, role="peer", total_mib=20480, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0,
                             remainder_note="", side_mib={})
    led = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=booking, key="k", boot="t", mem=_Mem(20480, 700, 300, 500),
                        clock=lambda: 1000.0)
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 100.0, lent=True)
    assert "DECOMP" not in led._split(led._sample(), None)


# ----------------------------------------------------------------------------------------------------- weight chunks
def _ns(**kw):
    return types.SimpleNamespace(formhp=True, weight_chunks=16, **kw)


def test_form_b_takes_one_weights_tag_pool_instead_of_sixteen():
    ns = _ns()
    line = fl.apply_formhp_weight_chunks(ns, {})
    assert ns.weight_chunks == fl.FORMB_WEIGHT_CHUNKS == 1
    assert line.startswith(fl.WEIGHT_CHUNKS_MARKER) and "--weight-chunks 16 -> 1" in line


def test_a_stated_count_wins_and_a_bad_one_refuses():
    ns = _ns()
    fl.apply_formhp_weight_chunks(ns, {fl.WEIGHT_CHUNKS_ENV: "16"})
    assert ns.weight_chunks == 16
    with pytest.raises(fl.FormHpRefused):
        fl.apply_formhp_weight_chunks(_ns(), {fl.WEIGHT_CHUNKS_ENV: "many"})


def test_other_boots_are_untouched():
    ns = types.SimpleNamespace(formhp=False, weight_chunks=16)
    assert fl.apply_formhp_weight_chunks(ns, {}) is None and ns.weight_chunks == 16


def test_apply_formhp_runs_it_before_the_options_are_read():
    import inspect

    src = inspect.getsource(fl.apply_formhp)
    assert src.index("apply_formhp_weight_chunks(ns, process_env)") < src.index("options_from_namespace(ns)")
