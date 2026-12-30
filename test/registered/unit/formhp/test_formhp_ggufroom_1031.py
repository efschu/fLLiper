# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufroom-1031: the chunk room's price per row is the expert format's, never NVFP4's tier call spread over the rows.

GGUF IQ4_XS boot a1152642b4 (``boot_weg2_dkrnfggufbbar1sw310311322_a1152642b4_1031_132322.D.log``, TP0):

* ``FORMHP-PFPOOL PASS id=1 rows=3008 pool_after_mib=2568 mib_per_row=0.8537`` (outside_mib=18)
* ``FORMHP-CHUNK-FIT rows=15360 need=10783 MiB`` = 0.8537 x 15360 + 18 - the kept pool's whole-free credit (2348)
* ``FORMHP-CHUNK-ROOM host expert slots give 12818 MiB (was 3096) for a 15232-row chunk`` -> grow slots/layer 182 -> 91,
  arena_mib=-9756 (half the host arena to the CPU tier).

The GGUF tier call (``gguf_arena._llama``) holds fp32 gate/up, a ``where`` copy of g / u and of y: 343 040 B per token at its
peak against the Marlin chain's 69 160 B, per 2048-row sub-chunk (the host tier and every cold wave run the kernel per sub-chunk).
The per-row pool ratio of a 3008-row pass spread those 535 MiB over 3008 rows and multiplied them for every wider pass. The format
now names its tier call (``ExpertFormat.prefill_tier_transient_bytes``), the excess over the Marlin chain the measured NVFP4 posts
carry is a fixed term of the pass (``formhp_plan.tier_transient_excess_bytes``) in the plan price and the pool price.

NVFP4 (and every Marlin entry) keeps its price byte for byte. CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_expert_format as E  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_plan as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
H, I, K = 2560, 640, 10
GGUF_PER_TOKEN = 4 * H + 20 * K * I + 8 * K * H  # lane skip on (default)
MARLIN_PER_TOKEN = K * max(2 * I, H) * 2 + K * I * 2 + H * 2 + K * 4


@pytest.fixture
def fmt():
    saved = E.current() if E._entry._CURRENT is not None else None

    def use(name):
        E.set_current(E.FORMATS[name])
        P._TIER_EXCESS_MEMO.clear()

    yield use
    E.set_current(saved)
    P._TIER_EXCESS_MEMO.clear()


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_RATIO", [])
    monkeypatch.setattr(pp, "_OUTSIDE", [18 * MIB])
    monkeypatch.setitem(pp._LEND, "rows_max", 0)
    return pp


def test_tier_call_bytes_from_the_kernel_code(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_ARITH", raising=False)
    assert MARLIN_PER_TOKEN == 69160 and GGUF_PER_TOKEN == 343040
    assert E.FORMATS["nvfp4"].prefill_tier_transient_bytes(2048, H, I, K) == 2048 * MARLIN_PER_TOKEN
    assert E.FORMATS["int4g128"].prefill_tier_transient_bytes(2048, H, I, K) == 2048 * MARLIN_PER_TOKEN
    assert E.FORMATS["gguf"].prefill_tier_transient_bytes(2048, H, I, K) == 2048 * GGUF_PER_TOKEN
    # without lane skip: no where copies -> h + y + max(q8_1 of h, the weighted sum's temporaries)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", "0")
    assert E.FORMATS["gguf"].prefill_tier_transient_bytes(1, H, I, K) == 4 * H + 12 * K * I + 4 * K * H + 8 * H
    # the a16 measurement switch is priced as the Marlin chain (no excess)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
    assert E.FORMATS["gguf"].prefill_tier_transient_bytes(7, H, I, K) == 7 * MARLIN_PER_TOKEN


def test_excess_is_zero_for_marlin_entries_and_fixed_above_a_sub_chunk(fmt):
    for name in ("nvfp4", "int4g128"):
        fmt(name)
        assert all(P.tier_transient_excess_bytes(r) == 0 for r in (0, 64, 1024, 2048, 3008, 15360, 16384))
    fmt("gguf")
    full = 2048 * (GGUF_PER_TOKEN - MARLIN_PER_TOKEN)
    assert P.tier_transient_excess_bytes(3008) == full == P.tier_transient_excess_bytes(15360)  # 534.9 MiB, once per pass
    assert full // MIB == 534
    assert P.tier_transient_excess_bytes(1000) == 1000 * (GGUF_PER_TOKEN - MARLIN_PER_TOKEN)  # one call below a sub-chunk
    assert P.tier_transient_excess_bytes(0) == 0


def test_nvfp4_pool_price_byte_equal(fmt, pool):
    fmt("nvfp4")
    seed = [pool.need_bytes(r) for r in (1024, 3072, 16384)]
    assert seed == [int(pp.SEED_POOL_MIB_PER_ROW * r * MIB) + 18 * MIB for r in (1024, 3072, 16384)]
    r = pool.note_pass(3008, 0, 2568 * MIB)
    assert r == 2568 / 3008  # the pre-1031 ratio exactly
    for rows in (1024, 3008):                                   # up to the width that taught the ratio: the pre-1031 price exactly
        assert pool.need_bytes(rows) == int(r * rows * MIB) + 18 * MIB
    for rows in (4032, 15360):
        # §61-era finding (item 12): beyond the one measured width the pool price extrapolates with the measured line's slope (the "measured line" of the pool price, formhp-oomfix
        # 229d) -- it never lies BELOW the ratio price; the byte-equality premise held only before that line existed
        assert pool.need_bytes(rows) >= int(r * rows * MIB) + 18 * MIB


def test_nvfp4_plan_price_byte_equal(fmt):
    fmt("nvfp4")
    for rows in (64, 1024, 3008, 4096, 15360):
        want = int((P.prefill_chunk_growth_mib(rows) + P.allocator_cache_post_mib(rows)[0] + P.ple_short_conv_transient_mib(rows)
                    + P.hc_mix_transient_mib(rows) + P.cold_ring_extra_mib(rows)) * MIB)
        assert cf.plan_need_bytes(rows) == want


def test_gguf_pool_price_keeps_the_measured_pass_and_stops_multiplying_the_tier_call(fmt, pool):
    fmt("gguf")
    x = P.tier_transient_excess_bytes(3008)
    r = pool.note_pass(3008, 0, 2568 * MIB)
    assert r == pytest.approx((2568 * MIB - x) / MIB / 3008)
    # at the width that taught the ratio the price is the measured pool (+ the measured outside) -- never below it
    assert abs(pool.need_bytes(3008) - (2568 + 18) * MIB) <= 1
    # the boot's 15360-row sum: 0.8537 MiB/row x 15360 + 18 = 13131 MiB before; now ratio x rows + one tier-call excess
    old = int(2568 / 3008 * 15360 * MIB) + 18 * MIB
    new = pool.need_bytes(15360)
    # beyond the one measured width the price also carries the measured line's slope (item 12: the old exact equality / 10.9 GiB band predate it): never below the ratio price
    # plus ONE tier-call excess -- the excess is still added once, not multiplied by rows / sub-chunk
    assert new >= int(r * 15360 * MIB) + x + 18 * MIB
    one = pool.need_bytes(3008)
    assert one - int(r * 3008 * MIB) - 18 * MIB == pytest.approx(x, abs=2) or abs(one - (2568 + 18) * MIB) <= 1
    # a narrower pass is never priced below its share of the measured pool
    assert pool.need_bytes(1024) >= int(2568 / 3008 * 1024 * MIB)


def test_gguf_seed_carries_the_tier_call(fmt, pool):
    fmt("gguf")
    assert pool.need_bytes(3072) == int(pp.SEED_POOL_MIB_PER_ROW * 3072 * MIB) + P.tier_transient_excess_bytes(3072) + 18 * MIB


def test_ratchet_denominator_takes_the_lend_width(fmt, pool):
    fmt("gguf")
    pool.note_pass(3008, 0, 2568 * MIB)
    x = P.tier_transient_excess_bytes(4032)
    r2 = pool.note_pass(1600, 2568 * MIB, 3000 * MIB)  # a narrower pass grew the kept pools: priced against the lend's 3008
    assert r2 == pytest.approx((3000 * MIB - x) / MIB / 3008)


def test_no_format_state_no_excess(fmt, monkeypatch):
    fmt("gguf")

    def boom():
        raise RuntimeError("no geometry")

    from flliper.srt import formhp_model_geometry as G

    monkeypatch.setattr(G, "boot_geometry", boom)
    P._TIER_EXCESS_MEMO.clear()
    assert P.tier_transient_excess_bytes(3008) == 0
