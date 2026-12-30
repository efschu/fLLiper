# SPDX-License-Identifier: Apache-2.0
"""formhp-roomalias-1111 (a) (CPU only): the household prices the chunk room at the CHUNK-EVEN width the pass RUNS.

Befund (hf6q/hf6o boots): ChunkFit.room's measured-surplus branch asked ``_haus_ask(..., need=_haus_need_bytes(target), rows=target)``
with the DECIDED width (16384) although CHUNK-EVEN runs the pass at even_width(rest, 16384) (~15616 / boot: 14016-15837). 16384 is above
the lend pool's rows_max, so kept_credit() priced it as a WIDEN (credited ~250 MiB of the kept-but-unused pool) while the pass ran without
any widen inside the kept pool (PFPOOL PASS emptied=0, grow=0) -- need 6371 instead of ~2.7k rows and the 11.4 GB room never shrank to what
the pass uses. Fixed on the PRICING side only (the WIDEN protection stays): a decided width is priced at min(width, even-width of the
first request's rest) when CHUNK-EVEN narrows it; the even width above the pool's rows_max still reads as WIDEN. Switch
``FLLIPER_FORMHP_ROOM_EVENWIDTH`` (default ON; 0 = price the decided width as before).

Pinned (household spy like test_formhp_roomneed_1110; review 1112 EVEN: the priced size is the FIRST request's rest
``first_rem`` -- what ``_even`` and the decide use -- not the summed rest of all seatable requests):
  (1) surplus branch: rows / credit_rows == the even width (< the decided 16384), need == the price rows of THAT width;
  (2) the even width goes to the pool credit lookup AS IS (kept_credit keeps pricing the over-rows_max width as the small WIDEN value);
  (3) switch off: the decided width again (rows == target, credit_rows None -> lookup at target);
  (4) boundaries and purity: rest <= rows / even off / switch off -> unchanged width, NO logging or counters (last_even / even_passes);
  (5) the household lend branch: _rrows capped by the even width before pricing;
  (6) sum of several SHORT rests (3 x 6000 over a 16384 cap): the pass fills the full width with the adder, so the width
      STAYS 16384 even though the sum would narrow it; first_rem None: the decided width unchanged (protection);
  (7) the same pairing IN the lend branch: first_rem != remaining (6000 vs the sum 18000) keeps the lend at the UNSHORTENED
      run width, one long rest (first_rem == remaining) still caps it at the even width.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_vramhaus_1108 as vt  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
REST = 249148       # the first prompt's rest from the boot line ('remaining 249148')


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False
    yield
    vh.reset_for_tests()
    cf.LONGREST_EP.clear()
    cf.LONGREST_EP["on"] = False


def _fit(monkeypatch, slots_boot=None, transient_mib=5000):
    """The roomneed harness + a spy on _haus_ask + a recorder on the pool credit lookup."""
    f, ex = vt._room_fit(monkeypatch, transient_mib=transient_mib)
    if slots_boot is not None:
        ex.arena.slots_boot = slots_boot
    f.sample = (1000, 1)                       # measured: the surplus branch may run
    f.even_on = True                           # the EVEN rule is a premise of these tests (never depend on the boot's selftest)
    asks = []
    orig = f._haus_ask

    def spy(hh, ex_, held, need_bytes, rows, credit_rows=None, **kw):
        asks.append((int(need_bytes), int(rows), None if credit_rows is None else int(credit_rows)))
        return orig(hh, ex_, held, need_bytes, rows, credit_rows=credit_rows, **kw)

    monkeypatch.setattr(f, "_haus_ask", spy)
    credit_lookups = []

    def _credit(rows):
        credit_lookups.append(int(rows))
        return 250 * MIB                        # the small WIDEN-style value the kept pool returns above rows_max

    monkeypatch.setattr(cf, "_pool_credit", _credit)
    return f, ex, asks, credit_lookups


def _even(f, rows=16384):
    return cf.even_width(REST, rows, f.page, cf.even_tiny_rows())[0]


def test_surplus_branch_prices_the_even_width_not_the_decided_one(monkeypatch):
    f, _ex, asks, credit_lookups = _fit(monkeypatch)
    w = _even(f)
    assert w < 16384                            # CHUNK-EVEN narrows the 16384-row pass over the 249148-row rest
    f.room(16384, REST, decode_live=False, first_rem=REST)   # rows_fit >= target -> the measured-surplus branch
    assert asks, "the surplus branch never asked the household"
    need_bytes, rows, credit_rows = asks[-1]
    assert rows == w and credit_rows == w       # BOTH the priced rows and the credit rows follow the even width
    expect = f._haus_need_bytes(f._room_price_rows(w, REST))
    assert need_bytes == expect                 # the need of the EVEN width's price rows -- not of 16384
    assert expect < f._haus_need_bytes(16384)   # and therefore below the WIDEN-priced wish's need
    assert credit_lookups[-1] == w


def test_even_width_above_the_pool_rows_max_still_prices_a_widen(monkeypatch):
    # the pool credit lookup receives the EVEN width itself: kept_credit of a width above the lend's widest stays the small
    # WIDEN value (here: the recorder's fixed 250 MiB) -- the fix never hides a genuinely too-wide pass
    f, _ex, asks, credit_lookups = _fit(monkeypatch)
    w = _even(f)
    f.room(16384, REST, decode_live=False, first_rem=REST)
    assert credit_lookups[-1] == w              # looked up for the width the pass runs, as is
    assert asks[-1][2] == w


def test_switch_off_prices_the_decided_width(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_EVENWIDTH", "0")
    f, _ex, asks, credit_lookups = _fit(monkeypatch)
    f.room(16384, REST, decode_live=False)
    assert asks and asks[-1] == (f._haus_need_bytes(16384), 16384, None)   # exactly the old call shape
    assert credit_lookups[-1] == 16384          # rows if credit_rows is None: the decided width as before


def test_even_rows_helper_boundaries_and_purity(monkeypatch):
    f, _ex, _asks, _cl = _fit(monkeypatch)
    assert f._haus_even_rows(16384, REST) == _even(f)              # the even sibling of _even, same width
    assert f._haus_even_rows(16384, REST) == f._haus_even_rows(16384, REST)   # pure: same answer twice
    assert f._haus_even_rows(16384, 16384) == 16384                # rest inside one chunk: unchanged
    assert f._haus_even_rows(16384, 500) == 16384                  # rest below the chunk: unchanged
    assert f._haus_even_rows(16384, None) == 16384                 # no forecast: unchanged
    f.even_on = False
    assert f._haus_even_rows(16384, REST) == 16384                 # CHUNK-EVEN off: unchanged
    monkeypatch.setattr(f, "even_on", True)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_EVENWIDTH", "0")
    assert f._haus_even_rows(16384, REST) == 16384                 # switch off: unchanged
    assert f.last_even is None and f.even_passes == 0              # the pure sibling leaves no bookkeeping behind


def test_a_sum_of_short_rests_keeps_the_decided_width(monkeypatch):
    # review 1112 EVEN: three 6000-row requests over the 16384 cap (room_rest_sum = 18000). The pass's first rest is 6000 --
    # _even keeps 16384 (first_rem <= rows) and the adder fills the full width with the other requests. Pricing at the SUM
    # (the old (a) form: even_width(18000, 16384) = 9024) would lend too little and the pass would allocate past it.
    f, _ex, asks, credit_lookups = _fit(monkeypatch)
    sum_rows = 3 * 6000
    assert cf.even_width(sum_rows, 16384, f.page, cf.even_tiny_rows())[0] < 16384     # what the SUM would have priced
    f.room(16384, sum_rows, decode_live=False, first_rem=6000)                        # rows_fit >= target -> surplus branch
    assert asks, "the surplus branch never asked the household"
    assert asks[-1][1] == 16384 and asks[-1][2] == 16384                              # the decided width stands
    assert credit_lookups[-1] == 16384
    # protection: a caller without a forecast (first_rem None) keeps the decided width too
    assert f.room(16384, sum_rows, decode_live=False) or True
    assert asks[-1][1] == 16384


def test_lend_branch_prices_the_first_rest_not_the_sum_of_short_rests(monkeypatch):
    # review 1112 EVEN, lend branch ('elif _hh', big ceiling): the SUM of three short rests (3 x 6000 = 18000) is over the
    # 16384 cap while the FIRST request's rest (6000) fits inside it. The even cap must look at first_rem: with 6000 <= the
    # run width it keeps the width UNSHORTENED (what _haus_run_rows delivered, here 16384); pricing at the SUM would narrow
    # the lend to even_width(18000, ...) = 9024 while the adder still fills the full 16384 width -> lend too small.
    f, _ex, asks, credit_lookups = _fit(monkeypatch, slots_boot=175)   # ceiling pays the full wish: the base stays 16384
    sum_rows = 3 * 6000
    assert cf.even_width(sum_rows, 16384, f.page, cf.even_tiny_rows())[0] < 16384     # what the SUM would narrow to here
    f.room(64, sum_rows, decode_live=False, long_queued=True, long_rest=sum_rows, first_rem=6000)   # rows_fit < target -> the lend branch
    assert asks, "the lend branch never asked the household"
    assert asks[-1][1] == 16384 and asks[-1][2] == 16384                # the unsHORTENED width: first_rem fits inside it
    assert credit_lookups[-1] == 16384                                  # the pool credit looked up for that same width


def test_lend_branch_of_one_long_rest_still_caps_at_the_even_width(monkeypatch):
    # the pair to the sum case: ONE long rest over the cap (first_rem == remaining == REST) -- the even cap bites as before
    f, _ex, asks, credit_lookups = _fit(monkeypatch, slots_boot=175)   # ceiling pays the full wish: the base stays 16384
    f.room(64, REST, decode_live=False, long_queued=True, long_rest=REST, first_rem=REST)   # rows_fit < target -> the lend branch
    assert asks, "the lend branch never asked the household"
    assert _even(f) < 16384                             # CHUNK-EVEN narrows the 16384-row pass over the long rest
    assert asks[-1][1] == _even(f) and asks[-1][2] == _even(f)          # min(run width, even) BEFORE pricing
    assert credit_lookups[-1] == _even(f)


def test_household_lend_branch_caps_the_run_width_by_the_even_width(monkeypatch):
    f, _ex, asks, credit_lookups = _fit(monkeypatch, slots_boot=175)   # ceiling pays the full wish: _haus_run_rows stays 16384
    f.room(64, REST, decode_live=False, long_queued=True, long_rest=REST, first_rem=REST)   # rows_fit < target -> the household lend branch
    assert asks, "the household branch never asked"
    _need_bytes, rows, credit_rows = asks[-1]
    assert rows == _even(f) and credit_rows == _even(f)            # min(run-width, even) BEFORE pricing
    assert credit_lookups[-1] == _even(f)
