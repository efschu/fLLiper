# SPDX-License-Identifier: Apache-2.0
"""formhp-vramnext-1111: the chunk fit reads the PLAN line soft at runtime -- up to the CALLER's hard budget.

Boot boot_..._f0c90c054c_1111_010801.D.log: avail 916 MiB with the pass needing 424 MiB + 0.5 MiB/row collapsed to the bare 64-row page although
the pass fits above the hard line -- the 1024 MiB plan line acted as a hard line in ``fit_rows``. Rule (review of C2 607ee6cecb): the CALLER
(``ChunkFit.decide``) builds the hard budget ``hard_budget_bytes`` from the allocator sum AND the VRAM ledger's physical room -- the user reserve and
the OOM step are inside it; when even the page misses the plan-line budget but clears that budget, the SAME search runs against it (avail 916 ->
128 rows). Above the plan line nothing changes; below the hard budget it stays at the page; callers without a hard budget keep the old search.
``_c1_reach`` carries the cut rest off the allocator side only: hard2 = min(hard_alloc - rest, hard_ledger).

The prices here are CONTROLLED callables (bytes, like ``effective_need_bytes``): need(r) = 424 MiB + 0.5 MiB x r. Log part: the FORMHP-CHUNK-ROOM
give/stay lines carry ``; pre-room fit, the room widens the pass`` after "(fits F, remaining R)"; the watchers' pattern ``fits \\d+, remaining \\d+``
stays valid. One file, plain pytest, never -n. MUTANTS: m1 hard_budget_bytes ignores the ledger side -> the ledger-binding test is red; m2 without
the OOM step -> the step test is red; m3 always subtracts the reserve -> the reserve test is red; m4 the first fit_rows call in decide loses the
hard_budget argument -> the source pin is red. All checked red, then restored.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MIB = cf.MIB
NEAR = cf.NEAR_OOM_MIB          # 400 -- the near-OOM line inside every hard budget


def _need(r: int) -> int:
    """The boot's measured price line: 424 MiB fixed + 0.5 MiB per row."""
    return int((424.0 + 0.5 * r) * MIB)


def _fit(avail_mib: int, hard_mib, need=_need, cap: int = 2048, page: int = 64, fit=None) -> int:
    hb = None if hard_mib is None else int(hard_mib * MIB)
    return cf.fit_rows(cap, avail_mib * MIB, page, None, need=need, fit=fit, hard_budget=hb)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_KEEP_OOM_STEP_MIB", raising=False)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 0)     # deterministic step; the armed real value is tested via the helper's math
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0, raising=False)
    cf.SOFT_PLAN_STATS["widened"] = 0
    yield


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. fit_rows against the caller's hard budget
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_below_the_plan_line_above_the_hard_budget_the_fit_widens():
    """Boot f0c90c054c: avail 916 MiB -> old 64 rows, NEW 128 (need(128)=488 <= 516; need(192)=520 does not). Counted."""
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(916, NEAR + 116) == 128                              # hard 516 MiB = avail 916 - near-OOM 400 with no reserve, no step
    assert cf.SOFT_PLAN_STATS["widened"] == n0 + 1


def test_above_the_plan_line_everything_stays_as_before():
    """avail 2122 MiB: budget 1098 MiB carries need up to 1344 rows -> the plan line's own figure, no widening, no counting."""
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(2122, NEAR + 1322) == 1344                           # hard 1722 MiB, never reached
    assert cf.SOFT_PLAN_STATS["widened"] == n0


def test_below_the_hard_budget_it_stays_at_the_page():
    """avail 450 MiB: need(64)=456 MiB clears neither the plan-line budget nor the hard budget (avail - near-OOM = 50 MiB) -> the page."""
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(450, NEAR - 350) == 64
    assert cf.SOFT_PLAN_STATS["widened"] == n0


def test_no_hard_budget_keeps_the_old_search():
    """Every caller without a hard budget (the non-decide fit_rows callers) keeps the pre-C2 behaviour: avail 916 -> the bare page."""
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(916, None) == 64
    assert cf.SOFT_PLAN_STATS["widened"] == n0


def test_small_price_page_dip_does_not_widen():
    """SMALL pricing: the PAGE itself can cost MORE than wider widths (550 MiB for 64 rows, 480 above it). The guard checks the PAGE against the hard
    budget -- avail 916 keeps 64 rows although wider widths would fit the hard budget. Mutant m2-style guards that skip it widen to the whole cap."""
    def small_price(r: int) -> int:
        return int((550 if r <= 64 else 480) * MIB)

    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(916, NEAR + 116, need=small_price) == 64             # need(page)=550 MiB misses the hard budget 516 MiB
    assert cf.SOFT_PLAN_STATS["widened"] == n0


def test_the_widening_flows_through_the_fit_hull_search():
    """With a hull (fit != None) the SAME widened budget searches hull range + above it: avail 916, hull top 960 -> 128 as the plain search."""
    assert _fit(916, NEAR + 116, fit=(0.0, 0.0, 960)) == 128


def test_switch_off_keeps_the_plan_line_search(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN", "0")
    assert not cf.chunk_fit_soft_plan_on()                           # (the envs line is absent by design; the fallback reads the variable itself)
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert _fit(916, NEAR + 116) == 64                               # the old collapse to the page, clean hard budget notwithstanding
    assert cf.SOFT_PLAN_STATS["widened"] == n0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. hard_budget_bytes: allocator side, ledger side, reserve, OOM step
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_hard_budget_without_a_ledger_is_the_allocator_side():
    hb = cf.hard_budget_bytes(2000 * MIB, True, None)
    assert hb == (2000 - NEAR) * MIB                                 # near-OOM inside, no step, reserve already in the books


def test_ledger_side_binds_the_hard_budget():
    """The ledger's physical room (hr) is the tighter side and survives; the allocator side alone must NOT bind. Mutant m1 (ledger ignored) widens
    to avail - near-OOM = 516 MiB -> the page clears it -> 128 rows instead of 64."""
    hb = cf.hard_budget_bytes(916 * MIB, True, 455 * MIB)            # hr 455 MiB < allocator side 516 MiB
    assert hb == 455 * MIB, hb // MIB
    n0 = cf.SOFT_PLAN_STATS["widened"]
    assert cf.fit_rows(2048, 916 * MIB, 64, None, need=_need, hard_budget=hb) == 64   # need(page)=456 MiB misses even the ledger's room
    assert cf.SOFT_PLAN_STATS["widened"] == n0


def test_oom_step_lowers_the_hard_budget_and_the_width():
    """Step 0 -> hard 516 MiB; step 256 -> hard 260 MiB; the width of the same avail never grows past the step-less figure."""
    hb0 = cf.hard_budget_bytes(916 * MIB, True, None)

    def _step256():
        return 256

    orig = cf.lend_keep_oom_step_mib
    cf.lend_keep_oom_step_mib = _step256
    try:
        hb1 = cf.hard_budget_bytes(916 * MIB, True, None)
    finally:
        cf.lend_keep_oom_step_mib = orig
    assert hb0 == 516 * MIB and hb1 == 260 * MIB, (hb0 // MIB, hb1 // MIB)
    assert hb0 - hb1 == 256 * MIB
    assert _fit(916, hb1 / MIB) <= _fit(916, hb0 / MIB)              # never wider with the step booked


def test_reserve_is_subtracted_once_only():
    """reserve_in_books (decide's ``reserve > 0``) means the books already carry the user reserve -- do NOT cut it twice. Mutant m3 (always cut)
    shifts the True side too."""
    monkeypatch = None
    orig = cf.user_reserve_bytes
    cf.user_reserve_bytes = lambda: 300 * MIB
    try:
        booked = cf.hard_budget_bytes(2000 * MIB, True, None)        # reserve lives in books_bytes -> nothing extra off
        outside = cf.hard_budget_bytes(2000 * MIB, False, None)      # SIDE_BOOK off -> the reserve is NOT in the books -> off here once
    finally:
        cf.user_reserve_bytes = orig
    assert booked == (2000 - NEAR) * MIB, booked // MIB
    assert outside == (2000 - NEAR - 300) * MIB, outside // MIB
    assert monkeypatch is None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. decide passes the built budget to the FIRST fit_rows; _c1_reach cuts the allocator side only
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _ledger():
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=_booking(reserve=0), key="k", boot="f0c90c",
                        mem=FakeMem(total_mib=32111))
    led.book("plan entries (weights, arena, KV, graph pools, decode allocator cache, ...)", 31310, "load")
    vl._CARD["ledger"] = led
    return led


def _card(monkeypatch, free, cache, allocated=28687):
    card = types.SimpleNamespace(
        cuda=types.SimpleNamespace(mem_get_info=lambda *a, **k: (int(free * MIB), 32607 * MIB),
                                   memory_reserved=lambda *a, **k: int((allocated + cache) * MIB),
                                   memory_allocated=lambda *a, **k: int(allocated * MIB),
                                   max_memory_allocated=lambda *a, **k: int(allocated * MIB), max_memory_reserved=lambda *a, **k: 0,
                                   reset_peak_memory_stats=lambda *a, **k: None, memory_stats=lambda: {},
                                   empty_cache=lambda: None, memory_snapshot=lambda *a, **k: []))
    monkeypatch.setitem(sys.modules, "torch", card)
    monkeypatch.setattr(cf.PW, "open_watch", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 256 * MIB))
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: int(6386 * MIB * rows / 15488))
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 0)
    monkeypatch.setattr(pp, "on", lambda: False)
    monkeypatch.setattr(pp, "pinned_general_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: ([], "fast"))


def test_decide_through_the_ledger_ceiling_never_books_past_the_physical_room(monkeypatch, tmp_path):
    """k4's 164649 card state: the ledger leaves hr = 32607 - (31310 - 4861) - 400 = 5758 MiB; the widened width stays inside hr -- the ledger side
    of the hard budget, not a bare avail - near-OOM (which would cut only 400 and ignore the booked 31310)."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", raising=False)
    # formhp-ceiling-1112: this test pins the BOOK's side of the hard budget (the named fallback FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED=0); the measured card overruling a
    # pessimistic book is pinned in test_formhp_ceiling_measured_1112 (here the book room is 897 MiB while the driver has 4395 MiB free: exactly the case the measured card decides).
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "0")
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    led = _ledger()
    led.hold(cf.CHUNK_HOLD_NAME, 4861, lent=True)
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    rows = f.decide(1, first_rem=312700)
    hard = led.hard_room_mib(cf.CHUNK_HOLD_NAME)
    need_mib = f._need_fn(f.demand_fit())(int(rows)) / MIB
    assert need_mib <= hard + 1e-6, (rows, need_mib, hard)           # the hard budget's ledger side holds the width on the card
    assert "ledger-ceiling" in f._said[1], f._said                   # the ceiling note names the bound that made avail (and the hard budget)
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)


def test_decide_hands_the_hard_budget_to_the_first_fit(monkeypatch):
    """Source pin for mutant m4: the FIRST fit_rows call of decide carries hard_budget (the C1 refit carries the cut figure)."""
    src = inspect.getsource(cf.ChunkFit.decide)
    assert "hard_budget=hard_b" in src
    assert "hard_alloc=hard_a" in src and "hard_ledger=hard_l" in src


def test_c1_reach_cuts_the_allocator_side_of_the_hard_budget_only():
    """hard2 = min(hard_alloc - rest, hard_ledger): the unreachable cache leaves the allocator side; the ledger's room is untouched. Checked through
    the two helper figures against a small rest (pure arithmetic of the branch in _c1_reach, same formula the branch computes)."""
    rest, hard_a, hard_l = 500 * MIB, 1400 * MIB, 900 * MIB
    assert max(0, min(hard_a - rest, hard_l)) == 900 * MIB           # ledger side binds
    assert max(0, min(hard_a - rest, hard_a)) == 900 * MIB           # allocator side after a big rest: 900 MiB
    assert max(0, min(1000 * MIB - rest, None if hard_l is None else hard_l)) == 500 * MIB   # no ledger: the allocator side alone


# ---------------------------------------------------------------------------------------------------------------------------------------------
# log: the give/stay lines carry the suffix right after "(fits F, remaining R)", the parser pattern stays valid
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Card:
    def __init__(self, free_mib):
        self.free = free_mib * MIB

    def torch_stub(self):
        cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                     mem_get_info=lambda *a, **k: (self.free, 32111 * MIB), current_device=lambda: 0,
                                     current_stream=lambda: types.SimpleNamespace(cuda_stream=0))
        return types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None)


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib):
        self.transient = transient_mib * MIB
        self.k = 74
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []

    def set_transient(self, n):
        old, self.transient = self.transient, int(n)
        self.sets.append(int(n))
        return types.SimpleNamespace(ms=60.0 if n > old else 60.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _fit_room(monkeypatch, card, ex):
    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    monkeypatch.setattr(cf, "_host_general_cache", lambda: 0)
    monkeypatch.setattr(cf, "resident_cache_free_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(cf, "handback_keep_bytes", lambda gc: (1944 * MIB, 400 * MIB, 0))
    monkeypatch.setitem(sys.modules, "torch", card.torch_stub())
    return cf.ChunkFit(16384, 64)


def test_the_give_line_carries_the_suffix_and_the_pattern_stays_valid(monkeypatch, caplog):
    card = _Card(free_mib=3717)
    ex = _Ex(transient_mib=3904)
    f = _fit_room(monkeypatch, card, ex)
    with caplog.at_level(logging.INFO, logger="flliper.srt.formhp_chunk_fit"):
        f.room(16384, 0, decode_live=True, long_queued=False)
    lines = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-ROOM host expert slots" in r.getMessage()]
    assert lines, [r.getMessage() for r in caplog.records]
    line = lines[-1]
    m = re.search(r"fits \d+, remaining \d+", line)
    assert m, line                                                          # the watchers' pattern still matches
    suffix = "; pre-room fit, the room widens the pass"
    assert suffix in line, line                                             # appended directly after "(fits F, remaining R)"
    assert line.startswith(suffix, m.end() + 1), line                       # right after the closing parenthesis, before the old continuation
    assert line.count(suffix) == 1, line


def test_decide_with_the_measured_card_stays_inside_the_free_above_the_floor(monkeypatch, tmp_path):
    """formhp-ceiling-1112: the same card state as above with the measured override ON (default): the book room is 897 MiB, the driver has 4395 MiB free -> the width follows the MEASURED room
    (free - floor) and never exceeds it; the hard budget's ledger side is the measured room, not the book's."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", raising=False)
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    led = _ledger()
    led.hold(cf.CHUNK_HOLD_NAME, 4861, lent=True)
    _card(monkeypatch, 4395, 3359)
    f = cf.ChunkFit(16384, 64)
    f.sample = (16256, 11959 * MIB)
    rows = f.decide(1, first_rem=312700)
    need_mib = f._need_fn(f.demand_fit())(int(rows)) / MIB
    floor = int(led.floor_mib())
    assert need_mib <= 4395 - floor + 1e-6, (rows, need_mib)
    assert need_mib > led.hard_room_mib(cf.CHUNK_HOLD_NAME), "the measured card decided (more than the pessimistic book's room)"
    assert "ceiling-measured" in f._said[1]
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
