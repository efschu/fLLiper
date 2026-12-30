# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p8c): under a plan with a fixed pass post the hold of a pass is what the pass CARRIES, and the one pass before the
boot's first sample is no wider than the book's room pays. CPU only; three device sequences of 20.12. replayed in the stand-ins of
test_formhp_pageroom_1219.py (p8).

  (1) ladder boot ncl12 (87ef483d36), the first request after READY, 29 tokens:
      FORMHP-CHUNK-FIT rows=1830 cap=4096 need=1248 MiB avail=2272 MiB (free 2516 + cache 919 - graph-private 803) source=plan
                ledger-ceiling avail 2272 -> 1584 MiB (physical room 561 MiB ...) ... ceiling-measured n=1: the book's cap 1584 MiB is overruled by
                the card's measured cap 2272 MiB ... fixed pass post=560 ... small=1248 MiB (demand 0.30 MiB/row x 1.25 + 256 + ring 306; ...
                FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 32894 MiB > NVML total 32607 MiB by 287 MiB (a hold of 'prefill chunk
                (FORMHP-CHUNK-FIT need)' made it so; open scopes={'prefill chunk (FORMHP-CHUNK-FIT need)': 1248} ...
                FORMHP-PF2 plan use=0 reason=prompt_below_threshold rest_rows=29 rows_without_lease=1830 ...
      and the twelve small requests after it each "rows=1535 ... need=1035 MiB ... physical room 561 MiB ... fixed pass
      post=560" -- 74 MiB above NVML each, the OVERBOOKED line is printed once. ``rows`` is the width that fits, the hold was its price.
  (2) line experts' boot e17A (56 cold experts, no ladder): "rows=3071 need=2301 MiB ... source=plan ... fixed pass post=1468" ->
      OVERBOOKED by 432 MiB; with p8's floor and ring bound still 1 970 MiB at 4096 rows = 100 MiB above NVML.
  (3) the serving boot (no cold expert): 1 792 MiB at 4096 rows on a post of 1 468 -- inside the card only by the near-OOM floor.
"""

from __future__ import annotations

import logging
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_k4_overbook_1102 as K4  # noqa: E402
import test_formhp_pageroom_1219 as P  # noqa: E402 -- the cards of p8's sequences
from test_formhp_pageroom_1219 import _clean  # noqa: E402,F401 -- its autouse fixture (ledger file, plan line 1024, profile, counters)
from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB, TOTAL = P.MIB, P.TOTAL
SWITCH = "FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST"
BUCKETS = (64, 96, 128, 192, 256, 384, 512)          # "FORMHP-CHUNK-GRAPH-PRICE ... points(bucket:max/replays) 64:-/0 96:-/0 ... 512:-/0"


@pytest.fixture(autouse=True)
def _counters(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    cf.UNMEASURED_POST.update(cut=0, carried=0)
    yield
    cf.UNMEASURED_POST.update(cut=0, carried=0)


def _ncl12_card(monkeypatch, *, post=560, lent=0, pass_post=True):
    """The card under the armed K/V ladder: driver free 2516, cache 919 (104 of it split-free and booked), graph-private 803, swap
    staging 256; the ledger's entries 32206 MiB with the ladder's pass post of 560 inside ("physical room 561 MiB"); the unmeasured price of that
    boot: floor 0.30 MiB a row, the ring's geometry 102 MiB a 512 rows (204 at least: "ring 306" at 1830 rows, 204 at 1535, 408 at 2057, 816 at
    4096), a plan need far above it ("measured/plan need 2894 MiB" at 1830 rows; 2876 here); the prefill graph's buckets up to 512 rows."""
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="ncl12", mem=FakeMem(total_mib=32111))
    led.book("plan entries (experts up to the plan line, weights, K/V, graph pools, ...)", 32206.2 - post - lent, "load")   # "entries=32206", room 560.8
    if pass_post:
        led.book(vl.PASS_POST_NAME, post, "serve")
    else:
        led.book("another post of the same size (no pass post: the Qwen rule)", post, "serve")
    vl._CARD["ledger"] = led
    K4._card(monkeypatch, 2516.6, 815.0)                        # "#1028c BOUND driver_free ... 2516.6 MiB", "alloc_cache ... 919.6 MiB" less the booked 104
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 256 * MIB))
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: int((2599.0 + 0.217 * int(rows)) * MIB))
    monkeypatch.setattr(cf, "ring_parts", lambda rows: (102 * max(2, int(rows) // 512) * MIB, "geometry"))
    monkeypatch.setattr(cf, "graph_buckets", lambda: BUCKETS)
    gpl._LAST_PRIVATE_FREE.update(bytes=842202112, excluded=0)  # "#1027 graph-pool-free probe ... trapped=842202112"
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    return led, cf.ChunkFit(4096, 1)


def _small(rows, ring=204):
    """The unmeasured price of that boot in MiB (formhp_chunk_fit.small_need_bytes): 0.30 x 1.25 a row + 256 + the ring."""
    return 0.375 * rows + 256 + ring


def _held(led):
    return float(led.scopes[cf.CHUNK_HOLD_NAME])


# ---- (1) the ladder boot: the hold is what the pass carries ---------------------------------------------------------------------------------------
def test_repro_ncl12_040532_a_29_token_request_held_the_price_of_1830_rows(monkeypatch, caplog):
    monkeypatch.setenv(SWITCH, "0")
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=29)
    line = P._lines(caplog)[-1]
    assert "FORMHP-CHUNK-FIT rows=1830 cap=4096 need=1248 MiB avail=2272 MiB" in line and "source=plan" in line
    assert "ledger-ceiling avail 2272 -> 1584 MiB (physical room 561 MiB" in line and "the book's cap 1584 MiB is overruled by the card's measured cap 2272 MiB" in line
    assert "fixed pass post=560" in line and "small=1248 MiB (demand 0.30 MiB/row x 1.25 + 256 + ring 306" in line
    assert width == 1830 and int(_held(led)) == 1248
    over = P._overbooked(caplog)
    assert len(over) == 1 and "> NVML total 32607 MiB by 287 MiB" in over[0] and "'prefill chunk (FORMHP-CHUNK-FIT need)': 1248}" in over[0]


def test_the_29_tokens_hold_their_graphs_bucket_and_the_width_stays(monkeypatch, caplog):
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=29)
    line = P._lines(caplog)[-1]
    assert "FORMHP-CHUNK-FIT rows=1830 cap=4096 need=1248 MiB avail=2272 MiB" in line          # the width that fits is the card's, as before
    assert " hold 484 MiB at 64 rows (what the pass carries, not the width's 1248 MiB; n=1; nemochonk-1219 p8c)" in line
    assert " unmeasured-post" not in line                                                       # 484 MiB are inside the room: nothing to cut
    assert width == 1830 and _held(led) == pytest.approx(_small(64))                            # the replayed graph's recorded width, not its 29 rows
    assert not P._overbooked(caplog)
    assert int(led.booked_mib("serve")) == 32206                                                # the post pays the hold: the book stands where it stood
    assert cf.UNMEASURED_POST == {"cut": 0, "carried": 1}


@pytest.mark.parametrize("rest,hold_rows", [(29, 64), (32, 64), (64, 64), (65, 96), (200, 256), (256, 256), (300, 384), (512, 512), (513, 513), (700, 700), (1023, 1023)])
def test_every_request_below_a_measurable_pass_holds_its_own_rows_or_its_bucket_inside_the_card(monkeypatch, caplog, rest, hold_rows):
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=rest)
    assert width == 1830 and " unmeasured-post" not in P._lines(caplog)[-1]                     # one pass, never cut (it could not leave a sample)
    assert _held(led) == pytest.approx(_small(hold_rows))
    assert not P._overbooked(caplog)                                                            # at most 843 MiB: 282 into the card's floor, never above NVML


def test_the_twelve_small_requests_after_it(monkeypatch, caplog):
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        for i in range(12):
            f.decide(1 + 2 * i, first_rem=32)
            f.note_forward(2 + 2 * i, 32)
            assert _held(led) == pytest.approx(_small(64))                                      # the launch keeps the bucket's price (not 32 rows')
    assert not P._overbooked(caplog)
    assert cf.UNMEASURED_POST["carried"] == 12 and cf.UNMEASURED_POST["cut"] == 0


def test_a_request_that_shares_its_pass_is_booked_at_the_width(monkeypatch, caplog):
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        f.decide(1, first_rem=29, more_waiting=True)                                            # another request waits: the pass may carry up to the width
    line = P._lines(caplog)[-1]
    assert " hold " not in line.split("small=")[0] and int(_held(led)) != int(_small(64))
    assert cf.UNMEASURED_POST["carried"] == 0


def test_a_measurable_request_under_the_ladder_runs_whole_and_is_the_sample(monkeypatch, caplog):
    """1500 rows, nobody lending: the room carries 269 rows, the narrowest measurable pass is 1024 -- and the even part of 1024 (2 x 750) were
    below it again. So the pass runs as decided; its hold is its own rows' (1022 MiB, 62 above NVML for this one pass) and it leaves the sample."""
    led, f = _ncl12_card(monkeypatch)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=1500)
    line = P._lines(caplog)[-1]
    assert width == 1830 and " unmeasured-post" not in line
    assert " hold 1022 MiB at 1500 rows (what the pass carries, not the width's 1248 MiB" in line
    assert len(P._overbooked(caplog)) == 1 and "by 62 MiB" in P._overbooked(caplog)[0]


def test_a_lent_room_counts_by_itself(monkeypatch, caplog):
    """ncl12: "rows=4096 cap=4096 need=2608 MiB ... physical room 2801 MiB" -- the ladder lent for the long prompt: nothing is cut."""
    led, f = _ncl12_card(monkeypatch, lent=2240)
    monkeypatch.setattr(K4.sys.modules["torch"].cuda, "mem_get_info", lambda *a, **k: (int(4756 * MIB), 32607 * MIB))
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=252976)
    line = P._lines(caplog)[-1]
    assert "FORMHP-CHUNK-FIT rows=4096 cap=4096 need=2608 MiB" in line and "physical room 2801 MiB" in line and " unmeasured-post" not in line
    assert width == 4081 and not P._overbooked(caplog) and cf.UNMEASURED_POST["cut"] == 0       # 62 equal parts; their hold (2602 MiB) fits the room


# ---- (2) + (3) boots without a ladder: the one unmeasured pass is as wide as the post pays ----------------------------------------------------------
@pytest.mark.parametrize("cold,cut,even,hold", [(0, 3237, 3099, 1418), (56, 2149, 2103, 1452)])        # (with a cold expert: 4 x 32 places of 3.19 MiB, two of the groups for what goes ahead)
def test_the_first_pass_of_a_boot_is_as_wide_as_the_post_pays(monkeypatch, caplog, cold, cut, even, hold):
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, cold)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=58872)
    line = P._lines(caplog)[-1]
    assert f"FORMHP-CHUNK-FIT rows={cut} cap=4096 need=14" in line and "physical room 1470 MiB" in line and "fixed pass post=1468" in line
    assert f" unmeasured-post n=1: width 4096 -> {cut} rows (the pass would carry 3925 rows = " in line
    assert f"against the book's room 1470 MiB, pass post 1468 MiB; nemochonk-1219 p8c)" in line and "stand in the card's floor" not in line
    assert width == even and int(_held(led)) == hold <= 1470                                    # the even part of the cut width, booked at its own rows
    assert int(led.booked_mib("serve")) == 32205 and not P._overbooked(caplog)                  # the post pays it: not one MiB above the plan
    said = [r.getMessage() for r in caplog.records if "FORMHP-CHUNK-FIT UNMEASURED-POST ON" in r.getMessage()]
    assert len(said) == 1 and f"first: width 4096 -> {cut} rows" in said[0] and "never below 1024 rows" in said[0]
    assert cf.UNMEASURED_POST == {"cut": 1, "carried": 1}


def test_repro_without_p8c_the_same_decision_holds_the_estimate(monkeypatch, caplog):
    monkeypatch.setenv(SWITCH, "0")
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, 56)
    with caplog.at_level(logging.INFO):
        f.decide(1, first_rem=58872)
    assert "FORMHP-CHUNK-FIT rows=4096 cap=4096 need=2200 MiB" in P._lines(caplog)[-1] and int(_held(led)) == 2200
    assert len(P._overbooked(caplog)) == 1                                                      # 330 MiB above NVML


def _run_and_collect(monkeypatch, f, ran, tensors_mib, grown_mib, rest):
    """The pass of the last decision ran ``ran`` rows (tensors + ``tensors_mib`` MiB, reserved + ``grown_mib`` MiB at their peaks); the next decision collects it."""
    a0 = int(f._last[1])
    res0 = int(f._watch_res0)
    f.note_forward(2, ran)
    monkeypatch.setattr(cf.ChunkFit, "_peaks", lambda self, torch, watch: (a0 + tensors_mib * MIB, res0 + grown_mib * MIB))
    return f.decide(2, first_rem=rest)


def test_after_exactly_one_unmeasured_pass_the_price_is_measured(monkeypatch, caplog):
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, 0)
    with caplog.at_level(logging.INFO):
        w1 = f.decide(1, first_rem=58872)
        assert w1 == 3099 and f.sample is None and cf.UNMEASURED_POST["cut"] == 1
        _run_and_collect(monkeypatch, f, w1, 1010, 1180, 58872 - w1)
    assert f.sample == (3099, 1180 * MIB)                                                       # the cut pass IS the boot's first sample
    line = P._lines(caplog)[-1]
    assert "source=measured 1180 MiB at 3099 rows" in line and " unmeasured-post" not in line
    assert cf.UNMEASURED_POST["cut"] == 1                                                       # cut once a boot


def test_the_cut_never_leaves_a_pass_that_cannot_be_the_sample(monkeypatch):
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, 0)
    f._pf_ctx = None
    hull = f.demand_fit()
    for rest in (58872, 14000, 4097, 4096, 3500, 3300, 3238, 2100, 1100, 1024, 700, 29):
        rows, note = f._unmeasured_post_cap(4096, 1470.0, False, hull, False, rest, False)
        ran = f._carried_rows(rows, rest, False)
        assert ran >= min(rest, cf.MIN_SAMPLE_ROWS), (rest, rows, ran)
        hold = cf.effective_need_bytes(f._hold_rows(rows, ran), None, mib_per_row=f.demand_mib_per_row, fit=hull)
        if note:
            assert rows == 3237 and hold <= 1470 * MIB, (rest, rows, hold // MIB)
        else:
            assert rows == 4096 and (hold <= 1470 * MIB or ran < 2 * cf.MIN_SAMPLE_ROWS), (rest, hold // MIB)
    # a rest of 3500 at the cut width is 2 x 1750 rows: measurable -> cut; a rest that fits the room is never cut
    assert f._unmeasured_post_cap(4096, 1470.0, False, hull, False, 3500, False)[0] == 3237
    assert f._unmeasured_post_cap(4096, 1470.0, False, hull, False, 3237, False) == (4096, "")


# ---- what p8c does not touch ----------------------------------------------------------------------------------------------------------------------
def test_a_plan_without_a_pass_post_books_as_before(monkeypatch, caplog):
    """The Qwen rule (the room's lender pays the pass, no fixed post): the same card, the same decisions, the same book with and without p8c."""
    seen = {}
    for sw in ("1", "0"):
        monkeypatch.setenv(SWITCH, sw)
        caplog.clear()
        led, f = _ncl12_card(monkeypatch, pass_post=False)
        cf.UNMEASURED_POST.update(cut=0, carried=0)
        with caplog.at_level(logging.INFO):
            w1 = f.decide(1, first_rem=29)
            h1 = _held(led)
            f.note_forward(2, 29)
            h2 = _held(led)
            w3 = f.decide(3, first_rem=1500)
            h3 = _held(led)
        lines = [re.sub(r" n=\d+", " n=#", ln.split("FORMHP-CHUNK-FIT ")[1]) for ln in P._lines(caplog)]   # the boot's running counters apart
        seen[sw] = (w1, h1, h2, w3, h3, lines, len(P._overbooked(caplog)), dict(cf.UNMEASURED_POST))
    assert seen["1"] == seen["0"]
    assert seen["1"][-1] == {"cut": 0, "carried": 0} and " hold " not in seen["1"][5][0].split("small=")[0] and "unmeasured-post" not in "".join(seen["1"][5])
    assert seen["1"][1] > seen["1"][2] > 0                      # decided width's price, then the launch's rebook to the 29 rows that ran: formhp-overbook-1107


def test_a_measured_pass_is_priced_by_its_measurement_and_never_cut(monkeypatch, caplog):
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, 0)
    f.sample = (3515, 1330 * MIB)                               # "source=measured 1330 MiB at 3515 rows" (line decode's boot)
    with caplog.at_level(logging.INFO):
        f.decide(1, first_rem=58872)
    line = P._lines(caplog)[-1]
    assert "source=measured 1330 MiB at 3515 rows" in line and " unmeasured-post" not in line and cf.UNMEASURED_POST["cut"] == 0


def test_a_room_that_does_not_carry_a_page_is_p8s_rule(monkeypatch, caplog):
    led, f = P._ncl11_card(monkeypatch)                         # "physical room 2 MiB": no booked room, the measured card decides
    led.book(vl.PASS_POST_NAME, 0.5, "serve")
    with caplog.at_level(logging.INFO):
        f.decide(1, first_rem=4000)
    line = P._lines(caplog)[-1]
    assert " page-room n=1:" in line and " unmeasured-post" not in line and cf.UNMEASURED_POST["cut"] == 0
    # the verdict of the page keeps the cap away whatever the width: the same call without the verdict cuts to the narrowest measurable pass
    hull = f.demand_fit()
    assert f._unmeasured_post_cap(4096, 1.5, True, hull, False) == (4096, "")
    assert f._unmeasured_post_cap(4096, 1.5, False, hull, False)[0] == cf.MIN_SAMPLE_ROWS


def test_a_plan_without_a_pass_post_is_never_cut_whatever_its_room(monkeypatch, caplog):
    """A book with 1470 MiB of plain headroom and NO pass post (a Qwen boot planned below the card): the unmeasured wide pass keeps its width."""
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = P._e17a_card(monkeypatch, 0)
    led.entries.pop(next(k for k, e in led.entries.items() if e.name == vl.PASS_POST_NAME))
    assert vl.pass_post_booked_mib() == 0.0
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=58872)
    line = P._lines(caplog)[-1]
    assert "FORMHP-CHUNK-FIT rows=4096 cap=4096 need=1792 MiB" in line and " unmeasured-post" not in line and " hold " not in line.split("small=")[0]
    assert width == 3925 and int(_held(led)) == 1792 and cf.UNMEASURED_POST == {"cut": 0, "carried": 0}


def test_the_helpers_are_pure_and_bounded(monkeypatch):
    led, f = _ncl12_card(monkeypatch)
    f._pf_ctx = cf.PassPriceCtx(29, 0, False)
    assert f._carried_rows(1830, 29, False) == 29 and f._carried_rows(1830, 29, True) is None and f._carried_rows(1830, None, False) is None
    assert f._carried_rows(4096, 58872, False) == 3925 and f._carried_rows(3237, 58872, False) == 3099
    assert f._hold_rows(1830, 29) == 64 and f._hold_rows(1830, 513) == 513 and f._hold_rows(1830, None) == 1830 and f._hold_rows(48, 29) == 48
    assert f._hold_rows(1830, 1830) == 1830 and f._hold_rows(1830, 4000) == 1830           # never above the decided width
    f._pf_ctx.off = "switch"
    assert f._hold_rows(1830, 29) == 29                         # no graph replay this decision: the pass's own rows
    assert cf.ChunkFit._pass_post_mib() == 560.0
    vl._CARD["ledger"] = None
    assert cf.ChunkFit._pass_post_mib() == 0.0
