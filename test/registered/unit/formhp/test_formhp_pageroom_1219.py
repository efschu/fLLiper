# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p8): small requests under an armed K/V ladder buy no chunk room. CPU only, plain pytest.

Device 20.12., Mistral Large 5 (page 1) with the K/V ladder armed. Two
number sequences of that boot are replayed here:

(a), a 32-row request, the card 1682 MiB driver-free:
      FORMHP-CHUNK-FIT rows=1 cap=4096 need=460 MiB avail=1026 MiB (free 1682 + cache 1056 - graph-private 876) source=plan ledger-ceiling avail
      1493 -> 1026 MiB (physical room 2 MiB = NVML total - booked without this chunk - user reserve - near-OOM ...) side-booked 274 MiB ... small=460
      MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 204 ...)
      FORMHP-VRAMHAUS card=0 ev=pass_start consumer=chunk-room need=540(seed) rows=32 ... entscheidung=grant room 0->745 (+745) frei 2 ...
      FORMHP-KVELASTIC grow kv_tokens=141016->141016 slots_per_layer=510->501 host_slots=3817 demoted=252 ... ms=676.3
      FORMHP-KV-WAIT kind=chunk ms=676.3 converted=13 why=room
    -- the book's room was +2 MiB, so the plan line acted as a gate ("fits 1" -> 31 saved chunks -> a small-rest room). With "physical room -4 MiB"
    the same boot let the measured card decide: "rows=192 need=557 MiB avail=1376 MiB".
(b), a follow-up turn of a 253k conversation:
      FORMHP-CHUNK-ROOM host expert slots give 2605 MiB (was 0) for a 4096-row chunk (fits 192, remaining 253026)
      FORMHP-KVELASTIC grow ... demoted=840 ... ms=194.2
      FORMHP-REPREFILL ... prompt=253026 session_prefix_known=252928 matched=252928 ... computed=98
    -- the room hook counted the whole prompt: no prefix match is made for a waiting request before the adder on a host without the hierarchical cache.
(c), the first chunk of the long prefill: "small=3120 MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 816 ...)", measured "2596 MiB at 4081 rows".

A third sequence, WITHOUT a ladder (the experts line's boot, 20.12., karte/experten/fenster_e17A_f6f5d97a66_1220_025541, 56 cold experts,
the 3080s 1391 MiB free so no peer binds the width):
      FORMHP-CHUNK-FIT rows=3071 cap=4096 need=2301 MiB avail=3405 MiB (free 3640 + cache 819 - graph-private 684) source=plan ledger-ceiling avail
      3405 -> 2493 MiB (physical room 1470 MiB ...) ... ceiling-measured n=1: the book's cap 2493 MiB is overruled by the card's measured cap 3405 MiB
      ... - fixed pass post=1468 ... small=2301 MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 510; ... ring src=geometry ...)
      FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 33039 MiB > NVML total 32607 MiB by 432 MiB (... {'prefill chunk ...': 2301}
"""

from __future__ import annotations

import logging
import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_k4_overbook_1102 as K4  # noqa: E402 -- the card / ledger stand-ins of the ledger-ceiling tests
from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as _fc  # noqa: E402,F401 -- with the real torch: a test below puts a stand-in in its place, and a module first loaded then would keep it
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.planner import graph_pool_ledger as gpl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1 << 20
TOTAL = 32607


@pytest.fixture(autouse=True)
def _clean(tmp_path, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    for k in ("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "FLLIPER_FORMHP_CHUNK_FIT_SOFT_PLAN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")   # the device's plan line (the suite's conftest plans to 400)
    monkeypatch.setenv("FLLIPER_FORMHP_SOFT_LINE", "0")                # ... and this model's passes stay above it (formhp_model_switches; with it at 1 the 18 rows below are the whole 32)
    cf.RING_CAP["capped"] = 0
    prof = fp.model_profile()
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    cf.PAGE_ROOM.update(short=0, lifted=0)
    H.HEAD_MATCH.update(made=0, ms=0.0, failed=0, said=False)
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(prof or None)
    vl._CARD["ledger"] = None
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)


# ---- (a) the book's room does not carry one page ------------------------------------------------------------------------------------------------
def _ncl11_card(monkeypatch, *, free=1682, book_room=2, page=1, cap=4096, private=876):
    """The card: driver free 1682, general cache 1056 (95 of it split-free and booked), graph-private 876, side books 18 + 256, the
    ledger booked up to ``book_room`` MiB under NVML total - near-OOM; the unmeasured price of that boot (small: 0.40 x 1.25 x rows + 256 + ring 204
    up to 2048 rows / 816 above; plan: "measured/plan need 2671 MiB" at 64 rows, 3546 at 4096)."""
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="ncl11", mem=FakeMem(total_mib=32111))
    led.book("plan entries (experts up to the plan line, weights, K/V, graph pools, ...)", TOTAL - vl.NEAR_OOM_MIB - book_room, "load")
    vl._CARD["ledger"] = led
    K4._card(monkeypatch, free, 1056 - 95)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (18 * MIB, 256 * MIB))
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: int((2657.0 + 0.217 * int(rows)) * MIB))
    monkeypatch.setattr(cf, "ring_parts", lambda rows: ((204 if int(rows) <= 2048 else 816) * MIB, "routed-unmeasured"))
    gpl._LAST_PRIVATE_FREE.update(bytes=private * MIB, excluded=0)
    return led, cf.ChunkFit(cap, page)


def _lines(caplog, mark="FORMHP-CHUNK-FIT rows="):
    return [r.getMessage() for r in caplog.records if mark in r.getMessage()]


def _replay_price(monkeypatch, first_rem):
    """The replay price on: "price-src=measured-graph graph=55 MiB (measured-graph bucket 64: max 44 MiB of last 2 replays x 1.25)
    split-credit 13 MiB" for a pass of at most the first request's rows."""
    monkeypatch.setattr(cf.PassPriceCtx, "graph", lambda self, r: ((55 * MIB, "measured-graph bucket 64: max 44 MiB of last 2 replays x 1.25")
                                                                    if int(r) <= int(first_rem) else (None, "wider")))
    monkeypatch.setattr(cf.PassPriceCtx, "credit", lambda self, r: 13 * MIB if int(r) <= int(first_rem) else 0)


@pytest.mark.parametrize("replay", [False, True])
def test_repro_ncl11_a_book_room_of_2_mib_cut_a_32_row_request_to_one_row(monkeypatch, caplog, replay):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "0")    # the measured way off = the decision the device made
    led, f = _ncl11_card(monkeypatch)
    if replay:
        _replay_price(monkeypatch, 32)                                       # without: ("price-src=old (unmeasured)")
    with caplog.at_level(logging.INFO, logger=cf.__name__):
        rows = f.decide(1, first_rem=32)
    assert rows == 1 and int(f._avail) // MIB == 1026                        # "rows=1 ... avail=1026 MiB"
    line = _lines(caplog)[-1]
    assert "need=460 MiB" in line and "ledger-ceiling avail 1493 -> 1026 MiB (physical room 2 MiB" in line
    assert "small=460 MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 204" in line
    # ... which is what made the room: the whole request would have been 31 more chunks (the room's small-rest gate asks >= 2)
    assert cf.saved_chunks(32, rows, 32, 1) == 31 >= cf.room_min_saved_chunks() and cf.PAGE_ROOM["lifted"] == 0


def test_the_measured_card_decides_and_the_replaying_request_runs_whole(monkeypatch, caplog):
    led, f = _ncl11_card(monkeypatch)
    _replay_price(monkeypatch, 32)
    with caplog.at_level(logging.INFO, logger=cf.__name__):
        rows = f.decide(1, first_rem=32)
    # the cap is the allocator's 1493 MiB (the measured cap 1008 + plan line is above it): budget 469 MiB above the plan line; the replay costs 42
    assert rows == 32 and int(f._avail) // MIB == 1493
    assert cf.saved_chunks(32, rows, 32, 1) == 0                              # nothing to save: no small-rest room is asked
    assert cf.PAGE_ROOM == {"short": 1, "lifted": 1}
    line = _lines(caplog)[-1]
    assert "page-room n=1: the book's room 2 MiB does not carry one page (1 row(s), 460 MiB) -- no booked room, the measured card decides" in line
    assert "ceiling-measured" in line and "measured free = min(now 1682, window 1682) - owed return 0 - side books 274 MiB" in line
    # the pass's hold is BOOKED as before -- at the raw price of the decided width, not at the replay's (476 = 0.5 x 32 + 256 + 204)
    assert round(led.scopes[cf.CHUNK_HOLD_NAME]) == 476 and cf.CHUNK_HOLD_NAME in led.lent


def test_before_the_replay_is_measured_the_request_takes_two_passes_and_still_no_room(monkeypatch):
    monkeypatch.setenv(cf.WHOLE_REST_ENV, "0")                                # (nemochonk-422b-1225: a rest that clears the hard budget goes in one pass)
    led, f = _ncl11_card(monkeypatch)                                         # No replay price yet
    rows = f.decide(1, first_rem=32)
    need = f._need_fn(f.demand_fit())
    assert rows == 18 and need(18) <= 469 * MIB < need(19)                    # 0.5 MiB a row + 460 against 1493 - 1024
    assert cf.saved_chunks(32, rows, 32, 1) == 1 < cf.room_min_saved_chunks()  # one chunk saved: below the room's gate
    assert cf.PAGE_ROOM["lifted"] == 1


def test_every_decision_of_this_kind_is_a_line_of_its_own(monkeypatch, caplog):
    led, f = _ncl11_card(monkeypatch)
    _replay_price(monkeypatch, 32)
    with caplog.at_level(logging.INFO, logger=cf.__name__):
        for _ in range(3):
            led.hold(cf.CHUNK_HOLD_NAME, 0)
            f.decide(1, first_rem=32)
    lines = [x for x in _lines(caplog) if "page-room n=" in x]
    assert len(lines) == 3 and all(f"page-room n={i + 1}:" in lines[i] for i in range(3)) and cf.PAGE_ROOM["lifted"] == 3


@pytest.mark.parametrize("free,rows_want", [(1682, 32), (1100, 32), (720, 32), (700, 1), (450, 1)])
def test_the_near_oom_line_of_the_measured_card_is_the_hard_bound(monkeypatch, free, rows_want):
    # measured room = driver free - side books 274 - floor 400 (near-OOM, no user reserve here): 1008 / 426 / 46 / 26 / < 0 MiB. The replay costs 42:
    # it runs whole while the measured room holds it, and stays one page below that -- never a pass on VRAM the card does not have above near-OOM
    led, f = _ncl11_card(monkeypatch, free=free)
    _replay_price(monkeypatch, 32)
    assert f.decide(1, first_rem=32) == rows_want
    meas = free - 274 - vl.NEAR_OOM_MIB
    assert (rows_want == 32) is (meas >= 42)


def test_the_user_reserve_stays_outside_the_measured_room(monkeypatch):
    led, f = _ncl11_card(monkeypatch, free=1682)
    _replay_price(monkeypatch, 32)
    monkeypatch.setattr(vl, "card_floor_mib", lambda default: 400 + 1000)     # near-OOM 400 + a user reserve of 1000 MiB
    assert f.decide(1, first_rem=32) == 1                                     # 1682 - 274 - 1400 = 8 MiB: the replay's 42 do not fit


def test_a_book_room_that_carries_the_page_decides_as_before(monkeypatch, caplog):
    monkeypatch.setenv(cf.WHOLE_REST_ENV, "0")                                # (nemochonk-422b-1225: a rest that clears the hard budget goes in one pass)
    led, f = _ncl11_card(monkeypatch, book_room=600)                          # 600 MiB of booked room >= the page's 460
    with caplog.at_level(logging.INFO, logger=cf.__name__):
        rows = f.decide(1, first_rem=32)
    assert cf.PAGE_ROOM == {"short": 0, "lifted": 0} and "page-room" not in _lines(caplog)[-1]
    assert rows == 18                                                         # the plan-line budget of the allocator's 1493 MiB, as before


def test_no_booked_room_at_all_is_the_existing_rule_and_gives_the_same_width(monkeypatch, caplog):
    led, f = _ncl11_card(monkeypatch, book_room=-4)                           # "physical room -4 MiB" -> formhp-ceiling-a1-1112
    _replay_price(monkeypatch, 32)
    with caplog.at_level(logging.INFO, logger=cf.__name__):
        rows = f.decide(1, first_rem=32)
    assert rows == 32 and cf.PAGE_ROOM == {"short": 0, "lifted": 0}           # the same width a room of +2 MiB gets now: no edge at 0 any more
    assert "ceiling-measured" in _lines(caplog)[-1] and "page-room" not in _lines(caplog)[-1]


def test_a_64_row_page_meets_the_same_edge(monkeypatch):
    # Qwen's page (compressed QSA: 64). One page is never refused there, so a request of <= 64 rows never met the edge -- one of 65..1023 rows did
    led, f = _ncl11_card(monkeypatch, page=64, cap=16384)
    _replay_price(monkeypatch, 448)
    rows = f.decide(1, first_rem=448)
    assert cf.PAGE_ROOM == {"short": 1, "lifted": 1} and rows == 448           # 0.5 x 64 + 460 = 492 MiB a page: more than the book's 2 MiB
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_CEILING_MEASURED", "0")
    cf.PAGE_ROOM.update(short=0, lifted=0)
    led2, f2 = _ncl11_card(monkeypatch, page=64, cap=16384)
    assert f2.decide(1, first_rem=448) == 64 and cf.PAGE_ROOM["lifted"] == 0   # before: the never-refused page -- 6 more chunks, or a room


def test_the_rule_sits_behind_the_ledger_ceiling(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_LEDGER_CEILING", "0")        # no ledger ceiling: no book room to judge
    led, f = _ncl11_card(monkeypatch)
    f.decide(1, first_rem=32)
    assert cf.PAGE_ROOM == {"short": 0, "lifted": 0}


# ---- (b) the head's prefix match before the room is decided ---------------------------------------------------------------------------------------
class _Req:
    def __init__(self, toks):
        self.rid = "12e8eee4"
        self.origin_input_ids = toks
        self.output_ids = array("q")
        self.extra_key = None
        self.prefix_indices = torch.empty((0,), dtype=torch.int64)
        self.last_node = None
        self.last_host_node = None
        self.best_match_node = None
        self.host_hit_length = 0
        self.num_matched_prefix_tokens = 0
        self.mamba_branching_seqlen = None

    def _compute_max_prefix_len(self, n):
        return max(0, int(n) - 1)


@pytest.fixture(scope="module")
def tree_253k():
    from flliper.srt.mem_cache.base_prefix_cache import InsertParams
    from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey

    tree = RadixCache.create_simulated()
    ids = array("q", range(1, 252928 + 1))
    tree.insert(InsertParams(key=RadixKey(token_ids=ids, extra_key=None), value=torch.arange(252928, dtype=torch.int64)))
    return tree, ids


def _turn(ids, new=98):
    return _Req(ids + array("q", range(900000, 900000 + int(new))))


def test_repro_ncl11_023627_the_room_hook_counted_the_whole_prompt(tree_253k):
    tree, ids = tree_253k
    req = _turn(ids)
    assert len(req.origin_input_ids) == 253026
    assert cf.uncached_rows(req) == 253026          # "... for a 4096-row chunk (fits 192, remaining 253026)" -- no match was made yet


def test_the_head_is_matched_before_the_room_is_decided(tree_253k, caplog):
    tree, ids = tree_253k
    req = _turn(ids)
    sched = types.SimpleNamespace(chunked_req=None, waiting_queue=[req, _turn(ids, 7)], tree_cache=tree)
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        assert H.head_match_ahead(sched) is True
    assert cf.uncached_rows(req) == 98              # "REPREFILL ... matched=252928 ... computed=98"
    assert len(req.prefix_indices) == 252928 and req.last_node is not None and req.num_matched_prefix_tokens == 252928
    assert H.HEAD_MATCH["made"] == 1 and H.HEAD_MATCH["failed"] == 0
    said = [r.getMessage() for r in caplog.records if "FORMHP-HEAD-MATCH ON" in r.getMessage()]
    assert len(said) == 1 and "prompt=253026 device=252928" in said[0]
    # only the head, only once: the request behind it is not walked, and the head's standing match is read, not made again
    assert cf.uncached_rows(sched.waiting_queue[1]) == 252935 and sched.waiting_queue[1].last_node is None
    assert H.head_match_ahead(sched) is False and H.HEAD_MATCH["made"] == 1


def test_the_admissions_own_match_finds_the_same_prefix(tree_253k):
    # the hook's walk is the tree's own ``match_prefix`` -- the function the admission (``Req.init_next_round_input``) calls a moment later
    from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from flliper.srt.mem_cache.radix_cache import RadixKey

    tree, ids = tree_253k
    req = _turn(ids)
    H.head_match_ahead(types.SimpleNamespace(chunked_req=None, waiting_queue=[req], tree_cache=tree))
    adm = tree.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.origin_input_ids, extra_key=None)))
    assert len(adm.device_indices) == len(req.prefix_indices) == 252928


def test_nothing_is_matched_for_a_chunked_request_an_empty_queue_or_without_a_tree(tree_253k):
    tree, ids = tree_253k
    req = _turn(ids)
    assert H.head_match_ahead(types.SimpleNamespace(chunked_req=object(), waiting_queue=[req], tree_cache=tree)) is False
    assert H.head_match_ahead(types.SimpleNamespace(chunked_req=None, waiting_queue=[], tree_cache=tree)) is False
    assert H.head_match_ahead(types.SimpleNamespace(chunked_req=None, waiting_queue=[req], tree_cache=None)) is False
    assert H.head_match_ahead(types.SimpleNamespace(chunked_req=None, waiting_queue=[req], tree_cache=object())) is False
    assert req.last_node is None and H.HEAD_MATCH["made"] == 0 and H.HEAD_MATCH["failed"] == 0


def test_a_failing_match_is_named_once_and_the_whole_prompt_counts_as_before(tree_253k, caplog):
    class _Bad:
        def match_prefix(self, *a, **k):
            raise RuntimeError("tree busy")

        def swa_reprefill_tail_tokens(self):
            return 0

    tree, ids = tree_253k
    reqs = [_turn(ids), _turn(ids)]
    with caplog.at_level(logging.WARNING, logger=H.logger.name):
        for r in reqs:
            assert H.head_match_ahead(types.SimpleNamespace(chunked_req=None, waiting_queue=[r], tree_cache=_Bad())) is False
    assert H.HEAD_MATCH["failed"] == 2 and len([r for r in caplog.records if "FORMHP-HEAD-MATCH failed" in r.getMessage()]) == 1
    assert cf.uncached_rows(reqs[0]) == 253026


def test_the_hook_matches_before_any_forecast_reads_the_rest():
    import inspect

    src = inspect.getsource(H.chunk_fit_width)
    # the first one's match, a new one for whoever waited behind another's pass, who waits behind its twin in the coming one, and only then the forecast
    order = [src.index(call) for call in ("head_match_ahead(self)", "match_again(self)", "twins_behind(self)", "pass_shape_forecast(self")]
    assert order == sorted(order) and src.count("head_match_ahead(self)") == 1
    # the same pre-admission matcher the head vote and calc_priority use: no second implementation, no Mamba copy-on-write before the admission
    msrc = inspect.getsource(H.head_match_ahead)
    assert "match_prefix_for_req(tree, req, include_req=True)" in msrc and "cow_mamba" not in msrc and "init_next_round_input" not in msrc.split('"""')[2]


# ---- (c) the unmeasured small-chunk price of the boot model --------------------------------------------------------------------------------------
def _ring_dev(rows):
    """The full ring's bytes as the device lines print them: 204 MiB up to 2048 rows, 510 up to 3071, 816 above."""
    r = int(rows)
    return (204 if r <= 2048 else 510 if r <= 3071 else 816) * MIB


def _ring816(rows):
    return 816 * MIB


def test_repro_ncl11_023447_the_first_chunk_under_the_ladder_was_priced_on_the_qwen_floor():
    assert cf.small_floor_mib_per_row() == cf.SMALL_FLOOR_MIB_PER_ROW == 0.40
    assert cf.small_need_bytes(4096, None, ring=_ring816) // MIB == 3120      # "small=3120 MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 816"


def test_the_boot_models_floor_prices_the_first_chunk_at_its_measured_passes():
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    assert cf.small_floor_mib_per_row() == 0.30
    with_stream = cf.small_need_bytes(4081, None, ring=_ring816) // MIB
    assert with_stream == 2602 and 2596 <= with_stream < 2596 * 1.05          # "source=measured 2596 MiB at 4081 rows" (with the cold stream)
    no_stream = cf.small_need_bytes(4096, None, ring=lambda r: 0) // MIB
    assert no_stream == 1792 and 1486 <= no_stream <= 1468 + 402              # measured 1486 MiB; the pass post 1468 + the book's 402 MiB of air
    assert cf.small_need_bytes(1367, None, ring=lambda r: 0) // MIB == 768    # measured 578 MiB at 1367 rows
    # a measured tensor demand above the floor still decides; one below it does not lower the price under the floor
    assert cf.small_demand_mib_per_row(4096, 0.50) == 0.50 and cf.small_demand_mib_per_row(4096, 0.25) == 0.30
    assert cf.small_demand_mib_per_row(4096, 0.50, line=(10.0, 0.20, 4096)) == 0.30


@pytest.mark.parametrize("bad", [0, -0.2, None, "x", []])
def test_an_unusable_profile_value_is_the_constant(bad):
    fp.set_model_profile({"small_floor_mib_per_row": bad})
    assert cf.small_floor_mib_per_row() == 0.40
    fp.set_model_profile({"pool_seed_mib_per_row": 0.33})                     # a profile without the key
    assert cf.small_floor_mib_per_row() == 0.40


def test_the_mistral_boot_plan_profile_carries_the_floor():
    import inspect

    from flliper.srt import formhp_construct as fc

    assert fc.ML5_POOL_SMALL_FLOOR_MIB_PER_ROW == 0.30
    assert '"small_floor_mib_per_row": ML5_POOL_SMALL_FLOOR_MIB_PER_ROW' in inspect.getsource(fc._ml5_plan_profile)


# ---- (c) the ring is never priced beyond what the boot can stream ---------------------------------------------------------------------------------
LAYER_MIB = 3.1875      # one expert-layer of this model's format on the card (0.08716 GiB a slot of 28 layers)


def _stream_world(monkeypatch, cold_experts, lender):
    """A serving process's modules as ``stream_cap_bytes`` asks them (sys.modules only): the host runtime's cold stream with ``cold_experts`` rows in
    its CPU arenas, a K/V-elastic executor installed or not."""
    per = [cold_experts // 28 + (1 if i < cold_experts % 28 else 0) for i in range(28)]
    rt = types.SimpleNamespace(cold_stream=types.SimpleNamespace(arenas={i: [0] * n for i, n in enumerate(per)}))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_worker_forward", types.SimpleNamespace(get_formhp_host_runtime=lambda: rt))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: (object() if lender else None)))
    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: int(LAYER_MIB * MIB))
    monkeypatch.setattr(cf, "_ring_geometry_uncapped", _ring_dev)


@pytest.mark.parametrize("cold,lender,ring_4096", [(0, False, 0), (56, False, 178), (1976, False, 816), (0, True, 816), (28, True, 816)])
def test_the_ring_is_bounded_by_the_cold_experts_only_where_nobody_can_make_more(monkeypatch, cold, lender, ring_4096):
    _stream_world(monkeypatch, cold, lender)
    assert cf.ring_bytes_geometry(4096) // MIB == ring_4096
    assert cf.ring_bytes_geometry(1459) // MIB == min(204, ring_4096)
    assert (cf.stream_cap_bytes() is None) is bool(lender)


def test_a_process_without_the_serving_modules_prices_the_geometry_as_before(monkeypatch):
    monkeypatch.setattr(cf, "_ring_geometry_uncapped", _ring_dev)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", None)
    assert cf.stream_cap_bytes() is None and cf.ring_bytes_geometry(4096) == 816 * MIB
    # ... and a runtime whose cold stream cannot be read
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace(installed=lambda: None))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_worker_forward", types.SimpleNamespace(get_formhp_host_runtime=lambda: None))
    assert cf.stream_cap_bytes() is None and cf.ring_bytes_geometry(4096) == 816 * MIB
    assert cf.RING_CAP["capped"] == 0


# ---- the third sequence: the first hold of a boot without a ladder against the plan's pass post --------------------------------------------------
def _e17a_card(monkeypatch, cold_experts):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="e17A", mem=FakeMem(total_mib=32111))
    led.book("plan entries (experts, weights, K/V, graph pools, ...)", 32205 - 1468, "load")
    led.book(vl.PASS_POST_NAME, 1468, "serve")
    vl._CARD["ledger"] = led
    K4._card(monkeypatch, 3640, 819 - 114)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 256 * MIB))
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda rows: int((2516.0 + 0.217 * int(rows)) * MIB))     # "measured/plan need 3183 MiB" at 3071 rows
    gpl._LAST_PRIVATE_FREE.update(bytes=684 * MIB, excluded=0)
    _stream_world(monkeypatch, cold_experts, lender=False)
    return led, cf.ChunkFit(4096, 1)


def _overbooked(caplog):
    return [r.getMessage() for r in caplog.records if "OVERBOOKED" in r.getMessage()]


def test_repro_e17a_030004_the_first_hold_of_the_boot_overbooked_the_pass_post(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST", "0")     # the device before p8c (test_formhp_unmeasured_post_1219.py)
    led, f = _e17a_card(monkeypatch, 56)
    monkeypatch.setattr(cf, "stream_cap_bytes", lambda: None)          # the ring's geometry whatever can stream, and the Qwen floor: the device
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=58872)
    line = _lines(caplog)[-1]
    assert "FORMHP-CHUNK-FIT rows=3071 cap=4096 need=2301 MiB avail=3405 MiB" in line
    assert "physical room 1470 MiB" in line and "small=2301 MiB (demand 0.40 MiB/row x 1.25 + 256 + ring 510" in line and "fixed pass post=1468" in line
    assert width == 2944 and int(led.scopes[cf.CHUNK_HOLD_NAME]) == 2301      # CHUNK-EVEN: 58872 rows in 20 equal parts <= the fit; the hold is the fit's
    over = _overbooked(caplog)
    # the device: "booked 33039 MiB > NVML total 32607 MiB by 432 MiB" (its entries stood a fraction of a MiB higher than the 32205 the line prints)
    assert len(over) == 1 and "> NVML total 32607 MiB by 432 MiB" in over[0] and "'prefill chunk (FORMHP-CHUNK-FIT need)': 2301}" in over[0]


@pytest.mark.parametrize("cold,hold,booked", [(0, 1792, 32529), (56, 2200, 32937)])
def test_with_the_models_floor_and_the_bounded_ring_the_first_pass_runs_the_cap(monkeypatch, caplog, cold, hold, booked):
    # p8's PRICE alone: p8c then cuts this one unmeasured pass to the width the post pays and books it at the rows it carries
    # (test_formhp_unmeasured_post_1219.py: 3237 / 2149 rows, not one MiB above the plan)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_UNMEASURED_POST", "0")
    fp.set_model_profile({"small_floor_mib_per_row": 0.30})
    led, f = _e17a_card(monkeypatch, cold)
    with caplog.at_level(logging.INFO):
        width = f.decide(1, first_rem=58872)
    assert f"FORMHP-CHUNK-FIT rows=4096 cap=4096 need={hold} MiB" in _lines(caplog)[-1]
    assert width == 3925 and int(led.scopes[cf.CHUNK_HOLD_NAME]) == hold      # 15 equal parts; 0.375 x 4096 + 256 + with a cold expert the 4 x 32 places of 3.19 such a pass makes, two groups for what goes ahead (FORMHP-ROUTED-RING)
    assert int(led.booked_mib("serve")) == booked == 32205 + (hold - 1468)
    # the operation boot (no cold expert): inside the card; a boot with 56 cold experts holds 330 MiB above NVML until its pass post follows the price
    assert (len(_overbooked(caplog)) == 0) is (cold == 0)
    assert cf.RING_CAP["capped"] >= 1
