# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p6): the plan's FIXED post of a prefill pass pays the pass's lent uses. CPU only, plain pytest.

Device 19.12., Mistral Large 5 on the Form B host (karte/prefill/boot_prefill3_283d95c1cd_1219_233627.D.log): the chunk room is ON
in the plan ("chunk room ON (formhp-hostslots-1026): allocator cache 1.873 -> 1.020 GiB ... FORMHP-CHUNK-ROOM lends its lack from the host
expert slots") but nothing lends on this card (0 x a room scope), so the two lent uses of every pass stood on top of the entries:

  FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 33584 MiB > NVML total 32607 MiB by 977 MiB (a hold of 'prefill chunk
  (FORMHP-CHUNK-FIT need)' made it so; open scopes={'kept pass pool (FORMHP-PFPOOL)': 1144, 'prefill chunk (FORMHP-CHUNK-FIT need)': 230}

126 x in the boot, with 1859 MiB free on the card at the worst. Pinned: an entry named ``PASS_POST_NAME`` pays the lent uses first (booked,
the chunk's physical room, the parts of the ceiling note, the cache rest); what the uses take beyond it stays on top; without such an entry
every sum is the one before (Qwen's plan has none: its room lends).

The two over-bookings that stayed (14 of the 126 lines with the post at 1468 MiB and 407 MiB of air):

* "{'kept pass pool': 962, 'prefill chunk': 1204}": the decision was priced as a FRESH pool (rows=3479 beyond the lend's widest 3425,
  "hull=1204", no credit) while the kept pool stood booked whole -- the pass start drops that pool to fund the fresh one, or the pass runs
  narrower inside it ("pool_start_mib=962 pool_after_mib=964"). ``pass_net``: the booked sum counts the two once; the scopes are untouched.
* "{'kept pass pool': 454, 'prefill chunk': 2005}": the first passes of the boot were priced at the Qwen seed 0.9 MiB a row; this
  model's passes measure 0.2575-0.3229. ``formhp_pfpool.seed_pool_mib_per_row``: the boot model's own seed from its plan profile.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking, _store, roomy_card  # noqa: E402,F401 -- with the fixtures (_store autouse)
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
KEPT = PP.LEDGER_KEPT
CHUNK = PP.LEDGER_CHUNK
ROOM = "chunk room lent (held)"
TOTAL = 32607
#: the entries of the boot at serve (33584 booked - 1144 - 230)
ENTRIES_P5 = 32210
#: a plan of the same card that holds the pass: 30676 MiB of posts + the pass post
PLAN_REST, POST = 30676, 1470


@pytest.fixture(autouse=True)
def _quiet_env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_OVERBOOK", raising=False)
    pid = {"v": 0}

    def last_pass():
        pid["v"] += 1          # every hold of these tests is its own pass: each crossing is named
        return {"id": pid["v"]}

    monkeypatch.setattr(PP, "last_pass", last_pass)


def _led(entries: float, post: float = 0.0, reserve: int = 0):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=reserve), key="k", boot="p6",
                        mem=FakeMem(total_mib=32111))
    led.book("plan entries (weights, arena, K/V, graph pools, ...)", entries, "load")
    if post:
        led.book(vl.PASS_POST_NAME, post, "serve")
    return led


def _said(caplog):
    return [r.getMessage() for r in caplog.records if "OVERBOOKED" in r.getMessage()]


def _old_sum(led, phase="serve"):
    """``booked_mib`` as it was before the pass post: entries + unlent + lent uses - lent room."""
    lim = vl._PHASE_IDX[phase]
    b = sum(e.mib for e in led.entries.values() if vl._PHASE_IDX[e.phase] <= lim)
    unlent = sum(v for k, v in led.scopes.items() if k not in led.lent)
    room = sum(v for k, v in led.scopes.items() if k in led.lent and k.startswith(vl.ROOM_SCOPE_PREFIX))
    uses = sum(v for k, v in led.scopes.items() if k in led.lent and not k.startswith(vl.ROOM_SCOPE_PREFIX))
    return b + unlent + uses - room


def test_repro_prefill3_without_a_pass_post_the_lent_uses_stand_on_top(caplog):
    led = _led(ENTRIES_P5)
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 1144, lent=True)
        led.hold(CHUNK, 230, lent=True)
    assert led.booked_mib("serve") == 33584
    msgs = _said(caplog)
    assert msgs and "booked 33584 MiB > NVML total 32607 MiB by 977 MiB" in msgs[-1] and "prefill chunk" in msgs[-1]


def test_the_plans_pass_post_pays_the_lent_uses_first(caplog):
    led = _led(PLAN_REST, POST)
    idle = led.booked_mib("serve")
    assert idle == PLAN_REST + POST                    # a peak post: booked at its peak between two prefills
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 1144, lent=True)
        assert led.booked_mib("serve") == idle         # the kept pool sits in the post
        led.hold(CHUNK, 230, lent=True)
        assert led.booked_mib("serve") == idle         # 1374 of 1470
        led.hold(CHUNK, 282, lent=True)
        assert led.booked_mib("serve") == idle         # 1426 of 1470
        led.hold(CHUNK, 0)
        led.hold(KEPT, 0)
    assert led.booked_mib("serve") == idle and _said(caplog) == [] and int(getattr(led, "overbooked", 0)) == 0


def test_what_the_uses_take_beyond_the_post_is_booked_on_top_and_named(caplog):
    # the first series of the boot: "booked=34669 ... {'kept pass pool': 454, 'prefill chunk': 2005}" (the start price until the width is measured)
    led = _led(PLAN_REST, POST)
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 454, lent=True)
        led.hold(CHUNK, 2005, lent=True)
    assert led.booked_mib("serve") == PLAN_REST + POST + (454 + 2005 - POST) == 33135
    msgs = _said(caplog)
    assert len(msgs) == 1 and "booked 33135 MiB > NVML total 32607 MiB by 528 MiB" in msgs[0]
    # ... and a plan with that much air above its posts stays quiet through the same pass
    caplog.clear()
    roomy = _led(PLAN_REST - 989, POST)
    with caplog.at_level(logging.WARNING):
        roomy.hold(KEPT, 454, lent=True)
        roomy.hold(CHUNK, 2005, lent=True)
    assert roomy.booked_mib("serve") == TOTAL - 461 and _said(caplog) == []


def test_a_lent_room_beside_the_post_is_subtracted_as_before(roomy_card):
    led = _led(PLAN_REST, POST)
    led.hold(ROOM, 600, lent=True)
    led.hold(KEPT, 1144, lent=True)
    led.hold(CHUNK, 1204, lent=True)                    # uses 2348: 878 beyond the post
    led.hold("extra decode round", 100)                 # an unlent scope: on top, whatever the post
    assert led.booked_mib("serve") == PLAN_REST + POST + 100 + 878 - 600


def test_the_post_counts_only_from_its_phase_on():
    led = _led(PLAN_REST, POST)                         # booked at serve
    led.hold(KEPT, 1144, lent=True)
    assert led.booked_mib("capture") == PLAN_REST + 1144   # not in the entries of that phase: it pays nothing there
    assert led.booked_mib("serve") == PLAN_REST + POST
    assert led.booked_mib("serve", with_scopes=False) == PLAN_REST + POST   # what the remainder learns against: the entries, as before


def test_the_chunks_physical_room_holds_what_the_kept_pool_leaves_of_the_post():
    led = _led(PLAN_REST, POST)
    led.hold(KEPT, 1144, lent=True)
    led.hold(CHUNK, 230, lent=True)
    floor = led.booking.base_floor_mib                  # near-OOM 400 (no user reserve here)
    assert floor == vl.NEAR_OOM_MIB
    # NVML - floor - (entries - post) - kept pool: the asker is the pass itself
    assert led.hard_room_mib(CHUNK) == TOTAL - floor - PLAN_REST - 1144 == 387
    # any other asker finds the post booked (a peak post) and nothing on top while the uses fit it
    assert led.hard_room_mib("devcollect landing") == TOTAL - floor - (PLAN_REST + POST) == 61
    # a kept pool wider than the post: the excess is off the chunk's room
    led.hold(KEPT, 1700, lent=True)
    assert led.hard_room_mib(CHUNK) == TOTAL - floor - PLAN_REST - 1700
    assert led.hard_room_mib("devcollect landing") == TOTAL - floor - (PLAN_REST + POST) - (1700 + 230 - POST)


def test_the_user_reserve_stays_off_the_chunks_room():
    led = _led(PLAN_REST - 640, POST, reserve=640)
    led.hold(KEPT, 1144, lent=True)
    assert led.hard_room_mib(CHUNK) == TOTAL - (640 + vl.NEAR_OOM_MIB) - (PLAN_REST - 640) - 1144


def test_the_ceiling_note_names_the_post_only_when_the_plan_books_one():
    led = _led(PLAN_REST, POST)
    led.hold(KEPT, 1144, lent=True)
    parts = led.booked_parts(CHUNK, 3)
    assert parts["pass_post"] == POST and parts["uses"] == 1144 and parts["entries"] == PLAN_REST + POST
    assert " - fixed pass post=1470" in cf._ceiling_measured_note(100, 900, 2000, 400, parts)
    plain = _led(ENTRIES_P5)
    plain.hold(KEPT, 1144, lent=True)
    parts = plain.booked_parts(CHUNK, 3)
    assert "pass_post" not in parts
    assert "pass post" not in cf._ceiling_measured_note(100, 900, 2000, 400, parts)


def test_the_cache_rest_takes_off_only_the_part_of_the_post_no_use_occupies():
    # A pass of the series: general cache outside the pass pool 1333 MiB ('cache_start_mib'), decode allocator cache post 1044
    reserved, allocated = (26804 + 1333) * MIB, 26804 * MIB
    led = _led(PLAN_REST, POST)
    led.book("allocator cache", 1044, "serve")
    assert led.cache_rest_bytes(reserved, allocated, 0, 0) == 0                       # idle: the whole post may be this cache
    led.hold(KEPT, 1144, lent=True)
    led.hold(CHUNK, 230, lent=True)                                                    # 1374 of the post are a private pool / being allocated
    assert led.cache_rest_bytes(reserved, allocated, 0, 0) == (1333 - 1044 - 96) * MIB
    plain = _led(ENTRIES_P5)
    plain.book("allocator cache", 1044, "serve")
    plain.hold(KEPT, 1144, lent=True)
    assert plain.cache_rest_bytes(reserved, allocated, 0, 0) == (1333 - 1044) * MIB    # no post: as before


def test_the_cache_rest_reads_the_post_against_the_uses_counted_once():
    # Kept pool 962 + a fresh-priced need 1204, netted -> 1204 of the post are in use, 266 of it may be this cache
    reserved, allocated = (26804 + 1333) * MIB, 26804 * MIB
    led = _led(PLAN_REST, POST)
    led.book("allocator cache", 1044, "serve")
    led.hold(KEPT, 962, lent=True)
    led.pass_net(962, KEPT)
    led.hold(CHUNK, 1204, lent=True)
    assert led.cache_rest_bytes(reserved, allocated, 0, 0) == (1333 - 1044 - (POST - 1204)) * MIB
    led.pass_net(0)                                     # counted twice the post reads as wholly in use
    assert led.cache_rest_bytes(reserved, allocated, 0, 0) == (1333 - 1044) * MIB


def test_the_post_is_a_peak_post_and_no_prefill_scope():
    assert vl.PASS_POST_NAME in vl.CardLedger._PEAK_POSTS
    # an ENTRY of the plan, never a scope: the readers of an open prefill (capture sample, OOM classes) must not see it
    assert not vl.PASS_POST_NAME.startswith(vl.PREFILL_SCOPE_PREFIXES)
    # not in the runtime line: the pass asks the card with the plan line alone, the post is kept from lenders by the entries (lendable_mib)
    assert vl.PASS_POST_NAME not in vl.CardLedger._LINE_PEAK_POSTS["host"]
    led = _led(PLAN_REST, POST)
    assert led.lendable_mib() == TOTAL - led.floor_mib() - (PLAN_REST + POST)


@pytest.mark.parametrize("kept,chunk,room,extra", [(0, 0, 0, 0), (1144, 230, 0, 0), (454, 2005, 0, 0), (2506, 878, 539, 0),
                                                    (8118, 10288, 9231, 0), (1144, 230, 0, 300), (0, 1037, 0, 0), (0, 9467, 8746, 64)])
def test_without_the_entry_every_sum_is_the_one_before(kept, chunk, room, extra, roomy_card):
    led = _led(31310)
    for name, mib, lent in ((ROOM, room, True), (KEPT, kept, True), (CHUNK, chunk, True), ("extra decode round", extra, False)):
        if mib:
            led.hold(name, mib, lent=lent)
    for phase in ("capture", "serve"):
        assert led.booked_mib(phase) == _old_sum(led, phase)
    # the chunk's physical room: the old sum without the asker's own hold
    own = led.scopes.get(CHUNK, 0.0)
    assert led.hard_room_mib(CHUNK) == TOTAL - (_old_sum(led) - own) - led.booking.base_floor_mib
    assert "pass_post" not in led.booked_parts(CHUNK, 3)


# ---- a fresh-priced pass beside the kept pool is booked once ---------------------------------------------------------------------
def test_repro_234102_fresh_price_beside_the_kept_pool_was_booked_twice(caplog):
    led = _led(PLAN_REST, POST)
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 962, lent=True)
        led.hold(CHUNK, 1204, lent=True)                # no net told: the sum, 698 beyond the post
    assert led.booked_mib("serve") == PLAN_REST + POST + (962 + 1204 - POST)
    assert len(_said(caplog)) == 1 and "by 235 MiB" in _said(caplog)[0]      # (291 on the device: post 1468, 407 MiB of air)


def test_the_net_counts_kept_pool_and_fresh_need_once(caplog):
    led = _led(PLAN_REST, POST)
    idle = led.booked_mib("serve")
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 962, lent=True)
        led.pass_net(962, KEPT)                         # the decision: before its hold
        led.hold(CHUNK, 1204, lent=True)
        assert led.booked_mib("serve") == idle          # max(962, 1204) = 1204 of the post's 1470
        # the scopes are what they were: every reader of the open need sees the whole need
        assert led.scopes[CHUNK] == 1204 and led.scopes[KEPT] == 962
        # (a) the pass start drops the kept pool (WIDEN): the fresh pool grows inside the need
        led.hold(KEPT, 0, lent=True)
        led.pass_net(0)
        assert led.booked_mib("serve") == idle
        led.hold(CHUNK, 1204 - 1066, lent=True)         # the pass end (pass_scope's order): the grown pool's bytes leave the need ...
        led.hold(KEPT, 1066, lent=True)                 # ... and are the kept pool
        assert led.booked_mib("serve") == idle          # 1066 + 138: additive again, inside the post
        led.hold(CHUNK, 0)
    assert _said(caplog) == [] and int(getattr(led, "overbooked", 0)) == 0


def test_the_net_never_takes_off_more_than_either_scope_holds():
    led = _led(PLAN_REST)                               # no post: the sums by themselves
    led.hold(KEPT, 962, lent=True)
    led.pass_net(962, KEPT)
    led.hold(CHUNK, 1204, lent=True)
    assert led.booked_mib("serve") == PLAN_REST + 1204
    led.hold(CHUNK, 300, lent=True)                     # re-booked to the narrower pass that ran: max(962, 300)
    assert led.booked_mib("serve") == PLAN_REST + 962
    led.hold(KEPT, 100, lent=True)                      # the pool cut down: nothing it no longer holds is netted
    assert led.booked_mib("serve") == PLAN_REST + 300
    led.hold(KEPT, 0, lent=True)                        # ... and gone
    assert led.booked_mib("serve") == PLAN_REST + 300


def test_the_net_ends_with_the_hold_and_a_later_hold_is_additive_again():
    led = _led(PLAN_REST)
    led.hold(KEPT, 962, lent=True)
    led.pass_net(962, KEPT)
    led.hold(CHUNK, 1204, lent=True)
    led.hold(CHUNK, 0)                                  # the pass end / an unrun decision
    assert led._pass_net == (0.0, "")
    led.hold(CHUNK, 226, lent=True)                     # a pass inside the kept pool: priced net of the pool's credit
    assert led.booked_mib("serve") == PLAN_REST + 962 + 226


def test_the_net_leaves_the_chunks_physical_room_and_the_open_need_alone(monkeypatch):
    led = _led(PLAN_REST, POST)
    led.hold(KEPT, 962, lent=True)
    before_room = led.hard_room_mib(CHUNK)
    led.pass_net(962, KEPT)
    led.hold(CHUNK, 1204, lent=True)
    assert led.hard_room_mib(CHUNK) == before_room      # the asker's own hold is out, the kept pool is counted as before
    monkeypatch.setitem(vl._CARD, "ledger", led)
    assert vl.open_need_beyond_room_mib() == 1204       # the driver-room floor's reading
    assert led.booked_parts(CHUNK, 3)["uses"] == 962


def test_a_net_against_a_scope_that_is_not_a_lent_use_is_nothing(roomy_card):
    led = _led(PLAN_REST)
    led.hold("extra decode round", 500)                 # unlent
    led.pass_net(500, "extra decode round")
    led.hold(CHUNK, 800, lent=True)
    assert led.booked_mib("serve") == PLAN_REST + 500 + 800
    led.pass_net(700, "")                               # no scope named: no net
    assert led._pass_net == (0.0, "")


class _Pool:
    def __init__(self, mib):
        self.mib = mib


def test_the_pool_layer_names_the_net_only_for_a_fresh_priced_pass_beside_a_kept_pool(monkeypatch):
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "_pool_bytes", lambda p: int(p.mib) * MIB)
    monkeypatch.setitem(PP._LEND, "rows_max", 3425)
    monkeypatch.setitem(PP._DROP, "want", False)
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(962), "child-0": _Pool(64)})
    assert PP.ledger_fresh_net_bytes(3479, 1204 * MIB) == 962 * MIB     # wider than the lend's widest: the SHARED pool is what the WIDEN drops
    assert PP.ledger_fresh_net_bytes(4096, 600 * MIB) == 600 * MIB      # never more than the need
    assert PP.ledger_fresh_net_bytes(3425, 308 * MIB) == 0              # inside the kept pool: priced net of its credit, additive
    monkeypatch.setitem(PP._DROP, "want", True)                         # priced with the kept pool dropped (SHRINK-DROP)
    assert PP.ledger_fresh_net_bytes(2048, 700 * MIB) == 700 * MIB
    monkeypatch.setitem(PP._DROP, "want", False)
    monkeypatch.setattr(PP, "_KEPT", {})
    assert PP.ledger_fresh_net_bytes(3479, 1204 * MIB) == 0             # nothing kept
    monkeypatch.setattr(PP, "_KEPT", {"child-0": _Pool(64)})
    assert PP.ledger_fresh_net_bytes(3479, 1204 * MIB) == 0             # no SHARED pool kept (the pool layer off keeps none)
    # p6b: a credit the price already gave for the kept pool is not netted again -- need + credit is the gross pool
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(414)})
    monkeypatch.setitem(PP._LEND, "rows_max", 1367)
    assert PP.ledger_fresh_net_bytes(4096, 1731 * MIB) == 414 * MIB                     # the window: credit 0
    assert PP.ledger_fresh_net_bytes(4096, 1731 * MIB, 300 * MIB) == 114 * MIB          # 300 of the 414 are off the price already
    assert PP.ledger_fresh_net_bytes(4096, 1731 * MIB, 414 * MIB) == 0
    assert PP.ledger_fresh_net_bytes(4096, 1731 * MIB, 9999 * MIB) == 0
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(2000)})
    assert PP.ledger_fresh_net_bytes(4096, 1000 * MIB, 500 * MIB) == 1000 * MIB         # gross 1500 inside the kept 2000: the whole need


def test_the_pool_layers_door_books_the_net_against_the_kept_scope(monkeypatch):
    led = _led(PLAN_REST)
    monkeypatch.setitem(vl._CARD, "ledger", led)
    led.hold(KEPT, 962, lent=True)
    PP._ledger_net(962 * MIB)
    assert led._pass_net == (962.0, KEPT)
    PP._ledger_net(0)
    assert led._pass_net == (0.0, "")


def test_the_decision_tells_the_net_before_its_hold_and_the_widen_ends_it():
    import inspect

    src = inspect.getsource(cf.ChunkFit)
    a = src.index("_pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(rows), int(eff), _cr_net))")
    b = src.index("_fvl.hold(CHUNK_HOLD_NAME, hold_b / MIB, lent=True)")   # p8c: the hold of the rows the pass carries (eff unless a pass post is booked)
    assert a < b                                        # else the hold's OVERBOOKED note still reads the sum
    a2 = src.index("_pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(hold_rows), int(hold_b), int(ctx.credit(int(hold_rows)))))")
    assert a < a2 < b                                   # ... and its net is the net of THOSE rows, told before the hold too
    assert "self._booked_as = (_ctx, int(rows), int(eff), int(_hold_rows), int(_hold_b))" in inspect.getsource(cf.ChunkFit.decide)      # (one place books: the decision, and a pass like the last one)
    # p6b: the LAYERPF window's hold the same way, with the credit its price already took
    a = src.index("_pp_net._ledger_net(_pp_net.ledger_fresh_net_bytes(int(pl.window_rows), _wb, int(_window_credit(int(pl.window_rows)))))")
    b = src.index("_fvl.hold(CHUNK_HOLD_NAME, _wb / MIB, lent=True)")
    c = src.index("_wb = int(window_bytes(int(pl.window_rows), int(pl.ranges)))")
    assert c < a < b                                    # priced once for the net and the hold, the net told before the hold
    w = inspect.getsource(PP.pass_scope) if hasattr(PP, "pass_scope") else ""
    src_pp = inspect.getsource(PP)
    k = src_pp.index("_ledger_kept(kept_bytes())")
    assert src_pp[k:k + 200].count("_ledger_net(0)") == 1 and w is not None


def test_a_narrower_pass_that_runs_inside_the_kept_pool_is_rebooked_additive(monkeypatch):
    # Decided 3479 rows (fresh, 1204 MiB), CHUNK-EVEN ran 3425 = the lend's widest -> the price of the rows that run is net of the pool's credit
    led = _led(PLAN_REST, POST)
    monkeypatch.setitem(vl._CARD, "ledger", led)
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "_pool_bytes", lambda p: int(p.mib) * MIB)
    monkeypatch.setitem(PP._LEND, "rows_max", 3425)
    monkeypatch.setitem(PP._DROP, "want", False)
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(962)})
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, *a, **k: 308 * MIB)
    f = cf.ChunkFit(4096, 64)
    f._pend = 3479
    led.hold(KEPT, 962, lent=True)
    PP._ledger_net(PP.ledger_fresh_net_bytes(3479, 1204 * MIB))
    led.hold(CHUNK, 1204, lent=True)
    assert led.booked_mib("serve") == PLAN_REST + POST            # once: 1204 of the post
    f._rebook_hold_to_ran(3425)
    assert led.scopes[CHUNK] == 308 and led._pass_net == (0.0, "")
    assert led.booked_mib("serve") == PLAN_REST + POST            # 962 + 308 = 1270 of the post: both counted, nothing netted away
    lean = _led(PLAN_REST)                                        # the same without a post: the sum shows it
    monkeypatch.setitem(vl._CARD, "ledger", lean)
    lean.hold(KEPT, 962, lent=True)
    PP._ledger_net(PP.ledger_fresh_net_bytes(3479, 1204 * MIB))
    lean.hold(CHUNK, 1204, lent=True)
    assert lean.booked_mib("serve") == PLAN_REST + 1204
    f._rebook_hold_to_ran(3425)
    assert lean.booked_mib("serve") == PLAN_REST + 962 + 308


# ---- p6b: the FIRST widening of a boot is a LAYERPF window -- device 20.12. ----------------------------------------------------------
#: (q1 + p6): the entries of that boot at serve, the pass post among them
ENTRIES_0100, POST_0100 = 32211, 1468


def _led_0100():
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="posten", mem=FakeMem(total_mib=32111))
    led.book("plan entries (weights, arena, K/V, graph pools, ...)", ENTRIES_0100 - POST_0100, "load")
    led.book(vl.PASS_POST_NAME, POST_0100, "serve")
    return led


def test_repro_010046_the_first_window_of_the_boot_was_booked_beside_the_pool_it_replaces(caplog):
    # "PFPOOL PASS id=1 rows=1367 ... pool_after_mib=414" -> the window's hold 1731 with the net cleared (p6): both counted
    led = _led_0100()
    with caplog.at_level(logging.WARNING):
        led.hold(KEPT, 414, lent=True)
        led.pass_net(0.0)
        led.hold(CHUNK, 1731, lent=True)
    assert led.booked_mib("serve") == ENTRIES_0100 + (414 + 1731 - POST_0100) == 32888
    msgs = _said(caplog)
    assert len(msgs) == 1 and "booked 32888 MiB > NVML total 32607 MiB by 281 MiB" in msgs[0]      # the device's line, to the MiB
    assert "'kept pass pool (FORMHP-PFPOOL)': 414, 'prefill chunk (FORMHP-CHUNK-FIT need)': 1731" in msgs[0]


@pytest.fixture
def boot_0100(monkeypatch):
    """The decision through the REAL window planner (``ChunkFit.virtual_window``): one sequential pass measured (1367 rows, 578 MiB),
    its pool kept (414 MiB, the lend's widest 1367 rows), 57505 rows of the prompt left, the chunk fit at 1438 rows (the peer binds), avail 2949 MiB,
    cap 4096, sub-chunk 2048 x depth 2, the boot's stream-all threshold 1728, tensor demand 0.25 MiB/row. The window's measured floor stands in as
    the device printed it ("LAYERPF measured pred=1732 MiB": the sample at the window's width; the real floor reads the pool layer, off on a CPU)."""
    import types

    import flliper.srt.formhp_worker_forward as wf
    from flliper.srt import formhp_layerpf as LP
    from flliper.srt import formhp_pf_overlap as pfo

    LP.reset_for_tests()
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=types.SimpleNamespace(prefill_sub_chunk_rows=2048, buffer_depth=2)),
                               cold_stream=types.SimpleNamespace(stream_all_min=1728), split_refusal=lambda T: None)
    monkeypatch.setattr(wf, "get_formhp_host_runtime", lambda: rt)
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [object()] * 4, raising=False)
    monkeypatch.setattr(pfo, "prepare_children", lambda k: None)
    monkeypatch.setattr(cf.ChunkFit, "_need_fn", lambda self, hull: (lambda r: int(578 * MIB * int(r) / 1367)))
    monkeypatch.setattr(cf, "window_measured_floor_bytes",
                        lambda t, k, sub, depth, sample, fresh=False: int(sample[1] * int(t) / sample[0]) if sample else 0)
    monkeypatch.setattr(PP, "_pool_bytes", lambda p: int(p.mib) * MIB)
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(414)})
    monkeypatch.setitem(PP._LEND, "rows_max", 1367)
    monkeypatch.setitem(PP._DROP, "want", False)
    f = cf.ChunkFit(4096, 64)
    f.sample, f.sample_ref, f._avail, f._last, f.rt, f.demand_mib_per_row = (1367, 578 * MIB), None, 2949 * MIB, (1438, 0, 1), rt, 0.25
    led = _led_0100()
    monkeypatch.setitem(vl._CARD, "ledger", led)
    led.hold(KEPT, 414, lent=True)                      # pass 1's end: the grown pool is kept
    yield f, led
    LP.reset_for_tests()


def test_the_boot_of_010046_replayed_through_the_window_planner_books_the_pass_once(boot_0100, caplog):
    from flliper.srt import formhp_layerpf as LP

    f, led = boot_0100
    with caplog.at_level(logging.WARNING):
        w = f.virtual_window(1438, 57505, False)
    assert w == 4096 and LP.forced_k_for(w) == 2                          # "window_rows=4096 ranges=2 range_rows=2048"
    assert round(led.scopes[CHUNK]) == 1732 and led.scopes[KEPT] == 414   # the scopes as the device printed them (1731 / 414)
    assert led._pass_net == (414.0, KEPT)                                 # the window starts a fresh pool: the kept one is dropped at its start
    assert round(led.booked_mib("serve")) == ENTRIES_0100 + (1732 - POST_0100) == 32475      # the window alone, 264 MiB beyond the post
    assert _said(caplog) == [] and int(getattr(led, "overbooked", 0)) == 0                   # the device (p6): booked 32888, OVERBOOKED by 281
    # the WIDEN at the pass start drops the pool and ends the net; the window's need stands alone -- the same sum
    led.hold(KEPT, 0, lent=True)
    PP._ledger_net(0)
    assert round(led.booked_mib("serve")) == 32475
    # the pass end ("fresh-pool window measured: 4096 rows, K=2, card side 950 MiB"): the grown pool leaves the need and is kept; then the hold goes
    led.hold(CHUNK, 1732 - 950, lent=True)
    led.hold(KEPT, 950, lent=True)
    assert round(led.booked_mib("serve")) == 32475
    led.hold(CHUNK, 0)
    assert led.booked_mib("serve") == ENTRIES_0100                        # 950 of the post in use


def test_a_window_inside_the_kept_pool_is_additive_as_before(boot_0100, monkeypatch):
    # the second window of that boot ("plan use=1 ... window_rows=4096 ... peak_mib=655", the pool now 950 MiB wide at 4096 rows): no fresh pool
    f, led = boot_0100
    monkeypatch.setattr(PP, "_KEPT", {"pass": _Pool(950)})
    monkeypatch.setitem(PP._LEND, "rows_max", 4096)
    led.hold(KEPT, 950, lent=True)
    w = f.virtual_window(1444, 53409, False)
    assert w == 4096 and led._pass_net == (0.0, "")
    assert led.booked_mib("serve") == ENTRIES_0100 + max(0.0, 950 + led.scopes[CHUNK] - POST_0100)


# ---- the boot model's own seed -------------------------------------------------------------------------------------------------
def test_the_seed_a_row_is_the_profiles_when_the_boot_model_names_one(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(PP, "_RATIO", type(PP._RATIO)(), raising=False)
    fp.set_model_profile(None)
    try:
        assert PP.seed_pool_mib_per_row() == PP.SEED_POOL_MIB_PER_ROW == 0.9 and PP.mib_per_row() == 0.9
        fp.set_model_profile({"side_by_need": True, "pass_mib_at_4096": 1468.0})        # a profile without the key: the seed as before
        assert PP.seed_pool_mib_per_row() == 0.9
        fp.set_model_profile({"pool_seed_mib_per_row": 0.33})
        assert PP.seed_pool_mib_per_row() == 0.33 and PP.mib_per_row() == 0.33
        # the first pass of the boot (peer-bound 1459 rows): 481 MiB instead of 1313
        assert int(0.33 * 1459) == 481 and int(0.9 * 1459) == 1313
        for bad in (0, -1, "x", None):
            fp.set_model_profile({"pool_seed_mib_per_row": bad})
            assert PP.seed_pool_mib_per_row() == 0.9
    finally:
        fp.set_model_profile(None)


def test_the_fresh_width_floor_follows_the_seed(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setattr(PP, "fresh_corrob_on", lambda: True)
    monkeypatch.setattr(PP, "_FRESH", type(PP._FRESH)(), raising=False)
    monkeypatch.setattr(PP, "_FRESH_ROWS", type(PP._FRESH_ROWS)(), raising=False)
    try:
        fp.set_model_profile(None)
        assert PP.fresh_floor_mib(4096) == pytest.approx(0.9 * 4096)
        fp.set_model_profile({"pool_seed_mib_per_row": 0.33})
        assert PP.fresh_floor_mib(4096) == pytest.approx(0.33 * 4096)     # 1352 MiB: inside the pass post of 1468
        assert PP.fresh_floor_mib(4096) < 1468
    finally:
        fp.set_model_profile(None)


def test_the_mistral_boot_plan_profile_carries_the_measured_seed():
    from flliper.srt import formhp_construct as fc

    assert 0.3229 < fc.ML5_POOL_SEED_MIB_PER_ROW <= 0.35                  # just above the largest measured pass of the boot
    src = __import__("inspect").getsource(fc._ml5_plan_profile)
    assert '"pool_seed_mib_per_row": ML5_POOL_SEED_MIB_PER_ROW' in src
