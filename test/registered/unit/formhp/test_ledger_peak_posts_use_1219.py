"""nemochonk-1219 (q4): the VRAM ledger's INVENTORY line names, at the window's minimum, every peak post with what is booked and
what is in use -- the general cache and the graph pools from the pool census, the fixed pass post from the ledger's lent scopes,
the swap staging from the stager. An instrument: no booking and no decision reads it."""

from __future__ import annotations

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking, _store  # noqa: E402,F401 -- with the fixture (_store autouse)
from flliper.srt import formhp_pool_census as pc  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

MIB = 1 << 20
TOTAL = 32607


def _led(role="host"):
    led = vl.CardLedger(card=0 if role == "host" else 1, role=role, rank=0, nvml_total_mib=TOTAL, booking=_booking(), key="k", boot="q4",
                        mem=FakeMem(total_mib=32111))
    led.book("experts", 11781, "load")
    led.book("allocator cache", 1044, "serve")
    led.book("prefill graph pool", 462, "capture")
    led.book("runtime: decode capture pool (selacc / commit graphs)", 192, "serve")
    led.book("runtime: draft verify graph", 256, "capture")
    led.book("runtime: post-capture runtime", 281, "capture")
    led.book("swap staging room", 256, "serve")
    led.book("sampling verify", 136, "serve")
    led.book(vl.PASS_POST_NAME, 1468, "serve")
    return led


@pytest.fixture
def census(monkeypatch):
    rows = [{"label": "general", "reserved": 3000 * MIB, "whole": 496 * MIB, "split": 110 * MIB, "max_free_block": 0},
            {"label": "graph", "kind": "tag", "reserved": 23598 * MIB, "whole": 490 * MIB, "split": 0, "max_free_block": 0},   # the weights' pool
            {"label": "graph", "kind": "graph", "reserved": 200 * MIB, "whole": 100 * MIB, "split": 0, "max_free_block": 0},
            {"label": "graph", "kind": "graph", "reserved": 122 * MIB, "whole": 60 * MIB, "split": 0, "max_free_block": 0}]
    monkeypatch.setattr(pc, "kind_of", lambda r: r["kind"])
    monkeypatch.setitem(pc.STATE, "last", {"rows": rows, "totals": pc.totals(rows), "t": 0.0})
    monkeypatch.setattr(sc, "staging_pending", lambda: ("", 0.0))
    return rows


def test_every_peak_post_with_its_booking_and_its_use(census):
    led = _led()
    led.hold("kept pass pool (FORMHP-PFPOOL)", 1168, lent=True)
    got = {n: (b, u) for n, b, u in led.peak_posts_use()}
    assert got["allocator cache"] == (1044.0, 1096.0)                                 # general free 606 + the weights' pool's free 490: above the post, shown as it is
    assert got["graph pools (prefill graph pool + decode capture pool (selacc / commit graphs) + draft verify graph)"] == (910.0, 322.0)
    assert got[vl.PASS_POST_NAME] == (1468.0, 1168.0)                                 # the pass's uses, out of the ledger's own scopes
    assert got["swap staging room"] == (256.0, 0.0)                                   # the stager is idle
    assert got["sampling verify"] == (136.0, None) and got["runtime: post-capture runtime"] == (281.0, None)
    txt = led.peak_posts_text()
    assert txt.startswith("peak posts: allocator cache 1044 use 1096, graph pools (")
    assert "prefill pass (fixed: no lender) 1468 use 1168, swap staging room 256 use 0" in txt
    assert " | unread: sampling verify 136, runtime: post-capture runtime 281" in txt
    assert txt.endswith(" | unused (read) 1144 MiB")                                  # 0 + 588 + 300 + 256 (device 20.12.: 1309 booked and unused)


def test_a_busy_stager_a_room_scope_and_a_use_above_the_booking(census, monkeypatch):
    led = _led()
    monkeypatch.setattr(sc, "staging_pending", lambda: ("job", 1.0))
    led.hold(vl.ROOM_SCOPE_PREFIX + " (held)", 500, lent=True)                        # a lent ROOM is no use of the pass post
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 1731, lent=True)
    got = {n: (b, u) for n, b, u in led.peak_posts_use()}
    assert got["swap staging room"] == (256.0, 256.0)
    assert got[vl.PASS_POST_NAME] == (1468.0, 1731.0)                                 # the real use is shown, also above the post
    assert led.peak_posts_text().endswith(" | unused (read) 588 MiB")                 # 0 + 588 + 0 + 0: never negative


def test_no_census_no_post_and_a_peer(monkeypatch):
    monkeypatch.setitem(pc.STATE, "last", None)
    monkeypatch.setattr(sc, "staging_pending", lambda: ("", 0.0))
    led = _led()
    got = {n: (b, u) for n, b, u in led.peak_posts_use()}
    assert got["allocator cache"] == (1044.0, None)                                   # unread without a census sample, not 0
    assert "unread: allocator cache 1044, graph pools (" in led.peak_posts_text()
    assert _led("peer").peak_posts_use() == [] and _led("peer").peak_posts_text() == ""
    bare = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(), key="k", boot="q4", mem=FakeMem(total_mib=32111))
    assert bare.peak_posts_text() == ""


def test_the_readers_never_raise(census, monkeypatch):
    led = _led()

    def boom():
        raise RuntimeError("stager gone")

    monkeypatch.setattr(sc, "staging_pending", boom)
    assert dict((n, u) for n, _b, u in led.peak_posts_use())["swap staging room"] is None
    monkeypatch.setattr(pc, "private_by_kind", lambda rows: (_ for _ in ()).throw(RuntimeError("census")))
    got = {n: u for n, _b, u in led.peak_posts_use()}
    assert got["allocator cache"] is None                                             # a broken census: unread, the line still comes


def test_the_inventory_line_carries_it_at_the_minimum(census, caplog):
    led = _led()
    led.hold("kept pass pool (FORMHP-PFPOOL)", 1168, lent=True)
    s = vl.Sample(t=100.0, free=1705 * MIB, total=32111 * MIB, allocated=26952 * MIB, reserved=29470 * MIB, peak_reserved=29470 * MIB)
    led.INVENTORY_PERIOD_S = 0.0
    with caplog.at_level(logging.INFO):
        led._inventory("prefill", s, 30902.0, 32211.0, 1705.0, 1305.0, 100.0)
        led._inventory("prefill", s, 30800.0, 32211.0, 1807.0, 1407.0, 101.0)
    lines = [r.getMessage() for r in caplog.records if " INVENTORY " in r.getMessage()]
    assert lines and "free_min=1705" in lines[-1]
    assert "| peak posts: allocator cache 1044 use 1096, graph pools (" in lines[-1]
    assert "unused (read) 1144 MiB" in lines[-1]


def test_the_booked_pass_post_is_readable_for_the_width_of_an_unmeasured_pass(monkeypatch):
    """(q7) ``pass_post_booked_mib``: the armed ledger's fixed pass post -- what an unmeasured pass may hold (line prefill caps its width by
    it). The BOOKED entry, not the plan's size function: it does not shrink with a narrower pass; no ledger / no such post -> 0."""
    monkeypatch.setitem(vl._CARD, "ledger", None)
    assert vl.pass_post_booked_mib() == 0.0                                    # no armed ledger on this process
    led = _led()
    monkeypatch.setitem(vl._CARD, "ledger", led)
    assert vl.pass_post_booked_mib() == 1468.0
    assert int((vl.pass_post_booked_mib() - 256) / (1.25 * 0.30)) == 3232      # the width the post pays at the unmeasured floor price
    led.hold("kept pass pool (FORMHP-PFPOOL)", 1144, lent=True)               # an open use does not shrink the post either
    assert vl.pass_post_booked_mib() == 1468.0
    led2 = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(), key="k", boot="q7", mem=FakeMem(total_mib=32111))
    led2.book("experts", 11781, "load")                                        # the Qwen rule: the plan books no pass post
    monkeypatch.setitem(vl._CARD, "ledger", led2)
    assert vl.pass_post_booked_mib() == 0.0
