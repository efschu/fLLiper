# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k26): a prefill chunk's lent need beyond the fixed pass post is paid by the host's "allocator cache" post FIRST -- booked once.

Device 20.12. (the 1-Mio. boot e4e2e99101): 11 x "FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 32743 MiB > NVML total
32607 MiB by 136 MiB (a hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so; open scopes={'kept pass pool (FORMHP-PFPOOL)': 416,
'prefill chunk (FORMHP-CHUNK-FIT need)': 2066}" -- the decision of the same second read "avail=3091 MiB (free 2712 + cache 1520 -
graph-private 622) ... book parts entries=32205 ... lent uses=416 - fixed pass post=1529". CHUNK-FIT prices the chunk against free + the
allocator cache, so the chunk's first bytes are the cached blocks the serve post "allocator cache" (the measured decode cache) books: the
book counted them twice. Here: the boot's book in numbers; the chunk's excess over the pass post fills what the plan leaves of the card, then
nets against the cache post, the book says the card is full and not over it, no OVERBOOKED line; what the cache post cannot cover stays booked on
top; the peak posts' free part follows.
Mutant: the old sum (pass post only) books 32743 MiB and says OVERBOOKED."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOTAL = 32607
KEPT = "kept pass pool (FORMHP-PFPOOL)"
CHUNK = "prefill chunk (FORMHP-CHUNK-FIT need)"
CACHE_POST = 1044.0                      # "allocator cache 1044" -- the serve post of the f49db0973c / e4e2e99101 boots
PASS_POST = 1529.0                       # "fixed pass post=1529" (q10)


def _ledger(monkeypatch, cache_post=CACHE_POST):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="e4e2e99101",
                        mem=FakeMem(total_mib=TOTAL))
    other = 32205.0 - PASS_POST - cache_post                     # "book parts entries=32205" at serve
    led.book("plan entries (experts, weights, K/V, graph pools ...)", other, "load")
    led.book(vl.PASS_POST_NAME, PASS_POST, "serve")
    if cache_post:
        led.book("allocator cache", cache_post, "serve")
    monkeypatch.setattr(led, "_scope_avail_mib", lambda name: 99999.0)   # the distributor's decision is not under test here
    return led


def _the_decision(led, chunk=2066.0):
    led.hold(KEPT, 416.0, lent=True)                               # the kept pass pool of the lend
    led.pass_net(415.0, against=KEPT)                              # p6: the fresh-priced pass re-uses it -- booked once
    led.hold(CHUNK, chunk, lent=True)


def test_the_chunk_beyond_the_pass_post_sits_in_the_cache_post(monkeypatch, caplog):
    led = _ledger(monkeypatch)
    assert led.booked_mib("serve") == pytest.approx(32205.0)
    with caplog.at_level(logging.WARNING, logger=vl.logger.name):
        _the_decision(led)
    # uses 2066 + 416 - 415 = 2067 -> 538 beyond the pass post -> 402 the plan leaves of the card, the last 136 inside the 1044 of the cache post
    assert led.booked_mib("serve") == pytest.approx(TOTAL)
    assert not [r for r in caplog.records if "OVERBOOKED" in r.getMessage()]
    assert getattr(led, "overbooked", 0) == 0


def test_what_the_cache_post_cannot_hold_stays_booked_on_top(monkeypatch):
    led = _ledger(monkeypatch)
    _the_decision(led, chunk=4066.0)                               # 2538 beyond the pass post, 1044 of it in the cache post
    assert led.booked_mib("serve") == pytest.approx(32205.0 + 2538.0 - CACHE_POST)
    led2 = _ledger(monkeypatch, cache_post=0.0)                    # a boot without the post: the p6 sum, unchanged
    _the_decision(led2)
    assert led2.booked_mib("serve") == pytest.approx(32205.0 + 538.0)


def test_the_measured_side_keeps_the_cache_post_whole(monkeypatch):
    """k26b: the cache-rest reader (which posts may be the MEASURED general cache) does not take the line cover -- the lent uses live in
    private pools, the "allocator cache" post may still be exactly this cache while a pass runs (test_formhp_passpost_1219)."""
    led = _ledger(monkeypatch)
    with led._lock:
        idle = led._peak_posts_free_locked()
    assert idle == pytest.approx(PASS_POST + CACHE_POST)
    _the_decision(led)
    with led._lock:
        busy = led._peak_posts_free_locked()
    assert busy == pytest.approx(CACHE_POST)                       # the pass post taken by the uses (2067 > 1529), the cache post whole


def test_a_peer_reads_its_own_line_post(monkeypatch):
    led = vl.CardLedger(card=1, role="peer", rank=1, nvml_total_mib=20480, booking=_booking(card=1, role="peer", total=20480, reserve=0),
                        key="k", boot="e4e2e99101", mem=FakeMem(total_mib=20480))
    led.book("plan entries", 18000.0, "load")
    led.book("allocator cache", 500.0, "serve")                    # not the peer's line post: no cover
    monkeypatch.setattr(led, "_scope_avail_mib", lambda name: 99999.0)
    led.hold(CHUNK, 300.0, lent=True)
    assert led.booked_mib("serve") == pytest.approx(18000.0 + 500.0 + 300.0)


def test_mutant_the_pass_post_alone_books_the_boot_over_the_card(monkeypatch, caplog):
    """The sum before k26 (no line cover): 32743 MiB, 136 over the card -- the boot's line, reproduced."""
    led = _ledger(monkeypatch)
    monkeypatch.setattr(vl.CardLedger, "_line_cover_locked", lambda self, lim=None: 0.0)
    with caplog.at_level(logging.WARNING, logger=vl.logger.name):
        _the_decision(led)
    assert led.booked_mib("serve") == pytest.approx(32743.0)
    msgs = [r.getMessage() for r in caplog.records if "OVERBOOKED" in r.getMessage()]
    assert msgs and "booked 32743 MiB > NVML total 32607 MiB by 136 MiB" in msgs[0]
