# SPDX-License-Identifier: Apache-2.0
"""formhp-peerbusy-1102: a peer card's round starts credit the ledger's busy_s. CPU only, plain pytest.

The ledger's boot records (card 1 and 2, 8 boots, serve up to 19276 s) all read ``busy_s = 0.0``: the peers' only ``watch`` call sits in the cardload
writer, seconds apart (> BUSY_GAP_S), so the rule "the remainder / OOM step lowers only after a boot with >= 120 s under load" could never fire on a
peer and their remainders only ratcheted up (576 -> 960). Pinned: round starts <= BUSY_GAP_S apart credit busy_s; an idle gap does not; the host
(its forward-end watches count) is not double counted; the real PeerGraphClock.before() calls it; FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY=0 = the old 0.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures (_store)
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _led(role="peer", clk=None):
    return vl.CardLedger(card=1, role=role, rank=1, nvml_total_mib=20480, booking=_booking(card=1, role=role, total=20480, reserve=0),
                         key="k", boot="t1", mem=FakeMem(total_mib=19900), clock=clk or Clock())


def test_repro_round_starts_100_ms_apart_credit_busy_and_an_idle_gap_does_not(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY", raising=False)
    clk = Clock()
    led = _led(clk=clk)
    for _ in range(300):  # 30 s of decode rounds
        clk.t += 0.1
        led.note_load()
    assert 29.0 <= led.busy_s <= 30.0  # RED on the old code: always 0.0 on a peer
    clk.t += 5.0  # an idle gap: not load
    led.note_load()
    assert led.busy_s <= 30.0
    assert led.boot_record()["busy_s"] == round(led.busy_s, 1)


def test_the_five_second_cardload_watch_alone_never_counted_it(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY", raising=False)
    clk = Clock()
    led = _led(clk=clk)
    led.watch_s = 0.0
    for _ in range(20):
        clk.t += 5.0
        led.watch("serve", force=True)
    assert led.busy_s == 0.0  # the old recording: samples 5 s apart


def test_the_module_hook_counts_peers_only_and_the_switch_off_is_the_old_zero(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY", raising=False)
    for role, expect in (("peer", True), ("host", False)):
        clk = Clock()
        led = _led(role=role, clk=clk)
        vl._CARD["ledger"] = led
        for _ in range(10):
            clk.t += 0.1
            vl.note_load()
        assert (led.busy_s > 0.5) is expect, role
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_PEER_BUSY", "0")
    clk = Clock()
    led = _led(clk=clk)
    for _ in range(10):
        clk.t += 0.1
        led.note_load()
    assert led.busy_s == 0.0
    vl._CARD["ledger"] = None


def test_the_peer_graph_clocks_round_start_calls_the_hook(monkeypatch):
    from flliper.srt import formhp_peer_graph as pg

    calls = []
    monkeypatch.setattr(vl, "note_load", lambda: calls.append(1))
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=1, per_line=2, emit=lambda line: None)
    clk.before()
    clk.before()
    assert len(calls) == 2
