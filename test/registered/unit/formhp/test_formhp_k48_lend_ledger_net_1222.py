# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): a decided pass's chunk hold and the lent levels the lend gives back for that very pass are booked ONCE.

d980a03d27 (the lend on 3966f2b9c4): "FORMHP-VRAMLEDGER OVERBOOKED card=0 role=host: booked 32689 MiB > NVML total 32607 MiB by 82 MiB (a
hold of 'prefill chunk (FORMHP-CHUNK-FIT need)' made it so; open scopes={... 'lend rows (FORMHP-LEND-ROWS)': 4908, 'prefill chunk (FORMHP-CHUNK-FIT
need)': 1399})" -- the chunk fit's decision booked its hold (formhp_chunk_fit, hold(CHUNK_HOLD_NAME)), and right before the extend batch the lend gave
back the levels that fund it (formhp_scheduler_hooks._lend_before_prefill reads that very hold: "GIVE-BACK launched: 615 lent experts ... (a prefill
waits, priced 2322 MiB; 29 of 55 levels stay)" -> done 144 ms later): the same bytes stood booked twice in between; with the give-back stuck (the
1142 record) the overbooking stood (+292-295 MiB) while kalt59 ran.
OOM is a fault of the distributor -- the book must never hold more than the
card.
"""

from __future__ import annotations

import logging
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from test_formhp_vramledger_1029 import FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

TOTAL = 32607
LEND = LR.LEDGER_NAME
CHUNK = "prefill chunk (FORMHP-CHUNK-FIT need)"


def _ledger(monkeypatch):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="d980a03d27",
                        mem=FakeMem(total_mib=TOTAL))
    led.book("plan entries (experts, weights, K/V, graph pools ...)", 26400.0, "load")
    monkeypatch.setattr(led, "_scope_avail_mib", lambda name: 99999.0)   # the distributor's decision is not under test here
    led.hold(LEND, 4908.0, lent=True)                                     # 55 lent levels
    return led


def _overbooked(caplog):
    return [r.getMessage() for r in caplog.records if "OVERBOOKED" in r.getMessage()]


def test_the_chunk_funded_by_the_lends_give_back_is_booked_once(monkeypatch, caplog):
    led = _ledger(monkeypatch)
    base = led.booked_mib("serve")
    with caplog.at_level(logging.WARNING):
        led.lend_net(2296.0, against=LEND)                              # 26 of 55 levels go back before this pass
        led.hold(CHUNK, 1399.0, lent=True)
    assert led.booked_mib("serve") == pytest.approx(base)               # the chunk stands on the lent bytes it takes back
    assert not _overbooked(caplog)


def test_mutant_without_the_net_the_book_holds_both_and_says_overbooked(monkeypatch, caplog):
    """MUTANT (the ledger before nemochonk-1222): the decision's hold on top of the lend's levels -- d980a03d27's "booked 32689 > 32607 by 82"."""
    led = _ledger(monkeypatch)
    base = led.booked_mib("serve")
    with caplog.at_level(logging.WARNING):
        led.hold(CHUNK, 1399.0, lent=True)
    assert led.booked_mib("serve") == pytest.approx(base + 1399.0) and base + 1399.0 > TOTAL
    assert _overbooked(caplog)


def test_the_net_is_capped_by_the_live_scopes_and_ends_with_the_hold(monkeypatch):
    led = _ledger(monkeypatch)
    base = led.booked_mib("serve")
    led.lend_net(9999.0, against=LEND)
    led.hold(CHUNK, 1399.0, lent=True)
    assert led.booked_mib("serve") == pytest.approx(base)               # never more than the chunk
    led.hold(LEND, 1000.0, lent=True)                                    # the give-back unmapped most of the levels
    assert led.booked_mib("serve") == pytest.approx(base - 4908.0 + 1000.0 + 1399.0 - 1000.0)
    led.hold(CHUNK, 0.0)                                                 # the pass ended: the net with it
    led.hold(CHUNK, 500.0, lent=True)
    assert led.booked_mib("serve") == pytest.approx(base - 4908.0 + 1000.0 + 500.0)


# ------------------------------------------------------------------------------------------------------------- the lend's side
MIB = 1 << 20
LEVEL = 2.0                                           # MiB a level: 2 layers x 1 MiB a row


class _Arena:
    def __init__(self, boot=10, h=40, layers=2):
        self.elastic, self.slots_boot, self.k_max, self.rows_on, self.plan_gen = True, boot, boot + h, boot, 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(layers)]

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.rows_on = int(k)
        return 0


class _Drv:
    def __init__(self, busy=False):
        self.job = types.SimpleNamespace(id=1) if busy else None
        self.state, self.IDLE, self.next_job, self.executor = ("busy" if busy else "idle"), "idle", 1, None
        self.control = types.SimpleNamespace(layout=types.SimpleNamespace(max_cells=1024))

    def bufswap_flip(self, mv):
        return False


@pytest.fixture
def lend(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    nets = []
    monkeypatch.setattr(vl, "lend_net", lambda mib, against="": nets.append((round(float(mib), 3), against)))
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(32) == 0 and z.level_bytes == LEVEL * MIB
    z.nets = nets
    yield z
    LR.reset_for_tests()


def _unmap_to(z, keep):
    z.keep_target, z.draining = int(keep), True
    assert z.give_back_finish("test") == 0 and z.lent_levels() == keep


def test_the_decision_nets_the_levels_its_pass_takes_back(lend):
    assert LR.ledger_net_for_pass(20.0) == pytest.approx(20.0)          # the post keeps (64 - 20) / 2 = 22 of 32 levels: 10 go back
    assert lend.nets[-1] == (20.0, LEND) and lend.net_need == 20.0
    assert LR.ledger_net_for_pass(0.0) == 0.0 and lend.nets[-1] == (0.0, "")   # nothing to give back: no net


def test_the_net_follows_the_give_back_and_ends_when_the_pass_launches(lend):
    LR.ledger_net_for_pass(20.0)
    _unmap_to(lend, 27)                                                 # a give-back beside the waiting prefill: 5 of the 10 levels are back
    assert lend.nets[-1] == (10.0, LEND)
    assert LR.before_prefill(_Drv(), wait_s=1.0, need_mib=20.0) == "back_done"
    assert lend.lent_levels() == 22 and lend.nets[-1] == (0.0, "") and lend.net_need is None


def test_the_net_ends_when_the_give_back_does_not_come_in_time(lend, caplog):
    LR.ledger_net_for_pass(20.0)
    lend.note_moves([(0, 100 + i, 1, 200 + i, 0, 10 + 30 + i) for i in range(2)])   # two lent experts above the cut: a switch is needed
    t0 = time.perf_counter()
    with caplog.at_level(logging.ERROR, logger=LR.logger.name):
        assert LR.before_prefill(_Drv(busy=True), wait_s=0.01, need_mib=20.0) == "busy"
    assert time.perf_counter() - t0 < 1.0 and lend.lent_levels() == 32
    assert lend.nets[-1] == (0.0, "") and lend.net_need is None
    assert "the extend batch runs with the lent levels mapped" in caplog.text


# ------------------------------------------------------------------------------------------------------------- the two sides together
def _armed(monkeypatch):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=TOTAL, booking=_booking(reserve=0), key="k", boot="d980a03d27",
                        mem=FakeMem(total_mib=TOTAL))
    led.book("plan entries (experts, weights, K/V, graph pools ...)", 30000.0, "load")
    monkeypatch.setattr(led, "_scope_avail_mib", lambda name: 99999.0)
    monkeypatch.setitem(vl._CARD, "ledger", led)
    return led


@pytest.fixture
def lend_booked(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    led = _armed(monkeypatch)
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(32) == 0 and led.scopes[LEND] == pytest.approx(64.0)
    yield z, led
    LR.reset_for_tests()


def _decide(led, need):
    LR.ledger_net_for_pass(need)                                        # what formhp_chunk_fit's decision does BEFORE its hold
    led.hold(CHUNK, need, lent=True)


def test_the_books_hold_the_lend_and_its_pass_once_and_both_when_the_give_back_failed(lend_booked):
    z, led = lend_booked
    base = led.booked_mib("serve")                                      # the entries + the 32 lent levels
    _decide(led, 20.0)
    assert led.booked_mib("serve") == pytest.approx(base)               # the chunk stands on the 10 levels that go back for it
    assert LR.before_prefill(_Drv(), wait_s=1.0, need_mib=20.0) == "back_done"
    assert led.booked_mib("serve") == pytest.approx(base - 20.0 + 20.0)  # 10 levels unmapped, the chunk booked: the same sum
    led.hold(CHUNK, 0.0)
    z.grow(32)
    z.note_moves([(0, 100 + i, 1, 200 + i, 0, 10 + 30 + i) for i in range(2)])
    _decide(led, 20.0)
    assert LR.before_prefill(_Drv(busy=True), wait_s=0.01, need_mib=20.0) == "busy"
    assert led.booked_mib("serve") == pytest.approx(base + 20.0)        # not given back: the pass runs beside the 32 levels -- the books say so


def test_mutant_a_net_that_outlives_the_launch_hides_the_chunk_beside_the_lent_levels(lend_booked, monkeypatch):
    """MUTANT (the net without its end at the launch): the give-back did not come, the pass runs beside all 32 levels, and the books still count
    its chunk as funded by them -- 20 MiB on the card that no book holds (an OOM the distributor would not see coming)."""
    z, led = lend_booked
    base = led.booked_mib("serve")
    monkeypatch.setattr(LR, "pass_net_off", lambda: None)
    z.note_moves([(0, 100 + i, 1, 200 + i, 0, 10 + 30 + i) for i in range(2)])
    _decide(led, 20.0)
    assert LR.before_prefill(_Drv(busy=True), wait_s=0.01, need_mib=20.0) == "busy"
    assert led.booked_mib("serve") == pytest.approx(base) and z.lent_levels() == 32


# ------------------------------------------------------------------------------------------------------------- the bound is a net: every expiry a defect
def test_every_way_the_extend_runs_beside_lent_levels_it_needed_back_is_a_named_defect(lend, caplog, monkeypatch):
    """Basalt's prompt begins only on the returned room (mistral5/session_state.cpp: tier->settle() before prompt_begin); the
    2 s bound stays as a net (never a standstill), but every expiry is a defect,
    counted (back_defects; census_delta.py, Soll 0)."""
    lend.note_moves([(0, 100 + i, 1, 200 + i, 0, 10 + 30 + i) for i in range(2)])   # two lent experts above the cut of a 20 MiB pass
    with caplog.at_level(logging.ERROR, logger=LR.logger.name):
        assert LR.before_prefill(_Drv(busy=True), wait_s=0.01, need_mib=20.0) == "busy"
        drv = _Drv()
        drv.job = types.SimpleNamespace(id=1)                          # the give-back's own switch launched, never acked
        lend.back_job = 1
        assert LR.before_prefill(drv, wait_s=0.01, need_mib=20.0) == "unacked"
        monkeypatch.setattr(LR, "_back_step", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("torn")))
        assert LR.before_prefill(_Drv(), wait_s=0.01, need_mib=20.0) is None
    said = [r.getMessage() for r in caplog.records if LR.DEFECT_MARK in r.getMessage()]
    assert len(said) == 3 and lend.stats["back_defects"] == 3
    assert "LEND-ROWS GIVE-BACK DEFECT not launched (the exchange stays busy) after" in said[0]
    assert "LEND-ROWS GIVE-BACK DEFECT not acked after" in said[1] and "(Basalt: prompt waits for settle)" in said[1]
    assert "raised RuntimeError: torn" in said[2] and "defects=3" in said[2]


def test_a_give_back_that_settles_in_time_is_no_defect(lend, caplog):
    with caplog.at_level(logging.ERROR, logger=LR.logger.name):
        assert LR.before_prefill(_Drv(), wait_s=1.0, need_mib=20.0) == "back_done"
    assert lend.stats["back_defects"] == 0 and LR.DEFECT_MARK not in caplog.text
