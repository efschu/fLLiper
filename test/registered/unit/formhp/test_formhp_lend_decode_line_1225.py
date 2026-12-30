# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: in a decode with nothing waiting the 5090's lend fills down to the runtime line, a pass keeps the plan line (422B: 1 885 MiB stood free through every decode)."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest

from flliper.srt import formhp_lend_rows as LR

MIB = 1 << 20
LEVEL = 285


class _Arena:
    def __init__(self, h=60):
        self.elastic, self.slots_boot, self.k_max, self.rows_on, self.plan_gen = True, 44, 44 + h, 44, 0
        self.layer_va = {0: h}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=0, geom=types.SimpleNamespace(row_bytes=LEVEL * MIB))]

    def rows_of(self, l, k):
        return int(k)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.rows_on = int(k)
        return 0


@pytest.fixture
def card(monkeypatch):
    w = types.SimpleNamespace(total=5903.0, line=400.0, run=0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_GROW_ASYNC", "0")
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    monkeypatch.setenv(LR.REST_ENV, "0")                                           # as the 422B starts (formhp_model_switches): with it on, what stays free is measured (test_formhp_lend_rest_1224)
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 1188.0)
    monkeypatch.setattr(LR, "_running_pass_mib", lambda: w.run)
    monkeypatch.setattr(LR, "decode_line_mib", lambda: w.line)
    monkeypatch.setattr(LR, "held", lambda now=None: False)
    w.z = LR.LendRows(_Arena(), pass_post_mib=2574.0)
    w.free = lambda: w.total - w.z.lent_levels() * LEVEL
    monkeypatch.setattr(LR, "driver_free_mib", w.free)
    monkeypatch.setattr(LR, "now_bound_on", lambda: True)
    w.z.measure_room(w.total)
    monkeypatch.setattr(w.z, "measure_room", lambda free_mib=None: w.z.pass_post_mib)
    monkeypatch.setitem(LR._INSTALLED, "lend", w.z)
    return w


def _ticks(n=6):
    for _ in range(n):
        LR.tick(types.SimpleNamespace(), prefill_waits=False)


def test_a_decode_fills_down_to_the_runtime_line_and_stays_there(card):
    _ticks()
    n = card.z.lent_levels()
    assert 400 + LR.STAGING_MIB <= card.free() < 400 + LR.STAGING_MIB + LEVEL      # MUTANT (the plan line in a decode): over 1 024 stay free
    _ticks()
    assert card.z.lent_levels() == n                                               # no swinging


def test_the_users_reserve_is_kept_free(card):
    card.line = 400.0 + 2048.0
    _ticks()
    assert card.free() >= 400 + 2048


def test_a_pass_keeps_the_plan_line(card):
    _ticks()
    keep = card.z.keep_levels(1920.0)
    assert card.total - keep * LEVEL - 1920.0 >= LR.PLAN_LINE_MIB


def test_beside_a_running_pass_no_level_grows_into_the_line(card):
    card.run = 1500.0
    _ticks()
    assert card.free() - card.run >= LR.PLAN_LINE_MIB - LEVEL


def test_a_level_that_stays_lent_does_not_freeze_the_room_at_the_posts_size(card, monkeypatch):
    """The post was never measured again. MUTANT (the post as the bound): 1 900 MiB and more stay free."""
    card.z.pass_post_mib = 2574.0
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)
    card.z.grow(3)
    _ticks()
    assert 400 + LR.STAGING_MIB <= card.free() < 400 + LR.STAGING_MIB + LEVEL


def test_a_run_fills_the_room_without_the_schedulers_tick(card, monkeypatch):
    """MUTANT (no call in the RUN, or the finished pass's hold as a brake): the levels of the RUN's start stay."""
    card.z.grow(3)
    card.run = 773.0                                                                # the hold of the pass that ended before the RUN
    for _ in range(4 * LR.RUN_LOOK_ROUNDS):
        LR.grow_in_run()
    assert 400 + LR.STAGING_MIB <= card.free() < 400 + LR.STAGING_MIB + 2 * LEVEL
    n = card.z.lent_levels()
    card.total -= 1000.0                                                            # room taken by another: a RUN never gives back, the scheduler's tick does
    for _ in range(2 * LR.RUN_LOOK_ROUNDS):
        assert LR.grow_in_run() is False
    assert card.z.lent_levels() == n


def test_a_run_leaves_a_give_back_and_the_hold_file_alone(card, monkeypatch):
    card.z.draining = True
    assert not any(LR.grow_in_run() for _ in range(2 * LR.RUN_LOOK_ROUNDS))
    card.z.draining = False
    monkeypatch.setattr(LR, "held", lambda now=None: True)
    assert not any(LR.grow_in_run() for _ in range(2 * LR.RUN_LOOK_ROUNDS))


def test_a_hold_left_in_the_books_does_not_brake_a_decode(card):
    """MUTANT (the hold believed): one level more at most, 2 200 MiB stay free."""
    card.z.grow(4)
    card.run = 853.0
    _ticks()
    stuck = card.free()
    for _ in range(6):
        LR.tick(types.SimpleNamespace(), prefill_waits=False, decoded=True)
    assert stuck > 1024 and 400 + LR.STAGING_MIB <= card.free() < 400 + LR.STAGING_MIB + 2 * LEVEL


def test_the_scheduler_says_whether_its_last_batch_was_a_decode(monkeypatch):
    from flliper.srt import formhp_scheduler_hooks as SH

    got = []
    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_lend_rows", types.SimpleNamespace(installed=lambda: 1, tick=lambda drv, **kw: got.append((kw["prefill_waits"], kw["decoded"]))))
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: object())
    monkeypatch.setattr(SH, "match_again_on", lambda: False)
    monkeypatch.setattr(SH, "_lend_pass_ask", lambda s: (100.0, 64))
    from flliper.srt.model_executor.forward_batch_info import ForwardMode as F

    sched = lambda m: types.SimpleNamespace(last_batch=None if m is None else types.SimpleNamespace(forward_mode=m))   # noqa: E731
    for m in (F.DECODE, F.TARGET_VERIFY, F.EXTEND, F.IDLE, None):
        SH._lend_tick(False, sched(m))
    SH._lend_tick(True, sched(F.DECODE))
    SH._lend_tick(False, None)
    assert got == [(False, True), (False, True), (False, False), (False, False), (False, False), (True, False), (False, False)]


@pytest.mark.parametrize("cache,reserve,want", [(1004.0, 0, 272.0), (0.0, 0, 1580.0), (700.0, 0, 880.0), (3000.0, 2048, 2320.0)])
def test_the_allocators_cache_is_kept_free_only_while_torch_does_not_hold_it(monkeypatch, cache, reserve, want):
    """The line stood at 1 836 MiB + 256 with the cache in torch's hands. The user's reserve stays on top."""
    from flliper.srt import formhp_vram_ledger as VL

    book = VL.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=reserve, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="",
                          side_mib={"swap staging room": 256, "sampling verify": 136, "copy-ahead slots": 760})
    monkeypatch.setitem(VL._CARD, "ledger", types.SimpleNamespace(booking=book, line_peak_posts_mib=lambda: 1044.0))
    monkeypatch.setattr(LR, "torch_cache_mib", lambda: cache)
    assert LR.decode_line_mib() == want
    monkeypatch.setitem(VL._CARD, "ledger", None)
    assert LR.decode_line_mib() == LR.PLAN_LINE_MIB
