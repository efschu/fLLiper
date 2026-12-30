# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): the SWITCH FLLIPER_FORMHP_LEND_REGROW_DECODE_S -- set, a lend grows again only after that many seconds of decode without a
prefill (d980a03d27: every extend batch gave 4-5 lent levels back -- GIVE-BACK of 108-131 experts -- and the decode grew them again
~1 s later). Its default was 5 s for one commit (687d43e825); since plan point 7 it is OFF and the height decides
(test_formhp_k48_lend_height_1222)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import logging
import time
import types

import pytest

from flliper.srt import formhp_lend_rows as LR

HOST, P1 = 0, 1
WAIT_S = 5.0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LR.REGROW_DECODE_ENV, str(WAIT_S))
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")                      # the switch alone, no height
    LR.reset_for_tests()
    yield
    LR.reset_for_tests()


MIB = 1 << 20


class _Arena:
    """2 layers, boot rows 10, headroom 40; a level = 2 MiB (one 1 MiB row of each layer) -- test_formhp_k48_lend_partial_1221's arena."""

    def __init__(self, boot=10, h=40, layers=2):
        self.elastic = True
        self.slots_boot = boot
        self.k_max = boot + h
        self.rows_on = boot
        self.plan_gen = 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in range(layers)]
        self.calls = []

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.calls.append(int(k))
        self.rows_on = int(k)
        return 0


class _Drv:
    def __init__(self):
        self.job, self.state, self.IDLE, self.next_job, self.executor = None, "idle", "idle", 7, None
        self.flips = []

    def bufswap_flip(self, mv):
        self.flips.append(list(mv))
        self.job = types.SimpleNamespace(id=self.next_job)
        return True


@pytest.fixture
def lend(monkeypatch, tmp_path):
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(32) == 0 and z.lent_levels() == 32
    z.note_moves([(0, 100 + i, P1, 200 + i, HOST, 10 + i) for i in range(32)])
    return z


def _give_back_for_a_prefill(z, drv):
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_start"
    z.note_moves([(l, e, HOST, r if r >= 0 else z.lent_row.get(l, {}).get(e, -1), tr, row) for l, e, _h, r, tr, row in drv.flips[-1]])
    drv.job = None
    assert LR.tick(drv, prefill_waits=True, need_mib=40.0) == "back_done" and z.lent_levels() == 12


def test_the_lend_grows_again_only_after_the_decode_ran_long_enough_without_a_prefill(lend, caplog):
    drv = _Drv()
    _give_back_for_a_prefill(lend, drv)
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        for _ in range(5):                                            # the decode right after the prefill: no regrow, named once
            assert LR.tick(drv, prefill_waits=False) is None
    assert lend.lent_levels() == 12 and lend.stats["grow_deferred"] == 5
    said = [r.getMessage() for r in caplog.records if "GROW deferred" in r.getMessage()]
    assert len(said) == 1 and "20 level(s) wait" in said[0] and LR.REGROW_DECODE_ENV in said[0]
    lend.prefill_t -= WAIT_S + 0.5                # the decode has run 5.5 s without a prefill
    with caplog.at_level(logging.INFO, logger=LR.logger.name):
        assert LR.tick(drv, prefill_waits=False) == "grow" and lend.lent_levels() == 32
    assert any("GROW 12 -> 32" in r.getMessage() and "without a prefill" in r.getMessage() for r in caplog.records)


def test_a_waiting_prefill_starts_the_wait_again(lend):
    drv = _Drv()
    _give_back_for_a_prefill(lend, drv)
    lend.prefill_t -= 10.0
    assert LR.tick(drv, prefill_waits=True, need_mib=20.0) is None    # beside a waiting prefill: no step growth any more, the clock restarts
    assert lend.lent_levels() == 12 and time.monotonic() - lend.prefill_t < 1.0
    LR.before_prefill(drv, need_mib=40.0)                             # an extend batch launches: the clock restarts too
    assert time.monotonic() - lend.prefill_t < 1.0


def test_the_first_lend_after_the_boot_does_not_wait(monkeypatch, tmp_path):
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.prefill_t == 0.0 and LR.tick(_Drv(), prefill_waits=False) == "grow" and z.lent_levels() == 32


def test_the_default_is_off_the_decode_regrows_right_after_the_give_back(lend, monkeypatch):
    """The switch unset (its default since plan point 7) and no height: an extend batch's levels come back at the next decode tick."""
    monkeypatch.delenv(LR.REGROW_DECODE_ENV)
    assert LR.regrow_decode_s() == 0.0
    drv = _Drv()
    _give_back_for_a_prefill(lend, drv)
    assert LR.tick(drv, prefill_waits=False) == "grow" and lend.lent_levels() == 32
