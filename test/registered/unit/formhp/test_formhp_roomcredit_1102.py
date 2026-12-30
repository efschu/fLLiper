# SPDX-License-Identifier: Apache-2.0
"""formhp-roomcredit-1102: the KV's credit from an OWED chunk room counts only bytes that can be mapped. CPU only, plain pytest.

230v (TP0 OOM at the stage grow 196608 -> 262144): ``_owed_room_to_kv`` booked 1632 MiB of the 2326 MiB owed room to the KV;
the room's bytes had been used by the prefill passes and sat in the kept pass pool (1636 MiB free inside it), driver free was 1315 MiB
-> the map of +1632 MiB (+ the 400 MiB line) failed. Pinned:

  * the 230v numbers: owed 2326, kept free 1636, take 1632, pass active (release refused) -> credit 690 = 2326 - 1636, never 1632;
  * the same with the pool released (between passes) and the driver getting 1636 MiB back -> credit 1632 (measured, not assumed);
  * the release returns less than the pool says (live blocks) -> the credit follows the measured driver gain;
  * no kept pool = the old booking; FLLIPER_FORMHP_ROOM_CREDIT_PHYS=0 = the old booking;
  * through ``grow(..., why="stage")``: the cut credit leaves the rest in the room (still owed), the stage demotes for it.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_roomstand_1028 as RS  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20
OWED, KEPT_FREE, TAKE, FREE0 = 2326 * MIB, 1636 * MIB, 1632 * MIB, 1315 * MIB  # the 230v numbers


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_CREDIT_PHYS", raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


class _Card:
    """The driver: ``free`` rises by ``back`` at empty_cache (what the released pool's segments are worth)."""

    def __init__(self, free, back):
        self.free, self.back, self.empties = free, back, 0

    def install(self, monkeypatch):
        cuda = types.SimpleNamespace(mem_get_info=lambda: (self.free, 32 << 30), empty_cache=self._empty)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))

    def _empty(self):
        self.empties += 1
        self.free += self.back


def _pool(monkeypatch, kept, can_release, released=None):
    """formhp_pfpool as the pass loop leaves it: ``kept`` free bytes in the kept pool; release() returns the pool's reserved bytes
    unless a pass is active."""
    calls = []
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: int(kept) if not calls else 0)

    def _release(why="give-back"):
        if not can_release:
            return 0
        calls.append(why)
        return int(kept if released is None else released)

    monkeypatch.setattr(PP, "release", _release)
    return calls


def _ex():
    return RS._world().ex


def test_repro_230v_pass_active_the_pool_bytes_are_no_credit(monkeypatch):
    """RED on the old code (it booked the whole 1632 MiB): no release possible -> only the owed room OUTSIDE the pool counts."""
    _pool(monkeypatch, KEPT_FREE, can_release=False)
    _Card(FREE0, 0).install(monkeypatch)
    ex = _ex()
    assert ex._room_credit_phys(TAKE, OWED, 262144) == OWED - KEPT_FREE == 690 * MIB
    assert ex.counters["room_credit_cut_mib"] == (1632 - 690)


def test_230v_between_passes_the_pool_is_released_and_the_credit_is_measured(monkeypatch):
    calls = _pool(monkeypatch, KEPT_FREE, can_release=True)
    card = _Card(FREE0, KEPT_FREE)
    card.install(monkeypatch)
    ex = _ex()
    assert ex._room_credit_phys(TAKE, OWED, 262144) == TAKE
    assert calls == ["room-credit"] and card.empties == 1 and card.free == FREE0 + KEPT_FREE  # 2951 MiB: the map fits
    assert ex.counters.get("room_credit_cut_mib", 0) == 0


def test_a_release_that_returns_less_than_the_pool_says_credits_the_measured_gain(monkeypatch):
    """The pool's segments hold live blocks: the driver gets 600 MiB, not 1636 -> credit = outside 690 + 600."""
    _pool(monkeypatch, KEPT_FREE, can_release=True)
    _Card(FREE0, 600 * MIB).install(monkeypatch)
    assert _ex()._room_credit_phys(TAKE, OWED, 262144) == (690 + 600) * MIB


def test_a_take_inside_the_room_outside_the_pool_is_not_cut(monkeypatch):
    calls = _pool(monkeypatch, KEPT_FREE, can_release=True)
    _Card(FREE0, KEPT_FREE).install(monkeypatch)
    assert _ex()._room_credit_phys(500 * MIB, OWED, 262144) == 500 * MIB and calls == []  # 690 MiB lie outside the pool


def test_no_kept_pool_or_the_switch_off_is_the_old_booking(monkeypatch):
    _pool(monkeypatch, 0, can_release=False)
    assert _ex()._room_credit_phys(TAKE, OWED, 262144) == TAKE
    _pool(monkeypatch, KEPT_FREE, can_release=False)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_CREDIT_PHYS", "0")
    assert _ex()._room_credit_phys(TAKE, OWED, 262144) == TAKE


def test_an_unreadable_card_after_the_release_gives_no_pool_credit(monkeypatch):
    _pool(monkeypatch, KEPT_FREE, can_release=True)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace()))  # no mem_get_info
    assert _ex()._room_credit_phys(TAKE, OWED, 262144) == OWED - KEPT_FREE


def test_stage_grow_with_a_cut_credit_keeps_the_rest_owed_and_demotes_for_it(monkeypatch):
    """Through grow(..., why='stage') on the roomstand fake card (bytes in hundreds): owed 300, the stage needs 200, 250 of the owed
    room sit in the kept pool (release refused) -> credit 50, the room stays owed with 250, the stage demotes an expert."""
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ALIAS", "0")   # with it on (the default) the owed cells are mapped memory and pay the stage at once (test_formhp_roomalias_cycle_1111); here the pool's arithmetic
    _pool(monkeypatch, 250, can_release=False)
    w = RS._world()
    ex = w.ex
    ex.set_transient(300)
    assert ex.k == 4
    ex.room_owed = True
    ch = ex.grow(3000, why="stage")
    assert ex.transient == 250 and ex.room_owed is True  # 50 of the owed 300 went to the KV
    assert ch.demoted > 0
    assert ex.counters["room_to_kv_mib"] == 0 and ex.counters["room_credit_cut_mib"] == 0  # (bytes here: sub-MiB counters)
    # Notaus: the old booking (the existing roomstand test's numbers)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_CREDIT_PHYS", "0")
    w2 = RS._world()
    w2.ex.set_transient(300)
    w2.ex.room_owed = True
    ch2 = w2.ex.grow(3000, why="stage")
    assert ch2.demoted == 0 and w2.ex.transient == 100
