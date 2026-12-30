# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 Stufe 2+4, first slice (CPU only): the ring's CPU park asks the placer's NVML-measured P of the 5090 first (18:43).
Pinned: the gate's answers (no Result / unreadable P / room for a row / no room), the counters and the line, the switches, the wiring at the ring's CPU-park site
(real ``_ring_moves`` on the nocpu_1108 world), and that nothing else of the ring changes.
"""
from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_nocpu_1108 as NC  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_placer as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ST = (PL.Stage("5090", 0, 0), PL.Stage("p0", 1, 1), PL.Stage("cpu", 3, None))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER_EXEC", raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _result(g=(9, 7), p0=1234.0, p1=None, epoch=3):
    n = 4
    z = np.zeros((1, n), np.int64)
    return PL.Result(snap_epoch=epoch, mode="decode", stages=ST, soll=z, ist=z, d_layer=np.zeros(0, np.int64), d_expert=np.zeros(0, np.int64), d_from=np.zeros(0, np.int64),
                     d_to=np.zeros(0, np.int64), d_value=np.zeros(0), reasons={}, soll_count=[0, 0, 0], ist_count=[0, 0, 0], k_sum=[0, 0], r_sum=[0, 0], out_share=0.0,
                     heat_total=0.0, p_mib={0: p0, 1: p1}, g=({0: g} if g is not None else {}))


def test_no_result_allows_the_park_and_counts_unknown():
    assert PL.cpu_park_allowed(None, 0, 0) is True
    assert PL.PARK["asked"] == 1 and PL.PARK["unknown"] == 1 and PL.PARK["refused_p"] == 0


def test_a_card_with_room_for_another_row_refuses_the_park_and_names_it(caplog):
    import logging

    caplog.set_level(logging.INFO)
    PL.PLACER.last = _result(g=(9, 7), p0=1234.0)
    PL.PLACER.epoch = 5
    assert PL.cpu_park_allowed(None, 0, 12) is False
    assert PL.PARK["refused_p"] == 1 and PL.PARK["allowed"] == 0
    assert "FORMHP-PLATZ-PARK CPU park of the 5090 expert (layer 12) REFUSED" in caplog.text and "P0=1234 G=9/7" in caplog.text and "Result 2 events old" in caplog.text


def test_no_room_beyond_what_is_mapped_allows_the_park():
    PL.PLACER.last = _result(g=(7, 7), p0=40.0)
    assert PL.cpu_park_allowed(None, 0, 0) is True and PL.PARK["allowed"] == 1


def test_an_unreadable_p_or_a_missing_g_never_refuses():
    PL.PLACER.last = _result(g=(9, 7), p0=None)
    assert PL.cpu_park_allowed(None, 0, 0) is True
    PL.PLACER.last = _result(g=None, p0=500.0)
    assert PL.cpu_park_allowed(None, 0, 0) is True
    assert PL.PARK["refused_p"] == 0 and PL.PARK["failed"] == 0 and PL.PARK["allowed"] == 2   # allowed BY RULE, not by an exception


def test_the_switches_make_the_gate_a_no_op(monkeypatch):
    PL.PLACER.last = _result()
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER_EXEC", "0")
    assert PL.cpu_park_allowed(None, 0, 0) is True and PL.PARK["asked"] == 0
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER_EXEC")
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER", "0")
    assert PL.cpu_park_allowed(None, 0, 0) is True and PL.PARK["asked"] == 0
    assert PL.park_text() .startswith(" platz_park=asked:0")


def test_a_failing_result_never_raises_into_the_ring():
    PL.PLACER.last = object()                    # no attributes: the gate must not raise
    assert PL.cpu_park_allowed(None, 0, 0) is True and PL.PARK["failed"] == 1


def test_a_partner_card_with_p_but_no_growth_path_is_counted_not_refused():
    PL.PLACER.last = _result(g=(7, 7), p0=40.0, p1=900.0)
    assert PL.cpu_park_allowed(None, 0, 0) is True
    assert PL.PARK["partner_p_no_row"] == 1
    PL.PLACER.last = _result(g=(7, 7), p0=40.0, p1=PL.PARTNER_ROOM_NOTE_MIB - 1.0)
    PL.PARK.clear()
    PL.cpu_park_allowed(None, 0, 0)
    assert PL.PARK["partner_p_no_row"] == 0                 # the named threshold: a counting line, no decision


def test_the_summary_carries_the_park_book():
    PL.PLACER.last = _result()
    PL.cpu_park_allowed(None, 0, 0)
    t = PL.summary_text()
    assert " platz_park=asked:1,refused_p:1,allowed:0,unknown:0" in t and "expired:0,not_host:0" in t


# ---- the real ring site ------------------------------------------------------------------------------------------------------
def _short_ring_world():
    """the 5090 short of ring spares (have 0 against seed 2), no partner home free: the ring parks its coldest experts on CPU rows"""
    have = {TIER_HOST: [0, 0], NC.TH3080: [2, 2], NC.T4: [2, 2], NC.T5: [2, 2]}
    d = NC._ring_world(have, cpu_experts=())
    d._cpu_row_for = lambda l, e, taken: (900 + e, False)
    return d


@pytest.fixture
def _ring(monkeypatch):
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    sc._RING_PARK_SAID.clear()
    monkeypatch.setattr(sc, "_ring_host_defer", lambda: False)
    yield


def test_the_ring_parks_on_the_cpu_when_no_card_has_room_and_not_when_the_5090_can_map_a_row(_ring):
    d = _short_ring_world()
    PL.PLACER.last = _result(g=(7, 7), p0=10.0)
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda s: True, lambda s: True, lambda s: True)
    assert [m for m in mv if m[4] == TIER_CPU], mv                                  # no room: the park happens as before
    n_cpu = len([m for m in mv if m[4] == TIER_CPU])
    d2 = _short_ring_world()
    PL.reset_for_tests()
    PL.PLACER.last = _result(g=(9, 7), p0=900.0)                                    # P pays 2 more rows than are mapped
    mv2 = sc.CascadeSwapDriver._ring_moves(d2, lambda s: True, lambda s: True, lambda s: True)
    assert [m for m in mv2 if m[4] == TIER_CPU] == [] and PL.PARK["refused_p"] >= 1
    assert n_cpu >= 1


def test_the_gate_sits_before_the_cpu_row_is_taken_and_only_there():
    src = inspect.getsource(sc.CascadeSwapDriver._ring_moves)
    assert src.count("_placer.cpu_park_allowed(") == 1
    assert src.index("_placer.cpu_park_allowed(") < src.index("self._cpu_row_for(l, e, taken)")
    # the 5090's own home-coming defer and the GPU-home first rules are untouched
    assert "_ring_host_defer()" in src and src.index("_ring_host_defer()") < src.index("_placer.cpu_park_allowed(")


def test_the_exec_switch_is_a_registered_envbool_default_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_PLACER_EXEC.get()) is True


# ---- review 2 (ZP3B3 4917e2943e): BLOCKER F + the open-ended refusal ---------------------------------------------------------------
def test_a_partner_cards_park_is_never_refused_by_the_5090s_room():
    """BLOCKER F: the 5090's room says nothing about a 3080 / V100's free homes; refusing their ring park gave no_spare and a stalled heat exchange."""
    PL.PLACER.last = _result(g=(9, 7), p0=1234.0)          # the 5090 HAS room
    for tier in (1, 2, 4, 5):
        assert PL.cpu_park_allowed(None, tier, 3) is True
    assert PL.PARK["not_host"] == 4 and PL.PARK["refused_p"] == 0
    assert PL.cpu_park_allowed(None, 0, 3) is False        # only the 5090's own park waits


def test_the_refusal_is_bounded_like_the_rings_own_host_defer_and_the_window_resets_when_the_room_is_gone(monkeypatch):
    PL.PLACER.last = _result(g=(9, 7), p0=1234.0)
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=100.0) is False
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=102.9) is False
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=103.1) is True          # past the bound: the park is allowed as before
    assert PL.PARK["expired"] == 1 and PL.PARK["refused_p"] == 2
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=200.0) is True          # the window stays expired while the room stands (no new open-ended wait)
    PL.PLACER.last = _result(g=(7, 7), p0=10.0)                              # the room is gone (a row came, or none is left)
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=201.0) is True and PL._HOST_WAIT["since"] is None
    PL.PLACER.last = _result(g=(9, 7), p0=1234.0)
    assert PL.cpu_park_allowed(None, 0, 1, 3.0, now=300.0) is False          # a new window


def test_a_refusal_requests_the_surplus_event_so_that_a_row_really_comes(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE

    ex = types.SimpleNamespace(_surplus_due=None)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    PL.PLACER.last = _result(g=(9, 7), p0=1234.0)
    assert PL.cpu_park_allowed(None, 0, 1) is False and ex._surplus_due == "ring-park"
    ex._surplus_due = None
    PL.PLACER.last = _result(g=(7, 7), p0=1.0)
    PL.cpu_park_allowed(None, 0, 1)
    assert ex._surplus_due is None                                           # no refusal, no request


def test_the_site_asks_only_for_the_5090_and_passes_the_rings_own_bound():
    src = inspect.getsource(sc.CascadeSwapDriver._ring_moves)
    assert "tier == TIER_HOST and not _placer.cpu_park_allowed(self, int(tier), int(l), RING_HOST_DEFER_S)" in src
