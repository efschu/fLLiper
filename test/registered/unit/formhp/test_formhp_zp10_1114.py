# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 ZP10B5 (CPU only): the in-place pair form was dead in boot 0052a52269_1114_032124 (ZP9B5).

Boot facts (D-Log): ``inplace_form=plans:21,pairs:0,starved:26,cap:11947,...,cap_pairs:0`` -- 21 in-place plans, NOT ONE pair, 11947 candidates refused as ``inplace_cap`` (10.7 % of the
5090|3080 refusals); ``cap_pairs`` is the staging cap of the last in-place plan = 0. The cap is the MIN over the partner cards of (driver-free - floor) / expert row
(``_hv_stage_cap_pairs``); a V100's figure is the planning event's vramask ask, which ages out after ``FREE_FRESH_S`` and then reads 0.0 (``live_cap_mib``) -- "not readable", not "no room".
Pinned: (1) ``live_cap_fresh`` says which readings are real, (2) the stage cap skips an aged-out V100 (nothing readable = the configured ceiling stands in, a fresh 0 still vetoes),
(3) a plan whose cap is 0 withholds the next in-place turn (``_inplace_cap0_wait``, 10 s, then one probe), (4) the FORMHP-PLATZ line names which fb_* reason sent a plan to the old source.
"""
from __future__ import annotations

import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_placer as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _card(live, age, clock=100.0):
    return types.SimpleNamespace(snapshot=types.SimpleNamespace(live_free_mib=live, live_free_t=clock - age, hard_floor_mib=400.0), clock=lambda: clock)


def test_live_cap_fresh_names_the_real_readings(monkeypatch):
    monkeypatch.setattr(vh, "_CARDS", {1: _card(900.0, 50.0), 3: _card(800.0, 1.0), 4: _card(800.0, 60.0), 5: _card(-1.0, 0.0), 6: _card(None, 0.0)})
    monkeypatch.setattr(vh, "_V100", {3, 4, 5, 6})
    assert vh.BOSS.live_cap_fresh(1) is True      # a 3080 reads NVML at the event: always a reading
    assert vh.BOSS.live_cap_fresh(3) is True      # a V100 asked a second ago
    assert vh.BOSS.live_cap_fresh(4) is False     # older than FREE_FRESH_S: live_cap_mib answers 0.0 here, which is not "no room"
    assert vh.BOSS.live_cap_fresh(5) is False     # the ask gave nothing (-1.0, the board word)
    assert vh.BOSS.live_cap_fresh(6) is False
    assert vh.BOSS.live_cap_fresh(9) is True      # an unknown card is not judged here
    assert vh.BOSS.live_cap_mib(4) == 0.0         # the booking's conservative figure is unchanged


def _drv():
    return types.SimpleNamespace(mailbox=types.SimpleNamespace(stride=2 << 20), seat_of_tier={1: 0, 2: 1, 4: 2}, executor=types.SimpleNamespace(cfg=None))


def _boss(monkeypatch, caps, fresh):
    boss = types.SimpleNamespace(live_cap_mib=lambda card: caps.get(int(card)), live_cap_fresh=lambda card: fresh.get(int(card), True))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_haus", types.SimpleNamespace(boss_on=lambda: True, BOSS=boss))


def test_an_aged_out_v100_reading_does_not_zero_the_stage_cap(monkeypatch):
    sc.PAIR_INPLACE["cap_card"] = -1
    _boss(monkeypatch, {1: 300.0, 2: 120.0, 3: 0.0}, {3: False})   # card 3 = the V100 whose ask aged out (live_cap_mib 0.0)
    d = _drv()
    d.seat_of_tier = {1: 0, 2: 1, 4: 2}                              # tier 4 = card 3
    assert sc._hv_stage_cap_pairs(d) == 60 and sc.pair_inplace_stage_cap(d) == 60   # min over the READABLE cards (120 MiB / 2)
    assert sc.PAIR_INPLACE["cap_card"] == 2                                          # the instrument names the card that decides
    _boss(monkeypatch, {1: 300.0, 2: 120.0, 3: 0.0}, {3: True})    # a FRESH 0 is a real "no room": it vetoes, as before
    assert sc._hv_stage_cap_pairs(d) == 0 and sc.PAIR_INPLACE["cap_card"] == 3
    _boss(monkeypatch, {1: None, 2: None, 3: 0.0}, {3: False})     # nothing readable at all: the configured ceiling (96 MiB / 2 MiB) stands in
    assert sc._hv_stage_cap_pairs(d) is None and sc.pair_inplace_stage_cap(d) == 48


def test_a_zero_cap_withholds_the_next_in_place_turn_then_probes(monkeypatch):
    d = types.SimpleNamespace()
    assert sc._inplace_cap0_wait(d) is False                          # no zero-cap plan seen
    t = [1000.0]
    monkeypatch.setattr(sc.time, "monotonic", lambda: t[0])
    d._ip_cap0_t = 1000.0
    t[0] = 1009.0
    assert sc._inplace_cap0_wait(d) is True
    t[0] = 1010.5
    assert sc._inplace_cap0_wait(d) is False                          # one probe plan re-reads the cap


def test_the_hand_over_and_the_admission_use_the_zero_cap_rule():
    src = open(sc.__file__).read()
    # the hand-over: the in-place turn is taken only when the zero-cap wait is not running (mutant: drop the condition -> a turn is spent on a plan that carries 0 pairs)
    assert re.search(r"if flip and bool\(getattr\(self, \"_inplace_next\", False\)\) and pair_inplace_form_on\(\) and _inplace_cap0_wait\(self\):\s*\n\s*PAIR_INPLACE\[\"cap0_skip\"\] \+= 1", src)
    assert re.search(r"elif flip and bool\(getattr\(self, \"_inplace_next\", False\)\) and pair_inplace_form_on\(\):\s*\n\s*flip, inplace_turn = False, True", src)
    # the admission: a plan under a cap of 0 records the time
    assert re.search(r"if inplace_form and _ip_max < 1:\s*\n\s*self\._ip_cap0_t = time\.monotonic\(\)", src)


def test_the_platz_line_names_the_fallback_reasons(monkeypatch):
    monkeypatch.setattr(PL, "decide_on", lambda: True)
    for k in ("fb_noresult", "fb_stale", "fb_prefill", "fb_shape", "fb_error"):
        PL.DECIDE[k] = 0
    PL.DECIDE["fb_stale"], PL.DECIDE["fb_prefill"] = 7, 3
    t = PL.decide_text()
    assert ",fb:10[noresult:0,stale:7,prefill:3,shape:0,error:0]" in t
