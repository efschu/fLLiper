# SPDX-License-Identifier: Apache-2.0
"""formhp-pfwidth-1109 F-C: FEATURE-EFFECT se5-devcollect judges from 2048 tokens and carries the CARD time (moe_card / dense_card ms per ktok).

230v7xa: the line never judged (passes=0) because MIN_TOKENS was 4096 and 90 of its 96 passes lie at 2048-3071 tokens; and it rated the host
collect ms only, which says nothing about the wall of a card- and peer-bound pass. Pinned: the threshold, the size classes, the card cells per
class (observed + in the window line's extra + in the once-per-boot verdict line), the old call signature, the switch."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_se5_effect as E
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(E, "_STATE", {"passes": [], "said": False})
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_SE5_EFFECT_MIN_TOKENS", raising=False)


def test_min_tokens_is_2048_and_classes():
    assert E.MIN_TOKENS == 2048 and E.min_tokens() == 2048
    assert [E.size_class(t) for t in (1000, 2047, 2048, 3071, 3072, 4095, 4096, 16000)] == ["", "", "2048-3071", "2048-3071", "3072-4095", "3072-4095",
                                                                                             "4096+", "4096+"]


def test_a_2500_token_pass_counts_a_2047_pass_is_small():
    for _ in range(E.VERDICT_AFTER - 1):
        assert E.note_pass(2047, 600.0, 40.0, 7.0, 40, 0) == ""
    assert len(E._STATE["passes"]) == 0                                     # small: not judged
    lines = [E.note_pass(2500, 700.0, 40.0, 7.0, 40, 0) for _ in range(E.VERDICT_AFTER)]
    assert lines[-1].startswith("FORMHP-SE5-DEVCOLLECT EFFECT verdict=OK passes=8 ")   # judged at last (7xa: passes=0)


def test_card_cells_per_class_in_the_verdict_line():
    # class 2048-3071: moe_card 500 ms / 2.5 ktok = 200 ms/ktok, dense_card 300 / 2.5 = 120, window wait (500 - 100 - 20) / 2.5 = 152
    lines = [E.note_pass(2500, 1100.0, 40.0, 7.0, 40, 0, moe_card_ms=500.0, dense_card_ms=300.0, host_tier_ms=100.0, cold_ms=20.0)
             for _ in range(E.VERDICT_AFTER)]
    assert lines[-1].startswith("FORMHP-SE5-DEVCOLLECT EFFECT verdict=OK passes=8 host_collect_ms_per_1k_p50=")
    assert ("class_2048-3071[n=8 moe_card_ms_per_ktok_p50=200.0 dense_card_ms_per_ktok_p50=120.0 window_wait_ms_per_ktok_p50=152.0]"
            in lines[-1])
    assert "class_4096+" not in lines[-1]


def test_card_cells_split_by_class_and_window_line_extra():
    # a fresh feature record: the window line's extra carries the class cells
    fe._FEATURES.pop(E.NAME, None)
    for _ in range(3):
        E.note_pass(2500, 1100.0, 40.0, 7.0, 40, 0, moe_card_ms=500.0, dense_card_ms=300.0)
    for _ in range(3):
        E.note_pass(5000, 1500.0, 80.0, 9.0, 80, 0, moe_card_ms=900.0, dense_card_ms=400.0)
    f = fe._FEATURES[E.NAME]
    verdict, why, extra = E._verdict(f, 60.0)
    # (fe.fmt prints 3 significant digits: 200 -> "200", 120 -> "120.0")
    assert "class_2048-3071[n=3 moe_card_ms_per_ktok_p50=200 dense_card_ms_per_ktok_p50=120" in extra
    assert "class_4096+[n=3 moe_card_ms_per_ktok_p50=180 dense_card_ms_per_ktok_p50=80" in extra
    assert "class_3072-4095" not in extra


def test_old_signature_and_unresolved_card_events_still_work():
    lines = [E.note_pass(13440, 2300.0, 60.0, 20.0, 336, 0) for _ in range(E.VERDICT_AFTER)]       # no card arguments (old callers)
    assert lines[-1].startswith("FORMHP-SE5-DEVCOLLECT EFFECT verdict=OK passes=8 host_collect_ms_per_1k_p50=6.0 ")
    assert "class_" not in lines[-1]
    E._STATE.update(passes=[], said=False)
    lines = [E.note_pass(2600, 900.0, 50.0, 6.0, 30, 0, moe_card_ms=None, dense_card_ms=None) for _ in range(E.VERDICT_AFTER)]   # events not resolved
    assert "class_" not in lines[-1] and lines[-1].startswith("FORMHP-SE5-DEVCOLLECT EFFECT")


def test_min_tokens_env_and_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT_MIN_TOKENS", "4096")
    assert E.min_tokens() == 4096
    assert all(E.note_pass(3000, 800.0, 40.0, 7.0, 40, 0) == "" for _ in range(10)) and not E._STATE["passes"]
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT_MIN_TOKENS", "junk")
    assert E.min_tokens() == 2048
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_EFFECT", "0")
    assert all(E.note_pass(13440, 2300.0, 60.0, 20.0, 336, 0, moe_card_ms=1.0, dense_card_ms=1.0) == "" for _ in range(10))
