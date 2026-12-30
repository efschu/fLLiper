"""fnFL2x8 (23.09.): the D->P-Wake gave the LAST P-stage in round 1 a
day; its chunk requires ~2,7 GB on a 3080 with 1383 MiB free, the TP source
frees up ~0,6 GB per day there -> credit wait against an undrained lane ->
W108 on PP2, 90 s 'budget expired' on PP0. Tight target cards wait behind
the spacious ones (FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB), tightest last."""

import pytest

from flliper.srt.pdflip import front as F

TAGS = [f"weights_{i}" for i in range(16)] + ["weights_draft", "weights"]


def _dst_x8():
    dst = {}
    for i in range(16):
        cards = []
        for layer in (3 * i, 3 * i + 1, 3 * i + 2):
            c = 1 if layer < 29 else (0 if layer < 40 else 2)
            if c not in cards:
                cards.append(c)
        dst[f"weights_{i}"] = tuple(cards)
    return dst


FREE_X8 = {0: 1745, 1: 6048, 2: 1383}


def test_without_switch_round_robin_stays(monkeypatch):
    monkeypatch.delenv("FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB", raising=False)
    order, why = F.interleave_pause_order(TAGS, {}, FREE_X8, dst_cards=_dst_x8())
    assert order[:3] == ["weights_0", "weights_10", "weights_14"]
    assert "TIGHT" not in why


def test_tight_cards_come_after_roomy_ones(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB", "3072")
    order, why = F.interleave_pause_order(TAGS, {}, FREE_X8, dst_cards=_dst_x8())
    assert sorted(order) == sorted(TAGS)                    # Permutation
    assert order[-2:] == ["weights_draft", "weights"]       # Basis schliesst
    pos = {t: i for i, t in enumerate(order)}
    # PP2 (card 2, tightest) all the way at the back, PP1 (card 0) in between
    assert pos["weights_14"] > pos["weights_12"] > pos["weights_9"]
    assert "TIGHT destination cards [0, 2]" in why


def test_at_least_one_card_stays_roomy(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB", "999999")
    roomy, tight = F._split_tight_destination_cards([0, 1, 2], FREE_X8)
    assert roomy == [1] and tight == [0, 2]


@pytest.mark.parametrize("val", ["", "abc", "-5"])
def test_broken_switch_is_off(monkeypatch, val):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB", val)
    roomy, tight = F._split_tight_destination_cards([0, 1, 2], FREE_X8)
    assert tight == [] and roomy == [0, 1, 2]


def test_card_without_measurement_is_not_deferred(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_DEFER_BELOW_MIB", "3072")
    roomy, tight = F._split_tight_destination_cards([-1, 2], {2: 100})
    assert roomy == [-1] and tight == [2]
