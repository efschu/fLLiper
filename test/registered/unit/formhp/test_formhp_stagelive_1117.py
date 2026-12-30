# SPDX-License-Identifier: Apache-2.0
"""formhp-stagelive-1117: a swap staging claim is decided against the LIVE free (less floor + user reserve); seats / kept regions / lent room already on the card are
not counted a second time (P2B15: "need=137 MiB (claim 2243 MiB > live free 1313 MiB ...)" refused every staging from the first job on)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from flliper.srt import formhp_vram_haus as VH  # noqa: E402


def _hv(asked):
    h = VH.Hauptverteiler.__new__(VH.Hauptverteiler)
    h._stage_book = {}
    h.counters = {}
    h._count = lambda k: h.counters.__setitem__(k, h.counters.get(k, 0) + 1)
    h.seat_booked_mib = lambda c=0: 1500.0
    h.kept_mib = lambda c: 600.0
    h._card_reserve_mib = lambda c: 0.0
    h.brief = lambda: ""
    h._boss_line = lambda *a, **k: None

    def may(card, mib):
        asked.append(mib)
        return (mib <= 913.0), ("ok" if mib <= 913.0 else "over")

    h.arena_may_claim = may
    return h


def test_the_claim_is_the_need_against_live_free(monkeypatch):
    monkeypatch.setattr(VH, "_CARDS", {})
    asked = []
    ok, _why = _hv(asked).stage_book(0, 137.0, "t")
    assert ok and asked == [137.0]


def test_switch_off_double_counts_as_before(monkeypatch):
    monkeypatch.setattr(VH, "_CARDS", {})
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_BOOK_LIVE", "0")
    asked = []
    ok, _why = _hv(asked).stage_book(0, 137.0, "t")
    assert not ok and asked == [137.0 + 1500.0 + 600.0]
