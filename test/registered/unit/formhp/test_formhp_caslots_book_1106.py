# SPDX-License-Identifier: Apache-2.0
"""§97 (V5): the copy-ahead's persistent slot pairs (§93: 3 pairs x one wave of experts, 253 MiB on the 5090) are a NAMED plan item -- a host
side item beside the kv-ahead pool -- and the cold stream's runtime hold does not book the same bytes a second time.

Pinned (CPU only, plain pytest, never -n): the booking equals 3 x 32 x the boot format's expert-layer bytes (253 MiB at the NVFP4 seed); it is a side item with ledger phase
'serve' that the pool holdback carries; copy-ahead off / the slot-book switch off books nothing; ``_ca_book`` holds under 'ca pool' only while the plan does not carry the item.
"""

import math

import pytest

from flliper.srt import formhp_plan as fp
from flliper.srt import formhp_vram_ledger as vl


def test_the_slots_are_booked_from_the_format_geometry():
    expect = math.ceil(3 * 32 * fp.expert_layer_bytes() / vl.MIB)
    assert vl.copy_ahead_slots_book_mib() == expect
    assert 250 <= expect <= 256                                  # NVFP4 seed: 3 x 32 x 2.64 MiB = 253
    side = vl.host_side_items_mib()
    assert side[vl.CA_SLOTS_ITEM] == expect and vl._TERM_PHASE[vl.CA_SLOTS_ITEM] == "serve"


def test_off_switches_book_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_SLOT_BOOK", "0")
    assert vl.copy_ahead_slots_book_mib() == 0 and vl.CA_SLOTS_ITEM not in vl.host_side_items_mib()
    monkeypatch.delenv("FLLIPER_FORMHP_COPY_AHEAD_SLOT_BOOK")
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD", "0")
    assert vl.copy_ahead_slots_book_mib() == 0
    monkeypatch.delenv("FLLIPER_FORMHP_COPY_AHEAD")
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_EST", "0")
    assert vl.copy_ahead_slots_book_mib() == 0


def test_the_pool_holdback_carries_the_item():
    side = vl.host_side_items_mib()
    b = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="", side_mib=side)
    b0 = vl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="",
                        side_mib={k: v for k, v in side.items() if k != vl.CA_SLOTS_ITEM})
    assert b.pool_holdback_mib() - b0.pool_holdback_mib() == side[vl.CA_SLOTS_ITEM]
    assert b.extra_terms_gib()[vl.CA_SLOTS_ITEM] == pytest.approx(side[vl.CA_SLOTS_ITEM] / 1024.0)


def test_the_cold_stream_does_not_hold_the_slots_a_second_time(monkeypatch):
    import torch

    from flliper.srt.layers.moe import formhp_cold_stream as CS

    held = []
    monkeypatch.setattr(vl, "hold", lambda name, mib, **kw: held.append((name, mib)))
    g, d = torch.zeros(1 << 20, dtype=torch.uint8), torch.zeros(1 << 20, dtype=torch.uint8)
    obj = CS.GpuStreamColdWave.__new__(CS.GpuStreamColdWave)
    obj._ca_slots = {"bufs": [(g, d)]}
    obj._ca_pool = {}
    monkeypatch.setattr(vl, "has_entry", lambda name: True)
    obj._ca_book()
    assert held == []                                            # the plan books them
    monkeypatch.setattr(vl, "has_entry", lambda name: False)
    obj._ca_book()
    assert held and held[0][0] == "ca pool" and held[0][1] == pytest.approx(2.0)
