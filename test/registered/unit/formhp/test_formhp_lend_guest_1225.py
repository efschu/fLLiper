# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: lent expert rows go back for the encode of an image, and the books do not refuse one the card can hold."""
import types

import pytest

from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_scheduler_hooks as SH
from flliper.srt.pdflip import vision_rank_runner as RR
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_lend_decode_line_1225 import LEVEL, card  # noqa: F401

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _full(card, monkeypatch):
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: types.SimpleNamespace(idle_tick=lambda **k: None))
    for _ in range(6):
        LR.tick(types.SimpleNamespace(), prefill_waits=False, decoded=True)
    # an exchange that switches at once
    monkeypatch.setattr(LR, "_back_step", lambda lend, drv, keep, why: lend.arena.set_rows(lend.k_boot + keep) or "done")


def test_the_lend_goes_back_for_a_guest_and_only_as_far_as_it_needs(card, monkeypatch):  # noqa: F811
    _full(card, monkeypatch)
    lv = card.z.lent_levels()
    assert card.free() < 486 + LR.PLAN_LINE_MIB
    free = SH.lend_give_room(486.0, "test")
    assert free == card.free() >= 486 + LR.PLAN_LINE_MIB and 0 < card.z.lent_levels() < lv      # MUTANT (no give-back): free stays under a GiB
    lv = card.z.lent_levels()
    assert SH.lend_give_room(486.0, "again") == card.free() and card.z.lent_levels() == lv      # there is room: nothing moves


def test_without_a_lend_or_with_a_broken_one_the_guest_goes_on(monkeypatch):
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    assert SH.lend_give_room(486.0, "test") is None
    monkeypatch.setitem(LR._INSTALLED, "lend", types.SimpleNamespace(claimed_levels=lambda: 1 / 0))
    assert SH.lend_give_room(486.0, "test") is None


@pytest.mark.parametrize("where", ["a guest", "a pass", "a pass beside the partner cards' lent rows"])
@pytest.mark.parametrize("what,ends", [("FormhpCommitTorn", True), ("FormhpStampRefused", True), ("RuntimeError", False)])
def test_a_switch_that_broke_off_in_the_middle_ends_the_server(monkeypatch, where, what, ends):
    """The exchange goes on by steps while a prompt waits for its room. MUTANT (every error is swallowed there): the cards' tables disagree, the server goes on and computes with other experts than it means."""
    from flliper.srt import formhp_partner_lend as PL
    from flliper.srt.layers.moe import formhp_control as C

    kind, stepped = getattr(C, what, RuntimeError), []

    def idle_tick(**_k):
        stepped.append(1)
        raise kind("broke off")

    drv = types.SimpleNamespace(idle_tick=idle_tick)
    if "beside" in where:
        lend = types.SimpleNamespace(drv=types.SimpleNamespace(idle_tick=idle_tick, seat_of_tier={}), tiers=(), job=1, experts=lambda: 1, prompt=False, small={}, note_pass=lambda: None, give_back=lambda _rows, poll: poll())
        monkeypatch.setitem(PL._ST, "lend", lend)
        ask = lambda: SH._partner_lend_before_prefill(types.SimpleNamespace(extend_num_tokens=1 << 20))   # noqa: E731
    else:
        monkeypatch.setitem(LR._INSTALLED, "lend", types.SimpleNamespace(claimed_levels=lambda: 2, lent_levels=lambda: 2))
        monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: drv)
        monkeypatch.setattr(LR, "driver_free_mib", lambda: 10.0)
        monkeypatch.setattr(LR, "note_extend", lambda *_a, **_k: None)
        monkeypatch.setattr(LR, "before_prefill", lambda _drv, poll=None, **_k: poll())
        ask = (lambda: SH.lend_give_room(486.0, "test")) if where == "a guest" else SH._lend_before_prefill   # noqa: E731
    if ends:
        with pytest.raises(kind, match="broke off"):
            ask()
    else:
        ask()
    assert stepped == [1]


def test_the_image_stage_asks_before_it_starts(monkeypatch):
    asked = []
    monkeypatch.setattr(SH, "lend_give_room", lambda mib, why: asked.append(mib) or room[0])
    monkeypatch.setattr(RR, "tower_file_mib", lambda: 3237.0)
    room = [4643.0]
    monkeypatch.setattr(RR, "unstaged_items", lambda r: [1])
    monkeypatch.setattr(RR, "lease_book_room", lambda m: None)
    sched = types.SimpleNamespace(_formhp_vision_family=types.SimpleNamespace(book_work=True, work=lambda vc, items, b: 486 << 20),
                                  model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vision_config=None)))
    assert RR.lease_waits_for_room(sched, [types.SimpleNamespace(rid="r")]) is False
    assert asked == [486.0 + 3237.0] and sched._formhp_vision_in_free is True          # the tower stands in what the experts left
    room[0] = 3900.0
    RR.lease_waits_for_room(sched, [types.SimpleNamespace(rid="r")])
    assert sched._formhp_vision_in_free is False                                      # too little for both: the lease on rows


@pytest.mark.parametrize("free,tower,want", [(None, 3237.0, False), (4643.0, 0.0, False), (4123.0, 3237.0, True), (4122.0, 3237.0, False)])
def test_the_room_carries_tower_and_encode_or_neither(free, tower, want):
    assert RR.in_free_room(free, tower, 486.0) is want


@pytest.mark.parametrize("backed,reserved", [(None, True), (50, False)])
def test_backed_rows_are_booked_as_reserved_and_rows_on_their_way_are_not(card, monkeypatch, backed, reserved):  # noqa: F811
    from flliper.srt import formhp_vram_ledger as VL

    got = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, lent=False, opportunistic=False, reserved=False: got.append((mib, reserved)))
    card.z.arena.rows_on = 44 + 10
    if backed is not None:
        card.z.arena.backed_to = backed
        monkeypatch.setattr(card.z, "claimed_levels", lambda: 10)
    card.z._book()
    assert got == [(10.0 * LEVEL, reserved)]
