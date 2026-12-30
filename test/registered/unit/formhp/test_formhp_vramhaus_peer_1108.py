# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S5a: the 3080 households in the host process, mirrored from the peer board.

PF2b (desk/formhp-pf2b-runner-1108, formhp_pf2b_book) books its stage VRAM per card through the household --
``Ask("pf2b-stage", need, min=need)``, all or nothing. Pinned (CPU only):
  * ``get(card != 0)`` arms the card's household on first use, its free = the peer board's free + trimmable MiB read at the ask (no poll);
  * peer expert rows are not lendable yet (S5b): an ask beyond free + trimmable over the plan line is refused, the reason names it and
    ``covered_mib`` says what the card could give (PF2b cuts its next episode against it);
  * an ask inside free + trimmable is granted; the PF2b flow (refuse one card -> give back the others) leaves no room standing;
  * the lines come from the card's own plan-ledger booking (its reserve), not the host's;
  * switch FLLIPER_FORMHP_VRAMHAUS_PEER=0 or no board: ``get(card)`` is None (today's path).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import os
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_vram_haus as vh  # noqa: E402

VRAMHAUS_ON = True


def _board(views):
    # roomoom-1110: the free of the physical card is read per planning event (NVML), the board only adds the peer's trimmable cache -- the stub's NVML reads the board's free
    return types.SimpleNamespace(view=lambda c: views.get(int(c)), nvml_free_mib=lambda c: (views.get(int(c)) or {}).get("free"))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER", raising=False)
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_vram_ledger", raising=False)   # no plan ledger: the default lines
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def test_peer_household_is_the_boards_free_plus_trimmable_and_lends_nothing(monkeypatch):
    views = {1: {"free": 2500.0, "ret": 900.0}}
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board(views))
    h = vh.get(1)
    assert h is not None and h.snapshot.card == 1 and not h.snapshot.lend_ok
    assert h.snapshot.free_mib == 3400.0
    views[1] = {"free": 1000.0, "ret": 200.0}       # the next ask reads the board again
    assert vh.get(1).snapshot.free_mib == 1200.0


def test_ask_beyond_free_and_trimmable_is_refused_with_what_it_covers(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 3000.0, "ret": 1000.0}}))
    h = vh.get(1)
    g = h.pass_start(vh.Ask("pf2b-stage", 3700.0, min_mib=3700.0, need_src="priced", rows=4096))   # 3.1-4.1 GiB per 3080 (PF2b)
    assert not g.ok and "Peer-Leihweg fehlt" in g.reason
    assert g.covered_mib == pytest.approx(4000.0 - vh.PLAN_FREE_MIB)   # free + trimmable above the plan line
    assert g.room_target_mib == 0.0 and g.lend_slots == 0
    g2 = h.pass_start(vh.Ask("pf2b-stage", 2500.0, min_mib=2500.0, rows=4096))
    assert g2.ok and g2.room_target_mib == 0.0      # inside free + trimmable: granted without a lend


def test_pf2b_all_or_nothing_flow_leaves_no_room_standing(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 4000.0, "ret": 0.0}, 2: {"free": 1500.0, "ret": 0.0}}))
    taken = []
    ok = True
    for card, need in ((1, 2500.0), (2, 2500.0)):
        h = vh.get(card)
        g = h.pass_start(vh.Ask("pf2b-stage", need, min_mib=need))
        taken.append(h)
        if not g.ok:
            ok = False
            break
    assert not ok
    for h in taken:
        h.pass_end(False, why="pf2b episode not started")
        assert not h.standing() and h.snapshot.room_mib() == 0.0


def test_peer_lines_come_from_the_cards_own_booking(monkeypatch):
    booking = types.SimpleNamespace(total_mib=20480, user_reserve_mib=256, floor_mib=256 + 400 + 0)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_vram_ledger",
                        types.SimpleNamespace(plan=lambda: types.SimpleNamespace(cards=[None, booking])))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 3000.0, "ret": 0.0}}))
    s = vh.get(1).snapshot
    assert s.total_mib == 20480 and s.plan_line_mib == 256 + vh.PLAN_FREE_MIB and s.hard_floor_mib == 656


def test_switch_off_or_no_board_is_todays_path(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", _board({1: {"free": 3000.0, "ret": 0.0}}))
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_PEER", "0")
    assert vh.get(1) is None
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_PEER")
    assert vh.get(2) is None                         # no board row for card 2
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_peer_vram")
    vh.reset_for_tests()
    assert vh.get(1) is None                         # no board at all


def test_the_host_household_stays_lendable(monkeypatch):
    h = vh.arm(0, 32607)
    assert h.snapshot.lend_ok and vh.get(0) is h
