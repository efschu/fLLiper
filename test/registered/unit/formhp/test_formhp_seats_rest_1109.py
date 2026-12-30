# SPDX-License-Identifier: Apache-2.0
"""formhp-seats-1109: the bytes a PF2b episode / an unmapped seat pair returns go to the
decode in the SAME event -- ``BOSS.redistribute``: waiting seat asks first, then the room's lent expert rows come home through the KV elastic's hand-back primitive
(``victim_return``, default ``_room_return``), the rest stays free over the plan line; switch FLLIPER_FORMHP_PF2B_REST (default ON); FEATURE-EFFECT ``pf2b-rest`` with the MiB."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_kv_elastic as fke
from flliper.srt import formhp_vram_haus as H

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REST", raising=False)
    H.reset_for_tests()
    H._LOG.keep_lines = 200
    H._LOG.lines.clear()
    yield
    H.reset_for_tests()


def _acct(card=0, total=32607.0, free=3000.0):
    h = H.arm(card, total)
    h.measure(free_mib=free, src={"frei": "test"})
    return h


class Ex:
    """The KV elastic executor's hand-back primitive: ``transient`` bytes of lent room; ``set_transient`` returns rows."""

    def __init__(self, transient_mib, refuse=None):
        self.transient = int(transient_mib * MIB)
        self.refuse = refuse
        self.calls = []

    def set_transient(self, n):
        self.calls.append(int(n))
        if self.refuse:
            raise self.refuse
        self.transient = int(n)


def test_the_switch_is_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF2B_REST.get() is True and H.rest_on() is True


def test_an_episode_end_gives_the_returned_bytes_to_waiting_seats_first_then_to_the_experts_in_the_same_event():
    boss = H.BOSS
    h = _acct()
    order = []
    boss.seat_waiters.append(lambda card: order.append("sitze") or 100.0)
    boss.victim_return = lambda card, mib: order.append(("experten", round(mib))) or mib
    h.state = H.STANDING   # a standing room: the episode's end returns it
    with h._lock:
        h._publish(owners={H.ROOM: 400.0})
    boss._regions[7] = {0: (h, 250.0)}
    boss.regions_return(7, "pf2b episode end")
    assert order[0] == "sitze" and order[1][0] == "experten"
    text = "\n".join(H._LOG.lines)
    assert "ev=episode_end" in text and "ev=redistribute" in text and "quelle=pf2b-ende" in text
    e = boss.rest_effect()
    assert e["returned_mib"] >= 250.0 and e["to_seats_mib"] == 100.0 and e["regranted_mib"] == e["returned_mib"] - 100.0 and e["left_mib"] == 0.0


def test_the_default_executor_gives_the_lent_room_rows_back_through_set_transient_and_updates_the_mirror(monkeypatch):
    boss = H.BOSS
    h = _acct()
    ex = Ex(1200.0)
    monkeypatch.setattr(fke, "installed", lambda: ex)
    h.state = H.IDLE
    got = boss.redistribute([0], "sitz-rueckgabe", returned_mib={0: 432.0})
    assert ex.calls == [int((1200.0 - 432.0) * MIB)] and got["experten"] == pytest.approx(432.0) and got["rest"] == pytest.approx(0.0)
    e = boss.rest_effect()
    assert e["regranted_mib"] == pytest.approx(432.0) and e["returned_mib"] == pytest.approx(432.0) and e["rest_withheld"] == 0.0
    # more bytes than the room holds: the room is given back whole, the rest stays free over the plan line
    ex.calls.clear()
    got = boss.redistribute([0], "sitz-rueckgabe", returned_mib={0: 2000.0})
    assert ex.transient == 0 and got["experten"] == pytest.approx(768.0) and got["rest"] == pytest.approx(2000.0 - 768.0)


def test_no_room_lent_a_pass_in_use_a_refusal_and_other_cards_are_named_never_silent(monkeypatch):
    boss = H.BOSS
    h = _acct()
    monkeypatch.setattr(fke, "installed", lambda: Ex(0.0))
    boss.redistribute([0], "t", returned_mib={0: 100.0})
    assert "kein Raum verliehen" in "\n".join(H._LOG.lines)
    ex = Ex(500.0)
    monkeypatch.setattr(fke, "installed", lambda: ex)
    h.state = H.IN_USE
    got = boss.redistribute([0], "t", returned_mib={0: 100.0})
    assert got["experten"] == 0.0 and not ex.calls and "ein Pass hat den Raum" in "\n".join(H._LOG.lines)
    h.state = H.IDLE
    ex.refuse = fke.ElasticRefused("a map-up is in flight")
    got = boss.redistribute([0], "t", returned_mib={0: 100.0})
    assert got["experten"] == 0.0 and boss.rest_effect()["rest_withheld"] >= 1.0 and "ElasticRefused" in "\n".join(H._LOG.lines)
    _acct(1, 20480.0)
    boss.redistribute([1], "t", returned_mib={1: 50.0})
    assert "karte 1" in "\n".join(H._LOG.lines)


def test_switch_off_only_the_waiting_seats_are_served(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REST", "0")
    boss = H.BOSS
    _acct()
    ex = Ex(800.0)
    monkeypatch.setattr(fke, "installed", lambda: ex)
    boss.seat_waiters.append(lambda card: 40.0)
    got = boss.redistribute([0], "sitz-rueckgabe", returned_mib={0: 100.0})
    assert not ex.calls and got["sitze"] == 40.0 and got["experten"] == 0.0 and "AUS" in "\n".join(H._LOG.lines)
    # and an episode end does not even call redistribute
    h = H.get(0)
    boss._regions[3] = {0: (h, 100.0)}
    n = boss.counters.get("redistribute", 0)
    boss.regions_return(3)
    assert boss.counters.get("redistribute", 0) == n


def test_the_feature_effect_line_carries_the_returned_mib(monkeypatch):
    from flliper.srt import feature_effect_lines as fel

    seen = {}
    monkeypatch.setattr(fel.fe, "register", lambda name, *a, **k: seen.setdefault("name", name))
    monkeypatch.setattr(fel.fe, "observe", lambda name, v, key=None: seen.setdefault("keys", []).append(key))
    boss = H.BOSS
    _acct()
    monkeypatch.setattr(fke, "installed", lambda: Ex(300.0))
    boss.redistribute([0], "t", returned_mib={0: 100.0})
    fel.pf2b_rest(boss.rest_effect())
    assert seen["name"] == "pf2b-rest" and {"returned_mib", "regranted_mib", "to_seats_mib", "left_mib", "regrant_ms_p90", "rest_withheld"} <= set(seen["keys"])
