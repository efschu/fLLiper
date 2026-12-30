"""nemochonk-1221 (k46j) -- a hold whose bytes are RESERVED already (the kept pass pools) is not taken off the live avail a second time.

Device 21.12. (v100's 12288 boot, boot_..._v100cp12288_1221_144901): "FORMHP-VRAMLEDGER SCOPE REFUSED card=0 name=vision lease: encode
work scope=650 MiB > 296 MiB frei (avail=3482 MiB free+cache-hard, davon 3186 MiB in offenen Posten)" -> W107, chk_bild 11/12. The 3186 MiB were the
kept pass pool of a 58k prefill (INVENTORY "open scopes={kept pass pool (FORMHP-PFPOOL) 3030}"; SURPLUS-TRIM "held 3188 MiB"):
formhp_pfpool._ledger_kept holds them as a lent use, hold() writes them without an instance (_scope_v_eff counts them full), and scope()'s
committed took them off an avail that does not contain them (_scope_avail_mib: driver-free + the general cache MINUS pool_book_bytes, the kept
pools' pinned share; a private pool is never in it). The book keeps counting the pool (booked_mib)."""

from __future__ import annotations

import os
import sys
import threading

sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as led  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _card(avail=3482.0, entries=None):
    """A CardLedger whose live avail reads ``avail`` (the device's figure at the refusal) -- the booking methods are the real ones."""

    class Mem:
        def free_total(self):
            return int(avail) * led.MIB, 32607 * led.MIB

        def stats(self):
            return 0, 0, 0

    card = led.CardLedger.__new__(led.CardLedger)
    card.mem, card.nvml_total_mib, card.tol = Mem(), 32607, 64
    card.card, card.rank, card.role = 0, 0, "host"
    card._pk_lock, card._lock = threading.Lock(), threading.RLock()
    card._last_pk, card._last_out, card.unhooked_out_mib = None, None, 0.0
    card.clock, card.scopes, card.lent, card._scope_inst = (lambda: 0.0), {}, set(), {}
    card.opportunistic = set()
    card._carry, card.window_closes = None, 0
    card.entries = {name: led.Entry(name, float(mib)) for name, mib in (entries or {}).items()}
    card.alias_held_mib = lambda: 0.0
    card._scope_avail_mib = lambda name: avail
    card._overbook_note = lambda name: None
    return card


def test_the_encode_beside_a_kept_pool_is_taken_when_the_card_has_it():
    """The device's numbers: a kept pool of 3188 MiB held RESERVED, avail 3482 -> the 650 MiB encode scope opens. MUTANT (the hold without
    ``reserved``, today's form): refused at 296 MiB "frei"."""
    card = _card()
    card.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    with card.scope("vision lease: encode work", 650.0, lent=True):
        assert card.scopes["vision lease: encode work"] == 650.0
    mut = _card()
    mut.hold(pp.LEDGER_KEPT, 3188.0, lent=True)
    with pytest.raises(led.ScopeOverFreeError):
        with mut.scope("vision lease: encode work", 650.0, lent=True):
            pass


def test_the_physical_limit_stays_hard():
    """A scope above the card's real avail is still refused beside a reserved hold (only the double count goes)."""
    card = _card()
    card.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    with pytest.raises(led.ScopeOverFreeError):
        with card.scope("vision lease: encode work", 3600.0, lent=True):
            pass


def test_the_book_still_counts_the_reserved_pool_and_a_drop_clears_it():
    card = _card()
    card.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    assert card.scopes[pp.LEDGER_KEPT] == 3188.0 and pp.LEDGER_KEPT in card.lent and pp.LEDGER_KEPT in card.reserved_holds
    card.hold(pp.LEDGER_KEPT, 0.0)
    assert pp.LEDGER_KEPT not in card.scopes and pp.LEDGER_KEPT not in card.reserved_holds
    card.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 500.0, lent=True)       # an unreserved hold keeps counting in the live decision
    with pytest.raises(led.ScopeOverFreeError):
        with card.scope("vision lease: encode work", 3100.0, lent=True):
            pass


def test_the_kept_pool_is_held_reserved(monkeypatch):
    seen = []
    monkeypatch.setattr(led, "hold", lambda name, mib, lent=False, opportunistic=False, reserved=False: seen.append((name, mib, lent, reserved)))
    pp._ledger_kept(3188 << 20)
    assert seen == [(pp.LEDGER_KEPT, 3188.0, True, True)]


def test_a_stand_in_ledger_without_reserved_books_as_before(monkeypatch):
    """The tests' fakes (``def hold(self, name, mib, lent=False, opportunistic=False)``) get the hold without ``reserved`` -- no TypeError.
    Red run of k46j: test_formhp_landbook_1111 (4) and test_formhp_widen_1031::test_booked_counts_the_grown_pool_once."""
    seen = []

    class Fake:
        def hold(self, name, mib, lent=False, opportunistic=False):
            seen.append((name, mib, lent, opportunistic))

    monkeypatch.setitem(led._CARD, "ledger", Fake())
    led.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    assert seen == [(pp.LEDGER_KEPT, 3188.0, True, False)]


def test_a_type_error_inside_the_real_hold_is_not_booked_again_unreserved(monkeypatch):
    """MUTANT (k46j-b: try the reserved hold, on TypeError book it again without): a TypeError raised inside a hold that knows ``reserved``
    would re-book the same bytes unreserved -- the double count k46j removes. It must surface, after exactly one call."""
    seen = []

    class Real:
        def hold(self, name, mib, lent=False, opportunistic=False, reserved=False):
            seen.append(reserved)
            raise TypeError("inside the hold")

    monkeypatch.setitem(led._CARD, "ledger", Real())
    with pytest.raises(TypeError, match="inside the hold"):
        led.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    assert seen == [True]


def test_the_real_card_ledger_gets_the_reserved_hold(monkeypatch):
    card = _card()
    monkeypatch.setitem(led._CARD, "ledger", card)
    led.hold(pp.LEDGER_KEPT, 3188.0, lent=True, reserved=True)
    assert pp.LEDGER_KEPT in card.reserved_holds and card.scopes[pp.LEDGER_KEPT] == 3188.0
    led.hold(pp.LEDGER_KEPT, 0.0)
    assert pp.LEDGER_KEPT not in card.reserved_holds
