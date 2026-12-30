# SPDX-License-Identifier: Apache-2.0
"""formhp-verein-1111 (review BLOCK on 1f32b85adb/bd8fa3bc5e): the distributor decides BEFORE every VRAM use. scope() AND
seat_capture_open() refuse a post over the available value (free + general cache - HARD line) by name; unreadable is
refused (ScopeUnreadableError), never a silent pass; every rank reads its OWN device (frei(0), not card->NVML).

int11: seat_capture_open wrote 3240 MiB into scopes at 1 MiB free and mapped past the distributor into
cuMemCreate OOM -- hold()/seat_capture_open() had no check. Kern 0 closes that bypass.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402,F401 -- the cache term reads sys.modules["torch"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_vramledger_1029 as T  # noqa: E402,F401 -- fixtures
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
HARD = 400.0   # NEAR_OOM with reserve=0 / step=0 (mocked below)


def _led(card=0):
    mem, clk = FakeMem(total_mib=32111, free_mib=1200, alloc_mib=35000, reserved_mib=38000), Clock()
    return vl.CardLedger(card=card, role="host" if card == 0 else "peer", rank=card, nvml_total_mib=32607,
                         booking=_booking(card=card, rem=1408, reserve=0), key="k", boot="t1", mem=mem, clock=clk)


@pytest.fixture(autouse=True)
def _hard_and_mapper(monkeypatch):
    """Hard line = 400 (reserve 0, step 0); the Mapper's frei() (own device) returns a settable free value."""
    import flliper.srt.formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_mapper as vm
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 0)
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch, device=None: 0)   # no cache unless a test sets it
    monkeypatch.setattr(cf, "pool_book_bytes", lambda torch, general=None, device=None: 0)
    state = {"free": 1000.0}
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": state["free"])
    return state


def test_a_scope_over_avail_is_refused_by_name(_hard_and_mapper):
    led = _led()
    _hard_and_mapper["free"] = 1.0                          # avail = max(0, 1 - 400) = 0
    with pytest.raises(vl.ScopeOverFreeError):
        with led.scope("seat zones", 3240.0):
            pytest.fail("over-avail scope must not open")
    assert "seat zones" not in led.scopes


def test_a_scope_under_avail_books(_hard_and_mapper):
    led = _led()
    _hard_and_mapper["free"] = 4000.0                       # avail = 4000 - 400 = 3600
    with led.scope("fitting", 3240.0):
        assert led.scopes["fitting"] == 3240.0
    assert "fitting" not in led.scopes


def test_unreadable_is_refused_not_silent(_hard_and_mapper):
    """A-Lesefehler (review): unreadable -> ScopeUnreadableError, the caller takes the fallback (test reversed)."""
    led = _led()
    _hard_and_mapper["free"] = None
    with pytest.raises(vl.ScopeUnreadableError):
        with led.scope("probe", 5000.0):
            pytest.fail("unreadable must be refused, not passed")
    assert "probe" not in led.scopes


def test_avail_subtracts_the_hard_line_not_the_plan_line(_hard_and_mapper):
    """A-hart: avail = free + cache - (NEAR_OOM + reserve + step). With free 1000, cache 0: avail = 600, not 1000-1024."""
    led = _led()
    _hard_and_mapper["free"] = 1000.0
    assert led._scope_avail_mib("t") == pytest.approx(1000.0 - HARD)


def test_a_post_that_fits_from_the_cache_is_not_refused(_hard_and_mapper, monkeypatch):
    import flliper.srt.formhp_chunk_fit as cf
    led = _led()
    _hard_and_mapper["free"] = 100.0                        # driver-free 100
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch, device=None: 3000 * MIB)
    assert led._scope_avail_mib("t") == pytest.approx(100.0 + 3000.0 - HARD)   # 2700
    with led.scope("fits from cache", 2570.0):              # 2570 < 2700 -> not refused
        assert led.scopes["fits from cache"] == 2570.0


def test_a_room_covered_lend_post_is_not_refused(_hard_and_mapper):
    """A-lent: COVERED means COVERED BY AN OPEN ROOM -- what the held room covers passes without the free check;
    the excess beyond the room runs through the distributor like any other post."""
    led = _led()
    _hard_and_mapper["free"] = 1.0
    led.hold("chunk room lent (held)", 6000.0, lent=True)       # the open room covers the post
    with led.scope("room-covered lend", 5000.0, lent=True):
        assert led.scopes["room-covered lend"] == 5000.0


def test_a_lent_post_without_the_room_pays_its_excess(_hard_and_mapper):
    """A-lent: NO room open -> nothing covers the lent post; its whole size goes through the decision."""
    led = _led()
    _hard_and_mapper["free"] = 1.0
    with pytest.raises(vl.ScopeOverFreeError):
        with led.scope("room-covered lend", 5000.0, lent=True):
            pytest.fail("uncovered lent post must be refused")
    assert "room-covered lend" not in led.scopes


def test_a_second_scope_sees_what_the_first_took(_hard_and_mapper):
    """A-doppelt: the decision subtracts the open scopes' bytes (avail 600: a standing 500 scope leaves 100 -- before, both
    scopes saw the FULL avail and the card got given 700 of its 600). An open of the SAME name competes too: its first
    bytes already stand."""
    led = _led()
    _hard_and_mapper["free"] = 1000.0                           # avail 600
    with led.scope("first", 500.0):
        with pytest.raises(vl.ScopeOverFreeError):
            with led.scope("second", 200.0):                    # 200 > 600 - 500 -> refused
                pytest.fail("the second scope must see the first's bytes")
        assert led.scopes.get("second") is None
        with led.scope("third", 90.0):                          # 90 <= 100 -> books
            assert led.scopes["third"] == 90.0
            assert led.scopes["first"] == 500.0                 # untouched beside it
        with pytest.raises(vl.ScopeOverFreeError):
            with led.scope("first", 200.0):                     # same name: the old 500 MiB already stand -> only 100 left
                pytest.fail("a reopen must fit what its own first open left")
    assert led.scopes == {}                                     # closes release the bytes for the next event


def test_a_second_scope_after_the_first_allocated_sees_the_free_it_left(_hard_and_mapper):
    """A-doppelt fix: what the first scope ALREADY allocated sits in the live-measured free, so it must not be subtracted
    from committed again. free 1000 -> avail 600; first books 500; the allocation drops free to 500 (avail 100: the
    first's 500 stand inside the measured free) -> second 90 <= 100 passes. Old code refused (90 > 100 - 500)."""
    led = _led()
    _hard_and_mapper["free"] = 1000.0                           # avail 600
    with led.scope("first", 500.0):
        _hard_and_mapper["free"] = 500.0                        # simulate the allocation: avail now 100
        with led.scope("second", 90.0):                         # 90 <= 100 - v_eff(first)=0 -> books
            assert led.scopes["second"] == 90.0
            assert led.scopes["first"] == 500.0
    assert led.scopes == {}
    assert led._scope_inst == {}


def test_a_partially_allocated_scope_leaves_its_rest_in_committed(_hard_and_mapper):
    """Partial allocation: first 500 opens at avail 600; avail drops to 400 -> 200 allocated, 300 still unallocated.
    Second 150 > 400 - 300 = 100 is refused; third 90 <= 100 books."""
    led = _led()
    _hard_and_mapper["free"] = 1000.0                           # avail 600
    with led.scope("first", 500.0):
        _hard_and_mapper["free"] = 800.0                        # avail 400: 200 of the 500 allocated, 300 open
        with pytest.raises(vl.ScopeOverFreeError):
            with led.scope("second", 150.0):                    # 150 > 400 - 300 -> refused
                pytest.fail("only the unallocated rest may compete")
        assert led.scopes.get("second") is None
        with led.scope("third", 90.0):                          # 90 <= 100 -> books
            assert led.scopes["third"] == 90.0
    assert led.scopes == {}
    assert led._scope_inst == {}


def test_the_decision_is_counted_on_the_feature_effect(_hard_and_mapper, monkeypatch):
    """A-Kosten: every scope decision books DECISION_MS + one outcome counter (book / refused / unreadable)."""
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    monkeypatch.setattr(fe, "observe", lambda name, value, key="metric": seen.append(("o", key, value)))
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append(("c", key)))
    led = _led()
    _hard_and_mapper["free"] = 5000.0
    with led.scope("fitted", 100.0):
        pass
    assert ("c", "book") in seen and any(k == "metric" and v >= 0.0 for _t, k, v in seen)
    _hard_and_mapper["free"] = None
    with pytest.raises(vl.ScopeUnreadableError):
        with led.scope("probe", 100.0):
            pytest.fail("unreadable is refused by name")
    assert ("c", "unreadable") in seen


def test_the_mapper_is_imported_directly_and_reads_own_device():
    """A5.4 + A-Peer: direct import; frei(0) (the process's own device), not self.card -> NVML; no _v100_refresh."""
    import inspect
    src = inspect.getsource(vl.CardLedger._scope_avail_mib)
    assert "from flliper.srt import formhp_vram_mapper" in src
    assert "_vm.frei(0," in src                              # own device ordinal, host AND peer
    assert "_v100_refresh(card" not in src and "import formhp_vram_haus" not in src   # the snapshot branch is gone


def test_seat_capture_open_is_refused_over_avail(_hard_and_mapper):
    """Kern 0: the int11 bypass -- seat_capture_open must refuse when the capture does not fit (was: silent write)."""
    led = _led()
    led.seat_zones = types.SimpleNamespace(gdn_pair_mib=810.0)
    _hard_and_mapper["free"] = 1.0                          # avail 0
    with pytest.raises(vl.ScopeOverFreeError):
        led.seat_capture_open(4)                            # 4 * 810 = 3240 MiB > 0
    # formhp-hotfix-1111 (Review hf-b1 Auflage 1): the caller maps the hot pairs after the refusal, so the capture is booked anyway --
    # the refusal stays named (the raise above), the ledger is never blind to what the capture maps
    assert led.scopes[vl.SEAT_CAPTURE_SCOPE] == 3240.0


def test_seat_capture_open_books_when_it_fits(_hard_and_mapper):
    led = _led()
    led.seat_zones = types.SimpleNamespace(gdn_pair_mib=810.0)
    _hard_and_mapper["free"] = 5000.0                       # avail 4600
    led.seat_capture_open(4)                                # 3240 < 4600
    assert led.scopes[vl.SEAT_CAPTURE_SCOPE] == 3240.0
    led.seat_capture_close()
    assert vl.SEAT_CAPTURE_SCOPE not in led.scopes


def test_a_plain_hold_over_avail_is_refused(_hard_and_mapper):
    """Kern 0: hold() (plain) runs through the decision before it books -- no silent write past the distributor."""
    led = _led()
    _hard_and_mapper["free"] = 1.0                          # avail 0
    with pytest.raises(vl.ScopeOverFreeError):
        led.hold("a plain transient", 500.0)
    assert "a plain transient" not in led.scopes


def test_a_plain_hold_under_avail_books(_hard_and_mapper):
    led = _led()
    _hard_and_mapper["free"] = 5000.0                       # avail 4600
    led.hold("a plain transient", 500.0)
    assert led.scopes["a plain transient"] == 500.0
    led.hold("a plain transient", 0)                        # drop works
    assert "a plain transient" not in led.scopes


def test_a_lent_hold_is_not_refused_by_the_free_check(_hard_and_mapper):
    """lent=True names room-covered bytes -- the free check does not refuse it (A-lent checks it against the open room)."""
    led = _led()
    _hard_and_mapper["free"] = 1.0                          # avail 0, but lent -> room-covered
    led.hold("chunk room lent (held)", 5000.0, lent=True)
    assert led.scopes["chunk room lent (held)"] == 5000.0 and "chunk room lent (held)" in led.lent


def test_an_opportunistic_hold_is_not_refused_by_the_free_check(_hard_and_mapper):
    led = _led()
    _hard_and_mapper["free"] = 1.0
    led.hold("a lender", 5000.0, opportunistic=True)
    assert led.scopes["a lender"] == 5000.0 and "a lender" in led.opportunistic
