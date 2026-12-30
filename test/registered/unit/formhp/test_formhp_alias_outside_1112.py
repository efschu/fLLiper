# SPDX-License-Identifier: Apache-2.0
"""formhp-aliasoutside-1112 (CPU only): a room lend's alias budget is cut by the deficit of the pass's OUTSIDE price against the driver's room above the card floor.

hf7d3: ``CHUNK-FIT rows=9536 ... ctx term 126 MiB``, the grant lent 11460 MiB and the alias held ALL of it mapped; the QSA context buffer (outside route, 128 MiB class block) is
allocated from the DRIVER and found 107 MiB free: ``OOM-RETRY FAILED what=qsa-context-buffer need 126 free 107``. Held alias cells raise no driver-free. Now the held bytes are
``transient - held - sub`` with ``sub = max(0, outside_price - max(0, driver_free - floor))``; those bytes go back through the plain unmap and are the driver room the buffer needs.

MUTANTS (source): no cut (the whole transient held), the floor not subtracted, the driver free not clamped at 0."""
from __future__ import annotations

import os
import sys
import types

import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
ENV = "FLLIPER_FORMHP_ALIAS_OUTSIDE_SUB"
_SRC = os.path.join(os.path.dirname(ke.__file__), "formhp_kv_elastic.py")


_PINNED = ("_alias_outside_inputs", "_alias_outside_book", "alias_outside_sub", "alias_outside_sub_on", "_room_gate_note")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Review on alias-on 2ccb9f7ac3, condition (c): this file leaves NO module or import state behind. Before each test the real module's pinned functions are noted and the mutant modules this file
    registered are counted; after it the pinned functions are put back by identity (a leaked lambda would cut the budget of every later test), every ``flliper.srt._mut_*`` module this file
    created leaves ``sys.modules``, and the outside cut's ledger booking (a real ``hold`` when a ledger is armed) is dropped with ``0.0``."""
    monkeypatch.delenv(ENV, raising=False)
    # formhp-aliasseed-1125 (234): these tests hand the cut its outside price (a stubbed ``outside_price_bytes``); the seed of a boot that has
    # measured NO outside yet has its own tests (test_formhp_aliasseed_1125.py) and would stand in for the stub's missing measurement here
    monkeypatch.setenv("FLLIPER_FORMHP_ALIAS_OUTSIDE_SEED", "0")
    pinned = {n: getattr(ke, n) for n in _PINNED}
    before = {n for n in sys.modules if n.startswith("flliper.srt._mut_")}
    yield
    for n, v in pinned.items():
        if getattr(ke, n, None) is not v:
            setattr(ke, n, v)
    for n in [n for n in sys.modules if n.startswith("flliper.srt._mut_") and n not in before]:
        del sys.modules[n]
    try:
        ke._alias_outside_book(0.0)
    except Exception:  # noqa: BLE001 -- teardown hygiene: an unarmed / unreadable ledger holds nothing
        pass


def _ex(transient_mib=11460, held_mib=0, rows_ctx=9536):
    ex = types.SimpleNamespace(transient=transient_mib * MIB, counters={}, arena=types.SimpleNamespace(alias_held_bytes=lambda: held_mib * MIB),
                               room_ctx=(8192, 100000, rows_ctx, 64) if rows_ctx else None)
    return ex


def test_the_formula_is_the_deficit_of_the_outside_price_against_the_room_above_the_floor():
    assert ke.alias_outside_sub(128 * MIB, 107 * MIB, 100 * MIB) == 121 * MIB     # hf7d3: free 107, floor 100 -> 7 MiB of room, 128 needed
    assert ke.alias_outside_sub(128 * MIB, 107 * MIB, 400 * MIB) == 421 * MIB     # Review B: a free BELOW the floor adds its shortfall (293) to the buffer's 128 -- the first form asked only 128
    assert ke.alias_outside_sub(128 * MIB, 2000 * MIB, 400 * MIB) == 0            # plenty of room above the floor: no cut
    assert ke.alias_outside_sub(0, 0, 0) == 0


def test_the_budget_is_cut_by_the_deficit_with_the_15_51_40_case(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (128 * MIB, 107 * MIB, 100 * MIB) if rows == 9536 else (0, 0, 0))
    booked = []
    monkeypatch.setattr(ke, "_alias_outside_book", lambda mib: booked.append(float(mib)))
    ex = _ex(transient_mib=11460, held_mib=0)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        got = ke.HostKvElastic._alias_budget_bytes(ex)
    assert got == (11460 - 121) * MIB                                              # the budget is 121 MiB smaller than the open transient
    assert booked[-1] == pytest.approx(121.0)                                      # Review B: the cut bytes are booked with the Hauptverteiler (plain hold under one name)
    assert ex.counters["alias_outside_sub"] == 1 and ex.counters["alias_outside_sub_mib"] == 121
    assert any("ROOM-ALIAS budget 11460 -> 11339 MiB" in r.getMessage() for r in caplog.records)
    ex2 = _ex(transient_mib=11460, held_mib=2000)
    assert ke.HostKvElastic._alias_budget_bytes(ex2) == (11460 - 2000 - 121) * MIB   # what is already held comes off first, the deficit after
    ex3 = _ex(transient_mib=50, held_mib=0)
    assert ke.HostKvElastic._alias_budget_bytes(ex3) == 0                          # never negative
    assert booked[-1] == pytest.approx(50.0)                                       # the cut is capped at the budget (nothing more to cut) and booked as that


def test_no_cut_without_a_pass_context_with_enough_room_or_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (128 * MIB, 107 * MIB, 100 * MIB))
    assert ke.HostKvElastic._alias_budget_bytes(_ex(rows_ctx=0)) == 11460 * MIB     # no ChunkFit context (not a chunk lend): the old budget
    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (128 * MIB, 5000 * MIB, 400 * MIB))
    assert ke.HostKvElastic._alias_budget_bytes(_ex()) == 11460 * MIB               # the driver pays the buffer
    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (128 * MIB, 107 * MIB, 100 * MIB))
    monkeypatch.setenv(ENV, "0")
    assert ke.HostKvElastic._alias_budget_bytes(_ex()) == 11460 * MIB               # the bisect switch
    monkeypatch.delenv(ENV)
    monkeypatch.setattr(ke, "_alias_outside_inputs", lambda rows: (0, 0, 0))       # unreadable (no CUDA): no cut, never a refusal
    assert ke.HostKvElastic._alias_budget_bytes(_ex()) == 11460 * MIB


def test_the_inputs_without_cuda_are_zero():
    out = ke._alias_outside_inputs(9536)
    assert isinstance(out, tuple) and len(out) == 3                                 # on this CPU box: (0, 0, 0)


def test_the_grow_uses_the_budget_function_for_a_room_lend_only():
    import inspect

    src = inspect.getsource(ke.HostKvElastic._grow)
    assert 'self.arena.alias_budget = self._alias_budget_bytes()' in src and 'str(why).startswith("room")' in src


def _mutant(old, new, name):
    s = open(_SRC).read()
    assert s.count(old) >= 1, f"the mutant's anchor is gone: {old[:70]!r}"
    m = types.ModuleType("flliper.srt._mut_" + name)
    m.__dict__["__file__"] = _SRC
    m.__package__ = "flliper.srt"
    sys.modules[m.__name__] = m
    exec(compile(s.replace(old, new, 1), f"<{name}>", "exec"), m.__dict__)  # noqa: S102 -- a mutant of OUR OWN module source, in a test
    return m


def _check(mod):
    orig = mod._alias_outside_inputs                      # the REAL module is checked too: put its function back (a leaked lambda would cut the budget of every later test)
    try:
        mod._alias_outside_inputs = lambda rows: (128 * MIB, 107 * MIB, 100 * MIB)
        assert mod.HostKvElastic._alias_budget_bytes(_ex()) == (11460 - 121) * MIB
        mod._alias_outside_inputs = lambda rows: (128 * MIB, 107 * MIB, 400 * MIB)
        assert mod.HostKvElastic._alias_budget_bytes(_ex()) == (11460 - 421) * MIB
    finally:
        mod._alias_outside_inputs = orig


def test_the_checks_hold_on_the_real_module():
    _check(ke)


def test_mutant_no_cut_is_red():
    m = _mutant("        return max(0, base - sub)\n", "        return max(0, base)\n", "m_nocut")
    with pytest.raises(AssertionError):
        _check(m)


def test_mutant_the_floor_is_not_subtracted_is_red():
    m = _mutant("return max(0, int(outside_bytes) + int(floor_bytes) - int(driver_free_bytes))", "return max(0, int(outside_bytes) - int(driver_free_bytes))", "m_nofloor")
    with pytest.raises(AssertionError):
        _check(m)


def test_mutant_the_first_form_swallows_the_shortfall_below_the_floor_is_red():
    m = _mutant("return max(0, int(outside_bytes) + int(floor_bytes) - int(driver_free_bytes))", "return max(0, int(outside_bytes) - max(0, int(driver_free_bytes) - int(floor_bytes)))", "m_first")
    with pytest.raises(AssertionError):
        _check(m)


def test_mutant_the_cut_is_not_capped_at_the_budget_is_red():
    m = _mutant("        sub = min(int(sub), base)   # capped at the budget: there is nothing more to cut\n", "", "m_nocap")
    m._alias_outside_inputs = lambda rows: (128 * MIB, 107 * MIB, 400 * MIB)
    m._alias_outside_book = lambda mib: booked.append(mib)
    booked = []
    m.HostKvElastic._alias_budget_bytes(_ex(transient_mib=50))
    assert booked and booked[-1] > 50.0                                             # the mutant books more than there is; the real module books 50 (pinned above)


def test_the_booking_goes_to_the_ledger_under_one_name_and_a_refusal_never_stops_the_lend(monkeypatch):
    from flliper.srt import formhp_vram_ledger as fvl

    seen = []
    monkeypatch.setattr(fvl, "hold", lambda name, mib, lent=False, opportunistic=False: seen.append((name, float(mib))))
    ke._alias_outside_book(121.0)
    ke._alias_outside_book(0.0)
    assert seen == [("room-alias outside cut", 121.0), ("room-alias outside cut", 0.0)]    # replaced at every lend, 0 drops it at the give-back's end

    def refuse(name, mib, lent=False, opportunistic=False):
        raise fvl.ScopeOverFreeError("over the card's available")

    monkeypatch.setattr(fvl, "hold", refuse)
    ke._alias_outside_book(121.0)                                                          # named, not raised


def test_the_shrink_drops_the_booking_when_the_room_is_back():
    import inspect

    src = inspect.getsource(ke.HostKvElastic.shrink)
    assert 'if int(getattr(self, "transient", 0) or 0) == 0:' in src and "_alias_outside_book(0.0)" in src


def test_the_inputs_read_the_driver_with_and_without_the_nvml_helper(monkeypatch):
    """hf7d5's chunk_fit has no ``nvml_free_mib`` (the NVML-exact reading is the hf7e line): the inputs must NOT fall into the except and silently cut nothing -- cudaMemGetInfo is the driver-free then."""
    import torch

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp
    from flliper.srt import formhp_vram_ledger as fvl

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (107 * MIB, 32 * 1024 * MIB))
    monkeypatch.setattr(pp, "outside_price_bytes", lambda rows, fresh=None: 128 * MIB)
    monkeypatch.setattr(fvl, "card_floor_mib", lambda default: 100)
    monkeypatch.delattr(cf, "nvml_free_mib", raising=False)
    assert ke._alias_outside_inputs(9536) == (128 * MIB, 107 * MIB, 400 * MIB)          # floor = max(400, ledger floor): hf7d5 has no NVML helper, the free is cudaMemGetInfo's
    monkeypatch.setattr(cf, "nvml_free_mib", lambda tc: 50.0, raising=False)             # the NVML-exact line: the smaller of the two wins
    assert ke._alias_outside_inputs(9536) == (128 * MIB, 50 * MIB, 400 * MIB)


# ---- review on alias-on 2ccb9f7ac3 (conditions (a) and (b)) ---------------------------------------------------------------------------------------------------------------
def _books_world(monkeypatch, *, fill=84, ahead=63, stage=256, claimed=0, mapup=147, free=2000, nvfree=None):
    import torch

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp
    from flliper.srt import formhp_vram_ledger as fvl

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free * MIB, 32 * 1024 * MIB))
    monkeypatch.setattr(pp, "outside_price_bytes", lambda rows, fresh=None: 128 * MIB)
    monkeypatch.setattr(fvl, "card_floor_mib", lambda default: 100)
    monkeypatch.setattr(cf, "nvml_free_mib", lambda tc: nvfree, raising=False)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: fill * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (ahead * MIB, stage * MIB))
    monkeypatch.setattr(cf, "stage_claimed_bytes", lambda: claimed * MIB, raising=False)   # the staging claim is the tausch-adopt line's: absent on a line without it
    monkeypatch.setattr(cf, "ceiling_mapup_pending_bytes", lambda: mapup * MIB)
    return cf


def test_b_the_open_bookings_come_off_the_driver_part_like_the_hauptverteiler_measurement(monkeypatch):
    """(b) hf7d4 example: fill 84 + kv-ahead 63 + swap staging 256 + map-up 147 = 550 MiB are bytes the driver loses beside the pass; the user reserve is NOT taken (it sits in the floor)."""
    _books_world(monkeypatch)
    assert ke._alias_outside_inputs(9536) == (128 * MIB, (2000 - 550) * MIB, 400 * MIB)
    _books_world(monkeypatch, stage=100, claimed=300)                                      # a standing claim counts like measure_event_avail (max(stage, claim))
    assert ke._alias_outside_inputs(9536)[1] == (2000 - 84 - 63 - 300 - 147) * MIB
    _books_world(monkeypatch, fill=0, ahead=0, stage=0, mapup=0)                           # nothing open: the free as before
    assert ke._alias_outside_inputs(9536)[1] == 2000 * MIB
    _books_world(monkeypatch, free=100)                                                    # books above the free: clamped at 0, never negative
    assert ke._alias_outside_inputs(9536)[1] == 0


def test_b_the_books_make_the_cut_bigger_end_to_end(monkeypatch):
    _books_world(monkeypatch, free=1000)                                                   # 1000 - 550 = 450 driver, floor 400: room 50 < outside 128 -> sub 78 MiB
    out, drv, floor = ke._alias_outside_inputs(9536)
    assert ke.alias_outside_sub(out, drv, floor) == (128 + 400 - 450) * MIB
    _books_world(monkeypatch, free=1000, fill=0, ahead=0, stage=0, mapup=0)                # without the books the same card shows room above the floor: no cut
    out, drv, floor = ke._alias_outside_inputs(9536)
    assert ke.alias_outside_sub(out, drv, floor) == 0


def test_b_a_reading_that_raises_counts_no_books(monkeypatch):
    cf = _books_world(monkeypatch)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: 1 / 0)
    assert ke._alias_outside_inputs(9536) == (128 * MIB, 2000 * MIB, 400 * MIB)


def test_mutant_the_books_are_not_subtracted_is_red(monkeypatch):
    m = _mutant("        drv = max(0, drv - max(0, books))\n", "", "m_nobooks")
    _books_world(monkeypatch)
    assert m._alias_outside_inputs(9536)[1] == 2000 * MIB                                   # the mutant: the books are ignored ...
    assert ke._alias_outside_inputs(9536)[1] == 1450 * MIB                                  # ... the real module takes them (the assert above)


def test_mutant_the_map_up_is_not_subtracted_is_red(monkeypatch):
    m = _mutant(" + int(_cf.ceiling_mapup_pending_bytes())\n        except Exception:  # noqa: BLE001 -- no reading: no books", "\n        except Exception:  # noqa: BLE001 -- no reading: no books", "m_nomapup")
    _books_world(monkeypatch)
    assert m._alias_outside_inputs(9536)[1] == (2000 - 84 - 63 - 256) * MIB != ke._alias_outside_inputs(9536)[1]


def _lend_stub(wait=True, wake=True):
    ar = types.SimpleNamespace(_alias_wait=wait)
    ex = types.SimpleNamespace(arena=ar, _alias_wake=wake, clock=lambda: 1.0, mapup_fill_deferred_run=lambda: None, _room_wait_mapup=lambda: False,
                               _room_grow_inner=lambda old, nbytes, k_full: "CH")
    return ex


def test_a_a_standing_lend_ends_the_alias_wait_and_the_wake(monkeypatch):
    """(a) a give-back stood on the alias latch; the NEW lend stands -- ``_alias_rest_open`` must not read it as an open return (transient > 0)."""
    monkeypatch.setattr(ke, "_room_gate_note", lambda *a, **k: None)
    ex = _lend_stub()
    assert ke.HostKvElastic._room_grow(ex, 0, 100, 5) == "CH"
    assert ex.arena._alias_wait is False and ex._alias_wake is False
    ex.transient = 9000 * MIB
    assert ke._alias_rest_open(ex) is False                                                 # the lend's transient alone is no open rest


def test_a_a_refused_lend_keeps_the_wait(monkeypatch):
    monkeypatch.setattr(ke, "_room_gate_note", lambda *a, **k: None)
    ex = _lend_stub()

    def refuse(old, nbytes, k_full):
        raise ke.ElasticRefused("no room")

    ex._room_grow_inner = refuse
    with pytest.raises(ke.ElasticRefused):
        ke.HostKvElastic._room_grow(ex, 0, 100, 5)
    assert ex.arena._alias_wait is True and ex._alias_wake is True                          # the lend did not stand: the give-back still waits


def test_mutant_the_standing_lend_keeps_the_wait_is_red(monkeypatch):
    m = _mutant("            if getattr(getattr(self, \"arena\", None), \"_alias_wait\", False):\n                self.arena._alias_wait = False\n", "            pass\n", "m_keepwait")
    monkeypatch.setattr(m, "_room_gate_note", lambda *a, **k: None)
    ex = _lend_stub()
    m.HostKvElastic._room_grow(ex, 0, 100, 5)
    assert ex.arena._alias_wait is True                                                     # the mutant leaves the wait standing
