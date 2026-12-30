# SPDX-License-Identifier: Apache-2.0
"""formhp-verein-1111 (review scope-BLOCK, Auflage 2): the user reserve of a rank is registered BEFORE the boot's graph capture.

Until now only the Scheduler registered it (``register_decode_verify_geometry`` -> ``set_user_reserve_mib``), AFTER the capture, so every decision at the capture (the seat
capture scope, ``_scope_avail_mib``'s hard line) read reserve 0 and could take the memory the user keeps free for others. Now (a) the ledger's own booking carries the rank's
reserve from the ARM on (host and peers) and the hard line of ``_scope_avail_mib`` uses it, (b) ``formhp_construct.register_user_reserve`` registers it at the chunk fit's
process register right after the ledger arm.

NO fixture here sets the reserve to 0 (the other scope tests do, on purpose): the process register is left at its real initial state.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_construct as fcon  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt import formhp_vram_mapper as vm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_vramledger_1029 import Clock, FakeMem, _booking  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _state(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_FILE", str(tmp_path / "ledger.json"))
    saved = dict(cf._USER_RESERVE)
    cf._USER_RESERVE["bytes"] = 0            # the real initial state of the process register (the Scheduler has not run yet)
    vl._CARD["ledger"] = None
    monkeypatch.setattr(cf, "general_cache_bytes", lambda torch, device=None: 0)
    monkeypatch.setattr(cf, "pool_book_bytes", lambda torch, general=None, device=None: 0)
    yield
    cf._USER_RESERVE.update(saved)
    vl._CARD["ledger"] = None


def _led(reserve, card=0):
    mem, clk = FakeMem(total_mib=32111, free_mib=1200, alloc_mib=35000, reserved_mib=38000), Clock()
    led = vl.CardLedger(card=card, role="host" if card == 0 else "peer", rank=card, nvml_total_mib=32607,
                        booking=_booking(card=card, rem=1408, reserve=reserve), key="k", boot="t1", mem=mem, clock=clk)
    vl._CARD["ledger"] = led
    return led


def test_the_hard_line_of_the_scope_decision_holds_the_ranks_reserve_before_the_scheduler_registered_it(monkeypatch):
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 1300.0)
    assert cf.user_reserve_bytes() == 0                      # the process register is still empty (the capture runs before the Scheduler)
    no_res = _led(0)
    assert no_res._scope_avail_mib("x") == pytest.approx(1300.0 - 400.0)
    with_res = _led(640)
    assert with_res._scope_avail_mib("x") == pytest.approx(1300.0 - 400.0 - 640.0)   # the user's 640 MiB are not available to the capture
    with pytest.raises(vl.ScopeOverFreeError):
        with with_res.scope("seat zones", 400.0):
            pytest.fail("a 400 MiB scope took the user's reserve")
    with no_res.scope("seat zones", 400.0):
        pass                                                  # the same scope without a reserve fits


def test_a_peer_ledger_holds_its_own_reserve_too(monkeypatch):
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 1300.0)
    peer = _led(512, card=1)
    assert peer._scope_avail_mib("x") == pytest.approx(1300.0 - 400.0 - 512.0)


def test_register_user_reserve_registers_the_rank_value_at_the_arm_and_never_lowers_it():
    rank = types.SimpleNamespace(_formhp_user_reserve_mib=lambda: 640)
    assert fcon.register_user_reserve(rank) == 640
    assert cf.user_reserve_bytes() == 640 * (1 << 20)
    low = types.SimpleNamespace(_formhp_user_reserve_mib=lambda: 128)
    assert fcon.register_user_reserve(low) == 128
    assert cf.user_reserve_bytes() == 640 * (1 << 20)         # a smaller later value never lowers what is registered
    broken = types.SimpleNamespace(_formhp_user_reserve_mib=lambda: (_ for _ in ()).throw(RuntimeError("no server args")))
    assert fcon.register_user_reserve(broken) == 0            # named (warning), never raises


def test_the_registration_sits_right_after_the_ledger_arm_in_the_construction():
    import inspect

    src = inspect.getsource(fcon)
    i = src.index("_fvl.arm(boot, role")
    j = src.index("register_user_reserve(model_runner)", i)
    assert 0 < j - i < 700, "the reserve is registered right after the ledger arm (before the capture), host AND peers (no role gate)"
    assert "if role" not in src[i:j]


def test_capture_fit_pairs_counts_the_reserve_in_the_pairs_the_capture_may_map(monkeypatch):
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": 400.0 + 640.0 + 450.0)
    led = _led(640)
    led.seat_zones_arm(vl.SeatZones(pairs=4, step=2, cap_seats=8, floor_seats=2, gdn_pair_mib=216.0, ring_pair_mib=0.0), "t")
    assert led.seat_capture_fit_pairs(4) == 2                 # 450 // 216 = 2 (without the reserve term it would be 4)
    assert vl.seat_capture_fit_pairs(4) == 2
    vl._CARD["ledger"] = None
    assert vl.seat_capture_fit_pairs(4) == 4                  # no ledger armed: nothing to refuse
