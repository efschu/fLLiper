# SPDX-License-Identifier: Apache-2.0
"""formhp-chunkhold-1104: the CHUNK-FIT hold of a finished pass left booked through the decode (230bh 658d3f7c3, ..._1104_055626.D.log:
``open scopes={prefill chunk (FORMHP-CHUNK-FIT need) 457}`` for ~2 min after the only pass ``rows=64 need=457 MiB``; the low read ``delta=+956``,
really +1413). The pass end drops it on every exit -- after its peak was read against it -- and books the persistent K/V staging on its own. CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kvstream as kvs  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt import formhp_vram_ledger as fvl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NEED = pp.LEDGER_CHUNK


@pytest.fixture
def ledger(monkeypatch):
    held, events = {}, []

    def hold(name, mib, lent=False, opportunistic=False):
        events.append(("hold", name, float(mib)))
        if float(mib) > 0:
            held[name] = float(mib)
        else:
            held.pop(name, None)

    monkeypatch.setattr(fvl, "hold", hold)
    monkeypatch.setattr(fvl, "held_mib", lambda name: held.get(name))
    monkeypatch.setattr(fvl, "close_window", lambda why: events.append(("close", dict(held), why)))
    monkeypatch.setitem(pp._PASS, "active", False)
    monkeypatch.setattr(pp, "on", lambda: False)          # the general pool: the pass scope's early path (the 230bh 64-row pass)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_HOLD_DROP", raising=False)
    kvs.reset_holders_for_tests()
    held[NEED] = 457.0                                     # CHUNK-FIT.decide booked the pass
    yield held, events
    kvs.reset_holders_for_tests()


def test_230bh_the_need_leaves_at_the_pass_end_after_its_peak_was_read(ledger):
    held, events = ledger
    with pp.pass_scope(64, True) as pooled:
        assert pooled is False and held[NEED] == 457.0       # booked while the pass runs
    assert NEED not in held
    closes = [e for e in events if e[0] == "close"]
    assert closes and closes[0][1].get(NEED) == 457.0       # the pass's peak read while its need was still booked
    assert events.index(closes[0]) < events.index(("hold", NEED, 0.0))


def test_a_raising_pass_drops_it_too(ledger):
    held, _events = ledger
    with pytest.raises(RuntimeError):
        with pp.pass_scope(4096, True):
            raise RuntimeError("OOM in the pass")
    assert NEED not in held


def test_an_aborted_pass_drops_it_too(ledger):
    held, _events = ledger
    cm = pp.pass_scope(4096, True)
    cm.__enter__()
    cm.__exit__(GeneratorExit, GeneratorExit(), None)       # the scope closed without finishing its body
    assert NEED not in held


def test_a_decode_forward_and_a_nested_scope_leave_it(ledger, monkeypatch):
    held, _events = ledger
    with pp.pass_scope(6, False):                            # not an extend pass (decode / verify / capture)
        pass
    assert held[NEED] == 457.0
    monkeypatch.setitem(pp._PASS, "active", True)            # an inner scope inside a running pass
    with pp.pass_scope(64, True):
        pass
    assert held[NEED] == 457.0


def test_the_switch_keeps_the_old_behaviour(ledger, monkeypatch):
    held, _events = ledger
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_HOLD_DROP", "0")
    with pp.pass_scope(64, True):
        pass
    assert held[NEED] == 457.0



def _holder(key, cap, row_bytes, in_pool=False):
    h = kvs.StageHolder(key)
    h.k = h.v = object()
    h.cap, h.row_bytes, h.in_pool = cap, row_bytes, in_pool
    kvs._HOLD[key] = h
    return h


def test_the_persistent_kv_staging_is_booked_on_its_own_and_follows_the_free(ledger):
    held, _events = ledger
    h = _holder(("cuda", 0, 1), cap=300 * 1024, row_bytes=512)            # 2 x 300k x 512 B = 300 MiB K + V kept between two passes of one prompt
    _holder(("cuda", 0, 2), cap=100 * 1024, row_bytes=512, in_pool=True)  # inside the kept pass pool: booked there already
    with pp.pass_scope(64, True):
        pass
    assert NEED not in held and held[kvs.KV_LEDGER_SCOPE] == pytest.approx(300.0)
    kvs._free(h, "prompt end: test")
    assert kvs.KV_LEDGER_SCOPE not in held


def test_review_c1_the_kv_scope_does_not_lower_the_chunk_fit_ceiling():
    """Review C-1: the next pass of the same prompt prices the held non-pool pair in full (``_held_credit`` credits in-pool holders only) -- booked as a
    scope it must not ALSO come off ``hard_room_mib`` (CHUNK-FIT's ledger ceiling), or the chunk narrows by up to the staging capacity (~1 GB at 1M)."""
    assert kvs.KV_LEDGER_SCOPE == fvl.KV_STAGING_HELD_SCOPE
    booking = fvl.CardBooking(card=0, role="host", total_mib=32607, user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0,
                              remainder_note="")
    led = fvl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=booking, async_io=False)
    led.book("experts", 30000.0, "load")
    led.hold(pp.LEDGER_CHUNK, 457.0, lent=True)
    before = led.hard_room_mib(pp.LEDGER_CHUNK)
    led.hold(kvs.KV_LEDGER_SCOPE, 300.0, lent=True)        # ledger_kv_live of a non-pool pair between two passes
    assert led.hard_room_mib(pp.LEDGER_CHUNK) == pytest.approx(before)
    led.hold("some other lent use", 100.0, lent=True)      # any other scope still lowers it (the exception is exactly the KV scope)
    assert led.hard_room_mib(pp.LEDGER_CHUNK) == pytest.approx(before - 100.0)


def test_the_switch_is_registered_default_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_CHUNK_HOLD_DROP.get()) is True
