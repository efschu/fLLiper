# SPDX-License-Identifier: Apache-2.0
"""formhp-oomreset-1109: the OOM-reserve steps of a FIXED cause go back AT ONCE,
also when the raises carry a stamp. CPU only, no GPU, one file, plain pytest, never -n.

Evidence (09.11., card 0 = RTX 5090, NVML 32607 MiB, form key 02908efafd81d0b2/32607-20480-20480-14500-14500MiB/6seats):
  * boot auto-1109_122929 (rev 058c832b1) "OOM rank=0 card=0 tried 10 MiB with 11 MiB free ... open scopes={prefill chunk (FORMHP-CHUNK-FIT need) 1180}
    | OOM-RESERVE card=0 128 -> 256";
  * boot auto-1109_124722 (rev 058c832b1) "tried 10 MiB with 1 MiB free ... {kept pass pool (FORMHP-PFPOOL) 868, prefill chunk (FORMHP-CHUNK-FIT need) 862}
    | 256 -> 384"; both events stamped ``overbook-1107`` (the stamp of that image), room lent 0 (so not the overbook signature);
  * cause: record_stream in the device collect under the pool route (fix df972e654, ed515ca69, 7c97db644 -- in 696afd444, not in 058c832b1);
  * boot auto-1109_142620 (rev 696afd444) lowered 384 -> 256 stepwise (a plain "down" event after the raises) -- the old reset rule never saw the raises.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
KEY = "02908efafd81d0b2/32607-20480-20480-14500-14500MiB/6seats"
TOTALS = (32607, 20480, 20480)
OLD_STAMP = "overbook-1107"


@pytest.fixture(autouse=True)
def _the_learned_step(monkeypatch):
    """The learned OOM step and its lowering are off since 14.11.2026 (26a485862e, de8779cb17: an OOM is a missing booking, not a reserve to be raised); this file holds what the two switches bring back."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


def test_by_default_no_card_learns_a_step_and_none_is_lowered(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER")
    assert not vl.auto_on() and not vl.lowering_on() and all(vl.no_auto_card(c) for c in (0, 1, 2, None))


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_or_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VT = _sibling("test_formhp_vramledger_1029")   # FakeMem / _store
_store = VT._store

_SC_A = {"prefill chunk (FORMHP-CHUNK-FIT need)": 1180.0}
_SC_B = {"kept pass pool (FORMHP-PFPOOL)": 868.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 862.0}


def _up(old, new, boot, scopes, fix=OLD_STAMP, need=10.0, t=1.0):
    e = {"kind": "up", "boot": boot, "t": t, "old": old, "new": new, "need_mib": need, "free_mib": 1.0, "scopes": scopes}
    if fix is not None:
        e["fix"] = fix
    return e


def _today(step=384, trailing_down=False, fix=OLD_STAMP):
    """The store of 09.11.: 256 -> 128 stepwise at 12:37, then the two raises of 12:45 / 12:52, (optionally) 384 -> 256 stepwise at 14:29."""
    ev = [{"kind": "down", "boot": "auto-1109_122929", "t": 0.5, "old": 256, "new": 128, "why": "stepwise"},
          _up(128, 256, "auto-1109_122929", _SC_A, fix=fix, t=1.0),
          _up(256, 384, "auto-1109_124722", _SC_B, fix=fix, t=2.0)]
    if trailing_down:
        ev.append({"kind": "down", "boot": "auto-1109_142620", "t": 3.0, "old": 384, "new": 256, "why": "stepwise"})
    return {"oom_step_mib": step, "events": ev}


def _plan_step(ent, boot="b9"):
    return vl.oom_step_for_plan(ent, boot, card=0, totals_mib=TOTALS)


# ---------------------------------------------------------------------------------------------------------------------------
# 1. the stamp of the raises: one registry, derived stamp
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_registry_derives_the_stamp_and_the_prior_ids():
    ids = [i for i, _sig in vl.OOM_FIXES]
    assert len(ids) == len(set(ids)) and ids[0] == "overbook-1107"
    assert vl.OOM_FIX_ID == ids[-1] == "ctxpost-1112"
    assert vl.OOM_FIX_PRIOR_IDS == tuple(ids[:-1]) and OLD_STAMP in vl.OOM_FIX_PRIOR_IDS


def test_a_raise_stamped_with_the_old_fix_id_is_fixed_by_the_devcollect_row():
    e = _up(128, 256, "b", _SC_A)
    assert vl.oom_event_fixable(e) == "devcollect-1109"


# ---------------------------------------------------------------------------------------------------------------------------
# 2. the 09.11. raises go back at once
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_0911_384_goes_back_to_128_at_once():
    step, note = _plan_step(_today(384))
    assert step == 128 and "at once" in note and "devcollect-1109" in note and "2 raise(s)" in note


def test_repro_0911_256_after_the_stepwise_lowering_goes_back_to_128_at_once():
    """The store as it stands now: 384 -> 256 already happened stepwise (a plain "down" event after the raises)."""
    ent = _today(256, trailing_down=True)
    assert vl.oom_fix_reset(ent) == (128, 2, ent["events"][1])
    step, note = _plan_step(ent)
    assert step == 128 and "at once" in note


def test_without_the_fix_rule_the_same_store_is_only_stepwise(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")   # pins the one-boot stepwise rule (formhp-oomstep-1112: the default is the evidence rule)
    """Reference: the stepwise rule (one step per loaded boot) alone, which is all the old code did for these events (switch off = the old behaviour)."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET", "0")
    ent = _today(384)
    ent["boots"] = [{"boot": "auto-1109_135044", "oom": False, "serve_s": 1798.0, "busy_s": 312.0, "min_margin_mib": 721.0}]
    step, note = _plan_step(ent)
    assert step == 256 and "at once" not in note and "one step down" in note


def test_a_raise_of_the_current_image_stays_stepwise(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")   # pins the one-boot stepwise rule (formhp-oomstep-1112: the default is the evidence rule)
    """An OOM of the image that carries the fix is a new finding: its step stays (a raise stamped with the current id is never fixable)."""
    ent = _today(384, fix=vl.OOM_FIX_ID)
    ent["boots"] = [{"boot": "b8", "oom": False, "serve_s": 1798.0, "busy_s": 312.0, "min_margin_mib": 721.0}]
    assert vl.oom_fix_reset(ent) is None
    step, note = _plan_step(ent)
    assert step == 256 and "at once" not in note and "one step down" in note


def test_an_unknown_stamp_is_never_judged():
    ent = _today(384, fix="some-newer-image-2999")
    assert vl.oom_fix_reset(ent) is None
    assert _plan_step(ent)[0] == 384


def test_only_the_devcollect_signature_is_reset_not_any_prefill_oom():
    """Stamped raise, but a big allocation failed (the pass asked for more than the card had) or no prefill hold was open: no reset."""
    big = {"oom_step_mib": 256, "events": [_up(0, 256, "b1", _SC_A, need=900.0)]}
    nohold = {"oom_step_mib": 256, "events": [_up(0, 256, "b1", {"kv-ahead": 355.0})]}
    assert vl.oom_fix_reset(big) is None and vl.oom_fix_reset(nohold) is None
    assert _plan_step(big)[0] == 256 and _plan_step(nohold)[0] == 256


def test_an_unstamped_raise_is_not_the_devcollect_fault():
    """The device collect with record_stream is from 08.11., the stamp from 07.11.: an unstamped (older) small-need prefill OOM is not reset by it."""
    ent = {"oom_step_mib": 256, "events": [_up(0, 256, "b1", _SC_A, fix=None)]}
    assert vl.oom_event_fixable(ent["events"][0]) is None and vl.oom_fix_reset(ent) is None


def test_a_hand_set_step_and_a_seed_are_never_reset():
    seeded = {"oom_step_mib": 640, "events": [{"kind": "seed", "date": "26.10.", "old": 0, "new": 640}]}
    assert vl.oom_fix_reset(seeded) is None and vl.oom_fix_reset({"oom_step_mib": 256}) is None


def test_the_reset_is_an_event_of_its_own_and_happens_once():
    ent = _today(256, trailing_down=True)
    ent["events"].append({"kind": "down", "boot": "b3", "t": 4.0, "old": 256, "new": 128, "fix_reset": vl.OOM_FIX_ID})
    assert vl.oom_fix_reset(ent) is None            # the reset event ends the run ...
    ent["events"].append({"kind": "down", "boot": "b4", "t": 5.0, "old": 128, "new": 0, "why": "stepwise"})
    assert vl.oom_fix_reset(ent) is None            # ... also behind a later stepwise lowering


def test_a_lowering_before_or_between_raises_ends_the_run():
    """Only plain downs AFTER the newest raise are passed over; the baseline is the old of the first raise of the unbroken tail."""
    ent = {"oom_step_mib": 384, "events": [_up(0, 128, "b0", _SC_A), {"kind": "down", "old": 128, "new": 0}, _up(0, 384, "b1", _SC_B)]}
    assert vl.oom_fix_reset(ent) == (0, 1, ent["events"][2])
    caught = _today(384)
    caught["events"].append({"kind": "caught", "boot": "b5", "t": 9.0, "old": 384, "new": 256})
    assert vl.oom_fix_reset(caught) is None


def test_a_later_registered_fix_makes_the_raises_of_the_current_stamp_eligible(monkeypatch):
    """Generic: the next fix appends ONE row; raises stamped with what was the newest id become eligible with no list to keep by hand."""
    ent = _today(384, fix=vl.OOM_FIX_ID)
    assert vl.oom_fix_reset(ent) is None
    monkeypatch.setattr(vl, "OOM_FIXES", vl.OOM_FIXES + (("next-fix-9999", lambda e: True),))
    assert vl.oom_fix_reset(ent) == (128, 2, ent["events"][1])
    assert _plan_step(ent)[0] == 128


# ---------------------------------------------------------------------------------------------------------------------------
# 3. the limits: user reserve is the floor, near-OOM 400 stays, only the card with the raises goes back
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_user_reserve_and_the_near_oom_line_are_never_undercut(_store):
    vl.update_card(KEY, 0, lambda e: e.update(_today(256, trailing_down=True)), _store)
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(2048, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    c0 = pl.cards[0]
    assert c0.oom_step_mib == 128 and "at once" in c0.oom_note
    assert c0.user_reserve_mib == 2048 and c0.floor_mib == 2048 + vl.NEAR_OOM_MIB + 128
    assert c0.floor_mib >= c0.base_floor_mib >= 2048 + 400
    # the reset never goes below the step the card had before its raises, and not below 0
    zero = {"oom_step_mib": 384, "events": [_up(0, 256, "b1", _SC_A), _up(256, 384, "b2", _SC_B)]}
    assert vl.oom_fix_reset(zero)[0] == 0


def test_only_the_card_with_the_raises_goes_back(_store):
    vl.update_card(KEY, 0, lambda e: e.update(_today(256, trailing_down=True)), _store)
    other = {"oom_step_mib": 256, "events": [_up(0, 256, "b1", {"kv-ahead": 355.0})]}      # card 1: its own raise, another cause
    vl.update_card(KEY, 1, lambda e: e.update(other), _store)
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    seed2 = vl.plan_ledger(key="k-empty", totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3").cards[2]
    assert pl.cards[0].oom_step_mib == 128 and pl.cards[1].oom_step_mib == 256
    assert pl.cards[2].oom_step_mib == seed2.oom_step_mib      # card 2 untouched (the rig's protocol seed, not a raise)


def test_first_serve_writes_the_reset_to_the_store_once(_store):
    vl.update_card(KEY, 0, lambda e: e.update(_today(256, trailing_down=True)), _store)
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=pl.cards[0], key=KEY, boot="b3",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=TOTALS)
    led._first_serve()
    stored = vl.card_entry(KEY, 0, _store)
    assert stored["oom_step_mib"] == 128
    assert stored["events"][-1]["kind"] == "down" and stored["events"][-1]["fix_reset"] == vl.OOM_FIX_ID
    assert vl.oom_fix_reset(stored) is None
    pl2 = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b4")
    assert pl2.cards[0].oom_step_mib == 128 and "at once" not in pl2.cards[0].oom_note


def test_a_new_oom_event_carries_the_current_stamp(_store):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(), key="k-stamp", boot="b9",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=TOTALS)
    led.on_oom(alloc=10 * MIB, device_allocated=32111 * MIB, device_free=MIB)
    ev = vl.card_entry("k-stamp", 0, _store)["events"][-1]
    assert ev["kind"] == "up" and ev["fix"] == "ctxpost-1112"
    assert vl.oom_event_fixable(ev) is None


# ---------------------------------------------------------------------------------------------------------------------------
# 4. review 09.11.: A1 no room lent, A2 the real store now, H1 raise from the booked step, H2 the rev in the event
# ---------------------------------------------------------------------------------------------------------------------------
def test_a1_the_overbook_class_under_a_stamped_image_is_a_new_finding_not_reset():
    sc_07 = {"chunk room lent (held)": 288.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 2322.0}          # 07.11., need 44
    sc_08 = {"chunk room lent (held)": 2048.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 1731.0}        # 08.11. boot 713bc9d42, need 48
    for need, sc in ((44.0, sc_07), (48.0, sc_08)):
        e = _up(128, 256, "b1", sc, need=need)
        assert vl.oom_event_fixable(e) is None
        ent = {"oom_step_mib": 256, "events": [e]}
        assert vl.oom_fix_reset(ent) is None and _plan_step(ent)[0] == 256 and "at once" not in _plan_step(ent)[1]


def test_a2_the_store_as_it_stands_at_15_01z_is_no_reset():
    """Boot auto-1109_150128 already lowered 256 -> 128 stepwise: two plain downs behind the raises, step 128 = the baseline -> no reset, normal step path."""
    ent = _today(128, trailing_down=True)
    ent["events"].append({"kind": "down", "boot": "auto-1109_150128", "t": 4.0, "old": 256, "new": 128, "why": "stepwise"})
    assert vl.oom_fix_reset(ent) == (128, 2, ent["events"][1])      # the run is found ...
    step, note = _plan_step(ent)
    assert step == 128 and "at once" not in note                   # ... and changes nothing (step > baseline is false)


def test_h1_an_oom_raises_from_the_booked_step_not_the_stored_one(_store):
    """The boot ran on the reset/lowered 128, the store still holds 256 (written at the first serve), the boot dies before: 128 + 128, not 384."""
    vl.update_card("k-h1", 0, lambda e: e.update({"oom_step_mib": 256}), _store)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(step=128), key="k-h1", boot="b9",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=(32607, 20480, 20480))
    led.on_oom(alloc=10 * MIB, device_allocated=32111 * MIB, device_free=MIB)
    ent = vl.card_entry("k-h1", 0, _store)
    assert ent["oom_step_mib"] == 256 and ent["events"][-1]["old"] == 128 and ent["events"][-1]["new"] == 256


def test_h1_a_booking_equal_to_the_store_raises_as_before(_store):
    vl.update_card("k-h1b", 0, lambda e: e.update({"oom_step_mib": 256}), _store)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(step=256), key="k-h1b", boot="b9",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=(32607, 20480, 20480))
    led.on_oom(alloc=10 * MIB, device_allocated=32111 * MIB, device_free=MIB)
    assert vl.card_entry("k-h1b", 0, _store)["oom_step_mib"] == 384


def test_h2_the_up_event_carries_the_image_rev(_store):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(), key="k-h2", boot="b9", rev="abc123def",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=(32607, 20480, 20480))
    led.on_oom(alloc=10 * MIB, device_allocated=32111 * MIB, device_free=MIB)
    assert vl.card_entry("k-h2", 0, _store)["events"][-1]["rev"] == "abc123def"
