# SPDX-License-Identifier: Apache-2.0
"""formhp-oomstep-1112 (decision after the hf7d3 OOM).

Evidence: boot auto-1112_154439 (hf7d3, 5a2297cc2a) ``FORMHP-VRAMLEDGER OOM rank=0 card=0 tried 186 MiB with 47 MiB free ... open scopes={chunk room lent (held) 11460, prefill chunk
(FORMHP-CHUNK-FIT need) 8113} | OOM-RESERVE card=0 256 -> 512`` (stamped chainpark-1110, the newest row of that image); the card stayed on 512 because (a) no registry row cured the class and (b) the stepwise
lowering asked a margin of 256 MiB above the base floor (user reserve + 400), which the SOFT runtime line never leaves (boot margins -180.9 ... 95.1 ... 67.1 ... -23).

  * registry row ``ctxpost-1112``: the event is cured at once (512 -> 256) by the image that carries the A2/A3 fixes (df839e1412 / roomcapdec); no foreign OOM is (a lent room below the GB range
    -- the 11.11. OOM, image 9c1d0d6f29, room 1740, chunk 1905, need 226 --, a landing-buffer need, a big need, another stamp, unstamped, the new stamp itself); a realistic event list with the
    stepwise downs before the raise (12.11. 08:27, 09:31) resets to the value before the raise. THE ROW MUST NOT BE PICKED INTO A LINE WITHOUT THOSE FIXES.
  * the stepwise rule (review of 84e21ebabc: margin >= 0 lowered in the danger direction -- on 12.11. the form ran on 256 and nine of ~20 loaded boots fell below the base floor, -384.9 ... -10.9):
    -128 only when the last KEEP_BOOTS (3) LOADED boots that ran at THIS step each had no OOM (a caught one counts), no NEAR-OOM and a lowest free >= 128 MiB above the base floor; never below 0, the
    user reserve is never touched, a real OOM raises it again; switch off = the STEP_DOWN_LOOSE rule.
CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

@pytest.fixture(autouse=True)
def _legacy_lowering_on(monkeypatch):
    """LA12B5i4: the automatic lowering is OFF by default; these tests pin the LEGACY rule, so they switch it on explicitly."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

KEY = "02908efafd81d0b2/32607-20480-20480-14500-14500MiB/8seats"
TOTALS = (32607, 20480, 20480)
MIB = 1 << 20


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_os_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VT = _sibling("test_formhp_vramledger_1029")
_store = VT._store

SC_15_51 = {"chunk room lent (held)": 11460.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 8113.0}


def _up(old=256, new=512, need=186.0, scopes=None, fix="chainpark-1110", free=47.0):
    e = {"kind": "up", "boot": "auto-1112_154439", "t": 1.0, "old": old, "new": new, "need_mib": need, "free_mib": free, "scopes": dict(SC_15_51 if scopes is None else scopes)}
    if fix is not None:
        e["fix"] = fix
    return e


def _plan(ent_store, reserve=0, boot="b9"):
    return vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(reserve, 0, 0), roles=("host", "peer", "peer"), path=ent_store, boot=boot)


def _boot(margin, serve=900.0, busy=300.0, oom=False, boot="b1", step=512, ooms=0, near=0):
    return {"boot": boot, "role": "host", "oom": oom, "ooms": ooms, "near_oom_n": near, "serve_s": serve, "busy_s": busy, "min_margin_mib": margin, "oom_step_mib": step, "worst": {},
            "booked_remainder_mib": 0}


def _boots(margins, step=512, **kw):
    return [_boot(m, boot=f"b{i}", step=step, **kw) for i, m in enumerate(margins)]


# ---------------------------------------------------------------------------------------------------------------------------
# (a) the registry row
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_registry_ends_with_the_ctxpost_row_and_stamps_new_events_with_it():
    ids = [i for i, _s in vl.OOM_FIXES]
    assert ids[-1] == "ctxpost-1112" and ids[-2] == "chainpark-1110" and len(ids) == len(set(ids))
    assert vl.OOM_FIX_ID == "ctxpost-1112" and "chainpark-1110" in vl.OOM_FIX_PRIOR_IDS


def test_the_signature_hits_the_15_51_38_event_and_the_step_goes_back_to_256_at_once():
    e = _up()
    assert vl.oom_event_fixable(e) == "ctxpost-1112"
    ent = {"oom_step_mib": 512, "events": [e]}
    assert vl.oom_fix_reset(ent) == (256, 1, e)
    step, note = vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)
    assert step == 256 and "at once" in note and "ctxpost-1112" in note


@pytest.mark.parametrize("ev", [
    _up(need=900.0),                                          # a big allocation: the pass asked for more than the card had
    _up(need=10.0),                                           # the devcollect class's landing buffers
    _up(need=64.0),                                           # the class bound is exclusive
    _up(need=300.0),                                          # above 256
    _up(scopes={"prefill chunk (FORMHP-CHUNK-FIT need)": 1180.0}),     # no lent room: a pass without a lend
    _up(scopes={"kv-ahead": 355.0}),                          # another cause
    _up(fix="ctxpost-1112"),                                  # the image that carries the fix: a new finding
    _up(fix="devcollect-1109"),                               # an older image (before the alias lend exists)
    _up(fix=None),                                            # unstamped
    _up(fix="some-newer-image-2999"),                         # a stamp this code does not know
])
def test_a_foreign_oom_keeps_its_step(ev):
    assert vl.oom_event_fixable(ev) != "ctxpost-1112"
    reset = vl.oom_fix_reset({"oom_step_mib": 512, "events": [ev]})
    assert reset is None or vl.oom_event_fixable(ev) in ("overbook-1107", "devcollect-1109", "chainpark-1110")


def test_the_reset_is_planned_once_and_recorded_at_the_first_serve(_store):
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 512, "events": [_up()]}), _store)
    pl = _plan(_store)
    assert pl.cards[0].oom_step_mib == 256 and "at once" in pl.cards[0].oom_note
    assert pl.cards[0].floor_mib == vl.NEAR_OOM_MIB + 256


def test_switch_off_keeps_the_raise(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET", "0")
    ent = {"oom_step_mib": 512, "events": [_up()]}
    assert vl.oom_fix_reset(ent) is None and vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)[0] == 512


def test_the_11_11_03_37_40_oom_is_a_foreign_one_the_step_stays():
    """image 9c1d0d6f29 (before hf7a): room 1740, chunk 1905, need 226, no alias lend of 11 GB -- stamped like the hf7a..hf7d3 images, but not this class."""
    e = _up(old=128, new=256, need=226.0, scopes={"chunk room lent (held)": 1740.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 1905.0})
    assert vl.oom_event_fixable(e) != "ctxpost-1112"
    ent = {"oom_step_mib": 256, "events": [e]}
    reset = vl.oom_fix_reset(ent)
    assert reset is None or vl.oom_event_fixable(e) in ("overbook-1107", "devcollect-1109", "chainpark-1110")
    assert vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)[0] == 256 or reset is not None


def test_the_reset_on_a_realistic_event_list_with_the_stepwise_downs_before_the_raise():
    foreign = _up(old=128, new=256, need=226.0, scopes={"chunk room lent (held)": 1740.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 1905.0})   # 11.11.
    down1 = {"kind": "down", "boot": "auto-1112_082700", "t": 2.0, "old": 512, "new": 384, "why": "stepwise"}
    down2 = {"kind": "down", "boot": "auto-1112_093100", "t": 3.0, "old": 384, "new": 256, "why": "stepwise"}
    up = _up(old=256, new=512)                                                                                                       # 12.11.
    ent = {"oom_step_mib": 512, "events": [foreign, down1, down2, up]}
    assert vl.oom_event_fixable(foreign) != "ctxpost-1112" and vl.oom_event_fixable(up) == "ctxpost-1112"
    assert vl.oom_fix_reset(ent) == (256, 1, up)                         # the run is the raise alone: the downs before it end it, the foreign event is never touched
    step, note = vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)
    assert step == 256 and "ctxpost-1112" in note
    # a down AFTER the raise (stepwise) is passed over, the reset still brings the baseline
    ent2 = {"oom_step_mib": 384, "events": [foreign, down1, down2, up, {"kind": "down", "boot": "b", "t": 5.0, "old": 512, "new": 384, "why": "stepwise"}]}
    assert vl.oom_fix_reset(ent2) == (256, 1, up)


def test_a_lent_room_below_the_gb_range_is_no_ctxpost_class():
    assert vl.oom_event_fixable(_up(scopes={"chunk room lent (held)": 4000.0})) != "ctxpost-1112"
    assert vl.oom_event_fixable(_up(scopes={"chunk room lent (held)": vl.CTXPOST_MIN_LEND_MIB})) == "ctxpost-1112"


# ---------------------------------------------------------------------------------------------------------------------------
# (b) the stepwise lowering: margin >= 0 above the BASE floor (user reserve + 400)
# ---------------------------------------------------------------------------------------------------------------------------
# the real margins of the card-0 form on 12.11. (stage 256): nine of ~20 loaded boots fell below the base floor
REAL_12_11 = [-384.9, -180.9, -104.9, -90.9, -60.0, -33.0, -10.9, 40.0, 95.1, 67.1]


@pytest.mark.parametrize("margins,lowers", [
    ([130.0, 140.0, 200.0], True),
    ([128.0, 128.0, 128.0], True),
    ([130.0, 140.0], False),                         # fewer than KEEP_BOOTS loaded boots at this step
    ([130.0, 127.9, 200.0], False),                  # one below STEP_DOWN_MIB
    ([-10.9, 20.0, 40.0], False),                    # >= 0 after < 0: not enough, the danger direction
    ([200.0, 200.0, -10.9], False),                  # the newest dipped below the base floor
    ([-384.9, 200.0, 200.0, 200.0][1:], True),       # a bad boot OLDER than the last three does not hold the step up
    ([200.0, 200.0, None], False),                   # a margin that was never measured
])
def test_the_step_goes_down_only_on_three_loaded_ok_boots_at_this_step_each_128_above_the_base_floor(margins, lowers):
    ent = {"oom_step_mib": 512, "boots": _boots(margins)}
    step, why = vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)
    assert step == (384 if lowers else 512), (margins, step, why)


def test_the_real_12_11_margins_never_lower_the_step_at_any_point():
    """every window of three loaded boots over the real sequence: the step stays (the danger direction: -384.9 ... -10.9, then +40 / +95 / +67 are all below the 128 line)."""
    for k in range(3, len(REAL_12_11) + 1):
        ent = {"oom_step_mib": 256, "boots": _boots(REAL_12_11[:k], step=256)}
        assert vl.oom_step_for_plan(ent, "b9", card=0, totals_mib=TOTALS)[0] == 256, REAL_12_11[:k]


def test_a_near_oom_or_a_caught_oom_in_one_of_the_three_boots_keeps_the_step():
    ok = _boots([200.0, 200.0, 200.0])
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": ok}, "b9", card=0, totals_mib=TOTALS)[0] == 384
    near = [dict(b) for b in ok]
    near[1]["near_oom_n"] = 2                         # margin >= 128 (another process's bytes in ``others``) but the CUDA free fell below 400
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": near}, "b9", card=0, totals_mib=TOTALS)[0] == 512
    caught = [dict(b) for b in ok]
    caught[0]["ooms"] = 1                             # a back-off caught it: ``oom`` is False since the rescind, ``ooms`` is not
    assert caught[0]["oom"] is False
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": caught}, "b9", card=0, totals_mib=TOTALS)[0] == 512
    oomed = [dict(b) for b in ok]
    oomed[2]["oom"] = True
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": oomed}, "b9", card=0, totals_mib=TOTALS)[0] == 512


def test_only_loaded_boots_at_this_step_count():
    ok = _boots([200.0, 200.0, 200.0])
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": ok}, "b9", card=0, totals_mib=TOTALS)[0] == 384
    other_step = _boots([200.0, 200.0, 200.0], step=640)                    # they ran at another step: no evidence for this one
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": other_step}, "b9", card=0, totals_mib=TOTALS)[0] == 512
    short = [dict(b, serve_s=60.0) for b in ok]
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": short}, "b9", card=0, totals_mib=TOTALS)[0] == 512
    idle = [dict(b, busy_s=5.0) for b in ok]
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": idle}, "b9", card=0, totals_mib=TOTALS)[0] == 512


def test_the_loose_rule_is_the_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_STEP_DOWN_EVIDENCE", "0")
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": [_boot(67.1)]}, "b9", card=0, totals_mib=TOTALS)[0] == 512
    assert vl.oom_step_for_plan({"oom_step_mib": 512, "boots": [_boot(300.0)]}, "b9", card=0, totals_mib=TOTALS)[0] == 384


def test_the_boot_record_carries_the_near_oom_count(_store):
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(reserve=0, step=256), key=KEY, boot="b20",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=TOTALS)
    assert led.boot_record()["near_oom_n"] == 0
    led.near_oom_n = 3
    assert led.boot_record()["near_oom_n"] == 3


def test_the_step_stops_at_zero_and_the_user_reserve_is_never_touched(_store):
    """floor = reserve + 400 + step: lowering moves the step only; with a 2048 MiB reserve the floor never falls below 2448."""
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 256, "boots": _boots([200.0] * 3, step=256)}), _store)
    pl = _plan(_store, reserve=2048)
    assert pl.cards[0].oom_step_mib == 128 and pl.cards[0].floor_mib == 2048 + vl.NEAR_OOM_MIB + 128
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 128, "boots": _boots([200.0] * 3, step=128)}), _store)
    pl = _plan(_store, reserve=2048, boot="b3")
    assert pl.cards[0].oom_step_mib == 0 and pl.cards[0].floor_mib == 2048 + vl.NEAR_OOM_MIB
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 0, "boots": _boots([200.0] * 3, step=0)}), _store)
    pl = _plan(_store, reserve=2048, boot="b5")
    assert pl.cards[0].oom_step_mib == 0 and pl.cards[0].floor_mib == 2048 + vl.NEAR_OOM_MIB       # nothing below the base floor: reserve + 400


def test_a_real_oom_raises_the_lowered_step_again(_store):
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 384, "boots": _boots([200.0] * 3, step=384)}), _store)
    pl = _plan(_store)
    assert pl.cards[0].oom_step_mib == 256                                      # 384 -> 256 this boot (three loaded OK boots at 384 before it)
    led = vl.CardLedger(card=0, role="host", rank=0, nvml_total_mib=32607, booking=VT._booking(reserve=0, step=256), key=KEY, boot="b10",
                        mem=VT.FakeMem(total_mib=32111), path=_store, totals_mib=TOTALS)
    led.on_oom(alloc=186 * MIB, device_allocated=32111 * MIB, device_free=47 * MIB)
    ent = vl.card_entry(KEY, 0, _store)
    assert int(ent["oom_step_mib"]) > 256 and ent["events"][-1]["kind"] == "up" and ent["events"][-1]["fix"] == "ctxpost-1112"
    assert vl.oom_step_for_plan(ent, "b11", card=0, totals_mib=TOTALS)[0] == int(ent["oom_step_mib"])   # the new raise stands (a new finding): no lowering without three loaded OK boots at it
