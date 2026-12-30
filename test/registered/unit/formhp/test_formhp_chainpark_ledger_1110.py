# SPDX-License-Identifier: Apache-2.0
"""formhp-chainpark-1110: the registry row ``chainpark-1110`` of the VRAM ledger (OOM_FIXES) -- the 10.11. OOM of card 0 goes back AT ONCE at the
first arming of the image that carries the fix. CPU only, one file, plain pytest, never -n.

Evidence: boot auto-1110_005848 (rev 5d7fa924a, form key 02908efafd81d0b2/32607-20480-20480-15000-15000MiB/8seats) "tried 256 MiB with 81 MiB free ... open
scopes={chunk room lent (held) 318} | OOM-RESERVE card=0 0 -> 256", event stamped ``devcollect-1109`` (the newest registry row of that image).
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

KEY = "02908efafd81d0b2/32607-20480-20480-15000-15000MiB/8seats"
TOTALS = (32607, 20480, 20480)


@pytest.fixture(autouse=True)
def _the_learned_step(monkeypatch):
    """The learned OOM step and its lowering are off since 14.11.2026 (26a485862e, de8779cb17: an OOM is a missing booking, not a reserve to be raised); this file holds what the two switches bring back."""
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_cp_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VT = _sibling("test_formhp_vramledger_1029")
_store = VT._store

SC_7XC3 = {"chunk room lent (held)": 318.0}


def _oom(old=0, new=256, need=256.0, scopes=None, fix="devcollect-1109", free=81.0, boot="auto-1110_005848"):
    e = {"kind": "up", "boot": boot, "t": 1.0, "old": old, "new": new, "need_mib": need, "free_mib": free, "scopes": dict(SC_7XC3 if scopes is None else scopes)}
    if fix is not None:
        e["fix"] = fix
    return e


def _plan_step(ent, boot="b9"):
    return vl.oom_step_for_plan(ent, boot, card=0, totals_mib=TOTALS)


def test_the_registry_has_the_chainpark_row_before_the_ctxpost_row():
    ids = [i for i, _s in vl.OOM_FIXES]
    assert ids[-4:] == ["overbook-1107", "devcollect-1109", "chainpark-1110", "ctxpost-1112"] and len(ids) == len(set(ids))
    assert vl.OOM_FIX_ID == "ctxpost-1112" and "chainpark-1110" in vl.OOM_FIX_PRIOR_IDS and "devcollect-1109" in vl.OOM_FIX_PRIOR_IDS


def test_the_signature_hits_the_7xc3_event_and_the_step_goes_back_to_0_at_once():
    e = _oom()
    assert vl.oom_event_fixable(e) == "chainpark-1110"
    ent = {"oom_step_mib": 256, "events": [e]}
    assert vl.oom_fix_reset(ent) == (0, 1, e)
    step, note = _plan_step(ent)
    assert step == 0 and "at once" in note and "chainpark-1110" in note


@pytest.mark.parametrize("ev", [
    _oom(need=900.0),                                   # a big allocation: the pass asked for more than the card had
    _oom(need=10.0),                                    # the devcollect class's landing buffers
    _oom(scopes={"prefill chunk (FORMHP-CHUNK-FIT need)": 1180.0}),   # no room lent
    _oom(scopes={"kv-ahead": 355.0}),                   # another cause
    _oom(fix="overbook-1107", need=48.0, scopes={"chunk room lent": 2048.0, "prefill chunk (FORMHP-CHUNK-FIT need)": 1731.0}),   # 08.11., an older stamp
    _oom(fix=None),                                     # unstamped
    _oom(fix="ctxpost-1112"),                           # the image that carries the newest fix: a new finding
    _oom(fix="some-newer-image-2999"),                  # a stamp this code does not know
])
def test_a_foreign_oom_keeps_its_step(ev):
    """None of these is the chainpark class. (The unstamped / older-stamp devcollect-like ones may be another registry row's business: not asserted here.)"""
    ent = {"oom_step_mib": 256, "events": [ev]}
    assert vl.oom_event_fixable(ev) != "chainpark-1110"
    reset = vl.oom_fix_reset(ent)
    assert reset is None or reset[0] == 0 and vl.oom_event_fixable(ev) in ("overbook-1107", "devcollect-1109")
    if reset is None:
        assert _plan_step(ent)[0] == 256


def test_the_switch_off_is_the_stepwise_rule_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_OOM_FIX_RESET", "0")
    ent = {"oom_step_mib": 256, "events": [_oom()]}
    assert vl.oom_fix_reset(ent) is None and _plan_step(ent)[0] == 256


def test_only_card_0_of_this_form_goes_back_other_card_and_other_form_stay(_store):
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 256, "events": [_oom()]}), _store)
    other_card = {"oom_step_mib": 256, "events": [_oom(scopes={"kv-ahead": 355.0})]}
    vl.update_card(KEY, 1, lambda e: e.update(other_card), _store)
    other_form = "02908efafd81d0b2/32607-20480-20480-14500-14500MiB/6seats"
    vl.update_card(other_form, 0, lambda e: e.update({"oom_step_mib": 128, "events": [_oom(old=0, new=128, scopes={"kv-ahead": 99.0})]}), _store)
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    assert pl.cards[0].oom_step_mib == 0 and "at once" in pl.cards[0].oom_note
    assert pl.cards[0].floor_mib == vl.NEAR_OOM_MIB, "floor 656 -> 400: the step is the only post that moves"
    assert pl.cards[1].oom_step_mib == 256
    pl2 = vl.plan_ledger(key=other_form, totals_mib=TOTALS, user_reserve_mib=(0, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    assert pl2.cards[0].oom_step_mib == 128


def test_the_user_reserve_stays_the_floor(_store):
    vl.update_card(KEY, 0, lambda e: e.update({"oom_step_mib": 256, "events": [_oom()]}), _store)
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(2048, 0, 0), roles=("host", "peer", "peer"), path=_store, boot="b3")
    assert pl.cards[0].oom_step_mib == 0 and pl.cards[0].floor_mib == 2048 + vl.NEAR_OOM_MIB
