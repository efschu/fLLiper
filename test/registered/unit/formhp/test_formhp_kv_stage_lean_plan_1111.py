# SPDX-License-Identifier: Apache-2.0
"""formhp-kv-stage-lean-1111 (hard): the boot plan books the
START stage only -- the QSA index keys grow by use at run time (the lean stage machine), nothing is booked up to the top. CPU only.

Pinned:
  * the switch truth table: FLLIPER_FORMHP_KV_STAGE_LEAN default ON; on()/active() (the fixed-top form) are False under lean,
    lean_active() needs the switch AND a live KVSTREAM plan; LEAN=0 restores the fixed form exactly;
  * The boot books the start stage only: external partner cards + streamed K/V, lean on: kv_top_booking == (0, 0, named),
    kv_top_booked_bytes == 0, kv_top_tokens None, context_tokens == the start stage, no "FORMHP-PLAN kv-top" note -- and the plan is
    byte-identical to the LEAN=0 + KV_TOP_AT_PLAN=0 boot (slots, tables, notes, posts);
  * LEAN=0: the top booking of formhp-kvtop-plan-1106 is back (bytes, slots moved to the external tiers);
  * folded_top_form never folds under lean (the lean machine needs the full ladder); a booked top is named in off_why;
  * say_lean once per process (ON line + the named OFF line), note_lean counters (grow / shrink / held, the held line rate-limited);
  * mutants: the lean branch of kv_top_booking removed -> the top is booked (red against the Pflicht); on() without the lean check ->
    the fixed form would run under lean (red against the truth table).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.formhp_plan import FormHPPosts  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ARMED = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}
CARDS = ("name=3080a,prefill=1;name=3080b,prefill=1;"
         "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
         "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")
CELL = 768                # the streamed cell: 12 attention layers x the index keys (boot 1106_214156 plan line)
RING = 1253007360          # its resident ring (same line)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k, v in ARMED.items():
        monkeypatch.setenv(k, v)
    for e in (fc.KV_TOP_AT_PLAN_ENV, kss.ENV, kss.LEAN_ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setattr(ks, "_PLAN", None)
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()
    yield
    kss.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.set_plan_top(None)
    fe.reset_for_tests()


def _streamed(monkeypatch, on=True):
    """The measured posts as a KVSTREAM boot has them (the index-key cell + the resident ring)."""
    if not on:
        return
    orig = FormHPPosts.measured_formb

    def measured(cls, *a, **k):
        return dataclasses.replace(orig(*a, **k), kv_bytes_per_token=CELL, kv_ring_bytes=RING)

    monkeypatch.setattr(FormHPPosts, "measured_formb", classmethod(measured))


def _boot(external=2):
    if external:
        ext = topo.external_cards(2)
        return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                                prefill_mirror=fc._mirror_cards(3, ext)))
    return fc.solve_boot_plan(fc.BootInputs((32607, 20480, 20480), host_only_heads=True))


def _slots(boot):
    t = boot.tables
    return tuple(int(t.capacity.get(k, 0)) for k in sorted(t.capacity))


def _same(a, b):
    assert _slots(a) == _slots(b)
    for f in ("tier_of", "slot_of", "cpu_row"):
        assert np.array_equal(np.asarray(getattr(a.tables, f)), np.asarray(getattr(b.tables, f))), f
    assert a.notes == b.notes
    assert a.plan.posts == b.plan.posts
    assert a.kv_top_tokens is None and b.kv_top_tokens is None


# ------------------------------------------------------------------------------------------------------------------------------ the switch
def test_switch_truth_table(monkeypatch):
    # default: lean ON, the fixed-top form OFF even with a live KVSTREAM plan
    assert kss.lean_on() is True and kss.on() is False
    assert kss.lean_active() is False and kss.active() is False      # no live plan yet
    monkeypatch.setattr(ks, "_PLAN", object())
    kss.reset_for_tests()
    assert kss.lean_active() is True and kss.active() is False
    # LEAN=0: the fixed-top form as before (23e70c1cf9 / 44118a23e5)
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    kss.reset_for_tests()
    assert kss.lean_on() is False and kss.on() is True
    assert kss.lean_active() is False and kss.active() is True
    # LEAN=0 + FIXED=0: the full old stage machine (KV-DOWN/BACK), neither lean nor fixed
    monkeypatch.setenv(kss.ENV, "0")
    kss.reset_for_tests()
    assert kss.on() is False and kss.active() is False and kss.lean_active() is False
    # lean ON wins over FIXED=0 as well (the lean machine is the default, FIXED only gates the fixed-top fallback)
    monkeypatch.delenv(kss.LEAN_ENV)
    kss.reset_for_tests()
    assert kss.lean_on() is True and kss.on() is False and kss.lean_active() is True


def test_mutant_on_without_the_lean_check_is_red(monkeypatch):
    """Mutant: on() no longer asks lean_on() -- with lean ON and a live plan the fixed form would run (the truth table forbids it)."""
    monkeypatch.setattr(ks, "_PLAN", object())
    monkeypatch.setattr(kss, "on", lambda: True)
    assert kss.active() is True                       # the forbidden state: fixed top under lean
    assert kss.lean_active() is True                  # both forms claim the tick -- the truth table test above goes red on this


# ------------------------------------------------------------------------------------------------------------------------------ the boot booking
def test_boot_books_the_start_stage_only(monkeypatch):
    """PFLICHT: external partner cards + streamed K/V, lean default ON -- the plan books the START stage, nothing up to the top."""
    _streamed(monkeypatch)
    start, top = int(ke.stage_tokens()[0]), int(ke.stage_tokens()[-1])
    posts = dataclasses.replace(FormHPPosts.measured_formb(mtp_gib=2.51), kv_bytes_per_token=CELL, kv_ring_bytes=RING,
                                context_tokens=start)
    inp = fc.BootInputs(budgets_mib=(40000, 20480, 20480, 16384, 16384), external_cards=2)
    b, t, why = fc.kv_top_booking(inp, posts, start)
    assert (b, t) == (0, 0) and kss.LEAN_ENV in why
    boot = _boot()
    assert boot.kv_top_tokens is None and boot.plan.posts.kv_top_booked_bytes == 0
    assert boot.plan.posts.context_tokens == start
    assert not any(n.startswith("FORMHP-PLAN kv-top") for n in boot.notes)
    assert "up to the top stage booked at once" not in boot.plan.report()
    # byte-identical to the explicit start-stage booking of the LEAN=0 fallback
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    kss.reset_for_tests()
    off = _boot()
    _same(boot, off)


def test_lean_off_restores_the_top_booking(monkeypatch):
    _streamed(monkeypatch)
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    kss.reset_for_tests()
    on = _boot()
    top, start = int(ke.stage_tokens()[-1]), int(ke.stage_tokens()[0])
    assert on.kv_top_tokens == top
    assert abs(int(on.plan.posts.kv_top_booked_bytes) - CELL * (top - start)) <= 1
    assert any(n.startswith("FORMHP-PLAN kv-top ON") for n in on.notes)
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    off = _boot()
    assert off.kv_top_tokens is None and off.plan.posts.kv_top_booked_bytes == 0
    assert on.tables.capacity[0] < off.tables.capacity[0]          # the booking costs host slots (the external tiers take them)


def test_mutant_lean_branch_removed_books_the_top(monkeypatch):
    """Mutant: the lean branch of kv_top_booking is gone (lean_on read as False) -- the top is booked although lean is ON.
    The Pflicht test above goes red on exactly this state (bytes != 0, kv_top_tokens != None, slots moved)."""
    _streamed(monkeypatch)
    monkeypatch.setattr(kss, "lean_on", lambda: False)
    boot = _boot()
    top = int(ke.stage_tokens()[-1])
    assert boot.kv_top_tokens == top and boot.plan.posts.kv_top_booked_bytes > 0
    assert any(n.startswith("FORMHP-PLAN kv-top ON") for n in boot.notes)


def test_no_external_cards_never_books(monkeypatch):
    _streamed(monkeypatch)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "0")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "")
    boot = _boot(external=0)
    assert boot.kv_top_tokens is None and boot.plan.posts.kv_top_booked_bytes == 0


# ------------------------------------------------------------------------------------------------------------------------------ the folded form
def test_folded_top_form_never_folds_under_lean(monkeypatch):
    top = int(ke.stage_tokens()[-1])
    ke.set_plan_top(top)
    ke.set_boot_tokens(top + 100000)
    assert ke.folded_top_form(None) is None
    why = ke._PLAN_TOP["off_why"]
    assert why and kss.LEAN_ENV in why and "full ladder" in why
    sentinel = object()
    assert ke.folded_top_form(sentinel) is sentinel               # a real form is never replaced
    # LEAN=0 + a live fixed form: the one-stage form of formhp-kvtop-plan-1106 is back
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    kss.reset_for_tests()
    monkeypatch.setattr(kss, "active", lambda: True)
    f = ke.folded_top_form(None)
    assert f is not None and tuple(f.tokens) == (top,) and f.by_demand


# ------------------------------------------------------------------------------------------------------------------------------ lines and counters
class _Kv:
    def mapped(self, tokens):
        return int(tokens) * CELL


def test_say_lean_once_per_process(monkeypatch, caplog):
    ex = types.SimpleNamespace(tokens=4096, boot_tokens=4096, kv=_Kv())
    stages = (4096, 65536, 131072)
    with caplog.at_level(logging.INFO):
        kss.say_lean(ex, stages)
        kss.say_lean(ex, stages)
    msgs = [r.getMessage() for r in caplog.records]
    on_lines = [m for m in msgs if m.startswith(kss.LEAN_MARK + " ON")]
    off_lines = [m for m in msgs if m.startswith(kss.OFF_MARK + ":")]
    assert len(on_lines) == 1 and len(off_lines) == 1
    assert "START stage 4096 tokens only" in on_lines[0]
    assert "ladder 4096->131072" in on_lines[0] and "async floor" in on_lines[0]
    assert kss.LEAN_ENV in off_lines[0] and "no KV-BACK move" in off_lines[0]
    assert kss.stats()["lean_said"] is True
    kss.reset_for_tests()
    assert kss.stats()["lean_said"] is False


def test_note_lean_counters_and_rate_limited_held_line(caplog):
    kss.note_lean("lean_grow")
    kss.note_lean("lean_shrink")
    kss.note_lean("lean_shrink")
    kss.note_lean("not_a_kind")
    s = kss.stats()
    assert (s["lean_grow"], s["lean_shrink"], s["lean_held"]) == (1, 2, 0)
    with caplog.at_level(logging.INFO):
        for _ in range(20):
            kss.note_lean("lean_held")
    held = [r for r in caplog.records if r.getMessage().startswith(kss.LEAN_MARK + " held")]
    assert len(held) == 9                           # the file's rate limit: n <= 8 then powers of two (1..8, 16), not 20 lines
    assert kss.stats()["lean_held"] == 20
    kss.reset_for_tests()
    s = kss.stats()
    assert (s["lean_grow"], s["lean_shrink"], s["lean_held"]) == (0, 0, 0)
