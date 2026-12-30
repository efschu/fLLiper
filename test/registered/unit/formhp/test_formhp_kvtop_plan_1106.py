# SPDX-License-Identifier: Apache-2.0
"""formhp-kvtop-plan-1106: with external partner cards the boot plan books the KV up to the top stage at once. CPU only.

Boot 1106_214156 (5 cards, two external partners, cpu_rest=0): ``FORMHP-KVSTREAM-STAGE ON ... +696.0 MiB over the boot stage`` and then
``FORMHP-KVSTREAM-STAGE deferred 92480->1048576`` for the whole boot -- the one-time grow to the top had to demote ~85 host experts per
layer and found no place. Under FORMHP-KVSTREAM the stage is fixed at the top anyway, so the plan books those bytes (the plan's own cell,
start -> top), the host buys fewer slots and ``fill_external`` puts exactly those experts on the external cards at the start.

Pinned:
  * external cards + streamed K/V: the kv post carries (top - start) x cell bytes, the host loses slots, the external tiers gain them,
    the other partner cards keep theirs; the ON note names the booking and the moved slots; ``kv_top_tokens`` is the top;
  * byte-identical without external cards (switch on == switch off: tables, slots, notes, posts), and with external cards when the
    K/V are not streamed or the switch is off; mutant (no booking) -> the host keeps its slots;
  * runtime: a pool budget at the top the plan booked keeps the executor on the one-stage form (top,) -- not OFF (no chunk room);
    nothing else folds;
  * FEATURE-EFFECT kvstream-stage-fixed: plan_top / deferred; a deferred grow with the booking = IMPL_GAP.
"""

from __future__ import annotations

import dataclasses
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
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
    monkeypatch.delenv(fc.KV_TOP_AT_PLAN_ENV, raising=False)
    monkeypatch.delenv(kss.ENV, raising=False)
    # formhp-kv-stage-lean-1111: this file pins the top booking of the FIXED-top form, the LEAN=0 fallback (lean books the start only)
    monkeypatch.setenv(kss.LEAN_ENV, "0")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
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
    """The measured posts as a KVSTREAM boot has them (the index-key cell + the resident ring); off = the posts of this test world."""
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


def test_external_cards_book_the_top_and_the_external_tiers_take_the_slots(monkeypatch):
    _streamed(monkeypatch)
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    off = _boot()
    monkeypatch.delenv(fc.KV_TOP_AT_PLAN_ENV)
    on = _boot()
    top, start = int(ke.stage_tokens()[-1]), int(ke.stage_tokens()[0])
    assert on.kv_top_tokens == top and off.kv_top_tokens is None
    assert abs(int(on.plan.posts.kv_top_booked_bytes) - CELL * (top - start)) <= 1 and off.plan.posts.kv_top_booked_bytes == 0
    c_on, c_off = on.tables.capacity, off.tables.capacity
    assert c_on[0] < c_off[0]                                    # the host buys fewer slots
    assert c_on[1] == c_off[1] and c_on[2] == c_off[2]           # the other partner cards keep theirs
    gained = (c_on[4] + c_on[5]) - (c_off[4] + c_off[5])
    assert gained > 0 and gained + (c_off[3] - c_on[3]) == c_off[0] - c_on[0]  # the external tiers (then the CPU rest) take them
    note = [n for n in on.notes if n.startswith("FORMHP-PLAN kv-top ON")]
    assert len(note) == 1 and f"top stage {top} tokens" in note[0]
    assert f"host slots per layer {c_off[0]}->{c_on[0]} ({c_on[0] - c_off[0]:+d})" in note[0]
    assert "tier 4 " in note[0] and "tier 5 " in note[0] and "V100" not in note[0]
    assert not any(n.startswith("FORMHP-PLAN kv-top") for n in off.notes)
    # the plan's host line names the booking
    assert "up to the top stage booked at once" in on.plan.report() and "up to the top stage" not in off.plan.report()


def test_mutant_no_booking_keeps_the_host_slots(monkeypatch):
    _streamed(monkeypatch)
    real = _boot()
    monkeypatch.setattr(fc, "kv_top_booking", lambda inputs, posts, start: (0, 0, "mutant"))
    mut = _boot()
    assert mut.tables.capacity[0] > real.tables.capacity[0] and mut.kv_top_tokens is None


@pytest.mark.parametrize("streamed", [True, False])
def test_byte_identical_without_external_cards(monkeypatch, streamed):
    _streamed(monkeypatch, streamed)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "0")
    monkeypatch.setenv(topo.PEER_CARDS_ENV, "")
    on = _boot(external=0)
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    off = _boot(external=0)
    _same(on, off)


def test_byte_identical_with_external_cards_when_not_streamed_or_stage_machine(monkeypatch):
    # not streamed: the stage machine trades the full K/V at run time -- nothing booked
    on = _boot()
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    off = _boot()
    _same(on, off)
    # streamed, but the stage machine runs (FLLIPER_FORMHP_KVSTREAM_STAGE_FIXED=0): nothing booked
    _streamed(monkeypatch)
    monkeypatch.delenv(fc.KV_TOP_AT_PLAN_ENV)
    monkeypatch.setenv(kss.ENV, "0")
    kss.reset_for_tests()
    on2 = _boot()
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    off2 = _boot()
    _same(on2, off2)


def test_kv_top_booking_conditions(monkeypatch):
    posts = dataclasses.replace(FormHPPosts.measured_formb(mtp_gib=2.51), kv_bytes_per_token=CELL, kv_ring_bytes=RING, context_tokens=4096)
    inp = fc.BootInputs(budgets_mib=(40000, 20480, 20480, 16384, 16384), external_cards=2)
    b, top, why = fc.kv_top_booking(inp, posts, 4096)
    assert top == int(ke.stage_tokens()[-1]) and abs(b - CELL * (top - 4096)) <= 1 and why == f"4096->{top} tokens"
    assert fc.kv_top_booking(dataclasses.replace(inp, external_cards=0), posts, 4096)[0] == 0
    assert fc.kv_top_booking(inp, dataclasses.replace(posts, kv_ring_bytes=0), 4096)[0] == 0
    assert fc.kv_top_booking(inp, posts, top)[0] == 0
    monkeypatch.setenv(fc.KV_TOP_AT_PLAN_ENV, "0")
    assert fc.kv_top_booking(inp, posts, 4096) == (0, 0, f"{fc.KV_TOP_AT_PLAN_ENV}=0")
    # the post: a constant inside the kv post, 0 = the kv post unchanged
    assert posts.kv_gib_for("dflash2") == dataclasses.replace(posts, kv_top_booked_bytes=0).kv_gib_for("dflash2")
    assert dataclasses.replace(posts, kv_top_booked_bytes=1 << 30).kv_gib_for("dflash2") == pytest.approx(posts.kv_gib_for("dflash2") + 1.0)


# ------------------------------------------------------------------------------------------------------------------------------
# runtime: the folded form keeps the executor
# ------------------------------------------------------------------------------------------------------------------------------
def test_a_budget_at_the_booked_top_keeps_the_executor_on_one_stage(monkeypatch):
    monkeypatch.setattr(kss, "active", lambda: True)
    top = int(ke.stage_tokens()[-1])
    assert ke.folded_top_form(None) is None                       # no plan booking: OFF as before
    ke.set_plan_top(top)
    assert ke.folded_top_form(None) is None                       # the pool not sized yet
    ke.set_boot_tokens(top - 1)
    assert ke.folded_top_form(None) is None                       # below the top: the normal stage form exists, nothing folds here
    ke.set_boot_tokens(top + 100000)
    f = ke.folded_top_form(None)
    assert f is not None and tuple(f.tokens) == (top,) and f.by_demand
    sentinel = object()
    assert ke.folded_top_form(sentinel) is sentinel               # a real form is never replaced
    monkeypatch.setattr(kss, "active", lambda: False)
    assert ke.folded_top_form(None) is None                       # the stage machine runs: no folded form


def test_build_for_host_takes_the_folded_form():
    import inspect

    src = inspect.getsource(ke.build_for_host)
    assert "form = folded_top_form(V.stage_form())" in src
    assert "set_plan_top(boot.kv_top_tokens)" in inspect.getsource(fc)


def _line():
    now = time.monotonic()
    fe._STATE["t0"] = now
    return [ln for ln in fe.tick(now + 61) if f" name={kss.FE_NAME} " in ln]


def test_effect_line_names_plan_top_and_deferred():
    ke.set_plan_top(1048576)
    kss.note_tick(0.01)
    kss.note_grow(False, 92480, 1048576, "test")
    kv = dict(t.partition("=")[::2] for t in _line()[0].split()[1:])
    assert kv["plan_top"] == "1048576" and kv["deferred"] == "1" and kv["verdict"] == "IMPL_GAP"
    fe.reset_for_tests()
    kss.reset_for_tests()
    kss.note_tick(0.01)
    kv = dict(t.partition("=")[::2] for t in _line()[0].split()[1:])
    assert kv["deferred"] == "0" and kv["verdict"] != "IMPL_GAP"
