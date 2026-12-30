# SPDX-License-Identifier: Apache-2.0
"""formhp-refusal-short-1111 (Teil A + A2): a refusal the stage machine's census cannot see becomes the EVENT for the next
stage step. ``d_park_runtime.refusal_shortfall(sched)`` reads the two existing numbers of a still-waiting request -- the
adder's fresh NO_TOKEN view (Q-702: price against budget) and the room gate's unpaid load-back entries (need against the
allocator's FREE rows, need capped at the pool size as ``_loadback_blocks`` does) -- and returns the MAXIMUM of what still
stands; outside Form B and without a standing source: 0. Read-only, never raises.
Teil A2: the machine rounds up to its NEXT stage itself, so the pool grows in steps, never at once (the scheduler_tick
wiring pin of the one incoming-line lives in test_formhp_refusal_shortfall_wiring_1111.py; it travels with the
formhp_kv_elastic.py change and is not needed here).
Mutants pinned: shortfall always 0 (the first tests go red), source (2) removed (the load-back tests go red)."""
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt.pdflip import d_park_runtime as DPR  # noqa: E402
from flliper.srt.pdflip.d_mem_sched import MemSched  # noqa: E402

OLDER = "pdflip-4-14"


def _req(rid):
    return types.SimpleNamespace(rid=rid)


def _alloc(size=2097152, avail=55616):
    return types.SimpleNamespace(size=size, available_size=lambda: avail)


def _sched(view=None, waiting=(OLDER,), chunked=None, size=2097152, avail=55616, sa_pass=2):
    sched = types.SimpleNamespace(
        waiting_queue=[_req(r) for r in waiting], chunked_req=chunked,
        token_to_kv_pool_allocator=_alloc(size, avail))
    setattr(sched, DPR.SA_PASS_ATTR, sa_pass)
    setattr(sched, DPR.NO_TOKEN_VIEW_ATTR, view)
    return sched


def _formb(monkeypatch):
    monkeypatch.delenv(DPR.FORMB_ARRIVAL_ENV, raising=False)
    monkeypatch.setattr("flliper.srt.formhp_detach.host_is_detached", lambda: True)


# -- Teil A: the two sources --------------------------------------------------------------------------------------
def test_the_fresh_adder_view_gives_price_minus_budget(monkeypatch):
    _formb(monkeypatch)
    view = {"rid": OLDER, "price": 94122, "budget": 77868, "reserve": {}, "pool": 83584, "pass": 2}
    sched = _sched(view=view)                      # boot hf6a: price 94122 against budget 77868
    assert DPR.refusal_shortfall(sched) == 94122 - 77868 == 16254


def test_a_view_of_a_rid_that_left_the_queue_is_no_event(monkeypatch):
    _formb(monkeypatch)
    view = {"rid": OLDER, "price": 94122, "budget": 77868, "reserve": {}, "pool": 83584, "pass": 2}
    sched = _sched(view=view, waiting=("other-1",))
    assert DPR.refusal_shortfall(sched) == 0       # the refuser is gone: no demand to carry into the step


def test_a_view_of_the_chunked_head_counts_and_a_stale_view_does_not(monkeypatch):
    _formb(monkeypatch)
    view = {"rid": OLDER, "price": 94122, "budget": 77868, "reserve": {}, "pool": 83584, "pass": 2}
    sched = _sched(view=view, waiting=(), chunked=_req(OLDER))     # the head moved into the chunk prefill
    assert DPR.refusal_shortfall(sched) == 16254
    stale = _sched(view=view, sa_pass=2 + DPR.VIEW_MAX_AGE_PASSES + 3)   # several passes older than the age lock
    assert DPR.refusal_shortfall(stale) == 0


def test_the_room_gate_loadback_gives_need_minus_free_rows(monkeypatch):
    _formb(monkeypatch)
    sched = _sched(avail=55616)                    # gate=loadback_no_room: need 72704 rows, free rows 55616
    RG.get(sched).loadback[OLDER] = {"need": 72704, "last": 55616, "rise": 0, "tag": None}
    assert DPR.refusal_shortfall(sched) == 72704 - 55616 == 17088


def test_the_loadback_need_stays_capped_at_the_pool_size(monkeypatch):
    _formb(monkeypatch)
    sched = _sched(size=60000, avail=10000)        # need above the pool would never lift -- capped like _loadback_blocks
    RG.get(sched).loadback[OLDER] = {"need": 72704, "last": 10000, "rise": 0, "tag": None}
    assert DPR.refusal_shortfall(sched) == 60000 - 10000 == 50000


def test_both_sources_stand_together_as_the_maximum(monkeypatch):
    _formb(monkeypatch)
    view = {"rid": OLDER, "price": 94122, "budget": 77868, "reserve": {}, "pool": 83584, "pass": 2}
    sched = _sched(view=view, avail=55616)
    RG.get(sched).loadback[OLDER] = {"need": 72704, "last": 55616, "rise": 0, "tag": None}
    assert DPR.refusal_shortfall(sched) == max(16254, 17088) == 17088


def test_outside_form_b_and_without_any_source_the_shortfall_is_zero(monkeypatch):
    monkeypatch.setenv(DPR.FORMB_ARRIVAL_ENV, "0")             # the flip forms keep the plain census reading
    view = {"rid": OLDER, "price": 94122, "budget": 77868, "reserve": {}, "pool": 83584, "pass": 2}
    assert DPR.refusal_shortfall(_sched(view=view)) == 0
    _formb(monkeypatch)
    assert DPR.refusal_shortfall(_sched(view=None)) == 0       # no view, no load-back entry: no event


# -- Teil A2: the machine's stepped grow (no kv_elastic dependency) -------------------------------------------------
def test_the_machine_grows_one_step_higher_with_the_shortfall_in_incoming():
    ms_a = MemSched(stage_tokens=(1000, 2000, 4000), air_tokens=0)
    ms_b = MemSched(stage_tokens=(1000, 2000, 4000), air_tokens=0)
    ms_a.step(950, 0)                               # without the refusal: the need fits the current stage
    ms_b.step(950, 120)                             # the refusal's shortfall beside the same need
    assert ms_a.stage == 0 and ms_b.stage == 1      # the shortfall moves the stage -- to the NEXT stage only, not to the need
