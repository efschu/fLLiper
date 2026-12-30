# SPDX-License-Identifier: Apache-2.0
"""Review 1107 of formhp-kvtop-plan / formhp-v100-standby / formhp-room-plan-start (desk/formhp-v100-standby-1106). CPU only.

Pinned:
  1. round path: the pinned prefill-copy rows are frozen ONCE (per source object) -- ``_cascade_rows`` / ``_copy_busy_rows`` return the
     cached mapping without a walk over ~6k rows; a bench names the cost per call before / after; a new source dict = a new cache;
  2. the rule (hard): the user's reserve holds on the EXTERNAL cards too -- read from --rank-user-reserve-mib (entries beyond the TP
     ranks, or its single value) and FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD (bdf / name); the plan buys less on that card and the room
     reserve's VRAM fit is the card's VRAM minus it; nothing set = unchanged;
  4. the constant byte posts print "B", not "B/token"; a booked top without a live KVSTREAM plan names that as the OFF reason.
"""

from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_kvstream_stage as kss  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CARDS = ("name=3080a,prefill=1;name=3080b,prefill=1;"
         "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
         "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    # PF2a (formhp-pf2a-1107): the x4 card of this test is the decode-only x4 (prefill=0) the reserve purchase is about;
    # the PF2 default would make it compact (no reserve effect), so pin the decode-only seat here
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    monkeypatch.delenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", raising=False)
    vr.reset_for_tests()
    ke.set_plan_top(None)
    ke.set_boot_tokens(None)
    yield
    vr.reset_for_tests()
    ke.set_plan_top(None)
    ke.set_boot_tokens(None)


# ------------------------------------------------------------------------------------------------------------------------------
# 1. the pinned rows on the round path
# ------------------------------------------------------------------------------------------------------------------------------
def _old_merge(a, b):
    """The merge before review 1107 (a new set per layer per call from the pinned rows)."""
    if not b:
        return a
    out = dict(a)
    for l, rows in b.items():
        if rows:
            out[int(l)] = set(out.get(int(l), ())) | set(int(r) for r in rows)
    return out


def _ex(src, cascade):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.pinned_rows = lambda: src
    ex.cascade_rows = lambda: cascade
    ex.room_copy = None
    return ex


def _per_call_ms(fn, n=200):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) * 1e3 / n


def test_pinned_rows_are_frozen_once_and_cost_a_lookup():
    src = {l: set(range(512 - 125, 512)) for l in range(48)}  # 48 layers x 125 = 6000 prefill-copy rows
    ex = _ex(src, {})
    a = ex._cascade_rows()
    assert a is ex._cascade_rows() and a is ex._copy_busy_rows()  # the cached mapping itself, no rebuild
    assert all(isinstance(v, frozenset) for v in a.values()) and a == {l: frozenset(v) for l, v in src.items()}
    before = _per_call_ms(lambda: _old_merge({}, src))
    after = _per_call_ms(ex._cascade_rows)
    print(f"REVIEW1107 pinned rows 6000: before {before:.3f} ms/call, after {after:.4f} ms/call")
    assert after < before / 20.0
    # a cascade job's rows: only that layer is rebuilt, the others are the frozen sets
    ex2 = _ex(src, {3: {1, 2}})
    m = ex2._cascade_rows()
    assert m[3] == frozenset(src[3]) | {1, 2} and m[4] is ex2._pinned_rows()[4]
    # a new source dict (a change) = a new cache
    src2 = {0: {7}}
    ex.pinned_rows = lambda: src2
    assert ex._cascade_rows() == {0: frozenset({7})}
    # nothing pinned: the cascade's own rows, as before (its dict copy, no merge)
    c = {1: {5}}
    got = _ex({}, c)._cascade_rows()
    assert got == c and got[1] is c[1]


def test_plan_signature_takes_a_frozen_busy_set_as_is():
    busy = frozenset(range(6000))
    sig = ke.plan_sig_of(3, 10, 0, frozenset(), 1.0, None, None, busy, np.zeros(4), np.zeros(4), np.zeros(4))
    assert sig[7] is busy


# ------------------------------------------------------------------------------------------------------------------------------
# 2. the user's reserve on the external cards
# ------------------------------------------------------------------------------------------------------------------------------
def test_external_user_reserves_sources():
    ext = topo.external_cards(2)
    assert fc.external_user_reserves(None, 3, ext, by_card={}) == (0, 0)
    assert fc.external_user_reserves("0,0,0", 3, ext, by_card={}) == (0, 0)          # the rig's form today: unchanged
    assert fc.external_user_reserves("0,0,0,1024,0", 3, ext, by_card={}) == (1024, 0)
    assert fc.external_user_reserves([0, 0, 0, 0, 512], 3, ext, by_card={}) == (0, 512)
    assert fc.external_user_reserves("768", 3, ext, by_card={}) == (768, 768)          # one value = every card's reserve
    assert fc.external_user_reserves("0,0,0", 3, ext, by_card={"0000:11:00.0": 2048}) == (0, 2048)
    assert fc.external_user_reserves("0,0,0,4096,0", 3, ext, by_card={"exta": 1024}) == (4096, 0)  # the larger wins
    assert fc.external_user_reserves("x,y", 3, ext, by_card={}) == (0, 0)              # unreadable: 0, never a refusal


def _boot(reserve_ext=(0, 0)):
    ext = topo.external_cards(2)
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                            prefill_mirror=fc._mirror_cards(3, ext), user_reserve_mib=(0, 0, 0) + tuple(reserve_ext)))


def test_a_reserve_on_an_external_card_lowers_its_purchase():
    free = _boot()
    held = _boot((0, 6000))  # the decode-only external card keeps 6000 MiB for the user
    assert held.tables.capacity[5] < free.tables.capacity[5]
    assert held.tables.capacity[0] == free.tables.capacity[0]  # the TP cards keep what they buy
    assert held.tables.capacity[3] >= free.tables.capacity[3]  # what no card holds stays a CPU rest


def test_the_room_reserve_fits_above_the_user_reserve(monkeypatch):
    seen = []
    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (0.0, 0, "no lend history on this key"))
    monkeypatch.setattr(vr, "vram_fit", lambda asg, mib, **kw: (seen.append(mib) or (lambda r, m=mib: r <= m // 1000)))
    tier = np.zeros((2, 16), np.uint8)
    tier[:, 12:14], tier[:, 14:16] = 4, 5
    cards = topo.external_cards(2)
    cards = (topo.PeerCard(name="a"), topo.PeerCard(name="b")) + tuple(cards)
    sp0, _p, _n = vr.boot_reserve(tier, cards, [2, 3], model_dir="/m", budgets_mib=(1, 1, 1, 16384, 16384), layer_bytes=1 << 20,
                                  plan_start=(1e6, "plan"), user_reserve_mib=(0, 0, 0, 0, 0))
    seen0 = list(seen)
    seen.clear()
    sp1, _p, _n = vr.boot_reserve(tier, cards, [2, 3], model_dir="/m", budgets_mib=(1, 1, 1, 16384, 16384), layer_bytes=1 << 20,
                                  plan_start=(1e6, "plan"), user_reserve_mib=(0, 0, 0, 8192, 0))
    assert seen0 == [16384, 16384] and seen == [16384 - 8192, 16384]
    assert sp1[2] < sp0[2] and sp1[3] == sp0[3]


def test_construct_hands_the_reserves_to_the_plan_and_the_room():
    import inspect

    src = inspect.getsource(fc)
    assert "external_user_reserves(getattr(sa, \"rank_user_reserve_mib\", None)" in src
    assert "user_reserve_mib=tuple(getattr(boot.inputs, \"user_reserve_mib\", ()) or ())" in inspect.getsource(fc._v100_boot_reserve)


# ------------------------------------------------------------------------------------------------------------------------------
# 4. units, OFF reason
# ------------------------------------------------------------------------------------------------------------------------------
def test_constant_byte_posts_print_bytes():
    import dataclasses

    p = dataclasses.replace(fp.FormHPPosts.measured_formb(2.51), kv_ring_bytes=123, kv_top_booked_bytes=456)
    lines = fp.post_source_lines(p)
    assert any(ln.startswith("post kv_ring_bytes = 123 B source=") for ln in lines)
    assert any(ln.startswith("post kv_top_booked_bytes = 456 B source=") for ln in lines)
    assert any(ln.startswith("post kv_bytes_per_token = ") and " B/token source=" in ln for ln in lines)


def test_booked_top_without_a_live_kvstream_names_the_off_reason(monkeypatch):
    # formhp-kv-stage-lean-1111: this pins the FIXED-form OFF reason; under lean (default) the lean reason names LEAN_ENV instead
    monkeypatch.setattr(kss, "lean_on", lambda: False)
    monkeypatch.setattr(kss, "active", lambda: False)
    ke.set_plan_top(524288)
    ke.set_boot_tokens(600000)
    assert ke.folded_top_form(None) is None
    why = ke._PLAN_TOP["off_why"]
    assert why and "booked the KV up to the top 524288" in why and ("no live plan" in why or kss.ENV in why)
    ke.set_plan_top(None)
    assert ke._PLAN_TOP["off_why"] is None
