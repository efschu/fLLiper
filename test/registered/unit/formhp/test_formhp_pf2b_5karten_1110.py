# SPDX-License-Identifier: Apache-2.0
"""pf2b5k-1110: the PF2b stage planner gets CORRECT INPUTS for five cards (architect's Ae1-Ae5 and the
addition of 10.11.).

PF2b is a layer-split pipeline over X = 5 cards, only for big prefills, per episode VRAM -> VRAM moved and back, the decode stays as it is; never
 without a balance over ALL cards.

* Ae1 ``note_owner(card, ms_per_row)``: the measured owner share of ANY card replaces its seed in ``rates()``; the PFSEAT fit feeds it (side thread);
* Ae2 free / ceiling / lend path per card are what the Hauptverteiler OFFERS (``Offer``; ``formhp_pf2b_book.offers``), not seeds and not a fixed card list; the V100
  household gets its ceiling from the SAME ``_peer_ceiling`` as a 3080;
* Ae3 the 5090's dense credit exists only when the executor reports it releases the dense copies (default 0, named ``why=executor_copies``);
* Ae4 transports are priced PER LINK (dense there, expert places back), not at a fixed 20.45 GB/s; the three kinds of traffic -- (a) stage boundary activations,
  (b) owner / EP hidden states, (c) weights per episode -- are kept apart per card;
* Ae5 the chains with and without each V100 are checked, the best by the wall is taken, the line names them with their tok/s;
* ``owner_follow`` (a V100 stage card hands its own experts of the other stages' layers to those stages' cards) is a planner option, priced.

Mutants (named danger directions, run by hand on the source and recorded in the commit note): M1 a FIXED ``SWAP_CARDS`` list instead of the household offer ->
``test_ae2_*`` red; M2 the transport priced at a fixed 20.45 GB/s -> ``test_ae4_*`` red. One file, plain pytest, never -n.
"""
import dataclasses
import inspect
import logging
import math
import os
import sys
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_stages as S

PASS = 13440
MIB = 1 << 20
FIT_V100A = S.owner_ms_per_row(0.477, 95.0, layers=48, windows_per_row=48 / 2048.0)                 # 0.0251 ms/row
FIT_V100B = S.owner_ms_per_row(1.56, 301.0, layers=48, windows_per_row=48 / 2048.0, hit_share=0.749)   # 0.0632 ms/row


def rows_of(t):
    out = []
    while t > 0:
        out.append(min(PASS, t))
        t -= PASS
    return out


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.STAGE_CARDS_ENV, S.ORDER_ENV, "FLLIPER_FORMHP_PEER_CARDS", S.V100_GRAPH_ENV):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    S.set_qsa_capable(["v100a", "v100b"])
    yield
    S.reset_for_tests()


def rs_live():
    """The architect's inputs (calc7.py): the 5090's measured owner share, the V100's PFSEAT-FIT owner shares, their live expert plans."""
    rs = dict(S.SEED)
    rs["5090"] = dataclasses.replace(rs["5090"], moe_ms_per_row=0.062)
    rs["v100a"] = dataclasses.replace(rs["v100a"], moe_ms_per_row=FIT_V100A, expert_mib=13847.0)
    rs["v100b"] = dataclasses.replace(rs["v100b"], moe_ms_per_row=FIT_V100B, expert_mib=13897.0)
    return rs


def offers(v100a=(35.0, 0.3 * 13847.0, True), v100b=(67.0, 0.3 * 13897.0, True), p3080=(0.0, 0.3 * 18980.0, True)):
    """The household's offer per card as the architect reads it live (V100 free 1059 / 1091 MiB = 35 / 67 over the 1024 line)."""
    mk = lambda c, t: S.Offer(c, float(t[0]), float(t[1]), bool(t[2]))
    return {"3080a": mk("3080a", p3080), "3080b": mk("3080b", p3080), "v100a": mk("v100a", v100a), "v100b": mk("v100b", v100b)}


def plan(t, p0, **kw):
    kw.setdefault("rs", rs_live())
    kw.setdefault("offers", offers())
    kw.setdefault("dense_release", True)
    kw.setdefault("owner_follow", False)
    return S.plan(rows_of(t), p0, v100_qsa=True, **kw)


def cards_of(p):
    return {st.card for st in p.stages if st.layers > 0}


def layers_of(p, c):
    return sum(st.layers for st in p.stages if st.card == c)


# ============================================================================================================================================
# Ae1: measured owner shares, any card
# ============================================================================================================================================
def test_ae1_note_owner_replaces_the_seed_of_any_card():
    assert S.rates()["v100a"].owner_src == "seed"
    for card in ("v100a", "3080a"):
        assert S.note_owner(card, 0.0251)
        r = S.rates()[card]
        assert r.moe_ms_per_row == 0.0251 and r.src == "G" and r.owner_src == "live", card
    assert S.rates()["3080b"].owner_src == "seed" and S.rates()["3080b"].moe_ms_per_row == S.SEED["3080b"].moe_ms_per_row     # a card nobody measured keeps its seed
    assert S.note_owner("v100a", 0.0351)                                                                                      # later values fold in (EWMA), the first was exact
    assert S.rates()["v100a"].moe_ms_per_row == pytest.approx(0.8 * 0.0251 + 0.2 * 0.0351)
    for bad in (("nocard", 0.02), ("v100a", 0.0), ("v100a", float("nan")), ("v100a", -1.0)):
        assert not S.note_owner(*bad)
    S.note_round(PASS, 400.0, 150.0, 30.0)                                                                                    # the 5090's own feed still works
    assert S.rates()["5090"].owner_src == "live" and S.rates()["5090"].moe_ms_per_row == pytest.approx(580.0 / PASS)


def test_ae1_the_fit_numbers_become_the_architects_owner_shares():
    assert FIT_V100A == pytest.approx(0.0251, abs=3e-4) and FIT_V100A * 4096 == pytest.approx(103.0, abs=0.2)     # 0.477 us/row + 95 us/window
    assert FIT_V100B == pytest.approx(0.0632, abs=3e-4) and FIT_V100B * 4096 == pytest.approx(259.0, abs=2.0)      # 1.56 us per hit x 0.749 + 301 us/window
    assert S.owner_ms_per_row(1.0, 1.0, layers=0, windows_per_row=1.0) == 0.0 and S.owner_ms_per_row(1.0, 1.0, layers=48, windows_per_row=0.0) == 0.0


def test_ae1_the_prefill_clock_feeds_the_planner_from_its_passed_fit_on_the_side_thread():
    from flliper.srt import formhp_class_cost as cc

    clock = types.SimpleNamespace(layers=48, pf_tokens=4096, pf_chunks=96, ext=[2, 3], names=["sm86", "sm86", "sm70", "slowlink"])
    m = {"per_class": {"sm70": {"us_per_row": 0.477, "fixed_us": 95.0, "hit_share": 1.0},
                       "slowlink": {"us_per_row": 1.56, "fixed_us": 301.0, "hit_share": 0.749}}}
    cc.PrefillClock._feed_owner_rates(clock, m)
    r = S.rates()
    assert r["v100a"].owner_src == "live" and r["v100a"].moe_ms_per_row == pytest.approx(FIT_V100A, rel=1e-9)
    assert r["v100b"].owner_src == "live" and r["v100b"].moe_ms_per_row == pytest.approx(FIT_V100B, rel=1e-9)
    assert r["3080a"].owner_src == "seed"                                                                                     # seats 0 / 1 are not external: not fed
    S.reset_for_tests()
    cc.PrefillClock._feed_owner_rates(clock, {"per_class": {}})                                                               # no PASSED fit: nothing
    assert S.rates()["v100a"].owner_src == "seed"
    assert "self._feed_owner_rates(m)" in inspect.getsource(cc.PrefillClock._fit_line)                                        # called from the fit's side-thread event


def test_ae1_the_plan_line_names_where_each_owner_share_came_from():
    S.note_owner("v100a", FIT_V100A)
    p = plan(33792, 44032, rs=S.rates())
    assert p.owner_src["v100a"] == "live" and p.owner_src["v100b"] == "seed"
    assert "owner_src=" in S.pf2b5k_text(p) and "v100a:live" in S.pf2b5k_text(p)


# ============================================================================================================================================
# Ae2: the household's offer, not seeds and not a fixed list
# ============================================================================================================================================
def _household_double(free_above, pool_free, ceiling, lend_ok, fresh=True):
    snap = types.SimpleNamespace(free_above_plan=lambda: free_above, pool_free_mib=pool_free, room_ceiling_mib=ceiling, lend_ok=lend_ok, free_t=0.0)
    return types.SimpleNamespace(snapshot=snap, clock=(lambda: 0.0) if fresh else (lambda: 1e9))


def test_ae2_book_offers_reads_the_household_like_fp_of():
    hh = {1: _household_double(0.0, 0.0, 5000.0, True), 2: _household_double(120.0, 30.0, 4000.0, True),
          3: _household_double(35.0, 0.0, 4150.0, True), 4: _household_double(67.0, 0.0, 0.0, False, fresh=False)}
    o = B.offers(haus_get=lambda c: hh.get(c))
    assert set(o) == {"3080a", "3080b", "v100a", "v100b"}                                                                     # card 0 (the 5090) has no offer here
    assert o["3080b"].free_mib == 150.0 and o["v100a"] == S.Offer("v100a", 35.0, 4150.0, True, True, "household")
    assert o["v100b"].free_mib == 0.0 and not o["v100b"].fresh and o["v100b"].swap_mib == 0.0                                  # a stale reading counts no free, no lend path: no swap
    assert B.offers(haus_get=lambda c: None) == {}                                                                            # no household: the seeds (named in the line)
    boom = lambda c: (_ for _ in ()).throw(RuntimeError("x"))
    assert B.offers(haus_get=boom) == {}                                                                                      # never raises


def test_ae2_household_double_the_ceiling_stays_the_limit_and_the_need_rides_on_the_plan():
    """Test case 3, decision 11.11.: the ceiling is the LIMIT, never a boundary of the chain -- ceiling 0 keeps the card's stage and puts its need
    over the limit on the plan; ceiling 4150 -> a range whose need is <= 35 + 4150 (the household's offer is the limit)."""
    p0 = plan(66560, 44032, offers=offers(v100a=(35.0, 0.0, False), v100b=(67.0, 0.0, False)))
    assert layers_of(p0, "v100a") >= 1 and layers_of(p0, "v100b") >= 1, p0.stages                     # every card of the form holds a layer
    assert p0.limit_mib["v100a"] == pytest.approx(35.0) and p0.limit_mib["v100b"] == pytest.approx(67.0)   # ceiling 0: the limit is just the free
    p1 = plan(66560, 44032, offers=offers(v100a=(35.0, 4150.0, True), v100b=(67.0, 0.0, False)))
    assert p1.verdict == "stages" and layers_of(p1, "v100a") > 0, (p1.verdict, p1.reason, p1.stages)
    need, lim = p1.need_mib["v100a"], p1.limit_mib["v100a"]
    assert 35.0 < need <= 35.0 + 4150.0 + 1e-6 and lim == pytest.approx(35.0 + 4150.0), (need, lim)                          # it needs the places it lends: the ceiling is the household's
    assert p1.swap_mib["v100a"] == pytest.approx(need - 35.0)
    assert p1.offer["v100a"].startswith("free35/ceil4150/lend1/household")


def test_ae2_a_card_the_household_says_may_not_lend_gives_nothing_even_if_it_is_a_3080():
    """The list of cards that may give places away is the household's word per card, not a constant: a 3080 whose lend path is closed swaps nothing."""
    p = plan(33792, 44032, offers=offers(p3080=(900.0, 0.0, False), v100a=(35.0, 0.0, False), v100b=(67.0, 0.0, False)))
    assert all(p.swap_mib.get(c, 0.0) == 0.0 for c in ("3080a", "3080b")), p.swap_mib
    # Decision 11.11.: a closed lend path no longer takes a card out -- it keeps its stage and its need OVER the limit rides on the plan
    assert {"5090", "3080a", "3080b", "v100a", "v100b"} <= cards_of(p), p.stages
    assert all(p.need_mib.get(c) is not None and p.limit_mib.get(c) is not None for c in ("v100a", "v100b")), (p.need_mib, p.limit_mib)


def test_ae2_without_a_reading_the_seed_rows_stand_and_the_line_says_so():
    p = S.plan(rows_of(33792), 44032, v100_qsa=True)                                                                          # no offers
    assert all(v.endswith("/seed") for v in p.offer.values()), p.offer
    assert p.offer["3080a"].startswith("free0/ceil5694/lend1")                                                                # 0.30 x 18980 as before


def test_ae2_the_v100_household_gets_its_ceiling_by_the_same_function_as_a_3080(monkeypatch):
    from flliper.srt import formhp_vram_haus as vh

    pr = types.SimpleNamespace(enabled=lambda: True, HOST_NOT_LENDABLE={}, lendable_mib=lambda c: {3: 4150.0, 4: 0.0}.get(c))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_rows", pr)
    # v100lend-host (be75ea61b1): a V100 lends only with the geometry its join reported (formhp_peer_release.ready). Stand in the reported join for card 3 --
    # without it the honest answer IS "no lend path" and the pin below could not hold.
    # (the household does ``from flliper.srt import formhp_peer_release``: once ANY test of the process imported the real module that statement answers from the package attribute and
    # never looks at a sys.modules stand-in -- so the real module's ``ready`` is what is stood in, not the module)
    from flliper.srt import formhp_peer_release as _rel

    monkeypatch.setattr(_rel, "ready", lambda c: True)
    vh.reset_for_tests()
    h = vh.arm(3, 16160.0, plan_line_mib=1024.0, hard_floor_mib=400.0, lend_ok=False)
    h.measure(free_mib=1059.0)
    vh._V100[3] = {"read": lambda: (0, 0), "total": 16160.0, "label": "v100a", "plan": 0.0}
    assert vh._peer_ceiling(h, 3, None) == 4150.0 and h.snapshot.room_ceiling_mib == 4150.0                                     # the 3080's function, a V100 card
    vh._publish_lend_ok(h, vh._peer_lend_ok(3) and h.snapshot.room_ceiling_mib > 0.0)
    assert h.snapshot.lend_ok                                                                                                  # ceiling > 0 and the rows mechanism stands -> lend path
    h4 = vh.arm(4, 16160.0, plan_line_mib=1024.0, hard_floor_mib=400.0, lend_ok=False)
    vh._peer_ceiling(h4, 4, None)
    vh._publish_lend_ok(h4, vh._peer_lend_ok(4) and h4.snapshot.room_ceiling_mib > 0.0)
    assert not h4.snapshot.lend_ok and h4.snapshot.room_ceiling_mib == 0.0                                                      # a card with nothing to give has no path
    pr.HOST_NOT_LENDABLE[3] = "ROWS LEND refused by the peer"
    assert not vh._peer_lend_ok(3)                                                                                             # a peer that refused a LEND is out (the named refusal)
    src = inspect.getsource(vh._v100_refresh)
    # 9f43e0560a: the ceiling is priced on the EVENT's NVML reading (ev_free), the board word left the planning readers -- the probe follows the name it pins
    assert "_peer_ceiling(h, int(card), ev_free)" in src and "_publish_lend_ok(" in src                                           # wired into the V100 mirror
    assert "int(c) in _V100" in inspect.getsource(vh.mark_planning_event)                                                       # and refreshed at the planning event
    vh.reset_for_tests()


def test_ae2_the_rows_module_hands_the_household_every_partner_tier_but_the_room_decision_keeps_the_3080s():
    from flliper.srt import formhp_peer_rows as pr

    calls = []

    def info(partners=False):
        calls.append(partners)
        return {1: {"ceiling_mib": 5000.0, "lend_ok": True}, 3: {"ceiling_mib": 4150.0, "lend_ok": True}} if partners else {1: {"ceiling_mib": 5000.0, "lend_ok": True}}

    old = pr._HOST.get("driver")
    pr._HOST["driver"] = types.SimpleNamespace(peer_room_boss_info=info)
    try:
        if not pr.enabled():
            pytest.skip("rows mechanism switched off in this environment")
        assert pr.lendable_mib(1) == 5000.0 and calls[-1] is False                                                             # a 3080: the one reading it always had
        assert pr.lendable_mib(3) == 4150.0 and calls[-1] is True                                                              # a V100: the all-partners reading
        assert 3 not in pr.peer_room_info()                                                                                    # the Hauptverteiler's peer-room decision: the 3080s only
        pr._HOST["driver"] = types.SimpleNamespace(peer_room_boss_info=lambda: {1: {"ceiling_mib": 5000.0, "lend_ok": True}})  # a driver without the argument knows the 3080s only
        assert pr.lendable_mib(3) == 0.0 and pr.lendable_mib(1) == 5000.0
    finally:
        pr._HOST["driver"] = old


def test_ae2_the_gate_plans_with_the_household_offer(monkeypatch):
    from flliper.srt import formhp_pf2b_gate as G
    from flliper.srt import formhp_pf2b_qsa as Q

    seen = {}
    sentinel = {"v100a": S.Offer("v100a", 35.0, 4150.0, True)}
    monkeypatch.setattr(Q, "ensure_configured", lambda: None)
    monkeypatch.setattr(Q, "refresh_capability", lambda: None)
    monkeypatch.setattr(B, "cover_caps", lambda *a, **k: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: sentinel)

    def fake_plan(rows, prefix0, **kw):
        seen.update(kw)
        return types.SimpleNamespace(verdict="pf2a", reason="x", stages=[], dropped={}, no_qsa={}, tokens=1, tok_s=0.0, pf2a_tok_s=0.0)

    monkeypatch.setattr(S, "plan", fake_plan)
    ep = G.Episode(13440, 0)
    G._plan_into(ep, [13440])
    assert seen["offers"] is sentinel and ep.verdict == "pf2a"


# ============================================================================================================================================
# Ae3: the 5090's dense credit only with the executor's release
# ============================================================================================================================================
def test_ae3_the_credit_is_zero_and_named_until_the_executor_releases_the_dense_copies():
    p = plan(33792, 200000, dense_release=None, order=("5090", "3080a", "v100a", "3080b"))                                        # None = the executor's reported capability
    assert S.exec_releases_dense() == (False, "executor_copies")
    assert p.host_credit_mib == 0.0 and p.credit_why == "executor_copies"
    assert "host_dense_credit=0 why=executor_copies" in S.pf2b5k_text(p)


def test_ae3_the_credit_sizes_the_need_and_the_room_never_refuses():
    """Test case 4 (only v100a added to the three cards), decision 11.11.: a plan STANDS either way, with the dense copies' release the figures close, without it the planner looks for another cut that fits
    the smaller room, and what ends an episode is the gain, named on the plan.

    The architect's 33k on 200k needed 10 186 MiB on the 5090, more than the 9 624 it has without the credit. The planner's cuts need less today (7.8 GiB there), so that case says nothing about the credit any
    more; the 5090's need grows with the prefix, and the credit falls as its share of the layers grows. The premise holds from half a million on: 66 560 new tokens on 500 000 and on 600 000."""
    os.environ[S.STAGE_CARDS_ENV] = "5090,3080a,3080b,v100a"
    try:
        case = {p0: (plan(66560, p0, dense_release=True), plan(66560, p0, dense_release=False)) for p0 in (200000, 500000, 600000)}
    finally:
        os.environ.pop(S.STAGE_CARDS_ENV)
    for p0, (withr, nor) in case.items():
        assert withr.verdict == "stages" and layers_of(withr, "v100a") > 0, (p0, withr.verdict, withr.reason, withr.chains)
        assert withr.host_credit_mib > 0 and withr.credit_why.startswith("plan(dense_release=True") and nor.host_credit_mib == 0.0
        assert withr.limit_mib["5090"] == pytest.approx(nor.limit_mib["5090"] + withr.host_credit_mib, abs=1.0), "the room is the same one, the credit apart"
    # the short prefix: the same cut either way, it fits without the credit
    withr, nor = case[200000]
    assert withr.need_mib["5090"] < nor.limit_mib["5090"] and nor.verdict == "stages" and layers_of(nor, "5090") == layers_of(withr, "5090")
    # half a million: the best cut needs more than the room WITHOUT the credit; without it the 5090 has a layer less, that fits, and it gains less
    withr, nor = case[500000]
    assert withr.vram_ok and withr.need_mib["5090"] > nor.limit_mib["5090"] >= nor.need_mib["5090"], (withr.need_mib, nor.limit_mib, nor.need_mib)
    assert layers_of(nor, "5090") < layers_of(withr, "5090") and nor.verdict == "stages" and withr.tok_s > nor.tok_s > 1.10 * nor.pf2a_tok_s
    # and 600 000: what fits then gains less than the line of 10 %: today's path, by the GAIN and not by the room
    withr, nor = case[600000]
    assert withr.need_mib["5090"] > nor.limit_mib["5090"] and nor.verdict == "pf2a" and "below" in nor.reason, (nor.verdict, nor.reason)
    assert withr.tok_s > 1.10 * withr.pf2a_tok_s


def test_ae3_the_executor_reports_the_release_and_the_credit_is_the_dense_of_the_other_cards_layers():
    S.set_exec_releases_dense(True)
    p = plan(66560, 0, dense_release=None)
    fam = S.families()
    dense = sum(S.QSA_W_MIB if fam[l] else S.GDN_W_MIB for st in p.stages if st.layers > 0 and st.card != "5090" for l in range(st.l0, st.l1))
    assert p.host_credit_mib == pytest.approx(dense) and p.credit_why == "executor_releases"
    assert p.limit_mib["5090"] > S.HOST_ROOM_MIB - 4000                                                                        # the credit is in the room


# ============================================================================================================================================
# Ae4: transports per link; the three kinds of traffic apart
# ============================================================================================================================================
def test_ae4_v100b_dense_over_its_x4_link_is_priced_at_its_own_rate():
    """Test case 2: a v100b range [40,48) is 1158 MiB of dense (6 GDN + 2 QSA): at least 0.5 x 1158 MiB / 3.3 GB/s = 184 ms in the wall."""
    rs = rs_live()
    fam = S.families()
    st = [S.Stage("3080b", 0, 20, sum(1 for l in range(0, 20) if fam[l])), S.Stage("5090", 20, 40, sum(1 for l in range(20, 40) if fam[l])),
          S.Stage("v100b", 40, 48, sum(1 for l in range(40, 48) if fam[l]))]
    assert S.dense_mib_by_card(st, fam)["v100b"] == pytest.approx(1158.0)
    wall, lanes = S.transport_ms(st, fam, {"3080b": 0.0, "v100b": 0.0}, rs, 0.0)
    assert wall >= 0.5 * 1158.0 * MIB / (3.3e9) * 1e3 - 1e-6 and wall == pytest.approx(184.0, abs=2.0), wall                  # the mutant (fixed 20.45 GB/s) gives 30 ms
    assert lanes["v100b"] == pytest.approx(1158.0 * MIB / 3.3e9 * 1e3)
    # the expert places it lends go back the same way: there AND back over the same link
    wall2, lanes2 = S.transport_ms(st, fam, {"3080b": 0.0, "v100b": 1000.0}, rs, 0.0)
    assert lanes2["v100b"] == pytest.approx((1158.0 + 2000.0) * MIB / 3.3e9 * 1e3) and wall2 > wall


def test_ae4_the_planner_prices_a_chosen_v100b_range_in_the_wall_and_names_the_lane():
    p = plan(66560, 44032)                                                                                                      # the best 5K plan holds v100b[44,48)
    assert layers_of(p, "v100b") > 0
    need = sum(S.QSA_W_MIB if S.families()[l] else S.GDN_W_MIB for st in p.stages if st.card == "v100b" for l in range(st.l0, st.l1))
    assert p.xfer_ms["v100b"] >= need * MIB / 3.3e9 * 1e3 - 1e-6 and p.xfer_wall_ms >= 0.5 * need * MIB / 3.3e9 * 1e3 - 1e-6, (p.xfer_ms, p.xfer_wall_ms)
    assert "xfer_ms=[" in S.pf2b5k_text(p) and "v100b=" in S.pf2b5k_text(p)


def test_ae4_only_3080_swaps_and_no_credit_is_the_old_price_exactly():
    rs = rs_live()
    fam = S.families()
    st = [S.Stage("3080a", 0, 20, 5), S.Stage("5090", 20, 48, 7)]
    swap = {"3080a": 3000.0}
    wall, _lanes = S.transport_ms(st, fam, swap, rs, 0.0)
    old = 0.5 * 2.0 * (sum(swap.values()) / 1024.0 * (1 << 30) / 20.45e9 * 1e3)
    assert wall == pytest.approx(old, rel=1e-9)


def test_ae4_the_link_rates_come_from_peer_cards(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", "name=3080a,link=18.0,prefill=1;name=3080b,link=18.0,prefill=1;name=v100a,link=11.1,prefill=1;name=v100b,link=1.65,prefill=0")
    r = S.rates()
    assert r["v100b"].link_gbps == 1.65 and r["3080a"].link_gbps == 18.0 and r["5090"].link_gbps == S.SEED["5090"].link_gbps
    fam = S.families()
    st = [S.Stage("5090", 0, 40, 10), S.Stage("v100b", 40, 48, 2)]
    w_slow, _ = S.transport_ms(st, fam, {}, r, 0.0)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_CARDS")
    w_seed, _ = S.transport_ms(st, fam, {}, S.rates(), 0.0)
    assert w_slow == pytest.approx(2.0 * w_seed, rel=1e-9)                                                                      # half the link rate = twice the transport
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_CARDS", "garbage")
    assert S.link_rates() == {} and S.rates()["v100b"].link_gbps == S.SEED["v100b"].link_gbps                                   # unparseable: the seeds stand, never raises


def test_ae4_the_three_kinds_of_traffic_stay_apart_per_card():
    """(Between pipeline stages the card bandwidth hardly matters): (a) boundary activations, (b) owner / EP hidden states, (c) weights per
    episode are three numbers per card, never pooled."""
    p = plan(66560, 44032)
    W = p.width
    for c in ("v100a", "v100b"):
        a, b, wgt = p.traffic[c]
        assert b == pytest.approx(rs_live()[c].moe_ms_per_row * W)                                                              # (b) is the measured owner share per micro-batch
        if layers_of(p, c) > 0:
            assert wgt == pytest.approx(p.xfer_ms[c])                                                                           # (c) is the lane of the weights
            assert 0.0 < a < 0.2 * b                                                                                            # (a) is small next to (b): the x4 link carries the activations easily
    first = next(st.card for st in p.stages if st.layers > 0)
    assert p.traffic[first][0] == 0.0                                                                                           # the first stage receives no hand-off
    txt = S.pf2b5k_text(p)
    assert "traffic_ms[a=boundary activations per micro-batch, b=owner/EP hidden states per micro-batch, c=weights per episode there+back]" in txt
    assert "v100b[a=" in txt and " b=" in txt and " c=" in txt


# ============================================================================================================================================
# Ae5: the chains
# ============================================================================================================================================
def test_ae5_the_standard_chain_covers_every_card_of_the_pool_and_the_best_order_is_taken_by_the_wall():
    """Decision 11.11. replaces the Ae5 subset-chain search: the STANDARD planner runs ONE chain over the whole pool, every pool card holds a layer.
    The pinned content stays the same kind of check -- the chain names exactly the pool, the plan's wall is the priced best of the chain's orders."""
    p = plan(66560, 44032)
    assert set(p.chains) == {"5090+3080a+3080b+v100a+v100b"}
    best = max(p.chains, key=lambda k: float(p.chains[k]) if p.chains[k] != "-" else 0.0)
    assert p.chain == best and abs(float(p.chains[best]) - p.tok_s) / p.tok_s < 1e-3
    assert "chains_checked=[" in S.pf2b5k_text(p) and f"subset={p.chain}" in S.pf2b5k_text(p)
    assert p.chain == "+".join(c for c in S.CARDS5 if c in cards_of(p))


def test_ae5_a_fixed_order_is_one_chain_as_before_and_no_stage_order_is_needed():
    p = plan(33792, 44032, order=("3080b", "3080a", "5090"))
    assert list(p.chains) == ["5090+3080a+3080b"] and cards_of(p) == {"5090", "3080a", "3080b"}
    q = plan(33792, 44032)                                                                                                      # nothing fixed: the planner chooses
    assert q.tok_s >= p.tok_s - 1e-6


def test_testcase_5_16k_p0_with_five_cards_is_never_slower_than_a_fixed_full_order():
    """Test case 5 (regression of the mis-ranking 'pace before fill time'), form decision 11.11.: one chain over the whole pool -- the search
    prices every order of the chain and takes the best by the wall, so its wall is <= the wall of ANY explicitly fixed order over the SAME cards
    (that order sits in the searched set). With require_all on both sides the two plans face the same fitting surface."""
    p5 = plan(16384, 0)
    pf = plan(16384, 0, order=("5090", "v100a", "v100b", "3080a", "3080b"), require_all=True)
    assert p5.wall_ms <= pf.wall_ms + 1e-6, (p5.wall_ms, pf.wall_ms)
    assert all(layers_of(p5, c) >= 1 for c in S.CARDS5), p5.stages                                                               # every card of the form holds a layer -- no dropping after the wall clock, even at 16k


# ============================================================================================================================================
# test case 6: the architect's numbers (section 4)
# ============================================================================================================================================
def test_testcase_6_65k_p44k_the_v100a_gets_a_real_range_and_the_5_card_plan_beats_the_3_card_one_by_8_percent():
    p3 = plan(66560, 44032, order=("3080b", "3080a", "5090"))
    p5 = plan(66560, 44032)
    assert p5.verdict == "stages" and layers_of(p5, "v100a") >= 8, (p5.verdict, p5.stages)
    assert p5.tok_s >= 1.08 * p3.tok_s, (p5.tok_s, p3.tok_s)


def test_testcase_6_65k_p0_the_v100a_stage_gives_more_than_6_percent():
    p3 = plan(66560, 0, order=("3080b", "3080a", "5090"))
    p5 = plan(66560, 0)
    assert layers_of(p5, "v100a") > 0 and p5.tok_s >= 1.06 * p3.tok_s


def test_testcase_6_16k_p0_still_stages_every_card_of_the_form():
    """Old Ae5 form: the subset chain without the V100s won by the wall at 16k and left them EMPTY. Decision 11.11. says otherwise: keine
    Stufe wird nach Wanduhr weggelassen -- every card of the form holds a layer, so each of the five holds at least one."""
    p = plan(16384, 0)
    assert all(layers_of(p, c) >= 1 for c in S.CARDS5), p.stages


def test_testcase_6_65k_p200k_stages_every_card_although_yarn_refuses_the_v100_qsa():
    """The YaRN refusal names why a V100 gets no QSA here -- it does NOT take the card out of the stage chain (decision 11.11.): every card
    of the form holds a layer; the refusal is carried as the named reason, the stage stays."""
    p = plan(66560, 200000)
    assert layers_of(p, "v100a") >= 1 and layers_of(p, "v100b") >= 1, p.stages
    assert "yarn>262144" in p.no_qsa["v100a"] and "yarn>262144" in p.no_qsa["v100b"], p.no_qsa                                   # the request ends at 266 560 > 262 144


# ============================================================================================================================================
# owner_follow
# ============================================================================================================================================
def _what_if_v100b(t, p0, phi):
    """The best 4-card chain that holds v100b, priced with v100b handing its own experts of the other stages' layers to those stages' cards."""
    os.environ[S.STAGE_CARDS_ENV] = "5090,3080a,3080b,v100b"
    try:
        base = plan(t, p0)
    finally:
        os.environ.pop(S.STAGE_CARDS_ENV)
    assert layers_of(base, "v100b") > 0, base.stages
    rs = rs_live()
    W = base.width
    mbs = S.micro_batches(rows_of(t), W)
    S._CTX.offers, S._CTX.dense_release = offers(), True
    try:
        v = S._follow_variant(base, ("v100b",), rows_of(t), p0, W, mbs, S.families(), rs, 1, None, p0 + t // 2, phi)
    finally:
        S._CTX.offers, S._CTX.dense_release = None, None
    return base, v


def test_owner_follow_removes_the_owner_traffic_of_the_v100b_but_the_weights_over_x4_cost_more_than_it_saves():
    """The question: (b) falls to n_c / L of itself, (c) grows by the experts that travel over the x4 link there and back -- a loss at 65k, and the whole
    expert plan (13.9 GiB x 40/48) does not fit the other cards (VRAM short, named)."""
    base, v = _what_if_v100b(66560, 0, 1.0)
    a0, b0, c0 = base.traffic["v100b"]
    a1, b1, c1 = v.traffic["v100b"]
    assert v.follow == ("v100b",) and b1 <= 0.25 * b0 and c1 >= 2.0 * c0 and a1 == a0                                           # (b) down, (c) up, (a) untouched
    assert not v.vram_ok and "5090" in v.follow_short                                                                           # all of it does not fit: named, not hidden
    assert 66560 / v.wall_ms < 66560 / base.wall_ms                                                                             # and it is slower: the x4 weights are the cost
    _b2, half = _what_if_v100b(66560, 0, 0.5)
    assert half.vram_ok and half.traffic["v100b"][1] < b0 and 66560 / half.wall_ms < 66560 / base.wall_ms


def test_owner_follow_is_priced_on_the_line_but_not_chosen_while_the_executor_cannot_move_experts():
    p = plan(66560, 44032, owner_follow=None)                                                                                   # None = the executor's capability (False today)
    assert S.exec_owner_follow()[0] is False and p.follow == ()
    assert p.follow_price is None or len(p.follow_price) == 4
    assert "owner_follow=" in S.pf2b5k_text(p)
    q = plan(66560, 44032, owner_follow=True)                                                                                   # the option chooses it only when it is the best that fits
    assert q.tok_s >= p.tok_s - 1e-6


# ============================================================================================================================================
# the line
# ============================================================================================================================================
def test_the_stage_plan_line_carries_every_new_fragment():
    p = plan(66560, 44032)
    line = S.plan_line(p, episode=3, today_ms=9000.0)
    for frag in ("subset=", "chains_checked=[", "owner_src=", "offer=[", "xfer_ms=[", "xfer_wall_ms=", "traffic_ms[a=", "owner_follow=", "host_dense_credit=", "why="):
        assert frag in line, frag
    assert " v100a=" in line and "/household" in line
