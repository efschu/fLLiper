# SPDX-License-Identifier: Apache-2.0
"""pf2bspec-b2-1113 (boot E4 / E4b, 12./13.11.): the V100 seats' boot capture was refused for want of a boot spec, and the forced episodes with a V100 stage were refused whole.

Cause 1 (E4b peer-r3 log, "BOOT-SPEC rank 3: none -- the host offer carries no boot_spec"): ``V100Peer._start_stage`` READS ``boot_spec`` from the host's handshake offer, nobody
WROTE it (every branch: readers only). Now ``formhp_pf2b_boot.pf2b_offer`` carries it, built by ``formhp_pf2b_bootspec`` from the fixed layer split with the ARM's own spec code.
Cause 2 (E4 D log, episodes 3 and 4: "V100 reading too old ... and no plan without a V100 stage"): a forced plan had no plan WITHOUT a V100 stage to swap to
(``ep.plan_no_v100`` was only made for natural stage plans); ``_maybe_force`` now makes it.

Pinned (CPU, plain pytest, never -n):
  A  the token ``FLLIPER_FORMHP_PF2B_FIXED_CUT``: parse, gaps held by the 5090, bad tokens named
  B  ``pf2b_offer`` carries a JSON-clean ``boot_spec`` the peer's reader accepts, a ``StageSpec`` builds from it, its layers are the seat's range; no spec = no key (named)
  C  the boot spec FITS the ARM's spec of an episode with the same range on other neighbours (``V100Stage.fit_reason`` is None), and does NOT fit another range (named)
  D  without a token the planner's nominal episode gives the cut: every V100 a GDN-only range (no QSA layer)
  E  the seat reports ``boot_layers``; ``refresh_capability`` hands them to the planner; the planner holds a pinned card to exactly that range (refine too), drops it named when the
     episode's QSA rule forbids the range; no pin = the free cut, unchanged
  F  a forced plan with a V100 stage gets ``ep.plan_no_v100`` and the booking swaps to it
MUTANTS (pytest.raises on the pin): the host writes no spec; the pin is ignored; the forced plan makes no plan without the V100."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


O = _load("test_formhp_pf2b_compute_1cat_owner_1110")     # _geometry(): the shared exchange geometry
B = _load("test_formhp_pf2b_compute_1cat_boot_1110")      # _boot: the boot capture on the fake adapter

from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_order as OR  # noqa: E402
from flliper.srt import formhp_pf2b_program as PG  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402

#: GDN-only ranges (the families put a QSA layer at id % 4 == 3): v100a 16..18, v100b 20..22
TOKEN = "v100a:16-19,v100b:20-23"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (BS.FIXED_CUT_ENV, BS.FIXED_W_ENV, BS.FIXED_REQS_ENV, BS.FIXED_PREFIX_ENV, BS.FIXED_V100_FREE_ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    # formhp-pf2brun-b5-1113: these pins are about a forced plan WITH a V100 stage (the all-card forced episode): the three-card start (THREE_FIRST, default 3) is switched off here, 8192 rows = the new minimum
    monkeypatch.setenv(G.FORCE_THREE_FIRST_ENV, "0")
    BS.reset_for_tests()
    S.reset_for_tests()
    G.reset_for_tests()
    C1._BOOT.update(boot=None, why="no boot capture in this test run", spec=None)
    yield
    BS.reset_for_tests()
    S.reset_for_tests()
    G.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------- A the token
def test_a_the_token_parses_and_the_gaps_belong_to_the_5090():
    assert BS.parse_cut(TOKEN) == {"v100a": (16, 19), "v100b": (20, 23)}
    chain = BS.chain_of_cut(BS.parse_cut(TOKEN))
    assert chain == [("5090", 0, 16), ("v100a", 16, 19), ("5090", 19, 20), ("v100b", 20, 23), ("5090", 23, 48)]


@pytest.mark.parametrize("bad", ["v100a", "v100a:5", "v100a:9-3", "v100a:1-2,v100a:3-4", ":1-2", "v100a:x-y"])
def test_a_a_bad_token_is_named_not_turned_into_another_split(bad):
    with pytest.raises(ValueError, match=BS.FIXED_CUT_ENV):
        BS.parse_cut(bad)


def test_a_overlap_and_a_range_beyond_the_model_are_refused():
    with pytest.raises(ValueError, match="overlaps"):
        BS.chain_of_cut({"v100a": (10, 20), "v100b": (15, 25)})
    with pytest.raises(ValueError, match="beyond"):
        BS.chain_of_cut({"v100a": (40, 60)})


# ---------------------------------------------------------------------------------------------------------------------------------------------- B the offer
def test_b_the_offer_carries_a_json_clean_boot_spec_the_peer_reader_takes(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, TOKEN)
    g = O._geometry()
    offer = BT.pf2b_offer(g, 3)
    assert "boot_spec" in offer, "the host writes the seat's boot spec (cause 1 of E4b: nobody did)"
    wire = json.loads(json.dumps(offer))                      # the handshake is JSON (write_handshake)
    spec, why = C1.boot_spec_from_offer(wire)
    assert why == "" and spec["layers"] == [16, 19] and spec["kinds"] == ["gdn", "gdn", "gdn"], (why, spec)
    sp = C1.StageSpec.from_dict(spec)                         # the peer's boot_capture builds it exactly so
    assert sp.layers == (16, 19) and sp.card == "v100" and sp.purpose == "serve" and sp.moe == "owners" and sp.weights == "bulk"
    assert sp.inbox is not None and sp.inbox.layout.width == BS.DEFAULT_W and sp.inbox.layout.framed, "a V100 receives FRAMED hand-offs"
    # pf5l3h-1114 (z1 line): the request slots are derived from the V100's free VRAM (FLLIPER_FORMHP_PF2B_FIXED_REQS_FROM_FREE, default ON): DEFAULT_REQS..MAX_DERIVED_REQS, the SAME count the boot spec writer chose
    nreq = BS.boot_reqs()
    assert BS.DEFAULT_REQS <= nreq <= BS.MAX_DERIVED_REQS and sp.nslots == nreq and {n for _w, n in sp.shapes} == set(range(1, nreq + 1))
    spec4, why4 = C1.boot_spec_from_offer(BT.pf2b_offer(g, 4))
    assert why4 == "" and spec4["layers"] == [20, 23]


def test_b_a_seat_without_a_range_gets_no_key_and_the_reason_is_named(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100a:16-19")
    g = O._geometry()
    assert "boot_spec" in BT.pf2b_offer(g, 3)
    off4 = BT.pf2b_offer(g, 4)
    assert "boot_spec" not in off4 and any("v100b" in r.getMessage() and "no range" in r.getMessage() for r in caplog.records), [r.getMessage() for r in caplog.records]
    spec, why = BS.boot_spec_for_rank(g, 1)                   # a 3080 rank is no V100 seat of the cut
    assert spec is None and "no range" in why


def test_b_a_bad_token_leaves_the_old_named_refusal_not_a_crash(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100a:9-3")
    offer = BT.pf2b_offer(O._geometry(), 3)
    assert "boot_spec" not in offer and "regions_per_episode" in offer
    spec, why = C1.boot_spec_from_offer(offer)
    assert spec is None and "boot_spec" in why


# ---------------------------------------------------------------------------------------------------------------------------------------------- C the spec fits the ARM
def _episode_spec(chain, rank, rest_tokens=96, prefix0=16, reqs=2):
    order = OR.order_from_plan(chain, 2048, 2, episode=9, max_reqs=reqs, prefix0=prefix0, rest_tokens=rest_tokens)
    ms = BT.all_owner_geometry(O._geometry())
    import dataclasses

    order = dataclasses.replace(order, parts=tuple(OR.PartCell(0, r, 0, 4096) for r in (1, 3, 4)))
    padded, _pad = EX.link_segments(order.plan_segments())
    rp = RG.plan_regions(ms, padded, PG.HandoffLayout(width=2048, depth=2), ranks=OR.RANKS, tp_world=3, host=EX.HOST, kv_depth=4, requests=reqs,
                         qsa=EX._qsa_layers(max(b for _c, _a, b in order.plan_segments())), owners=tuple(range(5)))
    return C1.spec_from_order(order, rank, rp)


def _held(sp):
    """The held stage's face ``fit_reason`` reads: warm, its spec, the capacity the boot's pools were made for (V100Stage.__init__)."""
    pg = C1.Pages(sp.reqs, sp.g)
    cap = dict(nslots=int(sp.nslots), pages=int(pg.pages_total), ipages=int(pg.ipages_total), ppr=int(pg.ppr), ippr=int(pg.ippr), max_seq=int(sp.max_seq),
               prefix_end=int(sp.prefix_end), rope_rows=int(C1.rope_rows(sp)))
    return types.SimpleNamespace(state="warm", spec=sp, cap=cap, attn_layers=[l for l, k in zip(range(sp.layers[0], sp.layers[1]), sp.kinds) if k == "qsa"])


def test_c_the_boot_spec_fits_an_episode_of_the_same_range_on_other_neighbours(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, TOKEN)
    spec, why = BS.boot_spec_for_rank(O._geometry(), 3)
    assert why == ""
    held = _held(C1.StageSpec.from_dict(spec))
    # the episode: the SAME v100a range, other neighbours (a 3080 in front, the 5090 behind), another extent
    ep = _episode_spec([("3080a", 0, 16), ("v100a", 16, 19), ("5090", 19, 48)], 3)
    assert ep.layers == (16, 19)
    assert C1.V100Stage.fit_reason(held, ep) is None, "the ARM's spec of an episode with the boot range must be a warm rewire"


def test_c_another_range_is_refused_by_name(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, TOKEN)
    held = _held(C1.StageSpec.from_dict(BS.boot_spec_for_rank(O._geometry(), 3)[0]))
    ep = _episode_spec([("5090", 0, 20), ("v100a", 20, 23), ("3080a", 23, 48)], 3)
    why = C1.V100Stage.fit_reason(held, ep)
    assert why is not None and "layers/kinds differ" in why


# ---------------------------------------------------------------------------------------------------------------------------------------------- D the planner's nominal cut
def test_d_without_a_token_the_planners_nominal_episode_gives_gdn_only_v100_ranges():
    chain, src = BS.fixed_chain(BS.DEFAULT_W, BS.DEFAULT_REQS, BS.DEFAULT_PREFIX)
    assert chain is not None, src
    assert "planner's nominal episode" in src
    assert sum(b - a for _c, a, b in chain) == S.LAYERS and chain[0][1] == 0 and chain[-1][2] == S.LAYERS
    fam = S.families()
    v100 = [(c, a, b) for c, a, b in chain if c in S.V100_CARDS]
    assert {c for c, _a, _b in v100} == set(S.V100_CARDS), chain
    for c, a, b in v100:
        assert not any(fam[l] for l in range(a, b)), f"{c}[{a},{b}) holds a QSA layer: the nominal cut is GDN-only (valid for every episode)"
        assert 1 not in range(a, b), "no PLE layer on a V100"
    for rank, card in ((3, "v100a"), (4, "v100b")):
        spec, why = BS.boot_spec_for_rank(O._geometry(), rank)
        want = [(a, b) for c, a, b in v100 if c == card]
        assert why == "" and [tuple(spec["layers"])] == want[:1], (why, spec and spec["layers"], want)


def test_d_the_nominal_cut_is_cached_and_both_seats_see_one_split():
    g = O._geometry()
    a = BS.boot_spec_for_rank(g, 3)[0]
    b = BS.boot_spec_for_rank(g, 4)[0]
    assert a is not None and b is not None
    assert a["layers"][1] <= b["layers"][0] or b["layers"][1] <= a["layers"][0], ("the two seats' ranges must not overlap", a["layers"], b["layers"])
    assert BS._CACHE["cut"] is not None


# ---------------------------------------------------------------------------------------------------------------------------------------------- E report + pin
def test_e_the_seat_reports_the_range_it_captured():
    bs, *_x = B._boot()
    info = C1.stage_compute_info()
    assert info["boot_capture"] == 1 and info["boot_layers"] == [4, 8], info
    C1._BOOT.update(boot=None, why="x")
    assert "boot_layers" not in C1.stage_compute_info()


def test_e_refresh_capability_hands_the_reported_ranges_to_the_planner():
    replies = [{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19]}},
               {"rank": 4, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1}}]
    Q.refresh_capability(replies)
    assert dict(S.boot_ranges()) == {"v100a": (16, 19)}
    Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1}}])
    assert dict(S.boot_ranges()) == {}, "the whole current set REPLACES: a seat that reports none is free again"


def test_e_set_boot_ranges_leaves_out_junk_and_never_pins_the_host():
    S.set_boot_ranges({"v100a": [16, 19], "5090": [0, 4], "v100b": [5, 5], "3080a": "x"})
    assert dict(S.boot_ranges()) == {"v100a": (16, 19)}


def _plan(**kw):
    return S.plan([13440, 13440], 0, requests=1, v100_qsa=kw.pop("v100_qsa", False), min_gain=-1.0e9, rs=S.rates(v100_free={"v100a": (6000.0, "t", 0), "v100b": (6000.0, "t", 0)}), **kw)


def test_e_the_planner_holds_a_pinned_card_to_exactly_its_range():
    free = _plan()
    assert free.verdict == "stages"
    got = {st.card: (st.l0, st.l1) for st in free.stages if st.layers > 0}
    assert {"v100a", "v100b"} <= set(got)
    assert (got["v100a"], got["v100b"]) != ((16, 19), (20, 23)), "the pin must make a difference here (else the test pins nothing)"
    S.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    pinned = _plan()
    assert pinned.verdict == "stages", pinned.reason
    pv = [(st.card, st.l0, st.l1) for st in pinned.stages if st.card in S.V100_CARDS and st.layers > 0]
    assert sorted(pv) == [("v100a", 16, 19), ("v100b", 20, 23)], pv
    assert sum(st.layers for st in pinned.stages) == S.LAYERS


def test_e_a_pinned_card_is_not_held_to_the_weight_budget():
    """Room is no refusal reason (decision 11.11.): the fixed range stands with a free figure far below its weights; the need rides on the plan."""
    S.set_boot_ranges({"v100a": (16, 19)})
    p = S.plan([13440, 13440], 0, requests=1, v100_qsa=False, min_gain=-1.0e9, rs=S.rates(v100_free={"v100a": (10.0, "t", 0), "v100b": (6000.0, "t", 0)}))
    assert p.verdict == "stages" and [(st.l0, st.l1) for st in p.stages if st.card == "v100a" and st.layers > 0] == [(16, 19)], p.reason


def test_e_an_episode_whose_qsa_rule_forbids_the_pinned_range_drops_the_card_named():
    S.set_boot_ranges({"v100a": (16, 20)})                      # layer 19 is a QSA layer
    p = _plan(v100_qsa=False)                                   # no V100 QSA this episode
    assert "v100a" in p.dropped and "boot range [16,20)" in p.dropped["v100a"], p.dropped
    assert not any(st.card == "v100a" and st.layers > 0 for st in p.stages)


def test_e_no_pin_is_the_free_cut_unchanged():
    a = [(st.card, st.l0, st.l1) for st in _plan().stages]
    S.set_boot_ranges({"v100a": (16, 19)})
    S.set_boot_ranges(None)
    b = [(st.card, st.l0, st.l1) for st in _plan().stages]
    assert a == b


# ---------------------------------------------------------------------------------------------------------------------------------------------- F forced plan without the V100
class _Plan:
    def __init__(self, verdict, stages):
        self.verdict, self.reason = verdict, "gain -22.6 % below 10 %"
        self.stages = [types.SimpleNamespace(card=c, l0=a, l1=b, layers=b - a) for c, a, b in stages]
        self.tok_s, self.pf2a_tok_s, self.gain = 3000.0, 4000.0, -0.25


FIVE = (("5090", 0, 20), ("v100a", 20, 30), ("v100b", 30, 39), ("3080a", 39, 44), ("3080b", 44, 48))
THREE = (("5090", 0, 24), ("3080a", 24, 36), ("3080b", 36, 48))


def _fake_S(calls):
    def plan(rows, prefix0, **kw):
        calls.append(kw)
        if not kw.get("cards"):
            return _Plan("pf2a", ())
        if any(c in S.V100_CARDS for c in kw["cards"]):
            return _Plan("stages", FIVE)
        return _Plan("stages", THREE)

    return types.SimpleNamespace(plan=plan, rates=lambda v100_free=None: ("rates", v100_free), CARDS5=S.CARDS5, V100_CARDS=S.V100_CARDS,
                                 pf2b_excluded=lambda: {}, _NO_STAGE={})


def _force(calls=None):
    calls = [] if calls is None else calls
    ep = G.Episode(8192, 155328)
    v100 = {"v100a": (2273.0, "nvml", 0), "v100b": (8603.0, "nvml", 0)}
    fp = G._maybe_force(ep, [8192], _Plan("pf2a", ()), _fake_S(calls), v100=v100, caps=None, offers=None)
    return ep, fp, calls


def test_f_a_forced_plan_with_a_v100_stage_gets_its_plan_without_it():
    ep, fp, calls = _force()
    assert fp is not None and any(st.card in S.V100_CARDS for st in fp.stages)
    assert ep.plan_no_v100 is not None, "boot E4 episodes 3 and 4: 'no plan without a V100 stage' -- a forced episode must have one"
    assert not any(st.card in S.V100_CARDS and st.layers > 0 for st in ep.plan_no_v100.stages) and ep.plan_no_v100.verdict == "stages"
    alt = calls[-1]
    assert not (set(alt["cards"]) & S.V100_CARDS) and alt["min_gain"] <= -1.0e8, "the same forced set minus the V100 cards, no gain threshold"


def test_f_the_booking_swaps_to_it_when_the_v100_reading_is_too_old():
    ep, fp, _calls = _force()
    ep.plan = fp
    assert G.use_plan_without_v100(ep, {"v100a": 21505.0, "v100b": 21499.0}, 2500.0) is True
    assert ep.plan is ep.plan_no_v100 and not any(st.card in S.V100_CARDS for st in ep.plan.stages)


def test_f_a_forced_plan_without_a_v100_stage_makes_no_second_plan():
    calls = []
    ep = G.Episode(8192, 0)
    fp = G._maybe_force(ep, [8192], _Plan("pf2a", ()), _fake_S(calls), v100={}, caps=None, offers=None)   # no V100 figure: the forced set is the 5090 + the 3080s
    assert fp is not None and not any(st.card in S.V100_CARDS for st in fp.stages)
    assert len(calls) == 1, "only the forced plan is priced: there is no V100 stage to drop"
    assert getattr(ep, "plan_no_v100", None) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------- MUTANTS
def test_mutant_the_host_writes_no_spec(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, TOKEN)
    monkeypatch.setattr(BS, "boot_spec_for_rank", lambda *a, **k: (None, "mutant"))
    with pytest.raises(AssertionError):
        assert "boot_spec" in BT.pf2b_offer(O._geometry(), 3)


def test_mutant_the_pin_is_ignored(monkeypatch):
    monkeypatch.setattr(S, "set_boot_ranges", lambda ranges=None: S.boot_ranges())
    with pytest.raises(AssertionError):
        Q.refresh_capability([{"rank": 3, "pf2b_stage": 1, "pf2b_stage_info": {"qsa": 1, "boot_layers": [16, 19]}}])
        assert dict(S.boot_ranges()) == {"v100a": (16, 19)}


def test_mutant_the_planner_does_not_consult_the_pin(monkeypatch):
    S.set_boot_ranges({"v100a": (16, 19), "v100b": (20, 23)})
    monkeypatch.setattr(S, "_BOOT_RANGES", {})
    with pytest.raises(AssertionError):
        pv = [(st.card, st.l0, st.l1) for st in _plan().stages if st.card in S.V100_CARDS and st.layers > 0]
        assert sorted(pv) == [("v100a", 16, 19), ("v100b", 20, 23)]


def test_mutant_the_forced_plan_makes_no_plan_without_the_v100(monkeypatch):
    monkeypatch.setattr(G, "_has_v100_stage", lambda p, S_: False)
    with pytest.raises(AssertionError):
        ep, _fp, _c = _force()
        assert getattr(ep, "plan_no_v100", None) is not None


def test_mutant_a_spec_of_another_range_would_not_fit(monkeypatch):
    """The fit pin has teeth: a boot spec cut from another range than the episode's is refused by name."""
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100a:20-23")
    held = _held(C1.StageSpec.from_dict(BS.boot_spec_for_rank(O._geometry(), 3)[0]))
    ep = _episode_spec([("3080a", 0, 16), ("v100a", 16, 19), ("5090", 19, 48)], 3)
    with pytest.raises(AssertionError):
        assert C1.V100Stage.fit_reason(held, ep) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------- (268) the model facts
def _fake_runner(gate="sigmoid", with_gdn=True):
    norm = types.SimpleNamespace(activation=gate)
    layers = [types.SimpleNamespace(self_attn=object())] + ([types.SimpleNamespace(linear_attn=types.SimpleNamespace(norm=norm, output_gate_type=gate))] if with_gdn else [])
    cfg = types.SimpleNamespace(hidden_act="silu", norm_topk_prob=True, rms_norm_eps=1e-6)
    inner = types.SimpleNamespace(layers=layers, config=cfg, _dflash_completed_layer_ids=[])
    return types.SimpleNamespace(model=types.SimpleNamespace(model=inner), model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(rope_theta=1.0e7)))


def test_268_the_host_reads_the_gate_from_the_live_module_and_tells_it_in_offer_and_boot_spec(monkeypatch, caplog):
    """formhp-pf2b-v100gate-1126: the GDN norm's output gate is a MODEL fact (NF: sigmoid) the V100 stage re-implements -- the host tells it."""
    import logging

    monkeypatch.setenv(BS.FIXED_CUT_ENV, TOKEN)
    monkeypatch.setitem(BT._HOST, "model_facts", None)
    assert BT.host_model_facts() == {} and "model" not in BT.pf2b_offer(O._geometry(), 3)
    with caplog.at_level(logging.INFO):
        BT.register_model(_fake_runner("sigmoid"))
    assert BT.host_model_facts() == {"gdn_gate": "sigmoid", "hidden_act": "silu", "norm_topk_prob": True, "rms_norm_eps": 1e-6}
    assert any("FORMHP-PF2B-MODELFACTS" in r.getMessage() and "gdn_gate=sigmoid" in r.getMessage() for r in caplog.records)
    offer = json.loads(json.dumps(BT.pf2b_offer(O._geometry(), 3)))               # the handshake is JSON
    assert offer["model"]["gdn_gate"] == "sigmoid" and offer["boot_spec"]["model"]["gdn_gate"] == "sigmoid"
    sp = C1.StageSpec.from_dict(offer["boot_spec"])
    assert sp.gdn_gate == "sigmoid" and sp.gdn_gate_src == "told"
    # the peer builds every episode's spec with the SAME offer (spec_dict_of_segment copies offer["model"]): the gate is baked into the boot graphs
    import inspect

    src = inspect.getsource(C1.spec_dict_of_segment)
    assert 'offer.get("model")' in src and 'd["model"]' in src
    held = _held(sp)
    ep = _episode_spec([("3080a", 0, 16), ("v100a", 16, 19), ("5090", 19, 48)], 3)       # an episode spec WITHOUT the facts: the checkpoint's sigmoid
    assert ep.gdn_gate == "sigmoid" and ep.gdn_gate_src == "default" and C1.V100Stage.fit_reason(held, ep) is None
    # a model whose module says swish is told as swish (the stage then computes swish: test_268 in test_formhp_v100_qsa_1109) -- and a held stage
    # captured with it does not take an episode of the other gate
    BT.register_model(_fake_runner("swish"))
    spec_sw = BT.pf2b_offer(O._geometry(), 3)["boot_spec"]
    assert spec_sw["model"]["gdn_gate"] == "swish"
    assert C1.V100Stage.fit_reason(_held(C1.StageSpec.from_dict(spec_sw)), ep) == "gdn_gate differs"
    # (268b) a rank without a GDN module (an expert peer, a V100 seat's process -- where the seat's boot spec is written, Z1D62) reads the config
    r = _fake_runner("sigmoid", with_gdn=False)
    r.model.model.config.output_gate_type = "sigmoid"
    BT.register_model(r)
    assert BT.host_model_facts()["gdn_gate"] == "sigmoid"
    assert C1.StageSpec.from_dict(BT.pf2b_offer(O._geometry(), 3)["boot_spec"]).gdn_gate_src == "told"
    r.model.model.config.output_gate_type = None                      # the config's None = the norm class's own default
    BT.register_model(r)
    assert BT.host_model_facts()["gdn_gate"] == "swish"
    # nothing readable: no key, the peer's named default
    BT.register_model(types.SimpleNamespace(model=None, model_config=None))
    assert BT.host_model_facts() == {} and "model" not in BT.pf2b_offer(O._geometry(), 3)


# ---------------------------------------------------------------------------------------------------------------------------------------------- (308) the capture layers
#: the cut of the chain ``g25ur38``: v100b [24,28) holds the DFLASH capture layer 25, v100a [36,40) none (the model's ids: [5, 15, 25, 35, 45])
G25U = "v100b:24-28,v100a:36-40"
G25U_CHAIN = [("5090", 0, 24), ("v100b", 24, 28), ("3080a", 28, 36), ("v100a", 36, 40), ("3080b", 40, 48)]
AUX_IDS = [5, 15, 25, 35, 45]


def _episode_spec_aux(chain, rank, aux_ids, rest_tokens=96, prefix0=16, reqs=2):
    """The ARM's spec of an episode as the V100 builds it (formhp_pf2b_compute_1cat: the order's aux = bool(ids), the region plan with the capture
    ids, the offer naming them)."""
    import dataclasses

    order = OR.order_from_plan(chain, 2048, 2, episode=9, max_reqs=reqs, prefix0=prefix0, rest_tokens=rest_tokens, aux=bool(aux_ids))
    ms = BT.all_owner_geometry(O._geometry())
    order = dataclasses.replace(order, parts=tuple(OR.PartCell(0, r, 0, 4096) for r in (1, 3, 4)))
    padded, _pad = EX.link_segments(order.plan_segments())
    rp = RG.plan_regions(ms, padded, PG.HandoffLayout(width=2048, depth=2), ranks=OR.RANKS, tp_world=3, host=EX.HOST, kv_depth=4, requests=reqs,
                         qsa=EX._qsa_layers(max(b for _c, _a, b in order.plan_segments())), aux_layers=tuple(aux_ids), owners=tuple(range(5)))
    return C1.spec_from_order(order, rank, rp, offer=({"dflash_layers": list(aux_ids)} if aux_ids else {}))


def test_308_the_boot_spec_names_the_capture_layer_of_the_seats_range(monkeypatch, caplog):
    """Z1D80: "card=v100b episode=1 ARM refused: ... StageRefused: warm rewire refused: aux capture layers differ" -- the boot spec was
    built with aux=False, the episode's ARM spec names layer 25."""
    import logging

    monkeypatch.setenv(BS.FIXED_CUT_ENV, G25U)
    monkeypatch.delenv(BS.BOOT_AUX_ENV, raising=False)
    monkeypatch.setitem(BT._HOST, "aux_ids", list(AUX_IDS))
    with caplog.at_level(logging.INFO):
        spec_b, why = BS.boot_spec_for_rank(O._geometry(), 4)
    assert why == "" and tuple(spec_b["layers"]) == (24, 28)
    assert [int(x) for x in spec_b["aux"]["layers"]] == [25] and "aux" in spec_b["credit_wait"]
    assert "bakes the DFLASH capture of layer(s) [25]" in caplog.text
    json.dumps(spec_b)                                            # the offer travels as JSON
    spec_a, why = BS.boot_spec_for_rank(O._geometry(), 3)
    assert why == "" and spec_a.get("aux") is None, "v100a's range [36,40) holds no capture id"


def test_308_the_boot_spec_fits_the_episodes_arm_spec_with_a_capture_layer(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, G25U)
    monkeypatch.setitem(BT._HOST, "aux_ids", list(AUX_IDS))
    for rank in (4, 3):
        held = _held(C1.StageSpec.from_dict(BS.boot_spec_for_rank(O._geometry(), rank)[0]))
        ep = _episode_spec_aux(G25U_CHAIN, rank, AUX_IDS)
        assert C1.V100Stage.fit_reason(held, ep) is None, f"rank {rank}: the first ARM of the boot must be a warm rewire"
    ep_b = _episode_spec_aux(G25U_CHAIN, 4, AUX_IDS)
    assert [int(x) for x in ep_b.aux["layers"]] == [25]


def test_308_mutant_the_boot_spec_without_aux_is_the_refusal_of_z1d80(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, G25U)
    monkeypatch.setitem(BT._HOST, "aux_ids", list(AUX_IDS))
    monkeypatch.setenv(BS.BOOT_AUX_ENV, "0")                       # the form before (308)
    spec_b, why = BS.boot_spec_for_rank(O._geometry(), 4)
    assert why == "" and spec_b.get("aux") is None
    held = _held(C1.StageSpec.from_dict(spec_b))
    assert C1.V100Stage.fit_reason(held, _episode_spec_aux(G25U_CHAIN, 4, AUX_IDS)) == "aux capture layers differ"


def test_308_a_model_without_capture_ids_gets_the_boot_spec_of_before(monkeypatch):
    monkeypatch.setenv(BS.FIXED_CUT_ENV, G25U)
    for ids in ([], None):
        monkeypatch.setitem(BT._HOST, "aux_ids", ids)
        spec_b, why = BS.boot_spec_for_rank(O._geometry(), 4)
        assert why == "" and spec_b.get("aux") is None
        assert C1.V100Stage.fit_reason(_held(C1.StageSpec.from_dict(spec_b)), _episode_spec_aux(G25U_CHAIN, 4, [])) is None
    assert BS.boot_aux_ids([25, 5, 5]) == (5, 25) and BS.boot_aux_ids(None) == () and BS.boot_aux_ids(["x"]) == ()


def test_312_the_v100s_aux_link_has_the_routes_depth_in_the_boot_spec_and_in_the_episodes(monkeypatch):
    """(312): the aux route carries its depth (formhp_pf2b_regions.aux_link_depth); the boot spec and the ARM spec read the same route."""
    monkeypatch.setenv(BS.FIXED_CUT_ENV, G25U)
    monkeypatch.setitem(BT._HOST, "aux_ids", list(AUX_IDS))
    monkeypatch.delenv(RG.AUX_LINK_DEPTH_ENV, raising=False)
    spec_b, why = BS.boot_spec_for_rank(O._geometry(), 4)
    ep = _episode_spec_aux(G25U_CHAIN, 4, AUX_IDS)
    assert why == "" and int(spec_b["aux"]["depth"]) == int(ep.aux["depth"]) == 4
    L = EX.byte_layout(int(ep.aux["nbytes"]), depth=4, framed=bool(ep.aux["framed"]))
    assert L.hc_row_bytes >= 2048 * RG.AUX_HIDDEN * 2, "one block's capture of layer 25 is ONE put"
    assert C1.V100Stage.fit_reason(_held(C1.StageSpec.from_dict(spec_b)), ep) is None
    monkeypatch.setenv(RG.AUX_LINK_DEPTH_ENV, "off")
    assert int(_episode_spec_aux(G25U_CHAIN, 4, AUX_IDS).aux["depth"]) == 2

