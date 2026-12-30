"""formhp-pf2b-runner-1108 S1a: the STAGE PLANNER of the prefill stage pipeline (formhp_pf2b_stages).

The planner's own contract, no equality with an old path (no bit-equality / determinism acceptance):

* PF2a (all dense on the 5090) is the baseline in the same flow shop; one micro-batch has nothing to pipeline -> verdict pf2a;
* a long episode is cut over the stage cards: the layers sum to the model's, every range is contiguous, QSA layers are where the layout puts them,
  the pipeline beats PF2a by the margin, the line names the bound;
* a deeper prefix moves layers toward the 5090 (the 3080's QSA is 4.4x slower with a prefix, only 2.3x for GDN) -- the named direction;
* a V100 stage (S2, fp16 / 1Cat) takes no QSA layer unless it REPORTS the capability (planner P3 09.11.; rewritten from "never": QSA on a V100 is
  priced, see test_formhp_pf2b_stages_v100qsa_1109.py) and never swaps with the 5090 (other driver, no P2P);
* the user reserve is respected: a 3080 whose reserve eats its swap room gets fewer layers or none;
* the live rate: rank-0 PREFILLCLOCK rounds update the 5090's owner rate (EWMA), short rounds do not;
* the episode hook prices off the calling thread, writes the ON line once and the FORMHP-PF2B-STAGES line with its fields (mutant: a field
  missing -> red), books FEATURE-EFFECT pf2b-stages; switch off -> nothing;
* the wiring: formhp_chunk_fit's episode end and formhp_cold_stream's PREFILLCLOCK end call the planner.
"""

from __future__ import annotations

import logging
import os
import re
import time

import pytest

from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
SRT = os.path.join(ROOT, "python", "flliper", "srt")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (S.ENV, S.RUNNER_ENV, S.ORDER_ENV):
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def test_layout_is_the_flip_planners_every_fourth_layer_qsa():
    fam = S.families()
    assert len(fam) == 48 and sum(fam) == 12
    assert [i for i, a in enumerate(fam) if a] == list(range(3, 48, 4))


def test_one_micro_batch_stays_pf2a_and_pf2a_is_the_same_flow_shop():
    p = S.plan([4096], 0, widths=(4096,))
    assert p.verdict == "pf2a" and p.micro_batches == 1
    one = S.plan([65536], 32768, order=("5090",), widths=(4096,))
    assert one.wall_ms == pytest.approx(one.pf2a_ms, rel=1e-6)   # all layers on the 5090 IS the PF2a price


def test_long_episode_is_cut_over_the_cards_and_beats_pf2a():
    p = S.plan([13440] * 5, 32768)
    assert p.verdict == "stages", p.reason
    assert sum(s.layers for s in p.stages) == 48
    edges = [s.l0 for s in p.stages] + [p.stages[-1].l1]
    assert edges == sorted(edges) and edges[0] == 0 and edges[-1] == 48   # contiguous ranges in stage order
    fam = S.families()
    rs = S.rates()                                                    # the same figures the order-less plan priced with
    for s in p.stages:
        assert s.attn == sum(1 for l in range(s.l0, s.l1) if fam[l])
    # Decision 11.11.: the standard planner plans over ALL cards of the form -- one chain over the whole pool, every pool card holds layers, none is left
    # out by the wall clock. The expected cards follow the FORM's rates (pool = the cards with a current figure), never a hardwired count.
    cards_of_form = {c for c in rs if c not in rs.unmeasured}
    assert set(s.card for s in p.stages if s.layers) == cards_of_form
    assert p.chain == "+".join(c for c in S.CARDS5 if c in cards_of_form)               # the single chain names exactly the pool
    assert all(s.layers > 0 for s in p.stages)
    assert all(s.attn > 0 for s in p.stages if s.card not in S.V100_CARDS)  # the CUDA cards carry attention ...
    # ... no V100 has reported the QSA capability (P3, 09.11.; was: "GDN layers only" by the GDN_ONLY constant, now by the capability) -> GDN layers only
    assert all(s.attn == 0 for s in p.stages if s.card in S.V100_CARDS)
    assert p.wall_ms < p.pf2a_ms * (1.0 - S.MIN_GAIN)
    assert p.tok_s > p.pf2a_tok_s * 1.25 and p.bound in ("5090", "3080a", "3080b")
    first = next(st.card for st in p.stages if st.layers)
    host_inboxes = sum(1 for i, st in enumerate(p.stages) if st.card == "5090" and st.layers and st is not p.stages[0]) * S.inbox_mib(p.width)
    assert p.vram_ok and p.swap_mib["3080a"] > 0
    assert p.need_mib["5090"] == pytest.approx(sum(p.swap_mib.values()) + (host_inboxes if first != "5090" or host_inboxes else 0.0))


def test_more_owner_work_means_fewer_dense_layers(monkeypatch):
    """The cut balances each card's TOTAL load -- the card with more expert-owner work (the 5090) gets fewer dense layers.
    Strict when VRAM does not bind (a large 5090 room); with today's room the 3080 ranges sit at their swap budget, then it may only not grow."""
    import dataclasses as dc

    base = S.rates()
    heavy = dict(base, **{"5090": dc.replace(base["5090"], moe_ms_per_row=2.0 * base["5090"].moe_ms_per_row)})
    host = lambda p: next(s.layers for s in p.stages if s.card == "5090")
    a = S.plan([16384] * 4, 0, widths=(4096,))
    b = S.plan([16384] * 4, 0, widths=(4096,), rs=heavy)
    assert host(b) <= host(a)
    assert all(0 < v <= 100.5 for v in [100.0 * x / a.steady_ms for x in a.busy_ms.values()])
    monkeypatch.setattr(S, "HOST_ROOM_MIB", 40000.0)
    monkeypatch.setattr(S, "SWAP_CEILING_FRAC", 0.9)
    a2 = S.plan([16384] * 4, 0, widths=(4096,))
    b2 = S.plan([16384] * 4, 0, widths=(4096,), rs=heavy)
    assert host(b2) < host(a2)


def test_deeper_prefix_moves_layers_to_the_5090():
    shallow = S.plan([16384] * 4, 0, widths=(4096,))
    deep = S.plan([16384] * 4, 131072, widths=(4096,))
    host = lambda p: next(s.layers for s in p.stages if s.card == "5090")
    assert host(deep) >= host(shallow)
    assert deep.tok_s < shallow.tok_s


def test_v100_stage_takes_no_qsa_and_no_swap():
    p = S.plan([16384] * 4, 0, order=("v100a", "5090", "3080a", "3080b"), widths=(4096,))
    v = next(s for s in p.stages if s.card == "v100a")
    assert v.attn == 0
    assert p.swap_mib.get("v100a", 0.0) == 0.0
    if v.layers:
        assert p.need_mib["v100a"] <= p.limit_mib["v100a"]


def test_user_reserve_is_respected():
    """Decision 11.11.: the reserve still lands in the card's limit -- but a tight reserve no longer drops the card's stage: every card of
    the form keeps at least one layer and the short rides on the plan (need_mib / limit_mib) for the episode's booking."""
    free = S.plan([16384] * 4, 32768, widths=(4096,))
    big = S.SWAP_CEILING_FRAC * S.SEED["3080a"].expert_mib  # the reserve eats the whole swap room of 3080a
    tight = S.plan([16384] * 4, 32768, widths=(4096,), reserve_mib={"3080a": big})
    a_tight = next((s.layers for s in tight.stages if s.card == "3080a"), 0)
    assert a_tight >= 1                                                        # the card keeps a stage even under the eaten swap room
    assert tight.limit_mib["3080a"] <= free.limit_mib["3080a"] + 1e-6          # the reserve still shrinks the limit


def test_live_rate_ewma_from_prefillclock_rounds():
    s0 = S.rates()["5090"].moe_ms_per_row
    S.note_round(4096, 500.0, 500.0, 0.0)   # below LIVE_MIN_ROWS: ignored
    assert S.rates()["5090"].moe_ms_per_row == pytest.approx(s0) and S.rates()["5090"].src == "S"
    S.note_round(13440, 373.0, 158.0, 35.0)
    r1 = S.rates()["5090"]
    assert r1.src == "G" and r1.moe_ms_per_row == pytest.approx(566.0 / 13440)
    S.note_round(13440, 2 * 373.0, 2 * 158.0, 2 * 35.0)
    assert S.rates()["5090"].moe_ms_per_row == pytest.approx((0.8 + 0.2 * 2) * 566.0 / 13440)


def test_bad_order_is_refused(monkeypatch):
    monkeypatch.setenv(S.ORDER_ENV, "3080a,3080b")
    with pytest.raises(ValueError):
        S.stage_order()
    monkeypatch.setenv(S.ORDER_ENV, "v100a,5090,3080a,3080b")
    assert S.stage_order() == ("v100a", "5090", "3080a", "3080b")


FIELDS = ("episode=", "tokens=", "verdict=", "width=", "order=", "layers=", "attn=", "ranges=", "steady_ms=", "wall_ms=", "tok_s=", "pf2a_ms=",
          "pf2a_tok_s=", "today_tok_s=", "soll=", "bound=", "busy_pct=", "swap_gib=", "vram_mib[need/limit]=", "runner=")


def _wait(pred, s=10.0):
    t0 = time.time()
    while time.time() - t0 < s:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_episode_hook_prices_off_thread_on_line_once_and_effect(caplog, monkeypatch):
    booked = []
    from flliper.srt import feature_effect as fe

    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": booked.append((name, key, v)))
    caplog.set_level(logging.INFO, logger=S.__name__)
    assert S.note_episode([13440] * 5, 14000.0, episode=7, prefix0=32768)
    assert S.note_episode([13440] * 5, 14000.0, episode=8, prefix0=32768)
    assert _wait(lambda: S._STATE["lines"] >= 2)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(S.MARK)]
    on = [l for l in lines if " ON (" in l]
    ep = [l for l in lines if " episode=" in l]
    assert len(on) == 1 and len(ep) == 2
    for f in FIELDS:
        assert f in ep[0], f"field {f!r} missing from the line"
    assert re.search(r"verdict=stages ", ep[0]) and "today_tok_s=4800" in ep[0]
    assert booked and booked[0][0] == S.EFFECT_NAME and booked[0][1] == "tok_s:ge12k" and booked[0][2] > 6500


def test_line_mutant_missing_field_is_red():
    p = S.plan([13440] * 5, 32768)
    line = S.plan_line(p, episode=1, today_ms=14000.0)
    mutant = line.replace(" steady_ms=", " ")
    assert all(f in line for f in FIELDS)
    assert not all(f in mutant for f in FIELDS)


def test_switch_off_books_nothing(monkeypatch):
    monkeypatch.setenv(S.ENV, "0")
    assert S.note_episode([13440] * 5, 14000.0) is False
    assert S._STATE["episodes"] == 0


def test_wiring_episode_end_and_prefillclock():
    src_cf = open(os.path.join(SRT, "formhp_chunk_fit.py")).read()
    src_cs = open(os.path.join(SRT, "layers", "moe", "formhp_cold_stream.py")).read()
    assert "_pf2bs.note_episode(" in src_cf and "formhp_pf2b_stages" in src_cf
    assert "_pf2bs.note_round(" in src_cs
    # the episode hook sits in the finally of the long-rest end, next to the prompt-split price (never on the decode path)
    i = src_cf.index("_pf2bs.note_episode(")
    assert src_cf.rfind("_psplit.note_episode_end(", 0, i) > src_cf.rfind("def ", 0, i)


def test_v100_graph_bench_rates_replace_the_estimate(tmp_path, monkeypatch):
    """The V100 run under CUDA graphs -- the eager wheel rate never enters the cut. Planner P2 (09.11., rewritten from "the estimate src E
    is replaced by the JSON"): the seed IS the graph measurement (src G) for good; a later measurement (the JSON) keeps replacing its numbers,
    the QSA time converted to the prefix-free base with the JSON's ``prefix``."""
    import json

    assert S.SEED["v100a"].src == "G" and S.SEED["v100a"].layer_ms(False, 4096, 0) < 20.0   # not the eager 24.6
    f = tmp_path / "v100a.json"
    f.write_text(json.dumps({"label": "v100a", "results": [{"layer": "gdn", "width": 4096, "graph_ms": 11.0, "eager_ms": 23.0},
                                                             {"layer": "gdn", "width": 2048, "graph_ms": 5.6, "eager_ms": 12.0},
                                                             {"layer": "qsa", "width": 4096, "graph_ms": 110.0, "eager_ms": 115.0}]}))
    monkeypatch.setenv(S.V100_GRAPH_ENV, str(f) + "," + str(tmp_path / "missing.json"))
    r = S.rates()
    assert r["v100a"].src == "G" and r["v100a"].layer_ms(False, 4096, 0) == pytest.approx(11.0)
    assert r["v100a"].layer_ms(True, 4096, 0) == pytest.approx(110.0 - S.SEED["v100a"].qsa_per_1k * 32.768)   # the bench ran at prefix 32768
    assert r["v100b"].src == "G" and r["v100b"].gdn == S.SEED["v100b"].gdn                                  # untouched: the seed


def test_segments_never_worse_cover_the_layers_and_keep_the_rules(monkeypatch):
    """A card may own several non-contiguous segments when that relieves the busiest card; every extra hand-off is
    priced. With the switch on the plan is never worse than contiguous; any multi-segment cut covers 0..48 in order, keeps every card, keeps V100
    segments GDN-only and fits VRAM."""
    rs = S.rates()                                                    # the same figures the order-less plans priced with
    for rows, p0 in (([13440] * 5, 0), ([13440] * 5, 32768), ([13440] * 10, 0)):
        monkeypatch.setenv(S.SEGMENTS_ENV, "0")
        off = S.plan(rows, p0, widths=(4096,))
        monkeypatch.setenv(S.SEGMENTS_ENV, "1")
        on = S.plan(rows, p0, widths=(4096,))
        assert on.wall_ms <= off.wall_ms + 1e-6
        edges = [(st.l0, st.l1) for st in on.stages]
        assert edges[0][0] == 0 and edges[-1][1] == 48 and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
        # Decision 11.11.: every card of the pool keeps its layers -- also in the refined (multi-segment) cut; expected from the FORM's rates, never counted by hand
        cards_of_form = {c for c in rs if c not in rs.unmeasured}
        assert {st.card for st in on.stages if st.layers} == cards_of_form
        assert all(st.attn == 0 for st in on.stages if st.card in S.V100_CARDS)   # no V100 reported the capability (was GDN_ONLY, P3 09.11.)
        assert on.vram_ok
        assert all(a.card != b.card for a, b in zip(on.stages, on.stages[1:]))   # neighbours merged


def test_segment_estimate_charges_every_extra_boundary():
    fam = S.families()
    rs = S.rates()
    moe = {c: rs[c].moe_ms_per_row * 4096 for c in rs}
    own = ["5090"] * 24 + ["3080a"] * 12 + ["3080b"] * 12
    w0, p0, _b, n0 = S.segment_estimate(own, fam, rs, 4096, 0, 16, moe)
    split = ["5090"] * 12 + ["3080a"] * 1 + ["5090"] * 11 + ["3080a"] * 11 + ["3080b"] * 12   # same loads, two more boundaries
    w1, p1, _b1, n1 = S.segment_estimate(split, fam, rs, 4096, 0, 16, moe)
    assert n1 == n0 + 2 and w1 > w0


def test_option2_is_priced_not_built():
    """Option 2 (5090 owner work -> V100) is a PRICED variant in the line; frac 0 = the base rates, the moved
    work leaves the 5090 and lands on the V100 at the cost factor."""
    rs = S.rates()
    r0 = S.option2_rates(rs, 0.0)
    assert r0["5090"].moe_ms_per_row == rs["5090"].moe_ms_per_row
    r3 = S.option2_rates(rs, 0.3)
    moved = 0.3 * rs["5090"].moe_ms_per_row
    assert r3["5090"].moe_ms_per_row == pytest.approx(rs["5090"].moe_ms_per_row - moved)
    assert r3["v100a"].moe_ms_per_row == pytest.approx(rs["v100a"].moe_ms_per_row + 0.6 * moved * S.OPT2_COST_X)
    f, t = S.option2_price([13440] * 5, 32768, rs, fracs=(0.3,))
    assert f == 0.3 and t > 0
    p = S.plan([13440] * 5, 32768)
    line = S.plan_line(p, episode=1, opt2=(f, t))
    assert " opt2[moved=30% " in line and "priced, not built]" in line
    assert " opt2[" not in S.plan_line(p, episode=1)


def test_measured_v100_may_carry_qsa(tmp_path, monkeypatch):
    """V100 graph bench 08.11.: QSA 53.8 ms at 4096 (native 1Cat route). Rewritten 09.11. (planner P2 + P3; was: "with MEASURED rates (src G)
    a V100 is no longer GDN-only, with the estimate (src E) it stays"): the seed carries the measurement (src G), the JSON only replaces numbers;
    whether a V100 takes QSA is its REPORTED capability (set_qsa_capable) and the episode being known text-only -- not the rate source."""
    import json

    assert not hasattr(S, "gdn_only_cards") and not hasattr(S, "GDN_ONLY")
    assert S.rates()["v100a"].src == "G" and S.rates()["v100b"].src == "G"
    paths = []
    for c in ("v100a", "v100b"):
        f = tmp_path / f"{c}.json"
        f.write_text(json.dumps({"label": c, "results": [
            {"layer": "gdn", "width": w, "graph_ms": g} for w, g in ((2048, 8.2), (4096, 16.2), (8192, 33.1))] + [
            {"layer": "qsa", "width": w, "graph_ms": q} for w, q in ((2048, 29.5), (4096, 53.8), (8192, 105.0))]}))
        paths.append(str(f))
    monkeypatch.setenv(S.V100_GRAPH_ENV, ",".join(paths))
    rs = S.rates()
    assert rs["v100a"].src == "G"
    S.set_qsa_capable({"v100a", "v100b"})
    p = S.plan([13440] * 5, 0, v100_qsa=True)
    assert p.verdict == "stages" and set(st.card for st in p.stages) == set(S.CARDS5)
    assert S._range_ok("v100a", S.families(), 4, 8)                         # a QSA layer is allowed on a V100 that reported the capability
    assert not S._range_ok("v100a", S.families(), 0, 4)                     # REAL_RUNNER 09.11. F10: never the PLE layer 1 on a V100


def test_v100_to_3080_allowed_and_framed():
    """Correction 08.11.: V100 -> 3080 is neither excluded nor relayed -- Fix A (read-back fence + trailer check /
    re-read, formhp_pf2b_frame) makes it safe; the planner prices every order, the hand-off is marked framed."""
    assert S.handoff_framed("v100a", "3080a") and not S.handoff_framed("v100a", "5090") and not S.handoff_framed("3080a", "v100b")
    assert not hasattr(S, "order_allowed") and not hasattr(S, "V100_TO_3080_ENV")
    p = S.plan([13440] * 5, 0)
    assert p.verdict == "stages"
