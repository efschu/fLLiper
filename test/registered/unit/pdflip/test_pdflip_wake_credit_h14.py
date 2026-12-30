# SPDX-License-Identifier: Apache-2.0
"""fnFL2 H14 -- the credit need of the first wake (D sleeps, P wakes).

THE BUG, in black and white: the proven form (FR_P 0.26/0.45/0.39, FR_D
0.06/0.44/0.365) has been flipping since x104. With higher residency the FIRST wake
died after 4 s on W109 (x114c: "sleeper1 blocked depositing weights_14 to waker2 ->
sleeper2 blocked depositing weights_10 to waker1"; x114d: same with the
5090). The planner priced residency (H8) and P buffer (H5), but no path:
the sleeper on card A only pauses its waker's day after it has deposited a
day to a waker on card B -- and that one waits for the
sleeper on card B.

All numbers here are log lines: ``fixtures/wake_credit_h14/`` are literal
excerpts from /srv/flliper/evidence-665-f1/boot_weg2_fnFL2x{104,113,114c,114d,
115,116}_*.{P,D,front}.log (the lines that ``reference_from_logs`` reads).
x104/x113/x114c/x114d ran BEFORE H11 (staging deducted twice), x115/x116
on 2f4dcf6893 (H11).
"""

import json
import os
import types

import pytest

from flliper.srt.planner import expert_residency as er
from flliper.srt.pdflip import wake_credit as wc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "wake_credit_h14")
MODEL = "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist"
P_CARD = (1, 0, 2)  # PDFLIP-FLIP-ORDER MAP: nvml [1, 0, 2] in stage order
SLOT_MIB = 1297637376 / 512 / (1 << 20)  # checkpoint: experts / 512 / MiB
SPLIT, CHUNK, N_LAYERS = (29, 11, 8), 3, 48
#: Metal: did the first wake get through (PDFLIP-FLIP-CHUNK epoch=0 in the front log)?
METAL = {"x104": True, "x113": True, "x114c": False, "x114d": False,
         "x115": True, "x116": True}
H11 = {"x115", "x116"}


def _ref(tag):
    def rd(kind):
        with open(os.path.join(FIX, "fnFL2%s.%s.lines" % (tag, kind))) as fh:
            return fh.read()

    return wc.reference_from_logs(rd("P"), rd("D"), rd("front"), source="fnFL2" + tag,
                                  p_card=P_CARD)


def _p_rows(fr, scratch=32):
    return [er.buffer_rows(local_experts=512, fraction=f, scratch_rows=scratch) for f in fr]


def _d_rows(fr):
    return [er.buffer_rows(local_experts=e, fraction=f, scratch_rows=s)
            for e, f, s in zip((193, 145, 177), fr, (44, 48, 48))]


def _planned(fp, fd, ref=None):
    return wc.planned_cards(ref or wc.REFERENCE_FNFL2X114D, p_rows=_p_rows(fp),
                            d_rows=_d_rows(fd), slot_mib=SLOT_MIB, p_split=SPLIT,
                            chunk_layers=CHUNK, n_layers=N_LAYERS)


def test_the_shipped_reference_is_the_logs_own_measurement():
    got = _ref("x114d")
    ref = wc.REFERENCE_FNFL2X114D
    assert dict(got.free) == dict(ref.free)
    assert got.order == ref.order
    assert got.p_rows == ref.p_rows == (263, 391, 391)
    assert got.d_rows == ref.d_rows == (84, 128, 128)
    assert got.p_floor == ref.p_floor
    assert [dict(t) for t in got.p_tags] == [dict(t) for t in ref.p_tags]
    assert [dict(t) for t in got.d_tags] == [dict(t) for t in ref.d_tags]
    for a, b in zip(got.d_oncard, ref.d_oncard):
        assert a.keys() == b.keys()
        assert all(abs(a[k] - b[k]) < 0.01 for k in a)


@pytest.mark.parametrize("tag", sorted(METAL))
def test_the_simulation_says_what_the_metal_did(tag):
    """Each boot under ITS OWN credit rule: before H11 ``wait_for`` deducted the
    staging twice, from H11 on it does not. Completed/cycle == metal."""
    ref = _ref(tag)
    run = wc.simulate(ref.order, wc.wake_cards(ref), double_staging=tag not in H11)
    assert run.complete is METAL[tag], [wc.card_line(c, s) for c, s in
                                       zip(wc.wake_cards(ref), run.cards)]
    if not run.complete:
        assert run.chain, "a stuck first wake that is no cycle"


def test_x114c_is_the_exact_w109_chain():
    """x114c P.log: 'W109 ... card=GPU-5a000005 (nvml0) tag=weights_10: sleeper1
    blocked depositing weights_14 to waker2 -> sleeper2 blocked depositing
    weights_10 to waker1' -- Rank 1 = Card 0, Rank 2 = Card 2."""
    ref = _ref("x114c")
    run = wc.simulate(ref.order, wc.wake_cards(ref), double_staging=True)
    assert set(run.chain) == {(0, 2, "weights_14"), (2, 0, "weights_10")}
    by = {c.card: c for c in run.cards}
    assert by[0].waker_tag == "weights_10" and by[0].need_mib == 4210
    assert by[2].waker_tag == "weights_14" and by[2].need_mib == 4210


@pytest.mark.parametrize("tag", ["x104", "x113", "x115", "x116"])
def test_the_credit_order_keeps_every_proven_order(tag):
    """The credit order is, for the proven form, the identity -- the
    default may be on."""
    ref = _ref(tag)
    order, run, why = wc.credit_order(list(ref.order), wc.wake_cards(ref),
                                      double_staging=tag not in H11)
    assert order == list(ref.order), why
    assert run.complete and "unchanged" in why


def test_the_credit_order_funds_a_form_the_round_robin_cycles():
    """P 0.45/0.80/0.80 at D 0.207/0.55/0.45: the round-robin order ends
    in the cycle, a reordering (each card gets its large tags only once
    its sleeper has freed enough before it) runs through."""
    cards = _planned((0.45, 0.80, 0.80), (0.207, 0.55, 0.45))
    order = list(wc.REFERENCE_FNFL2X114D.order)
    assert not wc.simulate(order, cards).complete
    new, run, why = wc.credit_order(order, cards)
    assert run.complete, why
    assert sorted(new) == sorted(order) and new != order
    assert new[-1] == "weights"  # the base tag closes the sleep
    assert wc.simulate(new, cards).complete


def test_the_delta_on_the_reference_predicts_x114c():
    """Reference x114d + buffer guard -> x114c: tags per stage/rank down to a few MiB,
    free at flip start below 60 MiB, and the same verdict."""
    got = {c.card: c for c in _planned((0.45, 0.95, 0.996), (0.207, 0.60, 0.48))}
    meas = {c.card: c for c in wc.wake_cards(_ref("x114c"))}
    for card, tag in ((0, "weights_10"), (2, "weights_14"), (1, "weights_1")):
        assert abs(got[card].demand_mib[tag] - meas[card].demand_mib[tag]) < 10
        assert abs(got[card].release_mib[tag] - meas[card].release_mib[tag]) < 10
    for card in (0, 1, 2):
        assert abs(got[card].free_mib - meas[card].free_mib) < 60


def test_the_guard_refuses_x114c_with_the_arithmetic_per_card():
    plan = wc.plan_wake_credit(
        model="/m/" + MODEL, p_split=SPLIT, chunk_layers=CHUNK, n_layers=N_LAYERS,
        p_card=P_CARD, d_ratio="183,137,168", p_rows=_p_rows((0.45, 0.95, 0.996)),
        d_rows=_d_rows((0.207, 0.60, 0.48)), slot_mib=SLOT_MIB, label="D(dry)",
        reorder=True, double_staging=False)
    assert plan.refusal is not None and plan.refusal.startswith("W126 PdFlipWakeCreditCycle")
    assert "im Kreditzyklus" in plan.refusal
    assert "card0" in plan.refusal and "card2" in plan.refusal and "FEHLT" in plan.refusal


def test_the_guard_passes_the_proven_form_and_form_a():
    """The proven form (x115, H11) and form A (FR_P 0.26/0.45/0.39 with FR_D
    0.207/0.55/0.45) run through, both with headroom on every card."""
    for fp, fd in (((0.26, 0.45, 0.39), (0.06, 0.44, 0.365)),
                   ((0.26, 0.45, 0.39), (0.207, 0.55, 0.45))):
        plan = wc.plan_wake_credit(
            model=MODEL, p_split=SPLIT, chunk_layers=CHUNK, n_layers=N_LAYERS,
            p_card=P_CARD, d_ratio="183,137,168", p_rows=_p_rows(fp), d_rows=_d_rows(fd),
            slot_mib=SLOT_MIB, label="D", reorder=True, double_staging=False)
        assert plan.refusal is None, plan.lines
        run = wc.simulate(wc.REFERENCE_FNFL2X114D.order, _planned(fp, fd))
        assert all(c.min_headroom_mib > 100 for c in run.cards), plan.lines
        assert "unchanged" in plan.lines[1]


def test_a_foreign_cut_is_recut_not_dropped():
    """A different cut is recomputed from the measured reference
    (P-tags per band onto the new stages), never again DROPPED."""
    plan = wc.plan_wake_credit(
        model=MODEL, p_split=(24, 12, 12), chunk_layers=CHUNK, n_layers=N_LAYERS,
        p_card=P_CARD, d_ratio="183,137,168", p_rows=[263] * 3, d_rows=[84, 128, 128],
        slot_mib=SLOT_MIB, label="D", reorder=True, double_staging=False)
    assert not any("ENTFAELLT" in ln for ln in plan.lines) and plan.front_plan is not None
    assert "RECUT 29,11,8->24,12,12" in plan.lines[0]
    assert plan.lines[-1].startswith("PP-CUT RECUT ref=29,11,8 -> 24,12,12 WAKE-CREDIT D->P D:")


def _launcher_ns(tmp_path, fr_p, fr_d):
    cfg = {"text_config": {"num_hidden_layers": 48, "vocab_size": 248320,
                           "hidden_size": 2560}}
    (tmp_path / MODEL).mkdir(parents=True)
    (tmp_path / MODEL / "config.json").write_text(json.dumps(cfg))
    return types.SimpleNamespace(
        model=str(tmp_path / MODEL), profile="qwen27b",
        extra_d=("--rank-tp-ratio 1,0,0 --rank-moe-ratio 183,137,168 "
                 "--rank-moe-resident-fraction " + fr_d),
        # x114c/d ran before H39 (H50: the state chooses the references)
        env_d=("FLLIPER_MOE_POOL_STAGING=8;FLLIPER_MOE_SCRATCH_SLOTS=44,48,48;"
               "FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1;FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL=0"),
        extra_p="--rank-moe-resident-fraction " + fr_p,
        env_p="FLLIPER_MOE_SCRATCH_SLOTS=32",
        pp_cut_expert_device_fraction="",
        d_foreign_context_mib="", d_nontorch_mib="", d_reserve_mib="",
        d_residency_reference_logs="", wake_credit_reference_logs="",
    )


def test_the_launcher_refuses_x114c_before_a_rank_loads(tmp_path, monkeypatch):
    """The seam: ``log_d_rank_vram_solve`` (both budgets_d spots, also the
    dry run) lets x114c's argv through H8 (D fits into the budget) and refuses
    it then with W126; form A goes through and the front gets its table."""
    from flliper.srt.planner import pp_cut
    from flliper.srt.pdflip import launcher

    monkeypatch.setattr(
        pp_cut, "checkpoint_weight_terms",
        lambda _p: types.SimpleNamespace(expert_layer_weight_bytes=1297637376.0,
                                         num_experts=512, n_layers=48))
    cards = [launcher.Card(1, "u1", "RTX 5090", 32607),
             launcher.Card(0, "u0", "RTX 3080", 20480),
             launcher.Card(2, "u2", "RTX 3080", 20480)]
    budgets = (29312, 18512, 18504)  # x114c "budget D group=D"
    lines = []
    with pytest.raises(launcher.PdFlipLaunchRefused, match=r"^W126 PdFlipWakeCreditCycle"):
        launcher.log_d_rank_vram_solve(
            _launcher_ns(tmp_path / "a", "0.45,0.95,0.996", "0.207,0.60,0.48"), cards,
            budgets, lines.append, "D(dry, expectation)", p_split=[29, 11, 8],
            chunk_layers=3)
    assert any("FRACTION-SOLVE D(dry, expectation) rang1" in ln and "PASST" in ln
               for ln in lines)
    assert any(ln.startswith(wc.MARKER) for ln in lines)
    lines.clear()
    launcher.log_d_rank_vram_solve(
        _launcher_ns(tmp_path / "b", "0.26,0.45,0.39", "0.207,0.55,0.45"), cards,
        budgets, lines.append, "D", p_split=[29, 11, 8], chunk_layers=3)
    plan = launcher._WAKE_CREDIT_FRONT_PLAN
    assert plan and [p["card"] for p in plan["D->P"]] == [1, 0, 2]
    ns = types.SimpleNamespace(tag="t", fairness_w_s=45.0, drain_deadline_s=90.0,
                               min_dwell_ms=None, d_admit_max_tokens=None,
                               pdflip_weight_source="exchange")
    base = launcher.front_argv_for("py", "/s", 1, 2, {}, [], ns, 0, 0, 8, 8, 1, 1, "D")
    argv = launcher.front_argv_for("py", "/s", 1, 2, {}, [], ns, 0, 0, 8, 8, 1, 1, "D",
                                   wake_credit_plan=plan)
    assert "--wake-credit-plan" not in base
    i = argv.index("--wake-credit-plan")
    assert json.loads(argv[i + 1]) == json.loads(json.dumps(plan))
    assert [a for a in argv if a not in (argv[i], argv[i + 1])] == base


def _card_free(nvml, uuid, free):
    from flliper.srt.pdflip.front import CardFree

    return CardFree(nvml_index=nvml, uuid=uuid, free_mib=free, reserved_mib=0)


def test_the_front_reorders_only_a_cycling_order():
    from flliper.srt.environ import envs
    from flliper.srt.pdflip import front

    ref = wc.REFERENCE_FNFL2X114D
    floors = {"u%d" % c: f for c, f in zip(ref.p_card, ref.p_floor)}

    def table(fp, fd):
        return {"D->P": [{"card": c.card, "release": dict(c.release_mib),
                          "demand": dict(c.demand_mib), "oncard": dict(c.oncard_mib)}
                         for c in _planned(fp, fd)]}

    def free_now(fp, fd):
        return [_card_free(c.card, "u%d" % c.card, c.free_mib) for c in _planned(fp, fd)]

    order = list(ref.order)
    cyc = ((0.45, 0.80, 0.80), (0.207, 0.55, 0.45))
    new, why = front.credit_pause_order(order, "rr", table(*cyc), "D", "P", free_now(*cyc),
                                        floor_of=floors.get)
    assert new != order and sorted(new) == sorted(order) and new[-1] == "weights", why
    ok = ((0.26, 0.45, 0.39), (0.207, 0.55, 0.45))
    new, why = front.credit_pause_order(order, "rr", table(*ok), "D", "P", free_now(*ok),
                                        floor_of=floors.get)
    assert new == order and "unchanged" in why
    # the other direction has no table: untouched, no note
    assert front.credit_pause_order(order, "rr", table(*cyc), "P", "D", free_now(*cyc),
                                    floor_of=floors.get) == (order, "rr")
    with envs.FLLIPER_PDFLIP_FLIP_ORDER_CREDIT.override(False):
        new, why = front.credit_pause_order(order, "rr", table(*cyc), "D", "P",
                                            free_now(*cyc), floor_of=floors.get)
    assert new == order and "OFF" in why


def test_the_lever_is_registered_and_on_by_default():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_PDFLIP_FLIP_ORDER_CREDIT.get() is True
