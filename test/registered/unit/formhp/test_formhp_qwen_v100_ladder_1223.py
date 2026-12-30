# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: the plan books a V100's decode graphs by the kernel starts they really hold (FORMHP-V100-LADDER).

16 MiB a rung were measured on 14.11., when rungs above 16 rows ran the prefill pass inside the round graph. Since 18.11. every rung has one start a stage: 338 MiB for 64 rungs in every Qwen boot,
1024 booked. Pinned here:
  * the price per card name, its fall-backs (no word from the card, the library not finished, another form, the operator's number);
  * the REAL boot path on every rank (``formhp_prepare_process``): each V100 member says for itself what its library is, the gather carries it, all five ranks solve one plan;
  * the member's own plan (``finish_tier_modules``) is told the same figure;
  * a ladder that costs more than its booking says so loudly."""
from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_einecode_la12b_plan_1114 as LA  # noqa: E402
from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_launch as VL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_einecode_la12b_plan_1114 import _no_ledger_leak  # noqa: E402,F401

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

MIB = 1 << 20
QWEN = F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48, "the Qwen's shape"), env={})
OTHER = F.select("nvfp4", F.Geometry(2560, 640, 512, 10, 48, "the same, forced grouped"), env={F.FORM_ENV: "grouped"})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (fp.V100_RUNG_ENV, VL.ENV_SO, "FLLIPER_FORMHP_PEER_PFGRAPH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fc, "peer_ladder_rungs_for", lambda sa: 64)
    yield
    fp.set_boot_v100_one_start(())
    X.set_member_book(None)


# -- the price ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_price_follows_the_cards_word(monkeypatch):
    assert QWEN.form == "fast" and OTHER.form == "grouped"
    assert fp.v100_rank_graph_mib_per_rung("v100a") == 16.0 == fp.v100_rank_graph_mib_per_rung()          # nobody said anything
    fp.set_boot_v100_one_start(["v100a"])
    assert fp.v100_rank_graph_mib_per_rung("v100a") == 6.25 and fp.v100_rank_graph_mib_per_rung("v100b") == 16.0 == fp.v100_rank_graph_mib_per_rung(None)
    a, b = fp.v100_member_posts_mib("v100a", 64), fp.v100_member_posts_mib("v100b", 64)
    assert (a[fp.V100_RANK_DECODE_ITEM], b[fp.V100_RANK_DECODE_ITEM]) == (144.0, 768.0)
    assert {k: v for k, v in a.items() if k in (fp.V100_RANK_PIECES_ITEM, fp.V100_LAND_BLOCK_ITEM)} == {k: v for k, v in b.items() if k in (fp.V100_RANK_PIECES_ITEM, fp.V100_LAND_BLOCK_ITEM)}
    for rungs, measured in ((64, 338.0), (64, 388.0), (32, 182.0)):                                       # every figure FORMHP-PEERGRAPH-POOL printed for one start a stage
        assert rungs * fp.V100_RANK_GRAPH_MIB_PER_RUNG_ONE_START >= measured
    monkeypatch.setenv(fp.V100_RUNG_ENV, "16")
    assert fp.v100_rank_graph_mib_per_rung("v100a") == 16.0
    monkeypatch.setenv(fp.V100_RUNG_ENV, "viel")
    assert fp.v100_rank_graph_mib_per_rung("v100a") == 6.25


def _library(monkeypatch, tmp_path, name, finished):
    """A rank's own build cache, with or without the finished library (the real path rule: compiler + flags + source)."""
    nvcc, cache = tmp_path / "nvcc", tmp_path / name
    nvcc.write_text("")
    cache.mkdir(exist_ok=True)
    monkeypatch.setenv("FLLIPER_V100_NVCC", str(nvcc))
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(cache))
    if finished:
        open(VL._so_of(VL.SRC, (), "libformhp_v100_moe_launch_sm70", VL.ENV_SO)[1], "w").close()


def test_ready_builds_nothing_and_names_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(VL.subprocess, "run", lambda *a, **kw: pytest.fail("ready() must not build"))
    _library(monkeypatch, tmp_path, "c", finished=False)
    ok, why = VL.ready()
    assert not ok and "not built yet" in why
    _library(monkeypatch, tmp_path, "c", finished=True)
    ok, so = VL.ready()
    assert ok and VL.build() == so and os.path.dirname(so) == str(tmp_path / "c")                         # the library the card will open
    monkeypatch.setenv(VL.ENV_SO, str(tmp_path / "gone.so"))
    assert VL.ready() == (False, f"{VL.ENV_SO}={tmp_path / 'gone.so'}: no such file")
    monkeypatch.setenv(VL.ENV_SO, so)
    assert VL.ready() == (True, so)
    monkeypatch.delenv(VL.ENV_SO)
    monkeypatch.setenv("FLLIPER_V100_NVCC", str(tmp_path / "none"))
    monkeypatch.setattr(VL.shutil, "which", lambda n: None)
    assert not VL.ready()[0] and "nvcc not found" in VL.ready()[1]


# -- the boot, on every rank -------------------------------------------------------------------------------------------------------------------------------------------
class _Word(Exception):
    pass


def _boot(monkeypatch, tmp_path, *, finished=(3, 4), form=QWEN):
    """Every rank through the real formhp_prepare_process, twice as the gather has it: first what each rank brings, then the plan each rank solves with all of it."""
    import flliper.srt.layers.moe.formhp_transport as ft

    monkeypatch.setattr(F, "select_for_checkpoint", lambda d, **kw: form)
    words, plans = [], []

    def rank(r, gather):
        _library(monkeypatch, tmp_path, f"rank{r}_of_{''.join(map(str, finished))}", finished=r in finished)
        with monkeypatch.context() as m:
            real = LA.fc.formhp_prepare_process

            def prepared(runner):
                m.setattr(ft, "bounded_gather_object", gather)                                            # behind the harness's own stand-in
                return real(runner)

            m.setattr(fc, "formhp_prepare_process", prepared)
            return LA._prepare(m, r, LA._env_of_rank(r))

    for r in range(5):
        def bring(g, o, label, **kw):
            words.append(o)
            raise _Word
        with pytest.raises(_Word):
            rank(r, bring)
    for r in range(5):
        plans.append(rank(r, lambda g, o, label, **kw: list(words)))
    return words, plans


def _experts(boot, seat):
    return int(boot.capacity[fc.peer_tier(seat)])


def _same_plan(plans):
    ref = plans[0]
    for r, p in enumerate(plans):
        assert p.capacity == ref.capacity and p.inputs.v100_one_start == ref.inputs.v100_one_start and p.inputs.budgets_mib == ref.inputs.budgets_mib, f"rank {r} solved another plan"
    return ref


def test_the_members_say_it_and_every_rank_solves_one_plan(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        words, plans = _boot(monkeypatch, tmp_path)
    assert [w[6] if w[6] is None else w[6][0] for w in words] == [None, None, None, True, True]
    new = _same_plan(plans)
    assert new.inputs.v100_one_start == (3, 4)
    assert "FORMHP-V100-LADDER rank 3 v100a: one start a stage" in caplog.text and "-> 6.25 MiB a rung, 64 rungs = 400 MiB booked" in caplog.text
    _, plans = _boot(monkeypatch, tmp_path, finished=())
    old = _same_plan(plans)
    assert old.inputs.v100_one_start == ()
    room = lambda b, c: b.plan.card_terms[c][fp.V100_RANK_DECODE_ITEM] * 1024.0                            # noqa: E731
    assert [round(room(old, c) - room(new, c)) for c in (3, 4)] == [624, 624]
    slots = lambda b: [int(s) for s in b.plan.slots]                                                       # noqa: E731
    assert all(slots(new)[c] > slots(old)[c] for c in (3, 4)) and slots(new)[:3] == slots(old)[:3]


@pytest.mark.parametrize("finished,form,want", [((3,), QWEN, (3,)), ((), QWEN, ()), ((3, 4), OTHER, ())])
def test_a_card_without_the_library_or_of_another_form_keeps_the_old_price(monkeypatch, tmp_path, caplog, finished, form, want):
    with caplog.at_level(logging.INFO):
        words, plans = _boot(monkeypatch, tmp_path, finished=finished, form=form)
    boot = _same_plan(plans)
    assert boot.inputs.v100_one_start == want
    for c in (3, 4):
        assert round(boot.plan.card_terms[c][fp.V100_RANK_DECODE_ITEM] * 1024.0) == (144 if c in want else 768)
        assert bool(words[c][6][0]) is (c in want) and words[c][6][1]
    assert caplog.text.count("the price of before") >= 2 - len(want)


def test_a_question_that_cannot_be_answered_never_stops_a_rank(monkeypatch, tmp_path):
    def broken(*a, **kw):
        raise OSError("no such checkpoint")

    monkeypatch.setattr(VL, "ready", broken)
    words, plans = _boot(monkeypatch, tmp_path)
    assert words[3][6] == (False, "OSError: no such checkpoint") and _same_plan(plans).inputs.v100_one_start == ()


# -- the member's own plan -----------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("finished,mib", [((3, 4), 6.25), ((), 16.0)])
def test_the_members_library_is_told_the_same_figure(monkeypatch, tmp_path, caplog, finished, mib):
    import test_formhp_einecode_tier_module_1113 as TM
    from flliper.srt import formhp_card_profile as cp

    _, plans = _boot(monkeypatch, tmp_path, finished=finished)
    seen = {}

    def make(model_dir, assignment, device, **kw):
        seen.update(X.MEMBER_BOOK)
        return TM._FakeLib(assignment)

    for k, v in LA._env_of_rank(3).items():
        if k in LA.WATCHED:
            monkeypatch.setenv(k, v)
    TM._patch_runtime(monkeypatch)
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    prof, was = fc.process_profile(), fc._PROFILE_SET
    try:
        fc.set_process_profile(cp.SM70)
        fc.set_process_boot(plans[3], fc.role_of_rank(3))
        with caplog.at_level(logging.INFO):
            assert fc.finish_tier_modules(TM._runner([TM._Mod("OneCatTierMoEMethod") for _ in range(2)], rank=3), make=make) is not None
    finally:
        fc.set_process_boot(None)
        fc.set_process_profile(prof)
        fc._PROFILE_SET = was
        fc._ONECAT.clear()
    assert f"FORMHP-V100-BOOK rank=3 card=v100a graph_mib_per_rung={mib:.2f}" in caplog.text
    assert seen["graph_decode_mib_per_rung"] == mib
    assert pg._ladder_seed_mib() == mib                                                                    # and the line that prints the measurement compares with it
    plan = X.vram_plan({0: [0, 1]}, decode_ladder=tuple(range(1, 65)), **X.MEMBER_BOOK)
    assert plan["graph_decode"] == int(64 * mib) * MIB


# -- the measurement against the booking -----------------------------------------------------------------------------------------------------------------------------------
def test_a_ladder_above_its_booking_is_named():
    free0 = 15000 * MIB
    assert pg.ladder_over_booking(64, free0, free0 - 338 * MIB, 6.25) == ""
    said = pg.ladder_over_booking(64, free0, free0 - 976 * MIB, 6.25)
    assert "64 decode graphs hold 976 MiB, the plan booked 400" in said and "576 MiB" in said
    assert pg.ladder_over_booking(64, None, free0, 6.25) == "" and pg.ladder_over_booking(0, free0, 0, 6.25) == "" and pg.ladder_over_booking(64, free0, 0, None) == ""
