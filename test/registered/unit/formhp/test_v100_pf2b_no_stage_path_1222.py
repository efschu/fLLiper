# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100):
a boot whose model has no PF2b stage path (Mistral Large 5: models/mistral_large_5.py is not among formhp_pf2b_gate.MODEL_FILES) can never make
an episode READY. Its forced test episodes (FLLIPER_FORMHP_PF2B_FORCE_FIRST_N, default 6) never began and were never used up, so every request above the
prep floor bridged PREP_PASS_MAX small passes of 4096 rows for the whole boot (device d850f33781: 8 x "PREP PASS SMALL ends ... no episode is READY").
Now: no forced episode and no prep bridging there, named once; a model WITH a stage path (Qwen) keeps the rules of before. CPU only, plain pytest."""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402


@pytest.fixture()
def W(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as ex
    from flliper.srt import formhp_pf2b_gate as gate
    from flliper.srt import formhp_plan as plan

    monkeypatch.delenv(ex.PREP_PASS_ROWS_ENV, raising=False)
    monkeypatch.setenv(gate.FORCE_FIRST_N_ENV, "6")          # the default of the candidate boots, named
    monkeypatch.delenv(gate.FORCE_MIN_TOKENS_ENV, raising=False)
    monkeypatch.setattr(ex, "_warm_waiting", lambda s: False)
    monkeypatch.setattr(ex, "_sched_alone", lambda s: True)
    monkeypatch.setattr(gate, "exec_off_now", lambda: False)
    old_ex = dict(ex._EX)
    ex._EX["ex"] = None
    ex._EX.pop("prep_seam", None)
    ex._PREP_SMALL.update(n=0, rem=-1)
    gate.reset_for_tests()
    old_has = plan.boot_pf2b_stage_path()
    yield types.SimpleNamespace(ex=ex, gate=gate, plan=plan)
    plan.set_boot_pf2b_stage_path(old_has)
    gate.reset_for_tests()
    ex._EX.clear()
    ex._EX.update(old_ex)


def test_mistral_no_stage_path_no_forced_episode_and_no_bridge_pass(W, caplog):
    W.plan.set_boot_pf2b_stage_path(False)                   # what formhp_construct._pf2b_stage_path_of_boot sets for Mistral Large 5
    with caplog.at_level(logging.INFO):
        assert W.gate.force_left() == 0                     # FORCE_FIRST_N=6 is not counted
        assert W.ex._prep_expected(58872, None) is False     # the cold 59k
        assert W.ex._prep_pass_rows(7359, 58872, None) is None   # no small pass: today's decided width
        assert W.gate.force_left() == 0 and W.ex._prep_expected(120000, None) is False
    said = [r.getMessage() for r in caplog.records if "PF2b has no stage path for this model" in r.getMessage()]
    assert len(said) == 1, said                              # named once
    assert "no prep bridging, no forced episodes" in said[0]


def test_qwen_with_a_stage_path_keeps_the_forced_episodes_and_the_bridge(W):
    for has in (True, None):                                 # a stage path, or not known: the rules of before
        W.gate.reset_for_tests()
        W.plan.set_boot_pf2b_stage_path(has)
        assert W.gate.force_left() == 6
        assert W.ex._prep_expected(58872, None) is True      # a forced episode is due (rest >= FORCE_MIN_TOKENS 8192)
        W.ex._EX["prep_seam"] = True
        assert W.ex._prep_pass_rows(7359, 58872, None) == 4096


def test_mutant_without_the_guard_mistral_bridges_again(W, monkeypatch):
    W.plan.set_boot_pf2b_stage_path(False)
    monkeypatch.setattr(W.gate, "no_stage_path", lambda: False)     # MUTANT: the guard gone
    assert W.gate.force_left() == 6 and W.ex._prep_expected(58872, None) is True


def test_the_boot_names_it_once():
    import pathlib

    from flliper.srt import formhp_construct as C

    src = pathlib.Path(C.__file__).read_text()
    assert "    _fp_st.set_boot_pf2b_stage_path(has)\n    if has is False:" in src and "_gate_ns.no_stage_path()" in src
