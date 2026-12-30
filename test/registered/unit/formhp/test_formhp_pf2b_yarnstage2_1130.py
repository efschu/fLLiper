# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-yarnstage-1129 (403), steps 2 and 3 of PF2b at a YaRN stage crossing.

PF2b is worth most at the YaRN crossings; measured since: PF2b does not run there (the stage service knew no YaRN stage).
Step 1 (380) put the episode's stage into the ARM. This file pins what steps 2 and 3 add:

* the row offset of a stage (yarn_staged's block layout) and the ONE stage of an episode from the batch's per-request offsets;
* a stage card's ForwardBatch and its layers' positions carry that offset -- ``positions`` itself stays unshifted (the QSA logic's source);
  stage 1 is the batch and the call of before, field for field;
* the stage fills its RoPE reserve to offset + max_ctx;
* the host: an episode of mixed stages / a pass of another stage than the armed one / QSA on a V100 at stage >= 2 is refused BY NAME;
* the V100: no QSA by STAGE (planner fact X and the V100's own refusal), not by length -- the re-prefill at a crossing is at most ``original``
  long and stage 2 all the same.
"""

from __future__ import annotations

import contextlib
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pf2b_compute_1cat_1110 as S  # noqa: E402  (the compute tests' CPU doubles: spec_dict)

from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_meta as M  # noqa: E402
from flliper.srt import formhp_pf2b_passes as PS  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SV  # noqa: E402
from flliper.srt.layers.rotary_embedding import yarn_staged as YS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ORIG = 262144


@pytest.fixture
def staged(monkeypatch):
    """A process that built the staged rotary of this rig: original 262144, 4 stages -> block offsets 0 / 262144 / 786432 / 1572864."""
    monkeypatch.setitem(YS._ACTIVE, "original", ORIG)
    monkeypatch.setitem(YS._ACTIVE, "stages", 4)


@pytest.fixture
def unstaged(monkeypatch):
    monkeypatch.setitem(YS._ACTIVE, "original", None)
    monkeypatch.setitem(YS._ACTIVE, "stages", None)


# -- the offset of a stage, the stage of an episode -----------------------------------------------------------------------------------------------


def test_403_the_row_offset_of_a_stage_is_yarn_staged_s_block_offset(staged):
    assert [M.rope_offset_for_stage(s) for s in (0, 1, 2, 3, 4)] == [0, 0, ORIG, 3 * ORIG, 6 * ORIG]
    assert M.rope_offset_for_stage(2) == YS.offsets_for([2], ORIG, 4)[0]          # the very number forward_batch_info adds on the normal path
    with pytest.raises(ValueError, match="has 4 stage"):
        M.rope_offset_for_stage(5)


def test_403_a_process_without_a_staged_rotary_refuses_a_stage_above_one_by_name(unstaged):
    assert M.rope_offset_for_stage(1) == 0                                        # stage 1 needs no geometry: every boot of before
    with pytest.raises(ValueError, match="built no staged rotary"):
        M.rope_offset_for_stage(2)


def test_403_the_one_stage_of_an_episode_from_the_batch_s_offsets(staged):
    assert M.stage_of_offsets(None) == (1, 0) and M.stage_of_offsets(()) == (1, 0) and M.stage_of_offsets((0, 0)) == (1, 0)
    assert M.stage_of_offsets((ORIG,)) == (2, ORIG) and M.stage_of_offsets((3 * ORIG, 3 * ORIG)) == (3, 3 * ORIG)
    with pytest.raises(ValueError, match="different YaRN stages"):
        M.stage_of_offsets((0, ORIG))                                            # a stage-1 and a stage-2 request in one batch
    with pytest.raises(ValueError, match="no stage's block"):
        M.stage_of_offsets((ORIG + 1,))


def test_403_an_offset_without_a_staged_rotary_is_refused(unstaged):
    assert M.stage_of_offsets((0,)) == (1, 0)
    with pytest.raises(ValueError, match="without a staged rotary"):
        M.stage_of_offsets((ORIG,))


# -- the stage's batch and its layers' positions ----------------------------------------------------------------------------------------------------


def _filled_meta():
    ep = PS.EpisodePasses(8, 4)
    blk = ep.pass_blocks([PS.PassReq("A", 8, 100, True)], last=True).blocks[0]
    meta = M.StageMeta(8, 4)
    meta.fill(M.batch_spec(blk, lambda o: 10 + o, lambda o, p, n: range(5000 + p, 5000 + p + n)), torch.arange(blk.rows))
    return meta


def _ns(**kw):
    return types.SimpleNamespace(**kw)


def test_403_a_staged_batch_carries_shifted_rope_rows_and_unshifted_positions():
    meta = _filled_meta()
    fb = M.forward_batch(meta, factory=_ns, rope_offset=ORIG)
    assert fb.positions.tolist() == list(range(100, 108)) and fb.positions.data_ptr() == meta.positions.data_ptr()      # the QSA logic's source: as it was
    assert fb.mrope_positions.shape == (3, 8) and all(row.tolist() == list(range(ORIG + 100, ORIG + 108)) for row in fb.mrope_positions)
    # what the QSA backend takes as its RoPE source (qwen_sparse_attn_backend: mrope_positions if not None else positions)
    src = fb.mrope_positions if fb.mrope_positions is not None else fb.positions
    assert int(src.min()) == ORIG + 100


def test_403_stage_one_is_the_batch_of_before_field_for_field():
    meta = _filled_meta()
    a, b = M.forward_batch(meta, factory=_ns), M.forward_batch(meta, factory=_ns, rope_offset=0)
    assert a.mrope_positions is None and b.mrope_positions is None
    m = M.forward_batch(meta, mrope=True, factory=_ns)
    assert m.mrope_positions.tolist() == [list(range(100, 108))] * 3
    assert set(vars(a)) == set(vars(b)) == set(vars(m))


_REAL_FORWARD_BATCH = M.forward_batch      # taken once: _run patches the module's name, also twice in one test


def _run(monkeypatch, **kw):
    seen = {}
    meta = _filled_meta()
    backend = _ns(init_forward_metadata=lambda fb: seen.setdefault("fb", fb))
    lm = _ns(forward=lambda ids, pos, fb, _n, pp_proxy_tensors=None: (seen.update(pos=pos, fwd_fb=fb), {"hidden_states": torch.ones(2)})[1])
    monkeypatch.setattr(M, "forward_batch", lambda meta, **k: (seen.update(kw=dict(k)), _REAL_FORWARD_BATCH(meta, factory=_ns, **k))[1])
    monkeypatch.setattr(M, "pp_view", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(M, "note_host_lens", lambda *a, **k: False)
    M.run_stage(_ns(attn_backend=backend, model=None), meta, 0, 1, torch.zeros(2), first=False, last=False, layer_model=lm, **kw)
    return seen


def test_403_the_layers_of_a_staged_stage_get_the_shifted_positions(monkeypatch):
    seen = _run(monkeypatch, rope_offset=ORIG)
    assert seen["pos"].tolist() == list(range(ORIG + 100, ORIG + 108))            # what qwen4_exp.forward hands on on the normal path: mrope_positions[0]
    assert seen["fb"] is seen["fwd_fb"] and seen["fb"].positions.tolist() == list(range(100, 108))
    assert seen["kw"] == {"mrope": False, "rope_offset": ORIG}


def test_403_stage_one_runs_the_call_of_before(monkeypatch):
    for kw in ({}, {"rope_offset": 0}):
        seen = _run(monkeypatch, **kw)
        assert seen["pos"].tolist() == list(range(100, 108)) and seen["fb"].mrope_positions is None
        assert seen["kw"] == {"mrope": False}                                     # no new argument reaches forward_batch: old doubles keep working


def test_403_the_stage_card_adds_its_offset_only_when_it_has_one():
    assert SV._rope_kw(_ns()) == {} and SV._rope_kw(_ns(rope_off=0)) == {} and SV._rope_kw(_ns(rope_off=ORIG)) == {"rope_offset": ORIG}
    assert SV._RealStage.rope_off == 0


def test_403_the_stage_fills_its_rope_reserve_to_offset_plus_max_ctx():
    asked = []
    rope = _ns(_ensure_cos_sin_cache_length=lambda n: asked.append(int(n)))
    lm = _ns(layers=[_ns(rotary_emb=rope), _ns(), _ns(rotary_emb=rope)])
    assert SV._ensure_stage_rope(lm, [0, 2], 262208 + M_OFF) == 2 and asked == [262208 + M_OFF] * 2


M_OFF = ORIG


# -- the host: one stage per episode, by name ----------------------------------------------------------------------------------------------------


def _stage(card, attn):
    return _ns(card=card, attn=attn, l0=0, l1=1)


def _ep_run(plan_stages, rope_stage=1):
    run = object.__new__(EX.EpisodeRun)
    run.plan = _ns(stages=plan_stages, rope_stage=rope_stage)      # (406): the stage the plan was priced for
    return run


def test_403_the_episode_takes_its_stage_from_the_first_batch(staged):
    run = _ep_run([_stage("3080a", 2), _stage("3080b", 2), _stage("v100b", 0)], rope_stage=2)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None and (run.rope_stage, run.rope_off) == (2, ORIG)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=())) is None and (run.rope_stage, run.rope_off) == (1, 0)
    assert run._yarn_stage_why(_ns()) is None and run._yarn_stage_why(None) is None and (run.rope_stage, run.rope_off) == (1, 0)


def test_412_an_episode_laid_out_in_the_seam_takes_the_stage_of_the_schedulers_requests(staged, caplog):
    """Z1E41 30.11.: READY IN THE SEAM -- no batch, the stage read as 1, "STAGE ROPE card=3080a episode=3 ... yarn_stage=1 row_offset=0"
    for a request that had just crossed to stage 2: 261 888 rows with the wrong rotation, 16 of 60 markers garbled, no line."""
    import logging

    run = _ep_run([_stage("3080a", 2), _stage("3080b", 2), _stage("v100b", 0)], rope_stage=2)
    run.ep, run.episode = _ns(rope_stage=2), 3
    with caplog.at_level(logging.INFO):
        assert run._yarn_stage_why(None) is None
    assert (run.rope_stage, run.rope_off) == (2, ORIG), "the scheduler's requests are stage 2: every stage card is armed for it"
    assert "YARN-ARM stage=2 row_offset=%d" % ORIG in caplog.text and "laid out in the seam" in caplog.text
    # the batch, when there is one, agrees or the episode is refused by name -- never a silent stage 1
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None and (run.rope_stage, run.rope_off) == (2, ORIG)
    why = run._yarn_stage_why(_ns(_rope_staged_offs=()))
    assert why and "not armed on a guess" in why and "stage 1" in why and "stage 2" in why and (run.rope_stage, run.rope_off) == (1, 0)
    # a batch of stage 2 with stale facts of stage 1: the higher witness
    run.ep = _ns(rope_stage=1)
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,))) is None and (run.rope_stage, run.rope_off) == (2, ORIG)
    # stage 1 everywhere: the call of before, no line
    caplog.clear()
    run2 = _ep_run([_stage("3080a", 2)])
    run2.ep = _ns(rope_stage=1)
    with caplog.at_level(logging.INFO):
        assert run2._yarn_stage_why(None) is None and (run2.rope_stage, run2.rope_off) == (1, 0)
    assert "YARN-ARM" not in caplog.text


def test_412_the_pass_guard_names_the_agreement_once_and_refuses_a_pass_of_stage_one(staged, caplog):
    import logging

    run = _ns(rope_stage=2, rope_off=ORIG, episode=3)
    with caplog.at_level(logging.INFO):
        assert EX.rope_pass_why(run, _ns(_rope_staged_offs=(ORIG,))) is None
        assert EX.rope_pass_why(run, _ns(_rope_staged_offs=(ORIG,))) is None
    assert caplog.text.count("YARN-PASS stage=2") == 1
    why = EX.rope_pass_why(run, _ns(_rope_staged_offs=()))
    assert why and "this pass is stage 1" in why and "armed for stage 2" in why, "no request list and no offset: not a pass of the armed stage"


def test_415_the_pass_guard_asks_the_requests_of_the_pass(staged, caplog):
    """Z1E42 30.11.: armed for stage 2, the wide batch carried no offset -- "GO not sent (yarn stage: this pass is stage 1 ...)",
    "WIDE-REFUSED rows=245760 ... aborted", HTTP 503. The request itself was of stage 2."""
    import logging

    run = _ns(rope_stage=2, rope_off=ORIG, episode=4)
    with caplog.at_level(logging.INFO):
        assert EX.rope_pass_why(run, _ns(_rope_staged_offs=(), reqs=[_ns(rope_stage=2)])) is None, "the request is of the armed stage: GO"
    assert "YARN-PASS stage=2" in caplog.text and "the pass's requests: stage 2" in caplog.text and "the batch states no offset of this stage" in caplog.text
    # a request of stage 1 on cards armed for stage 2 -- whatever the batch says
    why = EX.rope_pass_why(_ns(rope_stage=2, rope_off=ORIG, episode=5), _ns(_rope_staged_offs=(ORIG,), reqs=[_ns(rope_stage=1)]))
    assert why and "this pass is stage 1" in why and "its requests say so" in why
    # and a request of stage 2 on cards armed for stage 1
    why = EX.rope_pass_why(_ns(rope_stage=1, rope_off=0, episode=6), _ns(_rope_staged_offs=(), reqs=[_ns(rope_stage=2)]))
    assert why and "this pass is stage 2" in why and "armed for stage 1" in why
    why = EX.rope_pass_why(run, _ns(_rope_staged_offs=(), reqs=[_ns(rope_stage=1), _ns(rope_stage=2)]))
    assert why and "different YaRN stages in one pass" in why
    # stage 1 everywhere: nothing said, nothing refused (the call of before)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert EX.rope_pass_why(_ns(rope_stage=1, rope_off=0, episode=7), _ns(_rope_staged_offs=(), reqs=[_ns(rope_stage=1)])) is None
        assert EX.rope_pass_why(_ns(rope_stage=1, rope_off=0, episode=7), _ns()) is None
    assert "YARN-PASS" not in caplog.text
    # arming with a batch at hand: its requests outrank its (missing) offsets
    r2 = _ep_run([_stage("3080a", 2), _stage("3080b", 2), _stage("v100b", 0)], rope_stage=2)
    r2.ep, r2.episode = _ns(rope_stage=2), 8
    assert r2._yarn_stage_why(_ns(_rope_staged_offs=(), reqs=[_ns(rope_stage=2)])) is None and (r2.rope_stage, r2.rope_off) == (2, ORIG)


def test_403_mixed_stages_and_v100_qsa_at_stage_two_are_refused_by_name(staged):
    run = _ep_run([_stage("3080a", 2)])
    why = run._yarn_stage_why(_ns(_rope_staged_offs=(0, ORIG)))
    assert why and "different YaRN stages" in why and (run.rope_stage, run.rope_off) == (1, 0)
    v100 = sorted(Q.V100_CARDS)[0]
    run = _ep_run([_stage("3080a", 2), _stage(v100, 1)])
    why = run._yarn_stage_why(_ns(_rope_staged_offs=(ORIG,)))
    # (406): a plan priced for stage 1 does not run a stage-2 batch (its RoPE reserve of stage 2 is not booked); V100 QSA at stage 2 itself is
    # test_formhp_pf2b_yarnstage4_1130's subject (the host's angles travel in the ARM)
    assert why and "priced for stage 1" in why and "not booked" in why
    assert run._yarn_stage_why(_ns(_rope_staged_offs=(0,))) is None                # the same plan at stage 1: as before


def test_403_a_pass_of_another_stage_than_the_armed_one_does_not_go_to_the_stage_cards(staged):
    armed1, armed2 = _ns(rope_stage=1, rope_off=0), _ns(rope_stage=2, rope_off=ORIG)
    assert EX.rope_pass_why(armed1, _ns()) is None and EX.rope_pass_why(armed1, _ns(_rope_staged_offs=(0, 0))) is None
    assert EX.rope_pass_why(armed2, _ns(_rope_staged_offs=(ORIG,))) is None
    why = EX.rope_pass_why(armed1, _ns(_rope_staged_offs=(ORIG,)))
    assert why and "this pass is stage 2" in why and "armed for stage 1" in why
    why = EX.rope_pass_why(armed2, _ns(_rope_staged_offs=()))
    assert why and "this pass is stage 1" in why and "armed for stage 2" in why
    assert "different YaRN stages" in EX.rope_pass_why(armed2, _ns(_rope_staged_offs=(0, ORIG)))


def test_403_the_ring_members_plain_positions_carry_the_offset():
    pr = object.__new__(EX._PassRunner)
    pr.fb, pr.run = _ns(mrope_positions=None), _ns(rope_off=ORIG)
    got = pr._tail_rope(None, [(0, 4096), (0, 8192)], "cpu")
    assert got.shape == (3, 2) and got[0].tolist() == [ORIG + 4096, ORIG + 8192]
    pr.run = _ns(rope_off=0)
    assert pr._tail_rope(None, [(0, 4096)], "cpu")[1].tolist() == [4096]           # stage 1: the positions of before


# -- step 3: no QSA on a V100 by STAGE -----------------------------------------------------------------------------------------------------------


def test_403_the_planner_s_text_fact_is_false_for_a_request_of_stage_two(monkeypatch):
    r1, r2 = _ns(multimodal_inputs=None, rope_stage=1), _ns(multimodal_inputs=None, rope_stage=2)
    assert Q.text_only_of([r1]) == (True, "") and Q.text_only_of([_ns(multimodal_inputs=None)]) == (True, "")
    # (406): with the V100's stage port switched off -- the meaning of (403); with it on (the default) see test_formhp_pf2b_yarnstage4_1130
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_YARN", "0")
    assert Q.text_only_of([r1, r2]) == (False, "yarn-stage-2")
    assert Q.text_only_of([_ns(multimodal_inputs=object(), rope_stage=2)]) == (False, "image")    # the first named reason stays the image


@pytest.mark.parametrize("stage, end, kinds, reason", [
    (1, 262000, ("gdn", "gdn", "gdn", "qsa"), None),
    (2, 262000, ("gdn", "gdn", "gdn", "qsa"), "yarn"),      # the re-prefill at a crossing: BELOW the stage-1 limit and stage 2 all the same
    (2, 300000, ("gdn", "gdn", "gdn", "qsa"), "yarn"),
    (2, 262000, ("gdn", "gdn", "gdn", "gdn"), None),        # GDN layers have no positions: free
])
def test_403_the_v100_refuses_qsa_by_stage(stage, end, kinds, reason):
    d = dict(S.spec_dict(kinds=list(kinds), reqs=[[0, 0, 20]], max_seq=end), qsa=dict(text_only=True, rope_stage1_max=ORIG, rope_stage=stage))
    sp = VS.StageSpec.from_dict(d)
    assert sp.rope_stage == stage
    got = sp.qsa_refusal()
    assert (got[0] if got else None) == reason
    if reason:
        assert f"stage {stage}" in got[1] and "staged-YaRN" in got[1]


def test_403_an_arm_without_the_stage_word_is_stage_one():
    sp = VS.StageSpec.from_dict(dict(S.spec_dict(kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64), qsa=dict(text_only=True, rope_stage1_max=ORIG)))
    assert sp.rope_stage == 1 and sp.qsa_refusal() is None
