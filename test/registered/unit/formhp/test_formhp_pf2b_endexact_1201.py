"""formhp-pf2b-endexact-1201 (458): the episode's end is the REQUESTS' end, not "largest prefix now + the plan's rest".

The device case (Z1E86 552cdd8c90, 01.12.): a fresh request of 523 695 tokens (staged-YaRN stage 2, limit 524 288) as the
first long request behind an agent load. Today's path computed one pass of 4096 rows while the episode was planned; the precheck then asked
with ``prefix_end = 4096 + 523 695 = 527 791`` and refused "v100a:yarn>524288" -- the request ran today's way (132.1 s; 82-93 s as a stage
episode). ``exec.episode_end`` is the ONE derivation for the precheck and the ARM's ``max_ctx``.

Every danger direction has a mutant (the invariant is a ``check_*`` function, the mutant must go RED). CPU only. Fremdprojekte: none (a
correction of an own derivation; SGLang's ``Req.origin_input_ids`` / ``output_ids`` are the request's own facts and are read, not rebuilt).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_qsa as Q
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.formhp_pf2b_stages import Stage
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_endexact", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)           # the executor tests' fakes (batch / make / FakeSwap / FakeBoot): reused, not rebuilt

N = 523695            # the request of the device case
PASS = 4096           # the pass today's path ran while the episode was planned
LIM1 = 262144         # the staged-YaRN stage-1 limit


class Req:
    """A scheduler request as ForwardBatch.reqs carries it: the prompt's ids and what it generated so far."""

    def __init__(self, n, out=0):
        self.origin_input_ids = range(n)
        self.output_ids = [0] * out


def ep_of(prefix0=0, rest=N):
    return types.SimpleNamespace(prefix0=prefix0, rest_rows=rest, requests=1, rope_stage=2)


def fb_of(lens, prefix, reqs=None):
    fb = T.batch(list(lens), prefix=list(prefix))
    if reqs is not None:
        fb.reqs = list(reqs)
    return fb


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(X.END_FROM_REQS_ENV, raising=False)
    for k in X.END_STATS:
        X.END_STATS[k] = 0
    S.reset_for_tests()
    Q.reset_for_tests()
    X.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    # the executor tests' own stand-ins (their autouse fixture does not reach this module)
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()
    Q.reset_for_tests()
    S.reset_for_tests()


def test_458_request_ends_is_prompt_plus_generated():
    assert X.request_ends(fb_of([8, 4], [16, 0], [Req(100), Req(40, out=5)])) == [100, 45]


def test_458_request_ends_is_none_without_a_list_or_a_prompt():
    assert X.request_ends(None) is None
    assert X.request_ends(fb_of([8], [0])) is None                                   # no request list on the batch
    assert X.request_ends(fb_of([8], [0], [])) is None
    assert X.request_ends(fb_of([8], [0], [types.SimpleNamespace(origin_input_ids=None)])) is None
    assert X.request_ends(fb_of([8], [0], [types.SimpleNamespace(origin_input_ids=7)])) is None   # not a sequence: unreadable = None
    assert X.request_ends(fb_of([8], [0], [Req(0)])) is None


def check_device_case():
    """The plan saw the request at prefix 0 with 523 695 rows left; the booking's batch has prefix 4096 -- the end is 523 695."""
    ep = ep_of(0, N)
    fb = fb_of([16384], [PASS], [Req(N)])
    end = X.episode_end(ep, fb, 1)
    assert end == N, end
    assert X.END_STATS["exact"] == 1 and X.END_STATS["saved_rows_max"] == PASS, X.END_STATS


def test_458_the_end_is_the_requests_end_not_prefix_now_plus_the_plans_rest(caplog):
    caplog.set_level(logging.INFO, logger=X.__name__)
    check_device_case()
    said = [r.getMessage() for r in caplog.records if "EPISODE-END exact" in r.getMessage()]
    assert len(said) == 1 and f"end at {N}" in said[0] and f"said {N + PASS}" in said[0] and "+4096 row(s)" in said[0], said


def test_mutant_458_the_bound_of_before_is_red(monkeypatch):
    monkeypatch.setattr(X, "request_ends", lambda fb: None)                           # the requests are never read: prefix now + the plan's rest
    with pytest.raises(AssertionError):
        check_device_case()


def test_458_no_request_list_keeps_the_bound():
    """An episode laid out in the seam (no batch) and a stand-in batch without requests: the bound of before, exact there."""
    assert X.episode_end(ep_of(4096, N - 4096)) == N
    assert X.episode_end(ep_of(0, N), fb_of([16384], [PASS])) == N + PASS
    assert X.END_STATS["exact"] == 0 and X.END_STATS["bound"] == 2


def check_two_bounds():
    # never ABOVE the bound of before (a request that states more than the plan's rest reaches: the bound holds, it priced the episode)
    assert X.episode_end(ep_of(0, 1000), fb_of([64], [0], [Req(5000)])) == 1000
    # never BELOW what this very pass reaches (a request object that states less than prefix + rows of its own pass)
    assert X.episode_end(ep_of(0, 9000), fb_of([512], [8192], [Req(100)])) == 8192 + 512
    # several requests: the largest end
    assert X.episode_end(ep_of(0, 9000), fb_of([64, 64], [1024, 0], [Req(3000), Req(7000)])) == 7000


def test_458_two_upper_bounds_and_the_pass_itself():
    check_two_bounds()


def test_mutant_458_trusting_the_request_blindly_is_red(monkeypatch):
    real = X.pass_reqs
    monkeypatch.setattr(X, "pass_reqs", lambda fb: [dc_replace(r) for r in real(fb)])   # the pass's rows read as 0: the floor "this pass" is gone
    with pytest.raises(AssertionError):
        check_two_bounds()


def dc_replace(r):
    return X.PassReq(rid=r.rid, rows=0, prefix=0, finishes=r.finishes)


def test_458_switch_off_is_the_bound_of_before(monkeypatch):
    monkeypatch.setenv(X.END_FROM_REQS_ENV, "0")
    assert X.episode_end(ep_of(0, N), fb_of([16384], [PASS], [Req(N)])) == N + PASS
    assert X.END_STATS["exact"] == 0


def qsa_plan(tokens=N):
    st = [Stage("5090", 0, 4, 1), Stage("v100a", 4, 8, 1)]
    return types.SimpleNamespace(verdict="stages", width=8, stages=st, need_mib={"5090": 100.0, "v100a": 3000.0}, wall_ms=100.0, prefix0=0, tokens=tokens,
                                 no_qsa={})


def check_precheck_at_the_real_end():
    S.set_qsa_capable(frozenset({"v100a", "v100b"}))
    S.set_rope_stage1_limit(LIM1)
    S.set_ple_layers({1})
    end = X.episode_end(ep_of(0, N), fb_of([16384], [PASS], [Req(N)]), 1)
    assert Q.precheck(qsa_plan(), prefix_end=end, x=True, requests=1, planned_requests=1, rope_stage=2) is None


def test_458_the_stage2_request_behind_a_small_pass_keeps_its_v100_qsa():
    check_precheck_at_the_real_end()
    # the refusal of the device case, word for word, at the bound of before -- and a request that REALLY ends beyond the stage stays refused
    got = Q.precheck(qsa_plan(), prefix_end=N + PASS, x=True, requests=1, planned_requests=1, rope_stage=2)
    assert got == "V100 QSA planned but no longer allowed: v100a:yarn>524288", got
    end = X.episode_end(ep_of(0, 2 * LIM1 + 1), fb_of([16384], [PASS], [Req(2 * LIM1 + 1)]), 1)
    got = Q.precheck(qsa_plan(2 * LIM1 + 1), prefix_end=end, x=True, requests=1, planned_requests=1, rope_stage=2)
    assert got and "yarn>524288" in got, got


def test_mutant_458_precheck_at_the_bound_is_red(monkeypatch):
    monkeypatch.setenv(X.END_FROM_REQS_ENV, "0")
    with pytest.raises(AssertionError):
        check_precheck_at_the_real_end()


def check_arm_max_ctx(monkeypatch):
    """The ARM's max_ctx (the stage budget, the V100's own yarn refusal read it) is the same derivation: batch [8, 4] at prefix [16, 0], the
    plan's rest 100 -- the bound says 116; the requests end at 60 and 104."""
    ex, ep, ctl, *_ = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=T.FakeSwap(), boot=T.FakeBoot(state_reqs=2))
    ep.rest_rows = 100
    fb = T.batch([8, 4], prefix=[16, 0])
    fb.reqs = [Req(60), Req(104)]
    ex.on_forward(T.MR, fb)
    assert ex.run.order is not None, ex.run.reason
    assert ex.run.order.rest_tokens == 100 and ex.run.order.max_ctx == 104, ex.run.order.max_ctx
    arm = [c for o, c in ctl.sent if o == OR.OP_ARM][0]
    _op, _e, order = OR.decode(arm, OR.job_word(OR.OP_ARM, ex.run.episode))
    assert order.max_ctx == 104


def test_458_the_arms_max_ctx_is_the_same_derivation(monkeypatch):
    check_arm_max_ctx(monkeypatch)


def test_mutant_458_max_ctx_from_the_bound_is_red(monkeypatch):
    monkeypatch.setenv(X.END_FROM_REQS_ENV, "0")
    with pytest.raises(AssertionError):
        check_arm_max_ctx(monkeypatch)
