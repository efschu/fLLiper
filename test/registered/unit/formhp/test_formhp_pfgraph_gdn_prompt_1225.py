# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (FORMHP-PFGRAPH-GDN): a recorded prompt pass of the Form B host computes its linear mixers with the prompt kernels, as a pass from Python of that width does.

The Qwen, 25.12.2026: with those kernels from 32 rows on, the pass from Python won the start's self-test at every width (84 rows: 81 ms against 97 for the recorded one, 102 before), so no pass was recorded
any more -- and in operation the recorded one is the quicker. No card here: the real backend's metadata and pool layouts, the kernels as the step-by-step form (the rig of the prompt kernels' own test)."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import test_formhp_qwen_gdn_prompt_1223 as g
from flliper.jit_kernel import gdn_prompt_basalt as K
from flliper.srt import formhp_pfgraph as pf
from flliper.srt.layers import gdn_prompt as gp
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
from flliper.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import enable_breakable_cuda_graph, is_in_breakable_cuda_graph
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_pfgraph_1026 import runner_cls  # noqa: F401  (fixture: the runner on a stand-in for its base)
from test_formhp_qwen_gdn_prompt_1223 import steps, turn_env  # noqa: F401  (fixtures)

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


@pytest.fixture
def piecewise(monkeypatch):
    """The context the runner sets around a recording and around a replay: the pass's batch, its live rows."""

    def install(fb, rows):
        c = types.SimpleNamespace(forward_batch=fb, raw_num_tokens=rows)
        monkeypatch.setattr(pf, "_context", lambda: c)
        return c

    monkeypatch.delenv(gp.RECORDED_ENV, raising=False)
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "cells", [])
    return install


def _padded(c, rows, bucket):
    """The two products as a recording's segments leave them: the live rows, and behind them whatever the graph's memory held."""
    q, b = torch.full((bucket, c["qkvz"].shape[1]), float("nan"), dtype=c["qkvz"].dtype), torch.full((bucket, c["ba"].shape[1]), float("inf"), dtype=c["ba"].dtype)
    q[:rows], b[:rows] = c["qkvz"], c["ba"]
    return q, b


# ---- one replay's break -------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("prefix, rows, bucket, track", [(0, 84, 96, False), (64, 112, 128, True), (64, 45, 96, False), (64, 300, 384, True)])
def test_the_break_is_the_pass_from_python_on_its_live_rows(turn_env, steps, piecewise, prefix, rows, bucket, track):  # noqa: F811
    """Its rows, the state and the conv window it leaves, the state it keeps inside itself: all of it, and zeros behind the live rows."""
    turns = [(0, prefix + 64)] if track else []
    c, pool, be, fb = g._world([(prefix, rows)], turns=turns, track=[track])
    before = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
    with forward_context(ForwardContext(attn_backend=be)):
        want = gp.maybe(g._mixer(c), c["qkvz"], c["ba"], fb)
        assert want is not None
        after = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
        assert not torch.equal(after.ssm, before.ssm)
        pool.conv.copy_(before.conv)
        pool.ssm.copy_(before.ssm)
        piecewise(fb, rows)
        q, b = _padded(c, rows, bucket)
        with pf.pf_scope(moe_live=True), enable_breakable_cuda_graph():                       # (inside a replay the flags of a recording are set)
            out = pf.gdn_prompt_break(g._mixer(c), q, b, K.V)
    assert out.shape == (bucket, K.V) and out.dtype == torch.bfloat16
    assert torch.equal(out[:rows], want) and torch.count_nonzero(out[rows:]) == 0
    assert torch.equal(pool.ssm, after.ssm) and torch.equal(pool.conv, after.conv)


@pytest.mark.parametrize("why", ["switched off", "no verdict yet", "refused by the start", "a handful of rows", "slower at this width"])
def test_where_the_prompt_kernels_do_not_serve_todays_chain_does(turn_env, steps, piecewise, monkeypatch, why):  # noqa: F811
    rows = 20 if why == "a handful of rows" else 84
    c, pool, be, fb = g._world([(64, rows)], turns=[], track=[False])
    if why == "switched off":
        monkeypatch.setenv(gp.RECORDED_ENV, "0")
    elif why == "no verdict yet":
        monkeypatch.setattr(gp.PromptState, "ok", None)
        monkeypatch.setattr(gp, "decide", lambda *a: pytest.fail("a break asks for no self-test: a recording is under way"))
    elif why == "refused by the start":
        monkeypatch.setattr(gp.PromptState, "ok", False)
    elif why == "slower at this width":
        monkeypatch.setattr(gp.PromptState, "cells", [gp.Cell(84, 5.0, 10.0)])
    seen = []
    monkeypatch.setattr(gp, "chain", lambda mixer, q, b, batch: seen.append((int(q.shape[0]), int(b.shape[0]), batch is fb, is_in_breakable_cuda_graph())) or torch.full((int(q.shape[0]), K.V), 3.0, dtype=torch.bfloat16))
    piecewise(fb, rows)
    q, b = _padded(c, rows, 96)
    kept = pool.ssm.clone()
    with forward_context(ForwardContext(attn_backend=be)), pf.pf_scope(moe_live=True), enable_breakable_cuda_graph():
        out = pf.gdn_prompt_break(g._mixer(c), q, b, K.V)
    assert seen == [(rows, rows, True, False)], "on the live rows, and as a pass from Python: the core would put a break of its own into the replay"
    assert bool((out[:rows] == 3.0).all()) and torch.count_nonzero(out[rows:]) == 0 and torch.equal(pool.ssm, kept) and steps.log == []


def test_todays_chain_is_the_models_own(monkeypatch):
    """Views of the two products, the core, the gated norm -- the very calls of the model's forward, one behind the other."""
    from flliper.srt.models import qwen3_5 as qm

    c = g._case(40)
    seen = []

    class Attn:
        layer_id = 0

        def __call__(self, batch, *, mixed_qkv, a, b):
            seen.append((batch, mixed_qkv, a, b))
            return (mixed_qkv[:, :K.V].float() + a.float().sum() + b.float().sum()).to(torch.bfloat16).view(1, 40, K.HV, K.S)

    norm = lambda core, z: (core.float() * torch.sigmoid(z.float().reshape(core.shape))).to(torch.bfloat16)  # noqa: E731
    me = object.__new__(qm.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(me)
    me.num_v_heads = me.local_num_v_heads = K.HV
    me.num_k_heads = me.local_num_k_heads = K.HK
    me.head_k_dim = me.head_v_dim = K.S
    object.__setattr__(me, "attn", Attn())
    object.__setattr__(me, "norm", norm)
    me._forward_input_proj = lambda x: (c["qkvz"], c["ba"])
    me._core_gnorm_request = lambda *a: None
    me.out_proj = lambda x: (x, None)
    monkeypatch.setattr(qm, "_is_cuda", True)
    monkeypatch.setattr(gp, "maybe", lambda *a, **k: None)
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: True, is_target_verify=lambda: False))
    want = me.forward(torch.zeros(40, 2560), fb)
    got = gp.chain(me, c["qkvz"], c["ba"], fb)
    assert torch.equal(got, want) and got.shape == (40, K.V) and all(torch.equal(x, y) for x, y in zip(seen[0][1:], seen[1][1:])) and seen[0][0] is seen[1][0] is fb


def test_a_wrong_shape_is_refused_by_name(turn_env, steps, piecewise, monkeypatch):  # noqa: F811
    c, _pool, be, fb = g._world([(64, 84)], turns=[], track=[False])
    monkeypatch.setattr(gp, "beside_the_recording", lambda *a: torch.zeros(83, K.V))
    piecewise(fb, 84)
    q, b = _padded(c, 84, 96)
    with forward_context(ForwardContext(attn_backend=be)), pytest.raises(pf.PfGraphRefused, match="gdn_prompt"):
        pf.gdn_prompt_break(g._mixer(c), q, b, K.V)


# ---- the model's seam ---------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scope, graph, switch, breaks", [(True, True, "1", True), (True, True, "0", False), (True, False, "1", False), (False, True, "1", False)])
def test_the_model_puts_one_break_between_its_projections_while_it_is_recorded(monkeypatch, piecewise, scope, graph, switch, breaks):
    """Only in the Form B host's own recording: another runner's recording and a pass from Python go as before."""
    import contextlib

    from flliper.srt.models import qwen3_5 as qm

    monkeypatch.setenv(gp.RECORDED_ENV, switch)
    fb = types.SimpleNamespace(num_token_non_padded_cpu=96, forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: True, is_target_verify=lambda: False))
    piecewise(fb, None)
    me, got = object.__new__(qm.Qwen3_5GatedDeltaNet), []
    torch.nn.Module.__init__(me)
    q, ba = torch.ones(96, K.QKV + K.V, dtype=torch.bfloat16), torch.ones(96, 2 * K.HV, dtype=torch.bfloat16)
    me.num_v_heads, me.num_k_heads = K.HV, K.HK
    me._forward_input_proj = lambda x: (q, ba)
    me.out_proj = lambda x: (x + 1, None)
    monkeypatch.setattr(qm, "_is_cuda", True)
    monkeypatch.setattr(gp, "maybe", lambda *a, **k: got.append("python") or torch.full((96, K.V), 2.0, dtype=torch.bfloat16))
    monkeypatch.setattr(gp, "beside_the_recording", lambda m, a, b, batch: got.append(("break", m is me, int(a.shape[0]), batch is fb)) or torch.full((96, K.V), 5.0, dtype=torch.bfloat16))
    wrapped = []
    real = pf._breakable
    monkeypatch.setattr(pf, "_breakable", lambda fn: wrapped.append(fn.__name__) or real(fn))
    with pf.pf_scope(moe_live=False) if scope else contextlib.nullcontext(), enable_breakable_cuda_graph() if graph else contextlib.nullcontext():
        assert pf.recording() == (scope and graph)
        out = me.forward(torch.zeros(96, 2560), fb)
    assert (got, wrapped) == (([("break", True, 96, True)], ["_pf_gdn_prompt"]) if breaks else (["python"], [])) and torch.equal(out, torch.full((96, K.V), 6.0 if breaks else 3.0, dtype=torch.bfloat16))


def test_the_clock_of_the_breaks_counts_it_as_a_linear_mixer(turn_env, steps, piecewise):  # noqa: F811
    c, _pool, be, fb = g._world([(64, 84)], turns=[], track=[False])
    piecewise(fb, 84)
    pf.take_break_ms()
    with forward_context(ForwardContext(attn_backend=be)):
        pf.gdn_prompt_break(g._mixer(c), *_padded(c, 84, 96), K.V)
    assert pf.take_break_ms().startswith("breaks=gdn:")


def test_a_recorded_width_runs_from_python_while_the_switch_says_so(runner_cls, monkeypatch):  # noqa: F811
    """The comparison in one start, both ways on the same questions."""
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from test_formhp_pfgraph_1026 import _model_runner

    r = runner_cls[0](_model_runner(), (96, 128))
    r._pf_ok = {96: "gain +9%"}
    fb = types.SimpleNamespace(input_ids=torch.zeros(84), batch_size=1, forward_mode=ForwardMode.EXTEND)
    monkeypatch.delenv(pf.REPLAY_ENV, raising=False)
    assert r._pf_eager_reason(fb) is None and r.can_run_graph(fb)
    monkeypatch.setenv(pf.REPLAY_ENV, "0")
    assert r._pf_eager_reason(fb) == f"switched off ({pf.REPLAY_ENV}=0)" and not r.can_run_graph(fb)
    monkeypatch.setenv(pf.REPLAY_ENV, "1")
    assert r.can_run_graph(fb) and r._pf_ok == {96: "gain +9%"}


def test_the_names_and_the_defaults(monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    for k in (gp.RECORDED_ENV, pf.REPLAY_ENV):
        monkeypatch.delenv(k, raising=False)
        assert k in sw.NAMES
    assert gp.recorded_on() and pf.replay_on() and envs.FLLIPER_FORMHP_PFGRAPH_GDN_PROMPT.get() and envs.FLLIPER_FORMHP_PFGRAPH_REPLAY.get()
