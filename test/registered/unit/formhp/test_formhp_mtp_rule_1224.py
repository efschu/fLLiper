# SPDX-License-Identifier: Apache-2.0
"""qwen-mtp-1224 (FORMHP-MTP-RULE): how many drafts of an MTP chain a round may use -- the rule's words on the card against a plain Python form of Basalt's rule, the
accept of the tree that ends there (eagle_sample itself, its Triton kernel interpreted), the row mask of the verify window, the counts, the switches."""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt.speculative import formhp_mtp_rule as R

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

BS, N, V = 5, 7, 40
EDGES = tuple(torch.tensor(R.EDGES, dtype=torch.float32).tolist())           # Basalt compares floats: 0.70f is not under 0.70f


def _keep(probs, th, cap):
    """Basalt's draft_keep, draft by draft (draft_cum.hpp): the first one under the threshold ends the chain."""
    c, n = 1.0, 0
    for p in probs:
        c *= next(a for e, a in zip(EDGES + (2.0,), R.ACCEPT) if p < e)
        if c < th or n == cap:
            break
        n += 1
    return n


def _rule(monkeypatch, cap=0, th=0.0, rows=8, masks=()):
    monkeypatch.setenv(R.CAP_ENV, str(cap))
    monkeypatch.setenv(R.RULE_ENV, str(th))
    r = R.MtpRule(rows, N, "cpu", masks=masks)
    r.begin()
    return r


def _p(seed=1, bs=BS):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(bs, N, generator=g)
    p[0] = 0.995                       # a run that stays
    p[1, 0] = 0.1                      # a first draft nobody should pay for
    p[2] = torch.tensor([0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99])      # the edges themselves belong to the bin above
    return p


@pytest.mark.parametrize("cap, th", [(0, 0.0), (3, 0.0), (0, 0.35), (4, 0.35), (0, 0.05), (1, 0.2), (99, 0.0)])
def test_keep_is_basalts_rule_and_the_cap(monkeypatch, cap, th):
    r, p = _rule(monkeypatch, cap, th), _p()
    for j in range(N):
        r.write(j, p[:, j: j + 1])
    r.decide(BS)
    top = N if cap <= 0 else min(cap, N)
    want = [_keep(row, th, top) for row in p.tolist()] if th else [top] * BS
    assert r.keep[:BS].tolist() == want
    assert r.keep[BS:].tolist() == [N] * 3                                  # rows of no request are not touched
    assert len(set(want)) > 1 or not th or th == 0.05 or cap == 1


def test_the_switches_act_between_two_rounds(monkeypatch):
    r = _rule(monkeypatch)
    at = r.cap.data_ptr(), r.threshold.data_ptr(), r.keep.data_ptr()
    assert r.begin() is False
    monkeypatch.setenv(R.CAP_ENV, "3")
    monkeypatch.setenv(R.RULE_ENV, "0.35")
    assert r.begin() is True and int(r.cap) == 3 and float(r.threshold) == pytest.approx(0.35)
    monkeypatch.setenv(R.CAP_ENV, "0")
    monkeypatch.setenv(R.RULE_ENV, "0")
    assert r.begin() is False and int(r.cap) == N and float(r.threshold) == 0.0
    assert at == (r.cap.data_ptr(), r.threshold.data_ptr(), r.keep.data_ptr())   # the graphs hold these addresses


def test_the_three_names_stand_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert {R.CAP_ENV, R.RULE_ENV, R.CALIB_ENV} <= set(sw.NAMES)
    assert envs.FLLIPER_FORMHP_MTP_CAP.default == 0 and envs.FLLIPER_FORMHP_MTP_RULE.default == 0.0 and envs.FLLIPER_FORMHP_MTP_CALIB.default == 0


def test_the_windows_rows_behind_keep_touch_no_expert_until_the_accept(monkeypatch):
    mask = torch.ones(8 * (N + 1), dtype=torch.int8)
    r = _rule(monkeypatch, cap=3, masks=[mask])
    r.decide(BS)
    m = mask.reshape(8, N + 1)
    assert m[:BS].tolist() == [[1, 1, 1, 1, 0, 0, 0, 0]] * BS and bool((m[BS:] == 1).all())    # the anchor and three drafts
    r.release()
    assert bool((mask == 1).all())


def test_a_round_that_died_leaves_no_row_without_experts(monkeypatch):
    mask = torch.ones(8 * (N + 1), dtype=torch.int8)
    r = _rule(monkeypatch, cap=2, masks=[mask])
    r.open = True
    r.decide(BS)
    assert int(mask.sum()) < mask.numel()
    r.settle()                                                              # the next forward, whatever it is
    assert bool((mask == 1).all()) and r.open is False
    mask[0] = 0
    r.settle()                                                              # nothing open: nothing written
    assert int(mask[0]) == 0


def _verify(r, accepted, seed=3):
    """One verify of chains: request s's target agrees with its first ``accepted[s]`` drafts, then says something else. -> eagle_sample's answer, drafts, target's picks"""
    from flliper.srt.speculative.eagle_utils import eagle_sample

    g, w, bs = torch.Generator().manual_seed(seed), N + 1, len(accepted)
    draft = torch.randint(0, V, (bs, w), generator=g)
    says = torch.randint(0, V, (bs, w), generator=g)
    for s, n in enumerate(accepted):
        says[s, :n] = draft[s, 1: n + 1]
        if n < N:
            says[s, n] = (draft[s, n + 1] + 1) % V
    logits = torch.full((bs * w, V), -5.0)
    logits.scatter_(1, says.reshape(-1, 1), 5.0)
    nxt = torch.arange(1, w + 1).repeat(bs, 1)
    nxt[:, -1] = -1
    vi = SimpleNamespace(draft_token=draft.reshape(-1).to(torch.int64), draft_token_num=w, max_tree_depth=w, tree_topk=1, grammar=None, draft_probs=None,
                         retrieve_index=torch.arange(bs * w).reshape(bs, w), retrieve_next_token=nxt, retrieve_next_sibling=torch.full((bs, w), -1))
    si = SimpleNamespace(acc_additive_penalties=None, acc_scaling_penalties=None, logit_bias=None, has_custom_logit_processor=False, is_all_greedy=True,
                         penalizer_orchestrator=SimpleNamespace(is_required=False))
    batch = SimpleNamespace(device="cpu", forward_mode=SimpleNamespace(is_idle=lambda: False), seq_lens=torch.full((bs,), 100), sampling_info=si)
    inp = vi if r is None else r.limited(vi)
    predict, lens, index = eagle_sample(inp, batch, SimpleNamespace(next_token_logits=logits))
    assert vi.retrieve_next_token[0, 0] == 1 and (r is None or inp is not vi)       # the round's own tree stays whole
    return predict.reshape(bs, w), lens, index, says


@pytest.fixture
def one_rank(monkeypatch):
    from flliper.srt import distributed as D
    from flliper.srt.layers import dp_attention as A

    monkeypatch.setattr(D, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank=0))
    monkeypatch.setattr(A, "is_dp_attention_enabled", lambda: False)
    from flliper.srt.speculative import eagle_utils as U

    monkeypatch.setattr(U, "_SPEC_KERNEL_BACKEND", "triton")                 # the wheel's own kernels need a card; this one can be interpreted
    from flliper.srt.runtime_context import get_context

    had = getattr(get_context(), "_server_args", None)
    get_context().set_server_args(SimpleNamespace(determinism_logits_dump_dir=None, speculative_use_rejection_sampling=False))
    yield
    get_context()._server_args = had


def test_the_accept_ends_where_the_chain_ends(monkeypatch, one_rank):
    accepted = [7, 0, 2, 5, 3]
    _p1, lens, _i, says = _verify(None, accepted)
    assert lens.tolist() == [a + 1 for a in accepted]                        # the stand-in's target agrees as it was told
    r = _rule(monkeypatch)
    _p2, lens, _i, _s = _verify(r, accepted)
    assert lens.tolist() == [a + 1 for a in accepted]                        # no cap: nothing changes
    r = _rule(monkeypatch, cap=3)
    r.decide(BS)
    predict, lens, index, says = _verify(r, accepted)
    assert lens.tolist() == [min(a, 3) + 1 for a in accepted]
    for s in range(BS):                                                      # and the token behind the last draft that counts is the target's own at that place
        last = int(lens[s]) - 1
        assert int(predict[s, last]) == int(says[s, last]) and int(index[s, last]) == s * (N + 1) + last


def test_every_tested_draft_is_counted_once_by_place_and_bin(monkeypatch):
    accepted = [7, 0, 2, 5, 3]
    for cap in (0, 4):
        r, p = _rule(monkeypatch, cap=cap), _p()
        top = cap or N
        for j in range(N):
            r.write(j, p[:, j: j + 1])
        r.decide(BS)
        for _ in range(2):
            r.count(torch.tensor([min(a, top) + 1 for a in accepted]))
        want = torch.zeros(N, len(R.ACCEPT), 2, dtype=torch.int64)
        for s, a in enumerate(accepted):
            a = min(a, top)
            for j in range(top):
                if j > a:
                    break
                b = sum(p[s, j].item() >= torch.tensor(e, dtype=torch.float32).item() for e in R.EDGES)
                want[j, b, 0] += 2
                want[j, b, 1] += 2 * (j < a)
        assert torch.equal(r.table.reshape(N, -1, 2), want), cap
        assert R.expected(want.tolist())[0] == pytest.approx(4 / 5) and R.expected(want.tolist())[-1] == (1.0 if not cap else 0.0)
        assert r.line("x").count("|") == N * (len(R.ACCEPT) - 1) and f"cap={top}" in r.line()


def test_the_drafts_probability_is_the_heads_own(monkeypatch):
    x = torch.randn(3, V)
    pick = x.argmax(-1, keepdim=True)
    want = torch.softmax(x, -1).gather(1, pick)
    assert torch.allclose(R.MtpRule.chance(x.to(torch.bfloat16), pick), want, atol=2e-2)
    near = torch.full_like(x, float("-inf"))
    near.scatter_(1, x.topk(4).indices, x.topk(4).values)                    # a head that computes its near-best rows only
    got = R.MtpRule.chance(near, pick)
    assert bool(torch.isfinite(got).all()) and bool((got >= want).all()) and bool((got <= 1.0).all())


class _Runner:
    """The draft model of a chain: step k's logits, its hidden states a running number."""

    model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLMMTP"]))
    canary_manager = None

    def __init__(self, logits):
        self.logits, self.k = logits, 0

    def forward(self, fb):
        out = SimpleNamespace(next_token_logits=self.logits[self.k], hidden_states=torch.full((BS, 4), float(self.k)))
        self.k += 1
        return SimpleNamespace(logits_output=out)


def _chain(rule, hot=None, steps=N):
    from flliper.srt.speculative import eagle_worker_v2 as E

    g = torch.Generator().manual_seed(8)
    logits = [torch.randn(BS, V, generator=g) * 3 for _ in range(steps - 1)]
    p0, first = torch.rand(BS, 1, generator=g), torch.randint(0, V, (BS, 1), generator=g)
    w = SimpleNamespace(mtp_rule=rule, speculative_num_steps=steps, topk=1, hot_token_id=hot, survival_probe=None, index_share_for_mtp_iteration=False, _spec_solo_active=True,
                        server_args=SimpleNamespace(speculative_use_rejection_sampling=False), draft_runner=_Runner(logits), speculative_num_draft_tokens=steps + 1,
                        draft_attn_backend=SimpleNamespace(attn_backends=[None] * steps), _topk1_parents_prealloc=torch.zeros(8, steps, dtype=torch.long),
                        _topk1_score_indices_prealloc=torch.zeros(8, steps, dtype=torch.long))
    fb = SimpleNamespace(spec_info=SimpleNamespace(topk_p=p0, topk_index=first, hidden_states=torch.zeros(BS, 4), dsa_topk_indices=None), batch_size=BS, input_ids=None, draft_penalties=None,
                         out_cache_loc=torch.zeros(BS * steps, dtype=torch.long), positions=torch.zeros(BS, dtype=torch.long))
    tokens = E.EagleDraftWorker.draft_forward(w, fb)[2]
    return logits, p0, tokens


@pytest.mark.parametrize("hot", [None, "subset"])
def test_the_real_chain_leaves_each_drafts_probability_and_the_decision(monkeypatch, hot):
    """EagleDraftWorker.draft_forward itself: the first probability comes with the round's draft input, the others where the token is picked, in the head's own columns also
    where a map turns the pick into an id of the whole vocabulary."""
    ids = None if hot is None else torch.randperm(1000)[:V]
    r = _rule(monkeypatch, th=0.35)
    logits, p0, tokens = _chain(r, hot=ids)
    want = torch.cat([p0] + [torch.softmax(x, -1).max(-1, keepdim=True).values for x in logits], dim=1)
    assert torch.allclose(r.p[:BS], want, atol=1e-5)
    assert r.keep[:BS].tolist() == [_keep(row, 0.35, N) for row in r.p[:BS].tolist()]
    _l, _p0, plain = _chain(None, hot=ids)
    assert torch.equal(tokens, plain)                                        # what is drafted does not change
    r2 = _rule(monkeypatch, th=0.35)
    _chain(r2, steps=3)                                                      # a chain of another length (SGLang's runtime states): the rule keeps out
    assert bool((r2.p == 0).all()) and r2.keep.tolist() == [N] * 8


def _worker(**kw):
    d = dict(topk=1, speculative_num_steps=3, server_args=SimpleNamespace(speculative_use_rejection_sampling=False), survival_probe=None, draft_kv_only=False,
             _spec_solo_active=True, _spec_solo_is_host=True, _max_chain_bs=lambda: 8, device="cpu")
    d.update(kw)
    return SimpleNamespace(**d)


def test_only_the_mtp_chain_of_the_form_b_host_has_a_rule(monkeypatch):
    monkeypatch.setattr(R, "_CURRENT", {"rule": None})
    monkeypatch.setattr(R, "_UNRECORDED", {"said": None})
    monkeypatch.setenv(R.NODES_ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    r = R.for_draft_worker(_worker())
    assert (r.rows, r.steps) == (8, 3) and R.current() is r
    for why, kw in {"a tree": dict(topk=2), "one step": dict(speculative_num_steps=1), "another probe": dict(survival_probe=object()), "K/V only": dict(draft_kv_only=True),
                    "a rank that drafts nothing": dict(_spec_solo_is_host=False),
                    "rejection sampling": dict(server_args=SimpleNamespace(speculative_use_rejection_sampling=True))}.items():
        assert R.for_draft_worker(_worker(**kw)) is None, why
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    assert R.for_draft_worker(_worker()) is None
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert R.for_draft_worker(_worker()) is None


@pytest.mark.parametrize("env, there", [({}, False), ({R.RULE_ENV: "0.35"}, True), ({R.CAP_ENV: "2"}, True), ({R.CALIB_ENV: "1"}, True), ({R.NODES_ENV: "1"}, True), ({R.NODES_ENV: "0", R.RULE_ENV: "0.35"}, False),
                                       ({R.RULE_ENV: "0", R.CAP_ENV: "0", R.CALIB_ENV: "0"}, False), ({R.NODES_ENV: "auto"}, False)])
def test_a_start_that_does_not_ask_records_nothing_of_the_rule(monkeypatch, caplog, env, there):
    """0.1 ms of every round on the 5090 went into probabilities nobody read. No rule on the worker = the chain, the accept and the first draft's probability as they were before there was one."""
    import logging

    monkeypatch.setattr(R, "_CURRENT", {"rule": None})
    monkeypatch.setattr(R, "_UNRECORDED", {"said": None})
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    for k in (R.RULE_ENV, R.CAP_ENV, R.CALIB_ENV, R.NODES_ENV):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    caplog.set_level(logging.INFO)
    r = R.for_draft_worker(_worker())
    assert (r is not None) is there and R.current() is r
    text = [x.getMessage() for x in caplog.records if R.MARK in x.getMessage()]
    assert len(text) == 1 and (" ON chains of 3 drafts" in text[0]) is there and ("not recorded" in text[0]) is not there
    if there:
        return
    caplog.clear()
    assert R.request_done("a") is None and (bool(caplog.records) is (env.get(R.RULE_ENV) == "0.35"))      # (nothing is asked for: nothing is said)
    monkeypatch.setenv(R.RULE_ENV, "0.35")                                                                  # the switch file, in the run: it comes to nothing, and the log says so once
    assert [R.request_done(x) for x in "bcd"] == [None] * 3
    assert sum("has not recorded it" in x.getMessage() for x in caplog.records) == 1


def test_another_drafter_says_nothing_about_the_rule(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(R, "_CURRENT", {"rule": None})
    monkeypatch.setattr(R, "_UNRECORDED", {"said": None})
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    monkeypatch.setenv(R.RULE_ENV, "0.35")
    caplog.set_level(logging.INFO)
    assert R.for_draft_worker(_worker()) is None and R.request_done("a") is None and not caplog.records


def test_the_table_is_said_at_a_requests_end_while_a_measurement_asks(monkeypatch, caplog):
    import logging

    r = _rule(monkeypatch)
    monkeypatch.setattr(R, "_CURRENT", {"rule": r})
    monkeypatch.setenv(R.CALIB_ENV, "0")
    assert R.request_done("a") is None
    monkeypatch.setenv(R.CALIB_ENV, "1")
    caplog.set_level(logging.INFO)
    from flliper.srt.speculative import accept_profile

    monkeypatch.setenv("FLLIPER_LOG_SPEC_ACCEPT_PROFILE_HEAD_ROUNDS", "64")
    monkeypatch.setattr(accept_profile, "_is_log_rank", lambda: True)
    accept_profile.log_finished(SimpleNamespace(rid="probe-1", spec_correct_drafts_histogram=[1, 2], origin_input_ids=[1, 2, 3]))
    assert any("FORMHP-MTP-RULE TABLE rid=probe-1 steps=7" in x.getMessage() for x in caplog.records)
