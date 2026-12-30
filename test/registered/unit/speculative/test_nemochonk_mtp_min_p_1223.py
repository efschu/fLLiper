# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: a request's min_p in the MTP / EAGLE verify (``eagle_utils.eagle_sample``). CPU only.

THE METAL (c13, boot 23.12.): 'FORMHP-CXXLOOP RECORD-READS key=mtp/w4/bs1/.../sampling=target ... static:temperatures x3 ... static:top_ks x3, static:top_ps x3' -- no min_p in any
of the 16 recorded keys, and ``eagle_sample`` never named it: the FIRST token of an answer (the normal sampler) was drawn with the request's min_p, every token of the decode without.
THE RULES pinned here: the target rows of the verify are the normal sampler's for a batch with min_p (top-k renorm -> top-p renorm -> keep ``p >= min_p * max(p)``), checked against the
float64 reference of ``formhp_sampler_parity``; a row with min_p 0 keeps today's distribution; mixed batches and rounds with a grammar's mask; no second row set; the value is DATA of the
recorded round, so no batch gets a key of its own for it.
The device kernels (top-k / top-p renorm, the tree accept) have torch stand-ins; the accept's stand-in keeps the rows it was given."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys
import types

import pytest
import torch

from flliper.srt.speculative import eagle_utils as eu
from flliper.srt.speculative import formhp_mtp_cxx_tail as mt
from flliper.srt.speculative import formhp_sampler_parity as sp

W, V, ALL = 4, 256, 1 << 30


def _top_k(probs, ks):
    rank = probs.argsort(dim=-1, descending=True).argsort(dim=-1)
    p = torch.where(rank < ks.view(-1, 1).to(torch.int64), probs, torch.zeros_like(probs))
    return p / p.sum(-1, keepdim=True)


def _top_p(probs, ps):
    s, i = probs.sort(dim=-1, descending=True)
    kept = torch.where((s.cumsum(-1) - s < ps.view(-1, 1)) | (ps.view(-1, 1) >= 1.0), s, torch.zeros_like(s))      # (1.0 = all: a float32 sum may reach 1 before the last tokens)
    p = torch.zeros_like(probs).scatter_(1, i, kept)
    return p / p.sum(-1, keepdim=True)


class _Kernels:
    """The device kernels' stand-ins: the order they are called in, what top-p returned, what the accept was given."""

    def __init__(self, monkeypatch):
        self.calls, self.top_p_out, self.target = [], None, None
        m = types.ModuleType("sgl_kernel")
        m.top_k_renorm_prob, m.top_p_renorm_prob, m.tree_speculative_sampling_target_only = self.k, self.p, self.tree
        monkeypatch.setitem(sys.modules, "sgl_kernel", m)
        dense = sp.min_p_dense
        monkeypatch.setattr(sp, "min_p_dense", lambda probs, mps: (self.calls.append("min_p"), dense(probs, mps))[1])

    def k(self, probs, ks):
        self.calls.append("top_k")
        return _top_k(probs, ks)

    def p(self, probs, ps):
        self.calls.append("top_p")
        self.top_p_out = _top_p(probs, ps)
        self.top_p_rows = self.top_p_out.clone()
        return self.top_p_out

    def tree(self, **kw):
        self.calls.append("accept")
        self.target = kw["target_probs"]
        kw["predicts"].zero_()
        kw["accept_token_num"].zero_()


@pytest.fixture
def world(monkeypatch):
    from flliper.srt import distributed, runtime_context
    from flliper.srt.layers import dp_attention

    args = types.SimpleNamespace(speculative_use_rejection_sampling=False, speculative_accept_threshold_single=0.3, speculative_accept_threshold_acc=0.09,
                                 determinism_logits_dump_dir=None, sampling_backend="flashinfer")
    monkeypatch.setattr(eu, "_is_cpu", False)
    monkeypatch.setattr(runtime_context, "get_server_args", lambda: args)
    monkeypatch.setattr(dp_attention, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: types.SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.delenv(sp.ENV, raising=False)
    return _Kernels(monkeypatch), args


def _logits(bs, seed=1):
    x = torch.randn(bs * W, V, generator=torch.Generator().manual_seed(seed)) * 2.0
    x[:, :5] += 3.0                                                                      # a head: top-p and min_p cut something
    return x


def _info(rows):
    t = lambda i, dt: torch.tensor([r[i] for r in rows], dtype=dt)                       # noqa: E731
    return types.SimpleNamespace(is_all_greedy=False, sampling_seed=None, acc_additive_penalties=None, acc_scaling_penalties=None, logit_bias=None, has_custom_logit_processor=False,
                                 temperatures=t(0, torch.float32).view(-1, 1), top_ks=t(1, torch.int32), top_ps=t(2, torch.float32), min_ps=t(3, torch.float32))


def _verify(logits, si, mask=None, grammar=None):
    """One verify round; the rows [bs * W, V] the accept kernel was given stand in ``kernels.target``."""
    bs = int(si.top_ks.shape[0])
    vi = types.SimpleNamespace(draft_token=torch.zeros(bs * W, dtype=torch.int64), draft_token_num=W, max_tree_depth=W, tree_topk=1, draft_probs=None, grammar=grammar,
                               retrieve_index=None, retrieve_next_token=None, retrieve_next_sibling=None)
    batch = types.SimpleNamespace(device="cpu", forward_mode=types.SimpleNamespace(is_idle=lambda: False), seq_lens=torch.zeros(bs, dtype=torch.int64), sampling_info=si)
    eu.eagle_sample(vi, batch, types.SimpleNamespace(next_token_logits=logits.clone()), mask)


def _worst(target, logits, rows):
    """The largest distance of the accept's rows to the float64 reference (an independent per-token predicate) and whether every row keeps the same tokens."""
    got, worst, same = target.reshape(-1, V).double(), 0.0, True
    for b, (t, k, p, m) in enumerate(rows):
        for w in range(W):
            ref = sp.reference_probs(logits[b * W + w], t, min(k, V), p, m, flashinfer_minp_order=True)
            worst, same = max(worst, float((got[b * W + w] - ref).abs().max())), same and torch.equal(got[b * W + w] > 0, ref > 0)
    return worst, same


#: (temperature, top_k, top_p, min_p): the operation's default, a request that says 0, all filters at once, a strong min_p, a greedy row (top_k 1) in a sampling batch
MIXED = [(0.7, ALL, 1.0, 0.005), (0.7, ALL, 0.95, 0.0), (0.8, 40, 0.9, 0.05), (1.2, ALL, 1.0, 0.3), (1.0, 1, 1.0, 0.005)]


def test_a_mixed_batch_is_verified_against_every_rows_own_min_p(world):
    k, _ = world
    lg = _logits(len(MIXED))
    _verify(lg, _info(MIXED))
    worst, same = _worst(k.target, lg, MIXED)
    assert worst < 2e-5 and same, worst                                                  # MUTANT 'min_p not read' (before): the rows with min_p keep every token
    kept = (k.target.reshape(len(MIXED), W, V) > 0).sum(-1)
    assert int(kept[1].min()) > int(kept[3].max()) and kept[4].tolist() == [1] * W


def test_without_min_p_the_distribution_is_todays(world, monkeypatch):
    k, _ = world
    rows = [(0.7, ALL, 0.9, 0.0), (1.0, 50, 1.0, 0.0), (0.7, ALL, 1.0, 0.0)]
    lg = _logits(3, seed=3)
    _verify(lg, _info(rows))
    new = k.target.clone()
    monkeypatch.setenv(sp.ENV, "0")                                                      # the way back: the accept as before
    k.calls.clear()
    _verify(lg, _info(rows))
    assert "min_p" not in k.calls and torch.equal(new > 0, k.target > 0)
    assert float((new - k.target).abs().max()) < 1e-6


def test_min_p_one_leaves_the_best_token_whatever_the_temperature(world):
    k, _ = world
    lg = _logits(2, seed=4)
    _verify(lg, _info([(1.2, ALL, 1.0, 1.0), (3.0, ALL, 0.95, 1.0)]))
    t = k.target.reshape(-1, V)
    assert torch.equal(t.argmax(-1), lg.argmax(-1)) and torch.equal((t > 0).sum(-1), torch.ones(2 * W, dtype=torch.int64)) and float(t.max(-1).values.min()) == pytest.approx(1.0)


def test_a_grammars_mask_comes_first_and_the_best_allowed_token_sets_the_bound(world):
    k, _ = world
    rows = [(0.7, ALL, 1.0, 0.1), (0.7, ALL, 1.0, 0.0), (0.9, 30, 0.95, 1.0)]
    lg = _logits(3, seed=5)
    mask = torch.rand(3 * W, V, generator=torch.Generator().manual_seed(6)) < 0.5
    mask[torch.arange(3 * W), lg.argmax(-1)] = True                                      # the best token of every row is forbidden
    grammar = types.SimpleNamespace(apply_vocab_mask=lambda logits, vocab_mask: logits.masked_fill_(vocab_mask, float("-inf")))
    _verify(lg, _info(rows), mask=mask, grammar=grammar)
    worst, same = _worst(k.target, lg.masked_fill(mask, float("-inf")), rows)
    assert worst < 2e-5 and same, worst
    assert not bool((k.target.reshape(-1, V) > 0)[mask].any())


def test_the_first_token_and_the_decode_use_one_order_and_the_same_rows(world, monkeypatch):
    """The normal sampler (an answer's first token) and the verify get the same logits: the same filters in the same order, the same rows in front of min_p, the same min_p."""
    from flliper.srt.layers import sampler as ns

    k, args = world
    rows = MIXED[:4]
    lg = _logits(4, seed=7)
    _verify(lg, _info(rows))
    assert k.calls == ["top_k", "top_p", "min_p", "accept"]
    decode_rows, decode = k.top_p_rows.reshape(4, W, V)[:, 0], k.target.reshape(4, W, V)[:, 0].clone()
    k.calls.clear()
    got = {}

    def sample(probs, min_ps):
        k.calls.append("min_p")
        got.update(rows=probs.clone(), min_ps=min_ps)
        return probs.argmax(-1)

    for name, fn in (("top_k_renorm_prob", k.k), ("top_p_renorm_prob", k.p), ("min_p_sampling_from_probs", sample), ("_has_sgl_sampling_kernels", True), ("get_server_args", lambda: args)):
        monkeypatch.setattr(ns, name, fn, raising=False)
    si = _info(rows)
    si.need_min_p_sampling = True
    first = lg.reshape(4, W, V)[:, 0]
    ns.Sampler._sample_from_probs(types.SimpleNamespace(), torch.softmax(first / si.temperatures, -1), si, torch.zeros(4), False)
    assert k.calls == ["top_k", "top_p", "min_p"]                                        # MUTANT 'min_p before top-p': another order than the first token's
    assert torch.allclose(got["rows"], decode_rows, atol=1e-6) and torch.equal(got["min_ps"], si.min_ps)
    kept = torch.where(got["rows"] >= si.min_ps.view(-1, 1) * got["rows"].amax(-1, keepdim=True), got["rows"], torch.zeros_like(got["rows"]))
    assert torch.allclose(kept / kept.sum(-1, keepdim=True), decode, atol=1e-6)


def test_min_p_needs_no_second_row_set(world):
    k, _ = world
    _verify(_logits(2), _info(MIXED[:2]))
    assert k.target.data_ptr() == k.top_p_out.data_ptr()                                 # top-p's own output, changed in place


def test_min_p_is_data_of_the_recorded_round_and_no_key(monkeypatch):
    """One recorded round a batch size serves every min_p: the value is copied into the key's statics, it is in no key, and no value sends a round to the Python stretch."""
    from flliper.srt.speculative import formhp_round_rng as rrng

    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", raising=False)
    monkeypatch.setattr(rrng, "active", lambda dev: object())
    ctx = lambda si: types.SimpleNamespace(sampling_info=si, batch=types.SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64)))  # noqa: E731
    keys = {mt.MtpCxxTail._sampling_key(None, ctx(_info([(0.7, ALL, 1.0, a), (0.7, ALL, 1.0, b)]))) for a, b in ((0.0, 0.0), (0.005, 0.0), (0.005, 0.005), (1.0, 0.3))}
    assert keys == {(("target",), "")}
    assert "min_ps" in mt.SAMPLING_TENSORS                                               # MUTANT 'not among the statics': the recording keeps the boot's zeros
    si = _info(MIXED[:2])
    si.min_ps = None
    assert mt.MtpCxxTail._sampling_key(None, ctx(si)) == (None, "sampling_info")


def test_a_finished_requests_line_names_the_min_p_it_ran_with():
    """The acceptance on the device reads it there: a request that sent none ran with the operator's 0.005, one that sent 0 with 0 (a client that always sends 0 is seen the same way)."""
    from flliper.srt.managers import tokenizer_manager as tm

    line = lambda sp, pref: tm._formhp_req_done_line("r1", {"prompt_tokens": 9, "finish_reason": {"type": "stop"}}, 0.0, 1.0, 96, salt=False,  # noqa: E731
                                                     min_p=tm._formhp_req_min_p(types.SimpleNamespace(obj=types.SimpleNamespace(sampling_params=sp)), pref))
    assert line({"min_p": 0.005}, {"min_p": 0.005}).endswith("end=stop salt=no min_p=0.005")   # a chat request: the default stands in its own parameters
    assert line({"min_p": 0.0}, {"min_p": 0.005}).endswith(" min_p=0")                         # the client's own 0
    assert line({"temperature": 0.7}, {"min_p": 0.005}).endswith(" min_p=0.005")               # /generate without one: merged behind the line's parameters
    assert "min_p" not in line({"temperature": 0.7}, None) and "min_p" not in line([{"min_p": 0.1}], None)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
