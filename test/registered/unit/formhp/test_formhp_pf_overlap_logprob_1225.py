# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_PF_OVERLAP_LOGPROB: a wide pass that is asked for probabilities runs in overlapping ranges like every other request's, and answers what the pass in one piece answers.

Why. A question with logprobs was refused by the cut (reason=logprob) and ran in one piece. Whoever checks with probabilities whether a build computes right looked at a pass that no other prompt of that
length runs: of 239 passes of 4 097 rows or more in one server's log 195 were such checks, in one piece, and the 44 real ones, in ranges, had never been looked at.

  1. The operating batch of the real ``ForwardBatch.init_new`` with such a question: switched off it is refused by its name as before; else it is cut, the ranges ask for nothing and carry none of what the question
     brought, and the pass's own batch keeps all of it. Whatever else the cut refuses it still refuses, and the family without the question, too.
  2. The real layer glue (``Qwen4ExpModel._formhp_wavefront_layers``) over the real host runtime and its two partners (the toy world of test_formhp_pfovl_1026), and what it returns through the real
     ``LogitsProcessor`` with the pass's own batch: every probability, the best tokens beside them and the next token's logits are those of the pass in one piece. One request in 2 and 3 ranges, and a short
     request in front of a long one (the long one is moved to the front and back).

MUTANTS (each red): a range that keeps the question; the family kept by the ranges; the switch read as off by default; the switch without the question's fields let through.
"""
from __future__ import annotations

import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_formhp_pfovl_1026 as O  # noqa: E402  -- the toy world: a causal model over the real host runtime and two partners
import test_v100_wavefront_fields_1222 as F  # noqa: E402  -- the operating batch
from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.layers import logits_processor as LP  # noqa: E402
from test_formhp_pfovl_1026 import rig_factory  # noqa: E402,F401

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ENV = "FLLIPER_FORMHP_PF_OVERLAP_LOGPROB"
FAMILY = ("top_logprobs_nums", "token_ids_logprobs", "extend_input_logprob_token_ids_gpu")
VOCAB = 50


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (ENV, "FLLIPER_FORMHP_PF_OVERLAP_MULTI", "FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT"):
        monkeypatch.delenv(k, raising=False)


def _asked(monkeypatch, spans=((0, F.T_BOOT),), rows=601):
    """The operating batch, its requests asking for the probabilities of their last ``rows`` tokens and the five best beside each."""
    real = F._schedule_batch

    def with_question(sp, track):
        sb = real(sp, track)
        sb.return_logprob = True
        sb.top_logprobs_nums, sb.token_ids_logprobs = [5] * len(sp), [None] * len(sp)
        sb.extend_logprob_start_lens = [n - rows for _, n in sp]
        sb.extend_input_logprob_token_ids = torch.arange(rows * len(sp))
        return sb

    monkeypatch.setattr(F, "_schedule_batch", with_question)
    fb = F._operating_batch(monkeypatch, spans=spans)
    assert fb.return_logprob and all(getattr(fb, n) is not None for n in FAMILY), "init_new brings the question along"
    return fb


# ---- 1. the cut ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_switched_off_the_question_is_refused_by_its_name(monkeypatch):
    fb = _asked(monkeypatch)
    monkeypatch.delenv(ENV, raising=False)
    assert pfo.batch_refusal(fb) is None, "nobody has to ask for it"
    monkeypatch.setenv(ENV, "0")
    assert pfo.batch_refusal(fb) == "logprob"
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="logprob"):
        pfo.build_children(fb, F.M_CUT, track_chunk=F.TRACK_CHUNK)


@pytest.mark.parametrize("spans,cut", [(((0, F.T_BOOT),), (2048, 4096)), (((2048, 4992), (0, 3200)), (2496,))])
def test_the_ranges_ask_for_nothing_and_the_passes_own_batch_keeps_the_question(monkeypatch, spans, cut):
    monkeypatch.setenv(ENV, "1")
    fb = _asked(monkeypatch, spans=spans)
    before = {n: getattr(fb, n) for n in FAMILY + ("return_logprob", "extend_logprob_start_lens_cpu")}
    many = len(spans) > 1
    assert (pfo.multi_refusal if many else pfo.batch_refusal)(fb) is None
    kids = (pfo.build_children_multi_k if many else pfo.build_children_k)(fb, cut, track_chunk=F.TRACK_CHUNK)
    assert len(kids) == len(cut) + 1
    for c in kids:
        assert c.return_logprob is False and all(getattr(c, n) is None for n in FAMILY)
        meta = LP.LogitsMetadata.from_forward_batch(c)
        assert not meta.extend_return_logprob and not meta.extend_return_top_logprob
    assert all(getattr(fb, n) is v for n, v in before.items())
    assert fb.extend_logprob_start_lens_cpu == [n - 601 for _, n in spans]


def test_a_short_request_in_front_the_long_one_is_moved_and_asks_for_nothing(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    fb = _asked(monkeypatch, spans=((0, 256), (0, 7936)), rows=100)
    r, base = pfo.rotate_requests(fb, 1)
    assert base == 256 and r.return_logprob is False and fb.return_logprob is True
    assert all(c.return_logprob is False for c in pfo.build_children_multi_k(r, (4096,), track_chunk=F.TRACK_CHUNK))


def test_what_else_is_refused_stays_refused(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    fb = _asked(monkeypatch)
    fb.input_embeds = torch.zeros(F.T_BOOT, 4)
    assert pfo.batch_refusal(fb) == "field:input_embeds"
    plain = F._operating_batch(monkeypatch)
    plain.return_logprob = False                              # the family without the question: nobody knows who set it
    assert pfo.batch_refusal(plain) == "field:top_logprobs_nums"


# ---- 2. what the pass answers -------------------------------------------------------------------------------------------------------------------------------------------------
def _head():
    lp = LP.LogitsProcessor.__new__(LP.LogitsProcessor)
    torch.nn.Module.__init__(lp)
    lp.__dict__.update(vocab_size=VOCAB, logit_scale=None, use_attn_tp_group=False, use_fp32_lm_head=False, rl_on_policy_target=None, do_tensor_parallel_all_gather=False,
                       do_tensor_parallel_all_gather_dp_attn=False, final_logit_softcapping=None, verify_local_vocab=False, enable_logprobs_chunk=True, logprobs_chunk_size=8)
    return lp, types.SimpleNamespace(weight=torch.randn(VOCAB, kit.H, generator=torch.Generator().manual_seed(5)))


def _question(ext, pre, rows):
    from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode

    T, bs = sum(ext), len(ext)
    starts = [sum(ext[:i]) for i in range(bs)]
    kw = dict(batch_size=bs, req_pool_indices=torch.arange(3, 3 + bs), seq_lens=torch.tensor([p + n for p, n in zip(pre, ext)]), seq_lens_cpu=torch.tensor([p + n for p, n in zip(pre, ext)]),
              seq_lens_sum=sum(pre) + T, positions=torch.cat([torch.arange(p, p + n) for p, n in zip(pre, ext)]), extend_seq_lens=torch.tensor(ext), extend_prefix_lens=torch.tensor(pre),
              extend_start_loc=torch.tensor(starts), extend_prefix_lens_cpu=list(pre), extend_seq_lens_cpu=list(ext), capture_hidden_mode=CaptureHiddenMode.NULL)
    fb = O._fb(T=T, p=pre[0], **kw)
    g = torch.Generator().manual_seed(9)
    fb.return_logprob, fb.top_logprobs_nums, fb.token_ids_logprobs = True, [4] * bs, [None] * bs
    fb.extend_logprob_start_lens_cpu = [n - r for n, r in zip(ext, rows)]
    fb.extend_input_logprob_token_ids_gpu = torch.randint(0, VOCAB, (sum(rows),), generator=g)
    return fb


@pytest.mark.parametrize("ranges", ["2", "3"])
def test_every_probability_is_that_of_the_pass_in_one_piece(rig_factory, monkeypatch, ranges):  # noqa: F811
    import flliper.srt.models.qwen4_exp as q
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", ranges)
    pfo.reset_range_policy(probe_every=0)
    T, p, rows = 40, 4, 33                                     # the question reaches back over the cut(s): its rows come out of more than one range
    r_one, r_cut = rig_factory(), rig_factory()
    toy, x, (lp, head) = O.make_toy(r_one), O.tokens(T), _head()
    for r in (r_one, r_cut):
        r.host.route_fn = lambda mlp, h, fb: O.route(toy, mlp.layer, h)
        r.host.shared_fn = lambda mlp, h: kit.shared_out(toy.W, h)
    parent = O._Backend("parent", O._Pool(None))
    pfo.set_backend_factory(lambda: O._Backend("range", parent.req_to_token_pool))
    fb = _question([T], [p], [rows])

    def answer(rig, run):
        fw.install_formhp_host_runtime(rig.host)
        try:
            with forward_context(ForwardContext(attn_backend=parent)):
                out = run(O._glue_model(toy, O.ReqState(T), []))
        finally:
            fw.clear_formhp_runtimes()
        return out

    try:
        cut = lambda m: q.Qwen4ExpModel._formhp_wavefront_layers(m, x, fb.positions, fb, None, ())  # noqa: E731
        monkeypatch.setenv(ENV, "0")
        assert answer(r_cut, cut) is None and not any("mode=wavefront" in ln for ln in r_cut.lines), "off: the pass in one piece, as before"
        monkeypatch.setenv(ENV, "1")
        got = answer(r_cut, cut)
        assert got is not None
        want, _ = answer(r_one, lambda m: m._qwen4_layer_loop(x, None, fb.positions, fb, None, [], ()))
    finally:
        pfo.set_backend_factory(None)
        r_one.close()
        r_cut.close()
    ln = [ln for ln in r_cut.lines if "mode=wavefront" in ln]
    assert len(ln) == 1 and f" ranges={ranges} " in ln[0], r_cut.lines
    a, b = (lp.forward(None, h.float(), head, fb) for h in (got[0], want))
    assert a.input_token_logprobs.shape == (rows,) and torch.equal(a.input_token_logprobs, b.input_token_logprobs)
    assert torch.equal(a.next_token_logits, b.next_token_logits)
    flat = lambda v: torch.cat([torch.as_tensor(y).reshape(-1) for y in v])  # noqa: E731
    assert torch.equal(flat(a.input_top_logprobs_val), flat(b.input_top_logprobs_val)) and torch.equal(flat(a.input_top_logprobs_idx), flat(b.input_top_logprobs_idx))
    ref = torch.log_softmax(want.float()[-rows:] @ head.weight.T, dim=-1)[torch.arange(rows), fb.extend_input_logprob_token_ids_gpu]
    assert torch.allclose(a.input_token_logprobs, ref, atol=1e-5), "and they are the probabilities of these tokens at these rows"


def test_two_requests_come_back_in_their_own_order(monkeypatch):
    """The rows of a moved pass go back where they came from (``cat_unrotated``) before anybody makes probabilities of them."""
    monkeypatch.setenv(ENV, "1")
    lp, head = _head()
    ext, rows = [6, 40], [3, 20]
    fb = _question(ext, [0, 0], rows)
    hidden = torch.randn(sum(ext), kit.H, generator=torch.Generator().manual_seed(1))
    assert pfo.multi_refusal(fb) is None
    r, base = pfo.rotate_requests(fb, 1)
    bounds = [0, 16, 32, sum(ext)]
    parts = [v.clone() for v in pfo.rotated_range_views(hidden, base, bounds, 0)]
    assert not torch.equal(torch.cat(parts), hidden) and r.extend_seq_lens_cpu == [40, 6]
    a, b = (lp.forward(None, h, head, fb) for h in (pfo.cat_unrotated(parts, base), hidden))
    assert a.input_token_logprobs.shape == (sum(rows),) and torch.equal(a.input_token_logprobs, b.input_token_logprobs) and torch.equal(a.next_token_logits, b.next_token_logits)
    assert not torch.equal(lp.forward(None, torch.cat(parts), head, fb).input_token_logprobs, b.input_token_logprobs)
