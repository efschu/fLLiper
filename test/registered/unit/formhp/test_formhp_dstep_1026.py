# SPDX-License-Identifier: Apache-2.0
"""formhp-dstep-1026: the Form B decode step outside the verify graph. CPU only.

* FORMHP-DSTEP (formhp_dstep.py): the round's host time cut at named marks, medians per line.
* the sync-free draft plan under a paged KV: the host computes the EXACT page-aligned compact draft lengths from the
  exact mirror with the device's own arithmetic (FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED, default on, 0 = the envelope).
* the DFlash2 selector folded into the draft graph on the Form B solo host with a host-only vocabulary
  (FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD, default on, 0 = eager): greedy rows bit-identical to the eager selector.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_dstep as ds
from flliper.srt.models.dflash import CandidateSelector
from flliper.srt.speculative import dflash_worker_v2 as dw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------------
# FORMHP-DSTEP
# ---------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def step(self, ms):
        self.t += ms / 1000.0


def _round(d, clk, spans, rest_ms):
    d.begin(rows=8)
    for name, ms in spans:
        clk.step(ms)
        d.mark(name)
    out = d.end()
    clk.step(rest_ms)
    return out


def test_dstep_marks_partition_the_round_and_line_is_due_every_n():
    clk = _Clock()
    lines = []
    d = ds.FormhpDStep(3, rank=0, clock=clk, emit=lines.append)
    spans = [("d_prep", 1.0), ("d_wait", 10.0), ("d_load", 0.5), ("d_replay", 0.2), ("v_load", 2.0),
             ("v_drain", 1.5), ("v_tick", 0.5), ("v_replay", 0.1), ("a_acc", 3.0), ("x_end", 0.4)]
    out = None
    for _ in range(4):  # the first round only opens the window (no wall yet)
        out = _round(d, clk, spans, rest_ms=2.0)
    assert out is not None and len(lines) == 1
    kv = ds.parse_dstep_line(lines[0])
    assert kv["n"] == "3" and kv["rows"] == "8"
    round_ms = sum(ms for _, ms in spans) + 2.0
    assert kv["wall_ms"] == f"{round_ms:.2f}/{round_ms:.2f}"
    assert kv["d_wait_ms"] == "10.00/10.00"
    assert kv["v_drain_ms"] == "1.50/1.50"
    assert kv["s_rest_ms"] == "2.00/2.00"
    assert kv["v_tail_ms"] == "0.00/0.00"  # a mark the rounds never reached reads 0
    assert set(f"{m}_ms" for m in ds.MARKS) <= set(kv)


def test_dstep_pause_restarts_the_window_and_unknown_marks_are_ignored():
    clk = _Clock()
    lines = []
    d = ds.FormhpDStep(2, clock=clk, emit=lines.append)
    _round(d, clk, [("d_prep", 1.0)], rest_ms=1.0)
    _round(d, clk, [("d_prep", 1.0)], rest_ms=5000.0)  # a prefill phase / no request
    _round(d, clk, [("d_prep", 1.0), ("no_such_mark", 7.0)], rest_ms=1.0)
    assert lines == []  # the pause dropped the window: one wall sample since
    _round(d, clk, [("d_prep", 1.0)], rest_ms=1.0)
    _round(d, clk, [("d_prep", 1.0)], rest_ms=1.0)
    assert len(lines) == 1
    # a mark outside an open round is dropped (prefill forwards run the graph runner too)
    d.mark("v_load")
    assert d._t is None


def test_dstep_module_hooks_are_inert_when_off(monkeypatch):
    ds.reset_for_tests()
    ds.mark("d_prep"); ds.begin(8); ds.end()  # noqa: E702 -- nothing armed: no error, nothing recorded
    assert ds.active() is None
    monkeypatch.setenv("FLLIPER_FORMHP_DSTEP_EVERY", "0")
    assert ds.install() is None and ds.active() is None
    monkeypatch.setenv("FLLIPER_FORMHP_DSTEP_EVERY", "16")
    d = ds.install(rank=0)
    assert d is not None and d.every == 16 and ds.active() is d
    ds.reset_for_tests()


def test_dstep_marks_sit_in_round_order_in_the_sources():
    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    order = ["_dstep.begin(", '"d_build"', '"d_fwd"', '"d_sel"', '"d_blk"', '"v_prep"', '"v_ple"', '"v_tail"',
             '"a_pred"', '"a_acc"', '"a_mamba"', '"a_pub"', '"x_kv"', '"x_end"', "_dstep.end()"]
    pos = [src.index(k) for k in order]
    assert pos == sorted(pos), list(zip(order, pos))
    # the length wait is bracketed on both host-length branches; formhp-hostrunde2-1027: an early-draft round waits at the
    # verify's belt and brackets that wait too (d_pw / d_wait, no d_prep: its draft prep ran before the wait)
    assert src.count('_dstep.mark("d_prep")') == 2 and src.count('_dstep.mark("d_wait")') == 3
    from flliper.srt import formhp_graph_window as gw
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as dcgr

    br = inspect.getsource(gw.FormhpGraphRuntime.before_replay) if hasattr(gw, "FormhpGraphRuntime") else inspect.getsource(gw)
    assert br.index('_dstep_mark("v_drain")') < br.index('_dstep_mark("v_tick")')
    ex = inspect.getsource(dcgr)
    assert ex.index('"d_load" if self.model_runner.is_draft_model_runner else "v_load"') < ex.index('_dstep.mark("v_pre")')
    assert ex.index('_dstep.mark("v_pre")') < ex.index('"d_replay" if self.model_runner.is_draft_model_runner else "v_replay"')


# ---------------------------------------------------------------------------------------------------------------------
# exact page-aligned compact draft lengths on the host
# ---------------------------------------------------------------------------------------------------------------------
def _worker(page_size=64, window=2048, plan_sync_free=True, compact=True):
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.page_size = page_size
    w.draft_window_size = window
    w._plan_sync_free = plan_sync_free
    w.use_compact_draft_cache = compact
    w.device = "cpu"
    return w


@pytest.mark.parametrize("page_size", [1, 16, 64])
def test_host_exact_equals_the_device_arithmetic(page_size):
    w = _worker(page_size=page_size)
    lens = torch.tensor(
        [1, 7, 63, 64, 65, 2047, 2048, 2049, 2111, 2112, 2113, 44427, 44682, 52409, 131071, 262144], dtype=torch.int32)
    dev = w._compute_compact_draft_seq_lens(lens)
    out = torch.empty_like(lens)
    dw.compact_draft_lens_exact_host(lens, 2048, page_size, out)
    assert torch.equal(out, dev.to(torch.int32))
    # the envelope (the old host value) is an upper bound and differs from the exact value under pages
    env = torch.empty_like(lens)
    w._compute_compact_draft_seq_lens_host(lens, out=env)
    assert bool((env >= out).all())
    if page_size > 1:
        assert not torch.equal(env, out)


def test_mirror_lens_exact_under_pages_by_default(monkeypatch):
    monkeypatch.delenv("FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED", raising=False)
    w = _worker(page_size=64)
    lens = torch.tensor([44427, 2050, 300], dtype=torch.int32)
    out = torch.empty_like(lens)
    assert w._compact_draft_lens_from_mirror(lens, out) is True
    assert torch.equal(out, w._compute_compact_draft_seq_lens(lens).to(torch.int32))


def test_mirror_lens_switch_off_is_the_old_envelope(monkeypatch):
    monkeypatch.setenv("FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED", "0")
    w = _worker(page_size=64)
    lens = torch.tensor([44427, 2050, 300], dtype=torch.int32)
    out = torch.empty_like(lens)
    assert w._compact_draft_lens_from_mirror(lens, out) is False
    env = torch.empty_like(lens)
    w._compute_compact_draft_seq_lens_host(lens, out=env)
    assert torch.equal(out, env)


def test_mirror_lens_page1_and_no_plan_switch_unchanged(monkeypatch):
    monkeypatch.delenv("FLLIPER_DFLASH_PLAN_SYNC_FREE_PAGED", raising=False)
    lens = torch.tensor([44427, 2050, 300], dtype=torch.int32)
    w1 = _worker(page_size=1)
    out = torch.empty_like(lens)
    assert w1._compact_draft_lens_from_mirror(lens, out) is True  # page 1: the old exact path
    assert out.tolist() == [2048, 2048, 300]
    w_off = _worker(page_size=64, plan_sync_free=False)
    assert w_off._compact_draft_lens_from_mirror(lens, out) is False  # PLAN_SYNC_FREE off: nothing new acts


def test_draft_prep_uses_the_mirror_helper_on_both_exact_branches():
    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    assert src.count("self._compact_draft_lens_from_mirror(") == 2
    # the reservation-bound branch (not exact) and the early-draft fill keep their old values
    assert "draft_input.nxt_kv_lens_cpu, out=seq_lens_cpu" in src


# ---------------------------------------------------------------------------------------------------------------------
# the DFlash2 selector folded into the draft graph on the Form B solo host
# ---------------------------------------------------------------------------------------------------------------------
def _fold_worker(*, host=True, vocab_local=True, selector=True):
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w._spec_solo_active = True
    w._spec_solo_is_host = host
    w._solo_vocab_local = vocab_local
    w.selector = object() if selector else None
    return w


def test_fold_ok_truth_table(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD", raising=False)
    assert _fold_worker()._solo_selector_fold_ok() is True
    assert _fold_worker(host=False)._solo_selector_fold_ok() is False  # a shadow never runs the draft
    assert _fold_worker(vocab_local=False)._solo_selector_fold_ok() is False  # shards: the shadows join the reduction
    assert _fold_worker(selector=False)._solo_selector_fold_ok() is False
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_SELECTOR_FOLD", "0")
    assert _fold_worker()._solo_selector_fold_ok() is False


def test_forward_takes_the_folded_branch_only_when_folded():
    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    assert "(not self._spec_solo_active or self._solo_selector_folded)" in src
    msrc = inspect.getsource(dw.DFlashWorkerV2._maybe_build_draft_sampler)
    assert "if self._spec_solo_active and not self._solo_selector_fold_ok():" in msrc
    assert "self._solo_selector_folded = True" in msrc
    fsrc = inspect.getsource(dw.DFlashWorkerV2._formhp_draft_eager_fallback)
    assert "self._solo_selector_folded = False" in fsrc


class _ToyDraft:
    """compute_candidates / build_lattice with the real shapes; deterministic, CPU."""

    def __init__(self, vocab=97, hidden=16, k=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(vocab, hidden, generator=g)
        self.k = k
        self.lm_head = object()
        sel = SimpleNamespace(top_k=k)
        sel.sample_path = CandidateSelector.sample_path.__get__(sel)
        sel.build_lattice = self._lattice
        self.candidate_selector = sel

    def compute_candidates(self, hidden):
        logits = hidden.float() @ self.w.t()
        vals, ids = torch.topk(logits, self.k, dim=-1)
        return ids.long(), vals

    def _lattice(self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        # [bs, n, k, k]: row 0's [0] is the initial distribution, rows 1.. the transitions
        return (unary_logits[:, :, None, :] + 0.1 * unary_logits[:, :, :, None]).contiguous()


def test_folded_sampler_greedy_equals_the_eager_selector():
    torch.manual_seed(1)
    bs, block, hidden = 3, 8, 16
    draft = _ToyDraft(hidden=hidden)
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.draft_model = draft
    w.selector = draft.candidate_selector
    w.block_size = block
    w._1485c_n = 99  # the eager path's first-calls trace is an instrument; skip it
    hs = torch.randn(bs * block, hidden)
    block_ids = torch.randint(0, 97, (bs, block))
    eager = w._propose_selector_block(
        draft_logits_output=SimpleNamespace(hidden_states=hs),
        bs=bs, lm_head=draft.lm_head, anchor_token_ids=block_ids[:, 0], sampling_info=None,
    )
    sampler = dw._SelectorDraftSampler(draft_model=draft, block_size=block, max_bs=6, device="cpu")
    sampler.stage_sampling_params(bs=bs, sampling_info=None)  # greedy: temperature 1, mask True
    sampler(hs, block_ids.reshape(-1))
    folded = sampler.out[: bs * (block - 1)].view(bs, block - 1)
    assert torch.equal(eager, folded)
