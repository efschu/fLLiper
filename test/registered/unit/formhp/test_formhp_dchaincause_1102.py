# SPDX-License-Identifier: Apache-2.0
"""formhp-dchain-cause-1102: WHY the DRAFT-CHAIN boot self-test failed with "candidate lattice differs in rows [1]" (formb230z3,
earlier 230x/230w/230v/230u: rows [1] / [2] / [3], never a row 0, never in a round whose rows were all warm, always on rows whose draft
window holds zero-KV holes), and the two fixes that follow from the cause -- no tolerance, no retry, no excluded rows.

Cause (code + log, see the report): the hole slot (draft slot 0) is both the READ source of every unmapped window row and the WRITE sink of
every padded draft row (``out_cache_loc`` of a padded graph replay is zeroed, runner_utils/buffers.py:230), so it is not "zero K/V": its
bytes are whatever the last padded draft forward wrote, and a window with hole rows attends over them. The chained draft (end of round N)
and the old-path draft (start of round N+1) read it at different times, so a row with holes can differ while a hole-free row cannot.
The same draft state also moves when a side read's FINISH (prompt draft-KV write + mapper translate) runs between the two rounds: that
forward was not counted by gate 3.

  * gate 3 counts a side read's finish (``forward_extend_finish``); a chained block is then dropped, not self-tested (Notaus
    FLLIPER_FORMHP_CHAIN_FINISH_GATE=0 = the old count);
  * the failure line names the differing INPUT: window slots, window K bytes, hole-slot K/V bytes, hole/reclaim counters, graph or eager,
    sampling mode, forwards in between -- plus the lattice difference (which positions, order only or different members)
    (FLLIPER_FORMHP_DRAFT_CHAIN_DIAG=0 = the short line only).
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_devdraft_b3_1028 as b3
from flliper.srt.speculative import dflash_draft_chain as dc
from flliper.srt.speculative import dflash_worker_v2 as dw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (dc.FINISH_GATE_ENV, dc.DIAG_ENV, dc.ENV):
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------------------------------------------------------------
# a stub draft pool: draft req_to_token rows in draft-slot space, a K / V buffer whose slot 0 is the hole slot
# ---------------------------------------------------------------------------------------------------------------------------------
class _Pool:
    start_layer = 0

    def __init__(self, slots=64, dim=4):
        self.k = torch.zeros(slots, dim, dtype=torch.bfloat16)
        self.v = torch.zeros(slots, dim, dtype=torch.bfloat16)
        for s in range(1, slots):
            self.k[s] = float(s)
            self.v[s] = float(-s)

    def get_key_buffer(self, layer):
        return self.k

    def get_value_buffer(self, layer):
        return self.v


class _HoleDraft(b3._Draft):
    """The b3 stub draft, plus what the real draft does with its window: every row attends over the K bytes of its window slots, so its
    candidate lattice depends on them -- a row with unmapped (slot 0) entries on the hole slot's bytes, a hole-free row only on its own."""

    def __init__(self, w):
        super().__init__(w)

    def __call__(self, batch, draft_input, ready, bs, block_ids, prefix_lens, positions, vloc, vloc_2d, draft_tokens, nsamp,
                 chain=False):
        out = super().__call__(batch, draft_input, ready, bs, block_ids, prefix_lens, positions, vloc, vloc_2d, draft_tokens, nsamp,
                               chain)
        d2t = self.w.draft_model_runner.req_to_token_pool.req_to_token
        kbuf = self.w.draft_model_runner.token_to_kv_pool.k
        for i, rid in enumerate(batch.req_pool_indices.tolist()):
            # attention over the window: the lattice is a function of every window row's K bytes (a hole row reads slot 0's)
            self.w._draft_sampler.candidate_out[i] += int(kbuf[d2t[rid, : b3.W].to(torch.int64)].float().sum().item())
        return out


def _stub_worker(monkeypatch, hole_rows=(1,)):
    w = b3._worker(monkeypatch)
    d2t = torch.arange(1, b3.WIDTH + 1, dtype=torch.int32).repeat(b3.POOL, 1)
    for i, req in enumerate((2, 4)):
        if i in hole_rows:
            d2t[req, 3:9] = 0  # six unmapped window entries: zero-KV holes (a radix prefix whose draft KV was reclaimed / never written)
    w.draft_model_runner = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=d2t), token_to_kv_pool=_Pool())
    w.draft_model_runner.token_to_kv_pool.k[0] = 0.0
    w._solo_pool_mapper = types.SimpleNamespace(holes_read_total=0, reclaim_events=0)
    w.prefill_after_target = lambda batch, out: None
    return w


def _launch(w, draft, reqs):
    w._fwd_seq += 1
    rnd = b3._Round(reqs, [40, 50], [64, 74], b3._di())
    nd = b3._end_of_round(w, draft, rnd, bonus=[11, 12], new_seq=[43, 58])
    return nd


def _consume(w, draft, reqs, nd):
    w._fwd_seq += 1
    return w._draft_chain_consume(draft, b3._prep_round(w, b3._Round(reqs, [43, 58], [64, 74], nd), [11, 12], [43, 58]))


# ---------------------------------------------------------------------------------------------------------------------------------
# the failure: a row with holes sees a moved hole slot, a hole-free row does not -- and the line says so
# ---------------------------------------------------------------------------------------------------------------------------------
def test_hole_slot_moved_between_the_two_drafts_is_named(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # formhp-cxxnopy-1105: the failure verdict + diagnosis of the old path
    w = _stub_worker(monkeypatch)
    w._draft_chain.tries = 0  # formhp-dchain-remap-1103: no retry budget -- the first failure's verdict and line (a hole-row failure retries)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _launch(w, draft, reqs)
    assert w._draft_chain.pending.probe is not None
    # what a padded draft replay does between the chained draft and the old draft: its padding rows write K/V into the hole slot
    w.draft_model_runner.token_to_kv_pool.k[0] = 3.0
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    assert w._draft_chain.mode == "off"
    assert "candidate lattice differs in rows [1]" in caplog.text  # the logged symptom, reproduced: row 1 (holes), never row 0
    line = [r.getMessage() for r in caplog.records if dc.DIAG_TAG in r.getMessage()]
    assert len(line) == 1
    line = line[0]
    moved = int(w.draft_model_runner.token_to_kv_pool.k[:1].reshape(1, -1).contiguous().view(torch.uint8).sum())
    assert moved > 0 and f"hole slot K byte-sum 0 -> {moved} -> {moved} (MOVED)" in line
    assert "window slots moved in rows none (identical)" in line and "hole entries per row [0, 6]" in line
    # row 1's window reads the hole slot six times, so its window K bytes moved with it; row 0 (no hole) did not
    assert "window K bytes changed in rows [1]" in line
    assert "advanced by 1 between" in line
    assert "row 1:" in line and "row 0:" not in line and "different candidate members" in line


def test_nothing_moved_passes_and_logs_no_diag(monkeypatch, caplog):
    w = _stub_worker(monkeypatch)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _launch(w, draft, reqs)
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    assert w._draft_chain.mode == "armed" and "self-test PASSED" in caplog.text and dc.DIAG_TAG not in caplog.text


def test_window_slot_and_window_k_moves_are_named(monkeypatch, caplog):
    w = _stub_worker(monkeypatch)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _launch(w, draft, reqs)
    # a reclaim between the two drafts: row 0's window lost a slot to the hole and row 1's window K bytes moved
    w.draft_model_runner.req_to_token_pool.req_to_token[2, 5] = 0
    w.draft_model_runner.token_to_kv_pool.k[int(w.draft_model_runner.req_to_token_pool.req_to_token[4, 12])] = 99.0
    w._solo_pool_mapper.reclaim_events = 1
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    line = [r.getMessage() for r in caplog.records if dc.DIAG_TAG in r.getMessage()]
    assert line and "window slots moved in rows [0]" in line[0] and "window K bytes changed in rows [0, 1]" in line[0]
    assert "mapper reclaim events 0 -> 1" in line[0]


def test_diag_switch_off_is_the_short_line_only(monkeypatch, caplog):
    monkeypatch.setenv(dc.DIAG_ENV, "0")
    w = _stub_worker(monkeypatch)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _launch(w, draft, reqs)
    assert w._draft_chain.pending.probe is None
    w.draft_model_runner.token_to_kv_pool.k[0] = 3.0
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    assert "self-test FAILED: candidate lattice differs in rows [1]" in caplog.text and dc.DIAG_TAG not in caplog.text


def test_probe_reads_no_host_value_at_launch(monkeypatch):
    """The probe is queued stream work (device clones / sums): the launch path adds no host read; the self-test mode only."""
    w = _stub_worker(monkeypatch)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    _launch(w, draft, reqs)
    p = w._draft_chain.pending.probe
    assert isinstance(p["window_slots"], torch.Tensor) and isinstance(p["hole_k_sum"], torch.Tensor)
    w2 = _stub_worker(monkeypatch)
    w2._draft_chain.mode = "armed"
    _launch(w2, _HoleDraft(w2), reqs)
    assert w2._draft_chain.pending.probe is None  # armed: no probe, no per-round cost


# ---------------------------------------------------------------------------------------------------------------------------------
# gate 3: a side read's finish is a forward of this worker
# ---------------------------------------------------------------------------------------------------------------------------------
def test_finish_counts_as_a_forward_gate3(monkeypatch):
    stub = object.__new__(dw.DFlashWorkerV2)
    stub._solo_pool_mapper, stub._fwd_seq, stub.prefill_after_target = None, 7, lambda b, o: "nd"
    out = types.SimpleNamespace()
    dw.DFlashWorkerV2.forward_extend_finish(stub, types.SimpleNamespace(seq_lens=torch.tensor([1])), out)
    assert stub._fwd_seq == 8 and out.next_draft_input == "nd"
    monkeypatch.setenv(dc.FINISH_GATE_ENV, "0")
    dw.DFlashWorkerV2.forward_extend_finish(stub, types.SimpleNamespace(seq_lens=torch.tensor([1])), out)
    assert stub._fwd_seq == 8  # Notaus: the old count


def test_the_forward_counter_is_exact_under_threads():
    """Note: ``_fwd_seq += 1`` was a non-atomic read-modify-write. ``finish`` runs on the scheduler thread (the side lane posts it as a
    mailbox job), but the count is locked anyway -- 8 threads x 2000 bumps lose none."""
    import threading

    w = object.__new__(dw.DFlashWorkerV2)
    w._fwd_seq = 0

    def run():
        for _ in range(2000):
            w._bump_fwd_seq()

    ths = [threading.Thread(target=run) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert w._fwd_seq == 16000


def test_every_bump_site_goes_through_the_locked_bump():
    import inspect

    for fn in (dw.DFlashWorkerV2.forward_batch_generation, dw.DFlashWorkerV2.forward_extend_prepare, dw.DFlashWorkerV2.forward_extend_finish):
        src = inspect.getsource(fn)
        assert "_bump_fwd_seq()" in src and "self._fwd_seq =" not in src


def _finish_between(w, draft, reqs):
    nd = _launch(w, draft, reqs)
    # the side read's finish runs between the two decode rounds: it writes the prompt's draft KV (the hole slot too: padded rows)
    dw.DFlashWorkerV2.forward_extend_finish(w, types.SimpleNamespace(seq_lens=torch.tensor([1])), types.SimpleNamespace())
    w.draft_model_runner.token_to_kv_pool.k[0] = 3.0
    return nd


def test_a_side_finish_between_the_rounds_drops_the_block_instead_of_failing_the_test(monkeypatch, caplog):
    w = _stub_worker(monkeypatch)
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _finish_between(w, draft, reqs)
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    st = w._draft_chain
    assert st.drop["fwd"] == 1 and st.mode == "selftest" and "FAILED" not in caplog.text  # waits for a clean pair, stays armed-able
    assert draft.calls == [True, False]  # the old path drafted; nothing stale was consumed
    # the next pair, with nothing in between, passes by itself
    draft.calls.clear()
    nd2 = _launch(w, draft, reqs)
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd2)
    assert st.mode == "armed" and "self-test PASSED" in caplog.text


def test_finish_gate_off_reproduces_the_old_failure(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_CHAIN_COLD_ARM", "0")  # formhp-cxxnopy-1105: the failure verdict + diagnosis of the old path
    monkeypatch.setenv(dc.FINISH_GATE_ENV, "0")
    w = _stub_worker(monkeypatch)
    w._draft_chain.tries = 0  # formhp-dchain-remap-1103: see above
    draft = _HoleDraft(w)
    reqs = [b3._Req(2), b3._Req(4)]
    nd = _finish_between(w, draft, reqs)
    with caplog.at_level(logging.INFO):
        _consume(w, draft, reqs, nd)
    assert w._draft_chain.mode == "off" and "self-test FAILED: candidate lattice differs in rows [1]" in caplog.text
    assert "advanced by 1 between the chained draft and the old draft" in caplog.text  # the finish was invisible to gate 3


# ---------------------------------------------------------------------------------------------------------------------------------
# the pure diagnosis helpers
# ---------------------------------------------------------------------------------------------------------------------------------
def test_describe_lattice_order_only_vs_members():
    a = torch.arange(2 * 3 * 4).view(2, 3, 4)
    b = a.clone()
    b[1, 2] = torch.tensor([7, 6, 5, 4]) + 100 * 0 + 14  # same members as row 1 pos 2 {20..23}? no: different
    s = dc.describe_lattice(a, b, [1])
    assert "row 1: 4/12 entries differ, positions [2]" in s and "different candidate members" in s
    c = a.clone()
    c[0, 1] = a[0, 1].flip(0)  # same set, other order
    s = dc.describe_lattice(a, c, [0])
    assert "same candidate sets (order only)" in s and "positions [1]" in s


def test_describe_probe_without_probe_is_named():
    assert "no probe" in dc.describe_probe(None, None)
