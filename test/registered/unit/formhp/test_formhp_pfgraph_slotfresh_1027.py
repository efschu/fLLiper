# SPDX-License-Identifier: Apache-2.0
"""formhp-pfgraphfix-1027: the Form B prefill-graph self-test starts from a FRESH request slot, and names a non-finite eager
reference as such.

formb94 (_5e3fb5873b_1027_092407, lines 1550-2430): every bucket "-> OFF (numerics: output 0: non-finite rows in the replay;
first_nonfinite=gdn@0:output)", the graph 2.26x faster than eager. The padding fix (formhp-pfgraphpad-1027) was in that boot. The
same log shows the EAGER self-test forward non-finite as well -- nan-guard "DISCRIMINATE layer 0: MoE INPUT already non-finite in
56 rows" (56 = the bucket-64 case's rows) -- and the capture warm-ups going non-finite from bucket 128 on (9 rows, then all 64).

Root: the GDN extend reads its slot as the initial state unconditionally (fla/chunk_delta_h.py: ``h0 = initial_state + index *
stride``, ``USE_INITIAL_STATE = initial_state is not None``); serving zeroes a newly admitted request's slot first
(``mamba_clear_indices`` -> ``MambaPool.clear_slots``). The self-test's ``_SlotState`` snapshot slot 0's LEFTOVER content (decode
capture dummies + every prefill capture / warm-up forward wrote it) and loaded that as the start state of both runs -> eager and
replay both non-finite, and ``compare_outputs`` checked the replay first, so it read as a replay defect.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import contextlib
import time
import types

import pytest
import torch

from flliper.srt import formhp_pfgraph as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN = 4


class _MambaPool:
    """Slot-indexed recurrent state with the real pool's host-copy and clear API (conv list, temporal)."""

    def __init__(self, slots=4, leftover=float("nan")):
        self.conv = [torch.zeros(slots, 3)]
        self.temporal = torch.zeros(slots, 2)
        self.temporal[0].fill_(leftover)  # what the capture forwards left in slot 0
        self.conv[0][0].fill_(leftover)
        self.cleared = []

    def get_cpu_copy(self, idx):
        return [c[idx].clone() for c in self.conv], self.temporal[idx].clone()

    def load_cpu_copy(self, copy, idx):
        conv, temporal = copy
        for c, v in zip(self.conv, conv):
            c[idx] = v
        self.temporal[idx] = temporal

    def clear_slots(self, idx):
        self.cleared.append(idx.tolist())
        for c in self.conv:
            c[idx] = 0
        self.temporal[idx] = 0


class _ReqPool:
    def __init__(self, mp):
        self.req_index_to_mamba_index_mapping = torch.zeros(4, dtype=torch.int64)
        self.mamba_pool = mp
        self.req_to_token = torch.zeros(4, 1024, dtype=torch.int32)

    def get_mamba_indices(self, idx):
        return idx

    def translate_mamba_indices(self, slot):
        return slot


class _Alloc:
    page_size = 1

    def __init__(self):
        self.sizes = []

    def alloc(self, n):
        self.sizes.append(int(n))
        return torch.arange(1, n + 1, dtype=torch.int64)

    def free(self, locs):
        pass


def _fb(n):
    return types.SimpleNamespace(seq_lens=torch.zeros(1, dtype=torch.int64), orig_seq_lens=None,
                                 extend_prefix_lens=torch.zeros(1, dtype=torch.int64), seq_lens_cpu=torch.zeros(1, dtype=torch.int64),
                                 seq_lens_sum=0,
                                 extend_prefix_lens_cpu=[0], n=n)


def _gdn_like(mp, h):
    """A GDN-shaped body: the slot is the initial state (read unconditionally), the final state is written back."""
    s0 = mp.temporal[0].sum() + mp.conv[0][0].sum()
    out = h + 0.1 * s0
    mp.temporal[0] = 0.5 * mp.temporal[0] + h.mean()
    return [out, 2.0 * out]


@pytest.fixture
def case_runner(monkeypatch):
    from flliper.srt.model_executor import forward_context as fctx
    from flliper.srt.model_executor.runner import prefill_cuda_graph_runner as pcr

    mp = _MambaPool()
    rp = _ReqPool(mp)

    def fake_init(self, model_runner):
        self.model_runner = model_runner
        self.layer_model = types.SimpleNamespace(last_hc_hidden_states=None, layers=[])
        self.backend = types.SimpleNamespace(replay=lambda key, fb, **kw: None, replay_session=contextlib.nullcontext)
        self.capture_num_tokens = list(model_runner.server_args.cuda_graph_config.prefill.bs)
        self.max_num_tokens = max(self.capture_num_tokens)
        self.capture_hidden_mode = "FULL"

    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "__init__", fake_init)
    monkeypatch.setattr(pcr.PrefillCudaGraphRunner, "capture_prepare",
                        lambda self, n: (_fb(n), types.SimpleNamespace(init_forward_metadata=lambda fb: None)), raising=False)
    monkeypatch.setattr(fctx, "get_req_to_token_pool", lambda: rp)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

    from flliper.srt.model_executor.cuda_graph_config import Backend, PhaseConfig

    cfg = types.SimpleNamespace(prefill=PhaseConfig(backend=Backend.DISABLED, bs=None))
    mr = types.SimpleNamespace(server_args=types.SimpleNamespace(cuda_graph_config=cfg), eager_runner="EAGER",
                               token_to_kv_pool_allocator=_Alloc(), model_config=types.SimpleNamespace(vocab_size=1000),
                               req_to_token_pool=rp)
    r = pf._make_runner_class()(mr, (64,))
    r.device = "cpu"
    seen = {"prefix_start": []}

    def fill(fb, ids, locs, start):
        fb.h = ids.float().view(-1, 1).expand(-1, HIDDEN) / 1000.0
        return torch.arange(start, start + int(ids.shape[0]))

    def eager(fb, positions):
        if fb.n == 128:  # the prefix run of the prefix case
            seen["prefix_start"].append(float(mp.temporal[0].abs().sum()))
        seen.setdefault("eager_m", []).append(fb.n)
        outs = _gdn_like(mp, fb.h)
        return [r.m_noise(o, fb.n) for o in outs] if r.m_noise is not None else outs

    r._pf_fill = fill
    r._pf_eager_body = eager
    r.replay_defect = None
    r.m_noise = None  # an eager body whose rounding depends on the row count M (the NVFP4 linears' tiling)

    def replay(fb, bucket, rows):
        outs = _gdn_like(mp, fb.h)
        if r.m_noise is not None:  # the captured segments ran at the bucket's M
            outs = [r.m_noise(o, bucket) for o in outs]
        if r.replay_defect is not None:
            outs[0] = r.replay_defect(outs[0])
        pad = torch.full((bucket - rows, HIDDEN), float("nan"))  # the bucket tail: never compared
        return [torch.cat([o, pad]) for o in outs]

    r._pf_replay_body = replay
    return r, mp, seen


def test_repro_formb94_the_selftest_starts_from_a_fresh_slot_not_the_capture_leftover(case_runner):
    r, mp, _ = case_runner
    rep = r._pf_selftest_case(64, 56, 0, None)
    # before the fix: OFF "numerics: output 0: non-finite rows in the replay" (both runs started from the NaN leftover)
    assert rep["on"], rep["why"]
    assert rep["why"] == "numbers match" and rep["rel_hidden"] == 0.0
    assert mp.cleared and all(c == [0] for c in mp.cleared)  # the pool's own clear, as serving does for a new request
    # the original content goes back (the decode capture's dummies read slot 0)
    assert torch.isnan(mp.temporal[0]).all() and torch.isnan(mp.conv[0][0]).all()


def test_the_prefix_case_builds_its_prefix_state_from_a_fresh_slot(case_runner):
    r, mp, seen = case_runner
    rep = r._pf_selftest_case(64, 56, 128, None)
    assert rep["on"], rep["why"]
    assert seen["prefix_start"] == [0.0]


def test_a_real_numeric_defect_in_the_live_rows_still_turns_the_bucket_off(case_runner):
    r, _, _ = case_runner
    r.replay_defect = lambda o: o + 1.0  # baked capture data: the live rows move
    rep = r._pf_selftest_case(64, 56, 0, None)
    assert not rep["on"] and "rel_l2" in rep["why"]
    r.replay_defect = lambda o: torch.where(torch.arange(o.shape[0]).view(-1, 1) == 3, float("inf"), o)
    rep = r._pf_selftest_case(64, 56, 0, None)
    assert not rep["on"] and "non-finite rows in the replay" in rep["why"]


def test_a_bucket_with_the_gain_passes_and_one_without_stays_off(case_runner, monkeypatch):
    r, mp, _ = case_runner
    slow = r._pf_eager_body

    def eager(fb, positions):
        time.sleep(0.004)
        return slow(fb, positions)

    r._pf_eager_body = eager
    rep = r._pf_selftest_case(64, 56, 0, 0.1)
    assert rep["on"] and rep["why"].startswith("gain"), rep
    fast = r._pf_replay_body

    def replay(fb, bucket, rows):
        time.sleep(0.012)
        return fast(fb, bucket, rows)

    r._pf_replay_body = replay
    rep = r._pf_selftest_case(64, 56, 0, 0.1)
    assert not rep["on"] and "no gain" in rep["why"]


def test_compare_outputs_names_a_non_finite_eager_reference_first():
    a = torch.randn(8, 4)
    bad = a.clone()
    bad[2, 1] = float("nan")
    ok, why, rel = pf.compare_outputs(bad, a.clone())
    assert not ok and "eager reference" in why and "replay" not in why and rel == float("inf")
    ok, why, _ = pf.compare_outputs(bad, bad.clone())  # formb94: both non-finite -- was reported as a replay defect
    assert not ok and "eager reference and in the replay" in why
    ok, why, _ = pf.compare_outputs(a, bad)
    assert not ok and why == "non-finite rows in the replay"
    assert pf.compare_outputs(a, a.clone())[0]


def test_slot_state_start_fresh_without_the_clear_api_zeroes_through_the_copy():
    class MP:
        def __init__(self):
            self.state = (torch.full((2,), float("nan")), [torch.full((3,), 7.0)])

        def get_cpu_copy(self, idx):
            return (self.state[0].clone(), [t.clone() for t in self.state[1]])

        def load_cpu_copy(self, copy, idx):
            self.state = (copy[0].clone(), [t.clone() for t in copy[1]])

    mp = MP()
    pool = types.SimpleNamespace(req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int64), mamba_pool=mp,
                                 get_mamba_indices=lambda i: i, translate_mamba_indices=lambda i: i)
    st = pf._SlotState(pool, 0, "cpu", None)
    st.start_fresh()
    assert float(mp.state[0].abs().sum()) == 0.0 and float(mp.state[1][0].abs().sum()) == 0.0
    mp.state[0].fill_(5.0)  # a run wrote the slot
    st.load()
    assert float(mp.state[0].abs().sum()) == 0.0
    st.restore_original()
    assert torch.isnan(mp.state[0]).all() and float(mp.state[1][0][0]) == 7.0


def test_every_capture_shape_starts_from_a_cleared_slot_0(case_runner):
    r, mp, _ = case_runner
    mp.temporal[0].fill_(float("nan"))
    fb, _ = r.capture_prepare(128)
    assert fb.n == 128 and float(mp.temporal[0].abs().sum()) == 0.0
    assert pf._clear_request_slot(types.SimpleNamespace(), 0) is False  # no pool: nothing to clear, never raises


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-pfgraphm-1027: formb96 (_145f353f3d_1027_095349) bucket 192 OFF at rel_l2 0.0524 > 0.05; buckets 96-512 all 0.038-0.052,
# bucket 64 exactly 0. The replay's dense GEMMs run at the bucket's M, the eager reference at the live M; the NVFP4 (Marlin) tiling
# depends on M. The gate compares against the eager body at the SAME M; the live-M distance is reported (m_floor / vs_rows).
# ---------------------------------------------------------------------------------------------------------------------------------
def _m_noise(o, m):
    """A deterministic M-dependent rounding pattern: 6 % relative for M > 64, none at or below (one tiling)."""
    if m <= 64:
        return o
    w = torch.sin(torch.arange(o.numel(), dtype=o.dtype) * (0.37 + 0.011 * m)).view_as(o)
    return o + 0.06 * o.abs().mean(-1, keepdim=True) * w  # per row: rows [0, rows) see the same pattern at the same M


def test_repro_formb96_bucket_192_m_dependent_rounding_is_not_a_graph_defect(case_runner):
    r, _, seen = case_runner
    r.m_noise = _m_noise
    rep = r._pf_selftest_case(192, 168, 0, None)
    # before: OFF "numerics: output 0: rel_l2 0.0... > 0.05" (replay at M=192 against eager at M=168)
    assert rep["on"], rep["why"]
    assert rep["rel_hidden"] == 0.0
    assert rep["m_floor"] > 0.05 and rep["vs_rows"] > 0.05  # the M floor stays visible on the line
    assert 192 in seen["eager_m"] and 168 in seen["eager_m"]  # reference at the bucket's M, timing at the live M


def test_baked_capture_data_or_a_live_row_defect_still_turns_the_bucket_off_against_the_same_m_reference(case_runner):
    r, _, _ = case_runner
    r.m_noise = _m_noise
    r.replay_defect = lambda o: o.flip(0)  # another token's row in every slot: an unrelated vector
    rep = r._pf_selftest_case(192, 168, 0, None)
    assert not rep["on"] and "rel_l2" in rep["why"] and rep["rel_hidden"] > 0.5
    r.replay_defect = lambda o: o + 0.2 * o.abs().mean(-1, keepdim=True)
    rep = r._pf_selftest_case(192, 168, 0, None)
    assert not rep["on"] and "rel_l2" in rep["why"]


def test_the_reference_run_has_its_own_kv_pages_and_the_slot_row_is_given_back(case_runner):
    r, _, _ = case_runner
    alloc = r.model_runner.token_to_kv_pool_allocator
    rp = r.model_runner.req_to_token_pool
    rp.req_to_token[0, :400] = 7
    r._pf_selftest_case(192, 168, 128, None)
    assert alloc.sizes[-1] == 128 + 192
    assert bool((rp.req_to_token[0, :400] == 7).all())


def test_the_selftest_line_names_the_m_floor_and_the_live_m_distance(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger=pf.logger.name):
        pf._log_selftest({"bucket": 192, "prefix": 0, "rows": 168, "rel_hidden": 0.0004, "rel_hc": 0.0002, "eager_ms": 168.2,
                          "graph_ms": 110.7, "m_floor": 0.0524, "vs_rows": 0.0526, "on": True, "why": "gain +34%"})
    assert ("FORMHP-PFGRAPH selftest bucket=192 prefix=0 rows=168 rel_hidden=0.0004 rel_hc=0.0002 eager_ms=168.2 graph_ms=110.7 "
            "m_floor=0.0524 vs_rows=0.0526 -> ON (gain +34%)") in caplog.text
