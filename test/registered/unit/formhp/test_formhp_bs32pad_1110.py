# SPDX-License-Identifier: Apache-2.0
"""formhp-bs32pad-1110 (package (c), stage 1) + formhp-roundpad2-1110: the round on the rung size (see formhp_roundpad). CPU only.

Pinned: bs 13..16 share the key of rung 16 (no live learning for in-between sizes); bs <= 8 / bs on a rung / bs above the top rung are unchanged; padding builds NEW tensors and never
writes the scheduler's batch; the live mask marks exactly the real rows; unpad(pad(x)) == x; the inventory names every per-row field and the stage-2 proofs.
"""

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_rows as fr  # noqa: E402
from flliper.srt.speculative import formhp_roundpad as rp  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

LADDER = fr.seat_ladder(32)      # 1..8, 10, 12, 16, 20, 24, 28, 32


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv(rp.ENV, raising=False)


def test_bs13_uses_the_key_of_rung_16_no_live_learning():
    assert [rp.key_bs(b, LADDER) for b in (13, 14, 15, 16)] == [16, 16, 16, 16]          # ONE key for the four sizes
    assert [rp.key_bs(b, LADDER) for b in (9, 10)] == [10, 10] and [rp.key_bs(b, LADDER) for b in (11, 12)] == [12, 12]
    keys = {rp.key_bs(b, LADDER) for b in range(1, 33)}
    assert keys == set(LADDER) and len(keys) == 15            # 15 key families at 32 seats, not 32 (Prep <= number of rungs)


def test_sizes_on_a_rung_below_nine_or_above_the_top_are_unchanged():
    assert [rp.key_bs(b, LADDER) for b in range(1, 9)] == list(range(1, 9))
    assert rp.key_bs(32, LADDER) == 32 and rp.key_bs(33, LADDER) == 33 and rp.rung_for(33, LADDER) is None
    assert rp.plan_for(16, LADDER) is None and rp.plan_for(8, LADDER) is None and rp.plan_for(40, LADDER) is None


def test_the_switch_off_keeps_the_real_bs(monkeypatch):
    monkeypatch.setenv(rp.ENV, "0")
    assert rp.enabled() is False and rp.key_bs(13, LADDER) == 13 and rp.plan_for(13, LADDER) is None
    assert rp.key_bs(13, LADDER, padded=True) == 16


def test_the_plan_and_the_live_mask():
    p = rp.plan_for(13, LADDER)
    assert (p.real, p.rung, p.pad, p.active()) == (13, 16, 3, True)
    m = p.mask()
    assert m.dtype == torch.int8 and m.shape == (16,) and m[:13].tolist() == [1] * 13 and m[13:].tolist() == [0, 0, 0]


def test_pad_builds_new_tensors_and_unpad_gets_the_real_rows_back():
    p = rp.plan_for(13, LADDER)
    seq = torch.arange(100, 113, dtype=torch.int32)
    pad = rp.pad_rows(seq, p, 1)
    assert pad.shape == (16,) and pad[:13].tolist() == seq.tolist() and pad[13:].tolist() == [1, 1, 1]
    assert seq.shape == (13,)                                       # the input is not written
    assert torch.equal(rp.unpad_rows(pad, p), seq)
    two = torch.arange(26, dtype=torch.int64).view(13, 2)
    assert rp.pad_rows(two, p, -1).shape == (16, 2) and rp.pad_rows(two, p, -1)[13:].eq(-1).all()
    assert rp.pad_rows(None, p, 0) is None and rp.unpad_rows(None, p) is None
    with pytest.raises(ValueError):
        rp.pad_rows(torch.zeros(12), p, 0)
    with pytest.raises(ValueError):
        rp.unpad_rows(torch.zeros(15), p)


def _batch(n=13):
    return types.SimpleNamespace(req_pool_indices=torch.arange(1, n + 1, dtype=torch.int64), seq_lens=torch.full((n,), 500, dtype=torch.int64),
                                 seq_lens_cpu=torch.full((n,), 500, dtype=torch.int64), mamba_track_indices=None, reqs=list(range(n)), batch_size=n)


def test_pad_fields_copies_and_never_mutates_the_schedulers_batch():
    b = _batch()
    p = rp.plan_for(13, LADDER)
    spec = {k: v[0] for k, v in rp.ROUND_INVENTORY["batch"].items() if k in ("req_pool_indices", "seq_lens", "seq_lens_cpu", "mamba_track_indices")}
    q = rp.pad_fields(b, p, spec)
    assert q is not b and q.req_pool_indices.shape == (16,) and q.req_pool_indices[13:].tolist() == [0, 0, 0] and q.seq_lens[13:].tolist() == [1, 1, 1]
    assert q.mamba_track_indices is None                                       # a missing field stays missing
    assert b.req_pool_indices.shape == (13,) and b.seq_lens.shape == (13,)    # the original is untouched
    assert q.reqs is b.reqs                                                   # the host request list stays the real one


def test_unpad_fields_cuts_tensors_and_host_lists():
    p = rp.plan_for(13, LADDER)
    res = types.SimpleNamespace(accept_lens=torch.arange(16), next_token_ids=torch.arange(16 * 8), num_correct_drafts_per_req_cpu=list(range(16)))
    rp.unpad_fields(res, p, ("accept_lens", "num_correct_drafts_per_req_cpu"))
    assert res.accept_lens.tolist() == list(range(13)) and res.num_correct_drafts_per_req_cpu == list(range(13))
    bad = types.SimpleNamespace(num_correct_drafts_per_req_cpu=list(range(15)))
    with pytest.raises(ValueError):
        rp.unpad_fields(bad, p, ("num_correct_drafts_per_req_cpu",))


def test_the_inventory_names_every_per_row_field_and_the_stage2_proofs():
    for part, names in (("batch", {"req_pool_indices", "seq_lens", "seq_lens_cpu", "mamba_track_indices", "sampling_info"}),
                        ("draft_input", {"bonus_tokens", "nxt_kv_lens_cpu", "new_seq_lens"}),
                        ("result", {"accept_lens", "next_token_ids", "num_correct_drafts_per_req_cpu"})):
        assert names <= set(rp.ROUND_INVENTORY[part]), part
        for fill, why, proof in rp.ROUND_INVENTORY[part].values():
            assert why and proof
    assert len(rp.STAGE2_PROOFS) == 6 and "padded-rows-write-only-the-pad-slot" in rp.STAGE2_PROOFS


# ================================================================================================================================== STAGE 2: the wrapper
class _FM:
    def __init__(self, mode="decode"):
        self.mode = mode

    def is_idle(self):
        return self.mode == "idle"

    def is_extend(self):
        return self.mode == "extend"


def _real_batch(n=13, **over):
    di = types.SimpleNamespace(bonus_tokens=torch.arange(1, n + 1, dtype=torch.int64), new_seq_lens=torch.full((n,), 500, dtype=torch.int64),
                               nxt_kv_lens_cpu=torch.full((n,), 500, dtype=torch.int64), nxt_kv_lens_sum=500 * n)
    si = types.SimpleNamespace(temperatures=torch.ones(n, 1), top_ps=torch.ones(n, 1), top_ks=torch.ones(n, dtype=torch.int32), min_ps=torch.zeros(n, 1),
                               sampling_seed=None, is_all_greedy=True, grammars=None, vocab_mask=None, logit_bias=None, penalizer_orchestrator=None,
                               custom_logit_processor=None, custom_params=None, has_custom_logit_processor=False)
    b = types.SimpleNamespace(forward_mode=_FM(), is_extend_in_batch=False, req_pool_indices=torch.arange(1, n + 1, dtype=torch.int64),
                              seq_lens=torch.full((n,), 500, dtype=torch.int64), seq_lens_cpu=torch.full((n,), 500, dtype=torch.int64), seq_lens_sum=500 * n,
                              spec_info=di, sampling_info=si, reqs=list(range(n)), mamba_track_indices=None, out_cache_loc=None, input_ids=None, capture_hidden_mode=None)
    for k, v in over.items():
        setattr(b, k, v)
    return b


class _Pool:
    def __init__(self, row0_mapped=False, mamba_slot0=0, slot0_used=False):
        self.req_to_token = torch.zeros(5, 64, dtype=torch.int32)
        if row0_mapped:
            self.req_to_token[0, 3] = 7
        self.mamba_pool = object()
        self.req_index_to_mamba_index_mapping = torch.zeros(40, dtype=torch.int32)
        self.req_index_to_mamba_index_mapping[0] = mamba_slot0
        self.mamba_allocator = types.SimpleNamespace(slot_used=torch.tensor([slot0_used, False, False]), free_slots=torch.arange(1, 3))


class _Worker:
    """A worker double: ``forward_batch_generation`` records what the padded round saw and returns rung-sized results; the wrapper re-enters it with the busy flag."""

    def __init__(self, pool=None, accept=None):
        self.block_size = 8
        self.model_runner = types.SimpleNamespace(req_to_token_pool=pool if pool is not None else _Pool())
        self.seen, self.published, self.accept = [], [], accept
        self.calls = 0

    def forward_batch_generation(self, batch, on_publish=None, seq_lens_cpu_ready=None):
        self.calls += 1
        r = rp.run_padded(self, batch, on_publish, seq_lens_cpu_ready, LADDER)
        if r is not rp.NOT_PADDED:
            return r
        if seq_lens_cpu_ready is not None:
            seq_lens_cpu_ready()
        n = len(batch.seq_lens)
        self.seen.append(batch)
        batch.out_cache_loc = torch.zeros(n * 8, dtype=torch.int64)
        batch.forward_mode = "verify"
        if on_publish is not None:
            on_publish(torch.arange(n))
        acc = self.accept if self.accept is not None else torch.full((n,), 3, dtype=torch.int32)
        nd = types.SimpleNamespace(bonus_tokens=torch.arange(n), new_seq_lens=torch.arange(n) + 500, nxt_kv_lens_cpu=torch.full((n,), 501), nxt_kv_lens_sum=501 * n)
        lo = types.SimpleNamespace(next_token_logits=torch.zeros(n * 8, 4), hidden_states=torch.zeros(n * 8, 3))
        return types.SimpleNamespace(logits_output=lo, next_token_ids=torch.arange(n * 8), accept_lens=acc, next_draft_input=nd, new_seq_lens=torch.arange(n) + 500)


def test_the_wrapper_runs_the_round_on_the_rung_and_gives_back_the_real_rows(caplog):
    import logging

    w = _Worker()
    b = _real_batch(13)
    pub = []
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        res = w.forward_batch_generation(b, on_publish=lambda t: pub.append(t.shape[0]))
    seen = w.seen[0]
    assert len(seen.seq_lens) == 16 and seen.req_pool_indices[13:].tolist() == [0, 0, 0] and seen.seq_lens[13:].tolist() == [1, 1, 1] and seen.batch_size() == 16
    assert seen.spec_info.bonus_tokens[13:].tolist() == [0, 0, 0] and seen.sampling_info.temperatures.shape == (16, 1) and seen.seq_lens_sum == 500 * 13 + 3
    assert len(b.seq_lens) == 13 and b.req_pool_indices.shape == (13,) and b.spec_info.bonus_tokens.shape == (13,)         # the scheduler's batch keeps its rows
    assert res.accept_lens.shape == (13,) and res.new_seq_lens.shape == (13,) and res.next_token_ids.shape == (13 * 8,)
    assert res.logits_output.next_token_logits.shape == (13 * 8, 4) and res.next_draft_input.bonus_tokens.shape == (13,)
    assert res.next_draft_input.nxt_kv_lens_cpu.shape == (13,) and res.next_draft_input.nxt_kv_lens_sum == 501 * 13
    assert pub == [13]                                                                    # on_publish gets the real rows
    assert b.out_cache_loc.shape == (13 * 8,) and b.forward_mode == "verify"             # what prepare_for_verify wrote goes back, cut
    msgs = " | ".join(caplog.messages)
    assert "FORMHP-ROUNDPAD ON rung=16 real_bs=13 alloc_per_round=0" in msgs and "padded rows wrote only pad slot=ok rung=16 real=13" in msgs


def test_the_first_run_of_a_rung_is_checked_once_the_on_line_once(caplog):
    import logging

    w = _Worker()
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        for n in (13, 14, 13, 15):
            w.forward_batch_generation(_real_batch(n))
    assert sum("ROUNDPAD ON rung=16" in m for m in caplog.messages) == 1 and sum("padded rows wrote only pad slot" in m for m in caplog.messages) == 1
    assert w.__dict__["_roundpad_checked"] == {16} and w.__dict__["_roundpad_rounds"] == 4
    assert all(len(s.seq_lens) == 16 for s in w.seen)                                    # 13, 14, 15 all ran on rung 16: ONE key family


def test_bs_on_a_rung_or_up_to_eight_or_above_the_top_run_unpadded():
    for n in (8, 5, 16, 32, 33):
        w = _Worker()
        w.forward_batch_generation(_real_batch(n))
        assert len(w.seen[0].seq_lens) == n and "_roundpad_rounds" not in w.__dict__


def test_prerequisites_that_do_not_hold_fall_back_named(caplog):
    import logging

    for pool, why in ((_Pool(row0_mapped=True), "pad-row-0-is-mapped"), (_Pool(mamba_slot0=5), "pad-row-mamba-slot-is-5-not-0"), (_Pool(slot0_used=True), "mamba-slot-0-is-allocated")):
        w = _Worker(pool=pool)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=rp.logger.name):
            w.forward_batch_generation(_real_batch(13))
        assert len(w.seen[0].seq_lens) == 13                                              # the round ran on the REAL bs (package (a))
        assert any("FORMHP-ROUNDPAD FALLBACK why=" + why in m for m in caplog.messages), (why, caplog.messages)
        w.forward_batch_generation(_real_batch(14))
        assert len(w.seen[1].seq_lens) == 14                                              # and stays there for the process


def test_the_self_check_names_the_fallback_and_fails_the_round_loudly(caplog):
    import logging

    w = _Worker(accept=torch.full((16,), 99, dtype=torch.int32))                          # real rows accept 99 of a block of 8: impossible
    with caplog.at_level(logging.WARNING, logger=rp.logger.name):
        with pytest.raises(RuntimeError, match="self-check FAILED"):
            w.forward_batch_generation(_real_batch(13))
    assert any("FORMHP-ROUNDPAD FALLBACK why=real-accept-lens-out-of-range" in m for m in caplog.messages)
    w.forward_batch_generation(_real_batch(13))
    assert len(w.seen[-1].seq_lens) == 13                                                 # afterwards: the real bs, no silent wrong result


def test_a_batch_the_padding_does_not_rebuild_keeps_its_real_bs_named(caplog):
    import logging

    cases = [(dict(multimodal_inputs=[None] * 12 + [object()]), "multimodal-inputs"), (dict(return_logprob=True), "return_logprob"),
             (dict(lora_ids=list(range(13))), "unpadded-row-field:lora_ids"), (dict(top_logprobs_nums=torch.zeros(13, dtype=torch.int64)), "unpadded-row-field:top_logprobs_nums")]
    for over, why in cases:
        w = _Worker()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=rp.logger.name):
            w.forward_batch_generation(_real_batch(13, **over))
        assert len(w.seen[0].seq_lens) == 13 and any("NOT PADDED why=" + why in m for m in caplog.messages), (why, caplog.messages)
    b = _real_batch(13)
    b.sampling_info.vocab_mask = torch.zeros(13, 4)
    w = _Worker()
    w.forward_batch_generation(b)
    assert len(w.seen[0].seq_lens) == 13


def test_the_deferred_host_read_is_padded_after_the_scheduler_made_it(caplog):
    w = _Worker()
    b = _real_batch(13, seq_lens_cpu=None, seq_lens_sum=None)
    b.spec_info.nxt_kv_lens_cpu = None

    def ready():
        b.seq_lens_cpu = torch.full((13,), 500, dtype=torch.int64)
        b.seq_lens_sum = 6500

    w.forward_batch_generation(b, seq_lens_cpu_ready=ready)
    s = w.seen[0]
    assert s.seq_lens_cpu.shape == (16,) and s.seq_lens_cpu[13:].tolist() == [1, 1, 1] and s.seq_lens_sum == 6503


def test_the_switch_off_and_idle_and_extend_are_untouched(monkeypatch):
    monkeypatch.setenv(rp.ENV, "0")
    w = _Worker()
    w.forward_batch_generation(_real_batch(13))
    assert len(w.seen[0].seq_lens) == 13
    monkeypatch.delenv(rp.ENV)
    for mode in ("idle", "extend"):
        w2 = _Worker()
        w2.forward_batch_generation(_real_batch(13, forward_mode=_FM(mode)))
        assert len(w2.seen[0].seq_lens) == 13


def test_the_worker_calls_the_wrapper_first_and_the_key_follows_the_padded_batch():
    import inspect

    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation) if hasattr(dw, "DFlashWorkerV2") else ""
    if not src:
        pytest.skip("worker class not importable on this box")
    head = src[: src.index("self._validate_phase1_sampling_support")]
    assert "_roundpad.run_padded(" in head and "NOT_PADDED" in head and "_bump_fwd_seq" not in head      # before anything of the round counts


# ================================================================================================================================== roundpad2-1110
# nothing per round in Python that grows with the work (no vars() scan), no runtime allocation outside the distributor (no cat / narrow / empty / clone per padded round),
# the chain block survives the padding (counted against the REAL bs).
_ALLOC_FUNCS = ("cat", "narrow", "empty", "full", "zeros", "ones", "empty_like", "zeros_like", "arange", "tensor", "stack")
_ALLOC_METHODS = ("narrow", "clone", "new_empty", "new_full", "new_zeros")


def _alloc_calls(monkeypatch, put=None, cut=None, sizes=(13, 14, 15, 13, 13, 14), warm=(13, 14, 15, 13, 14, 15)):
    """Run padded rounds of bs ``sizes`` after a warm phase (the boot: every bs once or twice) and count every allocation-type torch call and every ``vars()`` made by the WRAPPER (the round's
    own body -- the worker double, which runs while ``_roundpad_busy`` is set -- is not counted)."""
    w = _Worker()
    for n in warm:
        w.forward_batch_generation(_real_batch(n))
    fresh = [_real_batch(n) for n in sizes]
    if put is not None:
        monkeypatch.setattr(rp.PadFrame, "put", put)
    if cut is not None:
        monkeypatch.setattr(rp, "_cut", cut)
    hits = []

    def counted(name, fn):
        def inner(*a, **k):
            if not w.__dict__.get("_roundpad_busy"):
                hits.append(name)
            return fn(*a, **k)
        return inner

    for f in _ALLOC_FUNCS:
        monkeypatch.setattr(torch, f, counted("torch." + f, getattr(torch, f)))
    for m in _ALLOC_METHODS:
        monkeypatch.setattr(torch.Tensor, m, counted("Tensor." + m, getattr(torch.Tensor, m)))
    import builtins

    monkeypatch.setattr(rp, "vars", counted("vars", builtins.vars), raising=False)
    scans = []
    real_scan = rp.unhandled_row_fields
    monkeypatch.setattr(rp, "unhandled_row_fields", lambda *a, **k: (scans.append(1), real_scan(*a, **k))[1])
    for b in fresh:
        w.forward_batch_generation(b)
    return hits, scans, w


def test_padded_rounds_allocate_nothing_and_scan_nothing(monkeypatch):
    hits, scans, w = _alloc_calls(monkeypatch)
    assert hits == [], hits                       # not one torch.cat / narrow / empty / clone / full ... in 6 padded rounds
    assert scans == []                            # the vars(batch) scan ran at the warm phase, once per (bs, attribute count)
    assert w.__dict__["_roundpad_rounds"] == 12   # all 12 rounds (6 warm + 6 counted) were padded


def test_mutant_cat_back_is_red(monkeypatch):
    def put_cat(self, key, real, src, fill):                       # the old pad: a NEW tensor per field per round
        return torch.cat([src, torch.full((self.rung - real, *src.shape[1:]), fill, dtype=src.dtype, device=src.device)])

    hits, _scans, _w = _alloc_calls(monkeypatch, put=put_cat)
    assert "torch.cat" in hits and "torch.full" in hits           # the allocation guard of the test above sees it


def test_mutant_narrow_back_is_red(monkeypatch):
    hits, _scans, _w = _alloc_calls(monkeypatch, cut=lambda t, n: t.narrow(0, 0, n))
    assert "Tensor.narrow" in hits


def test_mutant_scan_every_round_is_red(monkeypatch):
    real_init = rp.PadFrame.__init__

    class _Never(dict):                                           # a cache that never remembers: the scan runs every round
        def get(self, *_a):
            return None

        def __setitem__(self, *_a):
            pass

    def init(self, rung):
        real_init(self, rung)
        self.scanned = _Never()

    monkeypatch.setattr(rp.PadFrame, "__init__", init)
    _hits, scans, _w = _alloc_calls(monkeypatch)
    assert len(scans) >= 6


def test_a_changed_attribute_set_rescans_once():
    w = _Worker()
    w.forward_batch_generation(_real_batch(13))
    b = _real_batch(13, lora_ids=list(range(13)))                 # a new row-sized field appears: the fingerprint (attribute count) changes -> one scan -> named, not padded
    w.forward_batch_generation(b)
    assert len(w.seen[-1].seq_lens) == 13


def test_bs13_and_bs16_take_the_same_rung_and_the_same_buffers():
    assert rp.key_bs(13, LADDER) == rp.key_bs(16, LADDER) == 16
    w = _Worker()
    for n in (13, 14, 15, 13, 14, 15, 13, 14, 15):
        w.forward_batch_generation(_real_batch(n))
    ptrs = {s.seq_lens.data_ptr() for s in w.seen}
    assert len(ptrs) <= rp.RING and len({id(s) for s in w.seen}) == 1       # ONE padded view, RING buffers, whatever the real bs of the rung
    assert all(len(s.seq_lens) == 16 for s in w.seen)
    w.forward_batch_generation(_real_batch(16))
    assert len(w.seen[-1].seq_lens) == 16 and w.__dict__["_roundpad_rounds"] == 9      # bs16 sits on the rung: unpadded, same shape


def test_pad_rows_keep_their_pad_value_over_many_rounds_and_changing_real_sizes():
    w = _Worker()
    for n in (13, 15, 14, 13, 15, 14, 13):
        b = _real_batch(n)
        w.forward_batch_generation(b)
        s = w.seen[-1]
        assert s.req_pool_indices[n:].eq(0).all() and s.seq_lens[n:].eq(1).all() and s.spec_info.bonus_tokens[n:].eq(0).all()
        assert s.req_pool_indices[:n].tolist() == list(range(1, n + 1)) and s.seq_lens[:n].eq(500).all()
        assert s.seq_lens_sum == 500 * n + (16 - n) and s.spec_info.nxt_kv_lens_sum == 500 * n + (16 - n)


def test_no_stale_attribute_of_an_earlier_round_survives_in_the_padded_view():
    w = _Worker()
    b1 = _real_batch(13)
    b1.spec_info.formhp_chain_mark = object()
    w.forward_batch_generation(b1)
    assert hasattr(w.seen[-1].spec_info, "formhp_chain_mark")
    w.forward_batch_generation(_real_batch(13))                    # the next round's draft input has no mark: the shell must not carry the old one
    assert not hasattr(w.seen[-1].spec_info, "formhp_chain_mark")


def test_the_evidence_line_names_alloc_per_round_zero_and_the_chain(caplog):
    import logging

    w = _Worker()
    w.__dict__["_draft_chain"] = types.SimpleNamespace(hit=0)
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        for i in range(rp.EVIDENCE_AT):
            if i == 3:
                w.__dict__["_draft_chain"].hit = 5                  # a chain block was consumed on a padded round
            w.forward_batch_generation(_real_batch(13))
    lines = [m for m in caplog.messages if m.startswith("FORMHP-ROUNDPAD rung=16 real_bs=13")]
    assert len(lines) == 1 and "alloc_per_round=0" in lines[0] and "chain_kept=1" in lines[0], caplog.messages


# ---- F2: the chain block is counted against the REAL bs --------------------------------------------------------------------------------------------------
def test_gate_launch_counts_real_rows_only():
    from flliper.srt.speculative import dflash_draft_chain as dc

    lo = torch.tensor([500] * 13 + [1] * 3)
    up = torch.tensor([600] * 13 + [1] * 3)
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=up, bs=16, block=8, window=64) == "short"            # the padded fill alone failed the gate (the F2 defect)
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=up, bs=16, block=8, window=64, real_bs=13) is None
    up2 = torch.tensor([510] * 13 + [1] * 3)
    assert dc.gate_launch(seq_lens_exact=lo, nxt_kv_lens=up2, bs=16, block=8, window=64, real_bs=13) == "kv_reserve"   # a REAL row still fails its gate
    short = torch.tensor([30] + [500] * 12 + [1] * 3)
    assert dc.gate_launch(seq_lens_exact=short, nxt_kv_lens=up, bs=16, block=8, window=64, real_bs=13) == "short"
    assert dc.gate_launch(seq_lens_exact=lo[:13], nxt_kv_lens=up[:13], bs=13, block=8, window=64) is None      # an unpadded round: unchanged


def test_the_padded_view_carries_the_real_count_and_the_scheduler_slots():
    from flliper.srt.speculative import dflash_draft_chain as dc

    w = _Worker()
    b = _real_batch(13)
    w.forward_batch_generation(b)
    s = w.seen[-1]
    assert s.roundpad_real == 13 and dc.real_bs(s, 16) == 13 and dc.real_bs(b, 13) == 13
    assert dc.real_slots(s) is b.req_pool_indices and dc.real_slots(b) is b.req_pool_indices


class _ChainWorker(_Worker):
    """A double that launches/consumes the chain token the way the worker does (real_bs / real_slots), over two padded rounds."""

    def __init__(self):
        super().__init__()
        self.why = []
        self.pending = None
        self.fwd = 0

    def forward_batch_generation(self, batch, on_publish=None, seq_lens_cpu_ready=None):
        from flliper.srt.speculative import dflash_draft_chain as dc

        res = super().forward_batch_generation(batch, on_publish, seq_lens_cpu_ready)
        if not self.__dict__.get("_roundpad_busy") or getattr(batch, "roundpad_real", None) is None:
            return res
        self.fwd += 1
        bs = len(batch.seq_lens)                                                   # the padded round's bs = the rung
        self.why.append(dc.gate_consume(self.pending, draft_input=batch.spec_info, reqs=batch.reqs, bs=dc.real_bs(batch, bs), fwd_seq=self.fwd, early_draft=True))
        g = dc.gate_launch(seq_lens_exact=batch.seq_lens_cpu, nxt_kv_lens=batch.spec_info.nxt_kv_lens_cpu, bs=bs, block=8, window=64, real_bs=dc.real_bs(batch, bs))
        self.why.append(g)
        tok = dc.ChainToken(fwd_seq=self.fwd, bs=dc.real_bs(batch, bs), rows=dc.batch_rows(batch.reqs), future_slots=dc.real_slots(batch))
        res.next_draft_input.formhp_chain_mark = tok
        self.pending = tok
        return res


def test_the_chain_draft_survives_a_padded_bs13_round_to_round():
    w = _ChainWorker()
    b1 = _real_batch(13)
    b1.spec_info.nxt_kv_lens_cpu = torch.full((13,), 700, dtype=torch.int64)
    r1 = w.forward_batch_generation(b1)
    b2 = _real_batch(13, reqs=b1.reqs)
    b2.spec_info = r1.next_draft_input                                             # the relayed draft input carrying the mark
    b2.spec_info.future_indices = b1.req_pool_indices                              # the scheduler names the slots round 1 relayed into
    b2.spec_info.nxt_kv_lens_cpu = torch.full((13,), 700, dtype=torch.int64)
    b2.spec_info.nxt_kv_lens_sum = 700 * 13
    w.forward_batch_generation(b2)
    # [consume1, launch1, consume2, launch2]: round 1 has nothing to consume ("none"), both launches pass, round 2 TAKES the block (None = take)
    assert w.why[0] == "none" and w.why[1] is None and w.why[2] is None and w.why[3] is None, w.why


def test_no_padding_no_frame_and_no_host_read_inside_a_graph_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    w = _Worker()
    w.forward_batch_generation(_real_batch(13))
    assert len(w.seen[0].seq_lens) == 13 and "_roundpad_frames" not in w.__dict__ and "_roundpad_checked" not in w.__dict__      # no buffer born, no _self_check (.item()) in a capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    w.forward_batch_generation(_real_batch(13))
    assert len(w.seen[1].seq_lens) == 16 and w.__dict__["_roundpad_checked"] == {16}                                             # the check runs once, in the first eager round


# ================================================================================================================================== CX1B3: the padding without gaps
# formhp-cxxwarm-direkt-b3-1113: BS16F boot (boot_weg2_..._112544.D.log) line 15489 "FORMHP-ROUNDPAD NOT PADDED why=unpadded-row-field:req_pool_indices_cpu,multimodal_inputs" and line 46216
# "why=mamba-track-indices": the padding never ran. These pin the three fields of a real decode batch (req_pool_indices_cpu, the mamba track tensors, the multimodal list).
def _bs16f_batch(n=13, track=True):
    over = dict(req_pool_indices_cpu=torch.arange(1, n + 1, dtype=torch.int64), multimodal_inputs=[None] * n)
    if track:
        over.update(mamba_track_indices=torch.arange(5, 5 + n, dtype=torch.int64), mamba_track_mask=torch.ones(n, dtype=torch.bool),
                    mamba_track_seqlens=torch.full((n,), 9, dtype=torch.int64))
    return _real_batch(n, **over)


def test_the_bs16f_batch_with_cpu_indices_mm_list_and_track_tensors_is_padded_not_named(caplog):
    import logging

    w = _Worker()
    b = _bs16f_batch(13)
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        w.forward_batch_generation(b)
    assert not any("NOT PADDED" in m for m in caplog.messages), caplog.messages
    seen = w.seen[0]
    assert len(seen.seq_lens) == 16
    assert seen.req_pool_indices_cpu.tolist() == list(range(1, 14)) + [0, 0, 0]
    assert seen.mamba_track_indices.tolist() == list(range(5, 18)) + [0, 0, 0]
    assert seen.mamba_track_mask.dtype == torch.bool and seen.mamba_track_mask.tolist() == [True] * 13 + [False] * 3
    assert seen.mamba_track_seqlens.tolist() == [9] * 13 + [0] * 3
    assert seen.multimodal_inputs == [None] * 16
    assert b.req_pool_indices_cpu.shape == (13,) and b.mamba_track_indices.shape == (13,) and b.multimodal_inputs == [None] * 13   # the scheduler's batch is untouched


def test_a_batch_without_track_tensors_is_padded_too_and_a_multimodal_request_keeps_its_bs(caplog):
    import logging

    w = _Worker()
    w.forward_batch_generation(_bs16f_batch(13, track=False))
    assert len(w.seen[0].seq_lens) == 16 and not hasattr(w.seen[0], "mamba_track_mask") or w.seen[0].mamba_track_mask is None
    w2 = _Worker()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        w2.forward_batch_generation(_real_batch(13, req_pool_indices_cpu=torch.arange(1, 14, dtype=torch.int64), multimodal_inputs=[None] * 12 + ["img"]))
    assert len(w2.seen[0].seq_lens) == 13 and any("NOT PADDED why=multimodal-inputs" in m for m in caplog.messages)


def test_every_row_field_of_a_bs16f_batch_is_handled_so_the_scan_names_nothing():
    b = _bs16f_batch(13)
    assert rp.unhandled_row_fields(b, rp.PadPlan(13, 16)) == []
    b.lora_ids = list(range(13))
    assert rp.unhandled_row_fields(b, rp.PadPlan(13, 16)) == ["lora_ids"]   # a field nobody rebuilds is still named, never silently padded


def test_padded_rounds_with_the_new_fields_allocate_nothing(monkeypatch):
    w = _Worker()
    for n in (13, 14, 15, 13, 14, 15):
        w.forward_batch_generation(_bs16f_batch(n))
    fresh = [_bs16f_batch(n) for n in (13, 14, 15, 13, 13, 14)]
    hits = []

    def counted(name, fn):
        def inner(*a, **k):
            if not w.__dict__.get("_roundpad_busy"):
                hits.append(name)
            return fn(*a, **k)
        return inner

    for f in _ALLOC_FUNCS:
        monkeypatch.setattr(torch, f, counted("torch." + f, getattr(torch, f)))
    for m in _ALLOC_METHODS:
        monkeypatch.setattr(torch.Tensor, m, counted("Tensor." + m, getattr(torch.Tensor, m)))
    for b in fresh:
        w.forward_batch_generation(b)
    assert hits == [], hits
    assert w.__dict__["_roundpad_rounds"] == 12


def test_mutant_track_tensors_not_padded_is_red():
    """A padding that leaves mamba_track_indices at the real size hands the round a [13] tensor beside [16] rows: the test above sees the length."""
    import inspect

    src = inspect.getsource(rp._pad_round)   # CX3B5: the padding block lives in _pad_round
    assert "_BATCH_ROW_PADS" in src and "none_list" in src


def test_the_self_check_names_a_dirty_pad_row_of_the_track_tensors(caplog):
    w = _Worker()
    b = _bs16f_batch(13)
    padded = types.SimpleNamespace(out_cache_loc=torch.zeros(16 * 8, dtype=torch.int64), mamba_track_indices=torch.tensor([1] * 13 + [3, 0, 0], dtype=torch.int64))
    res = types.SimpleNamespace(accept_lens=torch.full((16,), 3, dtype=torch.int32), next_token_ids=torch.arange(16 * 8))
    with pytest.raises(RuntimeError):
        rp._self_check(w, padded, res, rp.PadPlan(13, 16), 8)
    assert "padded-rows-mamba_track_indices-not-zero:1" in w.__dict__["_roundpad_off"]
    del b


# ================================================================================================================================== CX3B5: bs 11 -> rung 12, every padded field
# BS16F boot 13:58 (boot_weg2_..._101823313e_1113_135801.D.log:14564): formhp_roundpad.py put("d.new_seq_lens", 11, ..) -> "The size of tensor a (11) must match the size of tensor b (12)" -- the
# legacy DFlashDraftInputV2.new_seq_lens keeps its PRE-filter length (dflash_info_v2.py:316-318: filter_batch returns early once future_indices is set; the FutureMap resolve fills bonus_tokens only).
# Why no CPU test saw it: every mock batch built its draft input with ALL fields at the round's row count -- the one situation the scheduler produces after a request finished (a stale field of the
# OLD length beside rows of the new count) was never built; and the padding never ran on the device before the CX1B3 fix (it was refused up front), so the first device round was the first real one.
def _full_batch(n=11):
    b = _bs16f_batch(n)
    b.orig_seq_lens = torch.full((n,), 480, dtype=torch.int32)
    return b


# (where, name, pad fill) of every row field the padding rebuilds
_PADDED = (("b", "req_pool_indices", 0), ("b", "seq_lens", 1), ("b", "seq_lens_cpu", 1), ("b", "orig_seq_lens", 1), ("b", "req_pool_indices_cpu", 0),
           ("b", "mamba_track_indices", 0), ("b", "mamba_track_mask", 0), ("b", "mamba_track_seqlens", 0),
           ("d", "bonus_tokens", 0), ("d", "new_seq_lens", 1), ("d", "nxt_kv_lens_cpu", 1))


def _field(seen, where, name):
    return getattr(seen if where == "b" else seen.spec_info, name)


def test_bs11_pads_to_rung_12_for_every_field_with_mamba_track_and_spec_fields(caplog):
    import logging

    w = _Worker()
    b = _full_batch(11)
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        w.forward_batch_generation(b)
    assert not any("NOT PADDED" in m for m in caplog.messages), caplog.messages
    seen = w.seen[0]
    assert len(seen.seq_lens) == 12 and seen.batch_size() == 12
    for where, name, fill in _PADDED:
        t = _field(seen, where, name)
        assert t.shape[0] == 12, (name, tuple(t.shape))
        assert int(t[11]) == fill, (name, int(t[11]))                      # the one pad row carries the pad value
    assert seen.multimodal_inputs == [None] * 12
    assert b.mamba_track_indices.shape == (11,) and b.spec_info.new_seq_lens.shape == (11,)    # the scheduler's batch is untouched


def test_the_bs16f_case_a_stale_pre_filter_new_seq_lens_is_padded_from_the_rounds_own_lengths(caplog):
    import logging

    w = _Worker()
    b = _full_batch(11)
    b.spec_info.new_seq_lens = torch.full((12,), 777, dtype=torch.int64)             # 12 rows beside 11: the relay never resolved it, filter_batch never cut it
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        w.forward_batch_generation(b)
    assert not any("NOT PADDED" in m for m in caplog.messages)
    seen = w.seen[0]
    assert len(seen.seq_lens) == 12 and seen.spec_info.new_seq_lens.tolist() == [500] * 11 + [1]    # batch.seq_lens (the round's committed lengths), pad 1
    assert b.spec_info.new_seq_lens.shape == (12,) and int(b.spec_info.new_seq_lens[0]) == 777          # the scheduler's stale tensor is not written


@pytest.mark.parametrize("where,name", [(w_, n_) for w_, n_, _f in _PADDED if n_ not in ("new_seq_lens", "seq_lens")] + [("b", "multimodal_inputs")])   # seq_lens DEFINES the round's row count
def test_a_stale_length_of_any_other_padded_field_keeps_the_round_on_its_real_bs_named_not_a_crash(where, name, caplog):
    import logging

    w = _Worker()
    b = _full_batch(11)
    obj = b if where == "b" else b.spec_info
    if name == "multimodal_inputs":
        setattr(obj, name, [None] * 12)
    else:
        cur = getattr(obj, name)
        setattr(obj, name, torch.cat([cur, cur[:1]]))                               # 12 rows beside 11
    with caplog.at_level(logging.INFO, logger=rp.logger.name):
        w.forward_batch_generation(b)                                               # must not raise
    assert len(w.seen[0].seq_lens) == 11                                            # real bs
    assert any("NOT PADDED why=row-length:" in m and (name in m) for m in caplog.messages), (name, caplog.messages)


def test_a_round_refused_for_a_stale_field_leaves_the_ring_and_the_next_round_clean():
    w = _Worker()
    bad = _full_batch(11)
    bad.mamba_track_indices = torch.zeros(12, dtype=torch.int64)
    w.forward_batch_generation(bad)
    assert len(w.seen[0].seq_lens) == 11
    w.forward_batch_generation(_full_batch(11))
    seen = w.seen[1]
    assert len(seen.seq_lens) == 12 and seen.mamba_track_indices[11:].tolist() == [0] and seen.req_pool_indices_cpu[11:].tolist() == [0]
    w.forward_batch_generation(_full_batch(9))
    assert len(w.seen[2].seq_lens) == 10                                           # bs 9 -> rung 10 in the same worker


def test_mutant_put_without_the_length_check_is_red():
    import inspect

    assert "has {int(src.shape[0])} rows, the round has {real}" in inspect.getsource(rp.PadFrame.put)
    assert "nsl = batch.seq_lens" in inspect.getsource(rp._pad_round)
