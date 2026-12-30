# SPDX-License-Identifier: Apache-2.0
"""formhp-padsink-1102: PROOF and ROOT FIX for the draft hole slot (cause of the DRAFT-CHAIN self-test flake, formb230z3).

Drives the REAL decode graph-buffer registry (``build_decode_registry`` + ``fill_from``: what ``DecodeCudaGraphRunner.load_batch`` calls
for a padded replay, decode_cuda_graph_runner.py:2405) and the REAL ``DraftKVSlotMapper`` (hole reads through ``translate_read``). The one
stand-in is the KV write itself: the draft attention saves K/V of every query row at ``forward_batch.out_cache_loc`` before it reads
(flashinfer_backend ``set_kv_buffer(layer, cache_loc, k, v)`` -> ``k_buffer[loc] = k``); the CPU test models exactly that index write.

PROOF (test_padded_replay_writes_the_hole_slot_*): a replay with raw_bs < padded_bs resets the padded tail of ``out_cache_loc`` to 0
(``PaddingPolicy.ZERO``), so the padded rows' K/V -- computed from STALE padded inputs (``input_ids`` is not reset) -- land in draft
slot 0, the hole slot every unmapped window entry reads: the bytes a hole row attends over change from one replay to the next.

FIX (review 18): before the draft capture the runner is told its sink (``graph_out_cache_loc_pad`` = ``mapper.pad_sink_slot``, the first
row past the mapper's range); the decode graph runner REGISTERS ``out_cache_loc`` with FILL_SENTINEL(sink) from the start (a re-registration
cannot bring ZERO back), fills the whole input buffer with the sink before EVERY capture (``recapture_if_needed`` included), names + repairs a
policy that is not the sink's at a replay load, and runs ``capture_end_hooks`` after every capture (the hook zeroes the hole slot, whose warm-up
writes would otherwise stay). Notaus FLLIPER_FORMHP_DRAFT_PAD_SINK=0.
"""

from __future__ import annotations

import logging
import os
import re
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")  # same default as the sibling chain tests: whichever module imports triton first decides

import pytest
import torch

from flliper.srt.model_executor import cuda_graph_buffer_registry as cgr
from flliper.srt.speculative import dflash_solo_pool as sp
from flliper.srt.speculative import dflash_worker_v2 as dw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAD_SINK_ENV = "FLLIPER_FORMHP_DRAFT_PAD_SINK"
TPB = 8  # draft block tokens per request
SLOTS = 32  # mapper draft slots
PAGE = 64  # the pool's page_size: rows = size + page_size
DIM = 4


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(PAD_SINK_ENV, raising=False)


def _registry(pad=None):
    kw = {} if pad is None else {"out_cache_loc_pad": pad}  # (the kwarg is the fix's: HEAD's registry has no such parameter)
    return cgr.build_decode_registry(
        device=torch.device("cpu"), max_bs=4, max_num_token=4 * TPB, seq_len_fill_value=1, cache_loc_dtype=torch.int64, share_pool=False, **kw
    )


def _fb(real_locs):
    n = len(real_locs)
    return types.SimpleNamespace(
        input_ids=torch.arange(n, dtype=torch.int64) + 5,
        positions=torch.arange(n, dtype=torch.int64),
        out_cache_loc=torch.tensor(real_locs, dtype=torch.int64),
        req_pool_indices=torch.tensor([1] * (n // TPB), dtype=torch.int64),
        seq_lens=torch.tensor([50] * (n // TPB), dtype=torch.int64),
    )


def _replay(reg, real_locs, padded_bs):
    """One padded replay as ``load_batch`` does it; returns the out_cache_loc the graph's padded batch runs with."""
    raw_bs = len(real_locs) // TPB
    reg.fill_from(_fb(real_locs), raw_bs=raw_bs, padded_bs=padded_bs, raw_num_tokens=len(real_locs), padded_num_tokens=padded_bs * TPB)
    return reg.get_slot("out_cache_loc").slice_for(padded_bs, padded_bs * TPB).clone()


class _Pool:
    """The draft KV pool: size = mapper slots, size + page_size physical rows, K/V per layer (the standard 3-D layout)."""

    def __init__(self, layers=2):
        self.size, self.page_size = SLOTS, PAGE
        rows = self.size + self.page_size
        self.k_buffer = [torch.zeros(rows, 1, DIM) for _ in range(layers)]
        self.v_buffer = [torch.zeros(rows, 1, DIM) for _ in range(layers)]
        for l in range(layers):
            for r in range(1, SLOTS):  # live slots hold real draft KV
                self.k_buffer[l][r] = float(r + 1)
                self.v_buffer[l][r] = -float(r + 1)

    def attn_write(self, loc, stale_value):
        """What the draft attention does for every query row of the (padded) batch before it reads: k_buffer[loc] = k."""
        k = torch.full((loc.numel(), 1, DIM), float(stale_value))
        for l in range(len(self.k_buffer)):
            self.k_buffer[l][loc] = k
            self.v_buffer[l][loc] = -k


def _mapper():
    return sp.DraftKVSlotMapper(num_global_slots=200, num_draft_slots=SLOTS, ctx_cap=16, device=torch.device("cpu"))


def _hole_row_window(mapper):
    """A decode window of one request whose prefix draft KV was never written: unmapped globals read through the REAL mapper."""
    globs = torch.arange(100, 108, dtype=torch.int32)  # never written -> unmapped
    return mapper.translate_read(globs)


def _stub_worker(mapper, pool):
    w = object.__new__(dw.DFlashWorkerV2)
    w._solo_pool_mapper = mapper
    w.draft_model_runner = types.SimpleNamespace(token_to_kv_pool=pool, graph_out_cache_loc_pad=None, capture_end_hooks=[])
    return w


def _install(w):
    return w._install_draft_pad_sink()


def _runner_registry(w):
    """What ``DecodeCudaGraphRunner.__init__`` does: build the registry with the pad the model runner carries."""
    return _registry(getattr(w.draft_model_runner, "graph_out_cache_loc_pad", None))


# ---------------------------------------------------------------------------------------------------------------------------------
# PROOF: a padded replay writes the hole slot while a hole row reads it
# ---------------------------------------------------------------------------------------------------------------------------------
def test_padded_replay_writes_the_hole_slot_and_a_hole_row_reads_it():
    reg, pool, mapper = _registry(), _Pool(), _mapper()
    window = _hole_row_window(mapper)
    assert window.tolist() == [0] * 8  # the real mapper: unmapped entries read the hole slot 0
    real = list(range(20, 20 + TPB))  # one real request's block rows, draft-slot space
    # replay 1: bs 1 padded to 2 -- the second request's rows are padding
    loc = _replay(reg, real, padded_bs=2)
    assert loc[:TPB].tolist() == real and loc[TPB:].tolist() == [0] * TPB  # ZERO policy: the padded rows write slot 0
    before = pool.k_buffer[0][window.to(torch.int64)].clone()
    pool.attn_write(loc, stale_value=7.0)  # padded rows' K/V from their stale inputs
    mid = pool.k_buffer[0][window.to(torch.int64)].clone()
    assert not torch.equal(before, mid)  # the hole row's window bytes changed (they are not zero K/V)
    # replay 2: other stale padded inputs -> other bytes in the same slot: the chained draft and the old-path draft disagree
    loc = _replay(reg, real, padded_bs=2)
    pool.attn_write(loc, stale_value=9.0)
    after = pool.k_buffer[0][window.to(torch.int64)].clone()
    assert not torch.equal(mid, after)


def test_hole_free_rows_are_not_touched_by_the_padded_write():
    """... which is why only rows WITH holes differ (the logged symptom: rows [1] / [2] / [3], never a hole-free row 0)."""
    reg, pool = _registry(), _Pool()
    live_window = torch.tensor([3, 4, 5, 6], dtype=torch.int64)
    before = pool.k_buffer[0][live_window].clone()
    pool.attn_write(_replay(reg, list(range(20, 20 + TPB)), padded_bs=2), stale_value=7.0)
    assert torch.equal(before, pool.k_buffer[0][live_window])


# ---------------------------------------------------------------------------------------------------------------------------------
# FIX: padded rows go to the sink row, the hole slot stays zero -- from registration on, through every capture
# ---------------------------------------------------------------------------------------------------------------------------------
def test_registered_with_the_sink_policy_and_the_hole_row_read_stays_stable():
    pool, mapper = _Pool(), _mapper()
    w = _stub_worker(mapper, pool)
    msg = _install(w)
    assert f"row {SLOTS}" in msg and w.draft_model_runner.graph_out_cache_loc_pad == SLOTS
    reg = _runner_registry(w)
    slot = reg.get_slot("out_cache_loc")
    assert slot.padding_policy == cgr.PaddingPolicy.FILL_SENTINEL and slot.pad_value == SLOTS  # from the REGISTRATION on
    window = _hole_row_window(mapper).to(torch.int64)
    real = list(range(20, 20 + TPB))
    base = pool.k_buffer[0][window].clone()
    assert float(base.abs().sum()) == 0.0  # zero K/V, as the mapper documents
    for padded_bs, stale in ((2, 7.0), (4, 9.0), (3, 11.0)):
        loc = _replay(reg, real, padded_bs=padded_bs)
        assert loc[:TPB].tolist() == real and set(loc[TPB:].tolist()) == {SLOTS}  # padded rows: the sink row
        pool.attn_write(loc, stale_value=stale)
        assert torch.equal(pool.k_buffer[0][window], base) and torch.equal(pool.v_buffer[1][window], -base)
    assert float(pool.k_buffer[0][SLOTS].abs().sum()) > 0  # the junk went to the sink row, which nothing reads


def test_a_reregistration_cannot_bring_zero_back_and_a_reset_policy_is_repaired_and_named_once(caplog):
    w = _stub_worker(_mapper(), _Pool())
    _install(w)
    for _ in range(2):  # a recapture / bs change re-registers: the runner builds from the model runner's pad each time
        assert _runner_registry(w).get_slot("out_cache_loc").pad_value == SLOTS
    reg = _runner_registry(w)
    cgr._PAD_REPAIR_SAID[0] = False
    assert reg.ensure_padding("out_cache_loc", SLOTS) is True  # the load-time check passes silently on a healthy slot
    reg.set_padding("out_cache_loc", cgr.PaddingPolicy.ZERO)  # something reset it behind the runner's back
    with caplog.at_level(logging.WARNING):
        assert reg.ensure_padding("out_cache_loc", SLOTS) is False  # repaired ...
        reg.set_padding("out_cache_loc", cgr.PaddingPolicy.ZERO)
        assert reg.ensure_padding("out_cache_loc", SLOTS) is False
    assert sum("FORMHP-PADSINK slot" in r.getMessage() for r in caplog.records) == 1  # ... and named ONCE
    loc = _replay(reg, list(range(20, 20 + TPB)), padded_bs=2)
    assert set(loc[TPB:].tolist()) == {SLOTS}


def test_every_capture_starts_over_the_sink_and_ends_with_the_hole_slot_zeroed():
    """The capture (first and ``recapture_if_needed``): warm-up / capture forwards write K/V at whatever ``out_cache_loc`` holds."""
    pool, mapper = _Pool(), _mapper()
    w = _stub_worker(mapper, pool)
    _install(w)
    reg = _runner_registry(w)
    hook = w.draft_model_runner.capture_end_hooks[0]
    buf = reg.get_slot("out_cache_loc").buffer
    live_before = pool.k_buffer[0][1:SLOTS].clone()
    for round_no in range(3):
        if round_no:  # a replay between the captures leaves the last batch's LIVE rows in the input buffer
            _replay(reg, list(range(20, 20 + TPB)), padded_bs=2)
        assert cgr.prepare_capture_out_cache_loc(buf, w.draft_model_runner.graph_out_cache_loc_pad) is True
        pool.attn_write(buf[: 2 * TPB].clone(), stale_value=13.0)  # the warm-up / capture forwards over the buffer
        assert torch.equal(pool.k_buffer[0][1:SLOTS], live_before)  # no live draft row was hit
        assert float(pool.k_buffer[0][SLOTS].abs().sum()) > 0
        hook(None)  # capture_end_hooks
        assert float(pool.k_buffer[0][0].abs().sum()) == 0 and float(pool.v_buffer[1][0].abs().sum()) == 0
    assert cgr.prepare_capture_out_cache_loc(buf, None) is False  # an ordinary runner: untouched


def test_install_is_idempotent_one_hook_and_zeroes_the_boot_junk_of_the_hole_slot_only():
    pool, mapper = _Pool(), _mapper()
    for l in range(2):
        pool.k_buffer[l][0] = 5.0
        pool.v_buffer[l][0] = -5.0
    w = _stub_worker(mapper, pool)
    live = pool.k_buffer[0][1:SLOTS].clone()
    _install(w)
    _install(w)
    assert len(w.draft_model_runner.capture_end_hooks) == 1
    assert float(pool.k_buffer[0][0].abs().sum()) == 0 and float(pool.v_buffer[1][0].abs().sum()) == 0
    assert torch.equal(pool.k_buffer[0][1:SLOTS], live)


def test_the_sink_row_is_never_a_mapped_slot_and_exists_in_the_pool():
    mapper, pool = _mapper(), _Pool()
    sink = mapper.pad_sink_slot
    assert sink == SLOTS == pool.size and sink < pool.size + pool.page_size
    glob = torch.arange(1, 150, dtype=torch.int32)
    got = mapper.translate_write(glob[:20])
    assert int(got.max()) < SLOTS and sink not in got.tolist()
    assert sink not in mapper.translate_read(glob).tolist()


def test_notaus_switch_restores_the_old_padding(monkeypatch):
    monkeypatch.setenv(PAD_SINK_ENV, "0")
    w = _stub_worker(_mapper(), _Pool())
    assert "off" in _install(w)
    assert w.draft_model_runner.graph_out_cache_loc_pad is None and not w.draft_model_runner.capture_end_hooks
    loc = _replay(_runner_registry(w), list(range(20, 20 + TPB)), padded_bs=2)
    assert loc[TPB:].tolist() == [0] * TPB


def test_no_mapper_and_no_spare_row_are_named_not_installed():
    w = _stub_worker(None, _Pool())
    assert "full mirror" in _install(w) and w.draft_model_runner.graph_out_cache_loc_pad is None
    bad = _Pool()
    bad.k_buffer = [k[:SLOTS].clone() for k in bad.k_buffer]  # the pool has exactly the mapper's rows
    w = _stub_worker(_mapper(), bad)
    assert _install(w) == "no spare pool row" and w.draft_model_runner.graph_out_cache_loc_pad is None
    assert _replay(_runner_registry(w), list(range(20, 20 + TPB)), padded_bs=2)[TPB:].tolist() == [0] * TPB
    assert _stub_worker(_mapper(), _Pool())._zero_draft_hole_slot("x") == 0  # not installed: nothing zeroed


def test_registry_set_padding_contract():
    reg = _registry()
    assert reg.set_padding("nope", cgr.PaddingPolicy.ZERO) is None
    with pytest.raises(ValueError):
        reg.set_padding("out_cache_loc", cgr.PaddingPolicy.FILL_SENTINEL)
    prev = reg.set_padding("out_cache_loc", cgr.PaddingPolicy.FILL_SENTINEL, 77)
    assert prev == (cgr.PaddingPolicy.ZERO, None)
    assert _replay(reg, list(range(20, 20 + TPB)), padded_bs=2)[TPB:].tolist() == [77] * TPB
    # other slots keep their policy: req_pool_indices / positions stay ZERO (the flashinfer plan reads them)
    assert reg.get_slot("positions").padding_policy == cgr.PaddingPolicy.ZERO
    assert _registry().get_slot("out_cache_loc").padding_policy == cgr.PaddingPolicy.ZERO  # default: every other runner unchanged


def test_wiring_runner_capture_replay_and_worker():
    import inspect

    from flliper.srt.model_executor.model_runner import ModelRunner
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    cap = inspect.getsource(DecodeCudaGraphRunner.capture)
    assert cap.index("prepare_capture_out_cache_loc(") < cap.index("self._capture_unhooked()")  # before the warm-up forwards, every capture
    assert "try:" in cap and cap.index("capture_end_hooks") > cap.index("finally:")  # the end hooks in a finally: a failed capture too
    assert "self.warmup()" in inspect.getsource(DecodeCudaGraphRunner._capture_unhooked)  # the body is the old capture, unchanged
    init = inspect.getsource(DecodeCudaGraphRunner.__init__)
    assert 'out_cache_loc_pad=getattr(self.model_runner, "graph_out_cache_loc_pad", None)' in init
    # Review 20 (MUST): the sink runner owns its out_cache_loc -- privatized right after the pool coalescing, before the registry binds it
    assert init.index("self.buffers.share_buffers()") < init.index('privatize_input_buffer(self.buffers, "out_cache_loc")') < init.index(
        "build_decode_registry("
    )
    assert "self.capture()" in inspect.getsource(DecodeCudaGraphRunner.recapture_if_needed)  # a recapture goes through capture(): both steps
    load = inspect.getsource(DecodeCudaGraphRunner.load_batch)
    assert load.index('ensure_padding("out_cache_loc"') < load.index("self.buffer_registry.fill_from(")
    mr = inspect.getsource(ModelRunner.__init__)
    assert "self.graph_out_cache_loc_pad = None" in mr and "self.capture_end_hooks = []" in mr
    src = inspect.getsource(dw.DFlashWorkerV2.init_cuda_graphs)
    assert src.index("self._install_draft_pad_sink()") < src.rindex("self._draft_worker.init_cuda_graphs(")      # the call that captures
    assert src.count("self._zero_draft_hole_slot(") == 2  # and again after both capture branches (eager fallback included)


# ---------------------------------------------------------------------------------------------------------------------------------
# review 20 (MUST): a shared / aliased out_cache_loc is never filled with the sink; the end hooks run in a finally
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_pooled_or_aliased_buffer_is_never_filled_with_the_sink(caplog):
    from flliper.srt.model_executor import input_buffers as ib

    name = "padsink_test_out_cache_loc"
    target_buf = torch.arange(48, dtype=torch.int64)  # the TARGET runner's graph input: live slots of the LARGE target pool
    draft_alias = torch.zeros(48, dtype=torch.int64)
    try:
        ib.share_input_buffer(name, target_buf)  # the first registrant is canonical ...
        view = ib.share_input_buffer(name, draft_alias)  # ... the draft's identical request becomes a view onto it
        assert ib.input_buffer_is_pooled(view)
        cgr._PAD_POOLED_SAID[0] = False
        with caplog.at_level(logging.ERROR):
            assert cgr.prepare_capture_out_cache_loc(view, SLOTS, pooled=ib.input_buffer_is_pooled(view)) is False
        assert torch.equal(target_buf, torch.arange(48, dtype=torch.int64))  # the target's rows are untouched (the sink row is a live slot there)
        assert sum("shared with another runner" in r.getMessage() for r in caplog.records) == 1
        # the fix: a sink runner owns its buffer -- private, not pooled, and the fill lands only there
        ns = types.SimpleNamespace(out_cache_loc=view)
        assert ib.privatize_input_buffer(ns, "out_cache_loc") is True
        assert not ib.input_buffer_is_pooled(ns.out_cache_loc) and ns.out_cache_loc.shape == view.shape and ns.out_cache_loc.dtype == view.dtype
        assert cgr.prepare_capture_out_cache_loc(ns.out_cache_loc, SLOTS, pooled=ib.input_buffer_is_pooled(ns.out_cache_loc)) is True
        assert set(ns.out_cache_loc.tolist()) == {SLOTS}
        assert torch.equal(target_buf, torch.arange(48, dtype=torch.int64))
    finally:
        for k in [k for k in ib._forward_input_buffer_pool if k[1] == name]:
            ib._forward_input_buffer_pool.pop(k)
    assert ib.privatize_input_buffer(types.SimpleNamespace(), "out_cache_loc") is False


def _capture_stub(pad, hooks, body):
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    r = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(graph_out_cache_loc_pad=pad, capture_end_hooks=hooks),
        buffers=types.SimpleNamespace(out_cache_loc=torch.zeros(16, dtype=torch.int64)),
        _capture_unhooked=body,
    )
    return r, lambda: DecodeCudaGraphRunner.capture(r)


def test_end_hooks_run_after_a_failed_capture_and_a_raising_hook_masks_nothing(caplog):
    seen = []

    def boom():
        raise RuntimeError("capture exploded")

    r, run = _capture_stub(SLOTS, [lambda runner: seen.append("zero")], boom)
    with pytest.raises(RuntimeError, match="capture exploded"):
        run()
    assert seen == ["zero"] and set(r.buffers.out_cache_loc.tolist()) == {SLOTS}  # prepared, failed, hook still ran
    # a hook that raises is named and does not hide the capture's own error (nor the next hook)
    def bad_hook(runner):
        raise ValueError("hook broke")

    r, run = _capture_stub(None, [bad_hook, lambda runner: seen.append("second")], boom)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="capture exploded"):
            run()
    assert seen == ["zero", "second"] and any("hook broke" in x.getMessage() for x in caplog.records)
    assert set(r.buffers.out_cache_loc.tolist()) == {0}  # an ordinary runner: its buffer is not touched
    # the success path runs the hooks once
    seen.clear()
    r, run = _capture_stub(SLOTS, [lambda runner: seen.append("ok")], lambda: None)
    run()
    assert seen == ["ok"]
