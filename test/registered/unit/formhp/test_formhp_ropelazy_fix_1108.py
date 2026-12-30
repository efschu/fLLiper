# SPDX-License-Identifier: Apache-2.0
"""formhp-ropelazy-fix-1108 (review ropelazy-1108): the RUN and staged YaRN, and the engine-event fill's failure path.

1. A stage >= 2 row never enters a RUN (its recorded verify prep carries no OFF[f]: wrong rotation, no error) -- refused by name ``rope_stage``,
   for the offer and the join alike (both go through DfRun._lengths).
2. A row below the top stage is bounded PHYSICALLY at its block end (stage x original): the crossing (retract_rope_crossings) runs only in
   update_running_batch, which a RUN skips.
3. A fill that raises (e.g. an OOM of the row build) is a named refusal, never an exception into the scheduler thread.
CPU only (box_pytest.sh)."""

import types

import pytest
import torch

from flliper.srt.speculative import formhp_df_run as dfr


def _self(width=1 << 20):
    rt = types.SimpleNamespace(req_to_token=torch.zeros(1, width, dtype=torch.int32))
    return types.SimpleNamespace(w=types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=rt)), reserve_fn=lambda b: 2 * b, grant=64)


def _batch(*reqs):
    return types.SimpleNamespace(reqs=list(reqs), token_to_kv_pool_allocator=types.SimpleNamespace(page_size=1))


def _req(c, stage=1):
    return types.SimpleNamespace(kv_committed_len=c, sampling_params=types.SimpleNamespace(max_new_tokens=None), origin_input_ids=[], rope_stage=stage)


@pytest.fixture
def staged(monkeypatch):
    from flliper.srt.layers.rotary_embedding import yarn_staged as ys

    monkeypatch.setitem(ys._ACTIVE, "original", 4096)
    monkeypatch.setitem(ys._ACTIVE, "stages", 4)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", raising=False)
    return ys


def test_stage_two_row_is_refused_by_name(staged):
    assert "rope_stage" in dfr.REFUSALS
    lens = dfr.DfRun._lengths(_self(), _batch(_req(100), _req(5000, stage=2)), 2, 8, 2, ("k", False, 0))
    assert lens == "rope_stage"


def test_stage_one_row_is_bounded_at_its_block_end(staged):
    lens = dfr.DfRun._lengths(_self(), _batch(_req(1000)), 1, 8, 2, ("k", False, 0))
    assert not isinstance(lens, str), lens
    assert int(lens[2][0]) == 4096 and int(lens.phys[0]) == 4096       # positions < original: block 1 only; the gate ends the RUN before
    # the grant is NOT cut by the block bound (the gate ends the RUN, as for the track boundary) -- only the width cuts it


def test_row_at_the_block_end_is_refused_rope_stage_not_length(staged):
    # c + L + (lag + 1) x block > original: no RUN, the next Python step's crossing check (n + lookahead >= original) re-prefills it one stage up
    lens = dfr.DfRun._lengths(_self(), _batch(_req(4096 - 20)), 1, 8, 2, ("k", False, 0))
    assert lens == "rope_stage"


def test_guard_off_and_no_staged_rotary_leave_the_lengths_as_before(staged, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD", "0")
    lens = dfr.DfRun._lengths(_self(), _batch(_req(5000, stage=2)), 1, 8, 2, ("k", False, 0))
    assert not isinstance(lens, str) and int(lens[2][0]) == 1 << 20
    monkeypatch.delenv("FLLIPER_FORMHP_CXXRUN_ROPE_STAGE_GUARD")
    monkeypatch.setitem(staged._ACTIVE, "original", None)
    lens = dfr.DfRun._lengths(_self(), _batch(_req(5000, stage=2)), 1, 8, 2, ("k", False, 0))
    assert not isinstance(lens, str) and int(lens[2][0]) == 1 << 20


def test_join_refuses_a_stage_two_row_through_the_same_lengths():
    import inspect

    from flliper.srt.speculative import formhp_df_switch as sw

    src = inspect.getsource(sw._compose)
    # formhp-yarnstage-run-1108: + off_static (the joined key's offset static lifts the brake, the same _lengths decides)
    assert "lens = dfr._lengths(ns, len(jreqs), block, lag, tkey, off_static=_yr.has_static(de))" in src and 'raise Refuse("switch_length", lens)' in src


# ---- 3. a fill that raises is a named refusal (the real offer, through the s2b2 world of test_formhp_ropelazy_1108) -------------------
def _rl():
    import importlib.util
    import os
    import sys

    name = "_ropelazy_1108_for_fix"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), "test_formhp_ropelazy_1108.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RL = _rl()
L = RL.L          # the s2b2 world's fixtures, re-exported (pytest collects them by name from this module)
_fresh = RL._fresh   # autouse: a clean lazy-cache registry and counters per test


def test_a_fill_that_raises_refuses_the_run_by_name_and_keeps_the_fill_state(L, caplog):
    import logging

    from flliper.srt.speculative import formhp_rope_event as rev

    caplog.set_level(logging.INFO)
    rope = RL.FakeRope(8192)

    def boom(start, end, *, device=None, dtype=None):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 16.00 MiB (unit)")

    rope._build_cos_sin_rows = boom
    w = RL._world(L)
    try:
        ptr0 = rope.cos_sin_cache.data_ptr()
        got = w.run.offer(w.batch)                       # before the fix: the OutOfMemoryError left the offer (the scheduler thread)
        assert got == "rope_fill", got
        assert rope.state.filled == RL.CHUNK and rope.cos_sin_cache.data_ptr() == ptr0
        assert rev.counts()["refused_fill_error"] == 1
        assert any("fill FAILED (OutOfMemoryError" in m for m in caplog.messages)
    finally:
        RL._close(w)


# ---- 4. the ropebound flag is read without a host sync (poll_bad_positions) ---------------------------------------------------------------
class _DevFlag(torch.Tensor):
    """A CPU tensor that claims to be a device flag; ``item()`` (the old sync) is forbidden."""

    @property
    def is_cuda(self):
        return True

    def item(self):  # noqa: D401
        raise AssertionError("poll_bad_positions must not call .item() (host sync)")


class _Ev:
    done = False

    def record(self):
        pass

    def query(self):
        return _Ev.done


def test_poll_bad_positions_reads_at_the_next_poll_without_a_sync(monkeypatch, caplog):
    import contextlib
    import logging

    from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as fq

    flag = torch.Tensor._make_subclass(_DevFlag, torch.tensor([5], dtype=torch.int32))
    monkeypatch.setattr(fq, "_BAD_POS_FLAGS", {("cuda", 0): flag})
    monkeypatch.setattr(fq, "_BAD_POS_SAID", [0])
    monkeypatch.setattr(fq, "_BAD_POS_ASYNC", {"pin": torch.zeros(4, dtype=torch.int32), "events": None, "n": 0, "where": ""})
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    _Ev.done = False
    caplog.set_level(logging.ERROR)

    assert fq.poll_bad_positions(where="w1") == 0            # nothing due yet: the read is QUEUED (copy + zero in stream order)
    assert int(flag[0]) == 0 and int(fq._BAD_POS_ASYNC["pin"][0]) == 5
    flag.add_(2)                                             # counts after the copy belong to the next window
    assert fq.poll_bad_positions(where="w2") is None         # the event is not done: no wait, no second read queued
    assert int(flag[0]) == 2
    _Ev.done = True
    assert fq.poll_bad_positions(where="w3") == 5            # read now, named with the window of the previous poll
    assert any("FORMHP-ROPE-BOUND 5" in r.getMessage() and "w1" in r.getMessage() for r in caplog.records)
    assert int(flag[0]) == 0 and int(fq._BAD_POS_ASYNC["pin"][0]) == 2
    assert fq.poll_bad_positions(where="w4") == 2
