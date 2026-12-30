# SPDX-License-Identifier: Apache-2.0
"""formhp-recpool-1102: the CXXLOOP recordings capture into their OWN pool (NF 230t: every sampling key's self-test failed with bonus32[j] == commit[2j]).

The cause (see formhp_round_record.py): the recording's tensors -- ``FormhpSegmentGraph._recorded`` clones the nested selector-accept graph's outputs INSIDE
the capture, ``commit_tail`` allocates its flat there -- were given dead intermediates of the earlier graphs of the SHARED pool, and the nested replays later in
the program (GDN commit, chained draft) overwrote them before the final copies. Pinned (CPU): the helper's pool lifecycle, the failure path (a fresh pool and a
counted retirement), the switch, that ``Recorder.__enter__`` / ``_begin_seg`` / ``_end_seg`` take the pool from it, the fingerprint's additions."""
from __future__ import annotations

import inspect
import os
import types

import torch

from flliper.srt.environ import envs
from flliper.srt.speculative import formhp_cxx_tail as ct
from flliper.srt.speculative import formhp_round_record as rr


def test_the_recording_pool_is_made_once_per_device_dropped_on_a_failed_capture_and_counted(monkeypatch):
    made = []
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (made.append(1), (7, len(made)))[1])
    monkeypatch.setattr(rr, "_REC_POOL", {})
    monkeypatch.setattr(rr, "_REC_RETIRED", {})
    h0 = rr.recording_pool(0)
    assert rr.recording_pool(0) == h0 and len(made) == 1                  # one pool per device, reused by every recording
    assert rr.recording_pool(1) != h0 and len(made) == 2
    base = rr.pool_retired(0)
    rr.drop_recording_pool(0, h0)                                         # a capture into it failed
    assert rr.pool_retired(0) == base + 1                                 # Q1 M1 (a recovery inside a recording that still returned) keeps working
    h1 = rr.recording_pool(0)
    assert h1 != h0 and len(made) == 3                                    # the next recording takes a fresh pool
    rr.drop_recording_pool(0, h0)                                         # a stale handle never drops the fresh one
    assert rr.recording_pool(0) == h1


def test_the_switch_defaults_on_and_zero_means_the_shared_pool(monkeypatch):
    assert rr.own_pool_on() is True and bool(envs.FLLIPER_FORMHP_CXXLOOP_OWN_POOL.get()) is True
    with envs.FLLIPER_FORMHP_CXXLOOP_OWN_POOL.override(False):
        assert rr.own_pool_on() is False


def test_the_recorder_captures_into_the_recording_pool_and_drops_it_on_a_failed_begin_or_end():
    enter = inspect.getsource(rr.Recorder._enter_gated)  # formhp-capgate-1103: the body behind the capture gate
    assert "recording_pool(dev) if self._own_pool else shared" in enter and "_TorchGraph._pool_for(dev, side)" in enter     # the gate stays
    for fn in (rr.Recorder._begin_seg, rr.Recorder._end_seg):
        src = inspect.getsource(fn)
        assert "drop_recording_pool(self._dev_index, self._pool)" in src and "_recover(" in src


def _worker(**over):
    t = lambda *n: torch.zeros(*n, dtype=torch.int64)    # noqa: E731
    m = types.SimpleNamespace(map=t(4), _free=t(4), _slot_global=t(4), _slot_tail=t(4), _slot_epoch=t(4), _counters=t(4))
    mr = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=t(4)), attn_backend=object(), token_to_kv_pool=None)
    w = types.SimpleNamespace(_solo_pool_mapper=m, model_runner=mr, draft_model_runner=mr, target_worker=types.SimpleNamespace(model_runner=mr),
                              _draft_block_tokens_buf=t(2, 8), _draft_verify_out_cache_loc_buf=t(2, 8), _draft_probs_buf=t(2, 2, 4),
                              _draft_block_ids_buf=t(2, 8), _solo_hs_buf=t(2, 4), _draft_block_positions_buf=t(2, 8), _draft_block_end_buf=t(2),
                              _accept_bonus_flats=[t(16), t(16)], _bonus_id_bufs=[], _out_tokens_bufs=[], _commit_lens_bufs=[], _new_seq_lens_bufs=[],
                              _accept_tail_targets=t(8), _accept_tail_mamba_bufs=[(t(2), t(2))])
    for k, v in over.items():
        setattr(w, k, v)
    return w


_LOGITS = types.SimpleNamespace(next_token_logits=torch.zeros(2, 4), hidden_states=torch.zeros(2, 4))


def _fp(w):
    tail = object.__new__(ct.CxxTail)
    tail.w = w
    tail._ctx_hidden_attr = lambda: "hidden_states"
    return tail._fingerprint(types.SimpleNamespace(logits_output=_LOGITS, on_publish=None))


def test_the_fingerprint_changes_with_every_member_of_the_two_reallocation_groups():
    w = _worker()
    base = _fp(w)
    assert _fp(w) == base
    for name, new in (("_draft_block_positions_buf", torch.zeros(4, 8, dtype=torch.int64)), ("_draft_block_end_buf", torch.zeros(4)),
                      ("_accept_tail_targets", torch.zeros(16, dtype=torch.int64)),
                      ("_accept_tail_mamba_bufs", [(torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int64))]),
                      ("_draft_block_ids_buf", torch.zeros(4, 8, dtype=torch.int64)), ("_solo_hs_buf", torch.zeros(4, 4)),
                      ("_accept_bonus_flats", [torch.zeros(32, dtype=torch.int32), torch.zeros(32, dtype=torch.int32)])):
        w2 = _worker(**{name: new})
        assert _fp(w2) != base, name


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-cxxpool-1102: the recording pool is anchored (230v / 230w: capture_begin on a drained pool id asserts use_count > 0)
# ---------------------------------------------------------------------------------------------------------------------------
class _Side:
    device = torch.device("cpu")


def _anchor_world(monkeypatch):
    import contextlib

    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

    captured = []
    monkeypatch.setattr(rr, "_REC_POOL", {})
    monkeypatch.setattr(rr, "_REC_RETIRED", {})
    monkeypatch.setattr(rr, "_REC_ANCHOR", {})
    monkeypatch.setattr(_TorchGraph, "_streams", {0: _Side()})
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: types.SimpleNamespace(tag="anchor"))
    n = [0]
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (n.__setitem__(0, n[0] + 1), (7, n[0]))[1])
    monkeypatch.setattr(_TorchGraph, "_capture_on", staticmethod(lambda g, dev, pool, fn: captured.append((dev, tuple(pool), fn))))
    return captured


def test_the_recording_pool_gets_one_anchor_graph_per_pool_handle(monkeypatch):
    captured = _anchor_world(monkeypatch)
    h = rr.recording_pool(0)
    assert rr.anchor_recording_pool(0, h) is True
    assert captured == [(0, tuple(h), captured[0][2])] and callable(captured[0][2])      # one tiny capture into THAT pool
    assert rr.anchor_recording_pool(0, h) is False and len(captured) == 1                # held: no second anchor
    assert tuple(rr._REC_ANCHOR[0][2]) == tuple(h)


def test_a_dropped_pool_releases_its_anchor_and_the_fresh_pool_is_anchored_again(monkeypatch):
    captured = _anchor_world(monkeypatch)
    h0 = rr.recording_pool(0)
    rr.anchor_recording_pool(0, h0)
    rr.drop_recording_pool(0, h0)                                  # a failed capture retired the pool
    assert 0 not in rr._REC_ANCHOR
    h1 = rr.recording_pool(0)
    assert h1 != h0 and rr.anchor_recording_pool(0, h1) is True and len(captured) == 2
    rr.drop_recording_pool(0, h0)                                  # a stale handle never releases the fresh pool's anchor
    assert 0 in rr._REC_ANCHOR


def test_a_failed_anchor_capture_is_counted_dropped_and_reraised(monkeypatch):
    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

    _anchor_world(monkeypatch)

    def boom(g, dev, pool, fn):
        raise RuntimeError("capture_begin failed")

    monkeypatch.setattr(_TorchGraph, "_capture_on", staticmethod(boom))
    h = rr.recording_pool(0)
    base = rr.pool_retired(0)
    try:
        rr.anchor_recording_pool(0, h)
        raise AssertionError("must re-raise")
    except RuntimeError as e:
        assert "capture_begin failed" in str(e)
    assert 0 not in rr._REC_ANCHOR and 0 not in rr._REC_POOL and rr.pool_retired(0) == base + 1


def test_the_recorder_anchors_the_pool_before_its_first_segment():
    enter = inspect.getsource(rr.Recorder._enter_gated)  # formhp-capgate-1103: the body behind the capture gate
    i_pool = enter.index("recording_pool(dev) if self._own_pool else shared")
    i_anchor = enter.index("anchor_recording_pool(dev, self._pool)")
    assert i_pool < i_anchor < enter.index("self._stream_ctx = torch.cuda.stream(side)") < enter.index("self._begin_seg()")
    assert "if self._own_pool:" in enter[i_pool:i_anchor + 60]            # the shared-pool switch (OWN_POOL=0) takes no extra anchor


def test_the_shared_pool_anchor_this_copies_stays_in_pool_for():
    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

    src = inspect.getsource(_TorchGraph._pool_for)
    assert "anchor = torch.cuda.CUDAGraph()" in src and "_capture_on(anchor, dev, pool, buf.zero_)" in src
