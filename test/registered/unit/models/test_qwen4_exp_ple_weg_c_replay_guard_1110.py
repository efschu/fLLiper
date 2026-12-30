"""formhp-plegate-weg-c-1110: "Weg C" of xid13-swaplink-1110 -- a graph replay whose PLE gate is NOT armed gathers every row through HMM from the cold table
(Xid 13, gpucore.788 / .789 / .1286 / .958). Closed at the replay: ``DecodeCudaGraphRunner.execute`` calls ``post_replay_hook.before`` right before
``backend.replay`` (the event), which makes the pages of an un-armed replay resident (``warm_unarmed_replay``), for every caller of the decode graph.

Pinned: the armed host mirror (arm_gate / disarm_gate), the guard (warms exactly the un-armed stagers with the ``[history | input ids]`` hash, dead stagers
too, skips armed / idle / capture / draft / no-stager / foreign shapes, never raises), the dead-stage sentinel of ``begin_ple_verify_stage`` (named, never
finished, the RUN refuses ``ple_dead``), ``post_replay_hook.before`` (lookup only when the stager module is loaded) and the wiring in the runner (the guard
sits before the replay, not for a recording / the draft runner). Mutant "Weg C unprotected" = the runner call removed -> the wiring test is red."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib
import sys
import types
from unittest import mock

import pytest
import torch

from flliper.srt.model_executor.runner import post_replay_hook as prh
from flliper.srt.models import qwen4_exp_ple_decode_pread as m
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(m.__file__).resolve().parents[1]


def _params() -> m.PleHashParamsPy:
    return m.PleHashParamsPy(
        multipliers=(3, 5, 7), head_vocab_sizes=tuple([13] * 4), head_offsets=(0, 13, 26, 39), heads_per_ngram=2, ngram_size=3, eos_token_id=-1,
    )


class _St:
    def __init__(self, armed=False, active=True):
        self.round_armed = armed
        self.active = active
        self._table = types.SimpleNamespace(tag="t")
        self._vocab = (0, 52)

    def params(self):
        return _params()


def _model_with(stagers):
    mods = [types.SimpleNamespace(_decode_stager=s) for s in stagers]
    return types.SimpleNamespace(modules=lambda: iter(mods))


def _runner(stagers, hist_cols=2):
    pool = types.SimpleNamespace(
        get_mamba_indices=lambda rows: rows, get_ngram_context=lambda idx: torch.arange(int(idx.numel()) * hist_cols).reshape(-1, hist_cols) + 100)
    return types.SimpleNamespace(model=_model_with(stagers), req_to_token_pool=pool)


def _fb(bs=2, width=3, idle=False):
    return types.SimpleNamespace(
        req_pool_indices=torch.arange(bs), input_ids=torch.arange(bs * width) + 1,
        forward_mode=types.SimpleNamespace(is_idle=lambda: idle))


@pytest.fixture(autouse=True)
def _live(monkeypatch):
    m._MODEL_EMBEDDINGS.clear()
    monkeypatch.setattr(m, "_LIVE_STAGERS", 1)
    m._UNARMED.update(rounds=0, warmed=0, failed=0, last_log=0.0)
    yield
    m._MODEL_EMBEDDINGS.clear()


def _spy():
    calls = []
    return calls, mock.patch.object(m, "_warm_declined_round", side_effect=lambda sts, ctx: calls.append((list(sts), ctx.clone())))


# ---- the armed mirror -----------------------------------------------------------------------------------------------------------------


def test_arm_and_disarm_flip_the_host_mirror():
    expect = torch.full((1,), -1, dtype=torch.int64)
    obj = types.SimpleNamespace(_gate_dev={"cpu": (expect, None, None, None)}, _round_armed=False)
    m.PleDecodeStager.arm_gate(obj, 7)
    assert obj._round_armed is True and int(expect.item()) == 7
    m.PleDecodeStager.disarm_gate(obj)
    assert obj._round_armed is False and int(expect.item()) == -1
    assert m.PleDecodeStager.round_armed.fget(obj) is False


# ---- the guard ------------------------------------------------------------------------------------------------------------------------


def test_unarmed_replay_warms_the_unarmed_stagers_with_history_and_input_ids():
    armed, bare, dead = _St(armed=True), _St(), _St(active=False)
    calls, p = _spy()
    with p:
        assert m.warm_unarmed_replay(_runner([armed, bare, dead]), _fb(2, 3)) is True
    assert len(calls) == 1
    stagers, ctx = calls[0]
    assert stagers == [bare, dead] and armed not in stagers  # a dead stage gathers un-armed too
    assert ctx.shape == (2, 2 + 3) and ctx[0, :2].tolist() == [100, 101] and ctx[1, 2:].tolist() == [4, 5, 6]


def test_armed_round_costs_nothing():
    calls, p = _spy()
    with p:
        assert m.warm_unarmed_replay(_runner([_St(armed=True)]), _fb()) is False
    assert calls == []


@pytest.mark.parametrize("why", ["no_live", "idle", "capture", "no_stager", "no_pool", "bad_shape", "empty"])
def test_guard_skips(why, monkeypatch):
    calls, p = _spy()
    runner, fb = _runner([_St()]), _fb()
    if why == "no_live":
        monkeypatch.setattr(m, "_LIVE_STAGERS", 0)
    elif why == "idle":
        fb = _fb(idle=True)
    elif why == "capture":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif why == "no_stager":
        runner = _runner([])
    elif why == "no_pool":
        runner.req_to_token_pool = None
    elif why == "bad_shape":
        fb.input_ids = torch.arange(5)  # 5 ids for 2 requests
    elif why == "empty":
        fb.input_ids = torch.zeros(0, dtype=torch.int64)
    with p:
        assert m.warm_unarmed_replay(runner, fb) is False
    assert calls == []


def test_guard_never_raises(caplog):
    runner = _runner([_St()])
    runner.req_to_token_pool.get_ngram_context = mock.Mock(side_effect=RuntimeError("boom"))
    with caplog.at_level("WARNING", logger=m.logger.name):
        assert m.warm_unarmed_replay(runner, _fb()) is False
    assert any("replay guard failed" in r.getMessage() and "boom" in r.getMessage() for r in caplog.records)


def test_guard_ends_in_warm_rows_with_the_stage_hash():
    st = _St()
    got = []
    with mock.patch("flliper.srt.formhp_ple_resident.warm_needed", return_value=True), \
            mock.patch("flliper.srt.formhp_ple_resident.warm_rows", side_effect=lambda t, ids, **k: got.append((t, list(ids), k))):
        assert m.warm_unarmed_replay(_runner([st]), _fb(2, 3)) is True
    t, ids, k = got[0]
    ctx = [[100, 101, 1, 2, 3], [102, 103, 4, 5, 6]]
    assert t is st._table and ids == m.ple_verify_row_ids(ctx, _params()) and k == {"vocab_start": 0, "vocab_end": 52}


# ---- the dead-stage sentinel ----------------------------------------------------------------------------------------------------------


class _Batch:
    def __init__(self, idle=False):
        self.forward_mode = types.SimpleNamespace(is_idle=lambda: idle)


def test_begin_names_a_dead_stage_and_none_without_stagers():
    vi = types.SimpleNamespace(draft_token=None, draft_token_num=0)
    pool = types.SimpleNamespace(get_ngram_context=None, get_mamba_indices=None)
    dead = _model_with([_St(active=False)])
    stage = m.begin_ple_verify_stage(dead, pool, _Batch(), vi)
    assert stage is not None and stage.dead and stage.stagers == () and not stage.autonomous and stage.seq == -1
    assert m.begin_ple_verify_stage(dead, pool, _Batch(idle=True), vi) is None
    assert m.begin_ple_verify_stage(_model_with([]), pool, _Batch(), vi) is None


def test_dead_stage_is_never_finished_armed_or_gated():
    stage = m.PleVerifyStage((), None, None, -1, False, True)
    assert m.finish_ple_verify_stage(stage) == 0.0
    assert m.ple_stage_is_gated(stage) is False
    assert m.arm_ple_verify_gate(stage) is stage
    m.disarm_ple_verify_gate(stage)  # seq -1: nothing


def test_the_run_refuses_a_dead_stage_by_name():
    from flliper.srt.speculative import formhp_df_full as dff

    stub = types.SimpleNamespace(_no=lambda why: why)
    refusal = dff.DfFull.refusal if hasattr(dff, "DfFull") else None
    if refusal is None:  # the class name differs: find the one owning ``refusal``
        refusal = next(v.refusal for v in vars(dff).values() if isinstance(v, type) and "refusal" in vars(v))
    batch = types.SimpleNamespace()
    dead = types.SimpleNamespace(autonomous=False, dead=True)
    host = types.SimpleNamespace(autonomous=False)
    auto = types.SimpleNamespace(autonomous=True)
    assert refusal(stub, batch, ple_stage=dead) == "ple_dead"
    assert refusal(stub, batch, ple_stage=host) == "ple_host"
    assert refusal(stub, batch, ple_stage=auto) is None


# ---- post_replay_hook.before ----------------------------------------------------------------------------------------------------------


def test_before_is_a_lookup_without_the_stager_module(monkeypatch):
    monkeypatch.delitem(sys.modules, prh._PLE_MODULE, raising=False)
    prh.before(object(), object())  # nothing loaded: no error, no import


def test_before_calls_the_guard_when_the_module_is_loaded(monkeypatch):
    seen = []
    fake = types.SimpleNamespace(warm_unarmed_replay=lambda o, fb: seen.append((o, fb)))
    monkeypatch.setitem(sys.modules, prh._PLE_MODULE, fake)
    o, fb = object(), object()
    prh.before(o, fb)
    assert seen == [(o, fb)]


# ---- the wiring (mutant: "Weg C unprotected" = this call removed) ----------------------------------------------------------------------


def test_runner_calls_the_guard_right_before_the_replay_and_not_for_a_recording_or_the_draft():
    src = (SRT / "model_executor" / "runner" / "decode_cuda_graph_runner.py").read_text()
    call = "post_replay_hook.before(self.model_runner, forward_batch)"
    rep = "output = self.backend.replay(self._replay_graph_key, forward_batch)"
    assert src.count(call) == 1 and src.count(rep) == 1
    i, j = src.index(call), src.index(rep)
    assert i < j and j - i < 400
    cond = src[src.rindex("\n", 0, src.rindex("if ", 0, i)) : i]
    assert "_cxx_rec is None" in cond and "not self.model_runner.is_draft_model_runner" in cond


def test_the_stage_module_exports_the_guard_the_hook_looks_up():
    assert callable(m.warm_unarmed_replay) and "warm_unarmed_replay" in m.__all__
    assert prh._PLE_MODULE == m.__name__
