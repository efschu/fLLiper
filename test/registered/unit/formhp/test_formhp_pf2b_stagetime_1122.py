# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stagetime-1122: ONE block of a stage card per episode is timed step by step.

Z1B55 / Z1B57 (21.11.): a 3080 stage of 9 layers needs 8.7-8.9 s for one block of 2048 tokens (FORMHP-PF2B-STAGE ... compute_ms=26098.9 for 3 micro-batches,
eager=3 graphs=0) although every expert of its layers is resident in pool rows -- about 1 s a layer, 120 times the main line's 4 us per token and layer -- and no
line says which step of the layer takes it. ``formhp_pf2b_meta.layer_times`` shadows the layer's steps (LAYER_STEPS: methods on the instance, a submodule by a
pre- and a post-hook), closes each with the card's sync and sums the wall ms per step and per layer; the stage writes one FORMHP-PF2B-STAGE TIMES line for the
first block the finiteness probe does not take.

Pinned here, CPU only: the sums (per step, per layer, calls), methods AND submodules, everything taken away again -- also when the forward raises --, the line's
words, the switch.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import time

import pytest
import torch

from flliper.srt import formhp_pf2b_meta as MT


class _Layer(torch.nn.Module):
    def __init__(self, ms):
        super().__init__()
        self.ms = ms
        self.linear_attn = torch.nn.Identity()               # a submodule step
        self.calls = []

    def _prepare_qwen4_exp_attn(self, x):
        self.calls.append("prep")
        return x

    def _run_qwen4_exp_mlp(self, x):
        time.sleep(self.ms / 1e3)
        self.calls.append("mlp")
        return x + 1

    def forward(self, x):
        x = self._prepare_qwen4_exp_attn(x)
        x = self.linear_attn(x)
        return self._run_qwen4_exp_mlp(x)


def test_every_step_of_every_layer_is_timed_and_the_layers_are_as_they_were():
    layers = [_Layer(20), _Layer(40)]
    syncs = []
    x = torch.zeros(2)
    with MT.layer_times(layers, sync=lambda: syncs.append(1)) as t:
        for l in layers:
            x = l(x)
    assert torch.equal(x, torch.full((2,), 2.0))                                           # the forward's result is the forward's
    assert set(t["steps"]) == {"_prepare_qwen4_exp_attn", "linear_attn", "_run_qwen4_exp_mlp"}
    assert t["calls"] == {"_prepare_qwen4_exp_attn": 2, "linear_attn": 2, "_run_qwen4_exp_mlp": 2}
    assert len(syncs) == 6 + 2                                                             # a sync closes EVERY step and every whole layer
    assert 55 <= t["steps"]["_run_qwen4_exp_mlp"] <= 400 and t["steps"]["_prepare_qwen4_exp_attn"] < 20
    assert 15 <= t["layers"][0] <= 300 and t["layers"][1] > t["layers"][0]                # the slower layer is the slower layer
    assert abs(sum(t["layers"]) - sum(t["steps"].values())) < 1e-6
    # (39) the layer's WHOLE forward: at least its steps (the sync count above has the two whole-layer syncs on top)
    assert all(w >= s_ - 1e-6 for w, s_ in zip(t["whole"], t["layers"])) and t["whole"][1] > t["whole"][0]
    for l in layers:                                                                       # nothing left on the instances, no hook left
        assert "_prepare_qwen4_exp_attn" not in l.__dict__ and "_run_qwen4_exp_mlp" not in l.__dict__
        assert not l.linear_attn._forward_hooks and not l.linear_attn._forward_pre_hooks
    words = MT.times_words(t)
    assert words.startswith("steps(ms/calls) prepare_attn:") and " linear_attn:" in words and " run_mlp:" in words and "/2 " in words
    assert "per_layer_ms=[" in words and "stepped_ms=" in words and "whole_layer_ms=[" in words and "layers_ms=" in words
    t["run"].update(batch=1.25, attn_metadata=7000.0, model_forward=4000.5)
    t2 = dict(t, run=dict(t["run"], input_wait=11594.6))                  # (40) the wait for the stage before stands first, apart from the call's parts
    assert MT.times_words(t2).startswith("input_wait_ms=11594.6 batch_ms=1.")
    assert MT.times_words(t).startswith("batch_ms=1.2 attn_metadata_ms=7000.0 model_forward_ms=4000.5 steps(ms/calls) ") or \
        MT.times_words(t).startswith("batch_ms=1.3 attn_metadata_ms=7000.0 model_forward_ms=4000.5 steps(ms/calls) ")


def test_a_forward_that_raises_leaves_no_shadow_behind():
    layer = _Layer(1)

    def boom(x):
        raise RuntimeError("the block died")

    layer._run_qwen4_exp_mlp = boom                                # the instance's own override stays the instance's
    with pytest.raises(RuntimeError):
        with MT.layer_times([layer]) as t:
            layer(torch.zeros(1))
    assert t["calls"].get("_prepare_qwen4_exp_attn") == 1 and "_run_qwen4_exp_mlp" not in t["steps"]
    assert "_prepare_qwen4_exp_attn" not in layer.__dict__ and not layer.linear_attn._forward_hooks
    assert not layer._forward_hooks and not layer._forward_pre_hooks


def test_run_stage_times_its_three_parts(monkeypatch):
    """(39) batch (the ForwardBatch from the static metadata), attn_metadata (the backend's init_forward_metadata), model_forward -- each closed by the
    card's sync, summed into the dict the stage hands in; without a dict nothing is timed and nothing synced."""
    import contextlib
    import types

    calls = []
    backend = types.SimpleNamespace(init_forward_metadata=lambda fb: (time.sleep(0.03), calls.append("init"))[1])
    lm = types.SimpleNamespace(forward=lambda ids, pos, fb, _n, pp_proxy_tensors=None: (time.sleep(0.01), {"hidden_states": torch.ones(2)})[1])
    fb = types.SimpleNamespace(input_ids=None, positions=None)
    monkeypatch.setattr(MT, "forward_batch", lambda meta, mrope=False: fb)
    monkeypatch.setattr(MT, "pp_view", lambda *a, **k: contextlib.nullcontext())
    runner = types.SimpleNamespace(attn_backend=backend, model=None)
    syncs = []
    times = {}
    y = MT.run_stage(runner, object(), 0, 1, torch.zeros(2), first=False, last=False, layer_model=lm, times=times, sync=lambda: syncs.append(1))
    assert torch.equal(y, torch.ones(2)) and set(times) == {"batch", "attn_metadata", "model_forward"} and len(syncs) == 3
    assert times["attn_metadata"] >= 25 and 8 <= times["model_forward"] < times["attn_metadata"] + 200 and times["batch"] < 20
    n = len(syncs)
    MT.run_stage(runner, object(), 0, 1, torch.zeros(2), first=False, last=False, layer_model=lm)
    assert len(syncs) == n


def test_the_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_TIMES", raising=False)
    assert MT.stage_times_on()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_TIMES", "0")
    assert not MT.stage_times_on()


def test_the_stage_times_one_block_per_segment_and_never_the_probes_block():
    import inspect

    from flliper.srt import formhp_pf2b_stagesvc as SV

    src = inspect.getsource(SV._RealStage._block)
    assert "timed = probe is None and getattr(self.lm, \"layers\", None) is not None and self._times_due(sg)" in src and "MT.layer_times(" in src and "self._times_line(sg, blk, times, t_run)" in src
    assert '**({"times": times["run"], "sync": self._card_sync} if timed else {})' in src      # an untimed block calls run_stage as before
    assert src.index('times["run"]["input_wait"]') < src.index("t_run = time.perf_counter()")      # (40) the input's landing is paid BEFORE the call is timed
    fake = type("S", (), {})()
    sg = type("G", (), {"si": 3})()
    assert SV._RealStage._times_due(fake, sg) is True and SV._RealStage._times_due(fake, sg) is False     # once per segment
