"""formhp-pf2b-runner-1108 S1f part 2: dense shells on worker ranks (formhp_pf2b_shells + form_a_construction.skip_on_worker).

* a stage kind of a decoder layer gets a StageShell, which IS a HostOnlyModule (no parameters, use raises) -- the boot is unchanged;
  embed / lm_head / the model-level mixer stay plain placeholders; experts / router are built; switch off -> plain placeholders;
* materialize swaps exactly the shells of the requested layers for the factory's modules, dematerialize puts the shells back (the weights
  go with the module).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from flliper.srt import form_a_construction as FA
from flliper.srt import formhp_pf2b_shells as SH
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(FA, "this_rank_is_form_a_worker", lambda: True)
    monkeypatch.delenv(SH.ENV, raising=False)


def test_skip_on_worker_gives_shells_for_stage_kinds(worker):
    a = FA.skip_on_worker("linear_attn", "model.layers.5.linear_attn")
    assert isinstance(a, SH.StageShell) and isinstance(a, FA.HostOnlyModule) and a.layer == 5 and a.kind == "linear_attn"
    assert sum(p.numel() for p in a.parameters()) == 0 and not list(a.buffers())
    with pytest.raises(FA.FormAHostOnlyModuleUsed):
        a(1)
    hc = FA.skip_on_worker("hyper_connection", "model.layers.47.hc.attn")
    assert isinstance(hc, SH.StageShell) and hc.layer == 47
    for kind, pre in (("embed_tokens", "model.embed_tokens"), ("hyper_connection", "hyper_connection_mixer"), ("lm_head", "lm_head")):
        ph = FA.skip_on_worker(kind, pre)
        assert type(ph) is FA.HostOnlyModule
    assert FA.skip_on_worker("experts", "model.layers.3.mlp.experts") is None


def test_switch_off_is_the_old_placeholder(worker, monkeypatch):
    monkeypatch.setenv(SH.ENV, "0")
    assert type(FA.skip_on_worker("linear_attn", "model.layers.5.linear_attn")) is FA.HostOnlyModule


class Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.linear_attn = SH.StageShell("linear_attn", f"model.layers.{i}.linear_attn", i)
        self.experts = nn.Linear(2, 2)


def test_materialize_and_dematerialize_by_layer():
    model = nn.Module()
    model.layers = nn.ModuleList([Layer(i) for i in range(6)])
    built = SH.materialize_shells(model, [2, 3], lambda kind, layer, prefix: nn.Linear(4, 4))
    assert sorted(k[0] for k in built) == [2, 3]
    assert isinstance(model.layers[2].linear_attn, nn.Linear) and isinstance(model.layers[1].linear_attn, SH.StageShell)
    assert SH.dematerialize_shells(model) == 2
    assert all(isinstance(model.layers[i].linear_attn, SH.StageShell) for i in range(6))
    assert all(isinstance(model.layers[i].experts, nn.Linear) for i in range(6))


def test_build_rides_the_shell_and_materialize_builds_for_real(worker):
    built = []

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            # a nested construction site: inside stage_build it must build, not shell
            ph = FA.skip_on_worker("o_proj", "model.layers.2.linear_attn.out_proj")
            self.out = ph if ph is not None else nn.Linear(3, 3)
            built.append(type(self.out).__name__)

    sh = FA.skip_on_worker("linear_attn", "model.layers.2.linear_attn", build=Inner)
    assert isinstance(sh, SH.StageShell) and sh.build is Inner and not built          # never called at boot
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    model.layers[2].linear_attn = sh
    assert isinstance(Inner().out, FA.HostOnlyModule)    # outside stage_build a worker shells the nested module
    with SH.stage_build():
        src = Inner()                                     # inside it builds for real (the host's geometry)
    built.clear()
    w = {"model.layers.2.linear_attn": {k: v.detach().clone() + 1.0 for k, v in src.state_dict().items()}}
    out = SH.materialize_shells(model, [2], weights=w)
    real = model.layers[2].linear_attn
    assert isinstance(real, Inner) and built == ["Linear"] and (2, "model.layers.2.linear_attn") in out
    assert all(torch.equal(real.state_dict()[k], v) for k, v in w["model.layers.2.linear_attn"].items())
    assert not SH.stage_building()


def test_swapped_weights_must_match_the_built_geometry():
    m = nn.Linear(4, 4)
    with pytest.raises(SH.StageWeightMismatch, match="weight"):
        SH.load_swapped(m, {"weight": torch.zeros(4, 2), "bias": torch.zeros(4)})
    with pytest.raises(SH.StageWeightMismatch, match="no tensor"):
        SH.load_swapped(m, {"weight": torch.zeros(4, 4)})


def test_host_geometry_of_a_qsa_layer_and_enter_leave(monkeypatch):
    """Uneven TP 1,0,0: the host (rank 0) owns every head, a worker none. A worker's layer carries width 0; while a stage runs it, the layer's
    attention geometry is the host's (the build closures construct the host's shard), and afterwards the worker's again."""
    import types

    from flliper.srt.models import qwen3_5 as Q

    monkeypatch.setattr(Q, "tp_plan_active", lambda tp: True)
    monkeypatch.setattr(Q, "tp_partition_size", lambda total, tp, rank, units, groups=None: total if rank == 0 else 0)
    monkeypatch.setattr(SH, "host_attn_rank", lambda: 0)
    layer = types.SimpleNamespace(attn_tp_size=3, total_num_heads=24, total_num_kv_heads=2, _attn_q_units=2, _attn_q_groups=None,
                                  _kv_replicated=False, head_dim=256, num_heads=0, num_kv_heads=0, attn_num_kv_heads=0, q_size=0, kv_size=0,
                                  _PF2B_GEOMETRY_ATTRS=Q.Qwen3_5AttentionDecoderLayer._PF2B_GEOMETRY_ATTRS)
    geo = Q.Qwen3_5AttentionDecoderLayer._pf2b_host_geometry(layer)
    assert geo == {"num_heads": 24, "num_kv_heads": 2, "attn_num_kv_heads": 2, "q_size": 24 * 256, "kv_size": 2 * 256}
    layer._pf2b_host_geometry = lambda: Q.Qwen3_5AttentionDecoderLayer._pf2b_host_geometry(layer)
    Q.Qwen3_5AttentionDecoderLayer.pf2b_enter_stage(layer)
    assert layer.num_heads == 24 and layer.q_size == 24 * 256
    Q.Qwen3_5AttentionDecoderLayer.pf2b_leave_stage(layer)
    assert layer.num_heads == 0 and layer.q_size == 0


def test_materialize_calls_the_layer_hooks_once():
    calls = []

    class L(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = SH.StageShell("self_attn", "model.layers.3.self_attn.qkv_proj", 3)
            self.o_proj = SH.StageShell("o_proj", "model.layers.3.self_attn.o_proj", 3)

        def pf2b_enter_stage(self):
            calls.append("enter")

        def pf2b_leave_stage(self):
            calls.append("leave")

    m = nn.Module()
    m.layers = nn.ModuleList([L()])
    SH.materialize_shells(m, [3], factory=lambda k, l, p: nn.Linear(2, 2))
    SH.dematerialize_shells(m)
    assert calls == ["enter", "leave"]
