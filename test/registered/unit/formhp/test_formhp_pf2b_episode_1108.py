"""formhp-pf2b-runner-1108 S1g part 4: a stage episode on a worker (formhp_pf2b_episode) -- shells filled from the host's tensors by MODULE PATH.

* the worker's model (shells at the stage layers) and the host's (real modules) have the same tree; after ``enter`` the worker's stage modules
  compute exactly what the host's compute (same tensors through the place swap); layers outside the stage stay shells;
* ``leave`` restores the shells and the cursor's range; the layer hooks (attention geometry) are entered and left once per layer;
* a host without the module, or a shell without a build, is refused by name.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from flliper.srt import form_a_construction as FA
from flliper.srt import formhp_pf2b_episode as EP
from flliper.srt import formhp_pf2b_shells as SH
from flliper.srt import formhp_worker_forward as WF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Layer(nn.Module):
    def __init__(self, i, worker):
        super().__init__()
        self.hooks = []

        def build():
            torch.manual_seed(100 + i)          # the host's weights differ from a fresh build: the copy must carry them
            return nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        if worker:
            self.mixer = SH.StageShell("linear_attn", f"model.layers.{i}.linear_attn", i, build=build)
        else:
            torch.manual_seed(i)
            self.mixer = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        self.experts = nn.Linear(4, 4)

    def pf2b_enter_stage(self):
        self.hooks.append("enter")

    def pf2b_leave_stage(self):
        self.hooks.append("leave")


def _model(worker):
    m = nn.Module()
    m.layers = nn.ModuleList([Layer(i, worker) for i in range(6)])
    return m


def test_stage_episode_fills_shells_from_the_host_and_restores():
    host, worker = _model(False), _model(True)
    cur = WF._Cursor(48)
    ep = EP.StageEpisode(worker, [2, 3, 4], cursor=cur)
    assert sorted(ep.paths) == ["layers.2.mixer", "layers.3.mixer", "layers.4.mixer"]
    w = {p: {k: v.detach().clone() for k, v in d.items()} for p, d in EP.collect_stage_weights(host, ep.paths).items()}
    assert ep.enter(w) == 3 and ep.active
    x = torch.randn(5, 4)
    for i in (2, 3, 4):
        assert torch.allclose(worker.layers[i].mixer(x), host.layers[i].mixer(x))
        assert worker.layers[i].hooks == ["enter"]
    assert isinstance(worker.layers[1].mixer, SH.StageShell) and isinstance(worker.layers[5].mixer, SH.StageShell)
    assert cur.next_layer == 2
    assert ep.leave() == 3 and not ep.active
    assert all(isinstance(worker.layers[i].mixer, SH.StageShell) for i in range(6))
    assert worker.layers[3].hooks == ["enter", "leave"] and cur.next_layer == 0


def test_refusals():
    host, worker = _model(False), _model(True)
    with pytest.raises(SH.StageWeightMismatch, match="no module"):
        EP.collect_stage_weights(host, ["layers.9.mixer"])
    worker.layers[2].mixer = SH.StageShell("linear_attn", "model.layers.2.linear_attn", 2)     # no build
    with pytest.raises(SH.StageWeightMismatch, match="no build"):
        EP.StageEpisode(worker, [2]).enter({})
    assert isinstance(FA.HostOnlyModule("x"), nn.Module)
