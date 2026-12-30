# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER: the host's place-swap builder (formhp_pf2b_swapbuild) registered at construction.

Pinned (CPU, a toy tier map / lanes / model):
  * register_from_construct registers the builder with formhp_pf2b_exec and names missing ingredients;
  * build() gives a PlaceSwap for a toy plan: arenas from the lanes' layouts + the live map, the 5090's FREE rows (no row a live host
    expert uses; capped by the household's host grant), the dense sources = the host's stage-site modules of the 3080 layers;
  * a plan on the 5090 alone -> None (no move); a V100 segment / a missing ingredient -> XferRefused by name (exec: today's path);
  * skip_on_worker on the host notes the stage sites.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types

import numpy as np
import pytest
import torch
from torch import nn

from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_swapbuild as SB
from flliper.srt import formhp_pf2b_xfer as X

L, E = 2, 9


class Map:
    def __init__(self):
        self.tier = np.array([[e % 3 for e in range(E)] for _ in range(L)])
        self.slot = np.array([[e // 3 for e in range(E)] for _ in range(L)])

    def host_tables(self):
        return torch.from_numpy(self.tier), torch.from_numpy(self.slot), None


class Lanes:
    direct = True
    layouts = {s: {l: {"w13": (64, 8), "w2": (32, 8)} for l in range(L)} for s in (0, 1)}

    FIELD_OFF = {"w13": 0, "w2": 4096}          # the born allocation: fields 4-KiB aligned, w13 first

    def ptr(self, seat, layer, field, slot):
        per = self.layouts[seat][layer][field][0]
        return 0x100000 * (seat + 1) + 0x10000 * layer + self.FIELD_OFF[field] + slot * per


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module() for _ in range(L)])
        for l in range(L):
            self.model.layers[l].self_attn = nn.Linear(4, 4, bias=False)


def _register(lanes=True):
    SB.reset_for_tests()
    for l in range(L):
        SB.note_host_site("self_attn", f"model.layers.{l}.self_attn")
    blocks = [(l, types.SimpleNamespace(experts=types.SimpleNamespace(named_parameters=lambda: [("w", torch.zeros(6, 2))]))) for l in range(L)]
    return SB.register_from_construct(lanes=Lanes() if lanes else None, control=object(), live_map=Map(), driver=None, model=Model(),
                                      moe_blocks=blocks, tp_world=3, host_blocks={0: "b0", 1: "b1"} if lanes else None)


def _plan(*segs):
    return types.SimpleNamespace(stages=[types.SimpleNamespace(card=c, l0=a, l1=b) for c, a, b in segs])


def test_registered_and_builds_a_place_swap():
    assert _register() == "" and EX._SWAP_BUILDER["fn"] is SB.build
    booking = types.SimpleNamespace(grants={0: types.SimpleNamespace(lend_slots=2)})
    sw = SB.build(_plan(("5090", 0, 1), ("3080a", 1, 2)), booking, None)
    assert isinstance(sw, X.PlaceSwap) and sw.state == "read"
    keys = {d.key for d in sw.plan.dense}
    assert keys == {"model.layers.1.self_attn/weight"} and all(d.card == 1 for d in sw.plan.dense)
    for d in sw.plan.dense:                                       # the REAL offset in the born allocation (the manifest's byte_off)
        assert d.field_off == Lanes.FIELD_OFF[d.field] and d.field_off <= d.byte_off < d.field_off + 64 * 8 + 32 * 8
    used = {(l, int(s)) for l in range(L) for e, s in enumerate(Map().slot[l]) if e % 3 == 0}
    assert all((l, r) not in used for l, rows in sw.plan.host_rows.items() for r in rows)          # never a live host row
    assert all(len(r) <= 2 for r in sw.plan.host_rows.values())                                   # the household's cap
    sw.ops.pool.shutdown()
    assert SB.build(_plan(("5090", 0, 2)), None, None) is None


def test_named_refusals():
    _register()
    with pytest.raises(X.XferRefused, match="V100 weights"):                 # F6: a weights job now -- here the toy has no decoder loop
        SB.build(_plan(("5090", 0, 1), ("v100a", 1, 2)), None, None)
    why = _register(lanes=False)
    assert "lanes" in why and "host_blocks" in why
    with pytest.raises(X.XferRefused, match="ingredient 'lanes'"):
        SB.build(_plan(("5090", 0, 1), ("3080b", 1, 2)), None, None)
    SB.reset_for_tests()
    with pytest.raises(X.XferRefused):
        SB.build(_plan(("5090", 0, 1), ("3080a", 1, 2)), None, None)


def test_skip_on_worker_notes_host_sites(monkeypatch):
    from flliper.srt import form_a_construction as FAC

    SB.reset_for_tests()
    monkeypatch.setattr(FAC, "this_rank_is_form_a_worker", lambda: False)
    assert FAC.skip_on_worker("self_attn", "model.layers.7.self_attn") is None
    assert FAC.skip_on_worker("vision", "model.visual") is None
    assert SB.HOST_STAGE_SITES == {"model.layers.7.self_attn": "self_attn"}
