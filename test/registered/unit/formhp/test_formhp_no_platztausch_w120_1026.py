"""Boot 1 26.10.: a Form B tier module (resident fraction 1.0 by design) died at W120
PdFlipPlatztauschBufferUnbuilt because the launcher still publishes the Form A slot-swap card. Form B has no
flip and no other group, so the refusal must not fire under FLLIPER_FORMHP -- and must still fire without it."""

from types import SimpleNamespace

import pytest

from flliper.srt.layers.moe import expert_map as em
from flliper.srt.layers.moe import expert_offload, expert_store

X100 = ("1.0,1.0,1.0", "1.0,1.0,1.0")


def _layer():
    return SimpleNamespace(num_local_experts=512, num_experts=512, layer_id=0, moe_tp_rank=0,
                           _expert_offload_fraction=1.0, _moe_offload_excluded=False)


@pytest.fixture
def card(monkeypatch):
    fr_p, fr_d = X100
    emap = em.build_nested(total=512, ratios=[183, 137, 168], fr_pp=[float(x) for x in fr_p.split(",")],
                           fr_tp=[float(x) for x in fr_d.split(",")], p_layer_stage=[0] * 29 + [1] * 11 + [2] * 8,
                           pad_tp=1)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    monkeypatch.setattr(expert_store, "expert_map", lambda: emap)


def test_form_a_still_refuses_the_plain_stack_under_the_card(monkeypatch, card):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    with pytest.raises(RuntimeError, match="W120 PdFlipPlatztauschBufferUnbuilt"):
        expert_offload._refuse_unbuilt_platztausch_buffer(_layer(), frac=1.0, why="fraction >= 1.0")


def test_form_b_keeps_the_plain_tier_stack(monkeypatch, card):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert expert_offload._refuse_unbuilt_platztausch_buffer(_layer(), frac=1.0, why="fraction >= 1.0") is None
