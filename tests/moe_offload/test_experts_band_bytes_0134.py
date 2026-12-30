"""second half: the expert BYTES under their band tags.

The finding that forced this file stands in the metal log fnFL2w62:

    PDFLIP-XCHG-COVER rank=0 tag=weights_1 planned_mib=226.4 ... (THREE layers)

The experts of ONE layer are a multiple of that. The exchange builds its
inventory from `named_parameters` / `named_buffers` / `vars(module)`; the
presplit replaces the expert parameter with a 0-row placeholder and
puts the bytes into a DICT that `walk_live_tensors`, per its own docstring,
does not find. The flip transported dense and attention -- and ZERO
expert bytes.
"""
import torch

import pytest

from flliper.srt.layers.moe.expert_offload import (
    expert_band_slot_ranges,
    publish_expert_bands,
)
from flliper.srt.managers import pdflip_memory_saver as m
from flliper.srt.pdflip.weight_exchange import tag_of_parameter_name, walk_live_tensors


@pytest.fixture
def band_env(monkeypatch):
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_LAYERS, "3")
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_COUNT, "16")
    monkeypatch.setenv(m.EXPERT_BAND_ENV_SIZE, "16")
    monkeypatch.setenv(m.EXPERT_BAND_ENV_COUNT, "32")


def test_without_env_nothing_is_published(monkeypatch):
    monkeypatch.delenv(m.EXPERT_BAND_ENV_SIZE, raising=False)
    monkeypatch.delenv(m.EXPERT_BAND_ENV_COUNT, raising=False)
    assert expert_band_slot_ranges(list(range(64))) == []
    layer = torch.nn.Module()
    assert publish_expert_bands(layer, "w13_weight_packed", torch.zeros(64, 4), range(64)) == 0
    assert not [k for k in vars(layer) if "eband" in k]


def test_ranges_are_consecutive_and_complete(band_env):
    # 512 experts, every fourth resident -> 128 slots, 32 bands of 16 ids each
    ids = list(range(0, 512, 4))
    ranges = expert_band_slot_ranges(ids)
    assert len(ranges) == 32, "each band holds 4 of the 16 Ids here"
    for band, s0, s1 in ranges:
        assert s1 > s0
        for slot in range(s0, s1):
            assert band * 16 <= ids[slot] < (band + 1) * 16, (band, slot, ids[slot])
    # Every slot belongs to EXACTLY one band -- no gap, no overlap.
    occupied_rows = [s for _, s0, s1 in ranges for s in range(s0, s1)]
    assert occupied_rows == list(range(len(ids)))


def test_empty_bands_are_dropped(band_env):
    # Only the first 20 ids resident: bands 2..31 hold nothing.
    ranges = expert_band_slot_ranges(list(range(20)))
    assert [b for b, _, _ in ranges] == [0, 1]
    # An empty band would be a 0-byte tensor, which build_plan as parameter
    # without descriptor sees -> W74 PdFlipXchgSourceMissing.
    assert all(s1 > s0 for _, s0, s1 in ranges)


def test_unsorted_is_refused_not_guessed(band_env):
    with pytest.raises(ValueError, match="not sorted"):
        expert_band_slot_ranges([5, 3, 9])


def test_bands_are_views_on_same_memory(band_env):
    buf = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)
    layer = torch.nn.Module()
    n = publish_expert_bands(layer, "w13_weight_packed", buf, list(range(0, 512, 4)))
    assert n == 32
    t0 = getattr(layer, m.expert_band_attr_name(0, "w13_weight_packed"))
    assert t0.data_ptr() == buf.data_ptr(), "a band is a VIEW, no copy"
    assert t0.shape == (4, 4)
    buf[0, 0] = -1.0
    assert t0[0, 0] == -1.0
    # and the sum of the bands is exactly the residency, no byte doubled
    total = sum(
        getattr(layer, m.expert_band_attr_name(b, "w13_weight_packed")).shape[0]
        for b in range(32)
    )
    assert total == 128


def test_walk_sees_bands_with_their_tag(band_env):
    """The whole seam in one pass: publication -> named_modules -> tag."""
    experts = torch.nn.Module()
    mlp = torch.nn.Module(); mlp.experts = experts
    layer7 = torch.nn.Module(); layer7.mlp = mlp
    layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(7)] + [layer7])
    model = torch.nn.Module(); model.layers = layers
    root = torch.nn.Module(); root.model = model

    buf = torch.zeros(128, 4)
    publish_expert_bands(experts, "w13_weight_packed", buf, list(range(0, 512, 4)))

    hit = {
        t.name: t.tag for t in walk_live_tensors(root) if "eband" in t.name
    }
    assert len(hit) == 32, f"the walk found {len(hit)} bands"
    name = "model.layers.7.mlp.experts.pdflip_eband3_w13_weight_packed"
    assert name in hit, sorted(hit)[:3]
    # Layer 7 -> Chunk 7//3 = 2; Band 3
    assert hit[name] == "weights_2_e3"
    # and EVERY found tag is in the family -- otherwise W74 in the plan
    family = set(m.weights_family_tags())
    for nm, tag in hit.items():
        assert tag in family, (nm, tag)


def test_without_band_env_same_name_has_chunk_tag(monkeypatch):
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_LAYERS, "3")
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_COUNT, "16")
    monkeypatch.delenv(m.EXPERT_BAND_ENV_SIZE, raising=False)
    monkeypatch.delenv(m.EXPERT_BAND_ENV_COUNT, raising=False)
    n = "model.layers.7.mlp.experts.pdflip_eband3_w13_weight_packed"
    assert tag_of_parameter_name(n) == "weights_2", (
        "without band splitting a name with marker must deliver the chunk tag -- "
        "otherwise it carries a tag that the family does not count"
    )


def test_plan_yields_ranges_that_hold(band_env):
    """Over the real plan, not over a handmade list.

    With one pinned expert, `resident_ids` used to be `pinned + rest`,
    thus NOT sorted -- and an expert band would then not have been a consecutive
    slot range. The test runs the path that the presplit runs.
    """
    from flliper.srt.layers.moe.expert_offload import plan_load_time_staging

    E = 512
    plan = plan_load_time_staging(E, fraction=0.25, pinned_experts=(E - 1, 300))
    assert plan is not None
    # The refusal would fire here, were the plan unsorted.
    ranges = expert_band_slot_ranges(plan.resident_ids)
    ids = list(plan.resident_ids)
    assert ranges, "not a single band -- is the residency empty?"
    for band, s0, s1 in ranges:
        for slot in range(s0, s1):
            assert band * 16 <= ids[slot] < (band + 1) * 16, (band, ids[slot])
    occupied_rows = [s for _, s0, s1 in ranges for s in range(s0, s1)]
    assert occupied_rows == list(range(len(ids))), "each resident slot belongs to exactly one band"
    assert E - 1 in ids and 300 in ids, "the pinned ones stay resident"
