"""An expert band is a layer band, cut more finely.

The 27B flip moves whole layers over chunk tags (`weights_<n>`) and
pauses/resumes them per tag.
This file holds firm that the finer tag is carried along in
EVERY seam that already knows the coarser one -- and that without the env
it changes NOTHING.

The four seams, each with its own kind of death if it is missing:
  * `is_weights_chunk_tag`      -> otherwise W74 PdFlipXchgSourceMissing per tensor
  * `chunk_tag_cards`           -> otherwise `missing` branch, identity order
  * `weights_family_tags`       -> otherwise no wave knows the tag
  * `derive_waves`              -> otherwise one wave PER BAND (measured price
                                   +25,8..+36,8 % per DESIGN §1.2)
"""
import os

import pytest

from flliper.srt.managers import pdflip_memory_saver as m
from flliper.srt.pdflip.weight_exchange import derive_waves


@pytest.fixture
def chunks(monkeypatch):
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_LAYERS, "3")
    monkeypatch.setenv(m.WEIGHT_CHUNK_ENV_COUNT, "4")
    monkeypatch.delenv(m.EXPERT_BAND_ENV_SIZE, raising=False)
    monkeypatch.delenv(m.EXPERT_BAND_ENV_COUNT, raising=False)


@pytest.fixture
def band_set(chunks, monkeypatch):
    monkeypatch.setenv(m.EXPERT_BAND_ENV_SIZE, "64")
    monkeypatch.setenv(m.EXPERT_BAND_ENV_COUNT, "8")


# --- without the env NOTHING changes -------------------------------------

def test_without_env_all_as_before(chunks):
    assert m.weights_family_tags() == [
        "weights_0", "weights_1", "weights_2", "weights_3", "weights"
    ]
    assert m.weight_chunk_tag(7) == "weights_2"
    assert m.weight_chunk_tag(7, 200) == "weights_2", (
        "without band splitting an expert_id must deliver the layer tag -- otherwise "
        "every caller who passes it on carries a tag that the "
        "doesn't know family"
    )
    assert m.expert_band_geometry() == (0, 0)


def test_half_geometry_is_off_not_guessed(chunks, monkeypatch):
    # Only the width, without the count: a writer without a reader. The tags
    # would arise, but weights_family_tags never listed them -> W74.
    monkeypatch.setenv(m.EXPERT_BAND_ENV_SIZE, "64")
    assert m.expert_band_geometry() == (0, 0)
    assert m.weight_chunk_tag(7, 200) == "weights_2"
    monkeypatch.delenv(m.EXPERT_BAND_ENV_SIZE)
    monkeypatch.setenv(m.EXPERT_BAND_ENV_COUNT, "8")
    assert m.expert_band_geometry() == (0, 0)
    assert m.weight_chunk_tag(7, 200) == "weights_2"


# --- the day itself --------------------------------------------------------

def test_band_tag_is_built(band_set):
    assert m.weight_chunk_tag(7, 200) == "weights_2_e3"   # 200 // 64 == 3
    assert m.weight_chunk_tag(7) == "weights_2"           # the rest of the layer
    assert m.weight_chunk_tag(0, 0) == "weights_0_e0"


def test_id_past_last_band_is_clamped(band_set):
    # 8 bands of 64 = 512; an id above that may not invent a tag, which
    # does not enumerate the family -- that would be W74 on the first flip.
    assert m.weight_chunk_tag(7, 9999) == "weights_2_e7"
    assert m.weight_chunk_tag(7, 9999) in m.weights_family_tags()


# --- Seam 1: the predicates ------------------------------------------------

def test_band_is_chunk_and_family(band_set):
    assert m.is_weights_chunk_tag("weights_2_e3")
    assert m.is_weights_family_tag("weights_2_e3")
    assert m.chunk_of_band_tag("weights_2_e3") == "weights_2"
    assert m.expert_band_of_tag("weights_2_e3") == 3
    assert m.chunk_of_band_tag("weights_2") == "weights_2"
    assert m.expert_band_of_tag("weights_2") is None


def test_prefix_test_stays_forbidden(band_set):
    # The class for which the integer predicate was written in the first place:
    # weights_draft shares the prefix and does NOT belong to the chunk family.
    assert not m.is_weights_chunk_tag("weights_draft")
    assert not m.is_weights_chunk_tag("weights_2_ex")
    assert not m.is_weights_chunk_tag("weights_2_e")
    assert not m.is_weights_chunk_tag("weights_2_e3_x")
    assert m.chunk_of_band_tag("weights_draft") is None


# --- Naht 2: die Kartenzuordnung ------------------------------------------

def test_band_inherits_card_of_its_chunk(band_set):
    cards = m.chunk_tag_cards([6, 3, 3], 3, 4, [0, 1, 2])
    for tag, cs in cards.items():
        chunk = m.chunk_of_band_tag(tag)
        assert cs == cards[chunk], f"{tag} lies on {cs}, its chunk on {cards[chunk]}"
    assert "weights_0_e7" in cards, (
        "without a card entry interleave_pause_order takes the missing branch "
        "and EVERY flip falls back to the identity order"
    )


# --- Seam 3: the family ---------------------------------------------------

def test_family_has_every_band_and_base_stays_last(band_set):
    tags = m.weights_family_tags()
    assert tags[-1] == m.GPU_MEMORY_TYPE_WEIGHTS, (
        "derive_waves reads tags[-1] as the base tag, which the last wave "
        "closes -- a band there would make HIM the base"
    )
    for k in range(4):
        for b in range(8):
            assert f"weights_{k}_e{b}" in tags
        assert f"weights_{k}" in tags
        # Bands BEFORE their chunk: the order is the release order.
        assert tags.index(f"weights_{k}_e7") < tags.index(f"weights_{k}")
    assert len(tags) == 4 * 9 + 1


def test_every_built_tag_is_in_the_family(band_set):
    tags = set(m.weights_family_tags())
    for layer in range(12):
        assert m.weight_chunk_tag(layer) in tags
        for eid in (0, 63, 64, 200, 511):
            assert m.weight_chunk_tag(layer, eid) in tags, (layer, eid)


# --- Seam 4: the waves (the regression test) --------------------------------

def _waves(bands: bool):
    cards = m.chunk_tag_cards([6, 3, 3], 3, 4, [0, 1, 2])
    return derive_waves(m.weights_family_tags(), cards, [0, 1, 2])


def test_bands_do_not_change_wave_count(chunks, monkeypatch):
    without = _waves(False)
    monkeypatch.setenv(m.EXPERT_BAND_ENV_SIZE, "64")
    monkeypatch.setenv(m.EXPERT_BAND_ENV_COUNT, "8")
    mit = _waves(True)
    assert len(mit) == len(without) == 2, (
        f"{len(without)} waves without bands, {len(mit)} with. A band brings "
        f"NO new card; one wave per band costs according to DESIGN §1.2 "
        f"+25,8..+36,8 % Transport."
    )


def test_band_runs_in_wave_of_its_chunk(band_set):
    waves = _waves(True)
    wave_of = {t: i for i, w in enumerate(waves) for t in w}
    for tag, i in wave_of.items():
        chunk = m.chunk_of_band_tag(tag)
        if chunk is None or chunk == tag:
            continue
        assert wave_of[chunk] == i, f"{tag} in Welle {i}, {chunk} in {wave_of[chunk]}"


def test_waves_are_a_permutation_of_the_family(band_set):
    waves = _waves(True)
    flat = [t for w in waves for t in w]
    assert sorted(flat) == sorted(m.weights_family_tags()), (
        "build_plan requires a PERMUTATION: a tag in two waves is "
        "W68, a day in none is W74"
    )
    assert waves[-1][-1] == m.GPU_MEMORY_TYPE_WEIGHTS


# --- the bandwidth comes from the GEOMETRY, not from the arm ------------

def test_band_width_hits_every_d_boundary():
    from flliper.srt.layers.moe.expert_map import band_geometry, bounds, scaled_spans

    spans = scaled_spans([183, 137, 168], 512)
    assert spans == [192, 144, 176]
    size, count = band_geometry([183, 137, 168], 512)
    assert (size, count) == (16, 32)
    # EVERY ownership boundary of D falls on a band boundary -- otherwise a
    # Band two holder, and that is exactly where the card failed
    # ("298 ids are resident AND in the store").
    for limit in bounds(spans) + [512]:
        assert limit % size == 0, (limit, size)


def test_unusable_ratios_switch_split_off():
    from flliper.srt.layers.moe.expert_map import band_geometry

    # ggT 1 -> 512 bands per chunk. The fallback direction is SLOW
    # (transport per layer chunk as before), never wrong.
    assert band_geometry([1, 1, 1], 512) == (0, 0)
    assert band_geometry([5, 3, 1], 512) == (0, 0)
    assert band_geometry([], 512) == (0, 0)
    assert band_geometry([183, 137, 168], 0) == (0, 0)
    # and a coarse split stays allowed
    assert band_geometry([2, 1, 1], 512) == (128, 4)
