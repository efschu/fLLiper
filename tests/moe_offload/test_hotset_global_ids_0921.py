"""#91/3: the hotset is the authority over the cold set.

fnFL2w19 died because the RATIO-RECHNUNG did the slot assignment,
while the hotset set other experts resident:
``IndexError: index 451 is out of bounds for dimension 0 with size 451``
(expert_store.py:310). If a hotset stands, the assignment follows from it.
"""

import json
import os

import pytest

from flliper.srt.layers.moe import expert_offload as eo


class Layer:
    def __init__(self, layer_id=0, rank=0):
        self.layer_id = layer_id
        self.moe_tp_rank = rank
        self._flliper_prefix = "model.layers.0.mlp"


@pytest.fixture
def hotset(tmp_path, monkeypatch):
    def write(ids_je_rang, layers=(0,)):
        pattern = str(tmp_path / "hs_tp{rank}.json")
        for r, ids in enumerate(ids_je_rang):
            with open(pattern.replace("{rank}", str(r)), "w") as f:
                json.dump({str(l): list(ids) for l in layers}, f)
        monkeypatch.setenv("FLLIPER_MOE_HOTSET_FILE", pattern)
        eo._HOTSET_FILE_CACHE.clear()
        return pattern
    return write


def test_without_hotset_nothing_changes(monkeypatch):
    monkeypatch.delenv("FLLIPER_MOE_HOTSET_FILE", raising=False)
    assert eo._hotset_global_ids(Layer(), 512, 0, False) is None


def test_local_ids_become_global(hotset):
    """Rank 1 holds locally 0..2; with lo=183 that is globally 183..185."""
    hotset([[], [0, 1, 2], []])
    ids = eo._hotset_global_ids(Layer(rank=1), 512, 183, False)
    assert ids == {183, 184, 185}


def test_pad_is_taken_into_account(hotset):
    """For the generic shard, local 0 is the zero-pad expert (no row)."""
    hotset([[0, 1, 2]])
    assert eo._hotset_global_ids(Layer(), 512, 10, True) == {10, 11}


def test_ids_outside_are_dropped(hotset):
    hotset([[0, 1, 9999]])
    assert eo._hotset_global_ids(Layer(), 512, 0, False) == {0, 1}


def test_layer_without_entry_gives_none(hotset):
    hotset([[1, 2]], layers=(7,))          # only layer 7 occupied
    assert eo._hotset_global_ids(Layer(layer_id=0), 512, 0, False) is None


def test_unreadable_file_gives_none_not_guess(tmp_path, monkeypatch):
    p = tmp_path / "kaputt_tp0.json"
    p.write_text("{kein json")
    monkeypatch.setenv("FLLIPER_MOE_HOTSET_FILE", str(tmp_path / "kaputt_tp{rank}.json"))
    eo._HOTSET_FILE_CACHE.clear()
    assert eo._hotset_global_ids(Layer(), 512, 0, False) is None


def test_cold_set_is_the_rest(hotset):
    """The purpose: 156 resident -> 356 store slots instead of 512."""
    hotset([list(range(156))])
    ids = eo._hotset_global_ids(Layer(), 512, 0, False)
    assert len(ids) == 156
    assert len([e for e in range(512) if e not in ids]) == 356


def test_local_ids_for_the_plan(hotset):
    """#92: `plan_load_time_staging` computes LOCAL -- no conversion here.
    Without this handover `build_plan` fills the residency with the FIRST R
    ids, and the presplit writes a store whose cold set is not the
    one of the hotset (fnFL2w20/w21)."""
    hotset([[5, 3, 9]])
    assert eo._hotset_local_ids(Layer(), 512) == (3, 5, 9)


def test_local_ids_without_hotset_are_empty(monkeypatch):
    monkeypatch.delenv("FLLIPER_MOE_HOTSET_FILE", raising=False)
    assert eo._hotset_local_ids(Layer(), 512) == ()


def test_local_ids_outside_are_dropped(hotset):
    hotset([[1, 700]])
    assert eo._hotset_local_ids(Layer(), 512) == (1,)
