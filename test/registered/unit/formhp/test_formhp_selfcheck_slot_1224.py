"""nemochonk-422b-1224: the converter self-check reads a host slot that holds an expert (device nacht35 / nacht37: slot 0 of layer 0 empty by the plan -> CPU <-> card moves off for the boot)."""
import types

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc


def _setup(monkeypatch, slots, tiers=None, wrong=()):
    """Experts 0.. with ``slots`` on the host card (tier 0); the arena's slot s holds the bytes of its expert, a slot in ``wrong`` other ones."""
    tiers = [sc.TIER_HOST] * len(slots) if tiers is None else tiers
    held = {s: e for e, (s, t) in enumerate(zip(slots, tiers)) if t == sc.TIER_HOST}
    payload = lambda e: {"w": torch.full((4,), float(e))}  # noqa: E731
    read = []
    monkeypatch.setattr(sc, "block_read", lambda blk, s: (read.append(int(s)), payload(-1 if s in wrong else held.get(s, 99)))[1])
    monkeypatch.setattr(sc, "block_fields", lambda blk: ("w",))
    monkeypatch.setattr(sc, "native_to_payload", lambda n, dt: (payload(n), None))
    tables = types.SimpleNamespace(tier_of=np.asarray([tiers]), slot_of=np.asarray([slots]))
    got = sc.converter_selfcheck(types.SimpleNamespace(blocks={0: object()}), source=types.SimpleNamespace(native_expert=lambda l, e: e), tables=tables)
    return got, read


def test_an_empty_slot_0_is_no_failed_converter(monkeypatch):
    assert _setup(monkeypatch, [0, 1, 2]) == (None, [0])                       # as before
    assert _setup(monkeypatch, [5, 3, 4]) == (None, [3])                       # MUTANT: "host slot 0 holds 0 experts in the plan tables"


def test_a_real_fault_is_still_one(monkeypatch):
    assert "differs" in _setup(monkeypatch, [5, 3, 4], wrong=(3,))[0]          # the bytes of the slot that is read
    assert "holds 2 experts" in _setup(monkeypatch, [3, 3, 4])[0]
    cpu = next(t for t in range(1, 9) if t != sc.TIER_HOST)
    assert "no expert on the host card" in _setup(monkeypatch, [0, 1], [cpu, cpu])[0]          # none in any layer
    assert _setup(monkeypatch, [0, 7], [cpu, sc.TIER_HOST]) == (None, [7])     # slot 0 of another tier does not count


def test_a_layer_without_an_expert_on_the_card_is_passed_over(monkeypatch):
    """MUTANT: "layer 0: no expert on the host card in the plan tables" -- the placement by heat gave layer 0 none, layer 1 holds some."""
    cpu = next(t for t in range(1, 9) if t != sc.TIER_HOST)
    read = []
    monkeypatch.setattr(sc, "block_read", lambda blk, s: (read.append((blk, int(s))), {"w": torch.full((4,), 101.0)})[1])
    monkeypatch.setattr(sc, "block_fields", lambda blk: ("w",))
    monkeypatch.setattr(sc, "native_to_payload", lambda n, dt: ({"w": torch.full((4,), float(n))}, None))
    tables = types.SimpleNamespace(tier_of=np.asarray([[cpu, cpu], [cpu, sc.TIER_HOST]]), slot_of=np.asarray([[0, 1], [0, 2]]))
    src = types.SimpleNamespace(native_expert=lambda l, e: 100 * l + e)
    arenas = types.SimpleNamespace(blocks={0: "b0", 1: "b1"})
    assert sc.converter_selfcheck(arenas, source=src, tables=tables) is None and read == [("b1", 2)]
    assert "layer 0" in sc.converter_selfcheck(arenas, source=src, tables=tables, layer=0)      # a layer asked for by name is that layer
