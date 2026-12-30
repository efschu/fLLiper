# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b21-1115: the born 3080 arena carries one byte-check slot per rank of the TP WORLD (5 with the V100 members), not the three of the Z1B17 line.

Boot Z1B20 (ab64e111c4, D log boot_..._ab64e111c4_1115_223426.D.log): Z.7826 / 7831 ``barlink-BAR1: adopted regions 'formhp-arena' NOT opened (precondition: an allocation of rank 1|2 has no 5 x 65536 B check
area at its check_off)`` -> Z.7829-7836 ``FORMHP-SWAP p2p=off ... undone`` -> Z.8284 ``FORMHP-PF2B-SWAPBUILD registered (ingredient(s) ['lanes', 'host_blocks'] missing)`` -> every episode
(Z.29545 ff.) ``XferRefused: FORMHP-PF2B-SWAPBUILD: ingredient 'lanes' not registered at construction`` -> DEGRADED, passes=0.
Cause: ``born_for_create`` called ``born_tensors(layer, specs)`` with its default ``world=3`` (formhp_swap_direct.born_tensors); ``open_adopted_regions`` demands ``world x USER_REGION_CHECK_SLOT``
(barlink_user_region.py:1009, world = the TP group's cpu group) and LA14's V100 members make that world 5. The peer-world of the Z1B17 line was 3 ranks, so the default was right there.

  W1  born_world() = the TP group's world size, never below 3; an unreadable group = 3 (the line of before)
  W2  the hook (born_for_create) builds the arena with that world: its check area holds world x 64 KiB and passes barlink's own precondition test
  W3  adopt_layers names an arena whose check area is smaller than the world BEFORE the collective open (the message of the boot named no cause)
  W4  a three-rank world is bit for bit what it was (same layout size)

MUTANTS (each must fail on its own): the hook without the world, the world without the group, no check in adopt_layers."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(sd.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, TypeError)
E_, H_, I_ = 3, 128, 64
SPECS = [("w13", (E_, 2 * I_, H_ // 2), torch.uint8), ("w2", (E_, H_, I_ // 2), torch.uint8),
         ("s13", (E_, 2 * I_, H_ // 16), torch.float8_e4m3fn), ("s2", (E_, H_, I_ // 16), torch.float8_e4m3fn)]
_N = [0]


def _mutant(old, new, tag):
    path = SRT / "formhp_swap_direct.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b21_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def _tp_world(monkeypatch, n):
    import flliper.srt.distributed as D

    monkeypatch.setattr(D, "get_tp_group", lambda: types.SimpleNamespace(world_size=n))


def _hook_env(monkeypatch, store):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_DIRECT_BORN", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fc, "role_of_current_process", lambda: "peer1")

    def alloc(size):
        buf = torch.zeros(int(size), dtype=torch.uint8)
        store.append(buf)
        return ("h", len(store) - 1, int(size)), buf

    monkeypatch.setattr(sd, "_default_born_alloc", alloc)


def _barlink_precondition_fails(layout, world):
    """barlink_user_region.open_adopted_regions' own test (line 1009), on (size, check_off) of an allocation"""
    slot = 64 * 1024
    s, o = int(layout.size), int(layout.check_off)
    return (s - o) < world * slot or o + world * slot > s


def _layer():
    return types.SimpleNamespace(_formhp_tier_module=True)


def scenario_hook(mod=sd, monkeypatch=None, world=5):
    _tp_world(monkeypatch, world)
    store = []
    _hook_env(monkeypatch, store)
    layer = _layer()
    views = mod.born_for_create(layer, SPECS)
    assert views is not None
    lay = layer._formhp_direct_arena.layout
    assert not _barlink_precondition_fails(lay, world), (lay.size, lay.check_off, world)
    return lay


def test_w1_born_world_is_the_tp_world_never_below_three(monkeypatch):
    _tp_world(monkeypatch, 5)
    assert sd.born_world() == 5
    _tp_world(monkeypatch, 2)
    assert sd.born_world() == 3
    import flliper.srt.distributed as D

    monkeypatch.setattr(D, "get_tp_group", lambda: (_ for _ in ()).throw(AssertionError("no group")))
    assert sd.born_world() == 3


def test_w2_the_hook_builds_the_arena_for_the_world_of_the_boot_five_ranks(monkeypatch):
    lay = scenario_hook(monkeypatch=monkeypatch, world=5)
    assert lay.size - lay.check_off >= 5 * 64 * 1024


def test_w2_red_on_the_old_hook_a_three_slot_check_area_fails_barlinks_test(monkeypatch):
    """the boot's own failure, reproduced: the arena of the default world (3) is refused by the five-rank precondition"""
    _tp_world(monkeypatch, 5)
    store = []
    _hook_env(monkeypatch, store)
    layer = _layer()
    assert sd.born_tensors(layer, SPECS) is not None                      # what the hook did: no world -> 3
    assert _barlink_precondition_fails(layer._formhp_direct_arena.layout, 5)


def test_mutant_w2_the_hook_without_the_world_is_caught(monkeypatch):
    mut = _mutant("    return born_tensors(layer, specs, world=born_world())", "    return born_tensors(layer, specs)", "w2")
    with pytest.raises(CAUGHT):
        scenario_hook(mut, monkeypatch, 5)


def test_mutant_w1_a_world_that_ignores_the_group_is_caught(monkeypatch):
    mut = _mutant("        return max(3, int(get_tp_group().world_size))", "        return 3", "w1")
    _tp_world(monkeypatch, 5)
    with pytest.raises(CAUGHT):
        assert mut.born_world() == 5


def test_w3_adopt_layers_names_a_too_small_check_area_before_the_collective_open(monkeypatch):
    _tp_world(monkeypatch, 3)
    store = []
    _hook_env(monkeypatch, store)
    layer = _layer()
    sd.born_for_create(layer, SPECS)                                      # a three-slot arena
    monkeypatch.setattr(sd, "_born_intact", lambda *a, **k: "")           # the stand-in layer has no Marlin parameters; the intact check is its own test (p2pborn)
    out = sd.adopt_layers({0: layer}, lambda n: None, world=5)
    assert "byte-check area of 3 slot(s)" in out.why and "needs 5" in out.why, out.why


def test_mutant_w3_no_check_in_adopt_layers_is_caught(monkeypatch):
    mut = _mutant("            if have < int(world) * CHECK_SLOT:", "            if False:", "w3")
    _tp_world(monkeypatch, 3)
    store = []
    _hook_env(monkeypatch, store)
    layer = _layer()
    sd.born_for_create(layer, SPECS)
    monkeypatch.setattr(mut, "_born_intact", lambda *a, **k: "")
    out = mut.adopt_layers({0: layer}, lambda n: None, world=5)
    with pytest.raises(CAUGHT):
        assert "byte-check area of 3 slot(s)" in out.why, out.why


def test_w4_a_three_rank_world_is_bit_for_bit_what_it_was(monkeypatch):
    _tp_world(monkeypatch, 3)
    lay = scenario_hook(monkeypatch=monkeypatch, world=3)
    assert lay.size == sd.born_layout(SPECS, world=3).size
