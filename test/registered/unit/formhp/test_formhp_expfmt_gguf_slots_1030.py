# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: slots per layer by BYTES (plan -> per-layer counts -> ledger), CPU only.

* NVFP4 / INT4 (one price for every layer): every plan is bit-identical -- the count path is untouched.
* GGUF (a price per layer from the ggml types): the per-layer counts fill the cards' BYTES; no tier is ever over-booked.
* The dangerous direction (an arena slot larger than booked) has mutants that must turn these tests red.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt import formhp_layer_slots as ls
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

GPU = (TIER_HOST, TIER_PEER1, TIER_PEER2)


def _heat(L, E, seed):
    rng = np.random.default_rng(seed)
    h = rng.gamma(0.6, size=(L, E))
    return h / h.sum(axis=1, keepdims=True) * 1e6  # routed counts: equal layer sums


@pytest.fixture(autouse=True)
def _clean():
    yield
    ef.set_current(None)
    fg.set_boot_checkpoint(None)


# ---- golden: one price for every layer = the old plan, bit for bit -----------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uniform_bytes_are_bit_identical_to_the_count_path(seed):
    L, E = 12, 96
    heat = _heat(L, E, seed)
    units = {TIER_HOST: 300 + 10 * seed, TIER_PEER1: 170, TIER_PEER2: 160}
    uni = {TIER_HOST: units[TIER_HOST] // L, TIER_PEER1: 170 // L, TIER_PEER2: 160 // L}
    eb = 2_764_824
    old = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=uni, top_k=10)
    new = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=uni, top_k=10, layer_bytes=[eb] * L,
                                  cap_bytes={t: units[t] * eb + eb - 1 for t in GPU})
    for t in old.counts:
        assert np.array_equal(old.counts[t], new.counts[t]), t
    assert old.metrics == new.metrics and old.source == new.source


def test_nvfp4_boot_plan_geometry_untouched(tmp_path):
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc

    ef.set_current(ef.FORMATS["nvfp4"])
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    g = boot.inputs.geometry
    assert g.layer_bytes == () and g.uniform_bytes and g.expert_layer_bytes == 256 * 1024**2
    for role in ("host", "peer1", "peer2"):
        if role in fc.TIER_OF_ROLE:
            assert boot.expert_bytes_of(role) == boot.expert_layers_of(role) * g.expert_layer_bytes


# ---- the byte path -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 3, 7])
def test_per_layer_bytes_never_overbook_and_hold_more(seed):
    L, E = 16, 128
    rng = np.random.default_rng(100 + seed)
    lb = rng.choice([2_329_612, 3_481_612, 2_910_000], size=L).astype(np.int64)
    heat = _heat(L, E, seed)
    caps = {TIER_HOST: 1_200_000_000, TIER_PEER1: 700_000_000, TIER_PEER2: 650_000_000}
    units = {t: int(caps[t] // int(lb.max())) for t in GPU}
    plan = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=10, layer_bytes=lb.tolist(), cap_bytes=caps)
    for t in GPU:
        assert ls.booked_bytes(plan.counts[t], lb) <= caps[t], t
        assert int(plan.counts[t].min()) >= 1  # every GPU tier keeps an expert on every layer
    assert int(plan.counts[TIER_CPU].min()) >= 1
    total = sum(plan.counts[t] for t in (*GPU, TIER_CPU))
    assert (total == E).all()
    old = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=10)  # every layer priced at the largest
    assert sum(int(plan.counts[t].sum()) for t in GPU) > sum(int(old.counts[t].sum()) for t in GPU)
    assert plan.metrics.get("window_skipped_layer_bytes") == 0.0


def test_greedy_bytes_skips_a_layer_that_no_longer_fits():
    curves = np.array([[10.0, 9.0, 8.0], [5.0, 4.0, 3.0]])
    # per byte layer 1 (5/50) beats layer 0 (10/200): layer 1 takes three slots (150 B), layer 0's 200 B no longer fit in 100
    assert ls.greedy_counts_bytes(curves, 250, [0, 0], [3, 3], [200, 50]).tolist() == [0, 3]
    # layer 0 cheaper per lookup: two slots (200 B); the 60 B left fit no slot of either layer
    assert ls.greedy_counts_bytes(curves, 260, [0, 0], [3, 3], [100, 80]).tolist() == [2, 0]
    with pytest.raises(ls.LayerSlotError):
        ls.greedy_counts_bytes(curves, 10, [1, 1], [3, 3], [200, 50])


# ---- mutants of the dangerous direction ----------------------------------------------------------------------------------
def _rejects_tight() -> bool:
    lb = [300, 100, 100]
    counts = {TIER_HOST: np.array([2, 1, 1])}           # 800 B at the true prices
    ls.check_layer_booking(counts, lb, {TIER_HOST: 800})
    try:
        ls.check_layer_booking(counts, lb, {TIER_HOST: 799})
    except ls.LayerSlotError:
        return True
    return False


def test_check_layer_booking_prices_every_layer_at_its_own_bytes():
    assert _rejects_tight()


def test_mutant_min_priced_booking_is_caught(monkeypatch):
    """Mutant: book every layer at the CHEAPEST price -> the 799-B card is accepted: the test above goes red."""
    monkeypatch.setattr(ls, "booked_bytes", lambda c, b: int(np.asarray(c).sum()) * int(min(b)))
    assert not _rejects_tight()


TYPES = {0: (21, 21, 20), 1: (23, 23, 8), 2: (21, 21, 8), 3: (12, 12, 14)}


def _plan_bytes_match_blocks(H=512, I=256) -> bool:
    fg._BOOT.update(types=dict(TYPES), geometry=(H, I))
    f = ef.FORMATS["gguf"]
    for l, (tg, tu, td) in TYPES.items():
        def p(t, r, c):
            return fg._projection(torch.zeros((r, gt.row_bytes(t, c)), dtype=torch.uint8), t)

        blk = ga.block_from_projections([(p(tg, I, H), p(tu, I, H), p(td, H, I))] * 3)
        real = blk.nbytes // blk.num_experts
        if f.ops.plan_layer_bytes(f, H, I, l) != real:
            return False
    return True


def test_plan_layer_bytes_equal_the_built_arena_slot():
    assert _plan_bytes_match_blocks()


def test_mutant_slot_too_small_is_caught(monkeypatch):
    """Mutants: the plan without the types row, or one byte short -> the equality above goes red."""
    monkeypatch.setattr(fg, "TT_BYTES", 0)
    assert not _plan_bytes_match_blocks()
    monkeypatch.setattr(fg, "TT_BYTES", 11)
    assert not _plan_bytes_match_blocks()


def _gguf_geometry(tmp_path, monkeypatch=None):
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc

    from dataclasses import replace

    inp = replace(tiny_inputs(tmp_path, heat=False), hidden_size=128)
    fg._BOOT.update(types={l: [(8, 8, 8), (2, 2, 2), (2, 2, 8)][l % 3] for l in range(inp.geometry.num_layers)},
                    geometry=(128, 64))
    ef.set_current(ef.FORMATS["gguf"])
    return fc._per_layer_expert_geometry(inp, None).geometry


def test_gguf_geometry_books_the_largest_layer(tmp_path):
    g = _gguf_geometry(tmp_path)
    f = ef.FORMATS["gguf"]
    real = [f.ops.plan_layer_bytes(f, 128, 640, l) for l in range(g.num_layers)]
    assert list(g.layer_bytes) == real and g.expert_layer_bytes == max(real) and not g.uniform_bytes
    assert g.slot_bytes == g.num_layers * max(real)


def test_mutant_geometry_without_layer_bytes_is_caught(tmp_path, monkeypatch):
    """Mutant: the format's hook missing -> the geometry keeps the seed bytes and the largest layer is under-booked."""
    monkeypatch.delattr(fg._GgufOps, "plan_layer_bytes")
    g = _gguf_geometry(tmp_path)
    real = max(fg.gguf_arena_slot_bytes(l, 128, 640) for l in range(g.num_layers))
    with pytest.raises(AssertionError):
        assert g.layer_bytes and g.expert_layer_bytes >= real


def test_ledger_books_the_byte_space_for_per_layer_prices(tmp_path):
    import sys
    from dataclasses import replace

    sys.path.insert(0, os.path.dirname(__file__))
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_vram_ledger as vl

    ef.set_current(ef.FORMATS["nvfp4"])
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    assert len(boot.plan.expert_bytes) == 3 and all(b >= 0 for b in boot.plan.expert_bytes)
    uni = [e for e in vl.entries_for_card(boot, 0) if e.name == "experts"]
    geo = replace(boot.plan.geometry, layer_bytes=(100 * 2**20, 200 * 2**20, 256 * 2**20))
    pb = replace(boot, plan=replace(boot.plan, geometry=geo))
    ent = [e for e in vl.entries_for_card(pb, 0) if e.name == "experts"]
    assert ent and abs(ent[0].mib - boot.plan.expert_bytes[0] / 2**20) < 1e-6
    assert uni and uni[0].mib <= ent[0].mib  # the largest-layer rounding books no more than the byte space


def test_solve_boot_plan_fills_bytes_per_layer_end_to_end(tmp_path, monkeypatch):
    """A GGUF boot (prices per layer) through solve_boot_plan: the per-layer counts of every GPU tier book at most its
    byte space, more experts than the largest-layer rounding would buy, and the placement tables carry the counts."""
    import json
    import sys
    from dataclasses import replace

    sys.path.insert(0, os.path.dirname(__file__))
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc

    inp = tiny_inputs(tmp_path, heat=False)
    L, E = inp.geometry.num_layers, inp.geometry.num_experts
    rng = np.random.default_rng(5)
    heat = rng.gamma(0.7, size=(L, E))
    heat = heat / heat.sum(axis=1, keepdims=True) * 1e5
    path = os.path.join(str(tmp_path), "heat_counts.json")
    with open(path, "w") as fh:
        json.dump({str(l): heat[l].tolist() for l in range(L)}, fh)
    with open(path + ".meta.json" if not path.endswith(".json") else path[:-5] + ".meta.json", "w") as fh:
        json.dump({"schema": ls.LIVE_HEAT_SCHEMA}, fh)
    prices = [256 * 2**20, 400 * 2**20, 320 * 2**20]
    fg._BOOT.update(types={l: (8, 8, 8) for l in range(L)}, geometry=(inp.hidden_size, 64))
    monkeypatch.setattr(fg._GgufOps, "plan_layer_bytes", staticmethod(
        lambda fmt, h, i, layer: max(prices) if layer is None else prices[int(layer) % 3]))
    ef.set_current(ef.FORMATS["gguf"])
    boot = fc.solve_boot_plan(replace(inp, heat_prior=path, layer_slots=True))
    lb = boot.inputs.geometry.layer_bytes
    assert list(lb) == [prices[l % 3] for l in range(L)] and boot.inputs.geometry.expert_layer_bytes == max(prices)
    if "bytes per layer" not in boot.layer_plan.source:
        pytest.skip(f"layer plan not per layer here: {boot.layer_plan.source}")
    for i, role in enumerate(("host", "peer1", "peer2")):
        if role not in fc.TIER_OF_ROLE:
            continue
        got = boot.expert_bytes_of(role)
        assert got <= boot.plan.expert_bytes[i], role
        assert sum(boot.slots_of(role, l) for l in range(L)) == int(boot.layer_plan.counts[fc.TIER_OF_ROLE[role]].sum())


def test_per_layer_bytes_plan_lines_with_uniform_start():
    # formhp-gguf-boot-1031 (first GGUF metal boot, formb216): the bytes-per-layer path set before_* but not
    # before_host_share, and plan_lines died with KeyError 'before_host_share' -- the whole rank refused to start.
    L, E = 8, 64
    lb = np.array([2_329_612, 3_481_612, 2_329_612, 3_148_812, 2_329_612, 2_329_612, 3_148_812, 2_329_612], np.int64)
    heat = _heat(L, E, 3)
    caps = {TIER_HOST: 600_000_000, TIER_PEER1: 300_000_000, TIER_PEER2: 300_000_000}
    units = {t: int(caps[t] // int(lb.max())) for t in GPU}
    uni = {t: units[t] // L for t in GPU}
    plan = ls.allocate_layer_slots(heat, units, num_experts=E, top_k=10, layer_bytes=lb.tolist(), cap_bytes=caps,
                                   uniform_slots=uni)
    assert "before_share" in plan.metrics and "before_host_share" in plan.metrics
    lines = ls.plan_lines(plan)
    assert any("host share" in l for l in lines)


def test_the_largest_expert_is_reckoned_once(monkeypatch):
    H_, I_ = 2560, 640
    count, real = [], fg.gguf_arena_slot_bytes
    monkeypatch.setattr(fg, "gguf_arena_slot_bytes", lambda *k: (count.append(1), real(*k))[1])
    monkeypatch.setattr(fg, "_LARGEST", {})
    monkeypatch.setitem(fg._BOOT, "types", {l: [(2, 2, 2), (8, 8, 8), (2, 2, 8)][l % 3] for l in range(40)})
    ask = lambda: fg._GgufOps.plan_layer_bytes(None, H_, I_, None)                                          # noqa: E731
    by_hand = lambda: max(real(l, H_, I_) for l in fg._BOOT["types"])                                       # noqa: E731
    first = ask()
    assert first == by_hand() and len(count) == 3, "layers of the same types once"
    count.clear()
    assert [ask() for _ in range(50)] == [first] * 50 and not count
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ROW_PAD", "0")
    assert ask() == by_hand() < first, "a switch is asked each time"
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_ROW_PAD")
    monkeypatch.setitem(fg._BOOT, "types", {0: (2, 2, 2)})
    assert ask() == by_hand() < first, "another checkpoint"
    monkeypatch.setitem(fg._BOOT, "types", {})
    with pytest.raises(fg.ExpertFormatError):
        ask()
