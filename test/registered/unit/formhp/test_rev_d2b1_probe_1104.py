# SPDX-License-Identifier: MIT AND Apache-2.0
"""Reviewer probes for formhp-d2b1-1104 (review). NOT part of the package: a red test is a finding.
CPU only, the host simulation of the unmodified kernels (sim library built by source hash)."""

from __future__ import annotations

import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402

import test_formhp_kvstream_missclass_1104 as M  # noqa: E402

ks = M.ks


def _state(layer):
    return tuple(t.clone() for t in (layer.page_table, layer.slot_block, layer.slot_stamp, layer.slot_ref, layer.arena_k, layer.arena_v))


def _check_layer(layer, rows, out, step, tag):
    """Every translated cell's arena row holds the host copy's bytes (K and V), and the map / slot table invert each other."""
    import torch

    assert layer.consistent(), (tag, step)
    r, o = rows.flatten(), out.flatten()
    m = (r >= 0) & (o >= 0)
    assert int((o[r >= 0] < 0).sum()) == 0, (tag, step)          # every named block was placed (legal n_slots)
    assert torch.equal(layer.arena_k[o[m].long()], layer.host_k[r[m].long()]), (tag, step)
    assert torch.equal(layer.arena_v[o[m].long()], layer.host_v[r[m].long()]), (tag, step)


@pytest.mark.parametrize("pair", ["on_off", "off_off"])
def test_R1_the_classification_never_changes_a_resolve(ks, monkeypatch, pair):
    """(a) Switch on vs off over one random sequence of resolves / appends / invalidations / drop requests: after every step each layer's
    translated cells read the host copy's bytes and the map is consistent; the plain counters agree. (The slot ASSIGNMENT is not compared: the
    sim's one block of std::threads claims misses in a thread-order-dependent order, off vs off differs as well -- see the off_off control.)"""
    import torch

    rnd = random.Random(7)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS", "1" if pair == "on_off" else "0")
    a = M.make_layer(ks)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_MISS", "0")
    b = M.make_layer(ks)
    for step in range(40):
        kind = rnd.random()
        if kind < 0.65:
            blocks = sorted(rnd.sample(range(2048), rnd.randint(1, 900)))
            rows = M.sel(blocks)
            _check_layer(a, rows, a.resolve(rows), step, "a")
            _check_layer(b, rows, b.resolve(rows), step, "b")
        elif kind < 0.8:
            cells = torch.tensor(rnd.sample(range(M.POOL_ROWS), 16), dtype=torch.int32)
            k = torch.randint(0, 256, (16, M.RB), dtype=torch.uint8)
            v = torch.randint(0, 256, (16, M.RB), dtype=torch.uint8)
            a.append(cells, k, v)
            b.append(cells, k, v)
        elif kind < 0.95:
            rows = torch.tensor(rnd.sample(range(M.POOL_ROWS), 32), dtype=torch.int32)
            a.invalidate_rows(rows)
            b.invalidate_rows(rows)
        else:
            a.reset()
            b.reset()
    ca, cb = a.counters(), b.counters()
    for key in ("lookups", "calls", "overflow", "ring_drops", "bad_ids"):
        assert ca[key] == cb[key], (key, ca[key], cb[key])
    if pair == "on_off":
        assert ca["misses"] == ca["misses_new"] + ca["misses_evicted"]


def test_R2_a_whole_map_drop_does_not_make_fresh_blocks_evicted(ks):
    """(instrument validity) A requested whole-map drop (reset of a live layer: the HiCache load-back / KV-BACK path) is no SPACE eviction.
    Blocks that were never resident and are wanted for the first time in the drop's call (or within k after it) are NEW."""
    layer = M.make_layer(ks)
    layer.resolve(M.sel(range(10)))     # epoch 1: 10 blocks resident, layer live
    layer.reset()                       # live: a drop REQUEST (ctl[18]); the next resolve drops the map
    layer.resolve(M.sel(range(1000, 1100)))  # epoch 2: 100 blocks never seen before
    c = layer.counters()
    assert c["ring_drops"] == 1, c
    assert c["misses_evicted"] == 0 and c["misses_new"] == 110, c


def test_R3_a_foreign_invalidation_is_not_a_space_eviction(ks):
    """(instrument validity) A block invalidated by a foreign write (HiCache load-back) and wanted again is a coherence miss, not one a bigger
    ring takes away. Reviewer expectation: it does NOT count as misses_evicted (or it is counted in its own class)."""
    import torch

    layer = M.make_layer(ks)
    layer.resolve(M.sel(range(64)))                                                   # epoch 1: blocks 0..63 resident, ring far from full
    layer.invalidate_rows(torch.tensor([b * 4 for b in range(32)], dtype=torch.int32))  # foreign write on blocks 0..31
    layer.resolve(M.sel(range(64)))                                                   # epoch 2: 32 re-misses, no space pressure (1024 slots)
    c = layer.counters()
    assert c["invalidated"] == 32 and c["misses"] == 64 + 32, c
    assert c["misses_evicted"] == 0, c
