# SPDX-License-Identifier: Apache-2.0
"""§93 persistent copy-ahead slots (230ej death: the kept pass pool's "2507p").

The FORMHP-OOM-POOLS pickle of that OOM (formhp-oom-pools-804-1.pickle): kept[0.149] 3636 MiB = 729 allocated + 2338 ``active_pending_free`` (57 blocks: 27 x 56.25 MiB + 27 x
28.1 MiB + 3) + 567 free, largest free block 24 MiB. The 56.25 / 28.1 MiB pairs are the cold stream's COPY-AHEAD pool tensors (32 rows x gu 1.76 MiB / down 0.88 MiB = the ledger scope
"ca pool 84"): allocated per layer on the compute stream inside the pass's route, freed with ``record_stream(copy stream)`` -- the host runs ~27 layers ahead of the copy stream, so 27 pairs
were pending at once; only 1 % of the copied rows were used (FEATURE-EFFECT pf-copyahead ca_pool_hit_rate 0.01). The three OOMs before the fatal one (44 / 50 / 58 MiB = the pairs of
25 / 28 / 33 rows) were CAUGHT by copy_ahead_fill -- and each raised the OOM-RESERVE (1920 -> 2048) because it was not reported as caught.

Pinned (CPU only, the real cold stream on a CPU "card", plain pytest, never -n):

  * the pool entries are views of ``_CA_SLOTS`` persistent pairs: no per-layer allocation (allocs counted once per round), round-robin reuse, rows and values as before;
  * the generation guard: an entry whose slot was refilled is stale (`ca_slot_stale`), never read; a release makes every entry stale;
  * a larger request or another expert form re-allocates; ``ca_release_slots`` (the round end, CopyAheadEstimate.release) frees them and the ledger scope shrinks;
  * an OOM at the slots' allocation is caught (side_oom) and reported as caught (``oom_caught``), not as an OOM step;
  * mutants: a per-layer allocation (the old code) -> the allocation count check is red; a take without the generation check -> reads another layer's bytes -> red.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_prefill_stream_1026 as PS  # noqa: E402  (real ggml experts + dense Marlin tier fn)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

E = 10


def _cs(n_layers=6):
    arenas = {l: [PS.expert(100 * l + i) for i in range(E)] for l in range(n_layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=8, stream_all_min=1 << 30, tier_fn=PS.marlin_dense_tier_fn, pin=False, prefetch=False)
    cs.ca_tier_version = lambda: 0                           # (a server's stream has the expert table's: formhp_construct)
    return cs


def _fill(cs, layer, rows):
    return cs.copy_ahead_fill(layer, rows)


def test_entries_are_views_of_persistent_slots_and_reuse_is_round_robin():
    cs = _cs()
    for l in range(1, 5):
        assert _fill(cs, l, [1, 3, 5]) == 3
    assert cs.stats["ca_slot_allocs"] == 1 and cs.stats["ca_slot_reuse"] == 4        # one allocation of the pairs, four fills
    sl = cs._ca_slots
    assert len(sl["bufs"]) == CS.GpuStreamColdWave._CA_SLOTS and sl["gen"] == [2, 1, 1]         # fill 4 wrapped to slot 0
    # layer 4 holds slot 0's second generation; its bytes are the arena's rows
    rows, gu, dn, _v, _s = cs._ca_pool[4]
    for j, r in enumerate(rows):
        assert torch.equal(gu[j], cs.arenas[4][r].gu) and torch.equal(dn[j], cs.arenas[4][r].down)
    assert gu.data_ptr() == sl["bufs"][0][0].data_ptr()                               # a view of the persistent slot


def test_a_refilled_slot_makes_the_older_entry_stale_never_read():
    cs = _cs(8)
    _fill(cs, 1, [1, 3])
    cs._ca_pool[1] = cs._ca_pool[1]              # keep layer 1's entry (a fill prunes older layers; re-add it to model a late take)
    ent1, gen1 = cs._ca_pool[1], cs._ca_gen[1]
    for l in (2, 3, 4):                           # the 4th fill reuses slot 0 (layer 1's)
        _fill(cs, l, [2, 4])
    cs._ca_pool[1], cs._ca_gen[1] = ent1, gen1
    assert cs._ca_take(1) is None and cs.stats["ca_slot_stale"] == 1


def test_mutant_take_without_the_generation_check_reads_another_layers_bytes(monkeypatch):
    cs = _cs(8)
    _fill(cs, 1, [1, 3])
    ent1, gen1 = cs._ca_pool[1], cs._ca_gen[1]
    for l in (2, 3, 4):
        _fill(cs, l, [2, 4])
    # the mutant (no generation guard): the entry would be taken although slot 0 now holds layer 4's bytes
    cs._ca_pool[1], cs._ca_gen[1] = ent1, gen1
    real = cs._ca_gen.pop
    cs._ca_gen = {}                               # the mutant forgets the generation
    got = cs._ca_take(1)
    assert got is not None
    rows, gu, dn = got
    assert not torch.equal(gu[0], cs.arenas[1][rows[0]].gu)       # the bytes are layer 4's: the check this test pins (the real take refuses it)


def test_release_frees_the_slots_and_stales_the_entries():
    cs = _cs()
    _fill(cs, 1, [1])
    assert cs._ca_slots is not None
    cs.ca_release_slots("round end")
    assert cs._ca_slots is None and cs._ca_pool == {} and cs._ca_gen == {}
    _fill(cs, 2, [1])
    assert cs.stats["ca_slot_allocs"] == 2                       # the next round allocates again


def test_a_larger_request_reallocates():
    cs = _cs()
    _fill(cs, 1, [1, 2])
    cap0 = cs._ca_slots["cap"]
    cs.arenas[2] = [PS.expert(i) for i in range(64)]
    assert _fill(cs, 2, list(range(40))) == 40
    assert cs._ca_slots["cap"] >= 40 > cap0 - 1 or cs._ca_slots["cap"] > cap0 - 1
    assert cs.stats["ca_slot_allocs"] == 2


def test_an_oom_at_the_slots_is_caught_and_reported_as_caught(monkeypatch):
    from flliper.srt import formhp_vram_ledger as fvl

    seen = []
    monkeypatch.setattr(fvl, "oom_caught", lambda what, exc: seen.append(what))
    cs = _cs()

    def boom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 56.00 MiB")

    monkeypatch.setattr(CS.GpuStreamColdWave, "_ca_take_slot", boom)
    assert _fill(cs, 1, [1, 2]) == 0 and cs.stats["side_oom"] == 1
    assert seen and "COPYAHEAD" in seen[0]                       # 230ej: three such OOMs had raised the OOM-RESERVE 1920 -> 2048


def test_mutant_per_layer_allocation_is_red(monkeypatch):
    """The old code allocated a pair per fill: count the allocations."""
    real = CS.GpuStreamColdWave._ca_take_slot
    n = []

    def per_layer(self, k, e0):
        self.ca_release_slots("mutant")             # a fresh pair every time
        n.append(1)
        return real(self, k, e0)

    cs = _cs()
    for l in range(1, 5):
        _fill(cs, l, [1, 3])
    assert cs.stats["ca_slot_allocs"] == 1                         # the real code
    cs2 = _cs()
    monkeypatch.setattr(CS.GpuStreamColdWave, "_ca_take_slot", per_layer)
    for l in range(1, 5):
        _fill(cs2, l, [1, 3])
    assert cs2.stats["ca_slot_allocs"] == 4                        # the mutant: the check above would be red


def test_copy_ahead_release_calls_the_slot_release():
    from flliper.srt.layers.moe import formhp_copy_ahead as CA

    src = open(CA.__file__).read()
    assert 'rel = getattr(self.cs, "ca_release_slots", None)' in src and 'rel("round end")' in src
