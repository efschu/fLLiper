# SPDX-License-Identifier: Apache-2.0
"""formhp-adoptundo-1029 -- an abandoned 3080 arena adoption goes back. CPU only.

formb175 (e984d7aba6, boot_..._1029_004112.D.log): TP1/TP2 "FORMHP-SWAP p2p=off ... (direct: arena adoption: layer 2:
its allocation of 553 MiB does not fit the free 661 MiB less the near-OOM line 400 MiB)". Layers 0 and 1 had moved into VMM
allocations and STAYED there while their old storage stayed in the torch cache: FORMHP-PEERGRAPH "allocated=16452 ...
graph_pool+live_cache=1450MiB" (boots before: 17488 / 338), FORMHP-PEER-VRAM free_mib 47/53 (before: 1079-1117) -- ~1.1 GiB per
3080 paid twice for lanes that never opened. TP2 PEERCOLD fallback TP1 dead in fused_marlin_moe ("Tried to
allocate 100.00 MiB ... 31.44 MiB is free").

  1. ``undo_adopted``: the moved layers get fresh storage, bit-identical, no longer views of the allocations; every allocation
     is freed once, after a sync; ``adopted`` is empty (red before: no such function);
  2. MUTANT GUARD: every way out of ``open_swap_direct`` after the adoption goes through ``abandon`` (no bare ``return None``);
  3. FLLIPER_FORMHP_SWAP_DIRECT_UNDO=0 switches it off.
"""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch  # noqa: E402

from flliper.srt.formhp_placement import TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

from test_formhp_p2pdirect_1028 import _cpu_alloc, _module, nv  # noqa: E402,F401


def test_an_abandoned_adoption_goes_back_bit_identical_and_frees_every_allocation(nv):
    _boot, _src, gpu, _cpu = nv
    mods = {l: _module(b) for l, b in gpu[TIER_PEER1].blocks.items()}
    want = {l: {name: getattr(m, name).detach().clone() for _f, name in sd.FIELD_PARAMS} for l, m in mods.items()}
    store = []
    layers = sorted(mods)
    # formb175: two layers fit, the third does not (the freed storage did not come back to the driver)
    sizes = []
    free_left = [None]

    def free_bytes():
        return free_left[0]

    def alloc(size):
        sizes.append(int(size))
        free_left[0] = (400 << 20) + int(size) // 2 if len(sizes) == 2 else None
        return _cpu_alloc(store)(size)

    ad = sd.adopt_layers(mods, alloc, world=3, free_bytes=free_bytes, allow_move=True)
    assert ad.order == layers[:2] and "does not fit the free" in ad.why
    events = []
    back = sd.undo_adopted(mods, ad, lambda h: events.append(("free", h)), sync=lambda: events.append(("sync",)),
                           release=lambda: events.append(("release",)))
    assert back == sum(sizes)
    assert ad.order == [] and ad.owned == [] and ad.layouts == {} and ad.moved_bytes == 0
    assert [e[0] for e in events] == ["sync", "free", "sync", "free", "release"]  # a layer's bytes are copied before its free
    assert [e[1][1] for e in events if e[0] == "free"] == [0, 1]
    for i, l in enumerate(layers[:2]):
        lo, hi = store[i].data_ptr(), store[i].data_ptr() + store[i].numel()
        for _f, name in sd.FIELD_PARAMS:
            p = getattr(mods[l], name)
            assert torch.equal(p, want[l][name]), (l, name)
            assert not (lo <= p.data_ptr() < hi), (l, name)  # no longer a view of the freed allocation
    for l in layers[2:]:
        for _f, name in sd.FIELD_PARAMS:
            assert torch.equal(getattr(mods[l], name), want[l][name])


def _two_moved(gpu):
    mods = {l: _module(b) for l, b in gpu[TIER_PEER1].blocks.items()}
    want = {l: {name: getattr(m, name).detach().clone() for _f, name in sd.FIELD_PARAMS} for l, m in mods.items()}
    store = []
    calls = [0]

    def free_bytes():
        calls[0] += 1
        return None if calls[0] <= 2 else 0  # the third layer does not fit

    ad = sd.adopt_layers(mods, _cpu_alloc(store), world=3, free_bytes=free_bytes, allow_move=True)
    assert len(ad.order) == 2
    return mods, want, store, ad


class _Region:
    closed = 0

    def close(self):
        self.closed += 1


def test_abandon_closes_the_region_and_gives_the_layers_back(nv):
    _boot, _src, gpu, _cpu = nv
    mods, want, store, ad = _two_moved(gpu)
    moved = list(ad.order)
    freed, reg = [], _Region()
    back = sd.abandon_adoption(mods, ad, mine=True, free=freed.append, region=reg, reason="selftest: x", rank=1)
    assert reg.closed == 1 and back > 0 and [h[1] for h in freed] == [0, 1] and ad.order == []
    for i, l in enumerate(moved):
        lo, hi = store[i].data_ptr(), store[i].data_ptr() + store[i].numel()
        for _f, name in sd.FIELD_PARAMS:
            p = getattr(mods[l], name)
            assert torch.equal(p, want[l][name]) and not (lo <= p.data_ptr() < hi), (l, name)


def test_abandon_on_the_host_or_switched_off_moves_nothing(nv, monkeypatch):
    _boot, _src, gpu, _cpu = nv
    mods, _want, store, ad = _two_moved(gpu)
    freed, reg = [], _Region()
    assert sd.abandon_adoption(mods, ad, mine=False, free=freed.append, region=reg) == 0 and reg.closed == 1
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_UNDO", "0")
    assert sd.abandon_adoption(mods, ad, mine=True, free=freed.append) == 0
    assert freed == [] and len(ad.order) == 2


def test_mutant_guard_every_exit_after_the_adoption_goes_through_abandon():
    src = inspect.getsource(sd.open_swap_direct)
    after = src[src.index("adopted = adopt_layers("):]
    assert "return None," not in after.split("def abandon", 1)[1].split("return None, reason", 1)[1]
    assert after.count("return abandon(") == 4  # adoption vote, region, geometry, selftest
    assert "abandon_adoption(" in after.split("def abandon", 1)[1].split("return None, reason", 1)[0]


def test_switch(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_DIRECT_UNDO", raising=False)
    assert sd.undo_on()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_UNDO", "0")
    assert not sd.undo_on()
