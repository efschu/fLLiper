"""formhp-v100slot-1111: the V100 ingest cap must not exceed the arena's backing cap.

int12 boots 111708 / 112126 (12bbe00ed4) died at join: "V100IngestError: layer 47:
local slot 93 could not be backed (ValueError: slot 93 outside the layer's 93 slots)"
(8 seats: slot 98 of 98). slot == cap, independent of the seat count.

Cause: vram_plan (formhp_v100_experts.py) pads the arena TOTAL to the 512-sub-slot
view (end = max(end, off + 512)), so the LAST layer's physical room is 128 experts
while its VMM backing cap is layer_capacity(len(experts), spare) (e.g. 93). The
nvfp4 ingest's non-grouped cap (formhp_arena_1cat.py) took the physical room (128),
offered free slots beyond the backing, and a host-named slot == backing cap passed
the free check but died in formhp_arena_vmm.slot_spans. The raw arena already used
x.cap[L]; the fix bounds the nvfp4 cap by x.cap[L] too.

CPU fake: _lib_of and _check_workspace are mocked (no CUDA); the cap bookkeeping of
V100Ingest.__init__ is what is under test.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_arena_1cat as A  # noqa: E402

NSH = 4
MAX_PL = 128
E = 512


def _fake_x(*, n_experts: int, spare: int, n_layers: int = 2, pad: int = 512):
    """A fake V100Experts with the geometry vram_plan builds: per-layer backing cap
    layer_capacity(n_experts, spare), offsets NSH*cap back to back, and the total
    padded to the 512-sub-slot view (end = max(end, off_before + 512))."""
    layers = list(range(n_layers))
    experts = {L: list(range(n_experts)) for L in layers}
    cap = {L: min(MAX_PL, n_experts + max(0, spare)) for L in layers}
    off = {}
    o, end = 0, 0
    for L in layers:
        off[L] = o
        end = max(end, o + pad)          # vram_plan: the 512-sub-slot view pad
        o += NSH * cap[L]
    total = end
    g2l = torch.full((n_layers, E), -1, dtype=torch.int32)
    return types.SimpleNamespace(
        dev="cpu", ops=None, form="fast", interleaved=False,
        w13=np.zeros((total, 1), dtype=np.uint8),
        layers=layers, off=off, cap=cap, experts=experts,
        li={L: i for i, L in enumerate(layers)}, g2l=g2l,
        view=lambda L: {},
    ), cap, total


@pytest.fixture
def ingest_env(monkeypatch):
    monkeypatch.setattr(A, "_lib_of", lambda experts: types.SimpleNamespace(
        NSH=NSH, IS=160, E=E, H=2560, MAX_EXPERTS_PER_LAYER=MAX_PL,
        V100ExpertsError=Exception, _unpack_codes=None, _bad_codes=None,
        load_layer_raw=None))
    monkeypatch.setattr(A.V100Ingest, "_check_workspace", lambda self: (None, None, "mock"))


def _mk(n_experts, spare, n_layers=2):
    x, cap, total = _fake_x(n_experts=n_experts, spare=spare, n_layers=n_layers)
    return A.V100Ingest(x, log=lambda s: None), cap, total


def test_last_layer_cap_bounded_by_backing_not_512_view(ingest_env):
    # 90 experts + 3 spare = backing cap 93; the last layer's physical room is 128
    ing, cap, total = _mk(n_experts=90, spare=3)
    last = ing.x.layers[-1]
    room = (total - ing.x.off[last]) // NSH
    assert room == 128                       # the 512-view pad (the trap)
    assert cap[last] == 93                   # the VMM backing cap
    assert ing.cap[last] == 93               # FIX: ingest cap == backing, not 128
    # the free slots are exactly the 3 spares, never 93..127
    assert ing.free_slots(last) == [90, 91, 92]


def test_slot_at_backing_cap_is_not_offered_free(ingest_env):
    ing, cap, total = _mk(n_experts=90, spare=3)
    last = ing.x.layers[-1]
    assert cap[last] not in ing.free_slots(last)   # slot == cap (93) is not free
    assert 127 not in ing.free_slots(last)         # the old bug offered up to 127


def test_exact_cap_plan_lands_fully(ingest_env):
    # a place plan with exactly cap experts (spare 0): every expert occupies a slot,
    # the ingest cap equals the expert count, nothing is offered beyond it
    ing, cap, total = _mk(n_experts=93, spare=0)
    last = ing.x.layers[-1]
    assert cap[last] == 93
    assert ing.cap[last] == 93
    assert ing.free_slots(last) == []            # all 93 slots hold an expert
    assert list(ing.owner[last][:93]) == list(range(93))
    assert 93 not in ing.free_slots(last)        # slot == cap refused, not backed


def test_non_last_layer_cap_unchanged(ingest_env):
    ing, cap, total = _mk(n_experts=90, spare=3)
    first = ing.x.layers[0]
    # the non-last layer's room already equals its backing cap; the fix is a no-op there
    assert ing.cap[first] == cap[first] == 93
    assert ing.free_slots(first) == [90, 91, 92]


def test_grouped_cap_uses_backing(ingest_env):
    x, cap, total = _fake_x(n_experts=90, spare=3)
    x.form = "grouped"
    x.H, x.I, x.E = 2560, 640, E
    ing = A.V100Ingest(x, log=lambda s: None)
    last = x.layers[-1]
    assert ing.cap[last] == cap[last] == 93


def test_selftest_picks_no_pad_slot_with_spare_zero(ingest_env):
    # spare 0: no layer has a free slot; the selftest's layer pick (first layer with a free slot)
    # must find none, and not the last layer's 35 pad slots (int12: slot 93 of 93 died at claim_slot)
    ing, cap, total = _mk(n_experts=93, spare=0)
    assert not any(ing.free_slots(L) for L in ing.x.layers)


def test_cap_plus_one_named_before_claim(ingest_env):
    # a host-named slot == cap (the cap+1-th expert) is refused BY NAME in the ingest's own check,
    # before claim_slot (the VMM backing) and before any payload byte is touched
    ing, cap, total = _mk(n_experts=93, spare=0)
    last = ing.x.layers[-1]
    claimed = []
    ing.x.claim_slot = lambda L, s: claimed.append((L, s))
    with pytest.raises(A.V100IngestError, match=r"local slot 93 is not free .*capacity 93.*out of range"):
        ing.ingest_native(last, 400, {}, slot=93)
    assert claimed == []
