# SPDX-License-Identifier: Apache-2.0
"""v100-direkt-qwen-1228: an NVFP4 expert from the 5090's and the 3080s' form (Marlin) into a V100's (1Cat) and back in a few steps (formhp_card_reform), held against the converters this tree has had until now and
against experts out of Qwen's own form files. CPU.

``/echt/paare.bin`` (24 experts of Qwen3.8-Flash-Next out of both form files, not in the tree: 133 MB): where it lies, the two forms are held against each other byte for byte as well."""
import functools
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_v100_land_block_1116 as T16              # an expert of the checkpoint, the ops' stand-ins
import torch

from flliper.srt.layers.moe import formhp_arena_1cat as G
from flliper.srt.layers.moe import formhp_card_reform as RF
from flliper.srt.layers.moe.formhp_v100_experts import MAX_EXPERTS_PER_LAYER, V100ExpertsError, _bad_codes, _unpack_codes  # noqa: F401 -- what the ingest takes from its library's module
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, I, NSH, IS, CPU = 2560, 640, 4, 160, torch.device("cpu")
E, L, N = 512, 2, 3                                          # experts; layers, rows a layer and card. ``E`` like ``load_layer_raw``: what the ingest takes from its library's module


# ------------------------------------------------------------------------------------------------------------------------------------------------- the checkpoint
def globals_of(l, e):
    return 0.0011 + 0.00031 * ((7 * l + e) % 13), 0.0007 + 0.00023 * ((3 * l + e) % 11)


@functools.lru_cache(maxsize=None)
def expert(l, e):
    return T16._expert(1000 * l + e, *globals_of(l, e))


@functools.lru_cache(maxsize=None)
def marlin(l, e):
    """(the expert as the 5090 and the 3080s hold him, the checkpoint's two fp32 globals)"""
    f, pair = G.checkpoint_to_marlin(expert(l, e))
    return {k: v[0] for k, v in f.items()}, pair


def load_layer_raw(ckpt, layer, experts, parts=("weight", "weight_scale", "weight_scale_2")):
    if tuple(parts) == ("weight_scale_2",):
        return {e: {p: {"weight_scale_2": torch.tensor(globals_of(layer, e)[int(p == "down_proj")], dtype=torch.float32)} for p in G.PROJ} for e in experts}
    return {e: {p: {s: expert(layer, e)[p][s] for s in parts} for p in G.PROJ} for e in experts}


class Ops(T16._Ops):
    """``nvfp4_sm70_prepare`` in the order the real one packs in (40 inputs by 32 rows, eight inputs in four bytes): with it the ingest writes what lies in Qwen's 1Cat form file (:func:`test_the_real_files`)."""

    def nvfp4_sm70_prepare(self, codes, scales, gs, interleaved):
        k, n = codes.shape
        q = codes.reshape(k // 40, 5, 8, n // 32, 32).permute(3, 0, 1, 4, 2)[..., [0, 2, 4, 6, 1, 3, 5, 7]].reshape(-1)
        return (q[0::2] | (q[1::2] << 4)).contiguous().view(torch.int32), scales.contiguous().clone(), torch.zeros(2, dtype=torch.int64)


class Lib:
    """What a V100's expert library is for the ingest and the landing area: ``N`` rows a layer, 1Cat's form."""

    form, fmt, interleaved, ckpt = "fast", "nvfp4", False, "/ckpt"

    def __init__(self, experts):
        self.dev, self.ops, self.layers = CPU, Ops(), list(range(L))
        self.experts, self.li, self.cap = {l: list(experts[l]) for l in self.layers}, {l: l for l in self.layers}, {l: N for l in self.layers}
        self.off, n = {l: l * N * NSH for l in self.layers}, L * N * NSH
        for f, shape, dt in (("w13", (2560, 40), torch.int32), ("w2", (160, 320), torch.int32), ("c13", (160, 320), torch.uint8), ("c2", (10, 2560), torch.uint8), ("g13", (2,), torch.float32), ("g2", (1,), torch.float32)):
            setattr(self, f, torch.zeros((n,) + shape, dtype=dt))
        self.g2l = torch.full((L, E), -1, dtype=torch.int32)
        self.perm13, self.perm2, self.gcol_gate = torch.arange(160 * 320), torch.arange(10 * 2560), torch.arange(320) < IS

    def view(self, l):
        a = self.off[l]
        return {f: getattr(self, f)[a: a + N * NSH] for f in RF.ONECAT}

    def row(self, l, j):
        return {f: v[j * NSH: (j + 1) * NSH] for f, v in self.view(l).items()}


def _ingest(lib):
    with T16._streams(), T16.mock.patch.object(torch.cuda, "synchronize", lambda *a: None):
        return G.V100Ingest(lib, log=None)


def _written(lib):
    """Its rows by the ingest's own writer."""
    ing = _ingest(lib)
    for l in lib.layers:
        for j, e in enumerate(lib.experts[l]):
            ing._write_slot(l, j, e, expert(l, e))
    return ing


@functools.lru_cache(maxsize=None)
def onecat(l, e):
    """The expert as a V100 holds him, by the ingest's own writer."""
    lib = _bench()[0]
    _bench()[1]._write_slot(l, 0, e, expert(l, e))
    return {f: t.clone() for f, t in lib.row(l, 0).items()}


@functools.lru_cache(maxsize=None)
def _bench():
    lib = Lib({k: [] for k in range(L)})
    return lib, _ingest(lib)


def filled(lib):
    """Its rows full of their experts, and the ingest over it."""
    for l in lib.layers:
        for j, e in enumerate(lib.experts[l]):
            for f, t in lib.row(l, j).items():
                t.copy_(onecat(l, e)[f])
    return _ingest(lib)


# ------------------------------------------------------------------------------------------------------------------------------------------------- the two forms
def test_an_expert_from_one_form_into_the_other_is_what_the_converters_make_of_him():
    ref = RF.Reform(CPU)
    for l, e in ((0, 3), (1, 77)):
        rec, pair = marlin(l, e)
        row = RF.row_like(onecat(l, e))
        ref.to_onecat(rec, row, pair)
        assert RF.differ(row, onecat(l, e)) == ""
        back = RF.fields_of(RF.record_room(CPU))
        ref.to_marlin(row, back)
        assert RF.differ(back, rec) == "" and bool(ref.same_expert(back, pair))
        assert not bool(ref.same_expert(back, marlin(l, e + 1)[1])), "another expert's globals"


def test_a_card_whose_library_packs_in_another_order_is_refused_by_name(monkeypatch):
    lib = Lib({l: [3, 4] for l in range(L)})
    _written(lib)
    room, ref = RF.record_room(CPU), RF.Reform(CPU)
    assert RF.prove(ref, lib, 1, 1, 4, room) == ""
    assert "w13" in RF.prove(ref, lib, 1, 1, 3, room), "another expert lies there than the books say"
    monkeypatch.setattr(Ops, "nvfp4_sm70_prepare", T16._Ops.nvfp4_sm70_prepare)
    _written(lib)
    assert "out of this card's form: w13" in RF.prove(ref, lib, 1, 1, 4, room)
    for kw in (dict(interleaved=True), dict(perm13=torch.arange(160 * 320).flip(0)), dict(perm2=torch.arange(10 * 2560).flip(0))):
        with pytest.raises(ValueError, match="another order|interleaved"):
            RF.Reform(CPU, **kw)


REAL = "/echt/paare.bin"


@pytest.mark.skipif(not os.path.exists(REAL), reason="the experts out of the two form files are not here")
def test_the_real_files():
    """24 experts, both ways; and the stand-in of ``nvfp4_sm70_prepare`` packs as the V100's library did when it wrote the 1Cat file."""
    ref, n = RF.Reform(CPU), 0
    with open(REAL, "rb") as f:
        head = json.loads(f.read(4096))
        for l, e in head["who"]:
            m, o = (torch.frombuffer(bytearray(f.read(head[k])), dtype=torch.uint8) for k in ("marlin", "onecat"))
            want, at = {}, 0
            for name, shape, dt in (("w13", (4, 2560, 40), torch.int32), ("w2", (4, 160, 320), torch.int32), ("c13", (4, 160, 320), torch.uint8), ("c2", (4, 10, 2560), torch.uint8),
                                    ("g13", (4, 2), torch.float32), ("g2", (4, 1), torch.float32)):
                nb = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
                want[name], at = o[at: at + nb].view(dt).view(shape), -(-(at + nb) // 64) * 64
            rec, pair = G.marlin_payload_views(m)
            row, back = RF.row_like(want), RF.fields_of(RF.record_room(CPU))
            ref.to_onecat(rec, row, pair), ref.to_marlin(want, back)
            assert RF.differ(row, want) == "" and RF.differ(back, rec) == "", (l, e)
            if n < 2:
                lib = Lib({k: [] for k in range(L)})
                ing = _ingest(lib)
                ing._write_slot(0, 0, e, ing.marlin_to_checkpoint(rec, pair))
                assert RF.differ(lib.row(0, 0), want) == "", (l, e)
            n += 1
    assert n == 24
