# SPDX-License-Identifier: Apache-2.0
"""formhp-gguf-mover-1031: the swap mover's card-side converters for GGUF (``ExpertFormat.device_mover``).

GGUF rows and GGUF arena are the same ggml bytes; what changes per layer is the ggml type triple (row widths). The device converters
are byte copies on the mover's device, cut by the layer's geometry, and the mover groups a batch by type triple. Pinned here:
bit-equal to the per-expert reference converters on EVERY layer of the synthetic checkpoint (two different type triples), across a
batch that MIXES layers, for the split field set (gate / up of different types: w1 / w3 + flat CPU rows), fdev_selfcheck checking
one layer per type triple and catching a broken converter by name, and the Notaus. CPU tensors only (device="cpu": the same
code the card runs)."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_conformance_synth_1031 as Y  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402

CASE = next(c for c in Y.CASES if c.id == "gguf")
NE = Y.EXPERTS


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = Y.Data(CASE)
    d.root = d.write(str(tmp_path_factory.mktemp("gguf_mover")))
    return d


@pytest.fixture
def fmt(data):
    from flliper.srt.expfmt.formats import gguf as fg

    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    f = E.activate_from_checkpoint(data.root)
    yield f
    E.set_current(None)
    fg.set_boot_checkpoint(None)


def _arena(fmt, data, layer):
    return fmt.native_to_marlin(fmt.native_block(data.experts(layer)))


def _b(t):
    return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def _same_rows(a, b, msg=""):
    assert a.types == b.types and (a.n_embd, a.n_ff) == (b.n_embd, b.n_ff), msg
    for f in ("gu", "down"):
        assert tuple(getattr(a, f).shape) == tuple(getattr(b, f).shape), f"{msg} {f} shape"
        assert torch.equal(_b(getattr(a, f)), _b(getattr(b, f))), f"{msg} {f}"


def _same_payload(a, b, msg=""):
    assert set(a) == set(b), (msg, sorted(a), sorted(b))
    for f in a:
        assert torch.equal(_b(a[f]), _b(b[f])), f"{msg} field {f}"


def _movers():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ref = sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=2 * NE)
    card = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2 * NE)
    return sc, ref, card


def test_gguf_has_a_device_mover_and_says_convert_gpu(fmt):
    assert fmt.device_mover and not fmt.gpu_layout_kernels
    _sc, _ref, card = _movers()
    assert card.fdev is not None and card.convert_label == "gpu", card.why_cpu


@pytest.mark.parametrize("layer", [0, 1])
def test_every_layer_arena_to_rows_to_arena_equals_the_reference(fmt, data, layer):
    _sc, ref, card = _movers()
    blk = _arena(fmt, data, layer)
    ids = list(range(NE))
    rr, rc = ref.slots_to_cpu(blk, ids), card.slots_to_cpu(blk, ids)
    for s, (a, b) in enumerate(zip(rr, rc)):
        _same_rows(a, b, f"layer {layer} slot {s}")
    for s, ((fa, ea), (fb, eb)) in enumerate(zip(ref.cpu_to_marlin(rr), card.cpu_to_marlin(rr))):
        _same_payload(fa, fb, f"layer {layer} slot {s}")
        assert all(x != x for x in ea) and all(x != x for x in eb)
    # a subset in another order, through the payload entry point
    sub = [3, 0, 2]
    for a, b in zip(ref.slots_to_cpu(blk, sub), card.slots_to_cpu(blk, sub)):
        _same_rows(a, b, f"layer {layer} subset")


def test_a_batch_mixing_layers_of_different_types_is_converted_in_groups_in_order(fmt, data):
    _sc, ref, card = _movers()
    b0, b1 = _arena(fmt, data, 0), _arena(fmt, data, 1)
    assert fmt.layer_descriptor(0).gguf_type != fmt.layer_descriptor(1).gguf_type
    rows = ref.slots_to_cpu(b0, [0, 1]) + ref.slots_to_cpu(b1, [2, 3]) + ref.slots_to_cpu(b0, [3])   # types: A A B B A
    got = card.cpu_to_marlin(rows)
    want = ref.cpu_to_marlin(rows)
    for i, ((fa, _x), (fb, _y)) in enumerate(zip(want, got)):
        _same_payload(fa, fb, f"mixed batch #{i}")
    pls = [(f, ex) for f, ex in want]
    back_ref, back_card = ref.marlin_to_cpu(pls), card.marlin_to_cpu(pls)
    assert len(back_card) == 5
    for i, (a, b) in enumerate(zip(back_ref, back_card)):
        _same_rows(a, b, f"mixed payloads #{i}")
        _same_rows(a, rows[i], f"mixed payloads #{i} vs the rows they came from")


def test_split_field_set_gate_up_of_different_types(fmt, data, monkeypatch):
    """Some layer has gate != up: every arena of the boot keeps w1 / w3 apart and the CPU rows are the flat gate + up bytes."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.formats import gguf_types as gt
    from flliper.srt.expfmt.kernel_impl.gguf_cpu import GgufCpuRows
    from gguf.constants import GGMLQuantizationType as Q

    monkeypatch.setattr(fg, "split_gate_up", lambda: True)
    h, i = Y.H, Y.I
    tg, tu, td = int(Q.IQ4_XS), int(Q.IQ4_NL), int(Q.Q8_0)
    g = torch.Generator().manual_seed(7)
    rows = []
    for _ in range(3):
        gu = torch.randint(0, 256, (i * (gt.row_bytes(tg, h) + gt.row_bytes(tu, h)),), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (h, gt.row_bytes(td, i)), dtype=torch.uint8, generator=g)
        rows.append(GgufCpuRows(gu, dn, tg, tu, td, h, i))
    _sc, ref, card = _movers()
    want, got = ref.cpu_to_marlin(rows), card.cpu_to_marlin(rows)
    for k, ((fa, _x), (fb, _y)) in enumerate(zip(want, got)):
        assert set(fa) == {"w1", "w3", "w2", "tt"}
        _same_payload(fa, fb, f"split #{k}")
    back = card.marlin_to_cpu(got)
    for k, (a, r) in enumerate(zip(back, rows)):
        _same_rows(a, r, f"split rows #{k}")
    # one split block with the equal-type layer-0 rows too (tg == tu but the boot keeps w1 / w3)
    blk = _arena(fmt, data, 0)
    assert blk.w13 is None and blk.w1 is not None
    for a, b in zip(ref.slots_to_cpu(blk, [0, 1]), card.slots_to_cpu(blk, [0, 1])):
        _same_rows(a, b, "split equal-type block")


def test_fdev_selfcheck_checks_one_layer_per_type_triple_and_names_a_wrong_converter(fmt, data, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg

    sc, _ref, card = _movers()
    arenas = types.SimpleNamespace(blocks={0: _arena(fmt, data, 0), 1: _arena(fmt, data, 1)})
    assert sc._fdev_selfcheck_layers(arenas, None) == [0, 1]
    assert sc._fdev_selfcheck_layers(arenas, 1) == [1]
    assert sc.mover_selfcheck(card, arenas, None) is None
    real = fg._GgufOps.device_marlin_to_rows

    # the second layer's converter is wrong: flip a byte of its rows, the first layer's stay right
    def broken2(block, ids=None):
        gu, dn = real(block, ids)
        if int(block.t1) == fg.boot_types()[1][0]:
            gu = gu.clone()
            gu.view(-1)[3] ^= 1
        return gu, dn

    monkeypatch.setattr(fg._GgufOps, "device_marlin_to_rows", staticmethod(broken2))
    why = sc.mover_selfcheck(card, arenas, None)
    assert why is not None and "layer 1" in why and "differs" in why, why
    card.disable_gpu(f"self-check FAILED ({why})")
    assert card.fdev is None and card.convert_label == "cpu"


def test_notaus_takes_the_reference_converters(fmt, monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_FMT_DEVICE", "0")
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu")
    assert mv.fdev is None and mv.convert_label == "cpu"


def test_a_rows_batch_of_two_types_in_one_stacked_call_is_refused_by_name(fmt, data):
    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, 0), [0]) + ref.slots_to_cpu(_arena(fmt, data, 1), [0])
    with pytest.raises(Exception, match="ONE geometry / type"):
        card.cpu_to_marlin_stacked(rows)


def test_a_mailbox_run_mixing_layers_lands_as_cpu_rows_through_the_device_converters(monkeypatch):
    """``rows_to_cpu`` on a layered codec: each slot's header names its layer, the layer's own types go into the payload's tt (formb222)
    and the device converters give the reference path's rows bit for bit."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
    from flliper.srt.expfmt.formats import gguf_types as gt

    types_ = {0: (21, 21, 20), 1: (23, 23, 8), 2: (21, 21, 8)}
    monkeypatch.setitem(fg._BOOT, "types", types_)
    monkeypatch.setitem(fg._BOOT, "geometry", (Y.H, Y.I))
    prev = E.current() if hasattr(E, "current") else None
    E.set_current(E.FORMATS["gguf"])
    try:
        sc, ref, card = _movers()
        g = torch.Generator().manual_seed(11)

        def proj(t, r, c):
            return fg._projection(torch.randint(0, 256, (r, gt.row_bytes(t, c)), dtype=torch.uint8, generator=g), t)

        blocks = {l: ga.block_from_projections([(proj(tg, Y.I, Y.H), proj(tu, Y.I, Y.H), proj(td, Y.H, Y.I)) for _ in range(4)])
                  for l, (tg, tu, td) in types_.items()}
        t = sc.MarlinPayloadCodec.from_blocks(blocks)
        stride = sc._align(sc._HDR_BYTES + t.nbytes, sc._SLOT_ALIGN)
        order = [(0, 1), (1, 3), (2, 0), (1, 2), (0, 3)]
        items = [(blocks[l], a, j) for j, (l, a) in enumerate(order)]
        rows = torch.zeros((len(items), stride), dtype=torch.uint8)
        sc.pack_rows_multi(t, items, rows)
        for j, (l, a) in enumerate(order):   # the slot headers name the layer (job, layer, expert, valid)
            rows[j, :16].view(torch.int32)[:] = torch.tensor([1, l, a, 1], dtype=torch.int32)
        want, got = ref.rows_to_cpu(t, rows), card.rows_to_cpu(t, rows)
        assert len(got) == len(order)
        for j, (a, b) in enumerate(zip(want, got)):
            _same_rows(a, b, f"run slot {j} (layer {order[j][0]})")
            assert a.types == types_[order[j][0]]
    finally:
        E.set_current(prev)
