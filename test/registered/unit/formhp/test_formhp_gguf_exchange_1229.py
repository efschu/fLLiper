# SPDX-License-Identifier: Apache-2.0
"""GGUF experts in the exchange: the checkpoint's bytes straight into a CPU row, from there into a card's row and back, and through the host's ring of records, bit for bit.

The rows of a layer have the size its ggml types give them, and layers differ: DeepSeek-V4.1 in UD-IQ1_S has three sizes. The 5090 and the 3080s hold gate and up as one field, a V100 holds them as two."""

from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_v100_formats_1107 as FT
import torch

from flliper.srt import expfmt as EF
from flliper.srt import formhp_construct as FC
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock
from flliper.srt.expfmt.loaders.gguf import open_checkpoint
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatStageRefused
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_formstore as FS
from flliper.srt.layers.moe import formhp_peer_ram as PR
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_swap_codec as SCD
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

QT = FT.QT
ONE, TWO = QT.IQ1_S, QT.IQ2_XXS
for _t in (ONE, TWO):
    FT._SCALE_FIELDS.setdefault(_t, (0,))                                 # (a block of either begins with its one fp16 scale)
#: UD-IQ1_S as its headers have it: all of one type, down of the larger one, all of the larger one
TYPES = [(ONE, ONE, ONE), (ONE, ONE, TWO), (TWO, TWO, TWO)]
SPLIT = [(ONE, ONE, ONE), (ONE, TWO, TWO)]                                  # (gate and up differ in one layer: every card of the boot keeps them apart)
H, I, E, K, S = 512, 256, 6, 2, 4


@pytest.fixture(params=[TYPES, SPLIT, "fused"], ids=["three sizes", "gate and up differ", "gate and up in one tensor"])
def model(request, tmp_path):
    fused, types = request.param == "fused", TYPES if request.param == "fused" else request.param
    d, bank = FT._mk_dir(tmp_path, types, H, I, E, K, fused=fused)
    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    EF.set_current(EF.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)
    yield d, bank, types
    EF.set_current(None)
    fg.set_boot_checkpoint(None)


def _row(layer, fill=0):
    gu, down = (int(np.prod(s)) for s in fg._GgufOps.cpu_row_geometry(layer))
    return torch.full((gu,), fill, dtype=torch.uint8), torch.full((down,), fill, dtype=torch.uint8)


def _at(addr, nb):
    return torch.frombuffer(bytearray((ctypes.c_uint8 * nb).from_address(addr)), dtype=torch.uint8)


def _bytes(bank, layer, e):
    return bank[layer]["gate"][e].tobytes() + bank[layer]["up"][e].tobytes(), bank[layer]["down"][e].tobytes()


def test_the_checkpoints_bytes_go_straight_into_the_row(model):
    d, bank, types = model
    read, (path,) = fg._GgufOps.cpu_row_reader(d), {r.file for r in open_checkpoint(d).refs.values()}
    for layer in range(len(types)):
        for e in range(E):
            gu, down = _row(layer, 255)
            read(layer, e, memoryview(gu.numpy()), memoryview(down.numpy()))
            assert (gu.numpy().tobytes(), down.numpy().tobytes()) == _bytes(bank, layer, e), (layer, e)
            again = _row(layer)
            for (off, n, part, at) in read.places_of(layer, e):              # (what the ring's copies out of a CPU row are told)
                with open(path, "rb") as f:
                    f.seek(off)
                    (again[0] if part == "gu" else again[1])[at:at + n] = torch.frombuffer(bytearray(f.read(n)), dtype=torch.uint8)
            assert torch.equal(again[0], gu) and torch.equal(again[1], down)
    gu, down = _row(0)
    with pytest.raises(ExpertFormatError, match="the row has"):
        read(0, 0, memoryview(gu.numpy())[:-1], memoryview(down.numpy()))
    with pytest.raises(ExpertFormatError, match="outside 0"):
        read(0, E, memoryview(gu.numpy()), memoryview(down.numpy()))
    read.close()


def _block(types, layer):
    """An arena of the 5090's or a 3080's, its rows full of something else."""
    tg, tu, td = (int(t.value) for t in types[layer])
    rb = fg.gt.row_bytes
    fields = dict(w1=torch.full((S, I, rb(tg, H)), 7, dtype=torch.uint8), w3=torch.full((S, I, rb(tu, H)), 7, dtype=torch.uint8)) if fg.split_gate_up() else dict(w13=torch.full((S, 2 * I, rb(tg, H)), 7, dtype=torch.uint8))
    return GgufArenaBlock(w2=torch.full((S, H, rb(td, I)), 7, dtype=torch.uint8), t1=tg, t3=tu, t2=td, **fields)


def _others(block, slot):
    return [t[[s for s in range(S) if s != slot]].clone() for t in block.tensors()] + [block.tt.clone()]


@pytest.mark.parametrize("way", ["the driver's copies", "through the page-locked rows"])
def test_out_of_the_ram_into_a_card_and_back(model, way):
    d, bank, types = model
    read = fg._GgufOps.cpu_row_reader(d)
    for layer in range(len(types)):
        block, slot, e = _block(types, layer), 2, layer + 1
        gu, down = _row(layer)
        read(layer, e, memoryview(gu.numpy()), memoryview(down.numpy()))
        before = _others(block, slot)
        if way == "the driver's copies":
            RF.ram_to_row(block, slot, layer, gu, down)
        else:
            for t, addr, nb in PR._parts(PR.Row(block, slot), layer, gu, down):
                t.copy_(_at(addr, nb))
        assert all(torch.equal(a, b) for a, b in zip(before, _others(block, slot)))                 # (nobody else's row, and nobody's types)
        gate, up, dn = (p[0].numpy().tobytes() for p in fg._GgufOps.marlin_to_projections(block, slot))
        assert (gate + up, dn) == _bytes(bank, layer, e), "what the card's kernel reads"
        back = _row(layer, 255)
        assert RF.row_to_ram(block, slot, layer, *back, None) is None
        assert torch.equal(back[0], gu) and torch.equal(back[1], down)
    read.close()


def test_out_of_the_ram_into_a_v100_and_back(model, tmp_path):
    d, bank, types = model
    x = FT.XG.V100ExpertsGguf(d, {l: [0, 1, 2] for l in range(len(types))}, FT.CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    read = fg._GgufOps.cpu_row_reader(d)
    for layer in range(len(types)):
        e, slot = 5 - layer, 3
        gu, down = _row(layer)
        read(layer, e, memoryview(gu.numpy()), memoryview(down.numpy()))
        x.write_slot(layer, slot, RF.fields_of_ram(x.read_slot(layer, slot), layer, gu, down))
        got = {f: t.numpy().tobytes() for f, t in x.read_slot(layer, slot).items()}
        assert (got["w1"] + got["w3"] if fg.split_gate_up() else got["w13"], got["w2"]) == _bytes(bank, layer, e)
        back = _row(layer, 255)
        RF.row_to_ram(dict(x.read_slot(layer, slot)), slot, layer, *back, None)
        assert torch.equal(back[0], gu) and torch.equal(back[1], down)
        for t, addr, nb in PR._parts(dict(x.read_slot(layer, slot)), layer, gu, down):
            assert torch.equal(t, _at(addr, nb))
    read.close()


def test_the_rows_of_deepseek_v41_in_ud_iq1_s(monkeypatch):
    """5120 x 2304: an expert of its three kinds of layers, to the byte."""
    monkeypatch.setitem(fg._BOOT, "geometry", (5120, 2304))
    monkeypatch.setitem(fg._BOOT, "types", {l: tuple(int(t.value) for t in TYPES[k]) for l, k in ((0, 0), (20, 1), (39, 2))})
    for layer, mib in ((0, 6.592), (20, 7.295), (39, 8.701)):
        lay = fg._GgufOps.cpu_row_fields(layer)
        assert sum(nb for _p, _a, nb in lay.values()) == fg.layer_bytes(5120, 2304, layer) and abs(fg.layer_bytes(5120, 2304, layer) / 2**20 - mib) < 6e-4
        for part, size in zip(("gu", "down"), (int(np.prod(s)) for s in fg._GgufOps.cpu_row_geometry(layer))):
            runs = sorted((at, nb) for p, at, nb in lay.values() if p == part)
            assert [a for a, _n in runs] == list(np.cumsum([0] + [n for _a, n in runs[:-1]])) and sum(n for _a, n in runs) == size      # (no gap, no overlap)


# ---------------------------------------------------------------------------------------------------------------------------------- the host's ring of records
def _blocks_of(bank, types):
    """The 5090's arenas with expert ``e`` in row ``e``."""
    out = {}
    for l, tt in enumerate(types):
        g, u, dn = (torch.from_numpy(bank[l][p].copy()) for p in ("gate", "up", "down"))
        out[l] = GgufArenaBlock(w2=dn, t1=int(tt[0].value), t3=int(tt[1].value), t2=int(tt[2].value), **(dict(w1=g, w3=u) if fg.split_gate_up() else dict(w13=torch.cat([g, u], 1))))
    return out


@pytest.fixture
def ring(model, monkeypatch):
    """(as the start attaches it) the driver with its ring, the blocks, the codec of the exchange"""
    d, bank, types = model
    monkeypatch.setenv("FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB", "1")
    blocks = _blocks_of(bank, types)
    drv, codec = NS(), SCD.MarlinPayloadCodec.from_blocks(blocks)
    FC._attach_host_marlin_formstore(drv, NS(codec=codec, path=""), d)
    yield drv, blocks, codec, d, bank, types
    drv.form_marlin.ring.release()


def _packed(blocks, codec, l, e):
    c, b = codec.for_layer(l), blocks[l]
    return SCD.pack_record(c, {f: getattr(b, f)[e] for f in c.fields}, None)[: c.exact_off + 8]


def test_the_ring_needs_no_file_and_its_records_are_the_exchanges(ring):
    drv, blocks, codec, d, bank, types = ring
    fs = drv.form_marlin
    assert not os.path.exists(os.path.join(d, FS.FORMCACHE_DIR)) and fs.n_slots < fs.L * fs.E                      # (nothing written beside the checkpoint; and a place in the ring has records of every size in turn)
    assert FS.there(fs.path, FS.host_form("gguf")) and not FS.there(FS.default_path(d, FS.FORM_PAYLOAD_EXL3), FS.FORM_PAYLOAD_EXL3) and not FS.there("", FS.FORM_PAYLOAD_GGUF)
    for _again in range(2):
        for l in range(fs.L):
            for e in range(fs.E):
                rec, want = fs.get(l, e), _packed(blocks, codec, l, e)
                assert torch.equal(rec[: want.numel()], want), (l, e)
                fs.release_now(l, e)
    assert fs.stats["misses"] > fs.L * fs.E and fs.stats["read_bytes"] == sum(fs.stats["misses"] // (fs.L * fs.E) * fg.layer_bytes(H, I, l) * E for l in range(fs.L))


def test_a_record_lands_on_every_kind_of_card(ring):
    drv, blocks, codec, d, bank, types = ring
    x = FT.XG.V100ExpertsGguf(d, {l: [0, 1] for l in range(len(types))}, FT.CPU, selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    ing = RAW.V100RawIngest(x, log=None)
    assert ing.codec.nbytes == codec.nbytes == drv.form_marlin.rec_bytes and FS.one_form(ing.codec.fmt) and BP._one_form_ingest(NS(ing=ing))
    for l in range(len(types)):
        block = _block(types, l)
        assert SC.form_land_rows(drv.form_marlin, block, [1, 3], [(l, 4), (l, 2)], codec.for_layer(l))
        for row, e in ((1, 4), (3, 2)):
            gate, up, dn = (p[0].numpy().tobytes() for p in fg._GgufOps.marlin_to_projections(block, row))
            assert (gate + up, dn) == _bytes(bank, l, e)
        assert ing.ingest_payload(l, 5, drv.form_marlin.get(l, 5), slot=2) == 2
        drv.form_marlin.release_now(l, 5)
        back = _row(l)
        RF.row_to_ram(dict(x.read_slot(l, 2)), 2, l, *back, None)
        assert (back[0].numpy().tobytes(), back[1].numpy().tobytes()) == _bytes(bank, l, 5)


def test_an_expert_in_ram_comes_into_the_ring_from_there(ring):
    drv, blocks, codec, d, bank, types = ring
    fs, L = drv.form_marlin, len(types)
    rows = {l: [NS(gu=torch.from_numpy(np.frombuffer(_bytes(bank, l, e)[0], np.uint8).copy()), down=torch.from_numpy(np.frombuffer(_bytes(bank, l, e)[1], np.uint8).copy())) for e in range(E)] for l in range(L)}
    seq = {"n": 0}
    drv.executor = NS(tables=NS(tier_of=np.full((L, E), 3), cpu_row=np.tile(np.arange(E), (L, 1))))
    drv.store, drv._row_backed = NS(cpu=rows, row_seq=lambda l, r: seq["n"]), lambda l, r: True
    assert RF.attach_ram_source(drv)
    for l in range(L):
        for e in range(E):
            want = _packed(blocks, codec, l, e)
            assert torch.equal(fs.get(l, e)[: want.numel()], want)
            fs.release_now(l, e)
    assert fs.stats["ram_reads"] == L * E and fs.stats["read_bytes"] == 0
    seq["n"] = 1                                                                 # (somebody writes there: the file has him)
    assert torch.equal(fs.get(0, 0)[: _packed(blocks, codec, 0, 0).numel()], _packed(blocks, codec, 0, 0)) and fs.stats["read_bytes"] > 0


def test_a_record_the_checkpoint_does_not_fit_is_refused(model):
    d, bank, types = model
    blocks = _blocks_of(bank, types)
    blocks[1] = GgufArenaBlock(w2=blocks[1].w2[:, :-1], t1=blocks[1].t1, t3=blocks[1].t3, t2=blocks[1].t2, w13=blocks[1].w13, w1=blocks[1].w1, w3=blocks[1].w3)
    drv = NS()
    FC._attach_host_marlin_formstore(drv, NS(codec=SCD.MarlinPayloadCodec.from_blocks(blocks), path=""), d)
    assert drv.form_marlin is None
    with pytest.raises(FS.FormStoreError, match="layer 1: down is"):
        FS.gguf_index(d, SCD.MarlinPayloadCodec.from_blocks(blocks), {}, [], 0, 0)


def test_nobody_looks_for_records_in_a_file_that_has_none(ring, monkeypatch):
    from flliper.srt import formhp_pf2b_formdirect as FD

    monkeypatch.setattr(FD, "on", lambda: True)
    assert FD.for_store(ring[0].form_marlin) is None


def test_a_prompts_experts_come_out_of_the_ring_as_the_layers_block(ring, monkeypatch):
    """The block is made before the records are in it, over memory nobody has written: what is in its types row then says nothing."""
    drv, blocks, codec, d, bank, types = ring
    ids, real = np.array([5, 2, 0, -1]), torch.empty                             # (CPU row -> expert)
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": drv.form_marlin, "codec_fn": lambda l: codec.for_layer(int(l)), "row_expert_fn": lambda l: ids})
    monkeypatch.setattr(CS, "form_ring_only_on", lambda: False)
    if fg.split_gate_up():
        with pytest.raises(FormatStageRefused, match="stage cold"):               # (no prompt's stream for such a checkpoint, and it says so)
            CS.GpuStreamColdWave({}, device="cpu", pin=False, copy_stream=False, prefetch=False)
        return
    cs = CS.GpuStreamColdWave({}, device="cpu", pin=False, copy_stream=False, prefetch=False)
    for what in (-1, 0, int(ONE.value)):
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", lambda *a, **k: (lambda t: t.fill_(what & 255 if t.dtype == torch.uint8 else what))(real(*a, **k)))
            got = [cs._form_grouped(l, [(0, 1), (2,)], 2, None) for l in range(len(types))]
        for l, blk in enumerate(got):
            assert isinstance(blk, GgufArenaBlock) and (blk.t1, blk.t3, blk.t2) == tuple(int(t.value) for t in types[l]) and blk.tt[:3].tolist() == [[blk.t1, blk.t3, blk.t2]] * 3
            for row, e in ((0, 5), (1, 2), (2, 0)):
                gate, up, dn = (p[0].numpy().tobytes() for p in fg._GgufOps.marlin_to_projections(blk, row))
                assert (gate + up, dn) == _bytes(bank, l, e), (what, l, row)
    assert cs.stats["form_layers"] == 3 * len(types) and not cs.stats.get("form_layout")
