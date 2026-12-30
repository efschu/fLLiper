"""pd-v100 (21.12.2026): the dense store (formhp_pdv100_densestore, the P start must not pack on the CPU every time) -- built
once from a checkpoint on disk, read back by O_DIRECT where the file system takes it: a stage over a META model with the store's records
and layouts gives the loaded-and-packed stage's result bit for bit; the embedding / head equal the checkpoint's; a flipped byte fails its
crc by name; another checkpoint's file is refused."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_densestore as DS  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ckpt = WT.ckpt


def test_meta_stage_from_the_store_is_the_packed_stage(ckpt, tmp_path):
    params, w, cfg = ckpt
    d = str(tmp_path / "ck")
    WT._write_ckpt(d, params, w)
    path = DS.build(d, log=lambda s: None)
    store = DS.open_store(path, ckpt=d)
    ids = WT._model(ckpt).block_ids
    # the reference: loaded and packed on the CPU (worker test helper)
    ref = WT._staged(ckpt, [ids[0]])
    # the store's form: META modules + the store's records / layouts, the experts from the same TM source
    mm, cfg2 = DS.meta_model(d, ids[0], ids[-1], with_embed=False, with_head=False)
    full = WT._model(ckpt)
    st = WT._tm_stage(full)
    src, ordinal = WT._tm_source(full, st)
    kern = WT.CpuKernels(tm_stage=st)
    stage = W.PStage({i: mm.blocks[str(i)] for i in ids}, [ids[0]], "cpu", kern, tm=src, ordinal=ordinal,
                     records={i: store.record(i, pin=False) for i in ids}, layouts={i: store.layout(i) for i in ids})
    gdp = {i: B.new_gdp_state(full.blocks[str(i)].mixer, "cpu") for i in ids if full.blocks[str(i)].spec.mixer == M.MIXER_GDP}
    rows = WT._rows(full, cfg)
    outs = []
    pos = 0
    for c, x in enumerate(WT._inputs(cfg)):
        x, _ = stage.run_chunk(x, gdp, rows, pos, (4, 9) if c == 0 else ())
        outs.append(x)
        pos += int(x.shape[0])
    for a, b in zip(ref[0], outs):
        assert torch.equal(a, b)
    for i, st_ in gdp.items():
        assert torch.equal(st_.S, ref[1][i].S)
    assert torch.equal(store.extra("embed_tokens"), full.embed_tokens.data.half())
    assert torch.equal(store.extra("norm"), full.norm.data)


def test_flipped_byte_and_foreign_file(ckpt, tmp_path):
    params, w, cfg = ckpt
    d = str(tmp_path / "ck")
    WT._write_ckpt(d, params, w)
    path = DS.build(d, log=lambda s: None)
    store = DS.open_store(path, ckpt=d)
    b0 = sorted(int(x) for x in store.hdr["blocks"])[0]
    off = int(store.hdr["blocks"][str(b0)]["offset"]) + 33
    with open(path, "r+b") as f:
        f.seek(off)
        c = f.read(1)
        f.seek(off)
        f.write(bytes([c[0] ^ 0x40]))
    with pytest.raises(RuntimeError, match="crc"):
        DS.open_store(path, ckpt=d).record(b0, pin=False)
    other = str(tmp_path / "other")
    WT._write_ckpt(other, dict(params, norm_eps=2e-5), w)
    with pytest.raises(RuntimeError, match="another checkpoint"):
        DS.open_store(path, ckpt=other)


def _released_on_gc(store, b, monkeypatch):
    import gc

    from flliper.srt.layers.moe import formhp_formstore as FS

    calls = []
    real = FS.PinnedBlock.release
    monkeypatch.setattr(FS.PinnedBlock, "release", lambda self: (calls.append(self.nbytes), real(self))[1])
    rec = store.record(b, pin=True)
    n = int(rec.numel())
    del rec
    gc.collect()
    monkeypatch.setattr(FS.PinnedBlock, "release", real)
    return calls, n


def test_a_dropped_record_releases_its_pinned_block(ckpt, tmp_path, monkeypatch):
    """Device 21.12. (correct_run): a record dropped by GC unmapped its pinned pages WITHOUT cudaHostUnregister -- the next mapping
    at that address was "already registered" and H2D copies from it read the OLD pages (block 1 ran with block 0's weights). The record's
    tensor now releases its block (unregister, then unmap) when it goes. Mutant: no finalizer -> never released -- caught."""
    params, w, cfg = ckpt
    d = str(tmp_path / "ck")
    WT._write_ckpt(d, params, w)
    store = DS.open_store(DS.build(d, log=lambda s: None), ckpt=d)
    b = WT._model(ckpt).block_ids[0]
    calls, n = _released_on_gc(store, b, monkeypatch)
    assert len(calls) == 1 and calls[0] >= n
    import inspect

    src = inspect.getsource(DS.DenseStore._read)
    assert "weakref.finalize(out, _release, blk)" in src
    ns = dict(DS.__dict__)
    exec(compile("class _M:\n" + src.replace("weakref.finalize(out, _release, blk)", "pass"), "<mutant _read>", "exec"), ns)
    monkeypatch.setattr(DS.DenseStore, "_read", ns["_M"]._read)
    calls2, _ = _released_on_gc(store, b, monkeypatch)
    assert calls2 == []
