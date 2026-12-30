# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_densestore -- pd-v100 (21.12.2026): the dense parts of every block in the P worker's record form, prepared ONCE on the NVMe


Device 21.12.: a P start read the checkpoint's bf16 dense tensors and packed the MXFP8 projections by the model's rule on the CPU --
the host load went to 26.7. The record a block streams (formhp_pdv100_worker.pack_block: the MXFP8 packs + every other parameter in the P
model's dtype, one contiguous run) does not change between starts: it is built once here (the model's own loader and pack, the slow part,
once) and read back by O_DIRECT into pinned memory.

FILE ``<ckpt>/.formcache/pdv100-dense-v1.bin``: a 1-MiB JSON header (magic, the checkpoint fingerprint, per block its record's offset /
bytes / crc32 and its DenseLayout (fields, packed table, fp16 table), the embedding and the head's small tensors) and the records, each
4096-aligned. :func:`build` writes it (``python -m flliper.srt.formhp_pdv100_densestore build <ckpt>``, nice / ionice, CPU only);
:func:`open_store` + :meth:`DenseStore.record` read a block's record (O_DIRECT where the file system takes it) -- what PStage takes as
``records`` / ``layouts`` instead of packing.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import weakref
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

MARK = "PDV100-DENSESTORE"
MAGIC = "PDV100-DENSE"
VERSION = 1
HEADER = 1 << 20
NAME = "pdv100-dense"


def _fs():
    from flliper.srt.layers.moe import formhp_formstore as FS

    return FS


def _W():
    from flliper.srt import formhp_pdv100_worker as W

    return W


def default_path(ckpt: str) -> str:
    return os.path.join(ckpt, _fs().FORMCACHE_DIR, f"{NAME}-v{VERSION}.bin")


def _layout_json(lay) -> Dict[str, Any]:
    return {"fields": [dataclasses.asdict(f) for f in lay.fields], "packed": lay.packed, "packed_bytes": lay.packed_bytes, "fp16": lay.fp16,
            "fp16_bytes": lay.fp16_bytes}


def _layout_of(d: Dict[str, Any]):
    W = _W()
    fields = [W.DenseField(f["path"], f["kind"], tuple(int(x) for x in f["shape"]), f["dtype"]) for f in d["fields"]]
    return W.DenseLayout(fields, d["packed"], int(d["packed_bytes"]), d["fp16"], int(d["fp16_bytes"]))


def _align(n: int) -> int:
    return (int(n) + 4095) // 4096 * 4096


def build(ckpt: str, out: Optional[str] = None, log: Callable[[str], None] = print) -> str:
    """Every block's dense record (the model's own loader + MXFP8 pack, on the CPU, once) + the embedding (fp16) + the head's read / norm."""
    W = _W()
    FS = _fs()
    t0 = time.time()
    with open(os.path.join(ckpt, "params.json")) as f:
        from flliper.srt.configs import mistral_large_5 as C

        n_blocks = len(C.mistral_large_5_config_from_params(json.load(f)).blocks)
    m, cfg, _ = W.load_p_model(ckpt, 0, n_blocks - 1, with_embed=True, with_head=True, log=log)
    path = out or default_path(ckpt)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdr: Dict[str, Any] = {"magic": MAGIC, "version": VERSION, "fingerprint": FS.checkpoint_fingerprint(ckpt), "blocks": {}, "extra": {},
                           "complete": False}
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        off = HEADER
        for b in m.block_ids:
            blk = m.blocks[str(b)]
            lay = W.dense_layout(W.dense_fields(blk))
            rec = W.pack_block(blk, lay)
            mv = memoryview(rec.numpy())
            _pwrite_all(fd, mv, off)
            hdr["blocks"][str(b)] = {"offset": off, "nbytes": int(rec.numel()), "crc": zlib.crc32(mv), "layout": _layout_json(lay)}
            off += _align(rec.numel())
        for name, t in (("embed_tokens", m.embed_tokens.data.to(torch.float16)), ("readout_logit", m.readout_logit.data),
                        ("norm", m.norm.data)):
            raw = t.contiguous().view(torch.uint8).reshape(-1).cpu()
            mv = memoryview(raw.numpy())
            _pwrite_all(fd, mv, off)
            hdr["extra"][name] = {"offset": off, "nbytes": int(raw.numel()), "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                                  "crc": zlib.crc32(mv)}
            off += _align(raw.numel())
        os.ftruncate(fd, off)
        hdr["complete"] = True
        hdr["build_s"] = round(time.time() - t0, 1)
        raw = json.dumps(hdr).encode()
        if len(raw) >= HEADER:
            raise RuntimeError(f"{MARK}: header {len(raw)} B > {HEADER}")
        os.pwrite(fd, raw + b"\0" * (HEADER - len(raw)), 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    log(f"{MARK} built {path}: {len(hdr['blocks'])} blocks + embedding + head, {off / 2**30:.2f} GiB in {hdr['build_s']} s")
    return path


def _pwrite_all(fd: int, data: memoryview, off: int) -> None:
    while len(data):
        n = os.pwrite(fd, data, off)
        data, off = data[n:], off + n


class DenseStore:
    """A built file: :meth:`layout` (the block's DenseLayout), :meth:`record` (its bytes in pinned memory, crc checked), :meth:`extra`."""

    def __init__(self, path: str, hdr: Dict[str, Any]):
        self.path, self.hdr = path, hdr

    def layout(self, b: int):
        return _layout_of(self.hdr["blocks"][str(int(b))]["layout"])

    def _read(self, off: int, nbytes: int, crc: Optional[int], pin: bool) -> torch.Tensor:
        from flliper.srt import formhp_pdv100_store as ST

        FS = _fs()
        total = _align(nbytes)
        blk = FS.PinnedBlock(total) if pin else None
        buf = blk.t if blk is not None else torch.empty(total, dtype=torch.uint8)
        mv = blk.view(0, total) if blk is not None else memoryview(buf.numpy())
        ST._read_range(self.path, mv, off, True)
        out = buf[:nbytes]
        if crc is not None and zlib.crc32(memoryview(out.numpy())) != int(crc):
            raise RuntimeError(f"{MARK}: {self.path} record at {off} fails its crc -- rebuild the file")
        if blk is not None:
            out._pdv100_block = blk                 # the pinned mapping lives as long as the tensor
            # ... and is UNREGISTERED when it goes (device 21.12., correct_run: records dropped by GC unmapped their pages
            # without cudaHostUnregister -- the next mapping at the same address got "cudaHostRegister -> 712 already registered", and
            # every H2D copy from that address range (the next block's record, the loader's pageable tensors) read the OLD pages: block 1
            # computed with block 0's weights, block 2 with garbage -> NaN)
            weakref.finalize(out, _release, blk)
        return out

    def record(self, b: int, pin: bool = True, verify: bool = True) -> torch.Tensor:
        e = self.hdr["blocks"][str(int(b))]
        return self._read(int(e["offset"]), int(e["nbytes"]), int(e["crc"]) if verify else None, pin)

    def extra(self, name: str, verify: bool = True) -> torch.Tensor:
        e = self.hdr["extra"][name]
        raw = self._read(int(e["offset"]), int(e["nbytes"]), int(e["crc"]) if verify else None, False)
        return raw.view(getattr(torch, e["dtype"])).reshape(e["shape"]).clone()


def _release(blk) -> None:
    """A record's pinned block when its tensor goes: cudaHostUnregister, then the unmap (formhp_formstore.PinnedBlock.release)."""
    try:
        blk.release()
    except Exception:  # noqa: BLE001 -- a finalizer never raises
        pass


def open_store(path: str, ckpt: Optional[str] = None) -> DenseStore:
    with open(path, "rb") as f:
        raw = f.read(HEADER)
    hdr = json.loads(raw.split(b"\0", 1)[0].decode())
    if hdr.get("magic") != MAGIC or int(hdr.get("version", -1)) != VERSION or not hdr.get("complete"):
        raise RuntimeError(f"{MARK}: {path} is no complete dense store (magic {hdr.get('magic')}, complete {hdr.get('complete')})")
    if ckpt is not None and hdr.get("fingerprint") != _fs().checkpoint_fingerprint(ckpt):
        raise RuntimeError(f"{MARK}: {path} was built from another checkpoint")
    return DenseStore(path, hdr)


def meta_model(ckpt: str, first: int, last: int, with_embed: bool, with_head: bool):
    """The model module of blocks [first, last] on the META device (no parameter materialised: the dense store supplies the bytes)."""
    from flliper.srt.configs import mistral_large_5 as C
    from flliper.srt.models import mistral_large_5 as M

    with open(os.path.join(ckpt, "params.json")) as f:
        cfg = C.mistral_large_5_config_from_params(json.load(f))
    with torch.device("meta"):
        m = M.MistralLarge5TextModel(cfg, dtype=torch.float16, first_block=int(first), last_block=int(last), with_embed=bool(with_embed),
                                     with_head=bool(with_head))
    return m, cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="formhp_pdv100_densestore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("ckpt")
    b.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("PDV100_THREADS", "4")))
    build(a.ckpt, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
