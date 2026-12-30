# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the GGUF load adapter -- a GGUF checkpoint's routed experts into the canonical record, values
unchanged (the codes are the checkpoint's ggml block bytes, sliced, never converted).

A GGUF model directory for Form B is the "sibling" layout Form A already boots (gguf_qwen4exp, G1/G4): ``config.json`` + tokenizer
next to the ``*.gguf`` shard(s) (or symlinks to them). The experts are 3-D tensors ``blk.<L>.ffn_{gate,up,down}_exps.weight``
(or the fused ``ffn_gate_up_exps``: gate rows first, llama.cpp ``build_moe_ffn``), dims ``[cols, rows, E]``, ggml type per
tensor. One expert projection = rows ``[e*R, (e+1)*R)`` of the tensor = ``R * row_bytes`` contiguous bytes; the record carries
them as ``Projection(codes=uint8 [R, row_bytes], scales=empty, factor=1.0, extra=<ggml type id>)`` -- the scales live inside
the blocks, the type rides in ``extra`` through every stage.

Fremdprojekte: gguf-py ``GGUFReader`` (llama.cpp, MIT) for the header and the memory map; the shard / layout helpers of this tree
(layers/moe/gguf_layout.py: source_files, header_digest, gguf_layout_tag -- G4); the tensor naming of llama.cpp (llama-arch.cpp).
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

__all__ = ["GgufCheckpoint", "GgufExpertSource", "TensorRef", "detect_gguf", "open_checkpoint", "PROJS", "GgufAdapterError",
           "checkpoint_dir", "GgufCensus", "dense_census"]

PROJS = ("gate_proj", "up_proj", "down_proj")
_EXPERT_RE = re.compile(r"^blk\.(?P<layer>\d+)\.ffn_(?P<proj>gate_up|gate|up|down)_exps\.weight$")
_GGUF_PROJ = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}


class GgufAdapterError(ValueError):
    """A GGUF set without routed experts, an incomplete set, or a projection that is not there (named, never guessed)."""


@dataclass(frozen=True)
class TensorRef:
    """One expert tensor: where it lives and how it is cut. ``row_offset`` / ``rows`` select gate or up of a fused gate_up."""

    name: str
    file: str
    ggml_type: int
    cols: int
    rows: int           # rows of ONE expert of this projection
    experts: int
    row_offset: int = 0  # first row of this projection inside one expert of the tensor (fused gate_up: 0 / n_ff)
    tensor_rows: int = 0  # rows of one expert in the TENSOR (fused: 2 * n_ff)


class GgufCheckpoint:
    """The tensor directory of a GGUF set (header only) and memory-mapped access to one expert's bytes.

    Thread-safe: the readers are opened once under a lock; slicing a read-only ``np.memmap`` from several threads is safe."""

    def __init__(self, model_dir: str):
        from flliper.srt.layers.moe import gguf_layout

        self.model_dir = model_dir = gguf_layout.experts_source(model_dir)
        self.files: List[str] = gguf_layout.source_files(model_dir)
        if not self.files:
            raise GgufAdapterError(f"{model_dir}: no .gguf files")
        self._lock = threading.Lock()
        self._readers: Dict[str, object] = {}
        self.refs: Dict[Tuple[int, str], TensorRef] = {}
        self._scan()

    # ---- directory ----------------------------------------------------------------------------------------------------
    def _reader(self, path: str):
        r = self._readers.get(path)
        if r is None:
            with self._lock:
                r = self._readers.get(path)
                if r is None:
                    import gguf

                    r = gguf.GGUFReader(path, "r")
                    self._readers[path] = r
        return r

    def _scan(self) -> None:
        from flliper.srt.layers.moe import gguf_layout

        for path in self.files:
            if len(self.files) > 1 and not any(_EXPERT_RE.match(t[0]) for t in gguf_layout.read_header(path)[1]):
                continue                                         # (the first part of a set has the vocabulary and no tensor: gguf-py reads at it for ten seconds)
            for t in self._reader(path).tensors:
                m = _EXPERT_RE.match(t.name)
                if m is None:
                    continue
                layer, proj = int(m.group("layer")), m.group("proj")
                dims = [int(x) for x in t.shape]
                if len(dims) != 3:
                    raise GgufAdapterError(f"{t.name}: expert tensor with dims {dims} (expected [cols, rows, experts])")
                cols, rows, experts = dims
                gt = int(t.tensor_type)
                if proj == "gate_up":
                    if rows % 2:
                        raise GgufAdapterError(f"{t.name}: fused gate_up with an odd row count {rows}")
                    half = rows // 2
                    self.refs[(layer, "gate")] = TensorRef(t.name, path, gt, cols, half, experts, 0, rows)
                    self.refs[(layer, "up")] = TensorRef(t.name, path, gt, cols, half, experts, half, rows)
                else:
                    self.refs[(layer, proj)] = TensorRef(t.name, path, gt, cols, rows, experts, 0, rows)
        if not self.refs:
            raise GgufAdapterError(f"{self.model_dir}: GGUF set without routed expert tensors (blk.N.ffn_*_exps.weight)")
        for layer in self.layers:
            for p in ("gate", "up", "down"):
                if (layer, p) not in self.refs:
                    raise GgufAdapterError(f"{self.model_dir}: layer {layer} has no {p} expert tensor")

    @property
    def layers(self) -> List[int]:
        return sorted({l for l, _p in self.refs})

    @property
    def num_experts(self) -> int:
        return int(next(iter(self.refs.values())).experts)

    def ref(self, layer: int, proj: str) -> TensorRef:
        p = _GGUF_PROJ.get(proj, proj)
        try:
            return self.refs[(int(layer), p)]
        except KeyError:
            raise GgufAdapterError(f"no GGUF expert tensor for layer={layer} proj={proj}") from None

    def types(self, layer: int) -> Tuple[int, int, int]:
        """(gate, up, down) ggml type ids of ``layer``."""
        return tuple(self.ref(layer, p).ggml_type for p in ("gate", "up", "down"))  # type: ignore[return-value]

    def type_table(self) -> Dict[int, Tuple[int, int, int]]:
        return {l: self.types(l) for l in self.layers}

    def row_bytes(self, layer: int, proj: str) -> int:
        from flliper.srt.expfmt.formats.gguf_types import row_bytes

        r = self.ref(layer, proj)
        return row_bytes(r.ggml_type, r.cols)

    def expert_bytes(self, layer: int) -> int:
        """Checkpoint bytes of ONE expert of ``layer`` (gate + up + down blocks; the scales are inside)."""
        return sum(self.ref(layer, p).rows * self.row_bytes(layer, p) for p in ("gate", "up", "down"))

    def geometry(self) -> Tuple[int, int]:
        """(hidden, inter) -- every layer must agree (named error otherwise)."""
        hs = {(self.ref(l, "gate").cols, self.ref(l, "gate").rows) for l in self.layers}
        if len(hs) != 1:
            raise GgufAdapterError(f"expert geometry differs across layers: {sorted(hs)}")
        return next(iter(hs))

    # ---- one expert ---------------------------------------------------------------------------------------------------
    def run_of(self, layer: int, proj: str) -> Tuple[str, int, int, int]:
        """(file, offset of expert 0's first byte in it, bytes from one expert to the next, bytes of one expert) of a projection: an expert of it is ONE run of the file."""
        r, rb = self.ref(layer, proj), self.row_bytes(layer, proj)
        at = next(int(t.data_offset) for t in self._reader(r.file).tensors if t.name == r.name)
        return r.file, at + r.row_offset * rb, (r.tensor_rows or r.rows) * rb, r.rows * rb

    def projection_bytes(self, layer: int, expert: int, proj: str):
        """uint8 numpy VIEW [R, row_bytes] of one expert projection (memory map, no copy)."""
        r = self.ref(layer, proj)
        if not (0 <= int(expert) < r.experts):
            raise GgufAdapterError(f"expert {expert} outside 0..{r.experts - 1}")
        data = None
        for t in self._reader(r.file).tensors:
            if t.name == r.name:
                data = t.data
                break
        if data is None:  # pragma: no cover -- the scan saw it
            raise GgufAdapterError(f"{r.name} vanished from {r.file}")
        rb = self.row_bytes(layer, proj)
        if tuple(data.shape) != (r.experts, r.tensor_rows, rb):
            raise GgufAdapterError(f"{r.name}: data {tuple(data.shape)} != ({r.experts}, {r.tensor_rows}, {rb})")
        return data[int(expert), r.row_offset:r.row_offset + r.rows]

    def read_projection(self, layer: int, expert: int, proj: str):
        """The canonical :class:`Projection` of one expert projection (codes copied out of the map)."""
        import numpy as np
        import torch

        from flliper.srt.expfmt.record import Projection

        r = self.ref(layer, proj)
        codes = torch.from_numpy(np.array(self.projection_bytes(layer, expert, proj), copy=True))
        return Projection(codes, torch.empty((r.rows, 0), dtype=torch.uint8), 1.0, None, None, int(r.ggml_type))

    def drop_page_cache(self, layer: int) -> None:
        """POSIX_FADV_DONTNEED over the byte range of ``layer``'s expert tensors (the build streams 50+ GB once)."""
        for p in ("gate", "up", "down"):
            r = self.ref(layer, p)
            for t in self._reader(r.file).tensors:
                if t.name == r.name:
                    try:
                        fd = os.open(r.file, os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd, int(t.data_offset), int(t.n_bytes), os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(fd)
                    except (OSError, AttributeError):
                        pass
                    break


def checkpoint_dir(model_path: Optional[str]) -> str:
    """The checkpoint DIRECTORY of a model path. A GGUF boot hands the server the metadata ``.gguf`` FILE (the GGUF model loader
    takes files only, ``loader.GGUFModelLoader._prepare_weights``); every Form B consumer of ``model_dir`` reads the directory
    next to it -- the sibling layout (config.json + tokenizer + the ``.gguf`` set, G1/G4). A directory / '' passes unchanged."""
    p = str(model_path or "")
    if p and p.endswith(".gguf") and os.path.isfile(p):
        return os.path.dirname(os.path.abspath(p))
    return p


_OPEN: Dict[str, GgufCheckpoint] = {}
_OPEN_LOCK = threading.Lock()


def open_checkpoint(model_dir: str) -> GgufCheckpoint:
    """One GgufCheckpoint per directory and process (the header is parsed once)."""
    from flliper.srt.layers.moe import gguf_layout

    key = os.path.realpath(gguf_layout.experts_source(model_dir))
    with _OPEN_LOCK:
        c = _OPEN.get(key)
        if c is None:
            c = GgufCheckpoint(model_dir)
            _OPEN[key] = c
        return c


def detect_gguf(model_dir: Optional[str]) -> Optional[str]:
    """Evidence string when ``model_dir`` is a GGUF set with routed experts, else None (an unreadable GGUF set raises: a
    GGUF directory must never fall through to another format's detection)."""
    if not model_dir:
        return None
    from flliper.srt.layers.moe import gguf_layout

    try:
        files = gguf_layout.source_files(gguf_layout.experts_source(model_dir))
    except gguf_layout.GGUFLayoutError as exc:
        raise GgufAdapterError(str(exc)) from exc
    if not files:
        return None
    ck = open_checkpoint(model_dir)
    from flliper.srt.expfmt.formats.gguf_types import ggml_type

    census: Dict[str, int] = {}
    for l in ck.layers:
        for p, t in zip(("gate", "up", "down"), ck.types(l)):
            k = f"{p}:{ggml_type(t).name}"
            census[k] = census.get(k, 0) + 1
    h, i = ck.geometry()
    return (f"GGUF {len(files)} file(s), {len(ck.layers)} expert layers x {ck.num_experts} experts, H={h} I={i}, types "
            + ", ".join(f"{k} x{v}" for k, v in sorted(census.items())))


class GgufExpertSource:
    """``native_expert(layer, expert)`` / ``layer_done(layer)`` of a GGUF checkpoint -- the duck type the construction's and the
    CPU store's sources have (formhp_construct.CheckpointExpertSource, formhp_cpu_store.ThreadShardSource)."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.ck = open_checkpoint(model_dir)

    def native_expert(self, layer: int, expert: int):
        from flliper.srt.formhp_construct import NativeExpert

        g, u, d = (self.ck.read_projection(layer, expert, p) for p in PROJS)
        return NativeExpert(g, u, d)

    def layer_done(self, layer: int) -> None:
        self.ck.drop_page_cache(layer)


# ====================================================================================================================
# formhp-planfmt-1031: the bytes of everything that is NOT a routed expert, read off the header (the plan's dense / head / PLE
# posts of a checkpoint with no safetensors headers: a GGUF was planned with the NVFP4 export's seeds -- dense 6.85 + heads 2.37 =
# 9.22 GiB booked against 5.39 GiB on the card, formb218 FORMHP-LOAD-LEDGER rank 0)
# ====================================================================================================================
_NEXTN_RE = re.compile(r"(^|\.)nextn(\.|_)|^mtp\.")
_PLE_TABLE_RE = re.compile(r"(^|\.)per_layer_token_embd\.weight$")


@dataclass(frozen=True)
class GgufCensus:
    """Bytes of a GGUF set by role, from its tensor directories (the header only, never a tensor byte): ``dense`` = every tensor the
    HOST loads besides the vocabulary and the PLE table (attention / GDN / hyper-connection / shared experts / routers / norms), ``heads``
    = token_embd + output, ``ple_table`` = ``per_layer_token_embd`` (a mapped, reclaimable table -- the PLE offload), ``mtp`` = the NEXTN
    block, ``visual`` = vision tensors inside the set, ``experts`` = the routed experts. As shipped: a ggml type keeps its blocks."""

    dense: int
    heads: int
    ple_table: int
    mtp: int
    visual: int
    experts: int
    tensors: int
    files: int


_CENSUS_CACHE: Dict[Tuple, GgufCensus] = {}


def dense_census(model_dir: str) -> GgufCensus:
    """The :class:`GgufCensus` of the ``.gguf`` set at ``model_dir`` (a directory, or one part's path). Stdlib header reader of
    ``layers/moe/gguf_layout`` (the three parts of the unsloth export in 0.4 s -- gguf-py's reader spends 10 s per part on the
    vocabulary arrays); ggml byte sizes from ``pdflip.model_profile.GGML_TYPES`` (the tree's one table). Raises
    :class:`GgufAdapterError` by name for a set it cannot read or a type it does not know -- never a guess."""
    from flliper.srt.layers.moe import gguf_layout as gl
    from flliper.srt.pdflip.model_profile import GGML_TYPES

    files = gl.source_files(model_dir)
    if not files:
        raise GgufAdapterError(f"{model_dir}: no .gguf files")
    key = tuple((os.path.realpath(f), os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files)
    hit = _CENSUS_CACHE.get(key)
    if hit is not None:
        return hit
    acc = dict(dense=0, heads=0, ple_table=0, mtp=0, visual=0, experts=0)
    n = 0
    for path in files:
        try:
            _digest, tensors = gl.read_header(path)
        except gl.GGUFLayoutError as exc:
            raise GgufAdapterError(f"{path}: GGUF header not readable: {exc}") from exc
        for name, dims, gt, _off in tensors:
            if int(gt) not in GGML_TYPES:
                raise GgufAdapterError(f"{path}: tensor {name!r} has ggml type {gt}, which the size table does not know")
            _tn, blck, tsize = GGML_TYPES[int(gt)]
            elems = 1
            for d in dims:
                elems *= int(d)
            nbytes = elems // int(blck) * int(tsize)
            if _EXPERT_RE.match(name):
                role = "experts"
            elif _NEXTN_RE.search(name):
                role = "mtp"
            elif name.startswith(("v.", "mm.")):
                role = "visual"
            elif _PLE_TABLE_RE.search(name):
                role = "ple_table"
            elif name in ("token_embd.weight", "output.weight"):
                role = "heads"
            else:
                role = "dense"
            acc[role] += nbytes
            n += 1
    out = GgufCensus(tensors=n, files=len(files), **acc)
    _CENSUS_CACHE[key] = out
    return out
