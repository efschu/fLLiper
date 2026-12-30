# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_gguf -- the GGUF checkpoint of a V100 partner: header reader, ggml type table, routed-expert rows, payload spec
(formhp-v100-formats-1107).

STANDALONE (stdlib + numpy; torch only inside :func:`payload_table`): the V100 peer runs under ``nvv`` in /opt/flliper/v100 where
neither flliper nor gguf-py exist, and the HOST (formhp_v100_host / formhp_construct) asks the same file for the geometry. Everything the
V100 needs from a GGUF checkpoint comes from here; nothing is converted -- the routed experts stay the checkpoint's ggml blocks.

Fremdprojekte: the GGUF file format and the ggml type table are llama.cpp's (ggml-org/llama.cpp ``gguf-py``, MIT: GGML_QUANT_SIZES; the table
below is a copy of its numbers, pinned equal to the installed gguf-py by the test); the reader is a 100-line parser of the documented
header (gguf-py's GGUFReader is not installable in the V100 env). The routed-expert tensor names are llama.cpp's
(``blk.N.ffn_{gate,up,down}_exps.weight``, or the fused ``ffn_gate_up_exps`` with the gate rows first).

What a GGUF checkpoint is to a V100: the experts are computed by
llama.cpp's own CUDA kernels (ggml-cuda mmvq / mmq, built for sm_70 in the 1Cat-vLLM ``_C_gguf`` extension) with q8_1 activations; the
activation precision is a switch (formhp_v100_forms ``FLLIPER_FORMHP_ACT_PRECISION``).
"""
from __future__ import annotations

import glob
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

MARK = "V100-GGUF"

#: ggml type id -> (name, values per block, bytes per block): gguf-py GGML_QUANT_SIZES (llama.cpp, MIT)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
}
#: the ggml types the sm_70 ggml-cuda MoE ops are built for (1Cat-vLLM gguf_native.NATIVE_TYPES minus Q2_0 = 42, whose block geometry
#: gguf-py does not carry); F16 (type 1) rides the same ops (mul_mat_vec_f); whether an op takes a given type is PROBED at load
NATIVE_TYPES = frozenset((2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 34, 35, 39, 40, 41))
FLOAT_TYPES = frozenset((0, 1, 30))

_EXPERT_RE = re.compile(r"^blk\.(?P<layer>\d+)\.ffn_(?P<proj>gate_up|gate|up|down)_exps\.weight$")
_GGUF_MAGIC = b"GGUF"
#: GGUF metadata value types (gguf-py GGUFValueType): id -> struct format of a fixed-size scalar
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_T_STRING, _T_ARRAY = 8, 9
#: MATRIX_ROW_PADDING of ggml-cuda (common.cuh): the LAST row of a quantised matrix is padded to a multiple of this many values
ROW_PADDING = 512


#: so many experts of a layer are copied out of the files side by side (:meth:`GgufCheckpoint.expert_rows`). A copy waits for the disk page by page: two V100s with one each had 0.8 GB/s together of the 2.1 the disk gives.
#: Half of what the other cards' reader has (layers/quantization/gguf_rows.fill), whose cards all wait for the first one's; 1 = one after the other
ENV_READERS, READERS = "FLLIPER_FORMHP_V100_GGUF_READERS", 4


class GgufError(RuntimeError):
    """A GGUF checkpoint the V100 path cannot read, by name (file, tensor, ggml type)."""


def type_info(t: int) -> Tuple[str, int, int]:
    try:
        return GGML_TYPES[int(t)]
    except (KeyError, ValueError, TypeError):
        raise GgufError(f"{MARK}: ggml type id {t!r} has no block geometry (known: {sorted(GGML_TYPES)})") from None


def type_name(t: int) -> str:
    return type_info(t)[0]


def row_bytes(t: int, cols: int) -> int:
    name, bv, bb = type_info(t)
    if int(cols) <= 0 or int(cols) % bv:
        raise GgufError(f"{MARK}: {name}: a row of {cols} values is no whole number of {bv}-value blocks")
    return int(cols) // bv * bb


def guard_tail_bytes(t: int, cols: int) -> int:
    """The zeroed storage tail ggml-cuda needs behind a quantised bank (``gguf_native.pad_weight_tail``: ((-K) % 512) values, whole
    blocks). 0 for a K that is a multiple of 512 and for unquantised types."""
    name, bv, bb = type_info(t)
    if bv == 1:
        return 0
    missing = (-int(cols)) % ROW_PADDING
    if missing % bv:
        raise GgufError(f"{MARK}: {name} K={cols}: the storage tail ({missing} values) is not block aligned")
    return missing // bv * bb


# ------------------------------------------------------------------------------------------------------------------------------------
# header
# ------------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorInfo:
    name: str
    path: str
    dims: Tuple[int, ...]       # ggml order: dims[0] = the contiguous (row) dimension
    ggml_type: int
    offset: int                 # absolute byte offset in the file
    nbytes: int


def _read(f: BinaryIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise GgufError(f"{MARK}: {getattr(f, 'name', '?')}: truncated header (wanted {n} B, got {len(b)})")
    return b


def _string(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", _read(f, 8))
    if n > 1 << 28:
        raise GgufError(f"{MARK}: {getattr(f, 'name', '?')}: implausible string length {n}")
    return _read(f, n).decode("utf-8", "replace")


def _value(f: BinaryIO, vt: int, keep: bool) -> Any:
    if vt in _SCALARS:
        fmt = _SCALARS[vt]
        v = struct.unpack(fmt, _read(f, struct.calcsize(fmt)))[0]
        return v
    if vt == _T_STRING:
        return _string(f)
    if vt == _T_ARRAY:
        (et,) = struct.unpack("<I", _read(f, 4))
        (n,) = struct.unpack("<Q", _read(f, 8))
        if et in _SCALARS:  # fixed-size elements: skip (or read) in one go
            sz = struct.calcsize(_SCALARS[et])
            if not keep:
                f.seek(sz * n, os.SEEK_CUR)
                return None
            return [struct.unpack(_SCALARS[et], _read(f, sz))[0] for _ in range(n)]
        out = []
        for _ in range(n):  # strings (the tokenizer's vocabulary) -- read and drop
            v = _value(f, et, keep)
            if keep:
                out.append(v)
        return out if keep else None
    raise GgufError(f"{MARK}: {getattr(f, 'name', '?')}: metadata value type {vt} unknown")


def read_header(path: str) -> Tuple[Dict[str, Any], List[TensorInfo], int]:
    """(metadata of the scalar / string keys, tensor infos with ABSOLUTE offsets, alignment) of one GGUF file (v2 / v3). Arrays are skipped
    (the tokenizer); only ``<arch>.*`` / ``general.*`` scalars and strings are returned."""
    with open(path, "rb", buffering=1 << 20) as f:
        if _read(f, 4) != _GGUF_MAGIC:
            raise GgufError(f"{MARK}: {path}: not a GGUF file (magic)")
        (ver,) = struct.unpack("<I", _read(f, 4))
        if ver not in (2, 3):
            raise GgufError(f"{MARK}: {path}: GGUF version {ver} (v2 / v3 supported)")
        n_t, n_kv = struct.unpack("<QQ", _read(f, 16))
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _string(f)
            (vt,) = struct.unpack("<I", _read(f, 4))
            v = _value(f, vt, keep=False)
            if v is not None:
                kv[key] = v
        infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_t):
            name = _string(f)
            (nd,) = struct.unpack("<I", _read(f, 4))
            dims = struct.unpack(f"<{nd}Q", _read(f, 8 * nd))
            (gt,) = struct.unpack("<I", _read(f, 4))
            (off,) = struct.unpack("<Q", _read(f, 8))
            infos.append((name, tuple(int(d) for d in dims), int(gt), int(off)))
        pos = f.tell()
    alignment = int(kv.get("general.alignment", 32))
    data_start = -(-pos // alignment) * alignment
    out: List[TensorInfo] = []
    for name, dims, gt, off in infos:
        try:
            _n, bv, bb = type_info(gt)
            nb = (dims[0] // bv * bb) * int(np.prod(dims[1:], dtype=np.int64)) if dims else 0
        except GgufError:
            nb = 0  # a tensor of a type this reader does not know: never an expert (those are checked by name when asked for)
        out.append(TensorInfo(name, path, dims, gt, data_start + off, nb))
    return kv, out, alignment


# ------------------------------------------------------------------------------------------------------------------------------------
# checkpoint
# ------------------------------------------------------------------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<n>\d{5})\.gguf$", re.IGNORECASE)


def gguf_files(model_dir: str) -> List[str]:
    """The .gguf files of ONE checkpoint in ``model_dir`` (the directory itself, not its subdirectories): exactly one single file, or the complete
    set of one gguf-split group (``<stem>-0000k-of-0000n.gguf``, every part present). ``mmproj*`` files (the multimodal projector, a second GGUF
    of the same model) are not part of the language model and are left out. More than one candidate (two quants, two groups), an incomplete
    split group, or a path that is a file (-> that file, or its split group) are decided here BY NAME: ambiguity is an error naming the files, never
    a silent merge of tensors of two checkpoints."""
    if os.path.isfile(model_dir):
        if not model_dir.lower().endswith(".gguf"):
            raise GgufError(f"{MARK}: {model_dir} is a file but not a .gguf")
        d, base = os.path.split(os.path.abspath(model_dir))
        m = _SPLIT_RE.match(base)
        if not m:
            return [os.path.abspath(model_dir)]
        return _complete_group(d, m.group("stem"), int(m.group("n")))
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(model_dir, "*.gguf")) if not os.path.basename(f).lower().startswith("mmproj"))
    if not names:
        subs = sorted({os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(model_dir, "*", "*.gguf"))})
        if subs:
            raise GgufError(f"{MARK}: {model_dir}: no .gguf file in the directory itself; the model files are in {subs}: pass that directory")
        return []
    groups: Dict[Tuple[str, int], List[str]] = {}
    singles: List[str] = []
    for n in names:
        m = _SPLIT_RE.match(n)
        if m:
            groups.setdefault((m.group("stem"), int(m.group("n"))), []).append(n)
        else:
            singles.append(n)
    cands = [("file", n) for n in singles] + [("split", k) for k in sorted(groups)]
    if len(cands) > 1:
        raise GgufError(f"{MARK}: {model_dir}: {len(cands)} GGUF checkpoints side by side ({', '.join(n if k == 'file' else f'{n[0]}-*-of-{n[1]:05d}' for k, n in cands)}): "
                        "pass the one file or put one checkpoint per directory (their tensors must not be merged)")
    kind, ref = cands[0]
    if kind == "file":
        return [os.path.join(model_dir, ref)]
    return _complete_group(model_dir, ref[0], ref[1])


def _complete_group(d: str, stem: str, n: int) -> List[str]:
    want = [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    have = {f.lower(): f for f in os.listdir(d)}
    miss = [w for w in want if w.lower() not in have]
    if miss:
        raise GgufError(f"{MARK}: {d}: the split set {stem!r} names {n} parts, {n - len(miss)} found (missing {miss[:3]}{'...' if len(miss) > 3 else ''})")
    return [os.path.join(d, have[w.lower()]) for w in want]


class GgufCheckpoint:
    """The routed experts of a GGUF checkpoint (all shards): per layer (gate, up, down) tensor refs; types, geometry, expert rows."""

    def __init__(self, model_dir: str):
        from flliper.srt.layers.moe import gguf_layout

        #: the folder is the one a switch names (DeepSeek-V4.1), asked for by the model's or, as a boot keeps it, by that one itself: it has been looked at whole there, and a part without experts may be missing
        self.named = gguf_layout.experts_source(model_dir) != model_dir or gguf_layout.is_experts_folder(model_dir)
        self.model_dir = model_dir = gguf_layout.experts_source(model_dir)
        files = gguf_layout.source_files(model_dir) if self.named else gguf_files(model_dir)
        if not files:
            raise GgufError(f"{MARK}: {model_dir}: no .gguf file")
        self.files = files
        self.kv: Dict[str, Any] = {}
        self.tensors: Dict[str, TensorInfo] = {}
        for p in files:
            kv, infos, _al = read_header(p)
            for k, v in kv.items():
                self.kv.setdefault(k, v)
            for t in infos:
                self.tensors[t.name] = t
        self._check_split()
        self.arch = str(self.kv.get("general.architecture", ""))
        self._refs: Dict[int, Dict[str, TensorInfo]] = {}
        for name, t in self.tensors.items():
            m = _EXPERT_RE.match(name)
            if m:
                self._refs.setdefault(int(m.group("layer")), {})[m.group("proj")] = t
        if not self._refs:
            raise GgufError(f"{MARK}: {model_dir}: GGUF set without routed expert tensors (blk.N.ffn_*_exps.weight)")
        for L, refs in self._refs.items():
            if not ((("gate" in refs and "up" in refs) or "gate_up" in refs) and "down" in refs):
                raise GgufError(f"{MARK}: layer {L}: expert tensors {sorted(refs)} are not (gate, up, down) / (gate_up, down)")
            for p, t in refs.items():
                if len(t.dims) != 3:
                    raise GgufError(f"{MARK}: {t.name}: dims {t.dims}, a routed-expert tensor is 3-d [cols, rows, experts]")
        self._mm: Dict[str, np.ndarray] = {}

    def _check_split(self) -> None:
        """A multi-part GGUF (``<name>-0000k-of-0000n.gguf``, llama.cpp gguf-split): the first shard's ``split.count`` / ``split.tensors.count`` must
        match what was found -- a missing shard would otherwise show up as 'no expert tensors' or as a layer without its experts."""
        if self.named:
            return
        n = self.kv.get("split.count")
        if n is not None and int(n) != len(self.files):
            raise GgufError(f"{MARK}: {self.model_dir}: the header says split.count={int(n)} but {len(self.files)} .gguf file(s) were found "
                            f"({[os.path.basename(f) for f in self.files]})")
        tc = self.kv.get("split.tensors.count")
        if tc is not None and int(tc) != len(self.tensors):
            raise GgufError(f"{MARK}: {self.model_dir}: the header says split.tensors.count={int(tc)} but the shards hold {len(self.tensors)} "
                            "tensor(s): a shard is missing or from another split")

    # -- structure --------------------------------------------------------------------------------------------------------------
    @property
    def layers(self) -> List[int]:
        return sorted(self._refs)

    @property
    def num_experts(self) -> int:
        return int(next(iter(next(iter(self._refs.values())).values())).dims[2])

    def types(self, layer: int) -> Tuple[int, int, int]:
        r = self._refs[int(layer)]
        if "gate_up" in r:
            return int(r["gate_up"].ggml_type), int(r["gate_up"].ggml_type), int(r["down"].ggml_type)
        return int(r["gate"].ggml_type), int(r["up"].ggml_type), int(r["down"].ggml_type)

    def type_table(self) -> Dict[int, Tuple[int, int, int]]:
        return {L: self.types(L) for L in self.layers}

    def geometry(self) -> Tuple[int, int]:
        """(hidden, inter) from the first layer's tensors: gate rows [E, I, H] -> cols H, rows I (the fused tensor has 2 x I rows)."""
        r = self._refs[self.layers[0]]
        if "gate_up" in r:
            return int(r["gate_up"].dims[0]), int(r["gate_up"].dims[1]) // 2
        return int(r["gate"].dims[0]), int(r["gate"].dims[1])

    def split_gate_up(self) -> bool:
        """True when some layer's gate and up differ in type: then EVERY slot of the boot keeps w1 / w3 apart (expfmt GGUF.split_gate_up)."""
        return any(t[0] != t[1] for t in self.type_table().values())

    def top_k(self) -> Optional[int]:
        v = self.kv.get(f"{self.arch}.expert_used_count")
        return int(v) if isinstance(v, int) else None

    def block_count(self) -> Optional[int]:
        v = self.kv.get(f"{self.arch}.block_count")
        return int(v) if isinstance(v, int) else None

    def check_shapes(self, layer: int) -> None:
        """Every projection of ``layer`` has the geometry of the first (hidden, inter, experts) and whole blocks per row."""
        h, i = self.geometry()
        e = self.num_experts
        r = self._refs[int(layer)]
        want = {"gate": (h, i, e), "up": (h, i, e), "gate_up": (h, 2 * i, e), "down": (i, h, e)}
        for p, t in r.items():
            if tuple(t.dims) != want[p]:
                raise GgufError(f"{MARK}: layer {layer} {p}: dims {t.dims}, expected {want[p]} (hidden {h}, inter {i}, experts {e})")
            row_bytes(t.ggml_type, t.dims[0])

    # -- bytes ------------------------------------------------------------------------------------------------------------------
    def _bank(self, t: TensorInfo) -> np.ndarray:
        """[E, rows, row_bytes] uint8 memmap of one expert tensor (cached)."""
        m = self._mm.get(t.name)
        if m is None:
            rb = row_bytes(t.ggml_type, t.dims[0])
            m = np.memmap(t.path, dtype=np.uint8, mode="r", offset=t.offset, shape=(int(t.dims[2]), int(t.dims[1]), rb))
            self._mm[t.name] = m
        return m

    def expert_rows(self, layer: int, experts: Sequence[int]) -> Dict[str, np.ndarray]:
        """{"w1": [n, I, rb_g], "w3": [n, I, rb_u], "w2": [n, H, rb_d]} uint8 copies of the checkpoint's bytes for ``experts`` of ``layer``
        (a fused gate_up tensor is cut at the gate / up boundary: the gate rows come first)."""
        ids = np.asarray([int(e) for e in experts], dtype=np.int64)
        r = self._refs[int(layer)]
        _h, i = self.geometry()
        if "gate_up" in r:
            gu = self._bank(r["gate_up"])
            banks = {"w1": gu[:, :i], "w3": gu[:, i:], "w2": self._bank(r["down"])}
        else:
            banks = {"w1": self._bank(r["gate"]), "w3": self._bank(r["up"]), "w2": self._bank(r["down"])}
        n = min(int(os.environ.get(ENV_READERS, "") or READERS), len(ids))
        if n < 2:
            return {k: np.ascontiguousarray(b[ids]) for k, b in banks.items()}
        out = {k: np.empty((len(ids), *b.shape[1:]), dtype=np.uint8) for k, b in banks.items()}

        def one(at: int) -> None:
            for k, b in banks.items():
                out[k][at] = b[ids[at]]

        with ThreadPoolExecutor(n, thread_name_prefix="v100-gguf") as pool:
            for _ in pool.map(one, range(len(ids))):             # (what a copy fails with comes out here)
                pass
        return out

    def identity(self) -> str:
        """A cheap identity of the checkpoint (names, types, sizes of every shard) for logs."""
        return f"{len(self.files)} shard(s), {len(self._refs)} expert layers, types {sorted({t for v in self.type_table().values() for t in v})}"


# ------------------------------------------------------------------------------------------------------------------------------------
# geometry for the kernel selection (formhp_v100_forms) without a config.json
# ------------------------------------------------------------------------------------------------------------------------------------
def geometry_fields(model_dir: str, cfg_top_k: Optional[int] = None, cfg_layers: Optional[int] = None) -> Dict[str, int]:
    """hidden / inter / n_experts / top_k / n_layers of the GGUF checkpoint: the tensors are the truth for hidden / inter / experts, the
    metadata (``<arch>.expert_used_count`` / ``block_count``) or the given config values for top_k / layers."""
    ck = GgufCheckpoint(model_dir)
    h, i = ck.geometry()
    k = ck.top_k() or cfg_top_k
    n = ck.block_count() or cfg_layers or (max(ck.layers) + 1)
    if not k:
        raise GgufError(f"{MARK}: {model_dir}: no expert_used_count in the metadata and no top_k from a config: no routed-expert geometry")
    return dict(hidden=int(h), inter=int(i), n_experts=int(ck.num_experts), top_k=int(k), n_layers=int(n))


# ------------------------------------------------------------------------------------------------------------------------------------
# swap payload (format-neutral raw rows: the host's GgufArenaBlock fields)
# ------------------------------------------------------------------------------------------------------------------------------------
def payload_table(ck: GgufCheckpoint, codec_lib: Any) -> Any:
    """The table codec of this checkpoint (``formhp_swap_codec.MarlinPayloadCodec.from_layer_shapes``) = what the host's ``MarlinPayloadCodec.from_blocks`` builds over its
    GgufArenaBlocks: per layer the slot's fields (``w13`` [2I, rb] + ``w2`` [H, rb] + ``tt`` int32 [3], or with a split gate / up type
    in ANY layer ``w1`` / ``w3`` / ``w2`` / ``tt``), ONE nbytes (the largest layer's). The guard rows of a card's arena are not payload."""
    import torch

    C = codec_lib
    h, i = ck.geometry()
    split = ck.split_gate_up()
    by: Dict[int, Any] = {}
    for L, (tg, tu, td) in ck.type_table().items():
        rg, ru, rd = row_bytes(tg, h), row_bytes(tu, h), row_bytes(td, i)
        if split:
            shapes = {"w1": ((i, rg), torch.uint8), "w3": ((i, ru), torch.uint8), "w2": ((h, rd), torch.uint8), "tt": ((3,), torch.int32)}
        else:
            shapes = {"w13": ((2 * i, rg), torch.uint8), "w2": ((h, rd), torch.uint8), "tt": ((3,), torch.int32)}
        by[L] = shapes
    return C.MarlinPayloadCodec.from_layer_shapes(by)
