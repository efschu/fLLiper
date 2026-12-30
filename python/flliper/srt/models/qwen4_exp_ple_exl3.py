# SPDX-License-Identifier: Apache-2.0
"""PLE n-gram table out of an EXL3 checkpoint (formhp-exl3-1121): ``ngram_embedding.safetensors``, format ``exl3_ngram_trellis`` v1.

Every weight of the model comes from the EXL3 checkpoint, the 320 M-row n-gram table too.

The EXL3 checkpoints of Qwen3.8-Flash-Next ship the table as ONE tensor ``…ple.ple_embedding.ngram_embedding.trellis`` int16
``[320001536, 61]`` (36.4 GiB; the NVFP4 checkpoint: 128 FP8 shards, 48.8 GiB) next to ``head_bias`` fp16 ``[16, 160]``, ``head_offsets``,
``head_vocab_sizes`` and ``layer_multipliers``. One row = 61 little-endian 16-bit words = **122 bytes**:

    word 0        the bit pattern of an fp16 scale
    words 1..60   a ring bit stream (bit 0 of word 1 first): bits [i K, (i + 1) K) are the low K bits of position i's 16-bit trellis state;
                  the state stacks the symbols of positions i, i - 1, i - 2 ... (cyclic over the 160 positions), K bits each, from bit 0 up
    value[i] = mul1[state_i] * scale + head_bias[head][i]          head = the hash head whose row range (``head_offsets``) holds the row

(K = 6, codebook mul1 = ``expfmt.exl3_codec.codebook_table("mul1")``.) Checked on the real checkpoint: sampled rows of every head against the FP8
table of the NVFP4 checkpoint of the same model, cosine 0.9995.

This module is the EXL3-side twin of ``qwen4_exp_ple_gguf.GgufMappedPleTable`` and takes the SAME place in the embedding
(``Qwen4ExpPinnedHostEmbedding.attach_gguf_table``): the table's byte span is mapped lazily and read-only, the rows are moved as 61 bf16 BIT
PATTERNS by the movers every mapped table uses (decode stage, pread / prefetch gather, page warmer, the HMM gather kernel) through
:meth:`Exl3MappedPleTable.byte_rows_table`, and the format's own step follows on the gathered bytes: :meth:`dequantize_device` -- plain torch
ops of fixed shape (index, shift, table lookup, scale, the head's bias by the row ids), recordable into a CUDA graph, no new kernel.
The one difference to the GGUF twin: the decode needs the row IDS (``wants_ids``), because the bias is per hash head.

Fremdprojekte: ExLlamaV3 (MIT) -- the format (modules/quant/exl3_lib/ngram_codec.py: ``unpack_rows`` / ``dequant_rows`` are the reference this
decode follows; exllamav3_ext/ngram.cu is its device twin); sglang-exl3 (Apache-2.0, ple_ngram.py) serves the same table in stock SGLang. The
row movers are flliper's own (qwen4_exp_ple_table) and are reused unchanged.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from typing import Any, Dict, Optional

import torch

__all__ = ["PLE_EXL3_FILE", "PLE_EXL3_MARKER_LEAF", "PLE_EXL3_PREFIX", "Exl3PleError", "locate", "Exl3MappedPleTable", "decode_rows",
           "encode_marker", "table_path"]

#: the table's file beside the checkpoint's index (not named by it: the stock loader never reads it)
PLE_EXL3_FILE = "ngram_embedding.safetensors"
#: the marker tensor's leaf name the loader yields for the table (``<prefix>.exl3_table``): its place, not its 36 GiB payload
PLE_EXL3_MARKER_LEAF = "exl3_table"
FORMAT, VERSION = "exl3_ngram_trellis", "1"
_SUFFIX = ".ngram_embedding.trellis"


class Exl3PleError(ValueError):
    """An n-gram table file this module does not serve (format, version, bit rate, codebook, shapes) -- named."""


def table_path(model_dir: str) -> str:
    return os.path.join(model_dir, PLE_EXL3_FILE)


def locate(path: str) -> Dict[str, Any]:
    """Everything about the table from the file's safetensors HEADER alone (the 36 GiB are never read): ``prefix`` (the tensors' common name
    prefix ``….ngram_embedding``), ``rows``, ``words`` (16-bit words per row), ``K``, ``dim`` (values per row), ``data_offset`` (absolute byte
    offset of the rows) and the absolute (offset, bytes, shape, dtype) of the side tensors."""
    try:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            if n > (1 << 26):
                raise Exl3PleError(f"{path}: safetensors header of {n} B")
            head = json.loads(fh.read(n))
    except OSError as exc:
        raise Exl3PleError(f"{path}: the EXL3 n-gram table cannot be opened ({exc})") from exc
    base = 8 + n
    meta = head.pop("__metadata__", None) or {}
    if str(meta.get("format")) != FORMAT or str(meta.get("version")) != VERSION:
        raise Exl3PleError(f"{path}: n-gram table format {meta.get('format')!r} version {meta.get('version')!r}; this module reads {FORMAT} v{VERSION}")
    if str(meta.get("codebook", "")).lower() != "mul1":
        raise Exl3PleError(f"{path}: n-gram table codebook {meta.get('codebook')!r}; the format is defined over mul1")
    names = [k for k in head if k.endswith(_SUFFIX)]
    if len(names) != 1:
        raise Exl3PleError(f"{path}: expected ONE '…{_SUFFIX}' tensor, found {names}")
    prefix = names[0][: -len(".trellis")]
    tr = head[names[0]]
    if tr["dtype"] != "I16" or len(tr["shape"]) != 2:
        raise Exl3PleError(f"{path}: the table tensor is {tr['dtype']} {tr['shape']}, expected int16 [rows, words]")
    rows, words = int(tr["shape"][0]), int(tr["shape"][1])
    try:
        k, dim = int(meta["K"]), int(meta["row_dim"])
    except (KeyError, ValueError) as exc:
        raise Exl3PleError(f"{path}: n-gram table metadata lacks K / row_dim ({meta})") from exc
    if not 1 <= k <= 8 or dim * k % 16 or words != 1 + dim * k // 16:
        raise Exl3PleError(f"{path}: {words} words per row do not hold a scale word + {dim} values at K = {k}")
    if "rows" in meta and int(meta["rows"]) != rows:
        raise Exl3PleError(f"{path}: metadata says {meta['rows']} rows, the tensor has {rows}")
    a, b = tr["data_offsets"]
    if b - a != rows * words * 2:
        raise Exl3PleError(f"{path}: table byte span {b - a} != {rows} rows x {words * 2} B")
    side = {}
    for leaf, dt, shape in (("head_bias", "F16", None), ("head_offsets", "I64", None), ("head_vocab_sizes", "I64", None), ("layer_multipliers", "I64", None)):
        ent = head.get(f"{prefix}.{leaf}")
        if ent is None or ent["dtype"] != dt:
            raise Exl3PleError(f"{path}: side tensor {prefix}.{leaf} missing or not {dt} ({None if ent is None else ent['dtype']})")
        side[leaf] = (base + int(ent["data_offsets"][0]), int(ent["data_offsets"][1]) - int(ent["data_offsets"][0]), tuple(ent["shape"]))
    hb = side["head_bias"][2]
    if len(hb) != 2 or hb[1] != dim or side["head_offsets"][2] != (hb[0],):
        raise Exl3PleError(f"{path}: head_bias {hb} / head_offsets {side['head_offsets'][2]} do not fit {dim} values per row")
    return dict(path=path, prefix=prefix, rows=rows, words=words, K=k, dim=dim, data_offset=base + int(a), n_bytes=int(b - a), side=side, meta=meta)


def _side(loc: Dict[str, Any], leaf: str) -> torch.Tensor:
    off, nb, shape = loc["side"][leaf]
    with open(loc["path"], "rb") as fh:
        raw = os.pread(fh.fileno(), nb, off)
    dt = torch.float16 if leaf == "head_bias" else torch.int64
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(shape).clone()


def encode_marker(loc: Dict[str, Any]) -> torch.Tensor:
    """The marker tensor the loader yields for the table: int64 [4] = (version, K, values per row, rows)."""
    return torch.tensor([int(VERSION), int(loc["K"]), int(loc["dim"]), int(loc["rows"])], dtype=torch.int64)


#: rows decoded per step. FINDING boot X3A19 (21.11., ``torch.OutOfMemoryError: Tried to allocate 274.00 MiB`` on the 5090,
#: boot dead): a prefill chunk's gather is 16 rows a token -- 223 232 rows for a 13 952-token chunk --, and the decode ran them in ONE
#: step on int64 windows: ``[n, 160]`` int64 = 272 MiB an intermediate, five of them alive, ~1.5 GiB that nobody had booked, at the
#: start of a pass whose room was still landing. A step of this many rows holds at most ``step_peak_bytes`` (2.2 KiB a row at the
#: real table's width = 18 MiB) whatever the chunk, and writes straight into the caller's rows; the plan books that bound
#: (expfmt/kernel_impl/exl3_cuda.PLAN_PLE_DECODE_MIB). An OOM is an allocation the distributor did not know of.
DECODE_STEP_ROWS = 8192


def step_peak_bytes(k: int, dim: int, rows: int = DECODE_STEP_ROWS, out_bytes: int = 2) -> int:
    """The most a decode step of ``rows`` rows holds at once (bytes), counted from :func:`_decode_step`'s own tensors: the unsigned
    words (int32 ``[words]``) + the symbols, the states and one rolled copy (int32 ``[dim]`` each) -- the widest moment --, against
    the value phase (states + gathered fp16 + fp32 values) and the bias phase (values + the heads' bias fp16 and fp32 + the cast row)."""
    words = dim * k // 16
    states_phase = 4 * words + 3 * 4 * dim
    value_phase = 4 * dim + 2 * dim + 4 * dim
    bias_phase = 4 * dim + 2 * dim + 4 * dim + out_bytes * dim + 8 + 1
    return int(rows) * max(states_phase, value_phase, bias_phase)


def _decode_step(ws: torch.Tensor, ids: torch.Tensor, k: int, dim: int, codebook: torch.Tensor, head_bias: torch.Tensor,
                 head_offsets: torch.Tensor, ix: Dict[str, torch.Tensor], sh: torch.Tensor) -> torch.Tensor:
    """float32 ``[n, dim]`` of one step's words ``ws`` (int16 ``[n, 1 + words]``). 32-bit windows, in place where a tensor is this
    step's own; every local dies with the call (the next step reuses the blocks)."""
    n = int(ws.shape[0])
    scale = ws[:, 0].contiguous().view(torch.float16).to(torch.float32)
    # 16-bit words as unsigned in int32; a window is two neighbouring words (the high word's top bit lands in the sign bit: only
    # bits sh .. sh + k - 1 <= 22 are read below, the arithmetic shift cannot reach them)
    stream = ws[:, 1:].to(torch.int32).bitwise_and_(0xFFFF)
    sym = stream.index_select(1, ix["i1"]).bitwise_left_shift_(16).bitwise_or_(stream.index_select(1, ix["i0"]))
    del stream
    sym.bitwise_right_shift_(sh).bitwise_and_((1 << k) - 1)
    states = sym.clone()
    for j in range(1, (15 + k) // k):
        states.bitwise_or_(torch.roll(sym, j, dims=1).bitwise_left_shift_(j * k))
    del sym
    states.bitwise_and_(0xFFFF)
    vals = codebook.index_select(0, states.reshape(-1)).reshape(n, dim).to(torch.float32)
    del states
    vals.mul_(scale.unsqueeze(1))
    head = (torch.bucketize(ids.to(torch.int64), head_offsets, right=True) - 1).clamp_(0, int(head_offsets.numel()) - 1)
    return vals.add_(head_bias.index_select(0, head).to(torch.float32))


def decode_rows(raw: torch.Tensor, ids: torch.Tensor, k: int, dim: int, codebook: torch.Tensor, head_bias: torch.Tensor,
                head_offsets: torch.Tensor, idx: Optional[Dict[str, torch.Tensor]] = None, out_dtype: torch.dtype = torch.float32,
                step: int = DECODE_STEP_ROWS, out: Optional[torch.Tensor] = None, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``out_dtype`` ``[n, dim]``: the values of ``n`` rows. ``raw`` = the rows' bytes (uint8 ``[n, 2 * words]``) or words (int16 ``[n, words]``),
    ``ids`` = their row numbers (int ``[n]``: the hash head of a row decides its bias), ``codebook`` = fp16 [65536], ``head_bias`` fp16
    ``[heads, dim]``, ``head_offsets`` int64 ``[heads]`` (ascending). Fixed-shape torch ops on ``raw``'s device (ExLlamaV3 ``dequant_rows``:
    ``codebook[state] * scale + bias`` in float32, cast at the end). ``idx`` = the per-device index tensors of :func:`_indices` (built
    once, outside a capture).

    ``step`` rows at a time (module constant ``DECODE_STEP_ROWS``): the intermediates are bounded whatever ``n``; the values are
    those of one step over all rows, bit for bit (integer windows; every row's float ops are its own). ``out`` = the caller's rows
    (``[n, dim]``, its dtype): written in place, no result tensor of the whole call. ``keep`` = bool ``[n]``: a row not kept is +0.0."""
    n = int(raw.shape[0])
    if out is None:
        out = torch.empty((n, dim), dtype=out_dtype, device=raw.device)
    elif tuple(out.shape) != (n, dim):
        raise Exl3PleError(f"EXL3 n-gram decode: the result rows are {tuple(out.shape)}, not [{n}, {dim}]")
    if n == 0:
        return out
    w = raw.reshape(n, -1)
    if w.dtype == torch.uint8:
        w = w.contiguous().view(torch.int16)
    if w.dtype != torch.int16 or int(w.shape[1]) != 1 + dim * k // 16:
        raise Exl3PleError(f"EXL3 n-gram rows {raw.dtype} {tuple(raw.shape)} are not [n, {1 + dim * k // 16}] 16-bit words")
    ix = idx if idx is not None else _indices(k, dim, w.device)
    sh = ix.get("sh32")
    if sh is None:
        sh = ix["sh"].to(torch.int32)
    flat_ids = ids.reshape(-1)
    step = max(1, int(step))
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        vals = _decode_step(w[r0:r1], flat_ids[r0:r1], k, dim, codebook, head_bias, head_offsets, ix, sh)
        if keep is not None:
            vals.mul_(keep[r0:r1].unsqueeze(1))                # a dropped row: +0.0 or -0.0 here ...
            vals.add_(0.0)                                      # ... and +0.0 after this (-0.0 + 0.0 = +0.0; a kept value is unchanged)
        # ExLlamaV3's rows are fp16 (``ngram_dequant`` / the model it serves): a bf16 row is THAT number cast, on every path alike;
        # float32 keeps the unrounded reference
        out[r0:r1] = vals if out.dtype in (torch.float32, torch.float16) else vals.to(torch.float16)
        del vals
    return out


ENV_NGRAM_KERNEL = "FLLIPER_EXL3_NGRAM_KERNEL"


def ngram_kernel(device: torch.device) -> Optional[Any]:
    """ExLlamaV3's own row decode on the card (``exllamav3_ext.ngram_dequant``: ONE launch, a block per row -- unpack the ring,
    the mul1 value, the fp16 scale, the head's bias) for rows on a CUDA device; None = the torch decode above (no kernel module in
    this process, a CPU, or ``FLLIPER_EXL3_NGRAM_KERNEL=0`` -- a measurement arm).

    FINDING boot X3A19 (21.11., FORMHP-GRAPHCLOCK): ``head_ms`` -- a round's work before its first layer -- 0.74 ms against
    0.20 ms for the NVFP4 boot; the torch decode is some 25 small launches per gather inside the round graph."""
    if device.type != "cuda" or str(os.environ.get(ENV_NGRAM_KERNEL, "1")).strip().lower() in ("0", "false", "off", "no"):
        return None
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda as _xc

        m = _xc.ext()
    except Exception:  # noqa: BLE001 -- no kernel module here: the torch decode
        return None
    return m if callable(getattr(m, "ngram_dequant", None)) else None


def decode_rows_kernel(kern: Any, raw: torch.Tensor, ids: torch.Tensor, k: int, dim: int, head_bias: torch.Tensor, head_offsets: torch.Tensor,
                       out: torch.Tensor, keep: Optional[torch.Tensor] = None, step: int = DECODE_STEP_ROWS) -> torch.Tensor:
    """``out`` ``[n, dim]`` through ``kern.ngram_dequant``, ``step`` rows a launch (the fp16 rows of one step are the only transient:
    320 B a row at the real table's width). ``raw`` = uint8 ``[n, 2 * words]`` contiguous, ``head_bias`` fp16 ``[heads, dim]``
    contiguous; ``keep`` as in :func:`decode_rows`. The kernel's limits (a row of at most 256 values, a multiple of 16) are checked
    here by name."""
    n = int(raw.shape[0])
    words = 1 + dim * k // 16
    if tuple(out.shape) != (n, dim):
        raise Exl3PleError(f"EXL3 n-gram decode: the result rows are {tuple(out.shape)}, not [{n}, {dim}]")
    if raw.dtype != torch.uint8 or int(raw.shape[1]) != 2 * words or not raw.is_contiguous():
        raise Exl3PleError(f"EXL3 n-gram rows {raw.dtype} {tuple(raw.shape)} are not contiguous uint8 [n, {2 * words}]")
    if dim > 256 or dim % 16 or head_bias.dtype != torch.float16 or not head_bias.is_contiguous():
        raise Exl3PleError(f"EXL3 n-gram kernel: {dim} values a row / bias {head_bias.dtype} is outside ngram_dequant's limits")
    if n == 0:
        return out
    packed = raw.view(torch.int16)
    flat_ids = ids.reshape(-1)
    n_heads = int(head_offsets.numel())
    direct = out.dtype == torch.float16 and out.is_contiguous() and keep is None
    step = max(1, int(step))
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        head = (torch.bucketize(flat_ids[r0:r1].to(torch.int64), head_offsets, right=True) - 1).clamp_(0, n_heads - 1).to(torch.int32)
        rows = out[r0:r1] if direct else torch.empty((r1 - r0, dim), dtype=torch.float16, device=raw.device)
        kern.ngram_dequant(packed[r0:r1], int(k), head, head_bias, rows, False)
        if not direct:
            if keep is not None:
                rows.mul_(keep[r0:r1].unsqueeze(1))            # a dropped row: +0.0 or -0.0 here ...
                rows.add_(0.0)                                  # ... and +0.0 after this
            out[r0:r1] = rows
        del rows, head
    return out


def _indices(k: int, dim: int, device) -> Dict[str, torch.Tensor]:
    words = dim * k // 16
    bit = torch.arange(dim, dtype=torch.int64, device=device) * k
    return {"i0": bit >> 4, "i1": ((bit >> 4) + 1) % words, "sh": bit & 15, "sh32": (bit & 15).to(torch.int32)}


class Exl3MappedPleTable:
    """The EXL3 n-gram table as a lazy read-only mapping of its byte span -- the interface of ``GgufMappedPleTable`` (``bases_on``,
    ``shard_rows`` = ``total_rows``, ``row_bytes``, ``byte_rows_table``, ``dequantize_device``, ``lookup_cpu``), so the embedding adopts it
    through the same door. ``row_bytes`` is 122, NOT the decoded row; ``embedding_dim`` (160) is the decoded width."""

    is_gguf = True          # the duck type of a ROW-CODED table (the embedding's attach / gather path), not a claim about the file
    wants_ids = True        # dequantize_device needs the row ids (the per-head bias)
    format_name = "EXL3 trellis"

    def __init__(self, path: str, *, total_rows: Optional[int] = None, embedding_dim: Optional[int] = None, madvise_random: bool = True) -> None:
        import numpy as np

        from flliper.srt.expfmt import exl3_codec

        loc = self.loc = locate(path)
        self.path = path
        self.K, self.embedding_dim, self.total_rows = int(loc["K"]), int(loc["dim"]), int(loc["rows"])
        if embedding_dim is not None and int(embedding_dim) != self.embedding_dim:
            raise Exl3PleError(f"EXL3 n-gram table has {self.embedding_dim} values per row, the embedding expects {embedding_dim}")
        if total_rows is not None and int(total_rows) != self.total_rows:
            raise Exl3PleError(f"EXL3 n-gram table has {self.total_rows} rows, the embedding expects {total_rows} (the padded n-gram vocabulary)")
        self.row_bytes = 2 * int(loc["words"])
        self.shard_rows = self.total_rows
        self.files = (path,)
        self.shard_files = (path,)
        self.data_offset = int(loc["data_offset"])
        self.shard_offsets = (self.data_offset,)
        self.out_dtype = torch.bfloat16
        self.head_bias = _side(loc, "head_bias")
        self.head_offsets = _side(loc, "head_offsets")
        self.head_vocab_sizes = _side(loc, "head_vocab_sizes")
        self.layer_multipliers = _side(loc, "layer_multipliers")
        if bool((self.head_offsets[1:] <= self.head_offsets[:-1]).any()) or int(self.head_offsets[0]) != 0:
            raise Exl3PleError(f"{path}: head_offsets {self.head_offsets.tolist()[:4]}… are not ascending from 0")
        self.codebook = torch.from_numpy(exl3_codec.codebook_table("mul1").copy())
        # the span only: np.memmap maps lazily, nothing is read here
        self._mm = np.memmap(path, dtype=np.uint8, mode="r", offset=self.data_offset, shape=(int(loc["n_bytes"]),))
        self.base = int(self._mm.ctypes.data)
        self.bases = (self.base,)
        self._rows_view = self._mm.reshape(self.total_rows, self.row_bytes)
        self._device_bases: dict = {}
        self._device_consts: dict = {}
        if madvise_random:
            try:
                from flliper.srt.models.qwen4_exp_ple_table import _MADV_RANDOM, _madvise

                page = mmap.PAGESIZE
                start = self.base - self.base % page
                _madvise(start, int(loc["n_bytes"]) + (self.base - start), _MADV_RANDOM)
            except Exception:  # noqa: BLE001 - a hint only
                pass

    # ---- interface the kernel launch needs ---------------------------------
    @property
    def kernel_row_elems(self) -> int:
        """Row width in bf16 elements when the 122 bytes are copied as bit patterns (61)."""
        return self.row_bytes // 2

    def bases_on(self, device) -> torch.Tensor:
        # a CACHED DEVICE BUFFER, built eagerly at adopt time; a first call inside a capture is a named CaptureWallError
        from flliper.srt.formhp_capture_wall import device_cache

        key = str(device)
        self.consts_on(device)   # the decode's own device tensors ride the same adopt / prebuild call
        return device_cache(self._device_bases, key, f"EXL3 PLE bases[{key}]", lambda: torch.tensor(self.bases, dtype=torch.int64, device=device))

    def consts_on(self, device) -> Dict[str, torch.Tensor]:
        """The decode's device tensors (codebook, head bias, head offsets, the bit-window indices) -- built once per device, OUTSIDE a capture."""
        from flliper.srt.formhp_capture_wall import device_cache

        key = str(device)

        def build():
            c = dict(_indices(self.K, self.embedding_dim, device))
            c.update(codebook=self.codebook.to(device), head_bias=self.head_bias.to(device), head_offsets=self.head_offsets.to(device))
            return c

        return device_cache(self._device_consts, key, f"EXL3 PLE decode tables[{key}]", build)

    def row_ptr(self, row: int) -> int:
        return self.base + int(row) * self.row_bytes

    def byte_rows_table(self):
        """The table's ROW BYTES as a ``CheckpointMappedPleTable`` -- one shard, 122 bytes per row seen as 61 bf16 BIT PATTERNS, file = the table
        file, offset = the tensor's data offset: every mover of PLE rows copies bytes over ``(file, shard offset, row bytes)``; the format's own
        step (:meth:`dequantize_device`) follows on the gathered bytes. One row-mover, the weights' format only at the end."""
        from flliper.srt.models.qwen4_exp_ple_table import CheckpointMappedPleTable

        return CheckpointMappedPleTable(bases=self.bases, shard_rows=self.shard_rows, total_rows=self.total_rows, dtype=torch.bfloat16,
                                        embedding_dim=self.kernel_row_elems, keepalive=(self,), files=(self.path,), shard_files=(self.path,),
                                        shard_offsets=(self.data_offset,))

    # ---- lookup ------------------------------------------------------------
    def read_rows(self, ids) -> "Any":
        """The 122-byte rows of ``ids``: ``uint8`` numpy ``[n, row_bytes]``. Only these rows' pages are read."""
        import numpy as np

        idx = np.asarray(ids, dtype=np.int64).reshape(-1)
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= self.total_rows):
            raise IndexError(f"PLE row id out of 0..{self.total_rows - 1}")
        return self._rows_view[idx]

    def lookup_cpu(self, ids, vocab_start: int = 0, vocab_end: Optional[int] = None) -> torch.Tensor:
        """Reference lookup on the CPU: bf16 ``[n, dim]``; ids outside ``[vocab_start, vocab_end)`` give zero rows (the gather kernel's rule)."""
        import numpy as np

        ids_t = torch.as_tensor(np.asarray(ids, dtype=np.int64).reshape(-1))
        end = self.total_rows if vocab_end is None else min(int(vocab_end), self.total_rows)
        ok = (ids_t >= int(vocab_start)) & (ids_t < end)
        out = torch.zeros((int(ids_t.numel()), self.embedding_dim), dtype=torch.float32)
        if bool(ok.any()):
            raw = torch.from_numpy(np.ascontiguousarray(self.read_rows(ids_t[ok].numpy())))
            out[ok] = decode_rows(raw, ids_t[ok], self.K, self.embedding_dim, self.codebook, self.head_bias, self.head_offsets)
        # the rows are ExLlamaV3's fp16 numbers on every path (decode_rows / ngram_dequant); the model's dtype is a cast of those
        return out.to(self.out_dtype) if self.out_dtype in (torch.float32, torch.float16) else out.to(torch.float16).to(self.out_dtype)

    # ---- device side -------------------------------------------------------
    def padded_rows(self, n: int) -> int:
        """No padding: the decode is row by row (the GGUF twin pads to its dequantiser's superblock)."""
        return max(int(n), 1)

    def dequantize_device(self, raw: torch.Tensor, m: int, ids: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
                          keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``raw`` = uint8 ``[m, row_bytes]`` on the device (zero bytes where a row was not gathered), ``ids`` = the rows' numbers ``[<= m]`` (a
        shorter ``ids`` is padded with row 0: those rows are the caller's padding) -> bf16 ``[m, dim]``. Fixed shapes per ``m``, no host sync.

        ``out`` = the caller's rows ``[n <= m, dim]``: the first ``n`` rows are decoded straight into it (``DECODE_STEP_ROWS`` rows a
        step, no result of the whole gather beside it), ``keep`` = bool ``[n]``, a row not kept is +0.0 (the gather kernel's rule for an
        id outside the range); returns ``out``."""
        if ids is None:
            raise Exl3PleError("EXL3 n-gram decode needs the row ids (the bias is per hash head): dequantize_device(raw, m, ids)")
        if raw.dtype != torch.uint8 or tuple(raw.shape) != (int(m), self.row_bytes):
            raise Exl3PleError(f"expected uint8 [{m}, {self.row_bytes}], got {raw.dtype} {tuple(raw.shape)}")
        flat = ids.reshape(-1)
        c = self.consts_on(raw.device)
        kern = ngram_kernel(raw.device)
        if out is not None:
            n = int(out.shape[0])
            if n > int(m) or int(flat.numel()) < n or (keep is not None and int(keep.numel()) != n):
                raise Exl3PleError(f"EXL3 n-gram decode into {tuple(out.shape)}: {int(m)} rows gathered, {int(flat.numel())} ids, "
                                   f"{'-' if keep is None else int(keep.numel())} keep flags")
            kp = None if keep is None else keep.reshape(-1)
            if kern is not None:
                return decode_rows_kernel(kern, raw[:n], flat[:n], self.K, self.embedding_dim, c["head_bias"], c["head_offsets"], out, kp)
            return decode_rows(raw[:n], flat[:n], self.K, self.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c,
                               out=out, keep=kp)
        if int(flat.numel()) < int(m):
            flat = torch.cat([flat, flat.new_zeros(int(m) - int(flat.numel()))])
        if kern is not None:
            return decode_rows_kernel(kern, raw, flat[: int(m)], self.K, self.embedding_dim, c["head_bias"], c["head_offsets"],
                                      torch.empty((int(m), self.embedding_dim), dtype=self.out_dtype, device=raw.device))
        # straight into the output dtype, DECODE_STEP_ROWS rows a step: the transient is bounded and booked (module constant)
        return decode_rows(raw, flat[: int(m)], self.K, self.embedding_dim, c["codebook"], c["head_bias"], c["head_offsets"], c,
                           out_dtype=self.out_dtype)

    def close(self) -> None:
        self._rows_view = None
        self._mm = None
