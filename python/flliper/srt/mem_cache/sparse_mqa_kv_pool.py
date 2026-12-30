# SPDX-License-Identifier: Apache-2.0
"""K/V pool of a hybrid model whose attention layers are sparse multi-query attention with a TOKEN-EXACT indexer (Mistral Large 5;
nemochonk-1219 s4).

What it is: the runtime's hybrid pool (:class:`HybridLinearKVPool`: the state pool of the linear layers + an MHA pool of the
attention layers -- ONE K/V head of ``head_dim`` 256, K and V in their own buffers, the form ``formhp_kvstream`` streams and the QSA
rows kernel reads) plus, per attention layer, one indexer key of ``index_head_dim`` values per token slot. The keys share the K/V
slot space, so the allocator, the page table (``req_to_token``) and the prefix tree carry them without a rule of their own.

Why not an existing pool (read 19.12., "Bestandsaufnahme"): ``DSATokenToKVPool`` (``memory_pool.py``) is an MLA pool
(latent + rope row, FP8 keys in DeepGEMM's 64-slot pages, no state pool); ``QSATokenToKVPool`` keeps ONE averaged key per block
of ``compress_ratio >= 2`` tokens (``qsa/config.py``) -- Mistral's indexer scores every token.

Fremdprojekte: sgl-project/sglang PR #59290 ``srt/mem_cache/sparse_mqa_kv_pool.py`` (Apache-2.0) -- the form taken over (hybrid
pool + index keys in the K/V slot space); its rows are an MLA pool of [K | V] and its keys FP8 for DeepGEMM, which this rig's cards
(sm_120 / sm_86) do not run (``layers/deep_gemm_wrapper/configurer.py``), so here: MHA rows and keys in the model dtype.

nemochonk-1220 (k36, vi; release params.json ``dsa.fp8_kv_cache`` /
``dsa.fp8_indexer`` = true): THE ROWS IN 8 BIT, default ON.
  * K and V: int8 codes + one fp16 scale per 64 values -- formhp_kvint8's packed row, the recipe of Qwen's operation (Basalt kv_q8, MIT) --
    padded to 272 B a row at 1 x 256 (``KV_ROW_ALIGN``: the K/V stream moves 16 B words; 264 B would have no streamed form). 544 B a
    position and layer against 1 024 B bf16. Basalt's Mistral 5 row (include/basalt/models/mistral5/kernels.hpp ``kv_row_bytes``) is ONE
    K|V row of 528 B with an fp32 scale per 128 values; one row would need a one-buffer mode of the native stream, two 272-B rows reuse
    the pool, the stream, the int8 rows kernel and the store kernel as they are (+3 % against Basalt, named).
    ``FLLIPER_ML5_KV_INT8=0`` = bf16 rows as before; an explicit ``--kv-cache-dtype`` builds the rows it names (the switch reads ``auto``).
  * The index keys: 128 e4m3 codes + an fp32 power-of-two scale = 132 B (Basalt kIdxRowBytes, ``kernels/sdsa.cu`` pow2_scale /
    fp8_group), against 256 B bf16 -- the biggest post on the 5090 (2 097 152 slots x 8 layers: 4.000 -> 2.062 GiB).
    ``FLLIPER_ML5_INDEX_FP8=0`` = bf16 keys as before.
  * The MTP block's rows lie in its ring (``formhp_mtp_ring.ring_form``), int8 with the same scales; before that
    bf16, as Basalt keeps them (``cell_sizes``: the MTP block's ``kv_row_bytes(KvFmt::Bf16)``).
"""
from __future__ import annotations

import os
from typing import List, Optional

import torch

from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, unwrap_write_loc

__all__ = ["SparseMqaTokenToKVPool", "index_bytes_per_token", "ring_slots", "stream_cap", "kv_int8_on", "index_fp8_on", "kv_geometry",
           "kv_row_bytes", "index_row_bytes", "quant_index_rows", "dequant_index_rows", "store_index_rows", "kv_int8_applies", "kv_int8_fits", "served_kv_int8",
           "on_line"]

#: nemochonk-1220 (k36): the switches (default ON; "0" / "false" / "no" / "off" = the 16-bit rows of before)
KV_INT8_ENV = "FLLIPER_ML5_KV_INT8"
INDEX_FP8_ENV = "FLLIPER_ML5_INDEX_FP8"
#: the K/V row pad: a multiple of the K/V stream's 16 B copy word (formhp_kvstream.configure)
KV_ROW_ALIGN = 16
#: one index key: ``index_head_dim`` e4m3 codes + this many bytes of fp32 power-of-two scale (Basalt kIdxRowBytes = kIdxDim + 4)
INDEX_SCALE_BYTES = 4
E4M3_MAX = 448.0


def _env_on(name: str) -> bool:
    return str(os.environ.get(name, "1")).strip().lower() not in ("0", "false", "no", "off")


def kv_int8_on(kv_cache_dtype: Optional[str] = None) -> bool:
    """The K/V rows in int8 (k36, default ON) under ``--kv-cache-dtype auto`` (the operating start): off by ``FLLIPER_ML5_KV_INT8=0``; an
    explicit ``--kv-cache-dtype`` (bf16, fp8_e4m3, ...) builds the rows it names, as before."""
    if str(kv_cache_dtype or "auto").strip().lower() not in ("auto", ""):
        return False
    return _env_on(KV_INT8_ENV)


def index_fp8_on() -> bool:
    """The index keys in fp8 (k36, default ON): off by ``FLLIPER_ML5_INDEX_FP8=0``."""
    return _env_on(INDEX_FP8_ENV)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def kv_int8_fits(head_num: int, head_dim: int) -> bool:
    """The rows have an int8 form: a K/V head on this rank and whole groups of 64 values a head (formhp_kvint8.geometry); a rank without a
    K/V head (an expert rank of an uneven plan) or another head width keeps its 16-bit rows (named in the boot line)."""
    if int(head_num) <= 0:
        return False
    try:
        kv_geometry(int(head_num), int(head_dim))
    except ValueError:
        return False
    return True


def kv_int8_applies(model_config, kv_cache_dtype: Optional[str] = None, is_draft_pool_worker: bool = False, head_num: int = 1,
                    head_dim: Optional[int] = None) -> bool:
    """Does the K/V pool built for ``model_config`` (an HF config) hold the int8 rows? A sparse-MQA model with a token-exact indexer
    (``sparse_mqa_index_head_dim`` an int: Mistral Large 5 in the pool state), not a draft pool (the MTP block keeps bf16), the switch
    on, rows with an int8 form (:func:`kv_int8_fits`; ``head_dim`` None = the config's)."""
    if is_draft_pool_worker or not _is_int(getattr(model_config, "sparse_mqa_index_head_dim", None)):
        return False
    hd = head_dim if head_dim is not None else getattr(model_config, "head_dim", None)
    if not _is_int(hd) or not kv_int8_on(kv_cache_dtype):
        return False
    return kv_int8_fits(int(head_num), int(hd))


def served_kv_int8(kv_cache_dtype: Optional[str] = None) -> bool:
    """:func:`kv_int8_applies` for a caller without the model config (the plan's host RAM ledger, the L3 format tag): the SERVED checkpoint
    is Mistral Large 5 (params.json, ``formhp_mtp_ring._sparse_mqa_model``: one K/V head of 256) in the pool state, the switch on."""
    try:
        from flliper.srt.configs.mistral_large_5 import state_mode
        from flliper.srt.speculative.formhp_mtp_ring import _sparse_mqa_model

        if state_mode() != "pool" or not _sparse_mqa_model():
            return False
    except Exception:  # noqa: BLE001 -- no served model readable: the 16-bit rows of before
        return False
    return kv_int8_on(kv_cache_dtype)


#: the name of the int8 row format in the stream's ON line (formhp_kvint8.ML5_INT8_TAG is its L3 tag)
KV_INT8_FORMAT = "int8_g64a16"
MARK = "FORMHP-ML5-KV8"


def on_line(geo, head_num: int, head_dim: int, attn_layers: int, index_head_dim: int, index_fp8: bool, kv_dtype: str = "bfloat16") -> str:
    """The boot line of the target pool's row formats (``geo`` = the int8 rows' geometry, None = the 16-bit rows of ``kv_dtype``)."""
    layers = int(attn_layers)
    row16 = int(head_num) * int(head_dim) * 2
    row = row16 if geo is None else int(geo.row_bytes)
    key = index_row_bytes(index_head_dim, index_fp8)
    tok = layers * (2 * row + key)
    tok16 = layers * (2 * row16 + 2 * int(index_head_dim))
    kv = (f"K/V rows int8 codes + one fp16 scale per 64 values (formhp_kvint8, Basalt kv_q8), {row} B a row incl. {int(geo.pad)} B pad "
          f"(the stream's 16 B words), {2 * row} B K + V a position and layer against {2 * row16} B bf16" if geo is not None else
          f"K/V rows {kv_dtype}, {2 * row} B K + V a position and layer ({KV_INT8_ENV}=0, an explicit --kv-cache-dtype, a rank without a K/V "
          f"head or a head_dim without whole 64-value groups)")
    ix = (f"index keys {int(index_head_dim)} e4m3 codes + an fp32 power-of-two scale = {key} B against {2 * int(index_head_dim)} B bf16 "
          f"(Basalt kIdxRowBytes)" if index_fp8 else f"index keys bf16 {key} B ({INDEX_FP8_ENV}=0)")
    return (f"{MARK} {'ON' if geo is not None else 'OFF'}: {kv}; {ix}; {layers} attention blocks: {tok} B a token (rows + keys) against "
            f"{tok16} B all bf16 ({100.0 * (tok - tok16) / max(1, tok16):+.1f} %); the MTP block keeps its bf16 rows and keys (as Basalt)")


def kv_geometry(head_num: int, head_dim: int):
    """formhp_kvint8's packed-row geometry of one K (or V) row, padded to ``KV_ROW_ALIGN`` (272 B at 1 x 256)."""
    from flliper.srt import formhp_kvint8 as _ki

    return _ki.geometry(int(head_num), int(head_dim), KV_ROW_ALIGN)


def kv_row_bytes(head_num: int, head_dim: int, int8: bool, elem_bytes: int = 2) -> int:
    """Bytes of ONE K (or V) row of a token and layer: the padded int8 row, or ``head_num x head_dim`` 16-bit values."""
    return int(kv_geometry(head_num, head_dim).row_bytes) if int8 else int(head_num) * int(head_dim) * int(elem_bytes)


def index_row_bytes(index_head_dim: int, fp8: bool) -> int:
    """Bytes of ONE index key of a token and layer: e4m3 codes + fp32 scale, or bf16 values."""
    return int(index_head_dim) + INDEX_SCALE_BYTES if fp8 else int(index_head_dim) * 2


def index_bytes_per_token(index_head_dim: int, num_layers: int, dtype: torch.dtype = torch.bfloat16, fp8: bool = False) -> int:
    """Card bytes one token costs in the index buffers of ``num_layers`` attention layers (the planner's post and the pool read
    this function). ``fp8`` (k36): the 132-B e4m3 key + scale row."""
    if fp8:
        return index_row_bytes(index_head_dim, True) * int(num_layers)
    return int(index_head_dim) * torch.empty(0, dtype=dtype).element_size() * int(num_layers)


def pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Basalt ``pow2_scale`` (kernels/sdsa.cu): the power of two at or above ``amax / 448`` (0 for 0) -- the float's bits rounded up to the
    next exponent: ``(bits + 0x7FFFFF) & 0x7F800000``. float32 in, float32 out."""
    s = (amax.float() / E4M3_MAX).contiguous()
    b = s.view(torch.int32)
    r = ((b + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    return torch.where(s > 0, r, torch.zeros_like(s))


def quant_index_rows(x: torch.Tensor) -> torch.Tensor:
    """``[N, D]`` index keys -> ``[N, D + 4]`` uint8: e4m3 codes of ``x / s`` (saturating at +-448) and ``s`` as fp32, ``s`` = the
    power-of-two scale of the row's amax (Basalt ``fp8_group`` over the key's 128 values, ``idx_prepare_stage``). Torch ops only: no
    host sync, no data-dependent shape (capturable), every device."""
    n, d = int(x.shape[0]), int(x.shape[1])
    xf = x.float()
    s = pow2_scale(xf.abs().amax(dim=1))
    inv = torch.where(s > 0, 1.0 / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(s))
    codes = (xf * inv[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    out = torch.empty((n, d + INDEX_SCALE_BYTES), dtype=torch.uint8, device=x.device)
    out[:, :d] = codes
    out[:, d:] = s.reshape(n, 1).contiguous().view(torch.uint8).reshape(n, INDEX_SCALE_BYTES)
    return out


_IDX_STORE_KERNEL = None


def _idx_store_kernel():
    """The writer of the fp8 index rows: ONE launch for the rows of a pass (amax, the power-of-two scale, the e4m3 codes and the scale
    stored straight to the rows' slots) -- the torch recipe :func:`quant_index_rows` is ~17 small kernels a layer (a decode step of 8
    layers: ~136). Bit-identical to it: IEEE ``amax / 448`` (``div_rn``), the scale's bits rounded up to a power of two, its inverse by
    bits (exact), ``x x inv`` (exact), clamp to +-448, round half to even into e4m3 by integer arithmetic (normals: the float's
    exponent / mantissa field rounded at bit 20; subnormals: ``rint(|y| x 512)``) -- every device, the interpreter too."""
    global _IDX_STORE_KERNEL
    if _IDX_STORE_KERNEL is not None:
        return _IDX_STORE_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _idx_quant_store(x_ptr, out8_ptr, out32_ptr, loc_ptr, sx_n, sx_d, D: tl.constexpr, ROW: tl.constexpr):
        n = tl.program_id(0).to(tl.int64)
        slot = tl.load(loc_ptr + n).to(tl.int64)
        offs = tl.arange(0, D)
        x = tl.load(x_ptr + n * sx_n + offs * sx_d).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        s = tl.math.div_rn(amax, 448.0)                       # Basalt: amax / 448.0f (IEEE)
        sb = s.to(tl.int32, bitcast=True)
        p2b = (sb + 0x7FFFFF) & 0x7F800000                    # Basalt pow2_scale: the bits rounded up to the next exponent
        pos = s > 0.0
        p2 = tl.where(pos, p2b.to(tl.float32, bitcast=True), 0.0)
        inv = tl.where(pos, ((254 << 23) - p2b).to(tl.float32, bitcast=True), 0.0)   # 1 / 2^e = 2^-e, exact
        y = tl.minimum(tl.maximum(x * inv, -448.0), 448.0)   # SATFINITE
        yb = y.to(tl.int32, bitcast=True)
        a = yb & 0x7FFFFFFF
        nrm = ((a + 0x7FFFF + ((a >> 20) & 1)) >> 20) - 960   # (exp | 3 mantissa bits) rounded half to even, rebiased 127 -> 7
        v = a.to(tl.float32, bitcast=True) * 512.0            # a subnormal e4m3 is m x 2^-9: m = rint(|y| x 512)
        f = tl.floor(v)
        dlt = v - f
        odd = f - 2.0 * tl.floor(f * 0.5)
        sub = tl.where(dlt > 0.5, f + 1.0, tl.where(dlt < 0.5, f, tl.where(odd == 0.0, f, f + 1.0))).to(tl.int32)
        code = tl.where(a >= (121 << 23), nrm, sub) | ((yb >> 24) & 0x80)
        code = tl.where(y != y, 0x7F, code)                   # NaN stays NaN
        tl.store(out8_ptr + slot * ROW + offs, code.to(tl.uint8))
        tl.store(out32_ptr + slot * (ROW // 4) + D // 4, p2)

    _IDX_STORE_KERNEL = _idx_quant_store
    return _IDX_STORE_KERNEL


def _use_triton(t: torch.Tensor) -> bool:
    return bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1"


def store_index_rows(buf: torch.Tensor, loc: torch.Tensor, x: torch.Tensor) -> None:
    """Quantise the index keys ``x`` [N, D] into the fp8 rows ``loc`` (int64 [N]) of ``buf`` (uint8 [rows, D + 4]): one Triton launch on
    a CUDA tensor (capturable: no sync, no data-dependent shape), the torch recipe elsewhere."""
    n, d = int(x.shape[0]), int(x.shape[1])
    if n == 0:
        return
    row = d + INDEX_SCALE_BYTES
    if buf.dtype != torch.uint8 or not buf.is_contiguous() or int(buf.shape[-1]) != row or d & (d - 1):
        raise ValueError(f"{MARK}: fp8 index rows need a contiguous uint8 [rows, {row}] buffer and a power-of-two key width, got "
                         f"{tuple(buf.shape)} {buf.dtype}, width {d}")
    if not _use_triton(x):
        buf.index_copy_(0, loc, quant_index_rows(x))
        return
    _idx_store_kernel()[(n,)](x, buf, buf.view(torch.float32), loc, x.stride(0), x.stride(1), D=d, ROW=row)


def dequant_index_rows(rows: torch.Tensor, index_head_dim: int) -> torch.Tensor:
    """``[N, D + 4]`` uint8 rows -> ``[N, D]`` float32: ``code x scale`` (the reference and the torch scorer)."""
    d = int(index_head_dim)
    r = rows.reshape(-1, d + INDEX_SCALE_BYTES)
    codes = r[:, :d].contiguous().view(torch.float8_e4m3fn).float()
    s = r[:, d:].contiguous().view(torch.float32).reshape(-1, 1)
    return codes * s


#: the stream's selection width (``formhp_kvstream.configure(n_q_max, cap)``, a count of CELLS in blocks of 4) that makes its safe
#: rule ``n_q x (ceil(cap / 4) + 2)`` hold for an indexer that picks SINGLE rows: every one of the ``topk`` picks may sit on a page
#: of its own, so the width is ``4 x topk``
def stream_cap(topk: int) -> int:
    return 4 * int(topk)


#: nemochonk-1220 (dflash b10): rows of ONE seat's working set the ring keeps for the hit rate, by the number of
#: draft rows a request verifies (MEASURED; a count not listed keeps 4 rows a seat = the one-seat knee of the 19.12. measurement below, the
#: ring every MTP boot had). Rows <= 4 (MTP / d4), device 20.12.: 8 seats at ~65k tokens each (MTP, ring 65600) -- one call (= one seat's 4
#: rows) <= 4004 pages = 1.95 rows, the period mean 2420-2530 pages = 1.18-1.24 rows, miss 0.7-1.3 %, overflow 0; the 1-Mio. boots of the
#: day: single calls <= 5818 pages (2.84 rows), overflow 0. Changes only with a measurement (RINGSET, karte/dflash/ringset_perioden.py).
RING_HIT_ROWS = {1: 2, 2: 2, 3: 2, 4: 2}
RING_HIT_ROWS_DEFAULT = 4


def ring_hit_rows(draft_rows: int) -> int:
    return int(RING_HIT_ROWS.get(int(draft_rows), RING_HIT_ROWS_DEFAULT))


def ring_slots(seats: int, draft_rows: int, topk: int) -> int:
    """Pages per attention layer of the resident K/V ring when the K/V rows live in host RAM (``formhp_kvstream``). The planner's ring
    post and the pool build read this function; ``FLLIPER_FORMHP_KV_STREAM_SLOTS`` (the stream's switch) sets another size.

    nemochonk-1220 (dflash b10): Mistral Large 5 resolves the ring PER REQUEST (``models.mistral_large_5._mqa_pool_attend``: one
    ``resolve`` per request's rows and indexer step, the attention of those rows before the next request's resolve, stream-ordered) --
    ONE call holds the draft rows of ONE seat. The stream's exact rule (an overflow would mask rows) therefore needs
    ``draft_rows x (topk + 2)`` pages -- the floor, any seat count; before, it was sized for ``seats x draft_rows`` query rows, the form of
    a backend that resolves the whole pass at once (Qwen / Basalt, ``formhp_kvstream.n_q_max_of``: unchanged there). Above the floor the
    ring holds every seat's working set for the hit rate: ``seats x min(draft_rows, ring_hit_rows(draft_rows))`` rows of
    ``topk + 2`` pages, from the measurement (RING_HIT_ROWS). MTP / d4 with 8 seats: 65 600 -> 32 800 pages (2.0 -> 1.0 GiB of the
    5090 back to the experts); d8 / d16 with 8 seats: 65 600 (before 131 200 / 262 400 -- d16 did not fit the card).

    Measured 19.12. on the real model (karte/sel_code_gen.npz: 100k tokens of context, 192 generated tokens): the picks of 4
    consecutive tokens lie in p50 1899 / p90 2519 / max 3226 distinct pages -- 40 % of the rule's 8200 a seat; an LRU ring of 8192
    pages a layer reloads p50 9 / p90 67 pages a token and layer, 16384 pages no fewer (what is left are rows never read before)."""
    from flliper.srt import formhp_kvstream as _ks

    rows = max(1, int(draft_rows))
    cap = stream_cap(topk)
    floor = _ks.safe_slots(rows, cap)
    hit = _ks.safe_slots(max(1, int(seats)) * min(rows, ring_hit_rows(rows)), cap)
    return max(floor, hit)


def ring_grows(seats: int, draft_rows: int, topk: int, env: Any = None) -> bool:
    """Does the ring follow the requests (formhp_seat_pages)? Where the states of a seat have pages of their own, nobody has set the ring's size, and more seats need a larger one. The plan and the pool's birth ask."""
    import os

    from flliper.srt import formhp_one_piece, formhp_seat_pages

    env = os.environ if env is None else env
    try:
        fixed = int(str(env.get("FLLIPER_FORMHP_KV_STREAM_SLOTS", "") or "0").strip() or 0) > 0
    except ValueError:
        fixed = False
    return not fixed and formhp_one_piece.on(env) and formhp_seat_pages.on(env) and ring_slots(seats, draft_rows, topk) > ring_slots(1, draft_rows, topk)


#: a card's pages (FORMHP-STATECACHE has the same)
RING_GRANULE = 2 << 20


def ring_arena_bytes(slots: int, row_bytes: int, grows: bool) -> int:
    """Bytes of ONE arena (K or V of a layer) of ``slots`` pages of 4 rows; one that grows is whole granules."""
    n = int(slots) * 4 * int(row_bytes)
    return -(-n // RING_GRANULE) * RING_GRANULE if grows else n


class SparseMqaTokenToKVPool(HybridLinearKVPool):
    """:class:`HybridLinearKVPool` + ``index_k_buffer_pool[layer]`` [rows, index_head_dim]: the indexer key of every token slot.
    ``sparse_mqa_index_fp8`` (k36): the keys are 132-B rows (``index_head_dim`` e4m3 codes + an fp32 power-of-two scale, uint8)."""

    def __init__(self, *, sparse_mqa_index_head_dim: int, sparse_mqa_index_dtype: Optional[torch.dtype] = None,
                 sparse_mqa_index_fp8: bool = False, **kwargs):
        # super().__init__ sizes mem_usage through the overridden get_kv_size_bytes: the buffers get a placeholder first
        self.index_k_buffer_pool: List[torch.Tensor] = []
        self.index_head_dim = int(sparse_mqa_index_head_dim)
        self.index_fp8 = bool(sparse_mqa_index_fp8)
        if kwargs.get("use_mla"):
            raise ValueError("SparseMqaTokenToKVPool: sparse MQA rows are one K/V head in an MHA pool (K and V buffers), not an MLA pool")
        super().__init__(**kwargs)
        fp = self.full_kv_pool
        k_bufs = getattr(fp, "k_buffer", None)
        # the K/V buffers' own row count (a streamed pool rounds it to its pages): the same slot space
        rows = int(k_bufs[0].shape[0]) if k_bufs else int(self.size) + int(self.page_size)
        if int(self.head_num) <= 0:
            # a rank that holds no K/V head (an expert rank of an uneven plan: its K/V buffers are zero-width) holds no index key
            # either (boot 19.12.: 320 MiB of keys nobody reads on each 3080)
            rows = 0
        if self.index_fp8:
            self.index_dtype = torch.uint8
            width = index_row_bytes(self.index_head_dim, True)
        else:
            dt = sparse_mqa_index_dtype
            if dt is None:
                dt = self.dtype if self.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
            self.index_dtype = dt
            width = self.index_head_dim
        bufs = None
        try:   # nemochonk-1221 (k48 (iii)) FORMHP-KVINDEX: the host's keys on one VMM reservation (every row backed at the boot), the cap elastic
            from flliper.srt import formhp_kv_index_vmm as _kiv

            bufs = _kiv.alloc_index_buffers(self.device, self.full_layer_nums, rows, width, self.index_dtype)
        except Exception:  # noqa: BLE001 -- the plain buffers
            bufs = None
        self.index_k_buffer_pool = bufs if bufs is not None else [torch.zeros((rows, width), dtype=self.index_dtype, device=self.device)
                                                                  for _ in range(self.full_layer_nums)]
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / 2**30

    # ---- the K / V row buffers by their plain names ---------------------------------------------------------------------------
    # The speculative round engine's self-test names the rows a draft stretch writes through ``pool.k_buffer`` / ``pool.v_buffer``
    # (speculative/formhp_cxx_tail._kv_views, formhp_mtp_cxx_tail._pool_k0): the draft pool of this model is this class, its rows
    # are the full pool's.
    @property
    def k_buffer(self):
        return self.full_kv_pool.k_buffer

    @property
    def v_buffer(self):
        return self.full_kv_pool.v_buffer

    # ---- the index keys, by K/V slot -----------------------------------------------------------------------------------------
    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """[rows, index_head_dim] of attention layer ``layer_id`` (global id), row = K/V slot; under ``index_fp8`` the uint8 rows
        [rows, index_head_dim + 4] (the readers: ``dsa_index_scores`` takes them as they are, the torch scorer via
        :func:`dequant_index_rows`)."""
        self._wait_for_layer(layer_id)
        return self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def set_index_k_buffer(self, layer_id: int, loc, index_k: torch.Tensor) -> None:
        loc, _, full_loc = unwrap_write_loc(loc)
        loc = (full_loc if full_loc is not None else loc).reshape(-1).to(torch.int64)
        buf = self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]
        rows = index_k.reshape(loc.shape[0], -1)
        if self.index_fp8:
            store_index_rows(buf, loc, rows)       # k36: e4m3 codes + fp32 power-of-two scale, one launch
            return
        buf.index_copy_(0, loc, rows.to(buf.dtype))

    def index_bytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self.index_k_buffer_pool)

    # ---- what the generic pool code asks ---------------------------------------------------------------------------------------
    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        return k_size + self.index_bytes(), v_size

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """K/V rows and their index keys move together (a slot never holds a foreign key)."""
        super().move_kv_cache(tgt_loc, src_loc)
        self.move_index_rows(tgt_loc, src_loc)

    def move_index_rows(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        if tgt_loc.numel() == 0:
            return
        tgt, src = tgt_loc.reshape(-1).to(torch.int64), src_loc.reshape(-1).to(torch.int64)
        from flliper.srt import formhp_keys_rest

        formhp_keys_rest.need(tgt, src)                  # (no row of a conversation that rests is read or written without its memory)
        for buf in self.index_k_buffer_pool:
            buf.index_copy_(0, tgt, buf.index_select(0, src))
