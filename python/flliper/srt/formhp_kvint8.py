# SPDX-License-Identifier: Apache-2.0
"""FORMHP-KVINT8: the QSA layers' K/V on the Form B host as int8 codes with one fp16 scale per 64 values (formhp-kvint8-1102).

 (origin, S6 "KV int8 mit Skala, alle Leser/Schreiber, HiCache, Ledger").
SWITCH (formhp-kvdtype-1105): ``--kv-cache-dtype int8_g64``; any other
dtype keeps its format (``fp8_e4m3`` = the fp8 e4m3 cell as before, byte-identical). ``FLLIPER_FORMHP_KV_INT8`` is only an alias that sets the arg
(``reconcile_kv_format``). The NF Form B profile sets int8_g64 (tools/profiles/profconv/nf-nvfp4-b.env / nf-int4-b.env, NF_FORMB_KV_DTYPE).

THE FORMAT (Basalt ``kv_q8.hpp`` / ``kv_q8.cu``, MIT): per cell (one token, one layer), per KV head, per 64 values of K and of V
``scale = fp16(max|x| / 127)``, ``code = clamp(rint(x / scale), -127, 127)`` quantised against the STORED scale, ``x' = code * scale``.
1056 B per cell and layer (1024 B codes + 32 B scales) against fp8's 1024 B: **+3.1 % per cell, 13056 -> 13440 B/token with the indexer key
(+384 B, +2.9 %)**. int8 is NOT a memory saving over fp8 (Basalt's int8 halves against fp16); it is a PRECISION step (a half step of
amax/254 = 0.39 % of the group maximum against e4m3's up to 6.25 % relative) and the format Basalt's KV-stream kernels speak.

THE LAYOUT (the one deviation from Basalt, deliberate): ONE PACKED ROW per token and layer for each of K and V,
``[codes: kv_heads x head_dim int8 | scales: kv_heads x head_dim/64 fp16]`` = 528 B at 2 x 256. The pool is the stock ``MHATokenToKVPool`` with
head_num = 1, head_dim = 528, dtype uint8 (:class:`MHATokenToKVPoolInt8` only overrides the writer). So the born stage tensors (the KV stage
machine prices them as before), ``KvPageCopier`` (KV-BACK), the HiCache L2 host pools (one homogeneous array, sizes follow ``head_num x head_dim``),
the L3 canonical page (a cell of 1056 B is even, the scales sit INSIDE each K/V half) and the PD transfer all see one byte buffer: a scale can
never be left behind or restored under foreign codes. Basalt keeps the scales in separate arrays ``[page][head][page_size][dim/64]``; that would
need a parallel transfer in every one of those paths. (528 B is not a multiple of 128, so the HiCache JIT copy kernel steps aside for the
sgl-kernel copy, which has no such rule: ``can_use_hicache_jit_kernel`` returns False and logs it once.)

READERS (qsa/sparse_attn.py, qwen_sparse_attn_backend.py): the rows kernel and the compact gather dequantise in the load (``code * scale`` in fp32,
then the query dtype); the chunk-prefill gather and the CPU reference dequantise with :func:`dequantize_rows`. The e4m3 pack for xqa is never
asked for an int8 pool (its dtype is uint8, not float8): the bf16 pack runs, filled by the int8 gather. INDEXER: unchanged (bf16 compressed keys,
64 B/token/layer, a separate buffer).

Fremdprojekte: Basalt (jesdga95/basalt @ b9f9b125, MIT) -- the quantisation recipe and the cell size are taken 1:1 from kv_q8.hpp/kv_q8.cu; the
kernels are Triton ports (our readers and writers are Triton), the packed-row layout is ours. SGLang HiCache (in tree) carries the bytes."""

from __future__ import annotations

import logging

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin  # item 12: capgate-1103 -- a cudaHostAlloc beside another thread's recording invalidates it
import os
from typing import NamedTuple, Optional

from flliper.srt.pdflip import kv_int8_switch as _kvsw

logger = logging.getLogger(__name__)

MARK = "FORMHP-KVINT8"
XQA_PACK_PAGE = 64  # QwenSparseAttnBackend._TRTLLM_SPARSE_PAGE_SIZE: the page-aligned stride of the xqa pack (a test pins the two together)
XQA_PACK_ROWS = 64  # the pack scratch's row capacity: ``_cuda_graph_max_tokens or 64`` (the verify scratch's capacity)
F16_MAX = 65504.0  # the largest finite fp16: the saturation of the per-group scale (review 36 F5)
GROUP = 64
CODE_MAX = 127
FP8_CELL_BYTES = 1024  # 2 x kv_heads(2) x head_dim(256) x 1 B: the cell this replaces (Qwen3.8-Flash-Next)


class Geometry(NamedTuple):
    kv_heads: int
    head_dim: int
    groups: int  # scale groups per head
    row_bytes: int  # one packed K (or V) row: codes + scales (+ pad): the row STRIDE of the pool / stream
    cell_bytes: int  # K + V
    scale_bytes_per_cell: int  # K + V scales
    pad: int = 0  # nemochonk-1220 (k36): zero bytes behind the scales, so a row is a multiple of the stream's 16 B copy word


def geometry(kv_heads: int, head_dim: int, align: int = 1) -> Geometry:
    """``align`` (nemochonk-1220 k36, Mistral Large 5): the row is rounded up to a multiple of ``align`` bytes with zero pad behind the scales --
    1 x 256 packs to 264 B, which the K/V stream (16 B copy words, ``formhp_kvstream.configure``) cannot move; 272 B can. 1 = no pad (Qwen's 2 x 256
    = 528 B, unchanged)."""
    kv_heads, head_dim, align = int(kv_heads), int(head_dim), max(1, int(align))
    if head_dim <= 0 or head_dim % GROUP != 0:
        raise ValueError(f"{MARK}: head_dim {head_dim} must be a multiple of {GROUP} (one fp16 scale per {GROUP} values)")
    groups = head_dim // GROUP
    if groups & (groups - 1):
        raise ValueError(f"{MARK}: head_dim {head_dim} / {GROUP} = {groups} scale groups per head must be a power of two (the store kernel's arange)")
    data = kv_heads * head_dim + kv_heads * groups * 2
    row = -(-data // align) * align
    return Geometry(kv_heads, head_dim, groups, row, 2 * row, 2 * kv_heads * groups * 2, row - data)


def data_bytes(g: Geometry) -> int:
    """Codes + scales of one row (``row_bytes`` without the pad)."""
    return int(g.row_bytes) - int(g.pad)


def align_of(g: Geometry) -> int:
    """The ``align`` that rebuilds ``g`` from (kv_heads, head_dim): its row width when it carries a pad, else 1."""
    return int(g.row_bytes) if int(g.pad) else 1


def extra_cell_bytes_per_layer(kv_heads: int, head_dim: int, base_kv_bytes: int = 1) -> int:
    """What the int8 cell adds to the cell the pool configurator would otherwise book for one layer: int8 cell (1056 B at 2 x 256) minus the BASE cell
    (``2 x kv_heads x head_dim x base_kv_bytes``: 1024 B under fp8 = +32 B; under ``--kv-cache-dtype auto`` = bf16 the base is 2048 B and the delta is
    NEGATIVE -- the int8 pool is smaller than the bf16 one the configurator priced, review 8: the old fixed +32 over-booked 2080 against 1056)."""
    g = geometry(kv_heads, head_dim)
    return g.cell_bytes - 2 * g.kv_heads * g.head_dim * int(base_kv_bytes)


def _envs():
    from flliper.srt.environ import envs

    return envs


# ------------------------------------------------------------------------------------------------------------------ the switch: --kv-cache-dtype
# formhp-kvdtype-1105: THE source is ``--kv-cache-dtype int8_g64``.
# ServerArgs resolves it once (the FLLIPER_FORMHP_KV_INT8 alias included: ``reconcile_kv_format``), binds it here (``bind_args``) and publishes it for
# the processes it starts (FLLIPER_FORMHP_KV_FORMAT, a mirror only ServerArgs writes). Every predicate below reads THAT value -- never the alias env:
# an env without the arg can no longer switch the cell behind server_args' back. The ON line, the pool plan, the planner posts (geometry), the VRAM
# ledger (through the plan), the L3 / HiCache identity, the KV stream and the FEATURE-EFFECT kv_int8 line all follow it.
KV_DTYPE = _kvsw.KV_DTYPE_INT8
BASE_KV_DTYPE = _kvsw.BASE_KV_DTYPE
_ARGS = {"kv_cache_dtype": None}


def reconcile_kv_format(kv_cache_dtype, kv_int8_env):
    """The alias rule (``pdflip.kv_int8_switch.reconcile_kv_format``, one implementation for ServerArgs and the launcher)."""
    return _kvsw.reconcile_kv_format(kv_cache_dtype, kv_int8_env)


def base_kv_dtype(kv_cache_dtype) -> str:
    """--kv-cache-dtype as every consumer other than the QSA int8 cell reads it (int8_g64 -> fp8_e4m3)."""
    return _kvsw.base_kv_dtype(kv_cache_dtype)


def bind_args(server_args) -> str:
    """Bind THIS process to the resolved ``server_args.kv_cache_dtype`` (ServerArgs, and every ModelRunner from its own copy). Returns the value."""
    v = str(getattr(server_args, "kv_cache_dtype", None) or "auto")
    _ARGS["kv_cache_dtype"] = v
    return v


def args_kv_dtype() -> Optional[str]:
    """The resolved --kv-cache-dtype this process follows: the bound value, else the mirror ServerArgs published, else None (no server args: the fp8 cell)."""
    if _ARGS["kv_cache_dtype"] is not None:
        return _ARGS["kv_cache_dtype"]
    v = str(_envs().FLLIPER_FORMHP_KV_FORMAT.get() or "")
    return v or None


def switch_on() -> bool:
    """--kv-cache-dtype int8_g64 (resolved); the alias env is not read here."""
    return args_kv_dtype() == KV_DTYPE


def wanted() -> bool:
    """The arg under ``--formhp``; the caller adds the model condition (a QSA profile)."""
    return switch_on() and bool(_envs().FLLIPER_FORMHP.get())


def check_arg_applies(server_args, hf_config=None, is_draft_worker: bool = False) -> bool:
    """The arg is never silently ignored: ``--kv-cache-dtype int8_g64`` on a target runner needs --formhp and a QSA checkpoint, else ValueError by name.
    A draft runner keeps the base fp8 pools (its own model has no QSA cell) and returns False. Returns True when this runner's QSA layers get the cell."""
    if str(getattr(server_args, "kv_cache_dtype", None) or "auto") != KV_DTYPE or is_draft_worker:
        return False
    if not bool(_envs().FLLIPER_FORMHP.get()):
        raise ValueError(f"{MARK}: --kv-cache-dtype {KV_DTYPE} is the Form B host's int8 cell and needs --formhp; pass --kv-cache-dtype {BASE_KV_DTYPE}")
    try:
        from flliper.srt.layers.attention.qsa.config import parse_qsa_profile

        qsa = hf_config is not None and parse_qsa_profile(hf_config) is not None
    except Exception:  # noqa: BLE001 -- a malformed profile is not a QSA model (rank_applies' reading)
        qsa = False
    if not qsa:
        raise ValueError(f"{MARK}: --kv-cache-dtype {KV_DTYPE} is the int8 cell of the QSA layers; this checkpoint has no QSA profile -- pass "
                         f"--kv-cache-dtype {BASE_KV_DTYPE}")
    return True


def identity_kv_dtype(server_args) -> str:
    """The dtype part of the L3 / HiCache identity: the BASE dtype of the arg + this rank's format tag (``fp8_e4m3+int8g64`` while it builds the int8
    cell) -- the identity a store had while the cell came from the env, so the int8 stores of the env era keep their keys."""
    return base_kv_dtype(str(getattr(server_args, "kv_cache_dtype", None) or "auto")).lower() + kv_format_tag(server_args)


#: What THIS process (= this rank) built: None = no KV pool built yet, True / False = the int8 / the fp8 cell. A Form A worker (no attention, no KV) and a
#: non-QSA rank never build the int8 pool, so under the same --formhp environment their tag is '' (review 8 MUST: the tag came from ``wanted()``
#: alone and would have stored an fp8 rank's pages under +int8g64 -- a wrong READ later, not a miss).
_BUILT = {"int8": None}


#: The tag ``kv_format_tag`` handed out from the PREDICATE (before any pool existed): the L3 / HiCache identity hash is keyed on it. ``mark_built`` checks the pool
#: that is then really built against it (review 14: a fallback to the fp8 cell after the identity said int8 would store fp8 pages under +int8g64).
_TAGGED = {"tag": None}


def mark_built(int8: bool) -> None:
    built = "+int8g64" if int8 else ""
    said = _TAGGED["tag"]
    if said is not None and said != built:
        raise RuntimeError(
            f"{MARK}: the L3 / HiCache identity was keyed on the tag {said!r} (rank_applies, before the pool existed) but this rank built the "
            f"{'int8' if int8 else 'fp8'} cell (tag {built!r}): the stored bytes would not be the bytes the identity names. Start with "
            "--kv-cache-dtype fp8_e4m3 for the fp8 cell, or fix the predicate / the pool plan so they agree")
    _BUILT["int8"] = bool(int8)


def rank_applies(hf_config=None, is_draft_pool_worker: bool = False, on: Optional[bool] = None) -> bool:
    """THE one predicate: does this rank build the int8 cell? The switch under --formhp, a QSA model, not a draft pool, not a Form A worker (which runs no
    attention). The pool construction (model_runner_kv_cache_mixin) and the L3 tag (before the pool exists) both use it."""
    # ``on``: the arg's value when the caller holds the server args (kv_format_tag); None = the value this process is bound to (wanted())
    if not (wanted() if on is None else (bool(on) and bool(_envs().FLLIPER_FORMHP.get()))) or is_draft_pool_worker:
        return False
    try:
        from flliper.srt.layers.attention.qsa.config import parse_qsa_profile
        from flliper.srt.rank_role import this_rank_is_form_a_worker

        if this_rank_is_form_a_worker():
            return False
        return hf_config is not None and parse_qsa_profile(hf_config) is not None
    except Exception:  # noqa: BLE001 -- unreadable: not int8 (the fp8 cell is the default format)
        return False


def kv_format_tag(server_args=None) -> str:
    """The suffix of the L3 / HiCache byte-format identity of THIS rank: '' for the fp8 cell (old keys untouched), '+int8g64' for the int8 cell. The pool the
    process built decides (``mark_built``); before any pool exists the shared predicate :func:`rank_applies` does, on the model of ``server_args``.
    formhp-kvdtype-1105: with ``server_args`` its --kv-cache-dtype is the switch (one source); without, the value this process is bound to."""
    arg = str(getattr(server_args, "kv_cache_dtype", None) or "") if server_args is not None else ""
    on = (arg == KV_DTYPE) if arg else switch_on()
    if not (on and bool(_envs().FLLIPER_FORMHP.get())):
        return _ml5_format_tag(server_args, arg)
    return _qsa_format_tag(server_args, on)


#: nemochonk-1220 (k36): the format tag of Mistral Large 5's padded int8 rows (its own switch, --kv-cache-dtype stays auto): never the bf16 rows' ''
ML5_INT8_TAG = "+int8g64a16"


def _ml5_format_tag(server_args, arg: str) -> str:
    """'' unless the served model is Mistral Large 5 in the pool state (its sparse-MQA rows in the runtime pool) with the int8 rows on
    (``sparse_mqa_kv_pool.served_kv_int8``): then :data:`ML5_INT8_TAG`, so an L3 / HiCache store never reads bf16 rows of an earlier boot
    as int8 (or the reverse). Reads only the cached declared config (``formhp_mtp_ring._sparse_mqa_model``), no model config build."""
    try:
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import served_kv_int8

        return ML5_INT8_TAG if served_kv_int8(arg or None) else ""
    except Exception:  # noqa: BLE001 -- unreadable: the 16-bit tag of before
        return ""


def _qsa_format_tag(server_args, on: bool) -> str:
    if _BUILT["int8"] is not None:
        return "+int8g64" if _BUILT["int8"] else ""
    hf = None
    try:
        hf = server_args.get_model_config().hf_config if server_args is not None else None
    except Exception:  # noqa: BLE001
        hf = None
    tag = "+int8g64" if rank_applies(hf, on=on) else ""
    said = _TAGGED["tag"]
    if said is not None and said != tag:
        # formhp-kvint8-1104 (review §2 SOLL): two identity callers before the pool got DIFFERENT tags (e.g. one without a readable model config):
        # the rank-identity hash and the L3 format record would name different byte formats for the same store -- refuse by name
        raise RuntimeError(
            f"{MARK}: the L3 / HiCache format tag was {said!r} for an earlier identity caller and is {tag!r} now (before the pool existed): two keys of "
            "this rank would name different KV byte formats. Every caller must see the same model config; --kv-cache-dtype fp8_e4m3 = the fp8 cell")
    _TAGGED["tag"] = tag  # remembered: every later caller and mark_built (the pool built later) must agree with it
    return tag


def on_line(geo: Geometry, attn_layers: int, indexer_bytes_per_layer: int = 64, kv_cache_dtype: str = "fp8_e4m3") -> str:
    layers = int(attn_layers)
    fp8_cell = layers * (2 * geo.kv_heads * geo.head_dim + int(indexer_bytes_per_layer))
    int8_cell = layers * (geo.cell_bytes + int(indexer_bytes_per_layer))
    return (
        f"{MARK} ON (--kv-cache-dtype {KV_DTYPE}): the QSA layers' K/V are int8 codes + fp16 scale per {GROUP} values (Basalt kv_q8), one packed row of "
        f"{geo.row_bytes} B per token, "
        f"layer and K/V half (pool head_num 1 x head_dim {geo.row_bytes}, uint8): {geo.cell_bytes} B per cell and layer against {2 * geo.kv_heads * geo.head_dim} B "
        f"({kv_cache_dtype}), {int8_cell} B/token over {layers} layers with the indexer key against {fp8_cell} "
        f"({100.0 * (int8_cell - fp8_cell) / fp8_cell:+.1f} %: no memory saving over fp8, a precision step: half step amax/254 = 0.39 % of the group maximum). "
        f"xqa pack (review 36 F4): the packed int8 rows cannot be handed to xqa as e4m3 bytes, so the pack scratch is bf16 (2 B per value) where the 5090's fp8 pack is "
        f"1 B: +{xqa_pack_extra_bytes(geo.kv_heads, geo.head_dim) / (1 << 20):.0f} MiB, booked in the plan's kv post. "
        f"--kv-cache-dtype fp8_e4m3 = the fp8 cell as before"
    )


def xqa_pack_extra_bytes(kv_heads: int, head_dim: int, budget: int = 2048, ratio: int = 4, rows: int = XQA_PACK_ROWS) -> int:
    """review 36 F4: the bytes the xqa pack scratch grows by under the int8 cell. The fp8 cell's pack on the sm_120 host is a byte copy of the e4m3 rows (formhp-xqafp8-1028,
    1 B per value); the int8 cell has no e4m3 bytes, so its pack is the 16-bit dequantised gather (2 B per value): +1 B per value of K and V over
    ``rows x stride`` pack rows, ``stride`` = (top-k + ratio - 1) rounded up to the pack page. The scratch is ONE pair of buffers shared by every layer. Qwen3.8-Flash-Next:
    2 x 64 x 2112 x 2 x 256 B = 132 MiB."""
    stride = -(-(int(budget) + int(ratio) - 1) // XQA_PACK_PAGE) * XQA_PACK_PAGE
    return 2 * int(rows) * stride * int(kv_heads) * int(head_dim)


# ------------------------------------------------------------------------------------------------------------------ geometry registry
_GEOM: Optional[Geometry] = None


def configure(kv_heads: int, head_dim: int, align: int = 1) -> Geometry:
    """The logical K/V geometry the packed pool is built for (set once, before the pool is constructed); ``align`` see :func:`geometry`."""
    global _GEOM
    _GEOM = geometry(kv_heads, head_dim, align)
    return _GEOM


def current_geometry() -> Optional[Geometry]:
    return _GEOM


def _reset_for_tests() -> None:
    global _GEOM
    _GEOM = None
    _BUILT["int8"] = None
    _TAGGED["tag"] = None
    _ARGS["kv_cache_dtype"] = None
    _EFFECT["done"] = False
    _EFFECT["closed"] = False
    _LAYERS.clear()
    _PENDING.clear()
    _PROBED.clear()


def pool_geometry(pool) -> Optional[Geometry]:
    """The int8 geometry of a KV pool (the hybrid / QSA pool delegates to its full pool), or None for an fp8 / 16-bit pool."""
    for p in (pool, getattr(pool, "full_kv_pool", None)):
        g = getattr(p, "kv_int8_geometry", None)
        if g is not None:
            return g
    return None


# ------------------------------------------------------------------------------------------------------------------ the reference
def quantize_rows(x, align: int = 1):
    """``[N, kv_heads, head_dim]`` float -> packed ``[N, row_bytes]`` uint8: the Basalt recipe, in torch (the pin for the Triton writer).
    ``align`` (k36): the row's zero pad behind the scales, see :func:`geometry`."""
    import torch

    n, h, d = x.shape
    g = geometry(h, d, align)
    xf = x.float().reshape(n, h, g.groups, GROUP)
    amax = xf.abs().amax(dim=-1)
    sc = amax / float(CODE_MAX)
    # review 36 F5: the fp16 scale saturates at 65504 instead of running to inf (amax > 65504 x 127 would make 0 x inf = NaN for the whole group). ``where`` on ``>``
    # (not ``clamp``) so a NaN amax stays what it was and is not turned into 65504; the Triton writer's ``tl.max`` drops NaN lanes as before (unchanged here).
    s16 = torch.where(sc > F16_MAX, torch.full_like(sc, F16_MAX), sc).to(torch.float16)
    sf = s16.float().unsqueeze(-1)
    pos = sf > 0
    q = torch.where(pos, torch.clamp(torch.round(xf / torch.where(pos, sf, torch.ones_like(sf))), -CODE_MAX, CODE_MAX), torch.zeros_like(xf))
    codes = q.to(torch.int8).reshape(n, h * d).view(torch.uint8)
    scales = s16.reshape(n, h * g.groups).contiguous().view(torch.uint8)
    parts = [codes, scales]
    if g.pad:
        parts.append(torch.zeros((n, g.pad), dtype=torch.uint8, device=codes.device))
    return torch.cat(parts, dim=1).contiguous()


#: rows dequantised per step by ``dequantize_rows(..., dtype=)``: the fp32 temporaries (codes, scales, product) are 3 x 4 B x kv_heads x head_dim per row, so a step is
#: ~25 MiB at 2 x 256 instead of ~6 KB per token of the whole sequence (review 36 F3: a 1M-token sequence took ~6 GiB of unbooked temporaries)
DEQUANT_CHUNK_ROWS = 4096


def dequantize_rows(packed, kv_heads: int, head_dim: int, dtype=None, align: int = 1):
    """Packed ``[N, row_bytes]`` uint8 -> ``[N, kv_heads, head_dim]`` (``code * scale``): float32 in one step (``dtype=None``, the reference / tests), or -- with
    ``dtype`` -- written straight into an output of that dtype in steps of ``DEQUANT_CHUNK_ROWS`` rows (the fp32 math is the same, value for value; only its
    temporaries stay small). ``align`` (k36): rows with zero pad behind the scales (the pad is never read)."""
    import torch

    g = geometry(kv_heads, head_dim, align)
    packed = packed.reshape(-1, g.row_bytes)
    n = packed.shape[0]
    end = data_bytes(g)

    def _step(blk):
        m = blk.shape[0]
        codes = blk[:, : kv_heads * head_dim].contiguous().view(torch.int8).float().reshape(m, kv_heads, g.groups, GROUP)
        scales = blk[:, kv_heads * head_dim : end].contiguous().view(torch.float16).float().reshape(m, kv_heads, g.groups, 1)
        return (codes * scales).reshape(m, kv_heads, head_dim)

    if dtype is None:
        return _step(packed)
    out = torch.empty((n, kv_heads, head_dim), dtype=dtype, device=packed.device)
    for i in range(0, n, DEQUANT_CHUNK_ROWS):
        out[i : i + DEQUANT_CHUNK_ROWS] = _step(packed[i : i + DEQUANT_CHUNK_ROWS]).to(dtype)
    return out


# ------------------------------------------------------------------------------------------------------------------ the writer kernel
def _kernels():
    """The writers' module (Triton is loaded by whoever writes first, not by whoever asks for the format)."""
    from flliper.kernels.ops.kvcache import int8_rows

    return int8_rows


def _store_kernel():
    return _kernels().quant_store


def _use_triton(t) -> bool:
    return bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1"


def quant_store(k, v, k_buf, v_buf, loc, kv_heads: int, head_dim: int, align: int = 1) -> None:
    """Quantise ``k`` / ``v`` (``[N, kv_heads, head_dim]``) into the packed rows ``loc`` of ``k_buf`` / ``v_buf`` (``[rows, 1, row_bytes]`` uint8).
    One Triton launch per half on a CUDA tensor (graph capturable: no sync, no data-dependent shape); the torch recipe elsewhere. ``align`` (k36): the
    pool's row pad (the writer never touches it; the pool allocates it zeroed)."""
    import torch

    g = geometry(kv_heads, head_dim, align)
    n = int(k.shape[0])
    if n == 0:
        return
    loc = loc.reshape(-1)
    if not _use_triton(k):
        k_buf.view(-1, g.row_bytes)[loc.long()] = quantize_rows(k, align)
        v_buf.view(-1, g.row_bytes)[loc.long()] = quantize_rows(v, align)
        return
    kern = _store_kernel()
    for x, buf in ((k, k_buf), (v, v_buf)):
        if buf.dtype != torch.uint8 or not buf.is_contiguous() or buf.shape[-1] != g.row_bytes:
            raise ValueError(f"{MARK}: pool buffer must be a contiguous uint8 [rows, 1, {g.row_bytes}], got {tuple(buf.shape)} {buf.dtype}")
        buf8, buf16 = buf.view(torch.int8), buf.view(torch.float16)
        kern[(n, g.kv_heads)](x, buf8, buf16, loc, x.stride(0), x.stride(1), ROW8=g.row_bytes, ROW16=g.row_bytes // 2, H=g.kv_heads,
                              D=g.head_dim, G=g.groups)


def quant_store_committed(k, v, k_bufs, v_bufs, loc_2d, commit_lens, kv_heads: int, head_dim: int, bound: int, offsets=None, check: bool = False) -> None:
    """v100-1224 (FORMHP-DRAFT-CELLS): a draft round's rows into the packed rows of EVERY layer, one launch. ``k`` / ``v``: ``[layers, sessions x block, kv_heads, head_dim]``;
    ``loc_2d``: ``[sessions, block]`` slots, of which a session's first ``commit_lens`` are written; ``k_bufs`` / ``v_bufs``: the layers' ``[rows, 1, row_bytes]`` uint8 buffers, of one shape;
    ``offsets``: their byte distances from layer 0's (``memory_pool.layer_buffer_offsets``). Graph capturable, no host read."""
    import torch

    g = geometry(kv_heads, head_dim)
    layers, (bs, block) = int(k.shape[0]), (int(x) for x in loc_2d.shape)
    if layers == 0 or bs * block == 0:
        return
    for x, bufs in ((k, k_bufs), (v, v_bufs)):
        if tuple(x.shape) != (layers, bs * block, g.kv_heads, g.head_dim) or len(bufs) != layers:
            raise ValueError(f"{MARK}: {layers} layers of {bs} x {block} rows [{g.kv_heads}, {g.head_dim}] expected, got {tuple(x.shape)} for {len(bufs)} buffers")
        if any(b.dtype != torch.uint8 or not b.is_contiguous() or b.shape[-1] != g.row_bytes for b in bufs):
            raise ValueError(f"{MARK}: every layer's buffer must be contiguous uint8 [rows, 1, {g.row_bytes}]")
    if not _use_triton(k):
        there = (torch.arange(block, device=loc_2d.device)[None] < commit_lens.to(loc_2d.device)[:, None]).reshape(-1)
        loc = loc_2d.reshape(-1)[there].long()
        for x, bufs in ((k, k_bufs), (v, v_bufs)):
            for layer in range(layers):
                bufs[layer].view(-1, g.row_bytes)[loc] = quantize_rows(x[layer][there])
        return
    if offsets is None:
        from flliper.srt.mem_cache.memory_pool import layer_buffer_offsets

        offsets = layer_buffer_offsets(k_bufs, v_bufs, k.device)
    k0, v0 = k_bufs[0], v_bufs[0]
    k, v = (x if x.stride()[1:] == (g.kv_heads * g.head_dim, g.head_dim, 1) else x.contiguous() for x in (k, v))      # (the front rows of a workspace: a layer in one piece, the layers apart)
    _kernels().quant_store_committed[(layers * bs, block, g.kv_heads)](
        k, v, k0.view(torch.int8), v0.view(torch.int8), k0.view(torch.float16), v0.view(torch.float16), offsets[0], offsets[1], loc_2d.contiguous(), commit_lens.contiguous(), k.stride(0), v.stride(0), block, bs,
        int(bound), ROW8=g.row_bytes, ROW16=g.row_bytes // 2, H=g.kv_heads, D=g.head_dim, G=g.groups, debug=bool(check))


def pack_rows(x, kv_heads: int, head_dim: int, align: int = 1):
    """``[N, kv_heads, head_dim]`` -> packed ``[N, 1, row_bytes]`` uint8 (the rows the stock writer stores). ``align`` (k36): the pad is zero."""
    import torch

    g = geometry(kv_heads, head_dim, align)
    out = (torch.zeros if g.pad else torch.empty)((int(x.shape[0]), 1, g.row_bytes), dtype=torch.uint8, device=x.device)
    if int(x.shape[0]):
        _pack_half(x, out, g)
    return out


def _pack_half(x, out, g: Geometry) -> None:
    import torch

    n = int(x.shape[0])
    if not _use_triton(x):
        out.view(-1, g.row_bytes)[:] = quantize_rows(x, align_of(g))
        return
    loc = torch.arange(n, device=x.device, dtype=torch.int64)
    _store_kernel()[(n, g.kv_heads)](x, out.view(torch.int8), out.view(torch.float16), loc, x.stride(0), x.stride(1), ROW8=g.row_bytes,
                                     ROW16=g.row_bytes // 2, H=g.kv_heads, D=g.head_dim, G=g.groups)


# ------------------------------------------------------------------------------------------------------------------ the pool
_POOL_CLS = None


def _pool_class():
    global _POOL_CLS
    if _POOL_CLS is not None:
        return _POOL_CLS
    import torch

    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool

    class MHATokenToKVPoolInt8(MHATokenToKVPool):
        """The stock MHA pool over packed rows (head_num 1 x head_dim ``row_bytes``, uint8); only the writer differs: it packs bf16 K/V into the
        int8 cell, then the stock store writes the bytes. Reads (``get_key_buffer``) hand out the packed uint8 buffer, readers dequantise."""

        kv_int8_g64 = True

        def __init__(self, *args, **kwargs):
            geo = current_geometry()
            if geo is None:
                raise RuntimeError(f"{MARK}: configure(kv_heads, head_dim) must run before the pool is built")
            super().__init__(*args, **kwargs)
            if int(self.head_num) != 1 or int(self.head_dim) != geo.row_bytes or self.dtype != torch.uint8:
                raise ValueError(
                    f"{MARK}: the packed pool needs head_num 1 x head_dim row_bytes {geo.row_bytes} (uint8), got head_num {self.head_num} x head_dim "
                    f"{self.head_dim} {self.dtype}")
            self.kv_int8_geometry = geo
            mark_built(True)

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None, layer_id_override=None, dcp_kv_mask=None):
            if dcp_kv_mask is not None:
                raise NotImplementedError(f"{MARK}: the DCP-masked KV write has no int8 form (Form B runs dcp 1); --kv-cache-dtype fp8_e4m3 for it")
            geo = self.kv_int8_geometry
            from flliper.srt.mem_cache.memory_pool import maybe_detect_oob, unwrap_write_loc

            loc, _, _ = unwrap_write_loc(loc_info)
            maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (MHA int8)")
            layer_id = layer.layer_id if layer_id_override is None else layer_id_override
            slot = self.local_slot(layer_id)
            # formhp-kvint8 review 8: the Triton quantiser stores STRAIGHT to the rows ``loc`` (no temporary [N, 1, 528] buffer, no second pass of the stock
            # store); the scale is IN the cell, so a static k_scale / v_scale (the hybrid pool passes 1.0) has nothing to divide
            quant_store(cache_k, cache_v, self.k_buffer[slot], self.v_buffer[slot], loc, geo.kv_heads, geo.head_dim, align_of(geo))

    _POOL_CLS = MHATokenToKVPoolInt8
    return _POOL_CLS


def __getattr__(name):
    if name == "MHATokenToKVPoolInt8":
        return _pool_class()
    raise AttributeError(name)


class PoolPlan(NamedTuple):
    dtype: object
    head_num: int
    head_dim: int
    pool_class: type
    geometry: Geometry


def pool_plan(kv_heads: int, head_dim: int, page_major: bool = False, align: int = 1, force: bool = False) -> Optional[PoolPlan]:
    """What the pool construction takes instead of (kv_cache_dtype, kv_heads, head_dim, MHATokenToKVPool) -- None = the fp8 cell as before.
    Called only for a QSA model under --formhp (the caller's condition). nemochonk-1220 (k36): ``force`` = the caller decided the int8 rows on
    its own switch (Mistral Large 5's sparse-MQA pool, ``sparse_mqa_kv_pool.kv_int8_on``: its --kv-cache-dtype stays auto), ``align`` = the row
    pad (272 B rows at 1 x 256 for the K/V stream)."""
    if not (force or wanted()):
        return None
    import torch

    if page_major:
        raise RuntimeError(f"{MARK}: the page-major KV layout has no int8 form; start with --kv-cache-dtype fp8_e4m3 or without --enable-page-major-kv-layout")
    try:
        from flliper.srt.runtime_context import get_parallel

        dcp = int(get_parallel().attn_dcp_size)
    except Exception:  # noqa: BLE001 -- no parallel context (unit doubles): dcp 1
        dcp = 1
    if dcp > 1:
        raise RuntimeError(f"{MARK}: decode context parallelism (attn_dcp_size {dcp}) has no int8 form -- the masked KV write is fp8-only; "
                           "start with --kv-cache-dtype fp8_e4m3 (Form B runs dcp 1)")
    geo = configure(kv_heads, head_dim, align)
    return PoolPlan(torch.uint8, 1, geo.row_bytes, _pool_class(), geo)


# ------------------------------------------------------------------------------------------------------------------ FEATURE-EFFECT (review 36 F2, v6 04.11.)
#: The goal for int8 KV (02.11., confirmed as the measure 02.11. "5 ja"): the ATTENTION OUTPUT deviates less from a bf16
#: reference than with the fp8 cell -- not speed. The VERDICT hangs on that (every probed layer: int8 <= 0.8 x fp8). The reconstruction of K and V
#: against bf16 (04.11.;
#: review kvint8-review-1104 §5 set the rule) is a reported COMPONENT: it can only turn the verdict into HARM
#: (int8 above 1.25 x fp8 in the RMS measure or in the worst 64-group), never decide OK.
#:
#: WHEN (review §4): once per boot, on the first REAL request -- the criterion: an extend whose ForwardBatch carries ``rids`` (only
#: ``ForwardBatch.init_new`` from the scheduler's requests sets them; the pfgraph eager/graph runs, the CUDA graph runners and every other synthetic
#: batch build theirs without), whose LAST sequence's rid does not start with ``WARMUP_RID_PREFIX`` (the server's boot warmup request carries it,
#: entrypoints/http_server.py) and whose chunk has >= ``EFFECT_MIN_ROWS`` rows. Never inside a CUDA graph capture.
#: COST in the forward: no host sync -- the statistics stay on the card, ONE asynchronous copy into a pinned buffer and CUDA events per layer; the line is
#: read in a LATER forward when the copy's event has completed (``event.query()``, non-blocking). The transients are cut into pieces (the reconstruction in
#: ``EFFECT_RECON_CHUNK`` rows, the reference attention one query row at a time) and booked while they exist (``formhp_vram_ledger.scope``).
EFFECT_QUERIES = 8
EFFECT_WINDOW = 1024
EFFECT_MAX_ROWS = 4096  # the last rows of the chunk the probe covers
EFFECT_MIN_ROWS = 64
EFFECT_RECON_CHUNK = 512  # rows per reconstruction step (fp32 temporaries of 512 x kv_heads x head_dim)
#: ratio = int8 / fp8: <= 0.8 OK, up to 1.25 NO_EFFECT, above it HARM (int8 worse than fp8), non-finite IMPL_GAP
EFFECT_OK_RATIO = 0.8
EFFECT_HARM_RATIO = 1.25
WARMUP_RID_PREFIX = "boot-warmup-"
F16_MIN_NORMAL = 6.103515625e-05  # 2^-14: a scale below it (and > 0) is a SUBNORMAL fp16 -- coarser relative precision of that group's scale
_EFFECT = {"done": False, "closed": False}
_LAYERS: dict = {}  # layer -> resolved record
_PENDING: list = []  # records whose device statistics are still on their way to the host
_PROBED: set = set()

# the statistics vector of one K or V tensor, per format (int8, fp8): see _recon_dev
_R_ABS, _R_SQ, _R_XABS, _R_XSQ, _R_GMAX, _R_NONFIN, _R_SUBN = range(7)
_RN = 7
# the attention part: sum (o8 - ref)^2, sum (of - ref)^2, sum ref^2
_A_N = 3
_STAT_N = 2 * 2 * _RN + _A_N  # K/V x int8/fp8 x 7 + attention 3


def effect_pending() -> bool:
    return not _EFFECT["done"]


def effect_verdict(rel_int8: float, rel_fp8: float) -> str:
    import math

    if not (math.isfinite(rel_int8) and math.isfinite(rel_fp8)) or rel_fp8 <= 0.0:
        return "IMPL_GAP"
    ratio = rel_int8 / rel_fp8
    return "OK" if ratio <= EFFECT_OK_RATIO else ("NO_EFFECT" if ratio <= EFFECT_HARM_RATIO else "HARM")


def probe_bytes(t: int, heads: int, dim: int, n_q: int, window: int) -> int:
    """An upper bound of what one layer's probe allocates at once on the card (booked for its duration): the chunk's K / V tail copies (2 B), the packed
    int8 rows, the e4m3 rows, one reconstruction step's fp32 temporaries (x, y, error, square, finite mask + group maxima) and one query row's reference
    gather (keys + values fp32), plus the row ids, the outputs and the statistics."""
    vals = int(t) * int(heads) * int(dim)
    g = geometry(heads, dim)
    c = min(int(t), EFFECT_RECON_CHUNK) * int(heads) * int(dim)
    return int(2 * vals * 2 + 2 * int(t) * g.row_bytes + 2 * vals + 5 * c * 4 + 2 * int(window) * int(heads) * int(dim) * 4
               + int(n_q) * int(window) * 4 + 4 * int(n_q) * 64 * int(dim) * 4 + 4096)


def _recon_dev(x, packed, f8):
    """Device statistics (no host read) of ``x`` ``[T, H, D]`` against its int8 cell (``packed``, read back by ``dequantize_rows``) and its e4m3 cell
    (``f8``): per format ``[sum|e|, sum e^2, sum|x|, sum x^2, max group rel, non-finite, subnormal scales]`` -- in steps of ``EFFECT_RECON_CHUNK`` rows."""
    import torch

    t, h, d = (int(s) for s in x.shape)
    g = geometry(h, d)
    out = torch.zeros(2 * _RN, dtype=torch.float32, device=x.device)
    for i in range(0, t, EFFECT_RECON_CHUNK):
        xs = x[i : i + EFFECT_RECON_CHUNK].float()
        n = int(xs.shape[0])
        for j, y in enumerate((dequantize_rows(packed[i : i + n], h, d), f8[i : i + n].float())):
            fin = torch.isfinite(y)
            e = torch.where(fin, (y - xs).abs(), torch.zeros_like(xs))
            gm = xs.abs().reshape(n, h, d // GROUP, GROUP).amax(dim=-1)
            ge = e.reshape(n, h, d // GROUP, GROUP).amax(dim=-1)
            live = gm > 0
            grel = torch.where(live, ge / torch.where(live, gm, torch.ones_like(gm)), torch.zeros_like(gm))
            o = j * _RN
            out[o + _R_ABS] += e.sum()
            out[o + _R_SQ] += (e * e).sum()
            out[o + _R_XABS] += xs.abs().sum()
            out[o + _R_XSQ] += (xs * xs).sum()
            out[o + _R_GMAX] = torch.maximum(out[o + _R_GMAX], grel.amax() if grel.numel() else out[o + _R_GMAX])
            out[o + _R_NONFIN] += (~fin).sum().float()
            del y, fin, e, gm, ge, live, grel
        sc = packed[i : i + n].reshape(n, g.row_bytes)[:, h * d :].contiguous().view(torch.float16).float()
        out[_R_SUBN] += ((sc > 0) & (sc < F16_MIN_NORMAL)).sum().float()
        del xs, sc
    return out


def _stats_from(vec) -> dict:
    """The host view of ``_recon_dev``'s vector for one tensor: per format mean (relative L1), rms (relative L2), max (worst group), non-finite, subnormal."""
    import math

    res = {}
    for j, name in enumerate(("int8", "fp8")):
        o = j * _RN
        res[name] = {
            "mean": vec[o + _R_ABS] / max(vec[o + _R_XABS], 1e-30),
            "rms": math.sqrt(vec[o + _R_SQ] / max(vec[o + _R_XSQ], 1e-30)),
            "max": vec[o + _R_GMAX],
            "nonfinite": int(vec[o + _R_NONFIN]),
            "subnormal": int(vec[o + _R_SUBN]) if j == 0 else 0,
        }
    return res


def recon_stats(x) -> dict:
    """``x`` ``[T, H, D]`` through BOTH stores -- the int8 cell (the production writer ``pack_rows``, read back by ``dequantize_rows``) and the fp8 cell
    (``.to(float8_e4m3fn)``, what the fp8 pool stores with the hybrid pool's unit scale) -- against ``x`` itself. Per format ``mean`` (sum|e| / sum|x|),
    ``rms`` (sqrt(sum e^2 / sum x^2)), ``max`` (the worst 64-group: max|e| / max|x| in the group; physics int8 <= 1/254 + the fp16 scale rounding, e4m3
    <= 2^-4), ``nonfinite`` and (int8) ``subnormal`` = groups whose fp16 scale is subnormal (amax < 127 x 2^-14 ~ 7.8e-3: a coarser scale, named, not
    clamped -- a floor would change the bits against Basalt). Reads the result to the host (tests / CPU); the forward uses the lagged device path."""
    import torch

    h, d = int(x.shape[1]), int(x.shape[2])
    vec = _recon_dev(x, pack_rows(x.contiguous(), h, d), x.to(torch.float8_e4m3fn)).tolist()
    return _stats_from(vec)


def _attn_dev(qq, kk, vv, rows, scaling: float, out8, outf, stats, off: int) -> None:
    """Device sums of the attention deviation: ``out8`` / ``outf`` (the real rows kernels over int8 / e4m3) against a float32 reference over the bf16
    rows, ONE query row at a time (its gather is ``window x H x D x 4`` B per K and V)."""
    import torch

    nq, hq, dim = (int(s) for s in qq.shape)
    heads = int(kk.shape[1])
    group = hq // heads
    for i in range(nq):
        r = rows[i]
        mask = r >= 0
        idx = r.clamp(min=0).long()
        keys, vals = kk[idx].float(), vv[idx].float()  # [w, H, D]
        s = torch.einsum("hgd,whd->hgw", qq[i].float().reshape(heads, group, dim), keys) * float(scaling)
        s = s.masked_fill(~mask[None, None, :], float("-inf"))
        ref = torch.einsum("hgw,whd->hgd", torch.softmax(s, dim=-1), vals).reshape(hq, dim)
        stats[off + 0] += (out8[i].float() - ref).pow(2).sum()
        stats[off + 1] += (outf[i].float() - ref).pow(2).sum()
        stats[off + 2] += ref.pow(2).sum()
        del keys, vals, s, ref


def _window_rows(t: int, nq: int, w: int, device):
    import torch

    pos = torch.arange(t - nq, t, device=device, dtype=torch.int64)
    base = pos[:, None] - (w - 1) + torch.arange(w, device=device, dtype=torch.int64)[None, :]
    return torch.where(base >= 0, base, torch.full_like(base, -1)).to(torch.int32).contiguous()  # the last w keys of each row, causal


def effect_probe(q, k, v, scaling: float, n_queries: int = EFFECT_QUERIES, window: int = EFFECT_WINDOW):
    """``q`` ``[T, Hq, D]``, ``k`` / ``v`` ``[T, H, D]``: the attention part on the host (tests / CPU). Returns ``{rel_int8, rel_fp8, ratio, rows, n_q,
    window}`` -- the relative RMS deviation of each rows kernel's output from the float32 reference over the bf16 rows."""
    import torch

    from flliper.srt.layers.attention.qsa.sparse_attn import sparse_attn_rows_triton

    t = int(min(k.shape[0], EFFECT_MAX_ROWS))
    kk, vv, qt = k[-t:].contiguous(), v[-t:].contiguous(), q[-t:]
    heads, dim = int(kk.shape[1]), int(kk.shape[2])
    nq, w = int(min(n_queries, t)), int(min(window, t))
    rows = _window_rows(t, nq, w, kk.device)
    qq = qt[-nq:].contiguous()
    out8, _ = sparse_attn_rows_triton(qq, pack_rows(kk, heads, dim), pack_rows(vv, heads, dim), rows, scaling, kv_int8=geometry(heads, dim))
    outf, _ = sparse_attn_rows_triton(qq, kk.to(torch.float8_e4m3fn), vv.to(torch.float8_e4m3fn), rows, scaling)
    st = torch.zeros(_A_N, dtype=torch.float32, device=kk.device)
    _attn_dev(qq, kk, vv, rows, scaling, out8, outf, st, 0)
    a = st.tolist()
    ri, rf = (a[0] / max(a[2], 1e-30)) ** 0.5, (a[1] / max(a[2], 1e-30)) ** 0.5
    return {"rel_int8": ri, "rel_fp8": rf, "ratio": (ri / rf) if rf > 0 else float("inf"), "rows": t, "n_q": nq, "window": w}


def effect_line(res: dict, layer: int = -1, heads: int = 2, head_dim: int = 256) -> str:
    """The attention part of the FEATURE-EFFECT line (feature-wirkungsnachweis-1102.md rule 2)."""
    verdict = effect_verdict(res["rel_int8"], res["rel_fp8"])
    extra = extra_cell_bytes_per_layer(heads, head_dim)
    return (
        f"FEATURE-EFFECT name=kv_int8 active=1 metric=rel_rms_int8={res['rel_int8']:.5f},rel_rms_fp8={res['rel_fp8']:.5f},ratio={res['ratio']:.3f} "
        f"target=int8<fp8(ratio<={EFFECT_OK_RATIO} in every layer; reviewer CPU estimate 0.0055 vs 0.0266) physics=int8 g64 step amax/127 per 64 values vs "
        f"e4m3 3 mantissa bits (relative step 2^-4) cost=+{extra} B/token/layer (+{100.0 * extra / (2 * heads * head_dim):.1f}% KV bytes vs fp8), bf16 xqa "
        f"pack scratch (booked in the plan) verdict={verdict} layer={layer} rows={res['rows']} n_q={res['n_q']} window={res['window']} "
        f"kv_cache_dtype={args_kv_dtype()}")


def _probe_layer_dev(q, k, v, scaling: float, layer: int) -> dict:
    """ONE layer's measurement, enqueued on the current stream without a host read: the int8 writer and the fp8 cast (timed by events), the reconstruction
    of K and V, both rows kernels (timed), the reference attention -- into ONE statistics vector, copied asynchronously to a pinned buffer behind an event.
    On a CPU tensor the same work runs and the record is resolved at once."""
    import torch

    from flliper.srt.layers.attention.qsa.sparse_attn import sparse_attn_rows_triton

    cuda = bool(k.is_cuda)
    t = int(min(k.shape[0], EFFECT_MAX_ROWS))
    heads, dim = int(k.shape[1]), int(k.shape[2])
    nq, w = int(min(EFFECT_QUERIES, t)), int(min(EFFECT_WINDOW, t))
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(8)] if cuda else None

    def mark(i):
        if ev is not None:
            ev[i].record()

    kk, vv = k[-t:].contiguous(), v[-t:].contiguous()
    qq = q[-t:][-nq:].contiguous()
    rows = _window_rows(t, nq, w, kk.device)
    mark(0)
    p8k, p8v = pack_rows(kk, heads, dim), pack_rows(vv, heads, dim)
    mark(1)
    mark(2)
    f8k, f8v = kk.to(torch.float8_e4m3fn), vv.to(torch.float8_e4m3fn)
    mark(3)
    stats = torch.zeros(_STAT_N, dtype=torch.float32, device=kk.device)
    stats[0 : 2 * _RN] = _recon_dev(kk, p8k, f8k)
    stats[2 * _RN : 4 * _RN] = _recon_dev(vv, p8v, f8v)
    mark(4)
    out8, _ = sparse_attn_rows_triton(qq, p8k, p8v, rows, scaling, kv_int8=geometry(heads, dim))
    mark(5)
    mark(6)
    outf, _ = sparse_attn_rows_triton(qq, f8k, f8v, rows, scaling)
    mark(7)
    _attn_dev(qq, kk, vv, rows, scaling, out8, outf, stats, 4 * _RN)
    rec = {"layer": int(layer), "rows": t, "heads": heads, "head_dim": dim, "n_q": nq, "window": w, "ev": ev}
    if cuda:
        host = _gated_pin(torch.empty, _STAT_N, dtype=torch.float32, what="formhp_kvint8._probe_layer_dev")
        host.copy_(stats, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        rec.update(host=host, done=done)
    else:
        rec.update(host=stats, done=None)
    return rec


def _resolve(rec) -> Optional[dict]:
    """The finished record of a pending one, or None while its copy is still on the way (``event.query()``: never a wait)."""
    done = rec.get("done")
    if done is not None and not done.query():
        return None
    vec = rec["host"].tolist()
    ev = rec.get("ev")
    ms = (ev[0].elapsed_time(ev[1]), ev[2].elapsed_time(ev[3]), ev[4].elapsed_time(ev[5]), ev[6].elapsed_time(ev[7])) if ev else (0.0,) * 4
    a = vec[4 * _RN :]
    ri, rf = (a[0] / max(a[2], 1e-30)) ** 0.5, (a[1] / max(a[2], 1e-30)) ** 0.5
    att = {"rel_int8": ri, "rel_fp8": rf, "ratio": (ri / rf) if rf > 0 else float("inf"), "rows": rec["rows"], "n_q": rec["n_q"], "window": rec["window"]}
    return {"layer": rec["layer"], "k": _stats_from(vec[0:_RN] + vec[_RN : 2 * _RN]), "v": _stats_from(vec[2 * _RN : 3 * _RN] + vec[3 * _RN : 4 * _RN]),
            "att": att, "ms_write_int8": ms[0], "ms_write_fp8": ms[1], "ms_read_int8": ms[2], "ms_read_fp8": ms[3], "rows": rec["rows"],
            "heads": rec["heads"], "head_dim": rec["head_dim"]}


def layer_probe(q, k, v, scaling: float, layer: int = -1) -> dict:
    """``_probe_layer_dev`` + ``_resolve`` in one call (host read: tests / CPU)."""
    rec = _probe_layer_dev(q, k, v, scaling, layer)
    if rec.get("done") is not None:
        rec["done"].synchronize()
    return _resolve(rec)


def layer_line(rec: dict) -> str:
    """The per-layer detail line under the FEATURE-EFFECT kv_int8 line (one per QSA layer of this rank, once per boot)."""
    k, v, a = rec["k"], rec["v"], rec["att"]

    def half(name, s):
        return (f"{name}_mean_rel int8={s['int8']['mean']:.5f} fp8={s['fp8']['mean']:.5f} {name}_rms_rel int8={s['int8']['rms']:.5f} fp8={s['fp8']['rms']:.5f} "
                f"{name}_max_rel int8={s['int8']['max']:.5f} fp8={s['fp8']['max']:.5f}")

    return (
        f"{MARK} EFFECT-LAYER layer={rec['layer']} rows={rec['rows']} attn_rel_rms int8={a['rel_int8']:.5f} fp8={a['rel_fp8']:.5f} ratio={a['ratio']:.3f} "
        f"{half('k', k)} {half('v', v)} nonfinite int8={k['int8']['nonfinite'] + v['int8']['nonfinite']} fp8={k['fp8']['nonfinite'] + v['fp8']['nonfinite']} "
        f"subnormal_scale_groups={k['int8']['subnormal'] + v['int8']['subnormal']} "
        f"ms write int8={rec['ms_write_int8']:.3f} fp8={rec['ms_write_fp8']:.3f} read int8={rec['ms_read_int8']:.3f} fp8={rec['ms_read_fp8']:.3f}")


def recon_flag(recs) -> str:
    """The reconstruction COMPONENT over every probed layer (review §5): IMPL_GAP for a non-finite int8 value or no layer; HARM when int8 is above
    ``EFFECT_HARM_RATIO`` x fp8 in the RMS measure or in the worst group, for K or V, in any layer; else ok. The relative L1 mean is reported, never judged
    (it weighs the small values beside an outlier channel, the dot product weighs the large ones)."""
    import math

    if not recs:
        return "IMPL_GAP"
    for r in recs:
        for half in ("k", "v"):
            i8, f8 = r[half]["int8"], r[half]["fp8"]
            if i8["nonfinite"] or not (math.isfinite(i8["rms"]) and math.isfinite(i8["max"])):
                return "IMPL_GAP"
            for key in ("rms", "max"):
                if f8[key] > 0.0 and math.isfinite(f8[key]) and i8[key] > EFFECT_HARM_RATIO * f8[key]:
                    return "HARM"
    return "ok"


#: compatibility name (v5): the reconstruction part of the verdict
recon_verdict = recon_flag


def attn_verdict(recs) -> str:
    """THE verdict: IMPL_GAP without a layer or with a non-finite deviation, HARM when any layer's attention ratio is above
    ``EFFECT_HARM_RATIO``, OK when EVERY layer's is at most ``EFFECT_OK_RATIO``, NO_EFFECT otherwise."""
    if not recs:
        return "IMPL_GAP"
    vs = [effect_verdict(r["att"]["rel_int8"], r["att"]["rel_fp8"]) for r in recs]
    for bad in ("IMPL_GAP", "HARM", "NO_EFFECT"):
        if bad in vs:
            return bad
    return "OK"


def summary_line(recs) -> str:
    """The ONE FEATURE-EFFECT kv_int8 line of the boot: ``effect_line`` of the layer with the worst attention ratio, the verdict = the attention verdict over
    every layer (turned into HARM / IMPL_GAP by the reconstruction component), the reconstruction against bf16 (mean over layers of the relative L1 and RMS
    errors, max over layers of the worst group, K and V, int8 vs fp8 in the same run), the subnormal scale groups, the price."""
    worst = max(recs, key=lambda r: r["att"]["ratio"] if r["att"]["ratio"] == r["att"]["ratio"] else float("inf"))
    base = effect_line(worst["att"], worst["layer"], worst["heads"], worst["head_dim"])
    att_v, rec_f = attn_verdict(recs), recon_flag(recs)
    verdict = rec_f if rec_f in ("HARM", "IMPL_GAP") and att_v != "IMPL_GAP" else att_v
    base = base.replace(f"verdict={effect_verdict(worst['att']['rel_int8'], worst['att']['rel_fp8'])} ", f"verdict={verdict} ", 1)
    n = len(recs)

    def agg(h, fmt, key):
        vals = [r[h][fmt][key] for r in recs]
        return max(vals) if key == "max" else sum(vals) / n

    recon = " ".join(
        f"recon_{h}_{key}_rel=int8:{agg(h, 'int8', key):.5f},fp8:{agg(h, 'fp8', key):.5f}" for h in ("k", "v") for key in ("mean", "rms", "max"))
    subn = sum(r["k"]["int8"]["subnormal"] + r["v"]["int8"]["subnormal"] for r in recs)
    ms = {key: sum(r[key] for r in recs) for key in ("ms_write_int8", "ms_write_fp8", "ms_read_int8", "ms_read_fp8")}
    return (f"{base} attn_verdict={att_v} recon={rec_f} {recon} subnormal_scale_groups={subn} layers={n} "
            f"price_ms write int8={ms['ms_write_int8']:.3f} fp8={ms['ms_write_fp8']:.3f} read int8={ms['ms_read_int8']:.3f} fp8={ms['ms_read_fp8']:.3f} "
            f"(sum over the probed layers, one chunk, CUDA events read after the fact; per pass the writer runs once per layer and token, the reader once "
            f"per layer and query row)")


def poll_effect() -> None:
    """Resolve the pending layer records whose copy has landed (no wait) and log their EFFECT-LAYER lines; once probing is closed and nothing is pending,
    the FEATURE-EFFECT line. Called by the hook on every extend while the probe is not done."""
    for rec in list(_PENDING):
        res = _resolve(rec)
        if res is None:
            continue
        _PENDING.remove(rec)
        _LAYERS[res["layer"]] = res
        logger.info(layer_line(res))
    if _EFFECT["closed"] and not _PENDING and not _EFFECT["done"]:
        _finish_effect()


def maybe_log_effect(q, k, v, scaling: float, layer: int = -1, expected_layers: int = 1, eligible: bool = True) -> bool:
    """Once per process and QSA layer, never inside a CUDA graph capture, never raising: an instrument never takes the server down. A call on an ELIGIBLE
    extend (the first real request: see the criterion above) of a layer not yet probed enqueues that layer's probe (``_probe_layer_dev``, booked); every
    call first resolves what has landed (``poll_effect``). Probing closes when ``expected_layers`` distinct layers are in, or a layer comes round a second
    time; the FEATURE-EFFECT line follows once their copies have landed. Returns True when this call probed a layer (or failed once)."""
    if _EFFECT["done"]:
        return False
    try:
        import torch

        if q is not None and q.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
    except Exception:  # noqa: BLE001
        return False
    probed = False
    try:
        poll_effect()
        if _EFFECT["done"] or _EFFECT["closed"] or not eligible or k is None or int(k.shape[0]) < EFFECT_MIN_ROWS:
            return False
        if int(layer) in _PROBED:
            _EFFECT["closed"] = True
        else:
            from flliper.srt import formhp_vram_ledger as _fvl

            t = int(min(k.shape[0], EFFECT_MAX_ROWS))
            mib = probe_bytes(t, int(k.shape[1]), int(k.shape[2]), int(min(EFFECT_QUERIES, t)), int(min(EFFECT_WINDOW, t))) / float(1 << 20)
            with _fvl.scope("kv_int8 effect probe", mib):
                _PENDING.append(_probe_layer_dev(q, k, v, scaling, layer))
            _PROBED.add(int(layer))
            probed = True
            if len(_PROBED) >= max(1, int(expected_layers)):
                _EFFECT["closed"] = True
        poll_effect()
    except Exception as exc:  # noqa: BLE001
        _EFFECT["done"] = True
        _PENDING.clear()
        _LAYERS.clear()
        logger.warning("%s FEATURE-EFFECT kv_int8 probe failed (%s: %s)", MARK, type(exc).__name__, exc)
        return True
    return probed


def _finish_effect() -> None:
    _EFFECT["done"] = True
    recs = [_LAYERS[k] for k in sorted(_LAYERS)]
    _LAYERS.clear()
    if not recs:
        return
    line = summary_line(recs)
    (logger.error if "verdict=HARM" in line or "verdict=IMPL_GAP" in line else logger.info)(line)
