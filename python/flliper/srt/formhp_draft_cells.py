# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DRAFT-CELLS (v100-1224): the DFlash draft's K/V cells are int8 codes with an FP16 scale per 64 values, the cell the target has.

WHY IT WAS NOT, UNTIL THEN. The draft reads its context -- the last 2048 positions -- out of a pool of its own. That pool takes the server's ``--kv-cache-dtype``, and when the target's cells became int8 with a scale
per 64 values (``int8_g64``, 05.11.2026), every other reader of the switch kept what it had been: raw FP8 e4m3 with scale 1. Nobody chose that for the draft. Three bits of mantissa are 2.7 % (rms) on every
key and value, and this draft is sensitive: its own weights, 80 blocks of eight positions, against the same draft in FP32 (devtools/formhp_draft_quant_kld with these cells, features rebuilt from the
target's embeddings, 24.12.2026):

  cells                      KLD      the same token at a place   the same from the first on (of 7)
  FP8 e4m3, scale 1       0.0562                        62.0 %                                 3.33
  BF16                    0.0046                        78.2 %                                 5.00
  int8, scale per 64      0.0068                        78.0 %                                 5.00

What that is worth in accepted tokens only the server can say. The target verifies with its own cells either way: an answer stays what it was.

THE FORMAT is formhp_kvint8's packed row (Basalt's ``kv_q8``, MIT): a position's K, and its V, of one layer is ``[codes: K/V heads x head_dim | FP16 scales]`` -- 1056 B each on the Qwen's 8 x 128. Codes and
scales are one row of the pool, so whoever copies, moves or parks rows takes the scales along; it writes with the target's own recipe. The reader is a kernel of its own (jit_kernel/draft_window.py).

``FLLIPER_FORMHP_DRAFT_CELLS``: "" = int8 where the reader can serve the draft and the card holds the self-test, else the cells of before, named | ``int8_g64`` = int8, a draft the reader or the card
cannot serve ends the start | ``fp8_e4m3`` = as it was: raw FP8, FlashInfer, the block's rows written into the pool. Read where the pool is made (ModelRunner), by its budget and by the memory plan
(pool_configurator), so what is made is what was booked.
Only a DFlash draft on Form B's solo host; the MTP heads of the other models have cells of their own.
"""
from __future__ import annotations

import logging
import os
from typing import Any, NamedTuple, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-DRAFT-CELLS"
ENV = "FLLIPER_FORMHP_DRAFT_CELLS"
INT8, FP8 = "int8_g64", "fp8_e4m3"


class Shape(NamedTuple):
    """The draft's attention: query heads, K/V heads, their widths; the context cells a row looks at (None = all), the rows it drafts at a time."""
    heads: int
    kv_heads: int
    head_dim: int
    v_head_dim: int
    window: Optional[int]
    rows: int


def wanted() -> str:
    """"" = int8 where it can be read. A word that is no format raises: a typo must not measure the cells of before."""
    try:
        from flliper.srt.environ import envs

        v = str(envs.FLLIPER_FORMHP_DRAFT_CELLS.get() or "")
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(ENV, "")
    v = v.strip().lower()
    v = {"int8": INT8, "fp8": FP8}.get(v, v)
    if v not in ("", INT8, FP8):
        raise ValueError(f"{MARK}: {ENV}={v!r} is not one of {INT8}, {FP8} (or empty: {INT8} where the draft's attention can read it)")
    return v


#: the format this launch's draft gets, once a runner asked (:func:`cells_of`): the same on every rank, the plan asks first
_PLANNED: dict = {"cells": None}


def planned() -> Optional[str]:
    """What :func:`cells_of` last answered for a runner with a DFlash draft on Form B's solo host; None = nobody asked, or there is none."""
    return _PLANNED["cells"]


def _serves(runner: Any) -> bool:
    from flliper.srt.environ import envs

    spec = getattr(runner, "spec_algorithm", None)
    return bool(envs.FLLIPER_FORMHP.get()) and spec is not None and bool(spec.is_dflash_family()) and getattr(runner.server_args, "speculative_draft_placement", None) == "solo"


def shape_of(runner: Any) -> Optional[Shape]:
    """The draft's shape as ITS runner has it, or as the target's stashed it on every rank (the plan is made there, before the draft exists); None = not known."""
    sa = runner.server_args
    window, rows = getattr(sa, "speculative_draft_window_size", None), int(getattr(sa, "speculative_num_draft_tokens", None) or 0)
    if getattr(runner, "is_draft_worker", False):
        mc = runner.model_config
        kv, hd = int(mc.get_total_num_kv_heads()), int(mc.head_dim)
        return Shape(int(mc.num_attention_heads), kv, hd, int(getattr(mc, "v_head_dim", None) or hd), window, rows)
    geo, heads = getattr(runner, "dflash_family_draft_kv_geometry", None), getattr(runner, "dflash_family_draft_heads", None)
    return Shape(int(heads), *(int(x) for x in geo), window, rows) if geo and heads else None


def unfit(runner: Any) -> Optional[str]:
    """Why int8 cells could not be read for this draft -- by its shape and the launch, the same on every rank (None = they can)."""
    s = shape_of(runner)
    if s is None:
        return "the draft's heads are not known"
    if s.v_head_dim != s.head_dim:
        return f"values of {s.v_head_dim} beside keys of {s.head_dim}"
    if getattr(runner.server_args, "enable_page_major_kv_layout", False):
        return "a page-major K/V pool"
    from flliper.jit_kernel.draft_window import unfit_shape

    return unfit_shape(s.heads, s.kv_heads, s.head_dim, s.window, s.rows)


def cells_of(runner: Any, base: str) -> str:
    """The format of the draft's cells; ``base``: the server's own (its switch, ``int8_g64`` already read as FP8)."""
    if not _serves(runner):
        return base
    w = wanted()
    why = None if w == FP8 else unfit(runner)
    if w == INT8 and why is not None:
        raise ValueError(f"{MARK}: {ENV}={INT8}, but the draft's attention cannot read these cells: {why}")
    _PLANNED["cells"] = FP8 if w == FP8 else INT8 if why is None else base
    return _PLANNED["cells"]


def spec_of_draft(runner: Any, base: str) -> str:
    """For the DRAFT's runner (ModelRunner.configure_kv_cache_dtype): notes the format of its cells on it (``draft_kv_cells``) and hands back the spec string its other readers go by. Int8 rows with their
    scales are a pool of bytes; what else asks the runner for a K/V dtype keeps FP8's, as beside the target's int8 pool."""
    if not getattr(runner, "is_draft_worker", False):
        return base
    c = runner.draft_kv_cells = cells_of(runner, base)
    if _serves(runner):
        why = unfit(runner) if c != INT8 and not wanted() else None
        logger.info("%s rank %s: the draft's K/V cells are %s (server: %s%s)", MARK, getattr(runner, "tp_rank", 0), c, base, f"; not {INT8}: {why}" if why else "")
    return FP8 if c == INT8 else c


def cell_bytes(runner: Any, kv_heads: int, head_dim: int, v_head_dim: int, base_dtype: Any = None) -> int:
    """Bytes of one position's K and V in ONE layer of the draft, as the TARGET's runner prices them; 0 = not known. ``base_dtype``: the torch dtype of the runner's own cells where it is set already; the
    plan runs before."""
    from flliper.srt.formhp_kvint8 import base_kv_dtype, geometry

    base = base_kv_dtype(str(getattr(runner.server_args, "kv_cache_dtype", "auto") or "auto").lower())
    c = cells_of(runner, base)
    if c == INT8:
        return int(geometry(kv_heads, head_dim).cell_bytes)
    if c == base and base_dtype is not None:
        import torch

        a_value = int(torch._utils._element_size(base_dtype))
    else:
        a_value = 1 if c.startswith("fp8") else 2 if c in ("auto", "bfloat16", "bf16", "float16", "fp16") else 0
    return int(kv_heads) * (int(head_dim) + int(v_head_dim)) * a_value


def refusal(why: str) -> str:
    return f"{MARK}: the draft's int8 cells cannot be read: {why} ({ENV}={FP8} starts with the cells and the attention of before)"


def settle(runner: Any, device: Any) -> None:
    """Before the draft's pool is made: does THIS card write and read int8 cells right (draft_window_attn's self-test)? If it does not and nobody insisted on them, the draft starts with the cells of
    before -- raw FP8 under FlashInfer's attention --, and the line says so: a start without a model helps nobody."""
    if not getattr(runner, "is_draft_worker", False) or getattr(runner, "draft_kv_cells", None) != INT8:
        return
    from flliper.srt.layers.attention.draft_window_attn import checked

    got = checked(runner, device)
    if not isinstance(got, str):
        got.pool = None                                                                               # the pool comes next (draft_window_attn.of)
        runner.__dict__["_draft_window"] = got
        return
    if wanted() == INT8:
        raise RuntimeError(refusal(got))
    runner.draft_kv_cells = _PLANNED["cells"] = FP8
    logger.error("%s FALLBACK: the draft starts with raw %s cells and FlashInfer's attention, as before: %s. Its answers are right either way, it proposes less that is taken. The plan booked the int8 "
                 "way: FlashInfer's index list, the mask for holes and its work buffers, about 400 MiB, come out of what the card has free", MARK, FP8, got)


_POOL = None


def pool_class():
    """The stock pool over packed int8 rows (one "head" of ``row_bytes`` bytes), written with the target's recipe. Every way that copies, moves, zeroes or parks rows sees bytes."""
    global _POOL
    if _POOL is not None:
        return _POOL
    import torch

    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.mem_cache import memory_pool as mp

    class DraftKVPoolInt8(ki.MHATokenToKVPoolInt8):
        def __init__(self, size, *, kv_heads: int, head_dim: int, **kw):
            geo = ki.geometry(kv_heads, head_dim)
            mp.MHATokenToKVPool.__init__(self, size, dtype=torch.uint8, head_num=1, head_dim=geo.row_bytes, **kw)      # not the target's __init__: it speaks for the target's pool (the L3 tag of its pages)
            self.kv_int8_geometry = geo

        def set_kv_buffer_prefix_valid(self, layer, loc_2d, commit_lens, cache_k, cache_v, k_scale=None, v_scale=None, layer_id_override=None):
            """The first ``commit_lens`` rows of every session (a round's accepted ones), one layer."""
            layer_id = layer.layer_id if layer_id_override is None else layer_id_override
            self._store_committed((self.local_slot(layer_id),), loc_2d, commit_lens, cache_k[None], cache_v[None])

        def set_kv_buffer_prefix_valid_layers(self, layers, loc_2d, commit_lens, cache_k_all, cache_v_all) -> bool:
            """The same for every layer, one launch (``FLLIPER_FORMHP_XKV_LAYERS=0`` = layer by layer, as with the stock pool)."""
            if not mp.xkv_layers_on():
                return False
            self._store_committed(tuple(self.local_slot(a.layer_id) for a in layers), loc_2d, commit_lens, cache_k_all, cache_v_all)
            return True

        def _store_committed(self, slots, loc_2d, commit_lens, k, v) -> None:
            k_bufs, v_bufs = [self.k_buffer[i] for i in slots], [self.v_buffer[i] for i in slots]
            key = (slots, tuple(int(b.data_ptr()) for b in k_bufs + v_bufs))
            cached = self.__dict__.get("_committed_offsets", {}).get(slots)
            if cached is None or cached[0] != key:
                if not mp.layer_buffers_uniform(k_bufs, v_bufs):
                    raise RuntimeError(f"{MARK}: the draft's layers have buffers of different shape")
                cached = self.__dict__.setdefault("_committed_offsets", {})[slots] = (key, mp.layer_buffer_offsets(k_bufs, v_bufs, k_bufs[0].device))
            geo, dev = self.kv_int8_geometry, k_bufs[0].device
            ki.quant_store_committed(k, v, k_bufs, v_bufs, loc_2d.to(dev, torch.int64, non_blocking=True), commit_lens.to(dev, torch.int32, non_blocking=True), geo.kv_heads, geo.head_dim,
                                     bound=mp.kv_store_bound(self.size + self.page_size, k_bufs[0], geo.row_bytes), offsets=cached[1], check=mp.kv_bound_check_enabled())

    _POOL = DraftKVPoolInt8
    return _POOL


def make_pool(runner: Any, size: int, **kw):
    """The draft's own pool of int8 rows, or None where its cells are the server's and the stock pool is made (the arguments are the stock pool's, its shape aside)."""
    if not getattr(runner, "is_draft_worker", False) or getattr(runner, "draft_kv_cells", None) != INT8:
        return None
    s = shape_of(runner)
    pool = pool_class()(size, kv_heads=s.kv_heads, head_dim=s.head_dim, **kw)
    held = sum(t.numel() * t.element_size() for t in list(pool.k_buffer) + list(pool.v_buffer))
    logger.info("%s ON: %d positions x %d layers of int8 codes with an FP16 scale per 64, %d B a position and layer: %.1f MiB (%s=%s = as before)", MARK, pool.k_buffer[0].shape[0], len(pool.k_buffer),
                pool.kv_int8_geometry.cell_bytes, held / 2 ** 20, ENV, FP8)
    return pool


def tag(pool: Any) -> str:
    """What a stored page of the draft's pool says of its cells: "" for the server's own (old keys stay), the format for int8 rows. A page of raw FP8 is never read as int8, nor the other way round."""
    return INT8 if isinstance(getattr(pool, "kv_int8_geometry", None), tuple) else ""
