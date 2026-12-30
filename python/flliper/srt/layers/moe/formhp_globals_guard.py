# SPDX-License-Identifier: Apache-2.0
"""formhp_globals_guard -- NULL-GLOBALS guard of the expert swap (formhp-gs0-1110).

STANDALONE (torch + numpy only, no flliper import): the V100 peer loads its modules by file path, so the one rule below can be
imported there as well (``formhp_arena_1cat`` after its move into the shared landing way).

Why. Boot 7xc4d (10.11.): the V100 peers named ``payload processed globals [0, 0]`` for layer 47 (r3 7x, r4 9x of ~22 900 lands),
and the live audit found a 3080 home -- layer 47 expert 490, peer1 slot 124 -- with ``scales=(0.0, 0.0, 0.0)`` against the store
(``it computes with these bytes now``). Every scale gate of the cascade (``landed_scale_gate``, ``tensor_rows_scale_gate``,
``mailbox_rows_scale_gate``, ``_flip_cpu_scales``) asked ``isfinite`` only: a ZERO global scale is finite, so a slot that no write
filled (a lazy reserve row / a spare slot) passed every gate and routed tokens to zero weights. An NVFP4 global scale is
``amax / (448 * 6)`` of a real expert -- strictly positive; the checkpoint's 24 576 pairs are all > 0 (the V100 table counts
``0 pair(s) unusable``). So: a global scale word is BAD when it is not finite or ``== 0``.

What this module is: the rule (:func:`bad_words`), the word decoding of a payload row (:func:`payload_bad_rows`) and of a field dict
(:func:`fields_bad`), and the switch. The raising, the quarantine and the drop stay with the callers (``formhp_swap_cascade``:
``ZeroGlobalsError`` is a ``ScaleNonfiniteError`` -- the cascade's existing drop path takes it).

Switch: ``FLLIPER_FORMHP_ZERO_GLOBALS_GUARD`` (default ON, rule 14.10.).
"""
from __future__ import annotations

import os
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

ENV = "FLLIPER_FORMHP_ZERO_GLOBALS_GUARD"
#: the two processed global-scale fields of a Marlin payload (an expert format without them -- INT4 g128 -- has nothing to guard)
GLOBAL_FIELDS = ("gs13", "gs2")


def guard_on() -> bool:
    """Default ON; ``0`` / ``false`` / ``off`` / ``no`` switches it off (tests of the old behaviour only)."""
    raw = str(os.environ.get(ENV, "") or "").strip().lower()
    return True if not raw else raw not in ("0", "false", "off", "no")


def words_f32(raw: np.ndarray, dtype: torch.dtype) -> np.ndarray:
    """``raw`` uint8 ``[..., nbytes]`` (host) of ``dtype`` words -> float32 ``[..., nbytes // size]``."""
    a = np.ascontiguousarray(raw)
    if dtype == torch.bfloat16:
        return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dtype == torch.float16:
        return a.view(np.float16).astype(np.float32)
    if dtype == torch.float32:
        return a.view(np.float32)
    raise ValueError(f"globals guard: no decoding for {dtype}")


def bad_words(v: np.ndarray, zero: Optional[bool] = None) -> np.ndarray:
    """THE rule: a global scale word is bad when it is not finite or exactly zero (bool array of ``v``'s shape). ``zero=False`` (or the
    switch off, ``zero=None`` asks :func:`guard_on`) = the old finite-only rule."""
    v = np.asarray(v, dtype=np.float32)
    bad = ~np.isfinite(v)
    if guard_on() if zero is None else zero:
        bad = bad | (v == 0.0)
    return bad


def any_zero(v: np.ndarray) -> bool:
    """Is a FINITE zero among the words (the error class: ``ZeroGlobalsError`` instead of the NaN family's plain error)?"""
    return bool((np.asarray(v, dtype=np.float32) == 0.0).any())


def payload_bad_rows(rows_host: np.ndarray, offsets: Mapping[str, Tuple[int, int]], dtypes: Mapping[str, torch.dtype],
                     base: int = 0) -> List[Tuple[int, str, float]]:
    """``rows_host`` uint8 ``[n, stride]`` (host memory; the payload at column ``base``) -> ``(row, field, value)`` of every
    global-scale word that is bad (:func:`bad_words`), ``gs13`` / ``gs2`` per row. A layout without those fields -> ``[]``."""
    out: List[Tuple[int, str, float]] = []
    for f in GLOBAL_FIELDS:
        off = offsets.get(f)
        dt = dtypes.get(f)
        if off is None or dt is None:
            continue
        o, nb = int(off[0]), int(off[1])
        v = words_f32(rows_host[:, base + o:base + o + nb], dt).reshape(int(rows_host.shape[0]), -1)
        bad = bad_words(v).any(axis=1)
        for i in np.flatnonzero(bad).tolist():
            w = v[i][bad_words(v[i])]
            out.append((int(i), f, float(w[0])))
    return out


def fields_bad(fields: Mapping[str, torch.Tensor]) -> List[Tuple[str, float]]:
    """The payload FIELDS of ONE expert (``fields['gs13']`` / ``['gs2']`` as the ingest holds them, any device) -> the bad global words
    ``(field, value)``. Missing fields are not bad (a format without a global scale)."""
    out: List[Tuple[str, float]] = []
    for f in GLOBAL_FIELDS:
        t = fields.get(f)
        if not isinstance(t, torch.Tensor):
            continue
        v = t.detach().reshape(-1).to("cpu").to(torch.float32).numpy()
        bad = bad_words(v)
        if bad.any():
            out.append((f, float(v[bad][0])))
    return out


def slot_range_error(block_len: int, addr: int) -> Optional[str]:
    """A slot address outside ``[0, block_len)`` -> the sentence naming it, else ``None``. Python indexing wraps a negative address
    to the block's LAST slot (an unfilled spare: zeros), so a ``NO_SLOT`` / ``NO_ROW`` (-1) that reaches a pack reads a slot that
    holds no expert -- silently."""
    a = int(addr)
    if a < 0 or a >= int(block_len):
        return f"slot address {a} is outside the block's [0, {int(block_len)})"
    return None


def describe(bad: Sequence[Tuple[int, str, float]], names: Optional[Sequence[str]] = None, limit: int = 4) -> str:
    """The named rows of a :func:`payload_bad_rows` result for an error text."""
    parts = [f"{names[i] if names is not None and i < len(names) else f'row {i}'} {f}={v!r}" for i, f, v in bad[:limit]]
    return "; ".join(parts) + (" ..." if len(bad) > limit else "")
