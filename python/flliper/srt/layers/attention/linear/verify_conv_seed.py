# SPDX-License-Identifier: Apache-2.0
"""GDN-VERIFY-CONV-SEED (formhp-dense-1026, lever C): the request-private conv window of a TARGET_VERIFY as ONE kernel.

``GDNAttnBackend._target_verify_conv`` seeds a private copy of the persistent conv window before the in-place conv update and hands the
conv kernel a row table with the padded lanes masked. In torch that is seven tiny ops per GDN layer per verify -- ``cache_indices < 0``,
``masked_fill`` (gather rows), ``.to(int64)``, ``index_select``, ``rows.to(int64)``, ``index_copy_``, ``masked_fill`` (kernel rows) --
i.e. 7 graph nodes x 36 layers of ~1.3 us each in front of every conv. The first five depend on nothing but the slot table and the
copy is a plain gather/scatter of ``dim x (K-1)`` elements per lane, so one kernel does all of it:

    scratch[rows[b]]  = conv_states[ cache_indices[b] if cache_indices[b] >= 0 else 0 ]          (every lane, padded ones too)
    kernel_rows[b]    = rows[b] if cache_indices[b] >= 0 else PAD_SLOT_ID

Bit-equal to the torch statements (a copy and an integer select; the conv kernel that follows is untouched).  ``conv_states`` may be the
page-major strided pool: its three strides are passed, ``scratch`` is dense.

Not applicable (``seed_verify_conv_window`` returns ``None`` and the caller keeps the torch statements): CPU tensors outside the Triton
interpreter, no triton, ``rows`` / ``cache_indices`` that are not 1-D of equal length, a conv window whose last stride is not 1 only
costs speed (strides are honoured), nothing else. ``selftest`` is run once on the live device before the first capture by the caller.

Fremdprojekte: none adopted -- upstream sglang / vLLM keep the same torch statements (``mamba2`` verify path); FlashInfer's GDN verify
adapter has its own state layout and does not take this pool.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

__all__ = ["seed_verify_conv_window", "reference_seed", "selftest", "SeedState"]


class SeedState:
    """Self-test verdict holder (one per backend): ``ok`` None = not validated, True / False = verdict."""

    ok: Optional[bool] = None


if _HAS_TRITON:

    @triton.jit
    def _seed_kernel(
        conv_ptr, scratch_ptr, slots_ptr, rows_ptr, krows_ptr,
        s0, s1, s2, W, DIM_W,
        PAD: tl.constexpr, BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        blk = tl.program_id(1)
        slot = tl.load(slots_ptr + b).to(tl.int64)
        row = tl.load(rows_ptr + b).to(tl.int64)
        is_pad = slot < 0
        src = tl.where(is_pad, 0, slot)
        e = blk * BLOCK + tl.arange(0, BLOCK)
        m = e < DIM_W
        d = e // W
        w = e - d * W
        v = tl.load(conv_ptr + src * s0 + d.to(tl.int64) * s1 + w.to(tl.int64) * s2, mask=m, other=0)
        tl.store(scratch_ptr + row * DIM_W + e, v, mask=m)
        if blk == 0:
            tl.store(krows_ptr + b, tl.where(is_pad, PAD, row).to(krows_ptr.dtype.element_ty))


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def seed_verify_conv_window(
    scratch: torch.Tensor, conv_states: torch.Tensor, cache_indices: torch.Tensor, rows: torch.Tensor, *, pad_slot_id: int = -1
) -> Optional[torch.Tensor]:
    """Seed ``scratch`` rows ``rows`` from ``conv_states`` and return the kernel row table, or ``None`` when not applicable."""
    if not _HAS_TRITON or (not scratch.is_cuda and not _interpreting()):
        return None
    if cache_indices.dim() != 1 or rows.dim() != 1 or cache_indices.shape != rows.shape:
        return None
    if conv_states.dim() != 3 or scratch.dim() != 3 or scratch.shape[1:] != conv_states.shape[1:] or not scratch.is_contiguous():
        return None
    B = int(rows.shape[0])
    if B == 0:
        return None
    _, dim, W = (int(x) for x in conv_states.shape)
    krows = torch.empty_like(rows)
    BLOCK = 1024
    grid = (B, triton.cdiv(dim * W, BLOCK))
    _seed_kernel[grid](
        conv_states, scratch, cache_indices, rows, krows,
        conv_states.stride(0), conv_states.stride(1), conv_states.stride(2), W, dim * W,
        PAD=int(pad_slot_id), BLOCK=BLOCK, num_warps=4,
    )
    return krows


def reference_seed(
    scratch: torch.Tensor, conv_states: torch.Tensor, cache_indices: torch.Tensor, rows: torch.Tensor, *, pad_slot_id: int = -1
) -> torch.Tensor:
    """The torch statements of ``GDNAttnBackend._target_verify_conv`` that the kernel replaces."""
    pad_lanes = cache_indices < 0
    scratch.index_copy_(
        0, rows.to(torch.int64),
        conv_states.index_select(0, cache_indices.masked_fill(pad_lanes, 0).to(torch.int64)),
    )
    return rows.masked_fill(pad_lanes, pad_slot_id)


def selftest(device, *, dim: int = 700, width: int = 3, pool: int = 12, batch_sizes: Tuple[int, ...] = (1, 3, 8),
             dtype=torch.bfloat16, seed: int = 20261026) -> Tuple[bool, str]:
    """Kernel vs the torch statements on the live device: dense and page-major-strided pools, int32 / int64 slot tables with padded (-1)
    lanes, rows = arange. Synchronises (never inside a capture)."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for strided in (False, True):
        base = torch.randn((pool, width, dim) if strided else (pool, dim, width), generator=g).to(dtype).to(dev)
        conv = base.transpose(1, 2) if strided else base  # page-major-like: dim stride 1
        for B in batch_sizes:
            for sdt in (torch.int32, torch.int64):
                slots = torch.randint(0, pool, (B,), generator=g, dtype=torch.int64)
                slots[-1] = -1  # a padded lane
                slots = slots.to(sdt).to(dev)
                rows = torch.arange(B, dtype=torch.int32, device=dev)
                sa = torch.full((pool, dim, width), 7, dtype=dtype, device=dev)
                sb = sa.clone()
                ka = seed_verify_conv_window(sa, conv, slots, rows)
                if ka is None:
                    return False, "kernel declined"
                kb = reference_seed(sb, conv, slots, rows)
                if not torch.equal(sa, sb):
                    return False, f"scratch differs (strided={strided} B={B} slots={sdt})"
                if ka.dtype != kb.dtype or not torch.equal(ka, kb):
                    return False, f"kernel rows differ (strided={strided} B={B} slots={sdt}): {ka.tolist()} vs {kb.tolist()}"
    return True, "ok"
