# SPDX-License-Identifier: Apache-2.0
"""GDN-VERIFY-CONV-DIRECT (formhp-gdnfuse-1101): the TARGET_VERIFY conv reads the pool's conv window IN PLACE -- no seeded private copy,
no shifted-window write-back.

``GDNAttnBackend._target_verify_conv`` ran, per GDN layer and verify: the seed kernel (``verify_conv_seed``: pool row -> request-private
scratch row, padded lanes masked) and then ``causal_conv1d_update`` on the scratch with ``conv_state_indices = kernel rows``. That update's
STEP 2 stores the shifted window back into the state it was handed -- the reason the private copy exists (the pool row must not advance
over drafted steps, formhp 444a) -- but nothing ever reads that stored window: the kernel's outputs and the intermediate windows it writes
come from the registers STEP 1 loaded before STEP 2, and the commit rebuilds the persistent row from the intermediate windows. So the copy
and the write-back are dead work: one graph node (the seed, ~3.7 us fixed + its body) and STEP 2's [state_len, 256] load / store per
program, 36 layers per round.

Direct form: ``causal_conv1d_update(x, pool, ..., conv_state_indices=cache_indices, write_state=False)`` -- the kernel (WRITE_STATE
constexpr, causal_conv1d_triton.py) skips STEP 2; the pool row is only READ (stronger than the private copy: the pool row is never written
by the verify at all). Padded lanes carry PAD_SLOT_ID (-1) in ``cache_indices`` (hybrid_linear_attn_backend fills the per-bs buffers with it),
the kernel returns before touching them, exactly the lanes the kernel-row table masked before.

Equivalence: outputs and intermediate windows are the same fp32 op sequence on the same loaded values (STEP 1 reads the same bytes: the
pool row, which the seed copied verbatim); nothing else changed. ``selftest`` proves it WITHIN THE TOLERANCE (formhp_tolerance, no bit criterion) on the live device before the first capture (the
eager warm-up validates; a capture that meets an unvalidated state keeps the seed path): both forms on random windows -- dense and
page-major-strided pools, int32 / int64 slot tables with a padded lane, the real dim / width / step count / dtype -- outputs, intermediate
windows within the tolerance, the pool row bytes untouched. Switch ``FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT`` (default on; 0 = the seeded private
window of before). Tree drafts (``retrieve_parent_token``) keep the seed path (their kernel branch was not part of the proof).

Fremdprojekte: sglang / vLLM keep the in-place conv update of the pool row with the accepted-token offset (vLLM ``num_accept_tokens``);
a read-only verify conv with intermediate windows is this fork's mamba spec cache layout. FlashInfer's GDN verify takes another state.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from flliper.srt.layers.formhp_tolerance import tol_pair

__all__ = ["on", "DirectState", "selftest"]


class DirectState:
    """Self-test verdict holder (one per backend): ``ok`` None = not validated, True / False = verdict."""

    ok: Optional[bool] = None


def on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GDN_VERIFY_CONV_DIRECT.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _bytes_untouched(a: torch.Tensor, b: torch.Tensor) -> bool:
    """The pool row is only READ by the verify: its BYTES must be unchanged (a 'not written' check, not an arithmetic result -- the one exact compare that stays)."""
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8)))


def selftest(device, *, dim: int = 700, width: int = 4, steps: int = 8, pool: int = 12, batch_sizes: Tuple[int, ...] = (2, 3),
             dtype=torch.bfloat16, seed: int = 20261101, activation: str = "silu") -> Tuple[bool, str]:
    """Direct form vs the seeded private window on the live device (or the Triton interpreter): outputs and intermediate windows within the
    tolerance, the pool untouched. ``width`` is the conv kernel width (window = width - 1). Synchronises (never inside a capture)."""
    from flliper.srt.layers.attention.linear import verify_conv_seed as vcs
    from flliper.srt.layers.attention.mamba.causal_conv1d_triton import PAD_SLOT_ID, causal_conv1d_update

    dev = torch.device(device)
    win = width - 1
    g = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn((dim, width), generator=g).to(dtype).to(dev)
    bias = torch.randn((dim,), generator=g).to(dtype).to(dev)
    for strided in (False, True):
        base = torch.randn((pool, win, dim) if strided else (pool, dim, win), generator=g).to(dtype).to(dev)
        conv = base.transpose(1, 2) if strided else base  # page-major-like: dim stride 1
        for B in batch_sizes:
            for sdt in (torch.int32, torch.int64):
                slots = torch.randint(0, pool, (B,), generator=g, dtype=torch.int64)
                slots[-1] = PAD_SLOT_ID  # a padded lane
                slots = slots.to(sdt).to(dev)
                rows = torch.arange(B, dtype=torch.int32, device=dev)
                xr = torch.randn((B, steps, dim), generator=g).to(dtype).to(dev)
                x = xr.transpose(1, 2)  # the verify's [B, dim, T] transposed view
                valid = (slots >= 0).to(dev)  # a padded lane writes nothing in either form (its output rows are never read)

                def run(direct: bool):
                    pool_c = conv.clone() if not strided else base.clone().transpose(1, 2)
                    inter = torch.full((max(B, 2), steps, dim, win), 3, dtype=dtype, device=dev)
                    out = torch.zeros((B, steps, dim), dtype=dtype, device=dev).transpose(1, 2)  # the verify's strided output layout
                    if direct:
                        o = causal_conv1d_update(x, pool_c, weight, bias, activation, out=out, conv_state_indices=slots,
                                                 intermediate_conv_window=inter, intermediate_state_indices=rows, write_state=False)
                    else:
                        scratch = torch.full((max(B, 2), dim, win), 7, dtype=dtype, device=dev)
                        kr = vcs.reference_seed(scratch, pool_c, slots, rows)
                        o = causal_conv1d_update(x, scratch, weight, bias, activation, out=out, conv_state_indices=kr,
                                                 intermediate_conv_window=inter, intermediate_state_indices=rows)
                    return o, inter, pool_c

                oa, ia, pa = run(True)
                ob, ib, pb = run(False)
                tag = f"strided={strided} B={B} slots={sdt}"
                ok_o, why_o, _ = tol_pair(ob[valid], oa[valid])   # formhp-p2b-1107: a tolerance, not bits: the seeded form is the reference
                if not ok_o:
                    return False, f"outputs differ ({tag}): {why_o}"
                ok_i, why_i, _ = tol_pair(ib, ia)
                if not ok_i:
                    return False, f"intermediate windows differ ({tag}): {why_i}"
                if not _bytes_untouched(pa, pb) or not _bytes_untouched(pa, (base if not strided else base.transpose(1, 2))):
                    return False, f"the pool changed ({tag})"
    return True, "ok"
