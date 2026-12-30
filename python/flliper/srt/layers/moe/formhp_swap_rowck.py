# SPDX-License-Identifier: Apache-2.0
"""formhp-swap-rowck-1110 (moved from the V100 lane's own checksum module, formhp-v100-lanebw-1107; ONE code for every card): the swap lanes' end-to-end checksum
of a whole chunk of slot rows in TWO launches (was ~7 torch ops per row, Python, and one host sync per row where the words were compared).

Users: the ring / zone lane's DOWN chunks (``formhp_swap_lane_profile``'s ``put_runs``) and the UP landing of EVERY card (``SwapBar1Lanes._up_classify`` via
``formhp_swap_cascade.up_rows_snapshot``: 3080 and V100 land through the same function).

The words are those of ``formhp_swap_cascade.payload_checksum_row`` (and the V100 peer's ``payload_checksum``): per row, the payload
``[base, base + nbytes)`` read as int32 words w_i give ``[sum w_i, sum w_i * ((i % 1021) + 1)]`` in int64 (exact: |w| < 2^31, n < 2^20 words
-> < 2^51 / < 2^61). Integer sums are associative, so a partial sum per (row, block) added afterwards is bit-for-bit the same number.

Why it exists (boot 230v7b, FORMHP-SWAP-STEPS ``step_cpu_ms``): ``down_v100lane_seat*`` burnt 0.50 ms of the staging thread's CPU per HALF
(95 jobs, p50 for 14 and for 8 halves alike = 8 ms for a 16-half job, a ceiling of ~5 GB/s before any wait), most of it the per-row
``payload_checksum_row`` (int32 -> int64 copy, two reductions, a stack, a copy into the row, a flag fill: ~10 tiny kernels a row) -- and every one
of those kernels is a launch that has to find a gap beside the decode / prefill kernels of the same card (wall - CPU = 30 ms p50, 62 ms p90 on the
x16 seat). One Triton launch over the (row, block) grid plus one reduction over the partials is the same arithmetic in 2 launches.

The Triton kernel runs only for CUDA tensors; a CPU tensor, a missing Triton or a launch that raises takes the per-row torch reference (named once),
so the lane never depends on the kernel for correctness -- the receiver recomputes the words with its own code either way."""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-SWAP-ROWCK"
BLOCK = 4096          # int32 words one program sums
_MOD = 1021           # the position weight period of payload_checksum_row

try:  # noqa: SIM105 -- the CPU box / a stub env has no (usable) Triton: the torch reference serves
    import triton
    import triton.language as tl

    # the sizes / strides are runtime values of every job (row stride, payload words, blocks per row): not specialised, or the first real job compiles
    # a variant the warm-up did not (divisibility-by-16 / ==1 specialisations; house pattern formhp_hostsplit.py, memory_pool.py)
    @triton.jit(do_not_specialize=["row_stride_w", "base_w", "n_w", "nch"])
    def _ck_partials(rows_ptr, out_ptr, row_stride_w, base_w, n_w, nch, BLOCK: tl.constexpr, MOD: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        live = offs < n_w
        x = tl.load(rows_ptr + r * row_stride_w + base_w + offs, mask=live, other=0).to(tl.int64)
        w = ((offs % MOD) + 1).to(tl.int64)
        o = (r * nch + c) * 2
        tl.store(out_ptr + o, tl.sum(x, axis=0))
        tl.store(out_ptr + o + 1, tl.sum(x * w, axis=0))

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

_STATE = {"triton_failed": "", "launches": 0, "fallbacks": 0, "fallback_why": {}}


def _fallback(why: str) -> None:
    """Count (and name once per cause) a call that took the torch reference without a kernel failure."""
    _STATE["fallbacks"] += 1
    w = _STATE["fallback_why"]
    w[why] = w.get(why, 0) + 1
    if w[why] == 1:
        logger.info("%s batched checksum: per-row torch reference for this call (%s); counted in formhp_swap_rowck._STATE", MARK, why)


def reference(rows: torch.Tensor, base: int, nbytes: int) -> torch.Tensor:
    """The per-row definition (``payload_checksum_row``) over a ``[m, stride]`` uint8 tensor -> int64 ``[m, 2]``."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    return torch.stack([sc.payload_checksum_row(rows[j], int(nbytes)) for j in range(int(rows.shape[0]))])


def _interpret() -> bool:
    import os

    return os.environ.get("TRITON_INTERPRET", "") not in ("", "0")


def reference_why(rows: torch.Tensor, base: int, nbytes: int) -> str:
    """'' = :func:`rows_checksum` runs the Triton kernel for these rows; else why the per-row torch reference serves (the same reason it counts)."""
    if int(rows.shape[0]) == 0:
        return ""
    if int(nbytes) % 4:
        return "payload bytes not a multiple of 4"
    if int(base) % 4:
        return "payload base not a multiple of 4"
    if not rows.is_contiguous() or int(rows.stride(0)) % 4 or int(rows.storage_offset()) % 4:
        return "rows not contiguous / row stride or storage offset not a multiple of 4"
    if not _HAVE_TRITON:
        return "no triton"
    if _STATE["triton_failed"]:
        return "kernel failed earlier: " + _STATE["triton_failed"][:60]
    if not (rows.is_cuda or _interpret()):
        return "CPU tensor"
    return ""


def rows_checksum(rows: torch.Tensor, base: int, nbytes: int) -> torch.Tensor:
    """int64 ``[m, 2]``: the checksum words of every row of the contiguous uint8 ``[m, stride]`` ``rows`` (payload at ``base``, ``nbytes`` long,
    both multiples of 4). CUDA + Triton: 2 launches (partials per (row, block), one sum over the blocks), no host sync, launched on ``rows``' device;
    else :func:`reference` (every such call is counted and named in ``_STATE['fallback_why']``)."""
    m = int(rows.shape[0])
    nb = int(nbytes)
    if m == 0:
        return torch.zeros((0, 2), dtype=torch.int64, device=rows.device)
    why = reference_why(rows, base, nb)
    if why:
        _fallback(why)
        return reference(rows, base, nb)
    try:
        words = rows.view(torch.int32)
        n_w = nb // 4
        nch = (n_w + BLOCK - 1) // BLOCK
        part = torch.empty((m, nch, 2), dtype=torch.int64, device=rows.device)
        if rows.is_cuda:   # the launch goes to the rows' card, whatever device is current on this thread (a lane unit runs on a side thread)
            with torch.cuda.device(rows.device):
                _ck_partials[(m, nch)](words, part, int(words.stride(0)), int(base) // 4, n_w, nch, BLOCK=BLOCK, MOD=_MOD)
        else:
            _ck_partials[(m, nch)](words, part, int(words.stride(0)), int(base) // 4, n_w, nch, BLOCK=BLOCK, MOD=_MOD)
        _STATE["launches"] += 1
        return part.sum(dim=1)
    except Exception as exc:  # noqa: BLE001 -- named once, the reference serves from now on
        _STATE["triton_failed"] = f"{type(exc).__name__}: {exc}"
        logger.warning("%s the batched checksum kernel failed (%s) -- the per-row torch reference computes the checksum words from now on "
                       "(slower: ~10 small kernels per row)", MARK, _STATE["triton_failed"])
        return reference(rows, base, nb)


def _cache_probe() -> Tuple[str, Optional[int]]:
    """The Triton disk-cache folder and the count of its entries (one subdirectory per compiled kernel). The folder comes from the Triton API
    (triton 3.6.0: ``knobs.cache.dir`` = ``TRITON_CACHE_DIR``, else ``$TRITON_HOME/.triton/cache``; older: ``runtime.cache.default_cache_dir``);
    without that API ``TRITON_CACHE_DIR`` itself serves, '' = unknown. Count: None = the folder could not be read (never raises); a folder that
    does not exist yet counts 0 (the FIRST warm-up of such a box is a miss by the rule below)."""
    d = ""
    try:
        from triton import knobs
        d = str(knobs.cache.dir or "")
    except Exception:  # noqa: BLE001
        try:
            from triton.runtime.cache import default_cache_dir
            d = str(default_cache_dir())
        except Exception:  # noqa: BLE001 -- no usable Triton API: the env alone, '' = unknown
            d = str(os.environ.get("TRITON_CACHE_DIR", "") or "")
    if not d:
        return "", None
    try:
        return d, sum(1 for x in os.scandir(d) if x.is_dir())
    except FileNotFoundError:
        return d, 0
    except OSError:
        return d, None


def _cache_verdict(n_before: Optional[int], n_after: Optional[int], launched: bool, failed: bool) -> str:
    """The one word for what the warm-up did: ``failed`` = the run ended with a named reason; ``not_run`` = the Triton kernel never ran in this
    call (no Triton / no CUDA / a non-CUDA device -- the counts say nothing then); else ``hit`` = no new cache entry, ``miss`` = >=1 new one, and
    ``unknown`` when the folder could not be counted. NEVER raises."""
    if failed:
        return "failed"
    if not launched:
        return "not_run"
    if n_before is None or n_after is None:
        return "unknown"
    return "miss" if n_after > n_before else "hit"


def _warm_line(ms: float, verdict: str, new: Optional[int], d: str) -> str:
    """The ONE proof line of :func:`warm` (H5): what the warm-up cost and whether the Triton compile came from the disk cache."""
    return (f"{MARK} WARM ms={ms:.1f} triton_cache={verdict} new_entries={new if new is not None else '-'} "
            f"dir={d or '-'} kernel=triton jit_build=0")


def warm(device: Optional[torch.device] = None, *, stride: int = 4096 * 700, base: int = 64, nbytes: int = 4 * 4096 * 168 + 1000 * 4, m: int = 2) -> str:
    """Compile / load the kernel before the first job (see :func:`_warm_run`) and log ONE proof line that shows what happened: ``hit`` / ``miss``
    when the Triton kernel really ran (did the disk cache serve the compile, or was a new entry made?), ``failed`` when the run ended with a named
    reason, ``not_run`` when no launch happened at all (no Triton / no CUDA / a non-CUDA device -- then the counts say nothing). ``jit_build=0`` in
    that line is literal: this is Triton's own compile/cache, NOT the nvcc / tvm-ffi build the boot's JIT-BUILD=0 gate counts."""
    import time

    t0 = time.perf_counter()
    d0, n0 = _cache_probe()
    l0 = int(_STATE["launches"])
    res = _warm_run(device, stride=stride, base=base, nbytes=nbytes, m=m)
    d1, n1 = _cache_probe()
    new = (n1 - n0) if (n0 is not None and n1 is not None) else None
    verdict = _cache_verdict(n0, n1, int(_STATE["launches"]) > l0, bool(res))
    logger.info(_warm_line((time.perf_counter() - t0) * 1e3, verdict, new, d1 or d0))
    return res


def _warm_run(device: Optional[torch.device] = None, *, stride: int = 4096 * 700, base: int = 64, nbytes: int = 4 * 4096 * 168 + 1000 * 4, m: int = 2) -> str:
    """Compile / load the kernel before the first job (a JIT of 1-3 s inside a staging unit stalls that job, maybe beside a graph capture): launches
    the REAL geometry -- ``m`` rows of ``stride`` bytes, payload ``nbytes`` at ``base`` (several blocks: the multi-block sum is compared with the
    reference too) -- on ``device`` (the lane's card). '' = fine or not applicable (no CUDA), else why the reference serves."""
    try:
        if not _HAVE_TRITON:
            return "no triton"
        if device is None:
            if not torch.cuda.is_available():
                return ""
            device = torch.device("cuda", torch.cuda.current_device())
        if getattr(device, "type", "cpu") != "cuda":
            return ""
        with torch.cuda.device(device):
            g = torch.Generator().manual_seed(11)
            t = torch.randint(0, 256, (int(m), int(stride)), dtype=torch.uint8, generator=g).to(device)
            got = rows_checksum(t, int(base), int(nbytes))
            ref = reference(t, int(base), int(nbytes))
            torch.cuda.current_stream(device).synchronize()
            if not _STATE["triton_failed"] and not torch.equal(got, ref):
                _STATE["triton_failed"] = "warm-up result differs from the reference"
                logger.warning("%s the batched checksum kernel DIFFERS from the reference on %s -- the per-row reference is used", MARK, device)
        return _STATE["triton_failed"]
    except Exception as exc:  # noqa: BLE001
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

        note_poison("formhp_swap_rowck warm-up", exc)
        _STATE["triton_failed"] = f"{type(exc).__name__}: {exc}"
        logger.warning("%s the batched checksum kernel could not be warmed (%s) -- the per-row reference is used", MARK, _STATE["triton_failed"])
        return _STATE["triton_failed"]
