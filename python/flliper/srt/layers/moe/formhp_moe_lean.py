# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MOE-LEAN (formhp-moewin-1029, commit 2): the Form B tier call's Marlin chain with fewer graph nodes, bit-identical.

Why. formb178d FORMHP-GRAPHCLOCK: ``host_tier`` 5.01 ms (bs1, 104 us per layer) / 11.03 ms (bs6, 230 us per layer); the peers run the same
Marlin chain (``MarlinTierExperts.call_bf16``, 73.7 us per layer at bs1). Of the ~14 graph nodes of one host-tier call ~10 are trivial
(~3.7 us fixed cost each in the captured graph): ``ids >= 0`` / ``zeros_like`` / ``where`` of the weights (formhp_marlin_grouped), the
workspace memset per call (``workspace=None`` -> ``torch.zeros``), ``cache3.zero_()`` before GEMM2, ``moe_sum_reduce``, the fp32 cast of
the result (``MarlinTierExperts.__call__``), the fp32 cast of the shared expert and the add (formhp_graph_window).

What changes (each piece bit-identical to the chain it replaces; Basalt's dec_moe.cuh / verify.cpp only as the STRUCTURE model -- one
epilog after the expert GEMMs -- no int8 / W4A8 arithmetic):

1. ``masked_weights``: the caller's weights are already ``+0.0`` where the slot is -1 (host: ``tier_inputs`` / the window prep kernel's
   ``tl.where(is_host, w, 0.0)``; peers: ``formhp_peer_graph`` ``torch.where(slots >= 0, w, zeros)``), so the tier call's own
   ``where(ids >= 0, w, 0)`` returns the same bits: dropped (3 nodes).
2. ONE zeroed lock workspace per device for every CAPTURED tier call (``capture_workspace``) instead of a ``torch.zeros`` per call (1 node).
   Marlin's inter-block locks return to 0 at the end of each GEMM (``barrier_release(lock, reset=last)`` / the atomic path's negative
   count back to 0, marlin_moe/marlin_template.h), which is the contract every other Marlin caller already relies on (the wNa16 MoE
   scheme's ``layer.workspace``, the runner's ``MARLIN_MOE_WORKSPACE``). Only captured calls share it: one verify / peer window graph
   replays at a time per process and its GEMMs run in stream order; eager calls keep the fresh buffer (Task #49's private-workspace
   switch ``FLLIPER_MOE_MARLIN_PRIVATE_WORKSPACE`` still forces a fresh one). The lock values only gate the k-split reduce order, which
   is fixed by the grid, so the numbers cannot depend on which zeroed buffer is used.
3. One epilog kernel (``_epilog_kernel``) replaces ``moe_sum_reduce`` (+ on the host ``.to(float32)`` + ``shared.to(float32)`` + add):
   per row and column ``acc = 0.f; for k in 0..topk-1: acc += float(c3[t, k])`` over the ZEROED cache3 (formhp-moelean-fix-1029: the
   ``cache3.zero_()`` stays, after gemm1 / silu and before gemm2, as in the old chain -- the 1029 form dropped it and masked the -1 lanes
   by re-reading the ids in the epilog, see ``lean_marlin_moe``), ``acc *= scale``, round to bf16 (RN, ``__float2bfloat16_rn``) -- the sgl-kernel ``moe_sum_reduce`` arithmetic in every one of its
   variants -- then either store bf16 (peers: the ``call_bf16`` partial) or widen to fp32 and add the shared expert widened to fp32
   (host: ``part.to(float32) + shared.to(float32)``), one fp32 add, same operand order (2 or 5 nodes -> 2 with the memset). The RN rounding is done in
   integer arithmetic (``u + 0x7FFF + lsb >> 16``, NaN -> 0x7FFF as ``cvt.rn.bf16.f32``): the Triton interpreter's float cast
   truncates, so a cast would test other bits on the CPU than the card computes; the integer form is the same code on both.
4. Boot self-test (formhp_marlin_grouped ``_lean_selftest``): the first eager lean-eligible call runs both chains on synthetic inputs of
   its shape (both output forms) and compares the integer views; then (formhp-moelean-fix-1029, on a card) the CAPTURED form the windows
   replay: rows 1 / 8 / 48, the filtered form with lanes of experts on other tiers (-1, one row entirely), host total with the shared
   expert joined from a side stream and peer partial, each a CUDA graph replayed 3x with new inputs, a dirtying graph of the same
   allocation sequence (NaN activations, every lane live) in the SAME pool replayed in between -- bitwise against the eager old chain.
   A mismatch = the old chain for the process (logged ERROR). The 1029 form (``legacy``) is run through the same captured test for the
   log only (FORMHP-MOE-LEAN capture-diag): it names whether the dropped zero_ / ids re-read was the fault. A capture before the verdict
   keeps the old chain.

Shared expert on a side stream (FORMHP-SHARED-SIDE, formhp_graph_window): Marlin MoE launches ``sms x blocks_per_sm`` persistent blocks
whose k-split reduce spins on locks, so a concurrent kernel on another stream delays its late blocks rather than running "for free"
beside it; the shared expert's decode path is the Triton FP8 GEMV (no inter-block locks), so the two cannot deadlock, and the overlap
it buys is measured, not assumed (GRAPHCLOCK ``host_split_order=side``: host_shared overlapping host_marlin). Reserving SMs for it
(``marlin_sm_share``) would change Marlin's grid, hence its k-split and fp32 reduce order: not bit-identical, not done.

What is NOT changed (and why): the GEMMs / silu_and_mul / GEMM2 are the same calls with the same arguments. The align is the one of the
old chain: the in-tree sgl ``moe_align_block_size`` (formhp-p3-1107: ~5 us a layer; the deterministic drop-in of formhp-detalign-1031 -- 15 us at
bs1, +70 us a layer at bs6 on a 3080 -- is removed, determinism of the inference is not a goal). It orders an expert's lanes by ``atomicAdd``,
so a token may land in another Marlin k-stripe and get other bf16 bits from launch to launch; the boot self-test deals its lanes so that no expert
exceeds one block (``lean_lane_ids``) and stays free of that race.

Switch ``FLLIPER_FORMHP_MOE_LEAN`` (default on); off = the ``fused_marlin_moe_impl`` chain of before. Applies to the ``filtered`` form
with Marlin arenas of ANY expert format and bf16 activations on a card (formhp-leanfmt-1031, Form B = one generic path: the chain takes
the Marlin words -- code width, fp8, zero points z13 / z2, act_order g13idx / g2idx / sort13 / sort2 -- from the arena exactly as the
old chain does, ``formhp_marlin_grouped._marlin_format_words``; only a call the old chain would reject by assert, or a width Marlin
has no kernel for, keeps the old chain, logged once by name).

Fremdprojekte: vLLM ``fused_marlin_moe`` (Apache-2.0) keeps a persistent workspace (``marlin_make_workspace_new``) and its
``moe_sum_reduce`` epilogue -- the workspace reuse is taken over; Basalt (MIT) fuses the MoE combine into the expert epilog
(structure only). No library fuses the masked sum-reduce with a widening add of a second tensor at this precision.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Tuple, Union

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

__all__ = ["lean_on", "lean_applies", "capture_workspace", "lean_marlin_moe", "launch_epilog", "epilog_reference", "stamp_scope", "act_zero_on",
           "act_zero_fusable", "launch_act_zero"]

#: device index -> the zeroed int32 lock workspace of the captured tier calls
_WS: Dict[Any, torch.Tensor] = {}

#: formhp-peerchain-1029 (FORMHP-PEERGRAPH split, formhp_peersplit.py): the stage-stamp hook of the call being CAPTURED, or None. Set only
#: by the peer round program around one stamped layer's expert call while its capture runs (one capture thread per process); called with
#: the stage names "align" / "gemm1" / "act" / "gemm2" / "epilog" right after each stage's launch. It launches a stamp kernel that writes
#: only its own table: the chain's numbers are untouched.
_STAMP: Optional[Callable[[str], None]] = None


@contextmanager
def stamp_scope(hook: Optional[Callable[[str], None]]) -> Iterator[None]:
    """Install ``hook`` as the stage-stamp hook for the calls inside the block (None = no stamps)."""
    global _STAMP
    prev, _STAMP = _STAMP, hook
    try:
        yield
    finally:
        _STAMP = prev


def lean_on() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_MOE_LEAN.get())
    except Exception:  # noqa: BLE001 -- default ON (formhp-moewin-1029)
        return True


def act_zero_on() -> bool:
    """``FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE`` (formhp-p3-1107, default ON): the lean chain's silu_and_mul and cache3 zero are one launch."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE.get())
    except Exception:  # noqa: BLE001 -- default ON
        return True


def lean_fmt_on() -> bool:
    """``FLLIPER_FORMHP_MOE_LEAN_FMT`` (formhp-reviewm-1031, default ON): the lean chain also serves the formats beyond NVFP4 / INT4 sym
    g128 (formhp-leanfmt-1031). 0 = only those two keep it, every other format takes the old chain."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_MOE_LEAN_FMT.get())
    except Exception:  # noqa: BLE001 -- default ON
        return True


def _legacy_lean_format(fmt: Any) -> bool:
    """NVFP4 or INT4 sym g128: the two formats the lean chain served before formhp-leanfmt-1031."""
    d = getattr(fmt, "descriptor", None)
    if d is None:
        return False
    return (d.number, d.bits, d.group_size, d.second_scale) == ("fp4-e2m1", 4, 16, "global") or \
        (d.number, d.bits, d.group_size, d.second_scale, d.zp_dtype, d.act_order) == ("int-sym", 4, 128, "none", None, False)


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


_REFUSED: set = set()


def _refuse(key: str, why: str) -> bool:
    """A structural reason the lean chain cannot serve this arena: logged ONCE per reason (named), the old chain serves; False."""
    if key not in _REFUSED:
        _REFUSED.add(key)
        import logging

        logging.getLogger(__name__).warning("FORMHP-MOE-LEAN not applied (%s) -> the fused_marlin_moe_impl chain serves these calls", why)
    return False


def chain_words(arena: Any) -> Tuple[int, bool, Dict[str, Any]]:
    """``(num_bits, is_fp8, fields)`` the lean chain's two GEMMs take from the arena -- by construction the SAME words the old chain
    (``formhp_marlin_grouped._old_chain`` -> ``_marlin_format_words``) hands ``fused_marlin_moe``: 4 bit / no fp8 unless the arena's
    format descriptor says otherwise, and each of ``w1_zeros`` / ``w2_zeros`` / ``g_idx1`` / ``g_idx2`` / ``sort_indices1`` /
    ``sort_indices2`` exactly when the arena carries z13 / z2 / g13idx / g2idx / sort13 / sort2."""
    from flliper.srt.layers.moe import formhp_marlin_grouped as _g

    words: Dict[str, Any] = {"num_bits": 4}
    _g._marlin_format_words(arena, words)
    return int(words.pop("num_bits")), bool(words.pop("is_fp8", False)), words


def _is_mxfp4(arena: Any, num_bits: int, words: Dict[str, Any]) -> bool:
    """fused_marlin_moe's ``is_mxfp4_marlin`` (E8M0 block scales, no zero points): bf16 only, no atomic add."""
    return (num_bits == 4 and words.get("w1_zeros") is None and words.get("w2_zeros") is None
            and arena.s13.dtype == torch.float8_e8m0fnu and arena.s2.dtype == torch.float8_e8m0fnu)


def lean_applies(hidden_states: torch.Tensor, arena: Any, mode: str) -> bool:
    """The lean chain serves this call: switch on, ``filtered`` form, bf16 activations, a Marlin arena of a known expert format, Triton
    for the epilog, and a card (or the interpreter, for the CPU tests).

    formhp-leanfmt-1031 (Form B = one generic path, only the weights differ): the chain takes the format's Marlin words from
    the arena like the old chain (:func:`chain_words`: width, fp8, zero points, act_order permutation), so NVFP4, INT4 sym / zp /
    act_order, int8 and fp8 all keep it. Refused (named, logged once, the old chain serves): a code width Marlin has no kernel for
    (not 4 / 8), and the call ``fused_marlin_moe`` itself asserts on (block scales of another dtype than the activations on a format
    that is neither NVFP4 nor MXFP4) -- never a silent wrong-bits run. The first-call self-test against the old chain stays the proof
    per process for every format."""
    if mode != "filtered" or not _HAS_TRITON or hidden_states.dtype != torch.bfloat16:
        return False
    from flliper.srt import formhp_expert_format as _ef

    try:
        fmt = _ef.format_of_marlin_block(arena)
    except _ef.ExpertFormatError:
        return False
    if fmt.has_global_scale and (getattr(arena, "gs13", None) is None or getattr(arena, "gs2", None) is None):
        return False
    if not (hidden_states.is_cuda or _interpreting()):
        return False
    if not lean_on():
        return False
    if not lean_fmt_on() and not _legacy_lean_format(fmt):
        return _refuse(f"fmt-off:{fmt.name}", f"format {fmt.name}: FLLIPER_FORMHP_MOE_LEAN_FMT=0 keeps the lean chain to NVFP4 / INT4 sym g128")
    try:  # the Task #49 probes (C sentinel, stage scans) instrument the old chain: a boot that arms them keeps it
        from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as _fm

        if _fm.marlin_c_sentinel_on() or _fm.marlin_stage_probe_on():
            return False
    except Exception:  # noqa: BLE001
        return False
    try:
        num_bits, _fp8, words = chain_words(arena)
    except Exception as exc:  # noqa: BLE001 -- an arena whose words cannot be read is not served by the lean chain
        return _refuse(f"words:{type(exc).__name__}", f"the arena's Marlin words cannot be read: {type(exc).__name__}: {exc}")
    if num_bits not in (4, 8):
        return _refuse(f"bits:{num_bits}", f"format {fmt.name}: {num_bits}-bit codes, Marlin has 4 / 8 bit kernels only")
    nvfp4 = num_bits == 4 and words.get("w1_zeros") is None and words.get("w2_zeros") is None \
        and getattr(arena, "gs13", None) is not None and getattr(arena, "gs2", None) is not None
    if not nvfp4 and not _is_mxfp4(arena, num_bits, words) and not (
            arena.s13.dtype == hidden_states.dtype and arena.s2.dtype == hidden_states.dtype):
        return _refuse(f"scales:{fmt.name}:{arena.s13.dtype}", f"format {fmt.name}: block scales {arena.s13.dtype} / {arena.s2.dtype} "
                       f"differ from the {hidden_states.dtype} activations (the old chain's own assert)")
    return True


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def capture_workspace(device: torch.device, sms: int) -> torch.Tensor:
    """The zeroed lock workspace shared by the captured tier calls of this process on ``device`` (``sms * 4`` int32: the kernel's bound
    ``min(max_n_tiles * blocks, sms * 4)`` never exceeds it). Allocated once, outside any capture when possible (the first eager warm-up
    call); a capture that meets it first allocates it in the capture's pool -- also fine, it is never freed."""
    key = (device.type, device.index)
    ws = _WS.get(key)
    if ws is None or ws.numel() < 4 * int(sms):
        ws = torch.zeros(4 * int(sms), dtype=torch.int32, device=device)
        _WS[key] = ws
    return ws


if _HAS_TRITON:

    @triton.jit
    def _epilog_kernel(C3, IDS, ADD, OUT, K, scale, TOPK: tl.constexpr, BK: tl.constexpr, HAS_ADD: tl.constexpr,
                       OUT_F32: tl.constexpr, MASK_IDS: tl.constexpr = False):
        # one (row, column block): the sgl-kernel moe_sum_reduce arithmetic (fp32 acc from +0, topk order, *scale, bf16 RN) over every lane
        # of the ZEROED cache3 (formhp-moelean-fix-1029: exactly what moe_sum_reduce reads), then either the bf16 store (peer) or widen +
        # fp32 add of the shared expert (host). MASK_IDS (diagnosis only, the 1029 form): the -1 lanes read as +0.0 by re-reading IDS here.
        t = tl.program_id(0)
        cb = tl.program_id(1)
        cols = cb * BK + tl.arange(0, BK)
        cm = cols < K
        acc = tl.zeros([BK], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            if MASK_IDS:
                live = tl.load(IDS + t * TOPK + k) >= 0
                x = tl.load(C3 + (t * TOPK + k).to(tl.int64) * K + cols, mask=cm & live, other=0.0)
            else:
                x = tl.load(C3 + (t * TOPK + k).to(tl.int64) * K + cols, mask=cm, other=0.0)
            acc = acc + x.to(tl.float32)
        acc = acc * scale
        # bf16 round-to-nearest-even in integer arithmetic (__float2bfloat16_rn; NaN -> the canonical 0x7FFF of cvt.rn.bf16.f32): the
        # same bits on the card and under the interpreter (whose float cast truncates); the fp32 widening is the shift back
        u = acc.to(tl.uint32, bitcast=True)
        r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        r = tl.where(acc != acc, 0x7FFF, r)
        if OUT_F32:
            z = (r << 16).to(tl.float32, bitcast=True)
            if HAS_ADD:
                z = z + tl.load(ADD + t.to(tl.int64) * K + cols, mask=cm, other=0.0).to(tl.float32)
            tl.store(OUT + t.to(tl.int64) * K + cols, z, mask=cm)
        else:
            tl.store(OUT + t.to(tl.int64) * K + cols, r.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=cm)



    @triton.jit
    def _act_zero_kernel(C1, C2, R, N, G, ZN, BN: tl.constexpr, BZ: tl.constexpr, ROWS_PER_PROG: tl.constexpr = 1):
        # formhp-p3-1107: silu_and_mul (cache1 [R, G=2N] -> cache2 [R, N]) AND the zero of cache3 (the first ZN elements of the buffer cache1 lives
        # in) in ONE launch -- two graph nodes and their gaps (~5-6 us of the 3080's fixed chain) become one. Program r < R: row r of cache1 is read
        # (gate = columns [0, N), up = [N, 2N), silu(gate) * up in fp32, bf16 store to cache2), then a CTA barrier, then the elements
        # [r*G, (r+1)*G) of the buffer that fall below ZN are zeroed -- exactly the bytes this program just read, so no other program's input
        # is touched (the zero range of the programs partitions [0, R*G) by rows). Programs r >= R: the part of [R*G, ZN) behind cache1
        # (cache3 rows are wider than cache1 rows), one chunk each. Same arithmetic as the sgl silu_and_mul up to the fp32 exp's last bit.
        r = tl.program_id(0)
        if r < R:
            base = r.to(tl.int64) * G
            for c0 in range(0, N, BN):
                cols = c0 + tl.arange(0, BN)
                cm = cols < N
                g = tl.load(C1 + base + cols, mask=cm, other=0.0).to(tl.float32)
                u = tl.load(C1 + base + N + cols, mask=cm, other=0.0).to(tl.float32)
                y = g / (1.0 + tl.exp(-g)) * u
                tl.store(C2 + r.to(tl.int64) * N + cols, y.to(C2.dtype.element_ty), mask=cm)
            tl.debug_barrier()  # every lane's reads of this row are done before any lane zeroes them
            zero = tl.zeros([BZ], dtype=C1.dtype.element_ty)
            for z0 in range(0, G, BZ):
                zc = z0 + tl.arange(0, BZ)
                tl.store(C1 + base + zc, zero, mask=(zc < G) & (base + zc < ZN))
        else:
            tail = (r - R).to(tl.int64) * BZ + R.to(tl.int64) * G + tl.arange(0, BZ)
            tl.store(C1 + tail, tl.zeros([BZ], dtype=C1.dtype.element_ty), mask=tail < ZN)

def _bk(K: int) -> int:
    b = 1
    while b < min(int(K), 1024):
        b *= 2
    return b


def launch_epilog(c3: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, scale: float, add: Optional[torch.Tensor] = None,
                  mask_ids: bool = False) -> torch.Tensor:
    """``out`` [M, K] (bf16: the peer partial; fp32: the host total, ``add`` [M, K] widened and added) from ``c3`` [M, topk, K] bf16 (the
    dead lanes' rows ZEROED by the caller, as the old chain's ``cache3.zero_()``) and ``ids`` [M, topk] int32. ``mask_ids`` (diagnosis
    only: the formb183 form) skips the -1 lanes by reading ``ids`` again instead of relying on the zeroed rows."""
    M, topk, K = int(c3.shape[0]), int(c3.shape[1]), int(c3.shape[2])
    out_f32 = out.dtype == torch.float32
    if add is not None and not out_f32:
        raise ValueError("FORMHP-MOE-LEAN epilog: an add needs the fp32 output (the host total)")
    bk = _bk(K)
    grid = (M, (K + bk - 1) // bk)
    _epilog_kernel[grid](c3, ids, add if add is not None else out, out, K, float(scale), TOPK=topk, BK=bk, HAS_ADD=add is not None,
                         OUT_F32=out_f32, MASK_IDS=bool(mask_ids), num_warps=4)
    return out


_ACT_SAID: set = set()
#: lean chain builds by form (host-side counts of traced / eager calls, not of replays): fused act + zero launch against the two-op form
ACT_BUILDS = {"fused": 0, "two_op": 0}


def _say_act_once(fused: bool, legacy: bool) -> None:
    """formhp-p3b-1107: the act fusion's own ON line, once per process at the lean chain's first build (independent of PEERGRAPH / any feature clock)."""
    ACT_BUILDS["fused" if fused else "two_op"] += 1
    key = ("fused" if fused else "two_op", bool(legacy))
    if key in _ACT_SAID:
        return
    _ACT_SAID.add(key)
    import logging

    logging.getLogger(__name__).info(
        "FORMHP-MOE-LEAN-ACT %s: %s (FLLIPER_FORMHP_MOE_LEAN_ACT_FUSE=%s%s); builds so far fused=%d two_op=%d; measured by FEATURE-EFFECT p3-peer-chain "
        "(PEERGRAPH turn_layer_us bs1 <= 55 us on the partners, GRAPHCLOCK host_tier per layer bs1 on the host)",
        "ON" if fused else "off", "silu_and_mul + the cache3 zero are ONE launch per layer" if fused else "silu_and_mul and cache3.zero_() as two launches",
        "1" if act_zero_on() else "0", ", legacy 1029 form" if legacy else "", ACT_BUILDS["fused"], ACT_BUILDS["two_op"])


def act_state() -> str:
    """For the FORMHP-MOE-LEAN self-test line: ``act_fuse=on|off`` (switch) and the builds by form."""
    return f"act_fuse={'on' if act_zero_on() else 'off'} act_builds=fused:{ACT_BUILDS['fused']}/two_op:{ACT_BUILDS['two_op']}"


def act_zero_fusable(cache1: torch.Tensor, cache3: torch.Tensor) -> bool:
    """The fused silu_and_mul + cache3 zero is valid when cache1 and cache3 are views of ONE buffer starting at the same address (the lean chain's
    ``intermediate_cache13`` layout) and the dtype is a 16-bit float."""
    return (_HAS_TRITON and cache1.dtype in (torch.bfloat16, torch.float16) and cache1.dtype == cache3.dtype
            and cache1.is_contiguous() and cache3.is_contiguous() and cache1.data_ptr() == cache3.data_ptr()
            and cache1.untyped_storage().data_ptr() == cache3.untyped_storage().data_ptr())


def launch_act_zero(cache1: torch.Tensor, cache2: torch.Tensor, cache3: torch.Tensor) -> None:
    """``cache2 = silu(cache1[:, :N]) * cache1[:, N:]`` and ``cache3 = 0`` in one launch (see :func:`_act_zero_kernel`); ``cache1`` [R, 2N],
    ``cache2`` [R, N], ``cache3`` [R * topk, K] viewed as the first ``cache3.numel()`` elements of cache1's buffer. Host-static grid, no sync."""
    R, G = int(cache1.shape[0]), int(cache1.shape[1])
    N = G // 2
    ZN = int(cache3.numel())
    BZ = 1024
    tail = max(0, ZN - R * G)
    grid = (R + (tail + BZ - 1) // BZ,)
    BN = 1
    while BN < min(N, 1024):
        BN *= 2
    _act_zero_kernel[grid](cache1, cache2, R, N, G, ZN, BN=BN, BZ=BZ, num_warps=4)


def epilog_reference(c3: torch.Tensor, ids: torch.Tensor, scale: float, add: Optional[torch.Tensor] = None,
                     out_f32: bool = False) -> torch.Tensor:
    """The chain the epilog replaces, in torch: zeroed dead rows, the moe_sum_reduce arithmetic, then (host) ``.to(float32) + add.to(float32)``."""
    c = torch.where((ids >= 0).unsqueeze(-1), c3, torch.zeros_like(c3))
    acc = torch.zeros(c3.shape[0], c3.shape[2], dtype=torch.float32)
    for k in range(c3.shape[1]):
        acc += c[:, k].float()
    acc *= torch.tensor(float(scale), dtype=torch.float32)
    y = acc.to(torch.bfloat16)
    if not out_f32:
        return y
    z = y.to(torch.float32)
    return z if add is None else z + add.to(torch.float32)


AddSrc = Union[None, torch.Tensor, Callable[[], Optional[torch.Tensor]]]


def lean_marlin_moe(hidden_states: torch.Tensor, arena: Any, ids_local: torch.Tensor, topk_weights: torch.Tensor, *, num_experts: int,
                    out_fp32: bool = False, add: AddSrc = None, routed_scaling_factor: Optional[float] = None,
                    workspace: Optional[torch.Tensor] = None,
                    capturing: Optional[Callable[[], bool]] = None, legacy: bool = False) -> torch.Tensor:
    """``fused_marlin_moe_impl`` for the Form B ``filtered`` call of ANY Marlin expert format (is_ep, silu gated, no bias; the arena's
    zero points / act_order permutation / code width / fp8 go to the GEMMs as the old chain passes them: :func:`chain_words`), with the
    three changes of the module docstring. ``topk_weights`` must already be masked (+0.0 on -1 lanes) -- the caller's promise. ``add`` (host):
    the shared expert, a tensor or a thunk evaluated AFTER GEMM2 (the window's side-stream join + stamp go there); needs ``out_fp32``.
    Returns bf16 [M, K] (``out_fp32`` False) or fp32 [M, K] = ``bf16(sum) -> fp32 (+ add -> fp32)``."""
    from flliper.srt.layers.moe import fused_moe_triton as _pkg
    from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as _fm

    M, K = hidden_states.shape
    w1, w2 = arena.w13, arena.w2
    num_bits, is_fp8, words = chain_words(arena)
    assert hidden_states.shape[1] == w1.shape[1] * 16, "Hidden size mismatch w1"
    assert hidden_states.shape[1] == w2.shape[2] // (num_bits // 2), "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    E = w1.shape[0]
    N = w2.shape[1] * 16
    topk = ids_local.shape[1]
    gemm1_n = 2 * N
    # M block size: fused_marlin_moe_impl's selection, verbatim
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break
    global_num_experts = int(num_experts) if int(num_experts) != -1 else E
    # formhp-p3-1107: the SAME align as the old chain (fused_marlin_moe): the in-tree sgl align (~5 us). The deterministic lane-order drop-in
    # (formhp-detalign-1031: one Triton program, 15 us at bs1, +70 us a layer at bs6 on a 3080) is removed -- determinism is not a goal
    from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(ids_local, block_size_m, global_num_experts)
    st = _STAMP  # formhp-peerchain-1029: the peer split's stage stamps (None outside a stamped peer layer's capture)
    if st is not None:
        st("align")

    private = _fm.marlin_private_workspace_on()  # Task #49 probe: a fresh zeroed workspace per call, captured or not
    if private:
        workspace = None
    cap = capturing if capturing is not None else _capturing
    if workspace is None:
        sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
        if not private and cap():
            workspace = capture_workspace(hidden_states.device, sms)
        else:  # eager: today's fresh zeroed buffer, same size (and the captured calls' buffer made before any capture needs it)
            if not private:
                capture_workspace(hidden_states.device, sms)
            size = min((max(2 * N, K) // 64) * (sorted_token_ids.size(0) // block_size_m), sms * 4)
            workspace = torch.zeros(size, dtype=torch.int, device=hidden_states.device, requires_grad=False)

    w1_zeros, w2_zeros = words.get("w1_zeros"), words.get("w2_zeros")
    scalar_type1 = _fm.get_scalar_type(num_bits, w1_zeros is not None, arena.s13, getattr(arena, "gs13", None), is_fp8)
    scalar_type2 = _fm.get_scalar_type(num_bits, w2_zeros is not None, arena.s2, getattr(arena, "gs2", None), is_fp8)
    # formhp-peeroom-1029: a peer prefill window's caches come out of its held scratch (formhp_peer_scratch); None = as before
    from flliper.srt.layers.moe.formhp_peer_scratch import take_caches as _take_caches

    _held = _take_caches(M * topk * max(gemm1_n, K), M * topk * N, hidden_states.dtype, hidden_states.device)
    if _held is not None:
        intermediate_cache13, intermediate_cache2 = _held[0], _held[1].view(M * topk, N)
    else:
        intermediate_cache2 = torch.empty((M * topk, N), device=hidden_states.device, dtype=hidden_states.dtype)
        intermediate_cache13 = torch.empty((M * topk * max(gemm1_n, K),), device=hidden_states.device, dtype=hidden_states.dtype)
    intermediate_cache1 = intermediate_cache13[: M * topk * gemm1_n].view(-1, gemm1_n)
    intermediate_cache3 = intermediate_cache13[: M * topk * K].view(-1, K)

    mxfp4 = _is_mxfp4(arena, num_bits, words)
    use_atomic_add = _fm.marlin_use_atomic_add(hidden_states.device, mxfp4)

    intermediate_cache1 = _fm.moe_wna16_marlin_gemm(
        hidden_states, intermediate_cache1, w1, None, arena.s13, getattr(arena, "gs13", None), w1_zeros, words.get("g_idx1"),
        words.get("sort_indices1"), workspace, sorted_token_ids, expert_ids,
        num_tokens_post_padded, topk_weights, moe_block_size=block_size_m, top_k=topk, mul_topk_weights=False, is_ep=True,
        b_q_type=scalar_type1, size_m=M, size_n=gemm1_n, size_k=K, is_k_full=True, use_atomic_add=use_atomic_add,
        use_fp32_reduce=True, is_zp_float=False)
    if st is not None:
        st("gemm1")
    fused_act = (not legacy) and act_zero_fusable(intermediate_cache1, intermediate_cache3) and act_zero_on()
    _say_act_once(fused_act, legacy)
    if fused_act:
        # formhp-p3-1107: silu_and_mul + the cache3 zero below in ONE launch (the zero follows the reads inside each program)
        launch_act_zero(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2, intermediate_cache3)
    else:
        _fm.silu_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    if not legacy and not fused_act:
        # formhp-moelean-fix-1029: the 1029 lean chain dropped this zero_ and let the epilog re-read ``ids_local`` to skip the -1 lanes --
        # correct only while EVERY lane with id >= 0 has its cache3 row written by GEMM2 in this launch AND ``ids_local`` still holds
        # the same ids when the epilog runs; cache3 is a view of cache13, whose first rows GEMM1 has just filled (cache1 aliases it), so
        # a lane read but not written adds a GEMM1 activation row (finite garbage). formb183's '!!!!' was traced to another fault (the
        # shared expert's gate block reused across streams, qwen2_moe ``_forward_shared_experts`` / formhp-sharedside-fix-1029, which
        # the lean chain's moe_align buffers happened to overwrite with -1 = NaN); this restore keeps the lean chain independent of
        # both assumptions anyway: the old chain's contract -- cache3 zeroed AFTER gemm1 / silu (they share the arena) and BEFORE gemm2
        # (fused_marlin_moe.py ``if is_ep: intermediate_cache3.zero_()``), the epilog sums every lane like moe_sum_reduce. Bits:
        # unchanged against the old chain. The captured self-test's capture-diag line says whether the 1029 form ever differs.
        intermediate_cache3.zero_()
    if st is not None:
        st("act")
    intermediate_cache3 = _fm.moe_wna16_marlin_gemm(
        intermediate_cache2, intermediate_cache3, w2, None, arena.s2, getattr(arena, "gs2", None), w2_zeros, words.get("g_idx2"),
        words.get("sort_indices2"), workspace, sorted_token_ids, expert_ids,
        num_tokens_post_padded, topk_weights, moe_block_size=block_size_m, top_k=1, mul_topk_weights=True, is_ep=True,
        b_q_type=scalar_type2, size_m=M * topk, size_n=K, size_k=N, is_k_full=True, use_atomic_add=use_atomic_add,
        use_fp32_reduce=True, is_zp_float=False).view(-1, topk, K)
    if st is not None:
        st("gemm2")

    a = add() if callable(add) else add
    if a is not None and not out_fp32:
        raise ValueError("FORMHP-MOE-LEAN: an add needs out_fp32 (the host total)")
    if a is not None and (tuple(a.shape) != (M, K) or not a.is_contiguous()):
        a = a.reshape(M, K).contiguous()
    out = torch.empty((M, K), dtype=torch.float32 if out_fp32 else hidden_states.dtype, device=hidden_states.device)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    launch_epilog(intermediate_cache3, ids_local, out, scale, a, mask_ids=legacy)
    if st is not None:
        st("epilog")
    return out
