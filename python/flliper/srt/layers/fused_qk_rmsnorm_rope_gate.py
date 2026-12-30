"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.

2D grid (T, num_q_heads + num_kv_heads) — each program handles one
(token, head) pair. Q programs also copy the gate slice.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flliper.srt.utils import cuda_sm_at_least, per_device_gate


@per_device_gate
def _pdl_supported(device_id: int) -> bool:
    """Is Programmatic Dependent Launch available ON THIS CARD? (NVIDIA sm90+.)

    PDL is a CUDA feature with no ROCm counterpart, so the question is asked
    in the NVIDIA namespace. The bare ``major >= 9`` this replaces was
    vendor-blind, and the namespaces collide: gfx942 reports ``(9, 4)`` and
    gfx950 ``(9, 5)``, so every CDNA3/CDNA4 card enabled PDL on a build that
    has none.

    Asked PER CARD and at launch time rather than once at import (same
    family as before): the module-level ``_ENABLE_PDL = _pdl_supported()`` this
    replaces probed device 0, so in a process holding parts of one model on
    two cards the second card was handed the first card's answer -- and PDL is
    a ``tl.constexpr`` baked into the compiled kernel, so a wrong True is a
    kernel the card cannot launch rather than a slow one.
    """
    return cuda_sm_at_least(9, device_id=device_id)


_BAD_POS_FLAGS = {}
_BAD_POS_SAID = [0]


def _bad_pos_flag(device: torch.device) -> torch.Tensor:
    """One int32 device counter per device, address fixed for the life of the process (a captured graph holds it): the kernel adds 1 for every
    (token, head) program that read a RoPE position outside the cache's rows."""
    key = (device.type, device.index)
    t = _BAD_POS_FLAGS.get(key)
    if t is None:
        t = _BAD_POS_FLAGS[key] = torch.zeros(1, dtype=torch.int32, device=device)
    return t


def _name_bad_positions(total: int, where: str) -> None:
    if total:
        _BAD_POS_SAID[0] += 1
        if _BAD_POS_SAID[0] <= 8:
            import logging

            logging.getLogger(__name__).error(
                "FORMHP-ROPE-BOUND %d (token, head) program(s) read a RoPE position outside the cos/sin cache rows (read as row 0 instead) -- %s: a position "
                "beyond the reservation or a junk padded position; n=%d", total, where or "since the last check", _BAD_POS_SAID[0],
            )


def take_bad_positions(reset: bool = True, where: str = "") -> int:
    """formhp-ropebound-1102: how many (token, head) programs read a RoPE position outside the cache since the last call, summed over the devices
    (a host read: syncs; call it at low-frequency points). Named in a ``FORMHP-ROPE-BOUND`` log line (first 8 occurrences), then counted only."""
    total = 0
    for flag in list(_BAD_POS_FLAGS.values()):
        n = int(flag.item())
        if n and reset:
            flag.zero_()
        total += n
    _name_bad_positions(total, where)
    return total


#: formhp-ropelazy-fix-1108: the one read in flight of ``poll_bad_positions`` -- a pinned host slot per flag and one event per flag device
_BAD_POS_ASYNC = {"pin": None, "events": None, "n": 0, "where": ""}


def poll_bad_positions(where: str = "") -> Optional[int]:
    """formhp-ropelazy-fix-1108 (review ropelazy-1108 / cxxselftest-1108 (3)): ``take_bad_positions`` WITHOUT the host sync. ``flag.item()`` at
    every 32nd prefill pass stalled the scheduler thread until the queued prefill chunk had run -- the next chunk could not be queued ahead
    (a prefill round hung on Python). Here: the flags are copied into a pinned host slot (``copy_(non_blocking=True)``) and zeroed in stream
    order, one event recorded behind them; the NEXT call reads the slot only when the event is done (``query()``, never a sync) and names
    the count as ``take_bad_positions`` does (window = the previous poll's). Returns the count read now, 0 when nothing was due, None while
    the previous read is still in flight (no new one is queued then). CPU flags (unit tests, no device) are read directly."""
    flags = list(_BAD_POS_FLAGS.values())
    if not flags:
        return 0
    if not all(f.is_cuda for f in flags):
        return take_bad_positions(where=where)
    st = _BAD_POS_ASYNC
    total = 0
    if st["events"] is not None:
        if not all(ev.query() for ev in st["events"]):
            return None
        total = int(st["pin"][: st["n"]].sum())
        st["events"] = None
        _name_bad_positions(total, f"{st['where'] or 'a check'} (read without a sync at the next one)")
    n = len(flags)
    pin = st["pin"]
    if pin is None or int(pin.numel()) < n:
        # capgate-1109: allocated once (the first poll, or when the flag count grew), reused after; a pinned alloc is capture-unsafe beside a recording
        from flliper.srt.formhp_capture_gate import gated_pin

        pin = st["pin"] = gated_pin(torch.zeros, max(n, 4), dtype=torch.int32, what="qk_gate.poll_bad_positions")
    events = []
    for i, flag in enumerate(flags):
        with torch.cuda.device(flag.device):
            pin[i : i + 1].copy_(flag, non_blocking=True)
            flag.zero_()          # stream order: after the copy read it; counts added later belong to the next window
            ev = torch.cuda.Event()
            ev.record()
            events.append(ev)
    st["events"], st["n"], st["where"] = events, n, where
    return total


def _enable_pdl(device: torch.device) -> bool:
    return _pdl_supported(device.index)


@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    cache_rows,
    bad_pos_ptr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    is_k = head >= NUM_Q_HEADS
    local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if is_k:
        in_base = k_ptr + token * stride_k_t + local_head * HEAD_DIM
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * stride_ko_t + local_head * HEAD_DIM
    else:
        if HAS_GATE:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * 2 * HEAD_DIM
        else:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * HEAD_DIM
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * stride_qo_t + local_head * HEAD_DIM

    # Full load -> RMSNorm variance
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < HEAD_DIM
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + EPS)
    x_norm = (x * inv_rms * (w + 1.0)).to(out_dtype).to(tl.float32)

    # Pass-through tail [rotary_dim, head_dim)
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= ROTARY_DIM)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # Reload rotary portion from L1 -> re-norm -> RoPE
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY
    xr1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    xr2 = tl.load(in_base + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    wr1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    xr1 = (xr1 * inv_rms * (wr1 + 1.0)).to(out_dtype).to(tl.float32)
    xr2 = (xr2 * inv_rms * (wr2 + 1.0)).to(out_dtype).to(tl.float32)

    # Upstream #34446: under mrope the positions are [3, T] (temporal, height,
    # width) and each rotary lane takes its row from the axis map. Reading only
    # ``positions_ptr + token`` (row 0) rotated every image token by its
    # temporal position alone -- right for text (t == h == w), wrong for vision.
    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0)
        pos = tl.load(
            positions_ptr + axis * stride_pos_axis + token, mask=rot_mask, other=0
        )
    else:
        pos = tl.load(positions_ptr + token)
    # formhp-ropebound-1102: a position outside the cache's rows is counted into the device flag (``take_bad_positions`` reads it, named in a log line) and
    # read as row 0 instead of an address past the cache. Counted, never silent. (FAB0 gpucore.726 was NOT this -- the position was 0 and the page
    # failed -- the bound closes the other half of the same load.)
    pos64 = pos.to(tl.int64)
    bad = (pos64 < 0) | (pos64 >= cache_rows)
    if MROPE:
        bad = bad & rot_mask
        n_bad = tl.sum(bad.to(tl.int32), axis=0)
    else:
        n_bad = bad.to(tl.int32)
    tl.atomic_add(bad_pos_ptr, 1, mask=n_bad > 0)
    pos = tl.where(bad, 0, pos)
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    tl.store(out_base + rot_offs, (xr1 * cos - xr2 * sin), mask=rot_mask)
    tl.store(out_base + HALF_ROTARY + rot_offs, (xr2 * cos + xr1 * sin), mask=rot_mask)

    # Gate copy (Q heads only)
    if HAS_GATE and not is_k:
        gate_in = in_base + HEAD_DIM
        gate_out = gate_out_ptr + token * stride_gate_t + local_head * HEAD_DIM
        g = tl.load(gate_in + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out + head_offs, g, mask=head_mask)

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused QK GemmaRMSNorm + NeoX RoPE + gate deinterleave.

    Args:
        q_gate: [T, num_q_heads * (1 + has_gate) * head_dim] — interleaved Q+Gate if has_gate
        k: [T, num_kv_heads * head_dim]
        q_weight, k_weight: [head_dim] — raw GemmaRMSNorm weights (kernel adds +1.0)
        cos_sin_cache: [max_seq_len, rotary_dim] — [cos..., sin...]
        positions: [T] token positions, or [3, T] mrope rows (temporal, height, width)
        mrope_axis_map: [rotary_dim // 2] — the axis owning each rotary lane, from
            MRotaryEmbedding
    """
    assert positions.dim() in (1, 2), f"want [T] or [3, T], got {positions.shape}"
    mrope = positions.dim() == 2
    assert mrope == (mrope_axis_map is not None), "mrope_axis_map needs [3, T]"
    if mrope:
        assert positions.shape[0] == 3 and positions.stride(1) == 1, (
            f"want [3, T] contiguous over T, got {positions.shape} "
            f"stride {positions.stride()}"
        )
        lanes = rotary_dim // 2
        assert mrope_axis_map.shape == (lanes,), f"want one axis per lane ({lanes})"
    T = q_gate.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    q_out = torch.empty(T, q_size, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, kv_size, dtype=k.dtype, device=k.device)
    gate_out = (
        torch.empty(T, num_q_heads, head_dim, dtype=q_gate.dtype, device=q_gate.device)
        if has_gate
        else q_out
    )

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)

    grid = (T, num_q_heads + num_kv_heads)
    _fused_qk_rmsnorm_rope_gate_kernel[grid](
        q_gate,
        k,
        q_out,
        k_out,
        gate_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        mrope_axis_map,
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_out.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        int(cos_sin_cache.shape[0]),
        _bad_pos_flag(q_gate.device),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        HEAD_BLOCK=head_block,
        ROT_HALF_BLOCK=rot_half_block,
        EPS=eps,
        FP16=q_gate.dtype == torch.float16,
        HAS_PASS=rotary_dim < head_dim,
        HAS_GATE=has_gate,
        MROPE=mrope,
        ENABLE_PDL=_enable_pdl(q_gate.device),
    )

    return q_out, k_out, gate_out if has_gate else None
