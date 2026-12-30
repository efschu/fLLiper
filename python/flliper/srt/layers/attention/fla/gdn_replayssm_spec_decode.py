# SPDX-License-Identifier: Apache-2.0
"""ReplaySSM speculative-decode verify kernel for GDN (Gated DeltaNet).

Ported from the vLLM ReplaySSM reference implementation
(github.com/Johnny-Liou/ReplaySSM, commit ``3c85112``,
``vllm/model_executor/layers/fla/ops/gdn_replayssm_spec_decode.py``) and the Dao
AI Lab ReplaySSM blog (dao-lab.ai/blog/2026/replayssm). Part B of fLLiper RFC
#28511.

Adapted to fLLiper's GDN verify path: the recurrent intermediate-state snapshot
(full ``[V, K]`` state written per draft token to ``intermediate_ssm``) is
replaced by a per-slot **circular cache** of the last ``L`` committed steps'
``(d, k, g)`` records plus a frozen checkpoint ``h0``. The verify output for the
whole draft window is reconstructed *output-only* (never materialising the state)
via the chunked delta-rule ``(I + A)^{-1}`` UT-transform, and the full state is
flushed back only every ``L`` committed tokens. Rejected drafts roll back by a
pointer move on the cursors -- no state write-back.

Compact materialization keeps the update vector and normalized key as high/low
activation-dtype parts. The commit kernel reconstructs both parts before the
update reaches the recurrent checkpoint, while the scalar decay stays fp32.
For output reconstruction, a fp32 checkpoint keeps the pre-existing fp32/TF32
dot operands; a 16-bit checkpoint uses the activation tensor-core path plus the
normalized-key residual terms. ``DOT_PRECISION`` remains selectable for
ablations.

Differences from the vLLM reference:
  * fLLiper passes **split** ``q`` / ``k`` / ``v`` tensors (already split + post
    causal-conv1d in the GDN backend) rather than a packed ``mixed_qkv``.
  * State / cache layouts and ``(I + A)^{-1}`` math are unchanged
    (fLLiper ``ssm_states`` is ``[slots, HV, V, K]`` with ``K`` contiguous, which
    matches the reference checkpoint exactly).

Fork port (27B ReplaySSM slice S1): taken verbatim from upstream main
(flliper/kernels/ops/attention/fla/gdn_replayssm_spec_decode.py, chain #28695 ->
#32692 -> #36970 -> #35544) to this line's fla path; only the fla.utils import
moved. Upstream wires the GDN route to the EAGLE/MTP commit only and refuses
DFLASH/DSPARK for non-KDA models -- this line's DFLASH commit wiring is its own
(later slices), pinned by the recurrent-equivalence tests of S1/S3. S4 adds one
fork change inside the compact commit: lanes past the accepted history are
zeroed after their load, so garbage ring memory (TMS restore) cannot reach the
checkpoint.

Linear-chain only: the intra-window interaction uses a strictly-lower causal
mask, so this kernel is valid only for linear draft chains
(``speculative_eagle_topk <= 1``, i.e. MTP / frozen-KV-MTP). Tree verify
(topk > 1), KDA, and NPU/CPU fall back to the recurrent verify kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flliper.srt.layers.attention.fla.utils import is_tf32_supported
from flliper.srt.utils import is_gfx95_supported

_IS_GFX95 = is_gfx95_supported()


# formhp-gdnfuse-1029 (FORMHP-GDN-CORE-GNORM): the 1-pass gated RMSNorm's row-sum tree, reproduced op for op (layers/gdn_out_fused.py)
from flliper.srt.layers.gdn_out_fused import _row_ssq_1pass  # noqa: E402


@triton.jit
def _gnorm_epilogue(
    o,
    gn_z,
    gn_w,
    gn_y,
    gn_cnt,
    bos,
    spec_len,
    i_n,
    i_hv,
    gn_eps,
    stride_o_t: tl.constexpr,
    stride_gz_t: tl.constexpr,
    stride_gy_t: tl.constexpr,
    HV: tl.constexpr,
    V: tl.constexpr,
    BS: tl.constexpr,
    NV: tl.constexpr,
    GN_SWISH: tl.constexpr,
    GN_GPU_TREE: tl.constexpr,
):
    """formhp-gdnfuse-1029: ``y = gnorm(o, z)`` of one (request, value head) -- the gated RMSNorm the GDN block ran as its own kernel
    (``layernorm_gated._layer_norm_fwd_1pass_kernel``, norm before gate, no bias, one group = one head), run by the LAST of the head's NV
    V-tile programs once all of them stored their tile of ``o``: arrival counter per (request, head), ``tl.debug_barrier`` before the
    acq_rel atomic, the tiles read back through L2 (``.cg``), the counter reset by the folder (a CUDA graph replays it from 0).

    Bit-identical to the pair: ``o`` is read back as the bf16 the 1-pass kernel loads; then its ops in its order -- x fp32,
    var = sum(x * x) / V (on the card the 1-pass kernel's in-lane fma chain + 16-lane butterfly, ``_row_ssq_1pass``; interpreted, numpy's
    sum as the interpreted 1-pass kernel), rstd = rsqrt(var + eps), x * rstd, * w, * (z * sigmoid(z)) or * sigmoid(z), rounded to y's dtype
    as the 1-pass kernel stores it."""
    last = True
    if NV > 1:
        tl.debug_barrier()
        arrived = tl.atomic_add(gn_cnt + i_n * HV + i_hv, 1)
        last = arrived == NV - 1
    if last:
        o_s = tl.arange(0, BS)
        mask_s = o_s < spec_len
        o_s_safe = tl.where(mask_s, o_s, 0)
        cols = tl.arange(0, V)
        mask = mask_s[:, None] & (cols[None, :] < V)
        x = tl.load(
            o + (bos + o_s_safe[:, None]) * stride_o_t + i_hv * V + cols[None, :],
            mask=mask,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        if GN_GPU_TREE:
            ssq = _row_ssq_1pass(o + bos * stride_o_t + i_hv * V, stride_o_t, o_s, mask_s, BS, True)
        else:
            xbar = tl.where(mask, x, 0.0)
            ssq = tl.sum(xbar * xbar, axis=1)
        var = ssq / V
        rstd = tl.rsqrt(var + gn_eps)
        w = tl.load(gn_w + cols).to(tl.float32)
        x_hat = x * rstd[:, None]
        y = x_hat * w[None, :]
        z = tl.load(
            gn_z + (bos + o_s_safe[:, None]) * stride_gz_t + i_hv * V + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if GN_SWISH:
            y *= z * tl.sigmoid(z)
        else:
            y *= tl.sigmoid(z)
        tl.store(
            gn_y + (bos + o_s_safe[:, None]) * stride_gy_t + i_hv * V + cols[None, :],
            y.to(gn_y.dtype.element_ty),
            mask=mask,
        )
        if NV > 1:
            tl.store(gn_cnt + i_n * HV + i_hv, 0)


@triton.jit
def _fold_in(cx, cpool, bos, state_idx, u, ch, ok, KW: tl.constexpr, stride_cx_t: tl.constexpr, stride_cp_s: tl.constexpr,
             stride_cp_c: tl.constexpr, stride_cp_k: tl.constexpr):
    """formhp-gdnconvfold-1101: the conv input at window token ``u`` of channel ``ch``: the packed pre-conv row ``bos + u`` for ``u >= 0``,
    the pool's conv window (slot ``state_idx``, position ``u + KW - 1``) for ``u < 0`` -- exactly the values causal_conv1d_update's STEP 1
    registers (col0 .. col{KW-2}) and its token loads hold at that step."""
    from_x = u >= 0
    xv = tl.load(cx + (bos + tl.where(from_x, u, 0)) * stride_cx_t + ch, mask=ok & from_x, other=0.0)
    wv = tl.load(cpool + state_idx * stride_cp_s + ch * stride_cp_c + (u + (KW - 1)) * stride_cp_k, mask=ok & (u < 0), other=0.0)
    return tl.where(from_x, xv, wv)


@triton.jit
def _fold_conv_tile(cx, cpool, cw, cbias, bos, state_idx, tok, ch, ok, KW: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr,
                    stride_cx_t: tl.constexpr, stride_cp_s: tl.constexpr, stride_cp_c: tl.constexpr, stride_cp_k: tl.constexpr,
                    stride_cw_c: tl.constexpr, stride_cw_k: tl.constexpr):
    """formhp-gdnconvfold-1101 (FORMHP-GDN-CONV-FOLD): causal_conv1d_update's value for (window token ``tok``, channel ``ch``) -- the same op
    sequence per element as its STEP 3 / 5: fp32 accumulator from the bias, the KW taps in order j = 0 .. KW-1 (``acc += x_tap * w_j``, the
    product in the activation dtype as the kernel's), SiLU ``acc / (1 + exp(-acc))`` -- returned in fp32 BEFORE the store's cast (the caller casts to
    the activation dtype, which is what the conv kernel's store did before the verify kernel loaded the value back)."""
    ch = tl.broadcast_to(ch, ok.shape)
    tok = tl.broadcast_to(tok, ok.shape)
    if HAS_BIAS:
        acc = tl.load(cbias + ch, mask=ok, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros(ok.shape, dtype=tl.float32)
    for j in tl.static_range(KW):
        xin = _fold_in(cx, cpool, bos, state_idx, tok - (KW - 1) + j, ch, ok, KW, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k)
        wj = tl.load(cw + ch * stride_cw_c + j * stride_cw_k, mask=ok, other=0.0)
        acc += xin * wj
    if SILU:
        acc = acc / (1 + tl.exp(-acc))
    return acc


@triton.jit
def _fold_win_store(cx, cpool, cinter, bos, state_idx, row, tok, ch, ok, KW: tl.constexpr, stride_cx_t: tl.constexpr,
                    stride_cp_s: tl.constexpr, stride_cp_c: tl.constexpr, stride_cp_k: tl.constexpr, stride_ci_r: tl.constexpr,
                    stride_ci_s: tl.constexpr, stride_ci_c: tl.constexpr, stride_ci_k: tl.constexpr):
    """formhp-gdnconvfold-1101: the intermediate conv window after consuming window token ``tok`` -- slot k holds the input at ``tok - (KW-2) + k``
    (causal_conv1d_update's SAVE_INTERMEDIATE stores col0 .. col{KW-2} after each token), layout [row, step, channel, slot]."""
    ch = tl.broadcast_to(ch, ok.shape)
    tok = tl.broadcast_to(tok, ok.shape)
    for kslot in tl.static_range(KW - 1):
        val = _fold_in(cx, cpool, bos, state_idx, tok - (KW - 2) + kslot, ch, ok, KW, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k)
        tl.store(cinter + row * stride_ci_r + tok * stride_ci_s + ch * stride_ci_c + kslot * stride_ci_k, val, mask=ok)


@triton.jit
def gdn_replayssm_spec_circular_kernel(
    q,  # [total_tokens, H, K]
    k,  # [total_tokens, H, K]
    v,  # [total_tokens, HV, V]
    a,  # [total_tokens, HV]
    b,  # [total_tokens, HV]
    A_log,  # [HV] fp32
    dt_bias,  # [HV] fp32
    o,  # [total_tokens, HV, V]  preallocated output
    h0,  # [num_slots, HV, V, K]  checkpoint (read-only in verify)
    d_cache,  # [num_slots, HV, L, V]  chunked deltas (output reconstruction only)
    k_cache,  # [num_slots, H, L, K]  L2-normalized keys (output reconstruction only)
    g_cache,  # [num_slots, HV, L]  fp32
    rawv_cache,  # exact raw v or compact D low part
    rawk_cache,  # exact raw k or normalized-K low part
    beta_cache,  # fp32 beta for exact replay
    query_start_loc,  # [B+1] int  packed cu_seqlens
    ssm_state_indices,  # [B] int  physical block per request
    replay_indices,  # [B] int  active request slot per request
    write_pos,  # [num_replay_slots] int32
    cache_base,  # [num_replay_slots] int32
    is_flush_flags,  # [num_replay_slots] int8
    scale,
    stride_q_t: tl.constexpr,  # per-token stride of q (= H*K)
    stride_k_t: tl.constexpr,  # per-token stride of k (= H*K)
    stride_v_t: tl.constexpr,  # per-token stride of v (= HV*V)
    stride_a_t: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_o_t: tl.constexpr,  # per-token stride of o (= HV*V)
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    BKT: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    STATE_FP32: tl.constexpr,
    STORE_EXACT_RAW: tl.constexpr,
    STORE_D_RESIDUAL: tl.constexpr,
    STORE_K_RESIDUAL: tl.constexpr,
    IS_FLUSH: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    # formhp-gdnfuse-1029: the gated RMSNorm epilogue (None / False = the kernel as it was)
    gn_z=None,  # [total_tokens, HV, V] gate (row stride stride_gz_t)
    gn_w=None,  # [V] norm weight
    gn_y=None,  # [total_tokens, HV, V] normed output
    gn_cnt=None,  # [>= B * HV] int32 arrival counters, 0 between launches
    gn_eps=None,
    stride_gz_t: tl.constexpr = 0,
    stride_gy_t: tl.constexpr = 0,
    NV: tl.constexpr = 1,
    FUSE_GNORM: tl.constexpr = False,
    GN_SWISH: tl.constexpr = True,
    GN_GPU_TREE: tl.constexpr = True,
    # formhp-gdnconvfold-1101 (FORMHP-GDN-CONV-FOLD): the verify's causal conv folded into this kernel's loads. q / k / v are then the PRE-conv
    # views (only their dtype and head geometry are read); ``cv_x`` is the packed pre-conv [total_tokens, dim] (unit column stride), ``cv_pool``
    # the conv window pool [slots, dim, KW-1] read at ``ssm_state_indices`` (never written), ``cv_inter`` the intermediate windows
    # [rows, steps, dim, KW-1] this kernel writes for its own channels. None / False = the kernel as it was.
    cv_x=None,
    cv_pool=None,
    cv_w=None,
    cv_bias=None,
    cv_rows=None,
    cv_inter=None,
    # formhp-gdnfoldnorm-1101: the norm pass's round trip -- q / k scratch views laid out like the reference's post-conv q / k (row stride
    # passed at RUN time like stride_q_t / stride_k_t, so the reload gets the loaded tile's divisibility, hence its layout and sum order)
    cv_sq=None,
    cv_sk=None,
    stride_cs_t=0,
    stride_cx_t: tl.constexpr = 0,
    stride_cp_s: tl.constexpr = 0,
    stride_cp_c: tl.constexpr = 0,
    stride_cp_k: tl.constexpr = 0,
    stride_cw_c: tl.constexpr = 0,
    stride_cw_k: tl.constexpr = 0,
    stride_ci_r: tl.constexpr = 0,
    stride_ci_s: tl.constexpr = 0,
    stride_ci_c: tl.constexpr = 0,
    stride_ci_k: tl.constexpr = 0,
    stride_crows: tl.constexpr = 0,
    FUSE_CONV: tl.constexpr = False,
    CV_W: tl.constexpr = 4,
    CV_HAS_BIAS: tl.constexpr = False,
    CV_SILU: tl.constexpr = True,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    o_v = i_v * BV + tl.arange(0, BV)
    o_s = tl.arange(0, BS)
    o_c = tl.arange(0, BC)
    mask_v = o_v < V

    # --- per-request packed window ---
    bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
    spec_len = eos - bos  # full window length
    # Clamp the token index for padding lanes (o_s >= spec_len, which exist when
    # BS = max(bs_min, npow2(max_spec_len)) > spec_len) so masked loads/stores
    # never form out-of-bounds token addresses into the packed varlen buffers.
    # mask_s still zeroes the *values* of those lanes, so this is numerically a
    # no-op -- it only keeps the computed pointers in-bounds.
    mask_s = o_s < spec_len
    o_s_safe = tl.where(mask_s, o_s, 0)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)

    # output pointer (packed): token (bos + o_s), value-head i_hv, dim o_v
    p_o = o + (bos + o_s_safe[:, None]) * stride_o_t + i_hv * V + o_v[None, :]

    if IS_FLUSH:
        if state_idx <= NULL_BLOCK_ID:
            return
        b_is_flush = tl.load(is_flush_flags + replay_idx) != 0
        if not b_is_flush:
            return
    else:
        if state_idx <= NULL_BLOCK_ID:
            full_mask = (o_s < spec_len)[:, None] & mask_v[None, :]
            tl.store(
                p_o,
                tl.zeros([BS, BV], dtype=tl.float32).to(p_o.dtype.element_ty),
                mask=full_mask,
            )
            if FUSE_GNORM:
                # the pair normalises the padded rows' zeros too: same rows, same bits
                _gnorm_epilogue(o, gn_z, gn_w, gn_y, gn_cnt, bos, spec_len, i_n, i_hv, gn_eps, stride_o_t, stride_gz_t,
                                stride_gy_t, HV, V, BS, NV, GN_SWISH, GN_GPU_TREE)
            return
        b_is_flush = tl.load(is_flush_flags + replay_idx) != 0
        if b_is_flush:
            if FUSE_GNORM:
                _gnorm_epilogue(o, gn_z, gn_w, gn_y, gn_cnt, bos, spec_len, i_n, i_hv, gn_eps, stride_o_t, stride_gz_t,
                                stride_gy_t, HV, V, BS, NV, GN_SWISH, GN_GPU_TREE)
            return

    b_write_pos = tl.load(write_pos + replay_idx).to(tl.int64)
    b_cache_base = tl.load(cache_base + replay_idx).to(tl.int32)

    out_mask = mask_s[:, None] & mask_v[None, :]

    b_wp_i = b_write_pos.to(tl.int32)
    cache_valid = o_c < b_write_pos

    # CIRCULAR physical slots (addresses only; masks/cumsums stay logical).
    phys_c = (b_cache_base + o_c) & (MAX_CACHE_LEN - 1)  # [BC] history
    phys_spec = (b_cache_base + b_wp_i + o_s) & (MAX_CACHE_LEN - 1)  # [BS] spec

    # ------------------------------------------------------------------
    # Block 0: gates / beta / local cumsum + committed-history replay decay.
    # ------------------------------------------------------------------
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    a_s = tl.load(a + (bos + o_s_safe) * stride_a_t + i_hv, mask=mask_s, other=0.0).to(
        tl.float32
    )
    b_s = tl.load(b + (bos + o_s_safe) * stride_b_t + i_hv, mask=mask_s, other=0.0).to(
        tl.float32
    )
    x = a_s + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_s = tl.where(mask_s, -tl.exp(A_log_val) * softplus_x, 0.0)
    # Explicit sigmoid expression (NOT tl.sigmoid): bitwise clone of
    # fused_sigmoid_gating_delta_rule_update_kernel's beta so the fp32 value
    # stored to beta_cache is exactly what the recurrent baseline would compute.
    beta_s = tl.where(mask_s, 1.0 / (1.0 + tl.exp(-b_s)), 0.0)
    G_s = tl.cumsum(g_s, axis=0)
    expG_s = tl.exp(G_s)

    if not IS_FLUSH:
        # Committed-history replay decay from cached g (history loads -> phys_c).
        # Output reconstruction only. On flush steps the history is folded into
        # the checkpoint by the exact-fold kernel (launched first), so none of
        # this is needed there.
        p_g_main = g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c
        b_g_all = tl.load(p_g_main, mask=cache_valid, other=0.0).to(tl.float32)
        b_g_prefix = tl.cumsum(b_g_all, axis=0)
        b_g_total = tl.sum(b_g_all, axis=0)
        b_replay_decay = tl.where(cache_valid, tl.exp(b_g_total - b_g_prefix), 0.0)
        b_total_decay = tl.exp(b_g_total)

        p_d_main = d_cache + (
            replay_idx * stride_d_slot
            + (i_hv * MAX_CACHE_LEN + phys_c[None, :]) * V
            + o_v[:, None]
        )
        b_d_all = tl.load(
            p_d_main, mask=mask_v[:, None] & cache_valid[None, :], other=0.0
        ).to(tl.float32)
        b_d_scaled_fp32 = b_d_all * b_replay_decay[None, :]
        if STATE_FP32:
            # Preserve the pre-existing fp32-checkpoint path: these dots use
            # fp32 operands with DOT_PRECISION (TF32 by default).
            b_d_scaled = b_d_scaled_fp32
        else:
            b_d_scaled = b_d_scaled_fp32.to(d_cache.dtype.element_ty)

    if USE_QK_L2NORM_IN_KERNEL:
        qnorm_acc = tl.zeros([BS], dtype=tl.float32)
        knorm_acc = tl.zeros([BS], dtype=tl.float32)
        for kk in range(NK):
            o_kt = kk * BKT + tl.arange(0, BKT)
            mask_kt = o_kt < K
            ld = mask_s[:, None] & mask_kt[None, :]
            if FUSE_CONV:
                # the conv value as the verify kernel used to load it: SiLU in fp32, stored in the activation dtype, loaded back
                qn = _fold_conv_tile(cv_x, cv_pool, cv_w, cv_bias, bos, state_idx, o_s[:, None], i_h * K + o_kt[None, :], ld, CV_W,
                                     CV_HAS_BIAS, CV_SILU, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_cw_c, stride_cw_k)
                qn = tl.where(ld, qn.to(q.dtype.element_ty).to(tl.float32), 0.0)
                knn = _fold_conv_tile(cv_x, cv_pool, cv_w, cv_bias, bos, state_idx, o_s[:, None], H * K + i_h * K + o_kt[None, :], ld,
                                      CV_W, CV_HAS_BIAS, CV_SILU, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_cw_c,
                                      stride_cw_k)
                knn = tl.where(ld, knn.to(k.dtype.element_ty).to(tl.float32), 0.0)
                # formhp-gdnfoldnorm-1101: every boot since the fold failed the self-test on "rows=1: the raw k cache differs" (o / d / k /
                # g / raw v bit-equal). Cause (TTGIR sm_120, CPU): the computed tile reaches the tl.sum below in #blocked<sizePerThread
                # [1,1], order [0,1]> (the pool's channel stride KW-1 is not contiguous), the loaded one in <[1,8], order [1,0]> -- another
                # summation order, k_rnorm one fp32 ulp off, visible only in the sub-bf16 residual. The values (bf16-exact) go through the
                # scratch and come back with the reference's own load expression: same layout, same order, same bits. Other programs write
                # the same values to the same places (benign).
                tl.store(cv_sq + (bos + o_s[:, None]) * stride_cs_t + i_h * K + o_kt[None, :], qn.to(q.dtype.element_ty), mask=ld)
                tl.store(cv_sk + (bos + o_s[:, None]) * stride_cs_t + i_h * K + o_kt[None, :], knn.to(k.dtype.element_ty), mask=ld)
                tl.debug_barrier()
                qn = tl.load(
                    cv_sq + (bos + o_s_safe[:, None]) * stride_cs_t + i_h * K + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
                knn = tl.load(
                    cv_sk + (bos + o_s_safe[:, None]) * stride_cs_t + i_h * K + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
            else:
                qn = tl.load(
                    q + (bos + o_s_safe[:, None]) * stride_q_t + i_h * K + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
                knn = tl.load(
                    k + (bos + o_s_safe[:, None]) * stride_k_t + i_h * K + o_kt[None, :],
                    mask=ld,
                    other=0.0,
                ).to(tl.float32)
            qnorm_acc += tl.sum(qn * qn, axis=1)
            knorm_acc += tl.sum(knn * knn, axis=1)
        q_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(qnorm_acc + 1e-6), 0.0)
        k_rnorm = tl.where(mask_s, 1.0 / tl.sqrt(knorm_acc + 1e-6), 0.0)
    else:
        q_rnorm = tl.where(mask_s, 1.0, 0.0)
        k_rnorm = tl.where(mask_s, 1.0, 0.0)

    # ------------------------------------------------------------------
    # K-Tiled Fused Projection and Intra-Spec Matrices (+ flush)
    # ------------------------------------------------------------------
    hw_q = tl.zeros([BV, BS], dtype=tl.float32)
    hw_k = tl.zeros([BV, BS], dtype=tl.float32)
    if not IS_FLUSH:
        scores_q = tl.zeros([BC, BS], dtype=tl.float32)
        scores_k = tl.zeros([BC, BS], dtype=tl.float32)
    kk_mat = tl.zeros([BS, BS], dtype=tl.float32)
    kq_mat = tl.zeros([BS, BS], dtype=tl.float32)

    write_k = (i_v == 0) and (i_hv == i_h * (HV // H))

    for kk in range(NK):
        o_kt = kk * BKT + tl.arange(0, BKT)
        mask_kt = o_kt < K
        # NOTE: do NOT mask the token (o_s) dimension on these loads. With the
        # o_s_safe clamp the padding-row addresses are in-bounds (they read
        # token `bos`), and `q_rnorm`/`k_rnorm` are already 0 on padding rows
        # (line above), so the multiply below zeroes them. Masking the token
        # dimension here instead leaves the tl.dot shared-memory staging of the
        # padding rows uninitialised -- on this Triton/MMA path that stale
        # staging leaks into the *valid* output columns (manifests at
        # spec_len=2). Loading the full (token-unmasked) tile keeps staging
        # fully written; the result is numerically identical.
        if FUSE_CONV:
            # token dimension unmasked as below (padding rows read window token 0, zeroed by q_rnorm / k_rnorm); channels masked
            ldc = tl.broadcast_to(mask_kt[None, :], [BS, BKT])
            q_tile = _fold_conv_tile(cv_x, cv_pool, cv_w, cv_bias, bos, state_idx, o_s_safe[:, None], i_h * K + o_kt[None, :], ldc, CV_W,
                                     CV_HAS_BIAS, CV_SILU, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_cw_c, stride_cw_k)
            q_tile = tl.where(ldc, q_tile.to(q.dtype.element_ty).to(tl.float32), 0.0)
            k_tile = _fold_conv_tile(cv_x, cv_pool, cv_w, cv_bias, bos, state_idx, o_s_safe[:, None], H * K + i_h * K + o_kt[None, :], ldc,
                                     CV_W, CV_HAS_BIAS, CV_SILU, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_cw_c,
                                     stride_cw_k)
            k_tile = tl.where(ldc, k_tile.to(k.dtype.element_ty).to(tl.float32), 0.0)
        else:
            q_tile = tl.load(
                q + (bos + o_s_safe[:, None]) * stride_q_t + i_h * K + o_kt[None, :],
                mask=mask_kt[None, :],
                other=0.0,
            ).to(tl.float32)
            k_tile = tl.load(
                k + (bos + o_s_safe[:, None]) * stride_k_t + i_h * K + o_kt[None, :],
                mask=mask_kt[None, :],
                other=0.0,
            ).to(tl.float32)
        k_raw_tile = k_tile
        q_precise = q_tile * (q_rnorm * scale)[:, None]
        k_precise = k_tile * k_rnorm[:, None]
        k_store_tile = k_precise.to(k_cache.dtype.element_ty)
        k_residual_tile = (k_precise - k_store_tile.to(tl.float32)).to(
            k.dtype.element_ty
        )
        if STATE_FP32:
            # Do not lower the fp32-checkpoint output path to activation dtype.
            q_tile = q_precise
            k_tile = k_precise
        else:
            q_tile = q_precise.to(q.dtype.element_ty)
            k_tile = k_store_tile

        p_h0 = (
            h0
            + state_idx * stride_state_slot
            + i_hv * V * K
            + o_v[:, None] * K
            + o_kt[None, :]
        )
        sc_tile = tl.load(p_h0, mask=mask_v[:, None] & mask_kt[None, :], other=0.0)

        qT = tl.trans(q_tile)
        kT = tl.trans(k_tile)
        kk_mat += tl.dot(k_tile, kT, input_precision=DOT_PRECISION)
        kq_mat += tl.dot(k_tile, qT, input_precision=DOT_PRECISION)
        if STORE_K_RESIDUAL and not STATE_FP32:
            k_residual_T = tl.trans(k_residual_tile)
            kk_mat += tl.dot(k_tile, k_residual_T, input_precision=DOT_PRECISION)
            kk_mat += tl.dot(k_residual_tile, kT, input_precision=DOT_PRECISION)
            kk_mat += tl.dot(
                k_residual_tile, k_residual_T, input_precision=DOT_PRECISION
            )
            kq_mat += tl.dot(k_residual_tile, qT, input_precision=DOT_PRECISION)

        # Checkpoint projection. On flush steps the exact-fold kernel (launched
        # first) has already folded the committed history into h0, so this is
        # the whole non-window contribution and no d-fold happens here anymore.
        if STATE_FP32:
            sc_tile = sc_tile.to(tl.float32)
            hw_q += tl.dot(sc_tile, qT, input_precision=DOT_PRECISION)
            hw_k += tl.dot(sc_tile, kT, input_precision=DOT_PRECISION)
        else:
            sc_tile = sc_tile.to(k_tile.dtype)
            hw_q += tl.dot(sc_tile, qT)
            hw_k += tl.dot(sc_tile, kT)
            if STORE_K_RESIDUAL:
                hw_k += tl.dot(sc_tile, k_residual_T)

        if not IS_FLUSH:
            # cached-key history load -> phys_c (output reconstruction only)
            p_k = k_cache + (
                replay_idx * stride_k_slot
                + (i_h * MAX_CACHE_LEN + phys_c[:, None]) * K
                + o_kt[None, :]
            )
            khist_tile = tl.load(
                p_k, mask=cache_valid[:, None] & mask_kt[None, :], other=0.0
            )
            if STATE_FP32:
                khist_tile = khist_tile.to(tl.float32)
            else:
                khist_tile = khist_tile.to(k_cache.dtype.element_ty)
            scores_q += tl.dot(khist_tile, qT, input_precision=DOT_PRECISION)
            scores_k += tl.dot(khist_tile, kT, input_precision=DOT_PRECISION)

        if write_k:
            if FUSE_CONV:
                # the intermediate conv windows of this head's q and k channels (one program per k head writes them)
                cv_row = tl.load(cv_rows + i_n * stride_crows).to(tl.int64)
                ldw = mask_s[:, None] & mask_kt[None, :]
                _fold_win_store(cv_x, cv_pool, cv_inter, bos, state_idx, cv_row, o_s[:, None], i_h * K + o_kt[None, :], ldw, CV_W,
                                stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_ci_r, stride_ci_s, stride_ci_c, stride_ci_k)
                _fold_win_store(cv_x, cv_pool, cv_inter, bos, state_idx, cv_row, o_s[:, None], H * K + i_h * K + o_kt[None, :], ldw,
                                CV_W, stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_ci_r, stride_ci_s, stride_ci_c,
                                stride_ci_k)
            spec_kt_mask = (
                mask_s[:, None]
                & mask_kt[None, :]
                & ((b_write_pos + o_s[:, None]) < MAX_CACHE_LEN)
            )
            if STORE_EXACT_RAW or STORE_K_RESIDUAL:
                p_cur_rawk = rawk_cache + (
                    replay_idx * stride_rawk_slot
                    + (i_h * MAX_CACHE_LEN + phys_spec[:, None]) * K
                    + o_kt[None, :]
                )
                if STORE_EXACT_RAW:
                    tl.store(
                        p_cur_rawk,
                        k_raw_tile.to(p_cur_rawk.dtype.element_ty),
                        mask=spec_kt_mask,
                    )
                else:
                    tl.store(p_cur_rawk, k_residual_tile, mask=spec_kt_mask)
            # normalized spec key store -> phys_spec (circular)
            p_cur_k = k_cache + (
                replay_idx * stride_k_slot
                + (i_h * MAX_CACHE_LEN + phys_spec[:, None]) * K
                + o_kt[None, :]
            )
            tl.store(
                p_cur_k,
                k_store_tile,
                mask=spec_kt_mask,
            )

    if not IS_FLUSH:
        hw_q = b_total_decay * hw_q + tl.dot(
            b_d_scaled, scores_q.to(b_d_scaled.dtype), input_precision=DOT_PRECISION
        )
        hw_k = b_total_decay * hw_k + tl.dot(
            b_d_scaled, scores_k.to(b_d_scaled.dtype), input_precision=DOT_PRECISION
        )

    # ------------------------------------------------------------------
    # strictly-lower A and T = (I + A)^{-1}.
    # ------------------------------------------------------------------
    lower = (o_s[:, None] > o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
    diff_ij = G_s[:, None] - G_s[None, :]
    A_mat = tl.where(lower, beta_s[:, None] * tl.exp(diff_ij) * kk_mat, 0.0)

    b_Ai = -A_mat
    for ii in range(2, BS):
        row = tl.sum(tl.where((o_s == ii)[:, None], -A_mat, 0.0), axis=0)
        row = tl.where(o_s < ii, row, 0.0)
        row = row + tl.sum(row[:, None] * b_Ai, axis=0)
        b_Ai = tl.where((o_s == ii)[:, None], row, b_Ai)
    T_mat = b_Ai + (o_s[:, None] == o_s[None, :]).to(tl.float32)

    # ------------------------------------------------------------------
    # R and D_spec = R @ T^T.
    # ------------------------------------------------------------------
    if FUSE_CONV:
        ldv = mask_v[:, None] & mask_s[None, :]
        v_ch = 2 * H * K + i_hv * V + o_v[:, None]
        v_tile = _fold_conv_tile(cv_x, cv_pool, cv_w, cv_bias, bos, state_idx, o_s[None, :], v_ch, ldv, CV_W, CV_HAS_BIAS, CV_SILU,
                                 stride_cx_t, stride_cp_s, stride_cp_c, stride_cp_k, stride_cw_c, stride_cw_k)
        v_tile = tl.where(ldv, v_tile.to(v.dtype.element_ty).to(tl.float32), 0.0)
        cv_row_v = tl.load(cv_rows + i_n * stride_crows).to(tl.int64)
        _fold_win_store(cv_x, cv_pool, cv_inter, bos, state_idx, cv_row_v, o_s[None, :], v_ch, ldv, CV_W, stride_cx_t, stride_cp_s,
                        stride_cp_c, stride_cp_k, stride_ci_r, stride_ci_s, stride_ci_c, stride_ci_k)
    else:
        p_v = v + (bos + o_s_safe[None, :]) * stride_v_t + i_hv * V + o_v[:, None]
        v_tile = tl.load(p_v, mask=mask_v[:, None] & mask_s[None, :], other=0.0).to(
            tl.float32
        )
    R_mat = beta_s[None, :] * (v_tile - expG_s[None, :] * hw_k)
    D_spec = tl.zeros([BV, BS], dtype=tl.float32)
    for j in tl.static_range(BS):
        Rj = tl.sum(tl.where((o_s == j)[None, :], R_mat, 0.0), axis=1)
        Tj = tl.sum(tl.where((o_s == j)[None, :], T_mat, 0.0), axis=1)
        D_spec += Rj[:, None] * Tj[None, :]

    # ------------------------------------------------------------------
    # outputs.
    # ------------------------------------------------------------------
    causalF = (o_s[:, None] <= o_s[None, :]) & mask_s[:, None] & mask_s[None, :]
    diff_ji = G_s[None, :] - G_s[:, None]
    F_mat = tl.where(causalF, tl.exp(diff_ji) * kq_mat, 0.0)
    DF = tl.zeros([BV, BS], dtype=tl.float32)
    for j in tl.static_range(BS):
        Dj = tl.sum(tl.where((o_s == j)[None, :], D_spec, 0.0), axis=1)
        Fj = tl.sum(tl.where((o_s == j)[:, None], F_mat, 0.0), axis=0)
        DF += Dj[:, None] * Fj[None, :]
    O_tile = expG_s[None, :] * hw_q + DF

    tl.store(p_o, tl.trans(O_tile).to(p_o.dtype.element_ty), mask=out_mask)

    # ------------------------------------------------------------------
    # write speculative d / raw-v / g / beta at circular positions (phys_spec).
    # ------------------------------------------------------------------
    spec_pos = b_write_pos + o_s
    spec_store_mask = mask_s & (spec_pos < MAX_CACHE_LEN)
    p_cur_d = d_cache + (
        replay_idx * stride_d_slot
        + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
        + o_v[:, None]
    )
    d_hi = D_spec.to(p_cur_d.dtype.element_ty)
    tl.store(
        p_cur_d,
        d_hi,
        mask=mask_v[:, None] & spec_store_mask[None, :],
    )
    if STORE_EXACT_RAW or STORE_D_RESIDUAL:
        p_cur_v = rawv_cache + (
            replay_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys_spec[None, :]) * V
            + o_v[:, None]
        )
        if STORE_EXACT_RAW:
            tl.store(
                p_cur_v,
                v_tile.to(p_cur_v.dtype.element_ty),
                mask=mask_v[:, None] & spec_store_mask[None, :],
            )
        else:
            tl.store(
                p_cur_v,
                (D_spec - d_hi.to(tl.float32)).to(p_cur_v.dtype.element_ty),
                mask=mask_v[:, None] & spec_store_mask[None, :],
            )
    if i_v == 0:
        p_cur_g = (
            g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_spec
        )
        tl.store(p_cur_g, g_s, mask=spec_store_mask)
        if STORE_EXACT_RAW:
            p_cur_beta = (
                beta_cache
                + replay_idx * stride_beta_slot
                + i_hv * MAX_CACHE_LEN
                + phys_spec
            )
            tl.store(p_cur_beta, beta_s, mask=spec_store_mask)
    if FUSE_GNORM:
        _gnorm_epilogue(o, gn_z, gn_w, gn_y, gn_cnt, bos, spec_len, i_n, i_hv, gn_eps, stride_o_t, stride_gz_t,
                        stride_gy_t, HV, V, BS, NV, GN_SWISH, GN_GPU_TREE)


@triton.jit
def gdn_replayssm_exact_fold_kernel(
    h0,  # [num_slots, HV, V, K]  fp32 checkpoint (in-place)
    rawv_cache,  # [num_slots, HV, L, V]  raw v
    rawk_cache,  # [num_slots, H, L, K]  raw pre-norm k
    g_cache,  # [num_slots, HV, L]  fp32
    beta_cache,  # [num_slots, HV, L]  fp32
    ssm_state_indices,  # [B] int  physical block per request
    replay_indices,  # [B] int active request slot per request
    write_pos,
    cache_base,
    is_flush_flags,
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Closed-loop exact fold: sequentially replay the committed ring window
    into the fp32 checkpoint on flush rows.

    BITWISE CLONE of ``fused_sigmoid_gating_delta_rule_update_kernel``'s state
    recurrence (fused_sigmoid_gating_recurrent.py) -- same [BK, BV] register
    tile with the K axis as rows, same 1-D full-K reductions, the same
    division-form L2 norm with eps inside the sqrt, and the same
    decay -> delta -> rank-1-update op order. Given identical inputs the
    committed state matches the recurrent baseline bit-for-bit, which is the
    whole point: do NOT "optimize" this into tl.dot / reciprocal-multiply /
    reordered expressions, and keep the launch config (BV=32, num_warps=1)
    identical to the recurrent kernel so the reduction trees agree.

    Replaces the previous open-loop d-fold, whose per-flush error (chunked
    (I+A)^{-1} cancellation + d-storage quantization) fed forward across
    flushes undamped and grew with generation length.
    """
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    if tl.load(is_flush_flags + replay_idx) == 0:
        return
    b_write_pos = tl.load(write_pos + replay_idx).to(tl.int32)
    if b_write_pos <= 0:
        return
    b_cache_base = tl.load(cache_base + replay_idx).to(tl.int32)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # [BK, BV] tile, K rows / V columns -- the recurrent kernel's layout
    # (memory offset v * K + k, K contiguous).
    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for t in range(0, b_write_pos):
        phys = ((b_cache_base + t) & (MAX_CACHE_LEN - 1)).to(tl.int64)
        b_k = tl.load(
            rawk_cache
            + replay_idx * stride_rawk_slot
            + (i_h * MAX_CACHE_LEN + phys) * K
            + o_k,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        b_v = tl.load(
            rawv_cache
            + replay_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys) * V
            + o_v,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
        b_g = tl.load(
            g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)
        b_beta = tl.load(
            beta_cache + replay_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)

        # --- verbatim recurrent update (see the clone note above) ---
        if USE_QK_L2NORM_IN_KERNEL:
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

    tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


@triton.jit
def gdn_replayssm_circular_commit_kernel(
    h0,  # [num_layers, num_slots, HV, V, K]
    rawv_cache,  # [num_layers, num_slots, HV, L, V]
    rawk_cache,  # [num_layers, num_slots, H, L, K]
    g_cache,  # [num_layers, num_slots, HV, L]
    beta_cache,  # [num_layers, num_slots, HV, L]
    ssm_state_indices,  # [B]
    write_pos,  # [num_slots], already advanced by the accepted length
    cache_base,  # [num_slots]
    is_flush_flags,  # [num_slots]
    accept_lens,  # [B]
    mamba_track_indices,  # [B]
    mamba_steps_to_track,  # [B]
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_beta_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
):
    """Materialize circular history only at capacity or radix-track boundaries."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hvl = tl.program_id(2)
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_history = tl.load(write_pos + state_idx).to(tl.int32)
    fold_active = tl.load(is_flush_flags + state_idx) != 0

    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
        has_track = (track_idx > NULL_BLOCK_ID) & (track_step >= 0)
        n_accepted = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
        previous_history = n_history - n_accepted
        track_pos = previous_history + track_step + 1
    else:
        track_idx = NULL_BLOCK_ID
        has_track = False
        track_pos = 0

    if (not fold_active) and (not has_track):
        return
    replay_len = tl.maximum(tl.where(fold_active, n_history, 0), track_pos)
    if replay_len <= 0:
        return

    h0 = h0 + i_layer * stride_state_layer
    rawv_cache = rawv_cache + i_layer * stride_rawv_layer
    rawk_cache = rawk_cache + i_layer * stride_rawk_layer
    g_cache = g_cache + i_layer * stride_g_layer
    beta_cache = beta_cache + i_layer * stride_beta_layer
    base = tl.load(cache_base + state_idx).to(tl.int32)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]
    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    for t in range(0, replay_len):
        phys = ((base + t) & (MAX_CACHE_LEN - 1)).to(tl.int64)
        b_k = tl.load(
            rawk_cache
            + state_idx * stride_rawk_slot
            + (i_h * MAX_CACHE_LEN + phys) * K
            + o_k,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        b_v = tl.load(
            rawv_cache
            + state_idx * stride_rawv_slot
            + (i_hv * MAX_CACHE_LEN + phys) * V
            + o_v,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
        b_g = tl.load(
            g_cache + state_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)
        b_beta = tl.load(
            beta_cache + state_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN + phys
        ).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        if HAS_TRACK:
            if has_track and (t + 1 == track_pos):
                tl.store(
                    h0
                    + track_idx * stride_state_slot
                    + i_hv * V * K
                    + o_v[None, :] * K
                    + o_k[:, None],
                    b_h.to(h0.dtype.element_ty),
                    mask=mask_h,
                )

    if fold_active:
        tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


@triton.jit
def gdn_replayssm_compact_commit_kernel(
    h0,
    d_cache,
    k_cache,
    g_cache,
    d_residual_cache,
    k_residual_cache,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    accept_lens,
    mamba_track_indices,
    mamba_steps_to_track,
    stride_state_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_d_residual_slot: tl.constexpr,
    stride_k_residual_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_d_layer: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_g_layer: tl.constexpr,
    stride_d_residual_layer: tl.constexpr,
    stride_k_residual_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Materialize the checkpoint directly from compact ReplaySSM D/K/G."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hvl = tl.program_id(2)
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    replay_idx = tl.load(replay_indices + i_n * stride_replay_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_history = tl.load(write_pos + replay_idx).to(tl.int32)
    fold_active = tl.load(is_flush_flags + replay_idx) != 0
    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
        has_track = (track_idx > NULL_BLOCK_ID) & (track_step >= 0)
        n_accepted = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
        track_len = n_history - n_accepted + track_step + 1
    else:
        track_idx = NULL_BLOCK_ID
        has_track = False
        track_len = 0
    if (not fold_active) and (not has_track):
        return

    h0 += i_layer * stride_state_layer
    d_cache += i_layer * stride_d_layer
    k_cache += i_layer * stride_k_layer
    g_cache += i_layer * stride_g_layer
    d_residual_cache += i_layer * stride_d_residual_layer
    k_residual_cache += i_layer * stride_k_residual_layer
    base = tl.load(cache_base + replay_idx).to(tl.int32)
    o_t = tl.arange(0, MAX_CACHE_LEN)
    phys = (base + o_t) & (MAX_CACHE_LEN - 1)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    old_state = tl.load(p_h0, mask=mask_v[None, :], other=0.0).to(tl.float32)
    keys = tl.load(
        k_cache
        + replay_idx * stride_k_slot
        + (i_h * MAX_CACHE_LEN + phys[:, None]) * K
        + o_k[None, :]
    )
    if HAS_RESIDUAL:
        key_residual = tl.load(
            k_residual_cache
            + replay_idx * stride_k_residual_slot
            + (i_h * MAX_CACHE_LEN + phys[:, None]) * K
            + o_k[None, :]
        )
    updates = tl.load(
        d_cache
        + replay_idx * stride_d_slot
        + (i_hv * MAX_CACHE_LEN + phys[:, None]) * V
        + o_v[None, :],
        mask=mask_v[None, :],
        other=0.0,
    ).to(tl.float32)
    if HAS_RESIDUAL:
        updates += tl.load(
            d_residual_cache
            + replay_idx * stride_d_residual_slot
            + (i_hv * MAX_CACHE_LEN + phys[:, None]) * V
            + o_v[None, :],
            mask=mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
    gates = tl.load(
        g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys
    ).to(tl.float32)
    # Fork (27B ReplaySSM S4): only lanes below n_history hold records this
    # commit may read (track_len <= n_history). The other lanes hold whatever
    # the memory held -- after a TMS restore of the pool region any bit
    # pattern, NaN/Inf included -- and the masked multiply below (x * 0) would
    # keep a NaN. A select after the (in-bounds, unmasked) load zeroes them
    # without masking the dot operands' loads (see the verify kernel's note on
    # masked dot staging); for finite data the result is bit-identical.
    lane_ok = o_t < n_history
    keys = tl.where(lane_ok[:, None], keys, tl.zeros_like(keys))
    if HAS_RESIDUAL:
        key_residual = tl.where(
            lane_ok[:, None], key_residual, tl.zeros_like(key_residual)
        )
    updates = tl.where(lane_ok[:, None], updates, 0.0)
    gates = tl.where(lane_ok, gates, 0.0)

    if fold_active:
        active_mask = o_t < n_history
        active_g = tl.where(active_mask, gates, 0.0)
        active_prefix = tl.cumsum(active_g, axis=0)
        active_total = tl.sum(active_g, axis=0)
        active_decay = tl.where(active_mask, tl.exp(active_total - active_prefix), 0.0)
        active_updates = updates * active_decay[:, None]
        active_hi = active_updates.to(k_cache.dtype.element_ty)
        active_lo = (active_updates - active_hi.to(tl.float32)).to(
            k_cache.dtype.element_ty
        )
        active_delta = tl.dot(tl.trans(keys), active_hi)
        active_delta += tl.dot(tl.trans(keys), active_lo)
        if HAS_RESIDUAL:
            active_delta += tl.dot(tl.trans(key_residual), active_hi)
            active_delta += tl.dot(tl.trans(key_residual), active_lo)
        tl.store(
            p_h0,
            (old_state * tl.exp(active_total) + active_delta).to(p_h0.dtype.element_ty),
            mask=mask_v[None, :],
        )

    if HAS_TRACK:
        if has_track:
            track_mask = o_t < track_len
            track_g = tl.where(track_mask, gates, 0.0)
            track_prefix = tl.cumsum(track_g, axis=0)
            track_total = tl.sum(track_g, axis=0)
            track_decay = tl.where(track_mask, tl.exp(track_total - track_prefix), 0.0)
            track_updates = updates * track_decay[:, None]
            track_hi = track_updates.to(k_cache.dtype.element_ty)
            track_lo = (track_updates - track_hi.to(tl.float32)).to(
                k_cache.dtype.element_ty
            )
            track_delta = tl.dot(tl.trans(keys), track_hi)
            track_delta += tl.dot(tl.trans(keys), track_lo)
            if HAS_RESIDUAL:
                track_delta += tl.dot(tl.trans(key_residual), track_hi)
                track_delta += tl.dot(tl.trans(key_residual), track_lo)
            tl.store(
                h0
                + track_idx * stride_state_slot
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None],
                (old_state * tl.exp(track_total) + track_delta).to(h0.dtype.element_ty),
                mask=mask_v[None, :],
            )


@triton.jit
def _finish_gdn_replayssm_circular_fold_kernel(
    write_pos,
    cache_base,
    is_flush,
    state_batch_indices,
    replay_indices,
    n_rows,
    stride_indices: tl.constexpr,
    stride_replay_indices: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    state_idx = tl.load(
        state_batch_indices + offs * stride_indices,
        mask=row_mask,
        other=NULL_BLOCK_ID,
    ).to(tl.int64)
    replay_idx = tl.load(
        replay_indices + offs * stride_replay_indices,
        mask=row_mask,
        other=0,
    ).to(tl.int64)
    valid = row_mask & (state_idx > NULL_BLOCK_ID)
    do_fold = tl.load(is_flush + replay_idx, mask=valid, other=0) != 0
    n_history = tl.load(write_pos + replay_idx, mask=valid, other=0).to(tl.int32)
    base = tl.load(cache_base + replay_idx, mask=valid, other=0).to(tl.int32)
    mask = valid & do_fold
    tl.store(
        cache_base + replay_idx,
        (base + n_history) & (MAX_CACHE_LEN - 1),
        mask=mask,
    )
    tl.store(write_pos + replay_idx, 0, mask=mask)
    tl.store(is_flush + replay_idx, 0, mask=mask)


@triton.jit
def _advance_gdn_spec_cursors_kernel(
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    num_accepted_ptr,
    replay_indices_ptr,
    n_rows,
    stride_replay_indices: tl.constexpr,
    stride_na: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    MAX_SPEC_LEN: tl.constexpr,
    CACHE_BUF_LEN: tl.constexpr,
    FOLD_EVERY_COMMIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    blk = tl.load(
        replay_indices_ptr + offs * stride_replay_indices,
        mask=row_mask,
        other=NULL_BLOCK_ID,
    ).to(tl.int64)
    valid = row_mask & (blk > NULL_BLOCK_ID)

    write_pos = tl.load(write_pos_ptr + blk, mask=valid, other=0).to(tl.int32)
    cache_base = tl.load(cache_base_ptr + blk, mask=valid, other=0).to(tl.int32)
    is_flush_cur = tl.load(is_flush_ptr + blk, mask=valid, other=0).to(tl.int32)
    num_acc = tl.load(num_accepted_ptr + offs * stride_na, mask=valid, other=0).to(
        tl.int32
    )

    total_commit = num_acc
    flush_now = (total_commit > 0) & (is_flush_cur != 0)

    new_base = tl.where(
        flush_now, (cache_base + write_pos) & (CACHE_BUF_LEN - 1), cache_base
    )
    new_wp = tl.where(is_flush_cur != 0, total_commit, write_pos + total_commit).to(
        tl.int32
    )
    # EARLY-FLUSH (margin = 2 * max_spec_len, strict '>'): flush one window early
    # so that on every verify step write_pos + spec_len <= max_cache_len holds,
    # i.e. the spec window NEVER overflows the circular cache. This is required
    # for e2e correctness: the proposer (n-gram / MTP) cannot be told to cap its
    # draft count, and the rejection sampler reads logits for EVERY window
    # position -- so an overflowing position would feed the sampler an
    # uninitialized-`out` garbage logit (emitting a wrong token) and desync the
    # committed state. The strict '>' uses the buffer exactly (max write_pos at a
    # flush step = max_cache_len - max_spec_len, zero headroom); usable committed
    # history is max_cache_len - 2*max_spec_len + 1; raise the cache length
    # for more. Config enforces max_cache_len >= 2 * max_spec_len.
    if FOLD_EVERY_COMMIT:
        next_is_flush = (new_wp > 0).to(tl.int8)
    else:
        next_is_flush = ((new_wp + 2 * MAX_SPEC_LEN) > MAX_CACHE_LEN).to(tl.int8)

    tl.store(write_pos_ptr + blk, new_wp, mask=valid)
    tl.store(cache_base_ptr + blk, new_base, mask=valid)
    tl.store(is_flush_ptr + blk, next_is_flush, mask=valid)


@triton.jit
def _reset_gdn_replayssm_spec_cursors_kernel(
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    do_reset_ptr,
    state_batch_indices_ptr,
    n_rows,
    stride_sbi: tl.constexpr,
    stride_reset: tl.constexpr,
    INIT_FLUSH: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    blk = tl.load(
        state_batch_indices_ptr + offs * stride_sbi, mask=row_mask, other=NULL_BLOCK_ID
    ).to(tl.int64)
    do_reset = tl.load(do_reset_ptr + offs * stride_reset, mask=row_mask, other=0).to(
        tl.int32
    )
    do = row_mask & (blk > NULL_BLOCK_ID) & (do_reset != 0)

    tl.store(write_pos_ptr + blk, tl.zeros_like(blk).to(tl.int32), mask=do)
    tl.store(cache_base_ptr + blk, tl.zeros_like(blk).to(tl.int32), mask=do)
    tl.store(
        is_flush_ptr + blk,
        tl.full([BLOCK], INIT_FLUSH, dtype=tl.int8),
        mask=do,
    )


# ---------------------------------------------------------------------------
# Python wrappers.
# ---------------------------------------------------------------------------
def _launch_gdn_spec(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    out,
    checkpoint_state,
    d_cache,
    k_cache,
    g_cache,
    rawv_cache,
    rawk_cache,
    beta_cache,
    query_start_loc,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    scale,
    max_cache_len,
    max_spec_len,
    use_qk_l2norm_in_kernel,
    is_flush_kernel,
    block_v,
    num_warps,
    num_stages,
    nk,
    bs_min,
    null_block_id,
    dot_precision,
    gnorm=None,
    conv=None,
):
    num_slots, HV, V, K = checkpoint_state.shape
    H = k.shape[1]
    B = query_start_loc.shape[0] - 1
    assert max_cache_len & (max_cache_len - 1) == 0, (
        "circular cache requires power-of-two max_cache_len"
    )
    assert d_cache.shape[2] == max_cache_len

    BK = triton.next_power_of_2(K)
    if triton.cdiv(K, BK) != 1:
        raise ValueError(f"only NK_global=1 supported (K={K}, BK={BK}).")
    if BK % nk != 0:
        raise ValueError(f"nk={nk} must divide BK={BK}.")
    BKT = BK // nk
    if BKT < 16:
        raise ValueError(f"BKT={BKT} must be >=16 for tl.dot.")
    BV = block_v if block_v is not None else min(triton.next_power_of_2(V), 64)
    BS = max(bs_min, triton.next_power_of_2(max_spec_len))
    BC = max(16, triton.next_power_of_2(max_cache_len))
    store_exact_raw = (
        rawv_cache is not None and rawk_cache is not None and beta_cache is not None
    )
    store_residual = (
        rawv_cache is not None and rawk_cache is not None and beta_cache is None
    )
    rawv_buf = rawv_cache if rawv_cache is not None else d_cache
    rawk_buf = rawk_cache if rawk_cache is not None else k_cache
    beta_buf = beta_cache if beta_cache is not None else g_cache

    grid = (triton.cdiv(V, BV), B, HV)
    gdn_replayssm_spec_circular_kernel[grid](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        rawv_buf,
        rawk_buf,
        beta_buf,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        scale,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        a.stride(0),
        b.stride(0),
        out.stride(0),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        rawv_buf.stride(0),
        rawk_buf.stride(0),
        beta_buf.stride(0),
        query_start_loc.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        BS=BS,
        BC=BC,
        NK=nk,
        BKT=BKT,
        MAX_CACHE_LEN=max_cache_len,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        STATE_FP32=checkpoint_state.dtype == torch.float32,
        STORE_EXACT_RAW=store_exact_raw,
        STORE_D_RESIDUAL=store_residual,
        STORE_K_RESIDUAL=store_residual,
        IS_FLUSH=is_flush_kernel,
        NULL_BLOCK_ID=null_block_id,
        DOT_PRECISION=dot_precision,
        num_warps=num_warps,
        num_stages=num_stages,
        **_gnorm_kwargs(gnorm, out, V, BV, is_flush_kernel),
        **_conv_kwargs(conv, q, k, v, is_flush_kernel, H, K, V),
    )


def _conv_kwargs(conv, q, k, v, is_flush_kernel, H, K, V) -> dict:
    """formhp-gdnconvfold-1101: the folded conv's kernel arguments (``conv`` = dict(x, pool, weight, bias, rows, inter); q / k / v are the
    pre-conv views), or none at all -- the kernel then specialises exactly as before (FUSE_CONV False, pointers constexpr None)."""
    if conv is None:
        return {}
    if is_flush_kernel:
        raise ValueError("the folded conv runs in the verify launch only")
    x, pool, w, bias, rows, inter = conv["x"], conv["pool"], conv["weight"], conv.get("bias"), conv["rows"], conv["inter"]
    kw = int(w.shape[1])
    dim = int(x.shape[1])
    if kw not in (3, 4) or int(pool.shape[2]) != kw - 1 or tuple(inter.shape[2:]) != (dim, kw - 1) or int(pool.shape[1]) != dim:
        raise ValueError(f"folded conv: width {kw}, pool {tuple(pool.shape)}, windows {tuple(inter.shape)}, x {tuple(x.shape)}")
    if dim != 2 * H * K + int(v.shape[1]) * V:
        raise ValueError(f"folded conv: dim {dim} is not q + k + v ({H} x {K} x 2 + {int(v.shape[1])} x {V})")
    if x.stride(1) != 1 or not (x.dtype == pool.dtype == w.dtype == inter.dtype == q.dtype == k.dtype == v.dtype) or (
            bias is not None and bias.dtype != x.dtype):
        raise ValueError("folded conv: x needs a unit column stride and one dtype for x / pool / weight / bias / windows / q / k / v")
    # formhp-gdnfoldnorm-1101: the norm pass's q / k scratch, [tokens, 2 H K] like the post-conv q / k of the reference (tokens x 8 KiB)
    scr = torch.empty((int(x.shape[0]), 2 * H * K), dtype=x.dtype, device=x.device)
    return dict(
        cv_sq=scr[:, :H * K], cv_sk=scr[:, H * K:], stride_cs_t=scr.stride(0),
        cv_x=x, cv_pool=pool, cv_w=w, cv_bias=bias, cv_rows=rows, cv_inter=inter,
        stride_cx_t=x.stride(0), stride_cp_s=pool.stride(0), stride_cp_c=pool.stride(1), stride_cp_k=pool.stride(2),
        stride_cw_c=w.stride(0), stride_cw_k=w.stride(1),
        stride_ci_r=inter.stride(0), stride_ci_s=inter.stride(1), stride_ci_c=inter.stride(2), stride_ci_k=inter.stride(3),
        stride_crows=rows.stride(0), FUSE_CONV=True, CV_W=kw, CV_HAS_BIAS=bias is not None, CV_SILU=bool(conv.get("silu", True)),
    )


def _gnorm_kwargs(gnorm, out, V, BV, is_flush_kernel) -> dict:
    """formhp-gdnfuse-1029: the gnorm epilogue's kernel arguments (``gdn_core_gnorm.prepare``'s dict), or none at all -- the kernel then
    specialises exactly as before (the epilogue's pointers are constexpr None, FUSE_GNORM False)."""
    if gnorm is None:
        return {}
    if is_flush_kernel:
        raise ValueError("the gnorm epilogue runs in the verify launch only")
    z, y = gnorm["z"], gnorm["y"]
    if tuple(y.shape) != tuple(out.shape) or z.shape != out.shape or z.stride(-1) != 1 or z.stride(-2) != V or not y.is_contiguous():
        raise ValueError(f"gnorm epilogue: z {tuple(z.shape)}/{z.stride()} y {tuple(y.shape)} vs out {tuple(out.shape)}")
    if out.stride(-1) != 1 or out.stride(-2) != V:
        raise ValueError(f"gnorm epilogue: out strides {out.stride()}")
    return dict(
        gn_z=z,
        gn_w=gnorm["weight"],
        gn_y=y,
        gn_cnt=gnorm["cnt"],
        gn_eps=float(gnorm["eps"]),
        stride_gz_t=z.stride(0),
        stride_gy_t=y.stride(0),
        NV=triton.cdiv(V, BV),
        FUSE_GNORM=True,
        GN_SWISH=bool(gnorm["swish"]),
        GN_GPU_TREE=bool(gnorm["gpu_tree"]),
    )


def _launch_gdn_exact_fold(
    checkpoint_state,
    rawv_cache,
    rawk_cache,
    g_cache,
    beta_cache,
    query_start_loc,
    ssm_state_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    max_cache_len,
    use_qk_l2norm_in_kernel,
    null_block_id,
    num_k_heads,
):
    """Launch the closed-loop exact fold (flush rows only; device-routed).

    Tiling clones the recurrent kernel exactly (full-K rows, BV = min(np2(V), 32)
    columns, num_warps=1, num_stages=3) so every reduction tree matches
    ``fused_sigmoid_gating_delta_rule_update`` and the folded checkpoint is
    bit-identical to the recurrent baseline's committed state.
    """
    num_slots, HV, V, K = checkpoint_state.shape
    B = query_start_loc.shape[0] - 1
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), B, HV)
    gdn_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        g_cache,
        beta_cache,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        g_cache.stride(0),
        beta_cache.stride(0),
        ssm_state_indices.stride(0),
        replay_indices.stride(0),
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        NULL_BLOCK_ID=null_block_id,
        num_warps=1,
        num_stages=3,
    )


def gdn_replayssm_spec_decode(
    q: torch.Tensor,  # [total_tokens, H, K]  post-conv
    k: torch.Tensor,  # [total_tokens, H, K]  post-conv
    v: torch.Tensor,  # [total_tokens, HV, V] post-conv
    a: torch.Tensor,  # [total_tokens, HV]
    b: torch.Tensor,  # [total_tokens, HV]
    A_log: torch.Tensor,  # [HV] fp32
    dt_bias: torch.Tensor,  # [HV] fp32
    checkpoint_state: torch.Tensor,  # [num_slots, HV, V, K]  fp32 (folded in-place)
    d_cache: torch.Tensor,  # [num_slots, HV, L, V]
    k_cache: torch.Tensor,  # [num_slots, H, L, K]
    g_cache: torch.Tensor,  # [num_slots, HV, L]  fp32
    rawv_cache: torch.Tensor | None,
    rawk_cache: torch.Tensor | None,
    beta_cache: torch.Tensor | None,
    out: torch.Tensor,  # [total_tokens, HV, V]  preallocated
    query_start_loc: torch.Tensor,  # [B+1] int
    ssm_state_indices: torch.Tensor,  # [B] int  physical block per request
    replay_indices: torch.Tensor,  # [B] int active request slot per request
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    block_v: int = 64,
    num_warps: int = 1,
    num_stages: int = 2,
    nk: int = 2,
    bs_min: int = 4,
    block_v_flush: int = 64,
    num_warps_flush: int = 1,
    num_stages_flush: int = 2,
    nk_flush: int = 2,
    launch_mode: str = "both",
    # Triton only accepts TF32 input precision on Ampere-or-newer NVIDIA GPUs.
    dot_precision: str = "tf32" if is_tf32_supported else "ieee",
    # formhp-gdnfuse-1029: the gated RMSNorm as the verify kernel's epilogue (layers/gdn_core_gnorm.prepare; None = no epilogue)
    gnorm: dict | None = None,
    # formhp-gdnconvfold-1101: the verify's causal conv as this kernel's prologue (layers/gdn_conv_fold; q / k / v are then the PRE-conv views)
    conv: dict | None = None,
    # formhp-gdncoretune-1101: take the launch shape (V tile, warps, stages) FORMHP-GDN-CORE-TUNE found bit-identical and faster for this
    # geometry, where the caller left the reference shape (the defaults); False = never
    tune: bool = True,
):
    """GDN cached speculative-decode on a CIRCULAR ring cache (split-qkv varlen).

    Three launches, all device-routed per row so the step stays CUDA-graph
    capturable:
      1. exact fold (flush rows): sequentially replay the committed ring window
         (raw v / raw k / g / beta) into the fp32 checkpoint, bit-identical to
         the recurrent baseline (closed loop -- no accumulating state error);
      2. verify (non-flush rows): chunked output from checkpoint + d/k history;
      3. flush-output (flush rows): chunked output from the freshly folded
         checkpoint (statically empty history).
    The circular history and cursors are request-keyed by ``replay_indices``;
    the checkpoint remains keyed by physical ``ssm_state_indices``.
    """
    if scale is None:
        scale = checkpoint_state.shape[-1] ** -0.5
    if gnorm is not None and launch_mode != "verify":
        raise ValueError(f"the gnorm epilogue needs launch_mode='verify' (got {launch_mode!r})")
    if conv is not None and launch_mode != "verify":
        raise ValueError(f"the folded conv needs launch_mode='verify' (got {launch_mode!r})")
    batch_size = query_start_loc.shape[0] - 1
    # At the Qwen3.5 MTP shape, one wide V tile avoids duplicating q/k and gate
    # work across two programs on gfx950.
    if (
        _IS_GFX95
        and batch_size >= 32
        and max_cache_len == 16
        and max_spec_len == 4
        and q.shape[-1] == 128
        and v.shape[-1] == 128
    ):
        block_v, num_stages = 128, 1
    if is_flush.dtype != torch.int8:
        is_flush = is_flush.to(torch.int8)
    if (tune and launch_mode == "verify" and not _IS_GFX95 and (block_v, num_warps, num_stages, nk) == (64, 1, 2, 2)
            and (q.is_cuda or q.device.type == "cpu")):
        from flliper.srt.layers import gdn_core_tune

        block_v, num_warps, num_stages = gdn_core_tune.resolve(dict(
            q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, checkpoint_state=checkpoint_state, d_cache=d_cache, k_cache=k_cache,
            g_cache=g_cache, rawv_cache=rawv_cache, rawk_cache=rawk_cache, query_start_loc=query_start_loc, max_cache_len=max_cache_len,
            max_spec_len=max_spec_len, null_block_id=null_block_id, dot_precision=dot_precision, gnorm=gnorm, conv=conv))

    if launch_mode in ("both", "flush"):
        if rawv_cache is None or rawk_cache is None or beta_cache is None:
            raise ValueError("raw replay buffers are required for exact-fold launch")
        # Must precede the flush-output launch: it reads the folded checkpoint.
        _launch_gdn_exact_fold(
            checkpoint_state,
            rawv_cache,
            rawk_cache,
            g_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            max_cache_len,
            use_qk_l2norm_in_kernel,
            null_block_id,
            k.shape[1],
        )
    if launch_mode in ("both", "verify"):
        _launch_gdn_spec(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            rawv_cache,
            rawk_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            scale,
            max_cache_len,
            max_spec_len,
            use_qk_l2norm_in_kernel,
            False,
            block_v,
            num_warps,
            num_stages,
            nk,
            bs_min,
            null_block_id,
            dot_precision,
            gnorm=gnorm,
            conv=conv,
        )
    if launch_mode in ("both", "flush"):
        _launch_gdn_spec(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            checkpoint_state,
            d_cache,
            k_cache,
            g_cache,
            rawv_cache,
            rawk_cache,
            beta_cache,
            query_start_loc,
            ssm_state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            scale,
            max_cache_len,
            max_spec_len,
            use_qk_l2norm_in_kernel,
            True,
            block_v_flush,
            num_warps_flush,
            num_stages_flush,
            nk_flush,
            bs_min,
            null_block_id,
            dot_precision,
        )
    return out


def commit_gdn_replayssm_spec(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    num_accepted: torch.Tensor,  # [n_rows] int  (already includes the bonus token)
    replay_indices: torch.Tensor,  # [n_rows] int active request row
    max_cache_len: int,
    max_spec_len: int,
    fold_every_commit: bool = False,
    cache_buf_len: int | None = None,
    null_block_id: int = 0,
):
    """Advance request-keyed cursors once per verify step (device-only)."""
    if cache_buf_len is None:
        cache_buf_len = max_cache_len
    n_rows = replay_indices.shape[0]
    BLOCK = triton.next_power_of_2(max(1, n_rows))
    _advance_gdn_spec_cursors_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        num_accepted,
        replay_indices,
        n_rows,
        stride_replay_indices=replay_indices.stride(0),
        stride_na=num_accepted.stride(0),
        MAX_CACHE_LEN=max_cache_len,
        MAX_SPEC_LEN=max_spec_len,
        CACHE_BUF_LEN=cache_buf_len,
        FOLD_EVERY_COMMIT=fold_every_commit,
        BLOCK=BLOCK,
        NULL_BLOCK_ID=null_block_id,
    )


def commit_gdn_replayssm_circular(
    *,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    d_residual_cache: torch.Tensor | None,
    k_residual_cache: torch.Tensor | None,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> None:
    """Materialize circular history only for capacity and track rows.

    ``write_pos`` must already include this step's accepted prefix. Capacity
    rows update their active checkpoint and reset the ring; track rows snapshot
    the exact state at the requested accepted step without disturbing the active
    checkpoint.
    """
    num_layers, _, HV, V, K = checkpoint_state.shape
    H = k_cache.shape[2]
    max_cache_len = d_cache.shape[-2]
    B = state_batch_indices.shape[0]
    has_residual = d_residual_cache is not None and k_residual_cache is not None
    d_residual_buf = d_residual_cache if has_residual else d_cache
    k_residual_buf = k_residual_cache if has_residual else k_cache
    BV = min(triton.next_power_of_2(V), 64)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_indices = mamba_track_indices
        track_steps = mamba_steps_to_track
        stride_track = track_indices.stride(0)
        stride_steps = track_steps.stride(0)
    else:
        track_indices = state_batch_indices
        track_steps = accept_lens
        stride_track = 0
        stride_steps = 0
    grid = (triton.cdiv(V, BV), B, HV * num_layers)
    gdn_replayssm_compact_commit_kernel[grid](
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        d_residual_buf,
        k_residual_buf,
        state_batch_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        track_indices,
        track_steps,
        checkpoint_state.stride(1),
        d_cache.stride(1),
        k_cache.stride(1),
        g_cache.stride(1),
        d_residual_buf.stride(1),
        k_residual_buf.stride(1),
        checkpoint_state.stride(0),
        d_cache.stride(0),
        k_cache.stride(0),
        g_cache.stride(0),
        d_residual_buf.stride(0),
        k_residual_buf.stride(0),
        state_batch_indices.stride(0),
        replay_indices.stride(0),
        accept_lens.stride(0),
        stride_track,
        stride_steps,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        HAS_RESIDUAL=has_residual,
        num_warps=4,
        num_stages=2,
    )
    finish_gdn_replayssm_fold(
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        state_batch_indices=state_batch_indices,
        replay_indices=replay_indices,
        max_cache_len=max_cache_len,
        null_block_id=null_block_id,
    )


def finish_gdn_replayssm_fold(
    *,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    max_cache_len: int,
    null_block_id: int = -1,
) -> None:
    """The cursors of the folded ring rows behind a fold (whichever kernel did it): the ring is empty, its next record follows the last folded one."""
    n_rows = state_batch_indices.shape[0]
    _finish_gdn_replayssm_circular_fold_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        state_batch_indices,
        replay_indices,
        n_rows,
        stride_indices=state_batch_indices.stride(0),
        stride_replay_indices=replay_indices.stride(0),
        MAX_CACHE_LEN=max_cache_len,
        BLOCK=triton.next_power_of_2(max(1, n_rows)),
        NULL_BLOCK_ID=null_block_id,
    )


def reset_gdn_replayssm_spec_cursors(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    do_reset: torch.Tensor,  # [n_rows] int/bool  1 for first-decode rows
    state_batch_indices: torch.Tensor,  # [n_rows] int
    max_cache_len: int,
    max_spec_len: int,
    null_block_id: int = 0,
):
    """Reset the cursors of first-decode rows (prefill->decode handoff)."""
    n_rows = state_batch_indices.shape[0]
    BLOCK = triton.next_power_of_2(max(1, n_rows))
    # Early-flush margin (2 * max_spec_len, strict '>'): mirror _advance_gdn_spec_cursors_kernel.
    init_flush = 1 if 2 * max_spec_len > max_cache_len else 0
    _reset_gdn_replayssm_spec_cursors_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        do_reset,
        state_batch_indices,
        n_rows,
        stride_sbi=state_batch_indices.stride(0),
        stride_reset=do_reset.stride(0),
        INIT_FLUSH=init_flush,
        BLOCK=BLOCK,
        NULL_BLOCK_ID=null_block_id,
    )
