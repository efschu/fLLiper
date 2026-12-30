# SPDX-License-Identifier: Apache-2.0
"""The writers of K/V rows as int8 codes with an FP16 scale per 64 values (``srt/formhp_kvint8.py``: the format, its reference in torch, and the callers' side of these kernels). After Basalt's ``kv_q8.cu``
(jesdga95/basalt, MIT)."""
import triton
import triton.language as tl


@triton.jit
def _codes_of(x, D: tl.constexpr, G: tl.constexpr):
    """``x``: a head's D = 64 G values in FP32 -> (int8 codes, G FP16 scales): Basalt's kv_q8 recipe, value for value ``formhp_kvint8.quantize_rows``."""
    xg = tl.reshape(x, (G, 64))
    amax = tl.max(tl.abs(xg), axis=1)
    sc = tl.math.div_rn(amax, 127.0)  # IEEE division: div.full.f32 can differ by one code at .5 ties from Basalt / torch
    s16 = tl.where(sc > 65504.0, 65504.0, sc).to(tl.float16)  # review 36 F5: saturate at the fp16 maximum, as the torch reference does
    sf = s16.to(tl.float32)
    sfd = tl.reshape(tl.broadcast_to(sf[:, None], (G, 64)), (D,))
    ok = sfd > 0.0
    q = tl.where(ok, tl.math.div_rn(x, tl.where(ok, sfd, 1.0)), 0.0)
    # rint: round half to even (Basalt's __float2int_rn)
    f = tl.floor(q)
    dlt = q - f
    odd = f - 2.0 * tl.floor(f * 0.5)
    r = tl.where(dlt > 0.5, f + 1.0, tl.where(dlt < 0.5, f, tl.where(odd == 0.0, f, f + 1.0)))
    r = tl.minimum(tl.maximum(r, -127.0), 127.0)
    return r.to(tl.int8), s16


@triton.jit
def quant_store(x_ptr, buf8_ptr, buf16_ptr, loc_ptr, sx_n, sx_h, ROW8: tl.constexpr, ROW16: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, G: tl.constexpr):
    """Row n of ``x`` into the packed row ``loc[n]``; a program a head."""
    n = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    slot = tl.load(loc_ptr + n).to(tl.int64)
    offs = tl.arange(0, D)
    codes, s16 = _codes_of(tl.load(x_ptr + n * sx_n + h * sx_h + offs).to(tl.float32), D, G)
    tl.store(buf8_ptr + slot * ROW8 + h * D + offs, codes)
    tl.store(buf16_ptr + slot * ROW16 + (H * D) // 2 + h * G + tl.arange(0, G), s16)


@triton.jit
def quant_store_committed(k_ptr, v_ptr, k8_ptr, v8_ptr, k16_ptr, v16_ptr, k_off_ptr, v_off_ptr, loc_ptr, len_ptr, sk_l, sv_l, block, bs, bound,
                          ROW8: tl.constexpr, ROW16: tl.constexpr, H: tl.constexpr, D: tl.constexpr, G: tl.constexpr):
    """v100-1224 (FORMHP-DRAFT-CELLS): a draft round's rows, K and V of every layer in one launch. Program 0 runs over layer x session, 1 over the session's rows, 2 over the heads; a row past the session's
    committed ones is not touched. ``sk_l`` / ``sv_l``: values from one layer's rows to the next one's."""
    pid = tl.program_id(0)
    layer = (pid // bs).to(tl.int64)
    row = (pid % bs) * block + tl.program_id(1)
    h = tl.program_id(2)
    if tl.program_id(1) >= tl.load(len_ptr + pid % bs):
        return
    slot = tl.load(loc_ptr + row).to(tl.int64)
    tl.device_assert((slot >= 0) & (slot < bound), "formhp_kvint8 quant_store_committed: loc out of range")
    src = row.to(tl.int64) * (H * D) + h * D + tl.arange(0, D)
    k_off, v_off = tl.load(k_off_ptr + layer), tl.load(v_off_ptr + layer)
    k_codes, k_s16 = _codes_of(tl.load(k_ptr + layer * sk_l + src).to(tl.float32), D, G)
    v_codes, v_s16 = _codes_of(tl.load(v_ptr + layer * sv_l + src).to(tl.float32), D, G)
    to8, to16 = slot * ROW8 + h * D + tl.arange(0, D), slot * ROW16 + (H * D) // 2 + h * G + tl.arange(0, G)
    tl.store(k8_ptr + k_off + to8, k_codes)
    tl.store(v8_ptr + v_off + to8, v_codes)
    tl.store(k16_ptr + k_off // 2 + to16, k_s16)
    tl.store(v16_ptr + v_off // 2 + to16, v_s16)
