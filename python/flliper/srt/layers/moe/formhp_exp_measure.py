# SPDX-License-Identifier: Apache-2.0
"""Form B expert prefill: the two MEASUREMENT kernels of the arena switch (formhp-prec12-1030).

 W4A16 (Marlin) stays the default of every arena call; the two kernels
below run ONLY when FLLIPER_FORMHP_EXP_PREFILL_{5090,3080}_ARENA names them, and the microbench
(devtools/formhp_expprec_bench_1030.py) calls the very same functions.

    w4a4_cutlass  NVFP4 x NVFP4 on the FP4 tensor cores of the 5090 (sm_120): flashinfer ``cutlass_fused_moe`` (its sm_120 grouped
                  CUTLASS module, JIT-built by flashinfer at first use) over a per-wave Marlin -> native scratch
                  (``nvfp4_expert_layout_kernels.marlin_to_native_gpu``, bit-exact). The call recipe is the one of
                  ``formhp_host_prefill_arith.native_cutlass_moe`` (WP16). GEMM1's activation global scale is dynamic per call
                  (amax of the call's input / (448 x 6)); GEMM2's is static in cutlass_fused_moe and is calibrated once per arena
                  block from the exact SwiGLU output of a sample of real lookups (:func:`calibrate_in2`). 3080: refused (no FP4 TC).
    w4a8_marlin   int4 weights x int8 activations through the vendored vLLM Marlin W4A8 (H88-A kernels
                  ``moe_wna16_marlin_gemm_w4a8`` + ``gptq_marlin_repack_w4a8``, H88-B wrapper ``fused_marlin_moe_w4a8``; vLLM PR #24722,
                  Apache-2.0). That kernel has NO NVFP4-weight variant (vLLM ``marlin_utils_fp4.py``: "NVFP4 weight + INT8/FP8
                  activation is not supported"; its int8 kernels exist for uint4 / uint4b8 only, groups -1/32/64/128), so the wave's
                  experts are REQUANTISED: NVFP4 -> fp32 -> int4 g32 symmetric (uint4b8, ``marlin_w4a8_utils.quantize_weights_ref``
                  rule) -> repack. The error of this path therefore contains a weight requantisation the int8 chain does not have;
                  the bench reports it separately (``weight_rel_rms``). Runs on sm_120 and sm_86.

Both convert per call (the arena stays Marlin W4A16, nothing resident changes): a pipeline time includes the conversion, the bench
times kernel and conversion apart. Neither runs under CUDA-graph capture (the wave plan needs the call's expert set on the host).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-EXPMEASURE"
#: arena switch values -> (arithmetic, kernel); kernel None = Marlin W4A16 (the unchanged call), "exprec" = the old int8 chain
W4A4, W4A8, W4A16 = "w4a4", "w4a8", "w4a16"
CUTLASS, MARLIN_W4A8, EXPREC = "cutlass", "marlin_w4a8", "exprec"
FOLLOW = "follow"
ARENA_VALUES: Dict[str, Tuple[str, Optional[str]]] = {
    "w4a16": (W4A16, None),
    "w4a4": (W4A4, EXPREC),
    "w4a8": (W4A8, EXPREC),
    "w4a4_cutlass": (W4A4, CUTLASS),
    "w4a8_marlin": (W4A8, MARLIN_W4A8),
}
#: cards a measurement kernel runs on (the arena switch refuses the others by name)
KERNEL_CARDS = {CUTLASS: ("5090",), MARLIN_W4A8: ("5090", "3080")}
#: NVFP4 activation global scale: amax / (e4m3 max x e2m1 max)
FP4_AMAX_DIV = 448.0 * 6.0
#: int4 group of the W4A8 requantisation (the smallest int8-activation group, H88: group_blocks 2)
W4A8_GROUP = 32
#: experts dequantised at once in the requantisation (fp32 temp: 4 x (1280 x 2560 + 2560 x 640) x 4 B = 79 MiB)
REQUANT_CHUNK = 4
#: lookups of the GEMM2-scale calibration sample
CALIB_ROWS = 64
DEFAULT_WAVE = 32
DEFAULT_IN2_HEADROOM = 4.0
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class MeasureUnavailable(RuntimeError):
    """A measurement kernel cannot run here (named)."""


def parse_arena(value: Any, card: str, env_name: str) -> Optional[Tuple[str, Optional[str]]]:
    """Arena switch value -> (arith, kernel) or None = follow the card's FLLIPER_FORMHP_EXP_PREFILL_<card>. Pure; an unknown value
    or a kernel the card cannot run is a hard error naming the switch."""
    v = str(value or "").strip().lower().replace("-", "_")
    if v == FOLLOW:
        return None
    if v not in ARENA_VALUES:
        raise ValueError(f"{env_name}={value!r}: one of {', '.join(list(ARENA_VALUES) + [FOLLOW])} (formhp-prec12-1030)")
    arith, kernel = ARENA_VALUES[v]
    if kernel in KERNEL_CARDS and card not in KERNEL_CARDS[kernel]:
        raise ValueError(f"{env_name}={value!r}: {v} does not run on the {card} (cards: {', '.join(KERNEL_CARDS[kernel])}; the 3080 "
                         "has no FP4 tensor cores)")
    return arith, kernel


def _env(name: str, default: Any) -> Any:
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- unit context without the registry entry
        import os

        v = os.environ.get(name)
        if v is None or v == "":
            return default
        return type(default)(v)


def wave_size() -> int:
    return max(1, int(_env("FLLIPER_FORMHP_EXP_MEASURE_WAVE", DEFAULT_WAVE) or DEFAULT_WAVE))


def in2_headroom() -> float:
    v = float(_env("FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM", DEFAULT_IN2_HEADROOM) or DEFAULT_IN2_HEADROOM)
    if not v > 0:
        raise ValueError(f"FLLIPER_FORMHP_EXP_CUTLASS_IN2_HEADROOM={v}: must be > 0")
    return v


# =====================================================================================================================
# NVFP4 native block -> fp32 (exact values the codes stand for)
# =====================================================================================================================
def _lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(_E2M1, dtype=torch.float32, device=device)


def dequant_native_matrix(w: torch.Tensor, s_swz: torch.Tensor, gs: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """One native matrix stack -> fp32 [n, rows, cols]: e2m1(code) x e4m3 block scale (16 along cols) x global scale.
    ``w`` uint8 [n, rows, cols/2] (element 2j in the low nibble), ``s_swz`` e4m3 [n, rows', cols'/16] in the 128x4 swizzle."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    n = int(w.shape[0])
    lut = _lut(w.device)
    lo = (w & 0x0F).long()
    hi = (w >> 4).long()
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(n, rows, cols)
    s = L.unswizzle_blockscale_batched(s_swz, rows, cols // 16).to(torch.float32)
    vals = vals.view(n, rows, cols // 16, 16) * s.unsqueeze(-1)
    return vals.reshape(n, rows, cols) * gs.to(torch.float32).reshape(n, 1, 1)


def dequant_native(nb: Any, sel: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """A native block (or the experts ``sel`` of it) -> (w13 fp32 [n, 2I, H] rows [GATE; UP], w2 fp32 [n, H, I]).
    The native w13 is stored [up, gate] (flashinfer's order); this returns the [gate, up] order of the Marlin arena / SwiGLU."""
    h, i = int(nb.hidden), int(nb.inter)
    pick = (lambda t: t) if sel is None else (lambda t: t.index_select(0, torch.as_tensor(list(sel), dtype=torch.long,
                                                                                          device=t.device)))
    w13 = dequant_native_matrix(pick(nb.w13), pick(nb.s13), pick(nb.gs13), 2 * i, h)
    w13 = torch.cat((w13[:, i:], w13[:, :i]), dim=1)  # [up, gate] -> [gate, up]
    w2 = dequant_native_matrix(pick(nb.w2), pick(nb.s2), pick(nb.gs2), h, i)
    return w13, w2


def expert_bf16_ref(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """BF16-activation reference of one expert: x bf16 -> gate/up fp32 -> h rounded to bf16 -> down fp32. w13 [2I, H] [gate; up]."""
    i = int(w13.shape[0]) // 2
    xf = x.to(torch.bfloat16).to(torch.float32)
    gu = xf @ w13.t()
    hh = torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]
    return hh.to(torch.bfloat16).to(torch.float32) @ w2.t()


# =====================================================================================================================
# the compaction both kernels share (the WP16 row form, fp32 out, no assumption on ids outside a wave)
# =====================================================================================================================
@dataclasses.dataclass
class Lookups:
    tok: torch.Tensor     # long [n] token row of each live lookup
    slot: torch.Tensor    # long [n] arena slot
    weight: torch.Tensor  # fp32 [n]
    used: List[int]       # distinct slots, ascending (host)


def compact(slots: torch.Tensor, weights: torch.Tensor, bound: int) -> Lookups:
    """[T, k] arena slots (-1 = not this tier; slots >= ``bound`` = unmapped arena tail, contribute 0) -> the live lookups.
    One host sync (the distinct slots)."""
    t, k = int(slots.shape[0]), int(slots.shape[1])
    flat = slots.reshape(-1).long()
    live = (flat >= 0) & (flat < int(bound))
    idx = torch.nonzero(live, as_tuple=False).reshape(-1)
    tok = torch.div(idx, k, rounding_mode="floor")
    slot = flat.index_select(0, idx)
    w = weights.reshape(-1).to(torch.float32).index_select(0, idx)
    used = torch.unique(slot).tolist() if idx.numel() else []
    return Lookups(tok, slot, w, [int(u) for u in used])


def waves(used: Sequence[int], size: int) -> List[List[int]]:
    u = list(used)
    return [u[i:i + size] for i in range(0, len(u), max(1, int(size)))]


def _rank_map(wave: Sequence[int], num_slots: int, device: torch.device) -> torch.Tensor:
    rank = torch.full((int(num_slots),), -1, dtype=torch.long, device=device)
    rank[torch.as_tensor(list(wave), dtype=torch.long, device=device)] = torch.arange(len(wave), device=device)
    return rank


# =====================================================================================================================
# w4a4_cutlass
# =====================================================================================================================
def native_wave(block: Any, wave: Sequence[int]) -> Any:
    """Marlin arena experts ``wave`` -> a native block (fused Triton conversion, bit-exact codes and block scales).

    The passes of ``marlin_to_native_gpu`` called one by one, NOT through it: its ``_convert_matrix`` sits under
    ``functools.lru_cache(maxsize=16)`` keyed by tensor identity, so every wave's scratch would stay referenced by the cache (up to 16
    matrices of VRAM) and a call with the same source object would hand back an earlier conversion."""
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as K
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

    dev = block.w13.device
    ids_t = torch.as_tensor(list(wave), dtype=torch.int32, device=dev)
    h, i = int(block.hidden), int(block.inter)
    n13, k13 = 2 * i, h
    n2, k2 = h, i
    w13 = K.convert_weights(block.w13, L.MARLIN, L.NATIVE, n13, k13, ids_t, True)    # [gate, up] -> [up, gate]
    s13 = K.convert_scales(block.s13, L.MARLIN, L.NATIVE, n13, k13 // 16, ids_t, True)
    w2 = K.convert_weights(block.w2, L.MARLIN, L.NATIVE, n2, k2, ids_t, False)
    s2 = K.convert_scales(block.s2, L.MARLIN, L.NATIVE, n2, k2 // 16, ids_t, False)
    g13 = L.global_scale_exact_or_marlin(getattr(block, "gs13_f32", None), block.gs13).index_select(0, ids_t.long())
    g2 = L.global_scale_exact_or_marlin(getattr(block, "gs2_f32", None), block.gs2).index_select(0, ids_t.long())
    return L.NativeExpertBlock(w13, w2, s13, s2, g13.to(torch.float32).contiguous(), g2.to(torch.float32).contiguous())


def in13_dynamic(x: torch.Tensor) -> torch.Tensor:
    """GEMM1 activation global scale of this call, on the device (no host sync): amax(x) / (448 x 6)."""
    return (x.detach().abs().amax().to(torch.float32).clamp_min(1e-12) / FP4_AMAX_DIV).reshape(())


def calibrate_in2(nb: Any, x_rows: torch.Tensor, local_ids: torch.Tensor, headroom: Optional[float] = None) -> torch.Tensor:
    """GEMM2 activation global scale from the EXACT SwiGLU output of up to CALIB_ROWS lookups (``x_rows`` [n, H], ``local_ids`` [n]
    expert indices of ``nb``): amax(h) x headroom / (448 x 6), fp32 0-d on the device. Over-estimating costs only the lowest block
    scales' mantissa bits; under-estimating would saturate (hence the headroom for tokens outside the sample)."""
    hr = in2_headroom() if headroom is None else float(headroom)
    n = min(int(x_rows.shape[0]), CALIB_ROWS)
    if n == 0:
        return torch.ones((), dtype=torch.float32, device=x_rows.device)
    xs, ids = x_rows[:n], local_ids[:n].long()
    amax = torch.zeros((), dtype=torch.float32, device=x_rows.device)
    i = int(nb.inter)
    for e in torch.unique(ids).tolist():
        w13, _ = dequant_native(nb, [int(e)])
        xe = xs[ids == int(e)].to(torch.bfloat16).to(torch.float32)
        gu = xe @ w13[0].t()
        hh = torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]
        amax = torch.maximum(amax, hh.abs().amax())
    return (amax.clamp_min(1e-12) * hr / FP4_AMAX_DIV).reshape(())


def cutlass_call(rows: torch.Tensor, nb: Any, ids: torch.Tensor, w: torch.Tensor, in13: torch.Tensor,
                 in2: torch.Tensor) -> torch.Tensor:
    """flashinfer cutlass_fused_moe on a native block, one lookup per row (top_k 1) -> bf16 [n, H] (router weight applied)."""
    from flliper.srt.layers.moe import formhp_host_prefill_arith as A

    r = A.native_cutlass_moe(rows.to(torch.bfloat16).contiguous(), nb, ids.to(torch.int32).reshape(-1, 1).contiguous(),
                             w.to(torch.float32).reshape(-1, 1).contiguous(), in13, in2)
    return r


_IN2: Dict[Tuple[int, int], torch.Tensor] = {}


def in2_for(block: Any, nb: Any, x_rows: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
    """The cached GEMM2 scale of an arena block (keyed by its w13 storage), calibrated on its first call."""
    key = (int(block.w13.data_ptr()), int(block.num_experts))
    v = _IN2.get(key)
    if v is None:
        v = calibrate_in2(nb, x_rows, local_ids)
        _IN2[key] = v
        logger.info("%s w4a4_cutlass GEMM2 activation scale calibrated on %d lookups: in2=%.4g (headroom %.3g, block w13 @%#x)",
                    MARK, min(int(x_rows.shape[0]), CALIB_ROWS), float(v), in2_headroom(), key[0])
    return v


# =====================================================================================================================
# w4a8_marlin: NVFP4 -> int4 g32 requantisation + Marlin W4A8
# =====================================================================================================================
@dataclasses.dataclass
class W4A8Block:
    w1: torch.Tensor          # int32 [n, H/16, 2I*2]  Marlin W4A8 layout, rows [gate; up]
    w2: torch.Tensor          # int32 [n, I/16, H*2]
    s1: torch.Tensor          # bf16 view of int16 x4096 group scales [n, H/32, 2I]
    s2: torch.Tensor          # [n, I/32, H]
    f1: Optional[torch.Tensor]  # fp32 0-d per-tensor factor (max|s| / 4096)
    f2: Optional[torch.Tensor]
    hidden: int
    inter: int

    @property
    def num_experts(self) -> int:
        return int(self.w1.shape[0])


def quantize_int4_g32(w: torch.Tensor, group: int = W4A8_GROUP) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 [n, N, K] (rows = output channels) -> (q uint4b8 values 0..15 as uint8 [n, K, N], scales fp32 [n, K/group, N],
    dequantised fp32 [n, N, K]). The symmetric rule of ``marlin_w4a8_utils.quantize_weights_ref`` (s = max(max/7, |min|/8)),
    batched over the experts."""
    n, N, K = (int(v) for v in w.shape)
    if K % group:
        raise MeasureUnavailable(f"K={K} not a multiple of the int4 group {group}")
    wk = w.transpose(1, 2).reshape(n, K // group, group, N)                 # [n, G, g, N] (k-major like a GPTQ checkpoint)
    s = torch.maximum(wk.amax(dim=2, keepdim=True).abs() / 7.0, wk.amin(dim=2, keepdim=True).abs() / 8.0).clamp_min(1e-12)
    q = torch.round(wk / s).clamp_(-8, 7)
    deq = (q * s).reshape(n, K, N).transpose(1, 2)
    return (q + 8).to(torch.uint8).reshape(n, K, N), s.reshape(n, K // group, N), deq


def gptq_pack(q: torch.Tensor) -> torch.Tensor:
    """uint4 values [n, K, N] -> GPTQ checkpoint packing int32 [n, K/8, N] (pack along K, element k%8 at bits 4*(k%8))."""
    n, K, N = (int(v) for v in q.shape)
    qq = q.to(torch.int64).reshape(n, K // 8, 8, N)
    sh = (torch.arange(8, device=q.device, dtype=torch.int64) * 4).reshape(1, 1, 8, 1)
    word = (qq << sh).sum(dim=2)
    word = torch.where(word >= 2**31, word - 2**32, word)
    return word.to(torch.int32)


def requant_w4a8(nb: Any, *, scale_dtype: torch.dtype = torch.bfloat16, repack: Optional[Callable] = None,
                 chunk: int = REQUANT_CHUNK, with_error: bool = False) -> Tuple[W4A8Block, Dict[str, float]]:
    """A native NVFP4 block -> the Marlin W4A8 form of its int4-g32 requantisation (+ optional weight rel_rms vs the NVFP4 values)."""
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16a8_moe import w4a8_process_moe_scales

    if repack is None:
        from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_moe_repack_w4a8 as repack
    h, i, n = int(nb.hidden), int(nb.inter), int(nb.num_experts)
    q1s, q2s, s1s, s2s = [], [], [], []
    d2 = r2 = 0.0
    for c0 in range(0, n, max(1, int(chunk))):
        sel = list(range(c0, min(n, c0 + max(1, int(chunk)))))
        w13, w2 = dequant_native(nb, sel)                                   # [c, 2I, H], [c, H, I]
        q1, s1, dq1 = quantize_int4_g32(w13)
        q2, s2, dq2 = quantize_int4_g32(w2)
        if with_error:
            d2 += float((dq1 - w13).double().pow(2).sum() + (dq2 - w2).double().pow(2).sum())
            r2 += float(w13.double().pow(2).sum() + w2.double().pow(2).sum())
        q1s.append(repack(gptq_pack(q1), h, 2 * i, 4))
        q2s.append(repack(gptq_pack(q2), i, h, 4))
        s1s.append(s1.to(scale_dtype))
        s2s.append(s2.to(scale_dtype))
        del w13, w2, dq1, dq2, q1, q2
    s1p, f1 = w4a8_process_moe_scales(torch.cat(s1s))
    s2p, f2 = w4a8_process_moe_scales(torch.cat(s2s))
    blk = W4A8Block(torch.cat(q1s), torch.cat(q2s), s1p, s2p, f1, f2, h, i)
    info = {"weight_rel_rms": math.sqrt(d2 / r2)} if with_error and r2 > 0 else {}
    return blk, info


def marlin_w4a8_call(rows: torch.Tensor, blk: W4A8Block, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Vendored Marlin W4A8 MoE on a requantised block, one lookup per row -> bf16 [n, H] (router weight applied)."""
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe_w4a8 import fused_marlin_moe_w4a8

    return fused_marlin_moe_w4a8(rows.to(torch.bfloat16).contiguous(), blk.w1, blk.w2, blk.s1, blk.s2,
                                 w.to(torch.float32).reshape(-1, 1).contiguous(), ids.to(torch.int32).reshape(-1, 1).contiguous(),
                                 w1_act_factor=blk.f1, w2_act_factor=blk.f2)


# =====================================================================================================================
# the tier call the arena switch makes (formhp_exprec.masked_moe)
# =====================================================================================================================
def tier_call(h: torch.Tensor, block: Any, slots: torch.Tensor, weights: torch.Tensor, kernel: str, *,
              bound: Optional[int] = None, wave: Optional[int] = None) -> torch.Tensor:
    """fp32 [T, H] of this tier's lookups through ``kernel`` (cutlass | marlin_w4a8), wave by wave over the experts the call uses.
    ``bound``: slots at or behind it are unmapped arena rows (KV-elastic) and contribute 0."""
    if kernel not in (CUTLASS, MARLIN_W4A8):
        raise ValueError(f"measurement kernel {kernel!r}")
    dev = h.device
    T, H = int(h.shape[0]), int(block.hidden)
    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    lk = compact(slots, weights, int(block.num_experts) if bound is None else int(bound))
    if not lk.used:
        return out
    W = wave_size() if wave is None else max(1, int(wave))
    in13 = in13_dynamic(h) if kernel == CUTLASS else None
    for wv in waves(lk.used, W):
        rank = _rank_map(wv, int(block.num_experts), dev)
        pos = rank.index_select(0, lk.slot)
        sel = torch.nonzero(pos >= 0, as_tuple=False).reshape(-1)
        tok = lk.tok.index_select(0, sel)
        rows = h.index_select(0, tok)
        ids = pos.index_select(0, sel)
        w = lk.weight.index_select(0, sel)
        nb = native_wave(block, wv)
        if kernel == CUTLASS:
            in2 = in2_for(block, nb, rows, ids)
            res = cutlass_call(rows, nb, ids, w, in13, in2)
        else:
            blk, _ = requant_w4a8(nb)
            del nb
            nb = None
            res = marlin_w4a8_call(rows, blk, ids, w)
            del blk
        out.index_add_(0, tok, res.to(torch.float32))
        del nb, res
    return out


def scratch_mib(kernel: str, *, H: int = 2560, I: int = 640, wave: Optional[int] = None) -> float:
    """VRAM one wave holds beyond the call's own rows (ledger post): native scratch (+ the int4 copy and the fp32 requant temp)."""
    W = wave_size() if wave is None else int(wave)
    native = (2 * I * H + H * I) // 2 + (2 * I * H + H * I) // 16           # codes + block scales per expert
    if kernel == CUTLASS:
        return W * native / 2**20
    int4 = (2 * I * H + H * I) // 2 + 2 * ((2 * I * H) // W4A8_GROUP + (H * I) // W4A8_GROUP)
    temp = REQUANT_CHUNK * (2 * I * H + H * I) * 4 * 3                       # fp32 dequant + dequant-of-quant + the q stack
    return (W * (native + int4) + temp) / 2**20
