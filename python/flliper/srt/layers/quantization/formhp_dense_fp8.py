# SPDX-License-Identifier: Apache-2.0
"""Form B host: online BF16 -> FP8 E4M3 of the dense set and the lm_head (WP8 spec, wired formhp-fp8-1026).

The linear method is the existing ``W8A8Fp8LinearMethod`` in its SERIALIZED mode (FP8 [out, in] weight + per-channel
fp32 [out, 1] scale; ``process_weights_after_loading`` only transposes -- a view, no allocation). ``apply`` has two lanes over the same
bytes: T <= small_t (<= 16) W8A16 through the tunable per-channel FP8 GEMV (decode), larger T W8A8 (dynamic
per-token FP8 activation x per-channel FP8 weight; cutlass ``fp8_scaled_mm`` by default, or the backend the tune
table names per shape / T bucket) -- see ``formhp_fp8_gemv.py``. The one addition is WHERE the checkpoint's BF16 becomes FP8: in the
weight loader of the ``weight`` parameter, per incoming tensor (per shard of a merged module), with the spec's
quantiser (``formhp_dense_quant.quantize_rows_chunked`` = ``quantize_dense_e4m3_per_channel``: scale = row amax / 448,
RN-even cast). The codes go to the weight's own loader, the scales to the scale parameter's own loader with the SAME
shard arguments -- every sharding / merging / padding rule of the module applies to both unchanged, because both
parameters are row-indexed (``output_dim=0``).

Why not ``Fp8LinearMethod``'s online mode (BF16 parameter, quantised in ``process_weights_after_loading``): Form B
loads into the weight-chunk tag pools, and a tag pool keeps every freed block for the rest of the boot (formhp-w,
WP11d). The BF16 dense set (6.6 GiB) would be freed INTO those pools after the quantisation and stay reserved -- the
plan's 32 host slots would never materialise. Here no BF16 dense byte is ever allocated on the card.

Chosen per module by ``formhp_dense_quant.online_fp8_method`` (armed only while the Form B host builds its target
model); this class is never selected by a checkpoint's quant config.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from flliper.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod

_FLOAT_SOURCES = (torch.bfloat16, torch.float16, torch.float32)
logger = logging.getLogger(__name__)

#: formhp-a16-1030 (dense W8A16 in decode AND prefill; W8A8 only as a switch):
#: ``a16`` (default) = every row count keeps BF16 activations, ``a8`` = the
#: pre-1030 > 16-row lane (per-token e4m3 activation quantiser + cutlass fp8_scaled_mm), the kill switch / measurement arm.
PREFILL_ACTS = ("a16", "a8")
#: GEMV row tiles the W8A16 GEMV serves (BLOCK_M 16..64; formhp_fp8_gemv.GEMV_WIDE_MAX_ROWS)
_A16_GEMV_MAX_ROWS = 64
#: one INFO line per process when the A16 GEMM lane first serves (no silent change of the prefill kernel)
_A16_NOTED: List[bool] = []


def prefill_act_switch(value=None) -> str:
    """FLLIPER_FORMHP_DENSE_PREFILL_ACT validated: ``a16`` (default) | ``a8``; another word is a named refusal."""
    if value is None:
        try:
            from flliper.srt.environ import envs

            value = envs.FLLIPER_FORMHP_DENSE_PREFILL_ACT.get()
        except Exception:  # noqa: BLE001 -- no env registry (bare unit test): the default
            value = "a16"
    v = str(value or "a16").strip().lower()
    if v not in PREFILL_ACTS:
        raise ValueError(f"FLLIPER_FORMHP_DENSE_PREFILL_ACT={value!r} is not one of {PREFILL_ACTS}")
    return v


def a16_chunk_bytes() -> int:
    """Byte cap of the BF16 weight slab (and of one output tile) the A16 GEMM lane holds per call."""
    try:
        from flliper.srt.environ import envs

        mib = int(envs.FLLIPER_FORMHP_DENSE_A16_CHUNK_MIB.get())
    except Exception:  # noqa: BLE001
        mib = 96
    return max(1, mib) << 20


def a16_gemm(x: torch.Tensor, w_nk: torch.Tensor, scale: torch.Tensor, bias=None, cap_bytes: Optional[int] = None) -> torch.Tensor:
    """W8A16 for any row count over the e4m3 [N, K] storage + per-row fp32 scale: the weight is dequantised to the activation dtype
    in slabs (e4m3 -> bf16 / fp16 is EXACT), the slab GEMM is the stock cuBLAS one (F.linear), the per-row scale is applied to the
    output in fp32 opmath (``mul_`` of a bf16 tile by an fp32 vector rounds once). Two roundings of the output (GEMM, scale) instead
    of the GEMV's one: at most one bf16 ulp, against the 2.6 % weight error of e4m3 and the 3.6 % of the W8A8 activation quantiser.

    Transient: a slab of at most ``cap_bytes`` (FLLIPER_FORMHP_DENSE_A16_CHUNK_MIB, 96 MiB: the largest dense module, GDN in_proj
    16384 x 2560 = 80 MiB, in ONE slab); a larger weight (the FP8 lm_head, 248320 rows) runs in N slabs, and the output tile of an N
    slab is bounded by the same cap (M tiled too). No per-token e4m3 activation copy (the W8A8 lane's M x K bytes)."""
    import torch.nn.functional as F

    cap = int(cap_bytes if cap_bytes is not None else a16_chunk_bytes())
    N, K = int(w_nk.shape[0]), int(w_nk.shape[1])
    dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    x2 = x.reshape(-1, K)
    if x2.dtype != dt:
        x2 = x2.to(dt)
    s = scale.reshape(-1).to(torch.float32)
    M = int(x2.shape[0])
    esz = torch.empty((), dtype=dt).element_size()
    if N * K * esz <= cap:
        y = F.linear(x2, w_nk.to(dt))
        y.mul_(s)
    else:
        n_c = max(128, (cap // (K * esz)) // 128 * 128)
        m_c = max(16, cap // (n_c * esz)) if M * n_c * esz > cap else M
        y = torch.empty((M, N), dtype=dt, device=x2.device)
        for n0 in range(0, N, n_c):
            n1 = min(N, n0 + n_c)
            wb = w_nk[n0:n1].to(dt)
            sc = s[n0:n1]
            for m0 in range(0, M, m_c):
                m1 = min(M, m0 + m_c)
                t = F.linear(x2[m0:m1], wb)
                t.mul_(sc)
                y[m0:m1, n0:n1].copy_(t)
                del t
            del wb
    if bias is not None:
        y = y + bias
    return y.reshape(*x.shape[:-1], N)


class FormhpDenseFp8LinearMethod(W8A8Fp8LinearMethod):
    """``W8A8Fp8LinearMethod`` (serialized FP8, per-channel) whose weight loader quantises a BF16 checkpoint tensor."""

    #: Census / log label (FORMHP-DENSE-FP8, FORMHP-LOAD-LEDGER).
    label = "formhp-dense-fp8"

    def __init__(self):
        super().__init__(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))
        self._small_t = None
        self.small_t()
        self._prefill_act = None
        self.prefill_act()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype,
            **extra_weight_attrs,
        )
        weight, scale = layer.weight, layer.weight_scale
        weight_loader, scale_loader = weight.weight_loader, scale.weight_loader
        if weight_loader is None or scale_loader is None:
            raise RuntimeError(
                f"formhp dense FP8: {getattr(layer, 'prefix', type(layer).__name__)} has no weight loader to wrap "
                "(the BF16 checkpoint tensor would be cast to FP8 without a scale)"
            )

        def load_quantised(param, loaded_weight: torch.Tensor, *args, **kwargs):
            if loaded_weight.dtype not in _FLOAT_SOURCES:
                # already FP8 (or a non-float side tensor): the module's own loader as is
                return weight_loader(param, loaded_weight, *args, **kwargs)
            from flliper.srt.formhp_dense_quant import quantize_rows_chunked

            codes, scales = quantize_rows_chunked(loaded_weight)
            weight_loader(param, codes, *args, **kwargs)
            scale_loader(scale, scales.unsqueeze(1), *args, **kwargs)

        load_quantised.formhp_dense_fp8 = True  # the tests (and the census) find the wrapper by this mark
        weight._weight_loader = load_quantised
        layer._formhp_dense_fp8 = True

    # ---------------------------------------------------------------------------------------------------- forward
    # Lanes over the SAME e4m3 weight + per-row scale (no second copy), formhp_fp8_gemv.py:
    #   T <= small_t (<= 16; decode, verify, draft blocks): W8A16 -- the tunable per-channel FP8 GEMV (native e4m3
    #       decode on sm_89+, split-K, tiles from the tune table or the >= 2 CTAs/SM heuristic).
    #   T >  small_t under FLLIPER_FORMHP_DENSE_PREFILL_ACT=a16 (DEFAULT, formhp-a16-1030):
    #       W8A16 -- <= 64 rows the GEMV (the autotuner picks among GEMV tiles only), more rows the A16 GEMM (``a16_gemm``:
    #       e4m3 slab -> bf16 exactly, cuBLAS BF16 GEMM, per-row scale on the output). Never W8A8.
    #   T >  small_t under =a8 (the pre-1030 lane, kill switch), or the GEMV declines there: W8A8 -- dynamic per-token FP8 activation, backend per (shape, T bucket)
    #       from the tune table ("cutlass" = the parent's apply_fp8_linear / sgl-kernel fp8_scaled_mm, "torch" =
    #       torch._scaled_mm rowwise, "triton[:BM,BN,BK]" = triton_scaled_mm), default cutlass; a refusing backend
    #       falls back to cutlass.
    # Smoke 2c8071574 / 6c9bc00d1 (5090): eager W8A8 at T=1/4 0.21-0.84x of BF16; in-tree GEMV at 57 % of the HBM
    # floor on the lm_head; the 32/64-row GEMV tile lost; cutlass sm_120 has one tile for every M.

    def small_t(self) -> int:
        """Read once per module (a launch-time switch; the decode-hot path reads no env). -1 = auto."""
        t = getattr(self, "_small_t", None)
        if t is None:
            from flliper.srt.environ import envs
            from flliper.srt.layers.quantization import formhp_fp8_gemv as g

            v = int(envs.FLLIPER_FORMHP_FP8_SMALL_T.get())
            if v < 0:
                v = g.small_t_from_table(g.DEFAULT_SMALL_T)
            t = self._small_t = max(0, min(v, g.GEMV_MAX_ROWS))
        return t

    def prefill_act(self) -> str:
        """formhp-a16-1030: the activation precision of the > small-T rows, read once per module (FLLIPER_FORMHP_DENSE_PREFILL_ACT)."""
        a = getattr(self, "_prefill_act", None)
        if a is None:
            a = self._prefill_act = prefill_act_switch()
        return a

    def lane(self, x: torch.Tensor) -> str:
        """``"w8a16"`` (the small-T GEMV), ``"a16"`` (> small-T rows, W8A16: wide GEMV up to 64 rows, else the A16 GEMM) or ``"w8a8"``
        (> small-T rows under FLLIPER_FORMHP_DENSE_PREFILL_ACT=a8, or off the GPU): which lane ``apply`` takes for ``x``."""
        rows = 1 if x.dim() == 1 else x.numel() // max(1, x.shape[-1])
        if not x.is_cuda:
            return "w8a8"
        if rows <= self.small_t():
            return "w8a16"
        return "a16" if self.prefill_act() == "a16" else "w8a8"

    def precision_label(self) -> str:
        """FORMHP-PRECISION label of a module on this method (formhp-a16-1030): the decode (<= small-T GEMV) and prefill lanes."""
        return f"fp8(w8a16 decode, {'w8a16' if self.prefill_act() == 'a16' else 'w8a8'} prefill)"

    def apply_a16(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
        """> small-T rows with W8A16 numerics (formhp-a16-1030): <= 64 rows the W8A16 GEMV (the autotuner's GEMV tile, else the default
        tile; decode verify windows), more rows -- or a declining GEMV -- the A16 GEMM (``a16_gemm``: slab dequant + cuBLAS BF16)."""
        rows = 1 if x.dim() == 1 else x.numel() // max(1, x.shape[-1])
        if rows <= _A16_GEMV_MAX_ROWS:
            from flliper.srt.layers.quantization import formhp_fp8_gemv as g

            dec = None
            try:
                from flliper.srt.layers.quantization import formhp_fp8_autotune as at

                dec = at.pick(self, layer, x)
            except Exception:  # noqa: BLE001 -- tuning is an optimisation
                dec = None
            cfg = tuple(dec.spec) if dec is not None and dec.kind == "gemv" else None
            y = g.formhp_fp8_gemv(x, layer.weight.t(), layer.weight_scale, x.dtype, cfg=cfg, max_rows=g.GEMV_WIDE_MAX_ROWS)
            if y is not None:
                return y if bias is None else y + bias
        if not _A16_NOTED:
            _A16_NOTED.append(True)
            logger.info(
                "FORMHP-DENSE-A16 W8A16 lane for > %d rows (FLLIPER_FORMHP_DENSE_PREFILL_ACT=a16): FP8 weights dequantised "
                "in slabs of <= %d MiB to the activation dtype + cuBLAS BF16 GEMM, no per-token e4m3 activation (the W8A8 lane is the a8 "
                "switch); expected cost +5-9 %% prefill time against W8A8 (BF16 tensor cores instead of FP8)",
                _A16_GEMV_MAX_ROWS, a16_chunk_bytes() >> 20)
        return a16_gemm(x, layer.weight.t(), layer.weight_scale, bias)

    def apply_w8a16(self, layer: torch.nn.Module, x: torch.Tensor, bias=None, cfg=None):
        """The small-T lane alone (None when the GEMV declines: no triton, > 16 rows, layout)."""
        from flliper.srt.layers.quantization.formhp_fp8_gemv import formhp_fp8_gemv

        # layer.weight is the [in, out] view process_weights_after_loading made; .t() is the contiguous [out, in] storage
        y = formhp_fp8_gemv(x, layer.weight.t(), layer.weight_scale, x.dtype, cfg=cfg)
        if y is None:
            return None
        return y if bias is None else y + bias

    def apply_w8a8(self, layer: torch.nn.Module, x: torch.Tensor, bias=None, backend=None) -> torch.Tensor:
        if backend is None:
            from flliper.srt.layers.quantization.formhp_fp8_gemv import w8a8_backend

            rows = 1 if x.dim() == 1 else x.numel() // max(1, x.shape[-1])
            backend = w8a8_backend(rows, layer.weight.shape[1], layer.weight.shape[0])
        if backend != "cutlass":
            from flliper.srt.layers.quantization.formhp_fp8_gemv import w8a8_gemm

            y = w8a8_gemm(x, layer.weight, layer.weight_scale, backend, bias)
            if y is not None:
                return y
        # The per-token activation quantiser asserts a contiguous row-major input; the BF16 path it replaces
        # (F.linear / matmul) accepted strided views (e.g. a sliced hidden for the DFlash2 candidate head).
        return super().apply(layer, x if x.is_contiguous() else x.contiguous(), bias)

    def apply_tuned(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> Optional[torch.Tensor]:
        """The > small-T lane the boot autotuner chose for this (N, K, row tile) (formhp_fp8_autotune.py): a W8A8 backend other than the default, or the
        W8A16 GEMV at BLOCK_M 32 / 64. None = no decision (or the chosen lane declines): the caller runs the default lane."""
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at

        dec = at.pick(self, layer, x)
        if dec is None:
            return None
        if dec.kind == "gemv":
            from flliper.srt.layers.quantization import formhp_fp8_gemv as g

            y = g.formhp_fp8_gemv(x, layer.weight.t(), layer.weight_scale, x.dtype, cfg=dec.spec, max_rows=g.GEMV_WIDE_MAX_ROWS)
            if y is None:
                return None
            return y if bias is None else y + bias
        return self.apply_w8a8(layer, x, bias, backend=str(dec.spec))

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
        lane = self.lane(x)
        if lane == "a16":
            return self.apply_a16(layer, x, bias)
        if lane == "w8a16":
            y = self.apply_w8a16(layer, x, bias)
            if y is not None:
                return y
            if self.prefill_act() == "a16" and x.is_cuda:
                return self.apply_a16(layer, x, bias)  # the GEMV declined: keep W8A16 numerics
        else:
            y = self.apply_tuned(layer, x, bias)  # formhp-dense-1026: 17..64 rows, a lane measured on this card (None = the default)
            if y is not None:
                return y
        return self.apply_w8a8(layer, x, bias)
