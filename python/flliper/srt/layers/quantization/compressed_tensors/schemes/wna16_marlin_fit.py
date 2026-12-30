# SPDX-License-Identifier: Apache-2.0
"""Marlin fit of :class:`CompressedTensorsWNA16` (desk/formhp-wna8-1031).

Finding (boot ``dkrnfint4bbar1sw310311415``, 96 x ``WNA16-NBIT: 8-bit 10240x320 not Marlin-shaped``): Minachist's AutoRound
export ships the hyper-connection up-mixers ``{attn,mlp}_hyper_connection.input_mix_weight_up`` (48 layers x 2) as INT8
symmetric g64 (fp16 scales), N = 10240 outputs, K = 320 inputs. The Python shape check refused them because K % 128 != 0
(``marlin_utils.GPTQ_MARLIN_MIN_THREAD_K = 128``, vLLM's constant) and the native route computed them. The JIT GPTQ-Marlin
kernel itself (``jit_kernel/csrc/gemm/marlin/marlin.cuh``) has ``min_thread_k = 64`` and thread configs with ``thread_k = 64``
(``gptq_marlin.cuh``: small batch {64, 128, 128}, large batch {64, 256, 256} / {64, 128, 128}), instantiated for ``kU8B128`` /
``kU4B8`` / ``kU4`` with group_blocks 2/4/8: K = 320 = 5 x 64 with N = 10240 is a VALID shape of the kernel as it is.

This module runs every 4/8-bit layer that misses the Python check on that kernel, at the kernel's REAL limits:

* ``plan_fit``: K and N rounded up to what one of the kernel's thread configs takes -- K to a multiple of lcm(64, group),
  N to a multiple of 64, and one of them to a multiple of 128 (no config has thread_k = thread_n = 64). For 10240 x 320
  nothing is padded.
* where a shape needs it, the checkpoint tensors are ZERO-PADDED to that form:
  padded codes are the type's zero (2^(b-1) symmetric, 0 with a
  zero point of 0), padded scales 0, the padded K columns of the activation 0 -- every padded product is an exact 0, the
  padded N columns are cut off. The checkpoint codes are repacked bit for bit (gptq_marlin_repack); the group scales go to
  the Marlin scale dtype like on every other 4/8-bit Marlin layer of the line (fp16 -> bf16,
   for Marlin group scales).
* the checkpoint tensors are created exactly like the native route's (``create_native_weights``: packing and scale dtype as
  loaded), so a failed self-test falls back to the native route with the checkpoint's exact values, by name.
* SELF-TEST at load, once per (shape, bits, group, padding, scale dtype, device): the Marlin output against the exact
  dequant of the checkpoint codes (``wna16_nbit_triton.dequant_ref``, the native route's reference) at M = 1, 33 and 200
  (small- and large-batch thread configs); tolerance 2^-6 of |x| @ |W|^T (the Marlin path rounds the scale, the code x scale
  product and the output to bf16: 3 x 2^-9) -- a layout error is O(1). A failure puts every layer of that signature on the
  native route (``WNA16-MARLIN-FIT SELFTEST FAILED``).
* the padding is BOOKED: ``pad_bytes_from_checkpoint`` prices it from the safetensors headers and the quant config (the
  dense census adds it to the dense set, ``formhp_dense_quant.dense_fp8_census_from_dir``).

Emergency stop: ``FLLIPER_WNA16_MARLIN_FIT=0`` (the native route for every such layer, the 31.10. form).

Fremdprojekte: GPTQ-Marlin (IST-DASLab/marlin, vLLM ``gptq_marlin`` + ``gptq_marlin_repack``, Apache-2.0, vendored in this
tree as ``jit_kernel/csrc/gemm/marlin``) -- the kernel; nothing new is compiled.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

#: jit_kernel/csrc/gemm/marlin/marlin.cuh: ``min_thread_n = 64``, ``min_thread_k = 64``, ``tile_size = 16``
KERNEL_MIN_THREAD_N = 64
KERNEL_MIN_THREAD_K = 64
#: gptq_marlin.cuh thread configs: every one has thread_k = 128 or thread_n >= 128 -- K % 128 or N % 128 must hold
KERNEL_WIDE_TILE = 128
#: marlin_utils.MARLIN_SUPPORTED_GROUP_SIZES
GROUP_SIZES = (-1, 32, 64, 128)
MARLIN_BITS = (4, 8)

SELFTEST_ROWS = (1, 33, 200)
SELFTEST_REL_TOL = 2.0**-6
SELFTEST_ABS_TOL = 2.0**-14


def fit_armed() -> bool:
    """FLLIPER_WNA16_MARLIN_FIT (default True)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_WNA16_MARLIN_FIT.get())


def _ceil(x: int, m: int) -> int:
    return -(-int(x) // int(m)) * int(m)


@dataclass(frozen=True)
class FitPlan:
    bits: int
    n: int
    k: int
    group: int          # -1 = channelwise
    symmetric: bool
    n_pad: int
    k_pad: int

    @property
    def padded(self) -> bool:
        return self.n_pad != self.n or self.k_pad != self.k

    @property
    def groups(self) -> int:
        return 1 if self.group == -1 else self.k // self.group

    @property
    def groups_pad(self) -> int:
        return 1 if self.group == -1 else self.k_pad // self.group

    def marlin_bytes(self, scale_bytes: int = 2) -> int:
        """What the layer holds on the card after the repack (weights + scales [+ zero points])."""
        w = self.k_pad * self.n_pad * self.bits // 8
        s = self.groups_pad * self.n_pad * int(scale_bytes)
        z = 0 if self.symmetric else self.groups_pad * self.n_pad * self.bits // 8
        return w + s + z

    def checkpoint_bytes(self, scale_bytes: int = 2) -> int:
        w = self.k * self.n * self.bits // 8
        s = self.groups * self.n * int(scale_bytes)
        z = 0 if self.symmetric else self.groups * self.n * self.bits // 8
        return w + s + z

    def pad_bytes(self, scale_bytes: int = 2) -> int:
        return self.marlin_bytes(scale_bytes) - self.checkpoint_bytes(scale_bytes)

    def describe(self) -> str:
        if not self.padded:
            return f"{self.n}x{self.k} as is (kernel min_thread_k {KERNEL_MIN_THREAD_K})"
        return f"{self.n}x{self.k} -> padded {self.n_pad}x{self.k_pad} (+{self.pad_bytes()} B)"


def plan_fit(bits: int, n: int, k: int, group: int, *, symmetric: bool = True,
             act_order: bool = False) -> Tuple[Optional[FitPlan], str]:
    """(plan, "") or (None, why): the smallest (N', K') >= (N, K) a GPTQ-Marlin thread config of this tree takes."""
    bits, n, k, group = int(bits), int(n), int(k), int(group)
    if bits not in MARLIN_BITS:
        return None, f"{bits}-bit has no Marlin type"
    if act_order:
        return None, "act-order (g_idx): padding K would re-cut the permuted groups"
    if group not in GROUP_SIZES:
        return None, f"group {group} is not a Marlin group size {GROUP_SIZES}"
    if n <= 0 or k <= 0:
        return None, f"empty shape {n}x{k}"
    if group != -1 and k % group:
        return None, f"K={k} is not a multiple of the group {group}"
    pf = 32 // bits
    if k % pf:
        return None, f"K={k} is not a whole number of {bits}-bit words"
    if not symmetric and bits == 8:
        return None, "8-bit with zero points (uint8): the Marlin kernel has no kU8 instance"
    if not symmetric and n % pf:
        return None, f"N={n}: zero points are packed along N in {pf}-value words"
    step_k = KERNEL_MIN_THREAD_K if group == -1 else math.lcm(KERNEL_MIN_THREAD_K, group)
    kp, np_ = _ceil(k, step_k), _ceil(n, KERNEL_MIN_THREAD_N)
    if kp % KERNEL_WIDE_TILE and np_ % KERNEL_WIDE_TILE:
        # no config with thread_k = thread_n = 64: widen the cheaper side to 128
        cost_k = (_ceil(kp, KERNEL_WIDE_TILE) - kp) * np_
        cost_n = (_ceil(np_, KERNEL_WIDE_TILE) - np_) * kp
        if cost_n <= cost_k:
            np_ = _ceil(np_, KERNEL_WIDE_TILE)
        else:
            kp = _ceil(kp, math.lcm(KERNEL_WIDE_TILE, step_k))
    return FitPlan(bits, n, k, group, bool(symmetric), np_, kp), ""


# ---- zero padding of the checkpoint tensors (exact: every padded product is 0) -----------------------------------------------
def zero_code(bits: int, symmetric: bool) -> int:
    return (1 << (int(bits) - 1)) if symmetric else 0


def zero_word(bits: int, symmetric: bool) -> int:
    """The int32 word of 32/b zero codes (compressed-tensors packing: value i in bits [b*i, b*i + b))."""
    c, b = zero_code(bits, symmetric), int(bits)
    w = 0
    for i in range(32 // b):
        w |= c << (b * i)
    return w - (1 << 32) if w >= (1 << 31) else w


def pad_packed(wp: torch.Tensor, plan: FitPlan) -> torch.Tensor:
    """int32 [N, K*b/32] -> [N', K'*b/32]: the checkpoint words in the corner, zero-code words around them."""
    pf = 32 // plan.bits
    if tuple(wp.shape) != (plan.n, plan.k // pf):
        raise ValueError(f"marlin fit: weight_packed {tuple(wp.shape)} for {plan.n}x{plan.k} at {plan.bits} bit")
    if not plan.padded:
        return wp
    out = torch.full((plan.n_pad, plan.k_pad // pf), zero_word(plan.bits, plan.symmetric), dtype=torch.int32, device=wp.device)
    out[: plan.n, : plan.k // pf].copy_(wp)
    return out


def pad_scales(ws: torch.Tensor, plan: FitPlan, dtype: torch.dtype) -> torch.Tensor:
    """[N, G] (checkpoint dtype) -> [N', G'] in the Marlin scale dtype, padded with 0."""
    if tuple(ws.shape) != (plan.n, plan.groups):
        raise ValueError(f"marlin fit: weight_scale {tuple(ws.shape)} for {plan.n} x {plan.groups} groups")
    out = torch.zeros((plan.n_pad, plan.groups_pad), dtype=dtype, device=ws.device)
    out[: plan.n, : plan.groups].copy_(ws)
    return out


def pad_zeros(zp: torch.Tensor, plan: FitPlan) -> torch.Tensor:
    """int32 [N*b/32, G] (packed along N) -> [N'*b/32, G'], padded with zero points 0."""
    pf = 32 // plan.bits
    if tuple(zp.shape) != (plan.n // pf, plan.groups):
        raise ValueError(f"marlin fit: weight_zero_point {tuple(zp.shape)} for {plan.n}/{pf} x {plan.groups}")
    if not plan.padded:
        return zp
    out = torch.zeros((plan.n_pad // pf, plan.groups_pad), dtype=torch.int32, device=zp.device)
    out[: plan.n // pf, : plan.groups].copy_(zp)
    return out


# ---- the Marlin tensors ----------------------------------------------------------------------------------------------------
@dataclass
class MarlinFitTensors:
    w: torch.Tensor
    s: torch.Tensor
    zp: torch.Tensor
    g_idx: torch.Tensor
    sort: torch.Tensor
    workspace: torch.Tensor


def build_marlin(plan: FitPlan, wp: torch.Tensor, ws: torch.Tensor, zp: Optional[torch.Tensor], scale_dtype: torch.dtype,
                 *, repack=None, survivor=None) -> MarlinFitTensors:
    """The padded checkpoint tensors in GPTQ-Marlin's layout -- the same operations as the scheme's ``_repack_to_marlin``
    (transpose to [K*b/32, N], gptq_marlin_repack, marlin_permute_scales, marlin_zero_points(unpack_cols)) at (K', N').
    ``repack`` / ``survivor`` are injectable (unit tests: the numpy reference layout; H39: the tag-pool survivor copy)."""
    from flliper.srt.layers.quantization.marlin_utils import (
        marlin_make_workspace,
        marlin_permute_scales,
        marlin_zero_points,
    )
    from flliper.srt.layers.quantization.utils import unpack_cols

    keep = survivor if survivor is not None else (lambda t: t)
    dev = wp.device
    if repack is None:
        from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack as repack
    src = pad_packed(wp, plan).t().contiguous()
    w = keep(repack(src, torch.empty(0, dtype=torch.int32, device=dev), plan.k_pad, plan.n_pad, plan.bits))
    del src
    s = keep(marlin_permute_scales(pad_scales(ws, plan, scale_dtype).t().contiguous(), size_k=plan.k_pad, size_n=plan.n_pad,
                                   group_size=plan.group))
    if zp is not None and not plan.symmetric:
        z = pad_zeros(zp, plan)
        zm = keep(marlin_zero_points(unpack_cols(z.t(), plan.bits, plan.groups_pad, plan.n_pad), size_k=plan.groups_pad,
                                     size_n=plan.n_pad, num_bits=plan.bits))
    else:
        zm = keep(torch.empty(0, dtype=torch.int32, device=dev))
    g_idx = keep(torch.empty(0, dtype=torch.int32, device=dev))
    sort = keep(torch.empty(0, dtype=torch.int32, device=dev))
    if dev.type == "cuda":
        ws_ = keep(marlin_make_workspace(dev))
    else:
        ws_ = torch.empty(0, dtype=torch.int32)
    return MarlinFitTensors(w, s, zm, g_idx, sort, ws_)


def apply_marlin_fit(plan: FitPlan, t: MarlinFitTensors, wtype, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """y [.., N] = x [.., K] @ W^T on the fitted Marlin tensors: the activation zero-padded to K' (a transient [M, K'] only
    where K' > K), the padded N columns cut (a transient copy only where N' > N)."""
    from flliper.srt.layers.quantization.marlin_utils import apply_gptq_marlin_linear

    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[1] != plan.k:
        raise ValueError(f"marlin fit: activation K={x2.shape[1]} for a {plan.n}x{plan.k} layer")
    if plan.k_pad != plan.k:
        xp = x2.new_zeros((x2.shape[0], plan.k_pad))
        xp[:, : plan.k].copy_(x2)
        x2 = xp
    cut = plan.n_pad != plan.n
    y = apply_gptq_marlin_linear(
        input=x2, weight=t.w, weight_scale=t.s, weight_zp=t.zp, g_idx=t.g_idx, g_idx_sort_indices=t.sort,
        workspace=t.workspace, wtype=wtype, output_size_per_partition=plan.n_pad, input_size_per_partition=plan.k_pad,
        is_k_full=True, bias=None if cut else bias,
    )
    if cut:
        y = y[:, : plan.n].contiguous()
        if bias is not None:
            y.add_(bias)
    return y.reshape(*x.shape[:-1], plan.n)


# ---- the self-test --------------------------------------------------------------------------------------------------------
_VERDICT: Dict[tuple, Tuple[bool, str]] = {}


def selftest_block_rows() -> int:
    """FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS (default 2048): OUTPUT rows per reference block; 0 = the whole layer in one block."""
    from flliper.srt.environ import envs

    return int(envs.FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS.get())


def selftest(plan: FitPlan, t: MarlinFitTensors, wtype, wp: torch.Tensor, ws: torch.Tensor, zp: Optional[torch.Tensor],
             act_dtype: torch.dtype, rows: Sequence[int] = SELFTEST_ROWS, block_rows: Optional[int] = None) -> Tuple[bool, str]:
    """Marlin fit vs the exact dequant of the checkpoint tensors (the native route's ``dequant_ref``) at ``rows`` rows.

    formhp-hcmix-1031 (review 3, M2): the reference is built in blocks of ``block_rows`` OUTPUT rows (default
    ``FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS`` = 2048), not as one fp64 [N, K] matrix -- on a vocabulary-sized layer that was gigabytes on
    the card at load. Every output column is compared against its own block of the exact weight, so the verdict is the whole-layer one; the
    peak is block_rows x K x 8 B (+ the same for |W|). The kernel output of each test row count is computed once and kept in its own dtype."""
    from flliper.srt.layers.quantization.wna16_nbit_triton import LAYOUT_DENSE, dequant_ref

    dev = wp.device
    n = int(plan.n)
    blk = selftest_block_rows() if block_rows is None else int(block_rows)
    if blk <= 0 or blk >= n:
        blk = n
    pf = 32 // plan.bits
    if not plan.symmetric:
        # zero points are packed along N in whole words: a block starts and ends on a word boundary
        blk = max(pf, blk - blk % pf) if blk < n else n
    gen = torch.Generator(device=dev)
    gen.manual_seed(1031)
    xs, ys = [], []
    for m in rows:
        x = torch.randn((int(m), plan.k), generator=gen, device=dev, dtype=torch.float32).to(act_dtype)
        y = apply_marlin_fit(plan, t, wtype, x, None)
        if not bool(torch.isfinite(y).all()):
            return False, f"M={m}: non-finite output"
        xs.append(x.double())  # fp64 reference: exact products, no TF32 whatever the process' matmul precision
        ys.append(y)
    worst, where = 0.0, ""
    for a in range(0, n, blk):
        b = min(n, a + blk)
        zpb = None if plan.symmetric else zp[a // pf: -(-b // pf)]
        W = dequant_ref(wp[a:b], ws[a:b], bits=plan.bits, k=plan.k, group=plan.group, layout=LAYOUT_DENSE,
                        zero_point=zpb, zp_layout=LAYOUT_DENSE, dtype=torch.float64)
        for m, xf, y in zip(rows, xs, ys):
            ref = xf @ W.t()
            bound = xf.abs() @ W.abs().t()
            err = (y[:, a:b].double() - ref).abs()
            ratio = float((err / (SELFTEST_REL_TOL * bound + SELFTEST_ABS_TOL)).max())
            if ratio > worst:
                worst, where = ratio, f"M={m}"
            if ratio > 1.0:
                return False, (f"M={m} (output rows {a}..{b}): max err {float(err.max()):.3e} = {ratio:.2f} x tolerance "
                               "(2^-6 of |x|@|W|^T)")
        del W
    return True, f"worst {worst:.3f} x tolerance at {where} (M={','.join(str(int(m)) for m in rows)})"


def _signature(plan: FitPlan, ws: torch.Tensor, act_dtype: torch.dtype, dev: torch.device) -> tuple:
    return (plan, str(ws.dtype), str(act_dtype), str(dev))


# ---- the scheme hooks -----------------------------------------------------------------------------------------------------
_ARMED_SAID: set = set()


def note_armed(plan: FitPlan) -> None:
    if plan in _ARMED_SAID:
        return
    _ARMED_SAID.add(plan)
    logger.info("WNA16-MARLIN-FIT armed: %d-bit g%d %s, %s -> GPTQ-Marlin at the kernel's limits (checkpoint tensors as loaded "
                "until the self-test; FLLIPER_WNA16_MARLIN_FIT=0 = native)", plan.bits, plan.group,
                "symmetric" if plan.symmetric else "zero-point", plan.describe())


def finalize(scheme, layer: torch.nn.Module) -> None:
    """process_weights_after_loading of a fitted layer: build the Marlin tensors from the checkpoint tensors (as loaded),
    self-test the first layer of each signature, then replace the parameters -- or, on a failed self-test / no CUDA device,
    hand the untouched checkpoint tensors to the native route (``finalize_native``)."""
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W
    from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_nbit_native import finalize_native
    from flliper.srt.layers.quantization.utils import replace_parameter

    plan: FitPlan = scheme.fit
    wp = layer.weight_packed.data
    ws = layer.weight_scale.data
    zp = getattr(layer, "weight_zero_point", None)
    zp = zp.data if zp is not None else None
    act_dtype = getattr(scheme, "_fit_act_dtype", None) or torch.bfloat16

    def _native(why: str) -> None:
        logger.warning("WNA16-MARLIN-FIT -> native: %d-bit %dx%d (%s)", plan.bits, plan.n, plan.k, why)
        scheme.fit = None
        scheme.native = True
        finalize_native(scheme, layer)

    if wp.device.type != "cuda":
        _native("no CUDA device: GPTQ-Marlin is a CUDA kernel")
        return
    sig = _signature(plan, ws, act_dtype, wp.device)
    verdict = _VERDICT.get(sig)
    if verdict is not None and not verdict[0]:
        _native(f"self-test of this signature failed: {verdict[1]}")
        return

    def _build(stepped_out: bool):
        keep = (lambda t_: W._survivor(t_, stepped_out))
        t_ = build_marlin(plan, wp, ws, zp, act_dtype, survivor=keep)
        res = verdict
        if res is None:
            res = selftest(plan, t_, scheme.quant_type, wp, ws, zp, act_dtype)
        return t_, res

    try:
        if W.dense_repack_outside_pool_armed():
            from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

            with outside_tag_pool(reason="ct-dense-marlin-fit") as stepped_out:
                t, res = _build(bool(stepped_out))
        else:
            t, res = _build(False)
    except (RuntimeError, ValueError) as exc:
        # formhp-hcmix-1031 (review 3, M1): a kernel exception ("Invalid thread config ...", a shape the repack refuses, an OOM of the transient) is
        # a VERDICT, not a boot abort -- the checkpoint tensors are untouched (build_marlin only reads them), so the layer takes the native route
        # with the checkpoint's exact values, named. "CUDA error" is the exception to the exception: the context is gone, nothing after it is
        # sound, so it propagates. A failure of a signature that never had a verdict is recorded for the whole signature (every layer of it goes
        # native without a second attempt); a later layer's failure after an ok verdict falls back for that layer only.
        if "CUDA error" in str(exc):
            raise
        why = f"exception: {type(exc).__name__}: {exc}"
        if verdict is None:
            _VERDICT[sig] = (False, why)
            logger.error("WNA16-MARLIN-FIT SELFTEST FAILED: %d-bit g%d %s: %s -- every layer of this signature runs native",
                         plan.bits, plan.group, plan.describe(), why)
        else:
            logger.error("WNA16-MARLIN-FIT BUILD FAILED: %d-bit g%d %s: %s -- this layer runs native", plan.bits, plan.group,
                         plan.describe(), why)
        _native(why)
        return
    if verdict is None:
        _VERDICT[sig] = res
        if res[0]:
            logger.info("WNA16-MARLIN-FIT SELFTEST ok: %d-bit g%d %s, scales %s -> %s: %s", plan.bits, plan.group,
                        plan.describe(), ws.dtype, act_dtype, res[1])
        else:
            logger.error("WNA16-MARLIN-FIT SELFTEST FAILED: %d-bit g%d %s: %s -- every layer of this signature runs native",
                         plan.bits, plan.group, plan.describe(), res[1])
    if not res[0]:
        del t
        _native(f"self-test failed: {res[1]}")
        return
    replace_parameter(layer, "weight_packed", torch.nn.Parameter(t.w, requires_grad=False))
    replace_parameter(layer, "weight_scale", torch.nn.Parameter(t.s, requires_grad=False))
    if getattr(layer, "weight_zero_point", None) is not None:
        replace_parameter(layer, "weight_zero_point", torch.nn.Parameter(t.zp, requires_grad=False))
    layer._mfit = MarlinFitTensors(layer.weight_packed, layer.weight_scale, t.zp, t.g_idx, t.sort, t.workspace)
    type(scheme)._kernel_backends_being_used.add("marlin-fit")
    _note_layer(plan)


_LAYERS: Dict[FitPlan, int] = {}


def _note_layer(plan: FitPlan) -> None:
    _LAYERS[plan] = _LAYERS.get(plan, 0) + 1


def census() -> Dict[str, int]:
    """Layers on the fit so far (per process) and their padding bytes (FORMHP-PRECISION / tests)."""
    return {"layers": sum(_LAYERS.values()), "padded_layers": sum(c for p, c in _LAYERS.items() if p.padded),
            "pad_bytes": sum(c * p.pad_bytes() for p, c in _LAYERS.items())}


def apply(scheme, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return apply_marlin_fit(scheme.fit, layer._mfit, scheme.quant_type, x, bias)


def precision_label(plan: FitPlan) -> str:
    if not plan.padded:
        return f"w{plan.bits}a16-marlin(fit)"
    return f"w{plan.bits}a16-marlin(fit {plan.n}x{plan.k}->{plan.n_pad}x{plan.k_pad})"


# ---- planner: the padding from the checkpoint headers -----------------------------------------------------------------------
def _targets(qcfg: Mapping) -> Iterable[Tuple[Mapping, Sequence[str]]]:
    for grp in (qcfg.get("config_groups") or {}).values():
        w = grp.get("weights") or {}
        yield w, list(grp.get("targets") or [])


def _match(module: str, targets: Sequence[str]) -> bool:
    import re

    for t in targets:
        if t.startswith("re:"):
            if re.match(t[3:], module):
                return True
        elif t == module or t == "Linear":
            return True
    return False


def pad_rows(rows: Iterable[Tuple[str, Sequence[int], str]], qcfg: Mapping,
             skip=lambda name: False) -> Tuple[int, int, int]:
    """(pad bytes, fitted layers, padded layers) of the pack-quantized 4/8-bit linears in ``rows`` ((name, shape, dtype) of
    the safetensors headers) that miss the Python Marlin check and take the fit; ``skip(name)`` drops a tensor (experts...)."""
    from flliper.srt.layers.quantization.marlin_utils import check_marlin_supports_shape

    ignore = set(qcfg.get("ignore") or [])
    groups = list(_targets(qcfg))
    pad = fitted = padded = 0
    for name, shape, _dt in rows:
        if not name.endswith(".weight_packed") or len(shape) != 2 or skip(name):
            continue
        module = name[: -len(".weight_packed")]
        if module in ignore:
            continue
        spec = next((w for w, tg in groups if _match(module, tg)), None)
        if spec is None:
            continue
        bits = int(spec.get("num_bits") or 0)
        if bits not in MARLIN_BITS:
            continue
        group = spec.get("group_size")
        group = -1 if group in (None, 0) or spec.get("strategy") == "channel" else int(group)
        n, k = int(shape[0]), int(shape[1]) * 32 // bits
        ok, _why = check_marlin_supports_shape(n, k, k, group)
        if ok:
            continue
        plan, _r = plan_fit(bits, n, k, group, symmetric=bool(spec.get("symmetric", True)),
                            act_order=spec.get("actorder") == "group")
        if plan is None:
            continue
        fitted += 1
        if plan.padded:
            padded += 1
            pad += plan.pad_bytes()
    return pad, fitted, padded


def pad_bytes_from_checkpoint(model_dir: str, skip=None) -> Tuple[int, int, int]:
    """``pad_rows`` over the checkpoint at ``model_dir`` (headers + config.json only); (0, 0, 0) without a compressed-tensors
    pack-quantized config or with the fit switched off."""
    import json
    import os

    if not fit_armed():
        return 0, 0, 0
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return 0, 0, 0
    q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
    if not q or q.get("quant_method") != "compressed-tensors":
        return 0, 0, 0
    from flliper.srt.formhp_loader_plan import _safetensors_header

    with open(os.path.join(model_dir, "model.safetensors.index.json")) as handle:
        shards = sorted(set(json.load(handle)["weight_map"].values()))

    def _rows():
        for shard in shards:
            for name, meta in _safetensors_header(os.path.join(model_dir, shard)).items():
                if name != "__metadata__":
                    yield name, meta["shape"], meta["dtype"]

    return pad_rows(_rows(), q, skip=skip or (lambda name: False))


__all__ = [
    "FitPlan", "plan_fit", "fit_armed", "zero_word", "pad_packed", "pad_scales", "pad_zeros", "build_marlin", "apply_marlin_fit",
    "selftest", "finalize", "apply", "precision_label", "census", "pad_rows", "pad_bytes_from_checkpoint", "note_armed",
]
