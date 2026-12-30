# SPDX-License-Identifier: Apache-2.0
"""Humming route of the native N-bit dense linears (desk/formhp-w6gemm-1031).

Why (measured, formb boots): the int4 AutoRound checkpoint (Minachist) holds its dense set as int6 g64 (192 modules: GDN qkvz / out, attention qkv / o,
shared experts) and the native CUDA kernels of ``wna16_nbit.cuh`` compute it from the checkpoint bits (no Marlin type has 6 bit; int6
stays int6, never requantised, never widened). dense_ms int4 7.67 against 6.65 of the FP8 dense set on the same card: the 6-bit set reads 0.78 B per
weight against 1.0 B and is the slower of the two. Decode is bandwidth-bound, so 6 bit should be the faster one.

Fremdprojekte (searched before any own kernel, see the order's table): Humming (vllm-project/humming, Apache-2.0, ``humming-kernels`` on PyPI; in vLLM main as
``HummingLinearKernel`` for compressed-tensors WNA16 int5/6/7) is a JIT tensor-core GEMM for any weight type <= 8 bit with 16-bit activations: weights
as shipped, group scales, fp32 accumulation, stream-K, one tuned kernel per M range, sm_75 .. sm_121 (sm_120 through its sm_89 heuristics), CUDA-graph
capturable launches (``cuLaunchKernelEx`` on the current stream). Nothing is written here that the library already does: this module is the adapter.

LOSSLESS (read off the installed 0.1.10 sources, humming/utils/weight.py ``prepare_humming_weight`` and include/humming/kernel/process.cuh): for a 16-bit
activation (bf16 / fp16), a symmetric (no zero point) 6-bit weight sets ``should_preprocess_for_int2fp`` False (it is True only for bf16 with
more than 7 bits, or with a zero point and more than 6 bits, or for activations below 16 bit), so ``weight_repack_nk`` is a pure BIT PERMUTATION
of the compressed-tensors dense bitstream (the very tensor of the checkpoint: element e at bits [e*B, e*B+B) of the row, int32 [N, K*B/32]) into the
kernel's tile order; the codes stay unsigned and the kernel subtracts the zero point 2^(B-1) EXACTLY (``uint_to_f16``: code OR'd into the mantissa of
128.0 (bf16) / 1024.0 (fp16), minus (128 + 32): every integer of the 6-bit code space is exact in both). The weight the MMA multiplies with is
RN_16bit((c - 32) * s) with s the group scale in the activation dtype. The only value change of the route is the one every Marlin layer of the line has
(extended to the dense layers): the fp16 group scales go to the activation dtype (bf16: 3 mantissa bits, relative error <= 2^-8) and
the kernel rounds the product (c - 32) * s to the activation dtype once more (<= 2^-8): the weight it multiplies with is within 2^-7 relative of the
checkpoint's (measured on the real scales: 7.3e-3 worst case over 26 M weights), because the kernel multiplies the dequantised weight by a scale of
the activation dtype before the MMA. Against the 6-bit step of the checkpoint itself (1/32 of the group maximum) that is the noise the 8-bit Marlin
route had; the native kernels (scale exact in fp32 after the MMA) have none of it, the gate below quantifies the effect per signature. The load-time gate below grades the result against the exact fp64 dequant of the
checkpoint codes and its fp16 scales (tolerance 2^-6 of |x||W|^T, as the Marlin fit).

ADOPTION is a load-time verdict per signature (shape, bits, group, dtypes, card, Humming version): the layer's checkpoint tensors stay as loaded until
the first layer of its signature passed (a) the correctness gate (Humming vs the exact fp64 dequant at M = 1, 33, 200) and (b) the speed gate (Humming
vs the native kernels, CUDA events, M = 1 / 8 / 48 decode rows: geometric mean of the time ratio <= FLLIPER_WNA16_HUMMING_MARGIN; M = 2048 prefill:
at most FLLIPER_WNA16_HUMMING_PREFILL_SLACK slower than the native dequant + cuBLAS -- an adopted layer has no native codes left for prefill). A
failed gate, a missing Humming, a shape the kernel needs padded (N % 256, K % 128: padding would change the booked bytes), act-order / zero point,
a non-main thread (Humming's launcher asserts the main thread), an exception of the JIT: the layer stays on the native route with the
checkpoint's exact values, NAMED (WNA16-HUMMING ...). "CUDA error" is the exception to the exception (context gone) and propagates.

Notaus FLLIPER_WNA16_HUMMING=0 (default ON): the native route for every layer, byte-identical to before this order. Humming is never imported
at process start (its import spawns background JIT builds): only the first eligible layer imports it.

Image / host requirements (named, not hidden): ``humming-kernels>=0.1.10`` with ``cuda-bindings``, ``jinja2``, ``pyelftools``, ``filelock``; at run time
``g++`` and the CUDA headers (nvrtc.h, cuda/std) -- the same toolchain the line's own JIT kernels already need. The JIT compiles one cubin per
(layer meta, M range) and caches it under ``HUMMING_CACHE_DIR`` (default ``~/.humming/cache``): persist that directory across boots or the first boot
compiles everything again.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MIN_HUMMING = (0, 1, 10)
#: compute capabilities with a Humming heuristics class (humming/tune/__init__.py ``heuristics_map``)
SUPPORTED_SM = (75, 80, 86, 87, 89, 90, 100, 103, 120, 121)
PAD_N = 256  # vLLM's prepare_humming_layer: pad_n_to_multiple / pad_k_to_multiple -- a layer that needs padding is not adopted
PAD_K = 128
SELFTEST_ROWS = (1, 33, 200)
SELFTEST_REL_TOL = 2.0**-6
SELFTEST_ABS_TOL = 1e-6
SPEED_ROWS = (1, 8, 48)
PREFILL_ROWS = 2048
MAX_DECODE_RATIO = 1.25  # no single decode row count may be more than this much slower than native
GATE_REPS = 15

#: verdict per signature: (adopt, why, numbers)
_VERDICT: Dict[tuple, Tuple[bool, str]] = {}
_LAYERS = {"layers": 0, "bytes": 0}
_PROBE: Optional[Tuple[bool, str]] = None
_HM = None  # (HummingMethod, BaseWeightSchema, HummingInputSchema) after the first import


def armed() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_WNA16_HUMMING.get())


def bits_routed() -> frozenset:
    from flliper.srt.environ import envs

    raw = str(envs.FLLIPER_WNA16_HUMMING_BITS.get() or "")
    return frozenset(int(t) for t in raw.replace(" ", "").split(",") if t)


def _parse_version(v: str) -> Tuple[int, ...]:
    out = []
    for part in v.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def probe() -> Tuple[bool, str]:
    """(usable, why): the package and its toolchain are installed. Never imports humming itself (its import spawns background builds)."""
    global _PROBE
    if _PROBE is not None:
        return _PROBE
    import importlib.util

    try:
        if importlib.util.find_spec("humming") is None:
            _PROBE = (False, "humming-kernels is not installed in this image")
            return _PROBE
        if importlib.util.find_spec("cuda.bindings") is None:
            _PROBE = (False, "cuda-bindings (cuda-python) is not installed: Humming loads its cubins through it")
            return _PROBE
        import importlib.metadata as md

        ver = md.version("humming-kernels")
        if _parse_version(ver) < MIN_HUMMING:
            _PROBE = (False, f"humming-kernels {ver} < {'.'.join(map(str, MIN_HUMMING))} (the release this adapter was read and built against)")
            return _PROBE
        _PROBE = (True, f"humming-kernels {ver}")
    except Exception as exc:  # noqa: BLE001 -- an instrument of availability: any failure of the lookup is "not usable", named
        _PROBE = (False, f"humming-kernels lookup failed: {type(exc).__name__}: {exc}")
    return _PROBE


def _humming():
    """The (lazy) Humming symbols; the first call imports the package."""
    global _HM
    if _HM is None:
        from humming.layer import HummingMethod
        from humming.schema import BaseWeightSchema, HummingInputSchema

        _HM = (HummingMethod, BaseWeightSchema, HummingInputSchema)
    return _HM


@dataclass(frozen=True)
class Signature:
    bits: int
    group: int
    n: int
    k: int
    scale_dtype: str
    act_dtype: str
    device: str
    humming: str


def eligible(scheme, layer: torch.nn.Module) -> Tuple[bool, str]:
    """Can this native N-bit layer go to Humming without changing a booked byte or a value (beyond the scale dtype)?"""
    from flliper.srt.layers.quantization.wna16_nbit_triton import LAYOUT_DENSE

    if not armed():
        return False, "FLLIPER_WNA16_HUMMING=0"
    bits = int(scheme.src_num_bits)
    if bits not in bits_routed():
        return False, f"{bits}-bit is not in FLLIPER_WNA16_HUMMING_BITS"
    if not getattr(scheme, "symmetric", True):
        return False, "zero-point layers are not routed (the repack takes a symmetric code space only here)"
    if getattr(layer, "weight_g_idx", None) is not None:
        return False, "act-order (g_idx): Humming does not support it"
    if getattr(layer, "weight_zero_point", None) is not None:
        return False, "zero point present"
    if getattr(layer, "_nbit_layout", None) != LAYOUT_DENSE:
        return False, "per-word packing: Humming's repack reads the dense bitstream"
    group = int(getattr(layer, "_nbit_group", -1))
    n, k = int(layer._nbit_n), int(layer._nbit_k)
    if group <= 0 or group >= k:
        return False, f"channel scales (group {group}) are not routed"
    if k % group:
        return False, f"K {k} is no multiple of the group {group}"
    if group < 16 or group & (group - 1):
        return False, f"group {group}: Humming takes a power-of-two group >= 16"
    if n % PAD_N or k % PAD_K:
        return False, f"{n}x{k} needs padding to {PAD_N}x{PAD_K} (padded bytes would not be the booked bytes)"
    wp = layer.weight_packed
    if tuple(wp.shape) != (n, k * bits // 32) or wp.dtype != torch.int32:
        return False, f"weight_packed {tuple(wp.shape)} {wp.dtype} is not the dense bitstream [{n}, {k * bits // 32}]"
    sm = _cuda_sm(wp)
    if sm is None:
        return False, "no CUDA device"
    if sm not in SUPPORTED_SM:
        return False, f"no Humming heuristics for sm_{sm}"
    if threading.current_thread() is not threading.main_thread():
        return False, "not the main thread (Humming's launcher asserts it)"
    return True, ""


def _cuda_sm(t: torch.Tensor) -> Optional[int]:
    """Compute capability (x10) of the card holding ``t``; None for a host tensor. A seam: tests fake it."""
    if t.device.type != "cuda":
        return None
    cap = torch.cuda.get_device_capability(t.device)
    return cap[0] * 10 + cap[1]


def _device_ctx(dev: torch.device):
    """``torch.cuda.device(dev)`` for a card, a no-op for a host tensor (tests)."""
    import contextlib

    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def _signature(scheme, layer, act_dtype) -> Signature:
    ok, ver = probe()
    return Signature(int(scheme.src_num_bits), int(layer._nbit_group), int(layer._nbit_n), int(layer._nbit_k),
                     str(layer.weight_scale.dtype), str(act_dtype), str(layer.weight_packed.device), ver)


class _Holder(torch.nn.Module):
    """The parameter holder Humming's layer methods work on (``weight``, ``weight_scale``, ``locks``, ``humming_metas``). It is NOT a submodule of the
    layer: the layer's own parameters stay the registered ones."""


class HummingState:
    """What an adopted layer runs: the Humming-format tensors (shared with the layer's ``weight_packed`` / ``weight_scale``) and the call recipe."""

    def __init__(self, holder, cc: str, n: int, k: int, bits: int, group: int, act_dtype: torch.dtype, nbytes: int):
        self.holder, self.cc, self.n, self.k, self.bits, self.group, self.act_dtype, self.nbytes = holder, cc, n, k, bits, group, act_dtype, nbytes

    def run(self, x2: torch.Tensor) -> torch.Tensor:
        method = _humming()[0]
        return method.forward_layer(layer=self.holder, inputs=x2, compute_config=self.cc)

    def apply(self, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        x2 = x.reshape(-1, self.k)
        odt = x.dtype
        if x2.dtype != self.act_dtype:
            x2 = x2.to(self.act_dtype)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if x2.shape[0] == 0:
            y = x2.new_empty((0, self.n))
        else:
            y = self.run(x2)
        if bias is not None:
            y = y + bias.to(y.dtype)
        if y.dtype != odt:
            y = y.to(odt)
        return y.reshape(*x.shape[:-1], self.n)


def _build(scheme, layer, act_dtype: torch.dtype, survivor) -> HummingState:
    """Humming-format tensors from the layer's checkpoint tensors (read only; nothing of the layer changes)."""
    method, weight_schema_cls, input_schema_cls = _humming()
    bits, group = int(scheme.src_num_bits), int(layer._nbit_group)
    n, k = int(layer._nbit_n), int(layer._nbit_k)
    dev = layer.weight_packed.device
    wp = layer.weight_packed.data
    ws = layer.weight_scale.data
    with _device_ctx(dev):
        schema = weight_schema_cls.from_config({"quant_method": "humming", "dtype": f"int{bits}", "group_size": group})
        # Variante A (for Dense too): the group scales go to the activation dtype, as on every Marlin layer of the line
        tensors = {"weight": wp.contiguous(), "weight_scale": ws.to(act_dtype).contiguous()}
        schema, tensors = schema.convert_humming(tensors=tensors, shape_n_stacks=[n], shape_k_stacks=[k], param_dtype=act_dtype)
        holder = _Holder()
        for name, t in tensors.items():
            setattr(holder, name, torch.nn.Parameter(t, requires_grad=False))
        meta = method.prepare_layer_meta(
            layer=holder, shape_n=n, shape_k=k, weight_schema=schema, input_schema=input_schema_cls(),
            pad_n_to_multiple=PAD_N, pad_k_to_multiple=PAD_K, has_bias=False, torch_dtype=act_dtype)
        if meta.pad_shape_n or meta.pad_shape_k:
            raise ValueError(f"Humming pads {n}x{k} by {meta.pad_shape_n}x{meta.pad_shape_k}: not routed")
        method.transform_humming_layer(holder)
        w, s = holder.weight.data, holder.weight_scale.data
        nbytes = int(w.numel()) * w.element_size() + int(s.numel()) * s.element_size()
        want = n * k * bits // 8 + n * (k // group) * torch.tensor([], dtype=act_dtype).element_size()
        if nbytes != want:
            raise ValueError(f"Humming holds {nbytes} B for {n}x{k} int{bits} g{group}, the checkpoint books {want} B: not routed")
        holder.weight = torch.nn.Parameter(survivor(w), requires_grad=False)
        holder.weight_scale = torch.nn.Parameter(survivor(s), requires_grad=False)
        holder.register_buffer("locks", survivor(torch.zeros(1024, dtype=torch.int32, device=dev)))
    cc = json.dumps({"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": "dense"})
    return HummingState(holder, cc, n, k, bits, group, act_dtype, nbytes)


def correctness(scheme, layer, st: HummingState, rows: Sequence[int] = SELFTEST_ROWS) -> Tuple[bool, str]:
    """Humming vs the exact fp64 dequant of the checkpoint codes and fp16 scales (the native route's ``dequant_ref``), in blocks of output rows."""
    from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_marlin_fit import selftest_block_rows
    from flliper.srt.layers.quantization.wna16_nbit_triton import LAYOUT_DENSE, dequant_ref

    dev = layer.weight_packed.device
    wp, ws = layer.weight_packed.data, layer.weight_scale.data
    n, k = st.n, st.k
    blk = selftest_block_rows()
    if blk <= 0 or blk >= n:
        blk = n
    gen = torch.Generator(device=dev)
    gen.manual_seed(1031)
    xs, ys = [], []
    for m in rows:
        x = torch.randn((int(m), k), generator=gen, device=dev, dtype=torch.float32).to(st.act_dtype)
        y = st.run(x)
        if not bool(torch.isfinite(y).all()):
            return False, f"M={m}: non-finite output"
        xs.append(x.double())
        ys.append(y)
    worst, where = 0.0, ""
    for a in range(0, n, blk):
        b = min(n, a + blk)
        W = dequant_ref(wp[a:b], ws[a:b], bits=st.bits, k=k, group=st.group, layout=LAYOUT_DENSE, zero_point=None,
                        zp_layout=LAYOUT_DENSE, dtype=torch.float64)
        for m, xf, y in zip(rows, xs, ys):
            ref = xf @ W.t()
            bound = xf.abs() @ W.abs().t()
            err = (y[:, a:b].double() - ref).abs()
            ratio = float((err / (SELFTEST_REL_TOL * bound + SELFTEST_ABS_TOL)).max())
            if ratio > worst:
                worst, where = ratio, f"M={m}"
            if ratio > 1.0:
                return False, f"M={m} (output rows {a}..{b}): max err {float(err.max()):.3e} = {ratio:.2f} x tolerance (2^-6 of |x|@|W|^T)"
        del W
    return True, f"worst {worst:.3f} x tolerance at {where} (M={','.join(str(int(m)) for m in rows)})"


def _time_us(fn, reps: int = GATE_REPS) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts)


def speed_verdict(t_nat: Dict[int, float], t_hum: Dict[int, float], margin: float, slack: float) -> Tuple[bool, str]:
    """The gate arithmetic, host numbers only (tests drive it with fabricated times)."""
    ratios = [t_hum[m] / t_nat[m] for m in SPEED_ROWS]
    gm = 1.0
    for r in ratios:
        gm *= r
    gm = gm ** (1.0 / len(ratios))
    pre = t_hum[PREFILL_ROWS] / t_nat[PREFILL_ROWS]
    txt = (f"decode ratio humming/native " + ", ".join(f"M={m}: {r:.2f}" for m, r in zip(SPEED_ROWS, ratios)) +
           f" (geomean {gm:.2f}, need <= {margin:.2f}, none > {MAX_DECODE_RATIO:.2f}); prefill M={PREFILL_ROWS}: {pre:.2f} (need <= {slack:.2f}); "
           "us native " + "/".join(f"{t_nat[m]:.1f}" for m in (*SPEED_ROWS, PREFILL_ROWS)) +
           " humming " + "/".join(f"{t_hum[m]:.1f}" for m in (*SPEED_ROWS, PREFILL_ROWS)))
    if gm > margin:
        return False, "decode not faster than the native kernels: " + txt
    if max(ratios) > MAX_DECODE_RATIO:
        return False, "a decode row count is much slower than the native kernels: " + txt
    if pre > slack:
        return False, "prefill slower than the native dequant + cuBLAS: " + txt
    return True, txt


def speed(scheme, layer, st: HummingState, act_dtype: torch.dtype) -> Tuple[bool, str]:
    from flliper.srt.environ import envs
    from flliper.srt.layers.quantization.compressed_tensors.schemes.wna16_nbit_native import apply_native

    dev = layer.weight_packed.device
    k = st.k
    gen = torch.Generator(device=dev)
    gen.manual_seed(2031)
    t_nat: Dict[int, float] = {}
    t_hum: Dict[int, float] = {}
    for m in (*SPEED_ROWS, PREFILL_ROWS):
        x = torch.randn((m, k), generator=gen, device=dev, dtype=torch.float32).to(act_dtype)
        reps = GATE_REPS if m < 1024 else 5
        t_nat[m] = _time_us(lambda: apply_native(scheme, layer, x, None), reps)
        t_hum[m] = _time_us(lambda: st.run(x), reps)
    return speed_verdict(t_nat, t_hum, float(envs.FLLIPER_WNA16_HUMMING_MARGIN.get()), float(envs.FLLIPER_WNA16_HUMMING_PREFILL_SLACK.get()))


def finalize(scheme, layer: torch.nn.Module) -> bool:
    """After ``finalize_native``: adopt Humming for this layer or leave the native tensors and route untouched. True = adopted."""
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16 as W
    ok, why = eligible(scheme, layer)
    if not ok:
        if why != "FLLIPER_WNA16_HUMMING=0" and _say_once(("ineligible", int(scheme.src_num_bits), why)):
            logger.info("WNA16-HUMMING skipped: %d-bit %sx%s: %s", scheme.src_num_bits, getattr(layer, "_nbit_n", "?"),
                        getattr(layer, "_nbit_k", "?"), why)
        return False
    have, ver = probe()
    if not have:
        if _say_once(("missing", ver)):
            logger.warning("WNA16-HUMMING unavailable: %s -- the native N-bit kernels compute every layer (install humming-kernels in the "
                           "image, FLLIPER_WNA16_HUMMING=0 silences this line)", ver)
        return False
    act_dtype = getattr(layer, "_nbit_params_dtype", None) or torch.bfloat16
    if act_dtype not in (torch.float16, torch.bfloat16):
        return False
    sig = _signature(scheme, layer, act_dtype)
    verdict = _VERDICT.get(sig)
    if verdict is not None and not verdict[0]:
        return False

    dev = layer.weight_packed.device

    def _go(stepped_out: bool):
        keep = (lambda t_: W._survivor(t_, stepped_out))
        st_ = _build(scheme, layer, act_dtype, keep)
        res_ = verdict
        if res_ is None:
            res_ = correctness(scheme, layer, st_)
            if res_[0]:
                from flliper.srt.environ import envs

                if bool(envs.FLLIPER_WNA16_HUMMING_GATE.get()):
                    sp = speed(scheme, layer, st_, act_dtype)
                    res_ = (sp[0], ("speed gate: " + sp[1]) if not sp[0] else (res_[1] + "; " + sp[1]))
        return st_, res_

    try:
        with _device_ctx(dev):
            if W.dense_repack_outside_pool_armed():
                from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

                with outside_tag_pool(reason="ct-dense-humming") as stepped_out:
                    st, res = _go(bool(stepped_out))
            else:
                st, res = _go(False)
    except Exception as exc:  # noqa: BLE001 -- a third-party JIT kernel library: API drift (AttributeError / KeyError), a failed NVRTC build, an OOM
        # of the transient are all VERDICTS, not a boot abort (the checkpoint tensors are untouched: _build only reads them), named below
        if "CUDA error" in str(exc):
            raise
        why = f"exception: {type(exc).__name__}: {exc}"
        if verdict is None:
            _VERDICT[sig] = (False, why)
            logger.error("WNA16-HUMMING GATE FAILED: %d-bit g%d %dx%d: %s -- every layer of this signature runs native", sig.bits,
                         sig.group, sig.n, sig.k, why)
        else:
            logger.error("WNA16-HUMMING BUILD FAILED: %d-bit g%d %dx%d: %s -- this layer runs native", sig.bits, sig.group, sig.n, sig.k, why)
        return False
    if verdict is None:
        _VERDICT[sig] = res
        if res[0]:
            logger.info("WNA16-HUMMING GATE ok: %d-bit g%d %dx%d %s scales %s -> %s (%s): %s", sig.bits, sig.group, sig.n, sig.k, dev,
                        sig.scale_dtype, act_dtype, sig.humming, res[1])
        else:
            logger.warning("WNA16-HUMMING GATE refused: %d-bit g%d %dx%d %s: %s -- every layer of this signature runs native", sig.bits,
                           sig.group, sig.n, sig.k, dev, res[1])
    if not res[0]:
        del st
        return False
    # NOT ``replace_parameter``: its in-place branch (same type, dtype and storage size) would ``copy_`` a [K/16, 3N] tile-order tensor over the
    # [N, K*6/32] checkpoint one (same bytes, another shape). The names stay, the Parameter objects are new.
    layer.register_parameter("weight_packed", torch.nn.Parameter(st.holder.weight.data, requires_grad=False))
    layer.register_parameter("weight_scale", torch.nn.Parameter(st.holder.weight_scale.data, requires_grad=False))
    st.holder.weight = layer.weight_packed
    st.holder.weight_scale = layer.weight_scale
    layer._humming = st
    type(scheme)._kernel_backends_being_used.add("humming")
    _LAYERS["layers"] += 1
    _LAYERS["bytes"] += st.nbytes
    return True


_SAID: set = set()


def _say_once(key) -> bool:
    if key in _SAID:
        return False
    _SAID.add(key)
    return True


def census() -> Dict[str, int]:
    """Layers on Humming so far (per process) and their held bytes."""
    return dict(_LAYERS)


def precision_label(layer: torch.nn.Module) -> Optional[str]:
    st = getattr(layer, "_humming", None)
    if st is None:
        return None
    return f"w{st.bits}a16-humming(dense,g{st.group},{str(st.act_dtype).replace('torch.', '')})"


__all__ = ["armed", "probe", "eligible", "finalize", "HummingState", "census", "precision_label", "speed_verdict"]
