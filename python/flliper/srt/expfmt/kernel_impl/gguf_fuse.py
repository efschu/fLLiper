# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufops-1031: the small-op chain of the GGUF tier call (``gguf_arena._llama``) as FOUR Triton launches.

formb225 (GGUF IQ4_XS)
GRAPHCLOCK median ``host_marlin_ms`` 14.05 at 24 experts against NVFP4's 4.01 at 33, 3080 peer ``compute_layer_us`` 441-443 against 57-67. Besides the
llama.cpp GEMMs (gguf_arena.kernel_for) one tier call launched ~50 tiny torch kernels per layer and tier -- inside the CUDA graph each is a graph
node of 2-4 us of launch latency for a few KB of work: the routing prep (casts, ``>= 0``, ``where`` x3, ``zeros(())`` x2, ``full_like``), the
alignment sanitiser (arange, mul, compare x2, or, masked_fill), the skipped lanes' ``where`` on g / u / y (+ 3 ``zeros(())``), ggml's SwiGLU as
five ops (neg, exp, add, div, mul) and the weighted sum over K as 1 + 2 (K - 1) ops (19 at K = 10). Four launches replace them, op for op the same
arithmetic:

* :func:`prep`      -- ``live = ids >= 0``; ``safe = where(live, ids, 0)``; ``ids_live = where(live, ids, -1)``; ``w = where(live, w, +0.0)`` as fp32.
* :func:`sanitize`  -- ``expert_ids`` of the align kernel made safe for the MMQ kernels (``gguf.sanitize_moe_expert_ids``, integer logic).
* :func:`swiglu`    -- ``h = (g / (1 + expf(-g))) * u`` per element, the dead lanes' row written +0.0 (the old ``where(lm, g, 0)`` /
  ``where(lm, u, 0)`` feeding the same formula gave +0.0 as well).
* :func:`ksum`      -- ``out = y0 * w0; out = out + y_k * w_k`` for k = 1..K-1 in slot order (build_moe_ffn's ggml_add chain), the dead lanes' y
  rows zeroed where the MMQ kernels left them unwritten, then the optional ``* routed_scaling_factor``, ``+ add.to(float32)`` and the output cast --
  every one of the old tail's separate torch kernels folded into the same program.

Arithmetic (why the bits equal the torch chain): every torch kernel of the chain rounds its result to fp32 before the next one reads it. Here the
same IEEE-754 round-to-nearest operations run back to back in registers and the compiler is forbidden to fuse any two of them: the kernels launch with
``enable_fp_fusion=False`` (no mul + add -> fma contraction), the division is libdevice's ``div_rn``, ``expf`` is libdevice's ``__nv_expf`` -- the very
function CUDA's ``expf`` (and so ``torch.exp`` on a float tensor) resolves to. Whether this holds on a given card is not left to this argument:
:func:`selftest` runs every kernel against the old torch chain (ids and weights equal, values within :data:`TOL`) on the card at weight-load time (``gguf_arena.prepare_types``
-> :func:`prepare`) and a mismatch switches the fused chain off for the process (named log line, the old chain serves). A capture before the verdict keeps
the old chain.

Switch: ``FLLIPER_FORMHP_GGUF_FUSE`` (default on; 0 = the old chain, A/B only). CUDA-graph safe: device-only, no host read, no data-dependent
shapes; compiled at the load-time self-test (the first eager call), never inside a capture.

Fremdprojekte: searched sgl-kernel ``moe_sum_reduce`` (no weights, no lane mask, bf16/fp16 hot path, accumulation flags not ours), jit_kernel
``silu_and_mul`` (expert-filtered, but ``--use_fast_math`` on sm_8x/9x = another ``expf`` / division than the llama arithmetic, and a fusable
``1 + expf`` contraction), vLLM / sglang ``fused_moe`` epilogs (bf16, topk-weight multiply inside the GEMM), llama.cpp ``ggml_swiglu`` CUDA op (the
same formula, standalone op); none gives the lane mask + ordered fp32 weighted sum + cast in one program. ``grouped_gpu._det_expf`` is the CPU door's
bit pattern (formhp_det_exp.h), not CUDA's expf. Nothing imported.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- no triton: the old chain serves
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

log = logging.getLogger(__name__)

__all__ = ["fuse_env_on", "fuse_active", "prepare", "selftest", "prep", "sanitize", "swiglu", "ksum", "state", "reset_state",
           "price_env_on", "price_verdict", "fused_priced"]

def _launch_options() -> dict:
    """The compile options every launch of this module carries: no mul + add -> fma contraction (``enable_fp_fusion``) and no flush-to-zero in
    libdevice (``enable_reflect_ftz``: Triton's default flushes denormals in ``fma`` / ``div`` / ``cvt``, CUDA's ``expf`` and ``/`` do not -- PTX of
    both compared: with the option off Triton's ``expf`` is instruction for instruction nvcc's, ``div.rn.f32``, ``add.rn.f32``, ``mul.rn.f32``).
    A Triton without ``enable_reflect_ftz`` returns ``{}`` -> :func:`fuse_active` stays False (the old chain serves; named in the log)."""
    if not _HAS_TRITON:
        return {}
    try:
        import dataclasses

        from triton.backends.nvidia.compiler import CUDAOptions

        names = {f.name for f in dataclasses.fields(CUDAOptions)}
    except Exception:  # noqa: BLE001
        return {}
    if "enable_fp_fusion" not in names or "enable_reflect_ftz" not in names:
        return {}
    return {"enable_fp_fusion": False, "enable_reflect_ftz": False}


_OPTS = _launch_options()
_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_NO_FUSION = _OPTS
_BLOCK = 1024
_BLOCK_I = 256
_BLOCK_H = 256

#: device index -> None (no verdict yet) | "ok" | the named reason the fused chain is off on that card
_STATE: dict = {}
_WARNED: dict = {}


def fuse_env_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_FUSE`` (default on): the fused small-op chain of the GGUF tier call. 0 = the old torch chain (A/B only)."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_FUSE", "1")).strip().lower() not in ("0", "false", "off", "no")


def state() -> dict:
    return dict(_STATE)


def reset_state() -> None:
    _STATE.clear()
    _WARNED.clear()


def _dev_key(device) -> int:
    d = torch.device(device)
    return int(d.index if d.index is not None else torch.cuda.current_device())


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


if _HAS_TRITON:
    # runtime ints / floats are NOT specialised (divisible-by-16 / ==1 variants): the load-time self-test compiles exactly the variants a captured
    # window will launch -- a compile inside a capture is what this keeps out

    @triton.jit(do_not_specialize=["n"])
    def _prep_kernel(IDS, W, SAFE, LIVEI, WOUT, n, WITH_LIVE: tl.constexpr, BLOCK: tl.constexpr):
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        i = tl.load(IDS + off, mask=m, other=0).to(tl.int32)  # int64 topk ids: the old ``ids.to(torch.int32)``
        w = tl.load(W + off, mask=m, other=0.0).to(tl.float32)
        live = i >= 0
        tl.store(SAFE + off, tl.where(live, i, 0), mask=m)
        tl.store(WOUT + off, tl.where(live, w, 0.0), mask=m)
        if WITH_LIVE:
            tl.store(LIVEI + off, tl.where(live, i, -1), mask=m)

    @triton.jit(do_not_specialize=["n", "block_size", "num_experts"])
    def _sanitize_kernel(EX, NPP, OUT, n, block_size, num_experts, BLOCK: tl.constexpr):
        b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = b < n
        e = tl.load(EX + b, mask=m, other=0)
        npp = tl.load(NPP)
        trailing = (b * block_size) >= npp
        tl.store(OUT + b, tl.where(trailing | (e >= num_experts), -1, e), mask=m)

    @triton.jit(do_not_specialize=["I", "ld", "limit"])
    def _swiglu_kernel(GU, LIVEI, HOUT, I, ld, limit, MASK: tl.constexpr, CLAMP: tl.constexpr, INTERP: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < I
        if MASK:
            alive = tl.load(LIVEI + r) >= 0
            m_load = m & alive
        else:
            m_load = m
        g = tl.load(GU + r * ld + c, mask=m_load, other=0.0)
        u = tl.load(GU + r * ld + I + c, mask=m_load, other=0.0)
        if CLAMP:  # comparisons, not minimum / maximum: a NaN stays one, as torch's clamp leaves it
            g = tl.where(g > limit, limit, g)
            u = tl.where(u > limit, limit, tl.where(u < -limit, -limit, u))
        if INTERP:  # the CPU interpreter has no libdevice (numpy's expf / IEEE division): tests only, never a card
            e = tl.exp(-g)
            q = g / (1.0 + e)
        else:
            e = libdevice.exp(-g)  # CUDA's expf
            q = libdevice.div_rn(g, 1.0 + e)  # IEEE division, as torch's ``/``
        h = q * u
        if MASK:
            h = tl.where(alive, h, 0.0)  # a dead lane: +0.0, as g = u = 0 gave (0 / 2) * 0
        tl.store(HOUT + r * I + c, h, mask=m)

    @triton.jit(do_not_specialize=["K", "HID", "rsf"])
    def _ksum_kernel(Y, W, LIVEI, ADD, OUT, K, HID, rsf, MASK: tl.constexpr, HAS_RSF: tl.constexpr, HAS_ADD: tl.constexpr,
                     BLOCK: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < HID
        base = t * K
        y = tl.load(Y + base * HID + c, mask=m, other=0.0)
        if MASK:
            y = tl.where(tl.load(LIVEI + base) >= 0, y, 0.0)  # unwritten rows of a skipped lane -> exact 0
        acc = y * tl.load(W + base)
        for k in range(1, K):
            yk = tl.load(Y + (base + k) * HID + c, mask=m, other=0.0)
            if MASK:
                yk = tl.where(tl.load(LIVEI + base + k) >= 0, yk, 0.0)
            acc = acc + yk * tl.load(W + base + k)
        if HAS_RSF:
            acc = acc * rsf
        if HAS_ADD:
            acc = acc + tl.load(ADD + t * HID + c, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + t * HID + c, acc.to(OUT.dtype.element_ty), mask=m)


def _c(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def prep(ids_local: torch.Tensor, topk_weights: torch.Tensor, with_live: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """``(safe_ids int32 [T, K], ids_live int32 [T, K] or None, weights fp32 [T, K])`` of one tier call, one launch.
    ``safe`` = ids with dead lanes on slot 0, ``ids_live`` = dead lanes -1 (only built when ``with_live``), ``weights`` = +0.0 on dead lanes."""
    ids, w = _c(ids_local), _c(topk_weights)
    n = int(ids.numel())
    safe = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    wout = torch.empty(ids.shape, dtype=torch.float32, device=ids.device)
    live = torch.empty(ids.shape, dtype=torch.int32, device=ids.device) if with_live else safe
    _prep_kernel[(triton.cdiv(n, _BLOCK),)](ids, w, safe, live, wout, n, WITH_LIVE=bool(with_live), BLOCK=_BLOCK, num_warps=4,
                                            **_NO_FUSION)
    return safe, (live if with_live else None), wout


def sanitize(expert_ids: torch.Tensor, num_tokens_post_padded: torch.Tensor, block_size: int, num_experts: int) -> torch.Tensor:
    """``gguf.sanitize_moe_expert_ids`` in one launch: blocks that start at or past the post-pad count, and ids ``>= num_experts``, become -1."""
    ex = _c(expert_ids)
    n = int(ex.numel())
    out = torch.empty_like(ex)
    npp = num_tokens_post_padded if num_tokens_post_padded.dtype == torch.int32 else num_tokens_post_padded.to(torch.int32)
    _sanitize_kernel[(triton.cdiv(n, _BLOCK),)](ex, npp, out, n, int(block_size), int(num_experts), BLOCK=_BLOCK, num_warps=4, **_NO_FUSION)
    return out


def swiglu(gu: torch.Tensor, inter: int, ids_live: Optional[torch.Tensor], limit: float = 0.0) -> torch.Tensor:
    """``h [R, inter] fp32`` = ggml's SwiGLU of ``gu [R, 2 * inter]`` (gate columns first, then up), one launch; rows whose ``ids_live`` entry is
    < 0 (a lane the MMQ kernels skipped: its ``gu`` row is unwritten) are +0.0. ``limit`` > 0 = the expert kind's activation limit c:
    ``silu(min(gate, c)) * clip(up, -c, c)``."""
    gu = _c(gu)
    rows = int(gu.shape[0])
    h = torch.empty((rows, int(inter)), dtype=torch.float32, device=gu.device)
    live = ids_live if ids_live is not None else gu
    _swiglu_kernel[(rows, triton.cdiv(int(inter), _BLOCK_I))](gu, live, h, int(inter), int(gu.shape[1]), float(limit), MASK=ids_live is not None,
                                                              CLAMP=float(limit) > 0.0, INTERP=_INTERP,
                                                              BLOCK=_BLOCK_I, num_warps=2, **_NO_FUSION)
    return h


def ksum(y: torch.Tensor, weights: torch.Tensor, ids_live: Optional[torch.Tensor], tokens: int, top_k: int, rsf: Optional[float],
         add: Optional[torch.Tensor], out_dtype: torch.dtype) -> torch.Tensor:
    """``out [T, H]`` = the weighted sum over the K lanes of ``y [T * K, H]`` in slot order (``y0 * w0``, then ``+ y_k * w_k``), dead lanes' rows
    (``ids_live`` < 0) read as 0, then ``* rsf`` (None = 1), ``+ add.to(float32)`` (None = no add), cast to ``out_dtype``: one launch."""
    y = _c(y)
    hid = int(y.shape[1])
    out = torch.empty((int(tokens), hid), dtype=out_dtype, device=y.device)
    a = _c(add) if add is not None else y
    live = ids_live if ids_live is not None else y
    _ksum_kernel[(int(tokens), triton.cdiv(hid, _BLOCK_H))](y, weights, live, a, out, int(top_k), hid, float(rsf) if rsf is not None else 1.0,
                                                           MASK=ids_live is not None, HAS_RSF=rsf is not None, HAS_ADD=add is not None,
                                                           BLOCK=_BLOCK_H, num_warps=2, **_NO_FUSION)
    return out


# ---- the old torch chain, verbatim (the self-test's reference; gguf_arena._llama / masked_moe / gguf.sanitize_moe_expert_ids) -------------


def _ref_prep(ids_local, topk_weights, with_live):
    ids = ids_local.to(torch.int32)
    live = ids >= 0
    weights = torch.where(live, topk_weights.float(), torch.zeros((), dtype=torch.float32, device=topk_weights.device))
    safe = torch.where(live, ids, torch.zeros((), dtype=torch.int32, device=ids.device)).contiguous()
    ids_live = torch.where(live, safe, torch.full_like(safe, -1)).contiguous() if with_live else None
    return safe, ids_live, weights


def _ref_sanitize(expert_ids, npp, block_size, num_experts):
    n = int(expert_ids.numel())
    starts = torch.arange(n, device=expert_ids.device, dtype=torch.int32) * int(block_size)
    trailing = starts.view(expert_ids.shape) >= npp.reshape(-1)[:1].to(torch.int32)
    return expert_ids.masked_fill(trailing | (expert_ids >= int(num_experts)), -1)


def _ref_swiglu(gu, inter, ids_live, limit=0.0):
    g, u = gu[:, :inter], gu[:, inter:]
    if ids_live is not None:
        lm = (ids_live >= 0).reshape(-1, 1)
        zero = torch.zeros((), dtype=g.dtype, device=g.device)
        g, u = torch.where(lm, g, zero), torch.where(lm, u, zero)
    if limit > 0.0:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return (g / (1.0 + torch.exp(-g)) * u).contiguous()


def _ref_ksum(y, weights, ids_live, tokens, top_k, rsf, add, out_dtype):
    hid = int(y.shape[1])
    y = y.view(tokens, top_k, hid)
    if ids_live is not None:
        y = torch.where((ids_live >= 0).view(tokens, top_k, 1), y, torch.zeros((), dtype=y.dtype, device=y.device))
    out = y[:, 0] * weights[:, 0:1]
    for k in range(1, top_k):
        out = out + y[:, k] * weights[:, k:k + 1]
    if rsf is not None:
        out = out * float(rsf)
    if add is not None:
        out = (out.to(torch.float32) + add.to(torch.float32)).contiguous()
    return out.to(out_dtype)


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    return t


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality; two NaNs count as equal (their payload is no number)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        return bool(((_bits(a) == _bits(b)) | (torch.isnan(a) & torch.isnan(b))).all())
    return torch.equal(a, b)


#: how far a fused launch may be from the old chain, as a part of the sum of the magnitudes that went into the value: some rounding steps of fp32, one of bf16
TOL = {torch.float32: 4e-6, torch.bfloat16: 1e-2}


def _apart(a: torch.Tensor, b: torch.Tensor, size: Optional[torch.Tensor] = None) -> float:
    """The largest distance of ``a`` from ``b`` as a part of ``size`` (None = ``|b|``), infinite where one has a number and the other none, or where another shape, type, infinity or integer stands."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return float("inf")
    if not a.dtype.is_floating_point:
        return 0.0 if torch.equal(a, b) else float("inf")
    x, y, near = a.double(), b.double(), (b if size is None else size).double().abs()
    alike = (x == y) | (torch.isnan(x) & torch.isnan(y))
    d = torch.where(alike, torch.zeros_like(x), (x - y).abs() / near.clamp(min=1e-30))      # (below 1e-30 only the difference itself counts: one side may flush what is denormal)
    return float(torch.nan_to_num(d, nan=float("inf"), posinf=float("inf")).max()) if d.numel() else 0.0


def selftest(device) -> Tuple[bool, str]:
    """Every fused kernel against the old torch chain on ``device``: the whole numbers and weights exactly, the values within :data:`TOL`: random data with the edge values the arithmetic can differ on (huge / tiny / denormal / signed
    zero / inf / NaN gate values), dead lanes, an odd hidden width, every constexpr form of the sum's tail. Eager only (synchronises). Returns (ok, why)."""
    if not _HAS_TRITON:
        return False, "triton is not importable in this process"
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(1031)
    T, K, H, I = 5, 10, 130, 70
    ids = torch.randint(-1, 40, (T, K), generator=g, dtype=torch.int64).to(dev)
    ids[:, ::3] = -1
    wb = torch.rand((T, K), generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    for ids_, wb_ in ((ids, wb), (ids.to(torch.int32), wb.float())):  # the topk ids / weights of a captured window are int32 / fp32
        for with_live in (True, False):
            a = prep(ids_, wb_, with_live)
            b = _ref_prep(ids_, wb_, with_live)
            for name, x, y in zip(("safe", "ids_live", "weights"), a, b):
                if (x is None) != (y is None) or (x is not None and not _same(x, y)):
                    return False, f"prep(with_live={with_live}, ids {ids_.dtype}) {name} differs"
    ex = torch.randint(-1, 60, (37,), generator=g, dtype=torch.int32).to(dev)
    npp = torch.tensor([64], dtype=torch.int32, device=dev)
    if not _same(sanitize(ex, npp, 4, 40), _ref_sanitize(ex, npp, 4, 40)):
        return False, "sanitize differs"
    gu = torch.randn((T * K, 2 * I), generator=g, dtype=torch.float32).to(dev) * 4.0          # (by name: while a model is loaded torch's own type is the checkpoint's)
    edge = torch.tensor([0.0, -0.0, 1e-38, -1e-38, 1e-45, 88.0, 89.0, -87.0, -88.0, -100.0, 100.0, 1e30, -1e30, float("inf"),
                         float("-inf"), float("nan"), 1.0, -1.0, 0.5, 20.0], dtype=torch.float32).to(dev)
    gu[: edge.numel(), :I] = edge.view(-1, 1) * torch.ones((1, I), dtype=torch.float32, device=dev)
    gu[: edge.numel(), I:] = torch.flip(edge, [0]).view(-1, 1) * torch.ones((1, I), dtype=torch.float32, device=dev)
    live_ids = torch.where(ids >= 0, ids, -1).to(torch.int32).contiguous()
    most = {"swiglu": 0.0, "ksum": 0.0, "ksum in bf16": 0.0}
    for lv, lim in ((None, 0.0), (live_ids, 0.0), (None, 10.0), (live_ids, 10.0)):
        a, b = swiglu(gu, I, lv, lim), _ref_swiglu(gu, I, lv, lim)
        d = _apart(a, b)
        most["swiglu"] = max(most["swiglu"], d)
        if d > TOL[torch.float32]:
            return False, f"swiglu(mask={lv is not None}, limit={lim:g}) is {d:.1e} from the torch chain (allowed {TOL[torch.float32]:.0e})"
    y = (torch.randn((T * K, H), generator=g, dtype=torch.float32).to(dev) * 3.0)
    y[ids.reshape(-1) < 0] = float("nan")  # the unwritten rows of skipped lanes: anything, here the worst case
    w = torch.where(ids >= 0, torch.rand((T, K), generator=g, dtype=torch.float32).to(dev), torch.zeros((), dtype=torch.float32, device=dev)).contiguous()
    add = torch.randn((T, H), generator=g, dtype=torch.float32).to(dev).to(torch.bfloat16)
    for lv in (live_ids, None):
        yy = y if lv is not None else torch.nan_to_num(y)
        for rsf in (None, 2.5):
            for ad in (None, add, add.float()):
                for od in (torch.float32, torch.bfloat16):
                    if ad is not None and od != torch.float32:
                        continue
                    a = ksum(yy, w, lv, T, K, rsf, ad, od)
                    b = _ref_ksum(yy, w, lv, T, K, rsf, ad, od)
                    d = _apart(a, b, _ref_ksum(yy.abs(), w, lv, T, K, rsf, None if ad is None else ad.abs(), torch.float32))
                    name = "ksum" if od == torch.float32 else "ksum in bf16"
                    most[name] = max(most[name], d)
                    if d > TOL[od]:
                        return False, f"ksum(mask={lv is not None}, rsf={rsf}, add={None if ad is None else ad.dtype}, out={od}) is {d:.1e} from the torch chain (allowed {TOL[od]:.0e})"
    torch.cuda.synchronize(dev)
    return True, "ids and weights equal; from the torch chain at the most " + ", ".join(f"{k} {v:.1e}" for k, v in most.items()) + f" (allowed {TOL[torch.float32]:.0e}, {TOL[torch.bfloat16]:.0e} in bf16)"


def prepare(device) -> bool:
    """Load-time hook (never from a forward / capture): compile the four kernels on ``device`` and run :func:`selftest`; the verdict is kept per
    card. Returns whether the fused chain is on for that card. A partner card whose memory is booked by this chain (:func:`booked`) and that has not got it ends the start here, by name."""
    on = _prepare(device)
    if not on and booked() and torch.device(device).type == "cuda":
        raise RuntimeError(f"FORMHP-GGUF-FUSE: this card has not got the fused chain ({price_verdict(device)}), and the plan of a DeepSeek-V4.1 with GGUF experts holds no memory for the old one on a partner card: "
                           "it takes some 400 MiB more a call")
    return on


def booked() -> bool:
    """Is this process a partner card whose memory is booked by the fused chain alone (``formhp_vram_ledger.gguf_card_posts_mib``)? The host card's passes are booked by the old one (``formhp_construct.ds41_passes``),
    and other models price whichever runs."""
    from flliper.srt.layers.moe.gguf_layout import ENV_EXPERTS

    if not os.environ.get(ENV_EXPERTS, "").strip():
        return False
    from flliper.srt.formhp_construct import get_process_boot

    boot = get_process_boot()
    return boot is not None and boot[1] != "host"


def _prepare(device) -> bool:
    if not fuse_env_on():
        return False
    if not (_HAS_TRITON and torch.cuda.is_available() and torch.device(device).type == "cuda"):
        return False
    if not _OPTS:
        log.warning("FORMHP-GGUF-FUSE off: this Triton has no enable_fp_fusion / enable_reflect_ftz (the bit-identical arithmetic needs both) "
                    "-> old torch chain")
        return False
    key = _dev_key(device)
    if _STATE.get(key) is not None:
        return _STATE[key] == "ok"
    try:
        with torch.cuda.device(key):
            ok, why = selftest(torch.device("cuda", key))
    except Exception as exc:  # noqa: BLE001 -- an optimisation: the old chain serves
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:300]}"
    _STATE[key] = "ok" if ok else why
    (log.info if ok else log.error)("FORMHP-GGUF-FUSE self-test %s (cuda:%d): %s", "PASSED" if ok else "FAILED -> old torch chain for this process", key, why)
    return ok


def price_env_on() -> bool:
    """``FLLIPER_FORMHP_GGUF_FUSE_PRICE`` (default on, formhp-ggufpf-1031): the planner prices a GGUF tier call at the fused chain's peak
    (:func:`fused_priced`) while the fused chain serves on this process's card. 0 = always the old chain's price (Notaus)."""
    return str(os.environ.get("FLLIPER_FORMHP_GGUF_FUSE_PRICE", "1")).strip().lower() not in ("0", "false", "off", "no")


def _price_device_key() -> Optional[int]:
    """The card whose verdict prices this process's tier calls: the current CUDA device (the host tier, the cold ring and the zero-copy
    assist of a rank all run on it); None without CUDA."""
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 -- no device: no fused chain, the old price
        pass
    return None


def price_verdict(device=None) -> str:
    """formhp-ggufpf-1031: which tier chain the PLANNER prices on ``device`` (None = this process's current card) -- read-only, never
    compiles or runs the self-test (the planner is no load-time hook):

    * ``"fused"``: the fused chain serves there -- the same conditions :func:`fuse_active` answers True on (env on, Triton with the
      bit-exact options, the card's self-test PASSED),
    * anything else names why the OLD chain's price holds: env off, the price switch off, no verdict yet (the planner priced before
      ``prepare_types`` ran -- the higher price, never the lower one on credit), or the FAILED verdict's reason (the fused chain fell
      back to the old torch chain, so its peak is the one to book).

    Part of the planner's memo key (``ExpertFormat.prefill_tier_price_key``): a verdict that arrives or changes re-prices the next pass."""
    if not price_env_on():
        return "price-switch-off (FLLIPER_FORMHP_GGUF_FUSE_PRICE=0)"
    if not fuse_env_on():
        return "fuse-off (FLLIPER_FORMHP_GGUF_FUSE=0)"
    if not _HAS_TRITON or not _OPTS:
        return "fuse-unavailable (triton / bit-exact options)"
    if device is None:
        key = _price_device_key()
    else:
        d = torch.device(device)
        if d.type != "cuda":
            return "no-cuda-device"
        key = int(d.index) if d.index is not None else _price_device_key()
    if key is None:
        return "no-cuda-device"
    v = _STATE.get(key)
    if v is None:
        return "no-verdict"
    return "fused" if v == "ok" else f"failed: {v}"


def fused_priced(device=None) -> bool:
    """:func:`price_verdict` == ``"fused"``."""
    return price_verdict(device) == "fused"


def fuse_active(device) -> bool:
    """Does a tier call on ``device`` take the fused chain? Env on, CUDA, Triton, and the card's self-test passed. No verdict yet = run it now
    (eager first call); a capture before any verdict keeps the old chain (it cannot synchronise for the comparison)."""
    if not fuse_env_on() or not _HAS_TRITON or not _OPTS:
        return False
    d = torch.device(device)
    if d.type != "cuda":
        return False
    v = _STATE.get(_dev_key(d))
    if v is not None:
        return v == "ok"
    if _capturing():
        if not _WARNED.get(_dev_key(d)):
            _WARNED[_dev_key(d)] = True
            log.warning("FORMHP-GGUF-FUSE: a capture on cuda:%d met no self-test verdict (prepare_types did not run on this card) -> the old torch "
                        "chain is captured; arm it at load time", _dev_key(d))
        return False
    return prepare(d)
