# SPDX-License-Identifier: Apache-2.0
"""FORMHP-FP8-AUTOTUNE (formhp-dense-1026, the > 16-row strand): which kernel serves the Form B host's FP8 dense GEMMs at 17..64 rows, MEASURED on the
live card once per (N, K, row tile) instead of assumed.

Why. ``FormhpDenseFp8LinearMethod`` has two lanes: <= 16 rows the tunable W8A16 GEMV, above that W8A8 (per-token activation quantiser + sgl-kernel
cutlass ``fp8_scaled_mm``, "one tile config for every M" on sm_120, ~73 us floor on 2560 x 6144 per formhp_fp8_gemv.py's smoke). bs 6 x verify 8 = 48
rows is the target operating point, and formb21 measured dense 28.2 ms there against 9.6 ms at 8 rows: (587 - 200) us per layer more for ~10 FP8
GEMMs per layer = ~39 us per GEMM -- the shape of a per-call floor, not of the rows. Which of the candidates beats it on THIS card cannot be derived
from the code (the GEMV tile loses at 32/64 rows when its activation tile is re-read by every N-tile CTA; cutlass loses on its single tile), so the
first eager call of each shape times them:

  * ``w8a8:<backend>``  -- the lanes the module already owns: cutlass (the current default), torch._scaled_mm rowwise, triton_scaled_mm (+ vllm's
    cutlass_scaled_mm when importable), see formhp_fp8_gemv.w8a8_gemm;
  * ``gemv:<bn,bk,split,warps,stages>`` -- the W8A16 GEMV at BLOCK_M 32 / 64 (``formhp_fp8_gemv(max_rows=64)``), a handful of tiles chosen by CTA count
    around the SM count (wide BLOCK_N amortises the activation tile), split-K only where the N tiles alone leave SMs idle.

Timing is CUDA-GRAPH timing (eight launches captured, replayed twenty times, per-call time = elapsed / calls): graph nodes are what the decode
graph is made of, and eager timing of microsecond kernels measures the launch loop. The winner replaces the default only when it is at least
``MIN_GAIN`` (5 %) faster than the default lane; otherwise the shape keeps the default (``None``). One line per decision::

    FORMHP-FP8-AUTOTUNE N=<n> K=<k> bm=<32|64> default=<spec> <us> best=<spec> <us> gain=<x> candidates=<c> tried_ms=<t>

NUMERICS. A ``gemv:`` winner serves the rows with W8A16 numerics (bf16 activations, no per-token e4m3 quantisation) -- the numerics the <= 16-row lane
and the fused hyper-connection mix (hc_mix_fp8_fused.py) already have, and the more accurate side of the W8A8 activation-quantisation error;
``FLLIPER_FORMHP_FP8_AUTOTUNE_GEMV=0`` restricts the search to the W8A8 backends (same numerics as before, a different kernel). The decision is made
during the eager warm-up of each decode bucket (a capture cannot synchronise); a shape first met inside a capture keeps the default lane. The total
tuning time is capped (``FLLIPER_FORMHP_FP8_AUTOTUNE_BUDGET_S``, default 120 s): past it, shapes keep the default.

Fremdprojekte: Triton ``autotune`` / ``triton.testing.do_bench`` (MIT) re-benchmark on every cold process with eager timing and cannot time the in-tree
cutlass / torch lanes in one table; vLLM's ``tuned_gemm`` / sglang's ``fp8_gemm`` config JSONs are offline sweeps for other cards (no sm_120 RTX 5090
entries for this skinny-M, per-channel shape set). The in-tree ``--tune`` smoke writes the same kind of table offline (FLLIPER_FORMHP_FP8_TUNE); this
module is its online twin for the rows the smoke did not cover, and an explicit table entry still wins for the shapes it names.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = ["Decision", "MIN_GAIN", "pick", "tune", "candidates", "graph_time_us", "reset", "decisions", "spec_of"]

#: a candidate must beat the default lane by this fraction to replace it (timing noise of a graph replay is ~1-2 %)
MIN_GAIN = 0.05


class Decision(NamedTuple):
    kind: str            # "gemv" | "w8a8"
    spec: object         # gemv: (bn, bk, split, warps, stages); w8a8: the backend string
    us: float            # the winner's graph time per call
    base_us: float       # the default lane's


_DECISIONS: Dict[Tuple[int, int, int], Optional[Decision]] = {}
_TUNED_S = [0.0]


def reset() -> None:
    _DECISIONS.clear()
    _TUNED_S[0] = 0.0


def decisions() -> Dict[Tuple[int, int, int], Optional[Decision]]:
    return dict(_DECISIONS)


def spec_of(kind: str, spec) -> str:
    return f"gemv:{','.join(str(int(v)) for v in spec)}" if kind == "gemv" else f"w8a8:{spec}"


def _env(name: str, default):
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return default


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_FP8_AUTOTUNE", True))


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------ timing
def graph_time_us(fn: Callable[[], object], *, reps: int = 8, iters: int = 20) -> float:
    """Per-call device time of ``fn`` in microseconds from a CUDA graph of ``reps`` launches replayed ``iters`` times (the first call compiles /
    allocates outside the capture). Synchronises. Raises whatever ``fn`` raises."""
    fn()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # formhp-d2dnotaus-1029: thread_local + the barlink watchdog's exclusion, as every construct-time capture. Torch's default "global"
    # mode lets the watchdog's 10 ms status copy (another thread) invalidate this capture -- formb198 TP0 lost formhp_exprec's self-test
    # capture exactly so ("operation not permitted when stream is capturing" -> "previous error during capture").
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as _gate

    with _gate.pause_polling(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
        for _ in range(reps):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        graph.replay()
    e1.record()
    e1.synchronize()
    return float(e0.elapsed_time(e1)) * 1000.0 / (iters * reps)


# ------------------------------------------------------------------------------------------------ cold timing (formhp-fp8cold-1028)
# formb154: ``N=16384 K=2560 bm=64 best=w8a8:torch 20.3us`` -- below the DRAM floor of that weight (42 MB / 1.79 TB/s = 23.4 us): eight calls on
# the SAME weight keep it in the 5090's 96 MB L2, so the lanes were ranked on L2 hits. In the decode graph each layer's weight is cold
# (FORMHP-DENSECLOCK-FINE gdn in_proj 37 us, out_proj 18.5 us against 8.8 us of bytes). The cold timer reads a flush buffer larger than the L2
# before EVERY call (a read pass: clean lines, no write-back traffic beside the timed call) and subtracts the flush-only time.
def _flush_read(buf: torch.Tensor) -> None:
    # formhp-latte-1029 (formb182 ab53ad61e, FORMHP-OWED-ALLOC snapshot formhp-owed-alloc-746.pickle): ``buf.sum()`` of the int32
    # buffer promotes to int64 and MATERIALISES a copy (make_reduction: self.to(int64)) -- 256 MiB on graph_time_us's new side
    # stream, freed, then the lane's first cuBLAS call put torch's workspace (8519680 B) at offset 0 of that free block: five
    # 256 MiB segments (four default pool + one capture pool), each pinned by one 8.1 MiB workspace = 992 MiB of the general
    # pool's split-free bytes no give-back could return (the owed chunk-room rest since formb159). ``amax`` reads every line in
    # the buffer's own dtype: no temporary.
    buf.amax()


def _flush_buffer(device, mib: int) -> torch.Tensor:
    return torch.ones((int(mib) << 20) // 4, dtype=torch.int32, device=device)


def cold_graph_time_us(fn: Callable[[], object], *, flush: torch.Tensor, reps: int = 8, iters: int = 20) -> float:
    """Per-call device time of ``fn`` with the L2 flushed before each call: graph(flush + fn) - graph(flush), never below 0."""
    both = float(graph_time_us(lambda: (_flush_read(flush), fn()), reps=reps, iters=iters))
    only = float(graph_time_us(lambda: _flush_read(flush), reps=reps, iters=iters))
    return max(0.0, both - only)


def timer_for(device) -> Tuple[Callable[[Callable[[], object]], float], str]:
    """(timer, label) for a tuning pass on ``device``: the cold timer while ``FLLIPER_FORMHP_FP8_AUTOTUNE_COLD`` (default on) and a flush buffer of
    ``FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB`` (128) can be made; else the warm graph timer, the reason in the label."""
    if not bool(_env("FLLIPER_FORMHP_FP8_AUTOTUNE_COLD", True)):
        return graph_time_us, "warm(off)"
    mib = int(_env("FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB", 128))
    try:
        buf = _flush_buffer(device, mib)
    except Exception as exc:  # noqa: BLE001 -- no buffer (VRAM) = the warm timer, named in the line
        return graph_time_us, f"warm(no flush buffer: {type(exc).__name__}: {str(exc)[:80]})"
    return (lambda fn: cold_graph_time_us(fn, flush=buf)), f"cold(flush {mib}MiB)"


# ------------------------------------------------------------------------------------------------ candidates
def candidates(n: int, k: int, bm: int, sm_count: int, *, allow_gemv: bool = True, backends: Tuple[str, ...] = ("cutlass", "torch", "triton")
               ) -> List[Tuple[str, object]]:
    """The lanes worth timing for ``[n, k]`` at row tile ``bm`` (32 or 64): the W8A8 backends, then GEMV tiles whose CTA count (N tiles x split) lies
    between half and eight times the SM count."""
    from flliper.srt.layers.quantization import formhp_fp8_gemv as fg

    out: List[Tuple[str, object]] = [("w8a8", b) for b in backends]
    if not allow_gemv:
        return out
    seen = set()
    first = fg.default_gemv_config(bm, n, k, sm_count)
    for cfg in [first] + [(bn, bk, split, 4, 3) for bn in (32, 64, 128) for bk in (128, 256) for split in (1, 2, 4, 8)]:
        bn, bk, split = int(cfg[0]), int(cfg[1]), int(cfg[2])
        ctas = -(-n // bn) * split
        if cfg != first and (ctas < sm_count // 2 or ctas > 8 * sm_count or (split > 1 and k // split < 2 * bk)):
            continue
        key = (bn, bk, split)
        if key in seen:
            continue
        seen.add(key)
        out.append(("gemv", tuple(int(v) for v in cfg)))
    return out


# ------------------------------------------------------------------------------------------------ the tuner
def tune(n: int, k: int, bm: int, run: Callable[[str, object], Callable[[], object]], default: Tuple[str, object], sm_count: int, *,
         timer: Callable[[Callable[[], object]], float] = graph_time_us, allow_gemv: bool = True,
         backends: Tuple[str, ...] = ("cutlass", "torch", "triton"), timing: str = "warm") -> Tuple[Optional[Decision], str]:
    """Time the default and every candidate (``run(kind, spec)`` returns a zero-arg callable that performs one GEMM of this shape), return
    ``(Decision | None, log line)``. A candidate that raises or returns ``None`` (the lane declines) is skipped, never fatal."""
    t0 = time.perf_counter()
    base_us = None
    try:
        base_us = float(timer(run(*default)))
    except Exception as exc:  # noqa: BLE001
        return None, f"FORMHP-FP8-AUTOTUNE N={n} K={k} bm={bm}: default lane {spec_of(*default)} not timeable ({type(exc).__name__}: {exc}); keeps it"
    best: Optional[Decision] = None
    tried = 0
    for kind, spec in candidates(n, k, bm, sm_count, allow_gemv=allow_gemv, backends=backends):
        if (kind, spec) == tuple(default):
            continue
        try:
            fn = run(kind, spec)
            us = float(timer(fn))
        except Exception:  # noqa: BLE001 -- a lane that declines or fails to compile on this shape is not a candidate
            continue
        tried += 1
        if best is None or us < best.us:
            best = Decision(kind, spec, us, base_us)
    ms = (time.perf_counter() - t0) * 1000.0
    win = best is not None and best.us <= base_us * (1.0 - MIN_GAIN)
    gain = (base_us / best.us) if best is not None and best.us > 0 else 1.0
    line = (f"FORMHP-FP8-AUTOTUNE N={n} K={k} bm={bm} default={spec_of(*default)} {base_us:.1f}us "
            f"best={spec_of(best.kind, best.spec) if best else '-'} {best.us if best else 0.0:.1f}us gain={gain:.2f}x "
            f"-> {'SWITCH' if win else 'keep default'} candidates={tried} tried_ms={ms:.0f} timing={timing}")
    return (best if win else None), line


def pick(method, layer, x: torch.Tensor) -> Optional[Decision]:
    """The tuned lane for ``x`` through ``layer`` (a ``FormhpDenseFp8LinearMethod`` module), or ``None`` = the default lane. Tunes on the first eager
    call of an (N, K, row tile) key; never inside a capture, never on CPU tensors, never past the time budget."""
    from flliper.srt.layers.quantization import formhp_fp8_gemv as fg

    if not enabled() or not x.is_cuda:
        return None
    rows = 1 if x.dim() == 1 else x.numel() // max(1, x.shape[-1])
    if rows <= method.small_t() or rows > fg.GEMV_WIDE_MAX_ROWS:
        return None
    n, k = int(layer.weight.shape[1]), int(layer.weight.shape[0])
    bm = fg.block_m_for(rows)
    key = (n, k, bm)
    if key in _DECISIONS:
        return _DECISIONS[key]
    if _capturing():
        return None
    budget = float(_env("FLLIPER_FORMHP_FP8_AUTOTUNE_BUDGET_S", 120))
    if _TUNED_S[0] >= budget:
        _DECISIONS[key] = None
        logger.info("FORMHP-FP8-AUTOTUNE N=%d K=%d bm=%d: tuning budget %.0f s spent, keeps the default lane", n, k, bm, budget)
        return None
    t0 = time.perf_counter()
    sm = fg._sm_count(x.device)
    held: Dict[str, torch.Tensor] = {}

    def xt_get() -> torch.Tensor:  # the timing input, made on first use (a test stubs ``tune`` and never needs it)
        if "x" not in held:
            held["x"] = torch.randn((bm, k), device=x.device, dtype=x.dtype)
        return held["x"]

    def run(kind: str, spec):
        xt = xt_get()
        if kind == "gemv":
            cfg = tuple(spec)
            # the call must be a real launch: a declining GEMV (None) is not a candidate
            if fg.formhp_fp8_gemv(xt, layer.weight.t(), layer.weight_scale, x.dtype, cfg=cfg, max_rows=fg.GEMV_WIDE_MAX_ROWS) is None:
                raise RuntimeError("gemv declines")
            return lambda: fg.formhp_fp8_gemv(xt, layer.weight.t(), layer.weight_scale, x.dtype, cfg=cfg, max_rows=fg.GEMV_WIDE_MAX_ROWS)
        backend = str(spec)
        if backend == "cutlass":
            return lambda: method.apply_w8a8(layer, xt, None, backend="cutlass")
        probe = fg.w8a8_gemm(xt, layer.weight, layer.weight_scale, backend, None)
        if probe is None:
            raise RuntimeError(f"{backend} declines")
        return lambda: fg.w8a8_gemm(xt, layer.weight, layer.weight_scale, backend, None)

    default_backend = fg.w8a8_backend(bm, n, k)
    allow_gemv = bool(_env("FLLIPER_FORMHP_FP8_AUTOTUNE_GEMV", True))
    # formhp-a16-1030: under FLLIPER_FORMHP_DENSE_PREFILL_ACT=a16 (default) the rows keep BF16 activations -- only GEMV tiles compete,
    # the default lane is the GEMV's default tile (no W8A8 backend may win: its per-token e4m3 activation is the a8 switch)
    a16 = False
    try:
        a16 = callable(getattr(method, "prefill_act", None)) and method.prefill_act() == "a16"
    except Exception:  # noqa: BLE001
        a16 = False
    default = ("w8a8", default_backend)
    backends: Tuple[str, ...] = ("cutlass", "torch", "triton")
    if a16:
        default = ("gemv", tuple(int(v) for v in fg.default_gemv_config(bm, n, k, sm)))
        backends, allow_gemv = (), True
    try:
        from flliper.srt.layers import formhp_pdl as _pdl

        timer, timing = timer_for(x.device)
        with _pdl.tuning():  # formhp-pdldense-1029: candidate tiles are trials -- plain, ungraded (the ADOPTED tile is graded at its first launch)
            dec, line = tune(n, k, bm, run, default, sm, allow_gemv=allow_gemv, timer=timer, timing=timing, backends=backends)
    except Exception as exc:  # noqa: BLE001 -- tuning is an optimisation: any failure keeps the default lane
        dec, line = None, f"FORMHP-FP8-AUTOTUNE N={n} K={k} bm={bm}: failed ({type(exc).__name__}: {exc}); keeps the default lane"
    _TUNED_S[0] += time.perf_counter() - t0
    _DECISIONS[key] = dec
    logger.info(line)
    return dec
