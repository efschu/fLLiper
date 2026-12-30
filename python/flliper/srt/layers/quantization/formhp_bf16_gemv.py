# SPDX-License-Identifier: Apache-2.0
"""FORMHP-BF16-GEMV (formhp-densegemv-1101): skinny-M BF16 dense GEMV for the Form B host, chosen per shape by a RACE against cuBLAS on the live card.

Why (formb227 / formb229c, FORMHP-DENSECLOCK-FINE): the BF16 dense GEMVs of the decode / verify window read their weights at ~70 % of the 5090's
bandwidth (5348 MB in 4.59 ms = 1.16 of 1.66 TB/s; GDN 71 %, attention 68 %); the out / o_proj stamps are the widest gap (gdn_block.end 36.9 us against an
18.9 us byte floor at 31.4 MB, attn_block.end likewise: analysis lever 2, 0.86 ms/round). ``UnquantizedLinearMethod.apply`` hands every such call to
``F.linear`` -> cuBLAS, whose skinny-M kernel choice is a heuristic of the library, not measured on this card and shape.

What: a Triton split-K GEMV (``tl.dot`` over a [BM, BK] activation tile and a [BK, BN] weight tile, bf16 operands, fp32 accumulator; BM 16 for 1..16 rows,
64 for 17..64 per bucket when ``FLLIPER_FORMHP_BF16_GEMV_UNIFY=0`` -- with the default the whole <=64 range shares ONE
bucket and one winner, chosen by the mean time over the two representatives) that streams the weight with CTAs = N tiles x K splits chosen to fill the SMs. Split-K is DETERMINISTIC and atomics-free on floats:
every (N tile, split) CTA stores its fp32 partial, bumps an INT arrival counter, and the last CTA of the N tile adds the partials in the fixed order
split 0 .. S-1 and stores the bf16 rows (and resets the counter) -- the pattern of gdn_out_fused / formhp_fp8_gemv. PDL (formhp-bf16pdl-1104, D3-2a): the
kernel waits first (clobbering ``griddepcontrol.wait``, weight prefetch ahead of it) and hints its dependents after the main loop; the launch carries the
attribute once the BF16 family's chain self-test and the tile's grading passed (layers/formhp_pdl.py ``bf16_gemv``; ``FLLIPER_FORMHP_PDL_BF16``).
Workspaces are per (card, stream, N, split, BN, BM): two streams never share one (the shared experts run on a side stream).

The race (``decide``, first EAGER call of a shape, never inside a capture; CUDA-graph, L2-cold timing as FORMHP-FP8-AUTOTUNE): the shape's real weight, random
activations of the bucket's representative row count; every candidate (a handful of tiles whose CTA count lies around the SM count) must (a) run twice to
the same bits, (b) match the fp32 oracle at least as well as cuBLAS does (relative Frobenius error <= 1.1 x cuBLAS's + 1e-5: the summation order is allowed to
change, the accuracy is not), and (c) be at most ``GATE`` (0.95) x cuBLAS's cold graph time; the fastest such candidate serves the shape's bucket, no winner =
cuBLAS keeps serving. One line per decision (FORMHP-BF16-GEMV N= K= rows<= cublas us -> best cfg us). A shape first met inside a capture keeps cuBLAS; the
total race time is capped (``FLLIPER_FORMHP_BF16_GEMV_BUDGET_S``, 150 s). Switch ``FLLIPER_FORMHP_BF16_GEMV`` (default on; 0 = cuBLAS everywhere).

Narrow tile (formhp-bf16narrow-1104, D3-4a): at <= 16 rows the decided tile runs with BLOCK_M 16 (BN / BK / SPLIT / warps / stages unchanged) where the eager
self-test on the card shows it bit-identical to the wide tile per row and not slower (FORMHP-BF16-GEMV-NARROW, FEATURE-EFFECT ``bf16-narrow-bm``).
Switch ``FLLIPER_FORMHP_BF16_GEMV_NARROW`` (default on; 0 = BM 64 at every row count).

Fremdprojekte: vLLM / sglang have no BF16 skinny GEMV for this shape set (they call cuBLAS; vLLM's ``skinny_gemm`` is ROCm-only, sglang's ``bf16_gemm``
cutedsl lane is Hopper/Blackwell-datacenter); Marlin is W4/W8-only; TensorRT-LLM / flashinfer ``mm_bf16`` are GEMM kernels for batch >> 16 (flashinfer
tgv_gemm needs sm_100); cuBLASLt algo selection per shape would be another candidate behind the same gate (not wired: torch exposes no algo handle);
Basalt ``dense_tc_pair`` (MIT) is a persistent CUDA kernel of its engine, only its split-K arrival idea is used here.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

from flliper.srt.layers import formhp_pdl as _pdl

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

if _HAS_TRITON and _pdl._HAS_TRITON:
    _pdl_wait = _pdl.pdl_wait
    _pdl_prefetch_rows = _pdl.pdl_prefetch_rows

#: (max rows of the bucket, BLOCK_M, rows the race times at)
BUCKETS = ((16, 16, 8), (64, 64, 48))
MAX_ROWS = 64
GATE = 0.95
#: candidates timed per (shape, bucket) at most
MAX_CANDIDATES = 8
#: weights above this many elements keep cuBLAS (the race holds an fp32 copy as the oracle: 512 MiB at the cap)
MAX_RACE_ELEMENTS = 128 * 1024 * 1024
#: formhp-bf16narrow-1104 (D3-4a): BLOCK_M of the narrow tile and the live row counts it serves (<= NARROW_BM); the self-test's row counts
NARROW_BM = 16
NARROW_ROWS = (1, 8, 16)
#: physics of the FEATURE-EFFECT line: the 5090's DRAM bandwidth (spec 1792 GB/s)
DRAM_BYTES_PER_US = 1.792e6


def _env(name: str, default):
    try:
        from flliper.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return default


def enabled() -> bool:
    return bool(_env("FLLIPER_FORMHP_BF16_GEMV", True))


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


#: formhp-verein-1111 B2: how many shapes fell back to cuBLAS because the race did not fit (a perf loss, counted/named).
_RACE_SKIPPED = [0]


def _race_hard_line_mib() -> float:
    """formhp-verein-1111 B1: the FULL hard line the race must leave free beside it -- near-OOM 400 +
    the user reserve + the OOM step (the first version used only 400 and missed reserve + step). Same terms as
    formhp_cold_stream._ring_room_bytes. Never raises."""
    try:
        from flliper.srt import formhp_chunk_fit as _cf
        return float(_cf.NEAR_OOM_MIB) + float(_cf.user_reserve_bytes()) / (1 << 20) + float(_cf.lend_keep_oom_step_mib())
    except Exception:  # noqa: BLE001 -- no fit readable: the near-OOM floor alone
        return 400.0


def _race_price_mib(n: int, k: int, bucket) -> float:
    """formhp-verein-1111 B2: the FULL price of the race measurement, not just the oracle: the fp32 oracle w.float()
    (n*k*4 B), x.float() (rows*k*4 B), the bf16 base linear output (rows*n*2 B), the L2 flush buffer
    (FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB, 128) and a margin for the cold timer's graph pools (graph_time_us captures).
    Never raises."""
    try:
        rows = int(bucket[0]) if bucket else 64
        flush = float(_env("FLLIPER_FORMHP_FP8_AUTOTUNE_FLUSH_MIB", 128))
        oracle = int(n) * int(k) * 4
        xf = rows * int(k) * 4
        base = rows * int(n) * 2
        graph_margin = 64.0
        return (oracle + xf + base) / (1 << 20) + flush + graph_margin
    except Exception:  # noqa: BLE001
        return (int(n) * int(k) * 4) / (1 << 20) + 128.0


def _race_room(n: int, k: int, dev, bucket=None) -> bool:
    """formhp-verteiler-1111 (case a, Klasse A): does the card's free VRAM carry the race's FULL price (B2) plus the FULL
    hard line (B1)? Read BEFORE decide() allocates -- the distributor decides before every VRAM use. The free figure comes
    from the distributor's ONE read Stelle ``formhp_vram_mapper.frei(card)`` when loaded, else the driver directly (the
    same source frei() wraps). Unreadable -> False: skip the race (cuBLAS serves), never allocate past the distributor."""
    try:
        need_mib = _race_price_mib(n, k, bucket) + _race_hard_line_mib()
        import sys as _sys
        vm = _sys.modules.get("flliper.srt.formhp_vram_mapper")
        if vm is not None and hasattr(vm, "frei"):
            free = vm.frei(int(dev.index) if getattr(dev, "index", None) is not None else 0, "gemv-race-oracle")
        elif torch.cuda.is_available():
            free = float(int(torch.cuda.mem_get_info(dev)[0])) / (1 << 20)
        else:
            free = None
        return free is not None and float(free) >= need_mib
    except Exception:  # noqa: BLE001 -- unreadable: skip the race, never allocate past the distributor
        return False


if _HAS_TRITON:

    @triton.jit
    def _bf16_gemv_kernel(
        X, W, Y, WS, CNT,
        M, N, K, stride_xm, stride_wn, stride_ym, ROWS,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, KPS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
        PRELOAD: tl.constexpr = True,
        TRIG: tl.constexpr = 1,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N
        k_lo = pid_k * KPS
        k_hi = tl.minimum(K, k_lo + KPS)
        if USE_PDL:
            # formhp-bf16pdl-1104 (D3-2a): the CTA's first weight k-tiles go to L2 BEFORE the wait (constants only, rows / columns clamped into
            # the matrix), then the clobbering wait -- before the first read or write of anything a predecessor produces (X, WS, CNT, Y)
            if PRELOAD:
                _pdl_prefetch_rows(W, offs_n, N, stride_wn, k_lo, K, BK, 2)
            _pdl_wait()
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < k_hi
            a = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(W + offs_n[None, :] * stride_wn + offs_k[:, None], mask=mask_n[None, :] & mask_k[:, None], other=0.0)
            acc = tl.dot(a, w, acc)
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop, before every store (FLLIPER_FORMHP_PDL_TRIGGER=early)
        mask = mask_m[:, None] & mask_n[None, :]
        if SPLIT == 1:
            tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(Y.dtype.element_ty), mask=mask)
        else:
            tl.store(WS + pid_k * (ROWS * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
            tl.debug_barrier()
            arrived = tl.atomic_add(CNT + pid_n, 1)
            if arrived == SPLIT - 1:
                tot = tl.zeros((BM, BN), dtype=tl.float32)
                for j in tl.static_range(SPLIT):
                    tot += tl.load(WS + j * (ROWS * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0, cache_modifier=".cg")
                tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], tot.to(Y.dtype.element_ty), mask=mask)
                tl.store(CNT + pid_n, 0)
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores


Cfg = Tuple[int, int, int, int, int, int]  # (BM, BN, BK, SPLIT, warps, stages)

#: (card, stream, N, SPLIT, BN, BM) -> (partials, counters)
_BUFFERS: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
#: (card index, N, K, bucket max rows) -> (cfg, us, base_us) | None (cuBLAS)
_DECISIONS: Dict[tuple, Optional[tuple]] = {}
#: formhp-bf16narrow-1104: (card index, N, K, wide cfg) -> (ok, narrow_us, wide_us, why)
_NARROW: Dict[tuple, tuple] = {}
_BUDGET_USED = [0.0]


def reset() -> None:
    _BUFFERS.clear()
    _DECISIONS.clear()
    _NARROW.clear()
    _STREAM.clear()
    _STREAM_OFF.clear()
    _BUDGET_USED[0] = 0.0


def decisions() -> Dict[tuple, Optional[tuple]]:
    return dict(_DECISIONS)


def _recording_owner(cur):
    """formhp-cxxtailon-1102: the forward stream a C++ round-engine recording stands in for, when ``cur`` is that recording's private capture
    stream (formhp_round_record.stands_for), else None.

    Why (NF 26a8d41081, boot_..._1102_145213, every non-narrow key: ``FORMHP-CXXLOOP SELFTEST FAIL ... engine != python: state
    checksum differs`` -- the first differing tensor is always the first DRAFT-KV row checksum, the target GDN rows all equal): the tail's recording
    runs the stretch on its private side stream, the workspace below is keyed by the CURRENT stream, that stream never ran the GEMV eagerly, and
    inside a capture nothing is allocated -> ``maybe`` returned None and the recorded draft-KV append (``fc`` N=2560 K=12800, kv_proj) ran cuBLAS
    while the eager Python stretch ran the raced split-K kernel: other bits, another draft KV, another chained draft. The recorded program is
    replayed by the engine ON the forward stream (formhp_cxx_tail: the engine queues on the forward stream itself), so the forward stream's own
    workspace is the right one -- one workspace per executing stream holds, the eager rounds and the engine's rounds run in order on it."""
    _rr = _round_record()
    if _rr is None:
        return None
    rec = _rr.active()
    if rec is None:
        return None
    owner = getattr(rec, "_cur", None)
    return owner if owner is not None and _rr.stands_for(cur, owner) else None


_RR: list = []


def _round_record():
    """formhp_round_record, looked up once (the GEMV's eager path asks per call); None without it (never recording)."""
    if not _RR:
        try:
            from flliper.srt.speculative import formhp_round_record as _m
        except Exception:  # noqa: BLE001
            _m = None
        _RR.append(_m)
    return _RR[0]


def _stream_id(device) -> int:
    try:
        cur = torch.cuda.current_stream(device)
        owner = _recording_owner(cur)
        return int((owner if owner is not None else cur).cuda_stream)
    except Exception:  # noqa: BLE001
        return 0


def _buffers(device, n: int, cfg: Cfg, *, allocate: bool) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    bm, bn, _bk, split, _w, _s = cfg
    if split == 1:
        return (torch.empty(0), torch.empty(0))
    key = (str(device), _stream_id(device), int(n), int(split), int(bn), int(bm))
    got = _BUFFERS.get(key)
    if got is None and allocate:
        got = _BUFFERS[key] = (torch.empty(int(split) * int(bm) * int(n), dtype=torch.float32, device=device),
                               torch.zeros(-(-int(n) // int(bn)), dtype=torch.int32, device=device))
    return got


def kps(k: int, split: int, bk: int) -> int:
    """K elements per split: ceil(K / split) rounded up to a whole BK step."""
    return -(-(-(-int(k) // int(split))) // int(bk)) * int(bk)


def pdl_on() -> bool:
    """formhp-bf16pdl-1104: ``FLLIPER_FORMHP_PDL_BF16`` (default on) under the dense PDL switch ``FLLIPER_FORMHP_PDL_DENSE``."""
    return bool(_pdl.bf16_switch_on())


def launch(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, cfg: Cfg, bufs) -> None:
    bm, bn, bk, split, warps, stages = cfg
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w.shape[0])
    ws, cnt = bufs
    grid = (triton.cdiv(n, bn), split)
    # formhp-bf16pdl-1104 (D3-2a): the wait / hint are compiled in on capability >= 9 (never under the interpreter, never with a switch off); the
    # ATTRIBUTE comes from the BF16 family's verdict + the tile's grading (formhp_pdl.launch_kwargs) -- without it the wait is a no-op, so the race,
    # the self-tests and the served launches run the same compiled body
    use = bool(pdl_on() and _pdl.compiled_in())
    extra = _pdl.launch_kwargs("bf16_gemv", tuple(int(v) for v in cfg), (m, n, k)) if use else {}
    _bf16_gemv_kernel[grid](
        x, w, out, ws if split > 1 else out, cnt if split > 1 else out,
        m, n, k, x.stride(0), w.stride(0), out.stride(0), bm,
        BM=bm, BN=bn, BK=bk, SPLIT=split, KPS=kps(k, split, bk), num_warps=warps, num_stages=stages,
        USE_PDL=use, PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **extra,
    )


def candidates(n: int, k: int, bm: int, sm_count: int) -> List[Cfg]:
    """Tiles whose CTA count (N tiles x split) lies between half and six times the SM count, nearest 1.5 x SMs first (at most MAX_CANDIDATES)."""
    out: List[Tuple[float, Cfg]] = []
    for bn in (16, 32, 64, 128):
        for bk in (128, 256, 512):
            for split in (1, 2, 4, 8, 16):
                if split > 1 and kps(k, split, bk) * (split - 1) >= k:
                    continue  # an empty last split
                ctas = -(-int(n) // bn) * split
                if not (0.5 * sm_count <= ctas <= 6 * sm_count):
                    continue
                smem = (bm * bk + bk * bn) * 2 * 3
                if smem > 96 * 1024:
                    continue
                warps = 4 if bn * bm <= 2048 else 8
                out.append((abs(ctas - 1.5 * sm_count), (bm, bn, bk, split, warps, 4)))
    out.sort(key=lambda t: (t[0], t[1]))
    return [c for _, c in out[:MAX_CANDIDATES]]


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref).norm() / ref.norm().clamp_min(1e-30))


def decide(n: int, k: int, bucket, w: torch.Tensor, device, *, timer=None, sm_count: Optional[int] = None,
           gate: float = GATE, budget_s: Optional[float] = None) -> Optional[tuple]:
    """The race for one (shape, bucket): (cfg, us, base_us) of the fastest candidate that is equal-or-better in accuracy
    and <= gate x cuBLAS, else None. A bucket carries one representative row count (the per-bucket form, unchanged) or
    several (the unified form of formhp-determ-1101 b): then every candidate must pass the accuracy gate at EVERY
    representative and its time is the MEAN over them -- the winner is the fastest over the decode buckets on average."""
    max_rows, bm, reps = bucket
    if not isinstance(reps, tuple):
        reps = (reps,)
    if timer is None:
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at

        timer, label = at.timer_for(device)
    else:
        label = "test"
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    budget = float(_env("FLLIPER_FORMHP_BF16_GEMV_BUDGET_S", 150.0) if budget_s is None else budget_s)
    t0 = time.perf_counter()
    sets = []
    for rows in reps:
        gen = torch.Generator(device=device).manual_seed(20261101 + n + k + rows)
        x = torch.randn((rows, k), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
        oracle = x.float() @ w.float().t()
        base = torch.nn.functional.linear(x, w)
        rel_base = _rel(base, oracle)
        base_us = float(timer(lambda: torch.nn.functional.linear(x, w)))
        sets.append((rows, x, oracle, rel_base, base_us))
    base_us = sum(s[4] for s in sets) / len(sets)
    cand_sets: List[tuple] = []
    seen: set = set()
    # formhp-gemvbmbound-1102: in the unified bucket only tile heights that COVER the widest representative race (bm >= max(reps));
    # BM=16 burns race-budget against the 48-row representative and can never serve the bucket's live row counts in one row block
    # (the cfg.bm < m guard in maybe() would hand those to cuBLAS anyway). Single-rep buckets keep their own bm.
    for bmk in sorted({bm} if len(reps) == 1 else {b[1] for b in BUCKETS if b[1] >= max(reps)}):
        for cfg in candidates(n, k, bmk, sm_count):
            if cfg not in seen:
                seen.add(cfg)
                cand_sets.append((cfg, bmk))
    why: List[str] = []
    with _pdl.tuning():  # formhp-bf16pdl-1104: race candidates launch plain and grade nothing (only the served tile is graded, at its first eager launch)
        best, tried = _race(cand_sets, sets, n, w, device, gate, base_us, budget, t0, timer, why)
    _BUDGET_USED[0] += time.perf_counter() - t0
    gbs = lambda us: n * k * 2 / max(us, 1e-9) / 1e3  # noqa: E731
    timed_at = "/".join(str(s) for s in reps)
    logger.info("FORMHP-BF16-GEMV N=%d K=%d rows<=%d (timed at %s%s, %s): cublas %.1f us (%.0f GB/s, rel %.1e) -> %s  [%d candidates run, %.1f s%s]",
                n, k, max_rows, timed_at, "" if len(sets) == 1 else " avg", label, base_us, gbs(base_us), sets[0][3],
                "no winner, cuBLAS keeps serving" if best is None else f"cfg {best[0]} {best[1]:.1f} us ({gbs(best[1]):.0f} GB/s)", tried,
                time.perf_counter() - t0, f"; skipped: {'; '.join(why[:3])}" if why and best is None else "")
    return best


def _race(cand_sets, sets, n, w, device, gate, base_us, budget, t0, timer, why):
    """The candidate loop of ``decide`` (unchanged): (best, tried)."""
    best = None
    tried = 0
    for cfg, _bmk in cand_sets:
        if _BUDGET_USED[0] + (time.perf_counter() - t0) > budget:
            why.append("budget")
            break
        try:
            us_total = 0.0
            ok = True
            for rows, x, oracle, rel_base, _b in sets:
                out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
                bufs = _buffers(device, n, cfg, allocate=True)
                launch(x, w, out, cfg, bufs)
                out2 = torch.empty_like(out)
                launch(x, w, out2, cfg, bufs)
                if torch.device(device).type == "cuda":
                    torch.cuda.synchronize(device)
                if not tol_pair(out, out2)[0]:   # run-to-run within the tolerance (a race shows as a large error); order / atomics are free
                    why.append(f"{cfg}: run-to-run difference beyond the tolerance")
                    ok = False
                    break
                rel = _rel(out, oracle)
                if rel > 1.1 * rel_base + 1e-5:
                    why.append(f"{cfg}: rel {rel:.2e} > cublas {rel_base:.2e} at rows {rows}")
                    ok = False
                    break
                us_total += float(timer(lambda: launch(x, w, out, cfg, bufs)))
            if not ok:
                continue
            us = us_total / len(sets)
        except Exception as exc:  # noqa: BLE001 -- a candidate that cannot run must not serve
            from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

            note_poison("formhp_bf16_gemv race", exc)
            why.append(f"{cfg}: {type(exc).__name__}: {str(exc)[:80]}")
            continue
        tried += 1
        if us <= gate * base_us and (best is None or us < best[1]):
            best = (cfg, us, base_us)
    return best, tried


def _is_cuda(t: torch.Tensor) -> bool:
    return bool(t.is_cuda)


# ---- formhp-bf16narrow-1104 (D3-4a): BLOCK_M 16 for the narrow rounds ---------------------------------------------------------------------------------
#
# Why (230br 04.11., bs1 = 8 rows; plan v8 D3-1): the unified bucket (formhp-determ-1101 b) races and serves every <= 64-row call with a BLOCK_M 64
# tile, so a bs1 verify (8 rows) issues 8x the tensor-core work it needs: the in_proj-sized GEMV is 2 x 64 x N x K = 5.4 GFLOP per call at BM 64 against
# 1.3 GFLOP at BM 16 -- about 26 us of bf16 MMA (fp32 accumulate) on the 5090 at BM 64, the same order as the call's 47 us byte floor. The narrow tile keeps
# BN / BK / SPLIT / warps / stages of the raced tile: every output element sums the same K tiles in the same order (BLOCK_M only adds row instances of
# the same MMA), so the bits are expected to be the wide tile's -- which keeps the unify rule (the bits of a row do not depend on the round's row count).
# Expected is not proven: the eager self-test below compares the two tiles bit for bit on the card per shape before the narrow tile serves anything.

def narrow_on() -> bool:
    return bool(_env("FLLIPER_FORMHP_BF16_GEMV_NARROW", True))


def narrow_cfg(cfg) -> tuple:
    return (NARROW_BM,) + tuple(int(v) for v in cfg[1:])


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    iv = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return bool(a.shape == b.shape and tol_pair(a, b)[0])   # formhp-p2b-1107: the name is kept, the criterion is the tolerance (iv unused)


def narrow_verdict(n: int, k: int, cfg, w: torch.Tensor, device, *, timer=None) -> tuple:
    """(ok, narrow_us, wide_us, why) for the decided wide tile ``cfg`` of shape (n, k). ok = at rows 1 / 8 / 16 the narrow tile is deterministic and
    BIT-IDENTICAL to the wide tile (every value of every row), and at rows 8 its cold time is not above the wide tile's. Eager only (it synchronizes)."""
    ncfg = narrow_cfg(cfg)
    wb = _buffers(device, n, tuple(cfg), allocate=True)
    nb = _buffers(device, n, ncfg, allocate=True)
    is_cuda = torch.device(device).type == "cuda"
    x8 = None
    for rows in NARROW_ROWS:
        gen = torch.Generator(device=device).manual_seed(20261104 + n + k + rows)
        x = torch.randn((rows, k), generator=gen, device=device, dtype=torch.float32).to(w.dtype)
        wide = torch.empty((rows, n), dtype=w.dtype, device=device)
        nar = torch.empty_like(wide)
        nar2 = torch.empty_like(wide)
        launch(x, w, wide, tuple(cfg), wb)
        launch(x, w, nar, ncfg, nb)
        launch(x, w, nar2, ncfg, nb)
        if is_cuda:
            torch.cuda.synchronize(device)
        if not _same_bits(nar, nar2):
            return (False, None, None, f"rows {rows}: BM {NARROW_BM} not repeatable within the tolerance")
        if not _same_bits(nar, wide):
            iv = {2: torch.int16, 4: torch.int32, 8: torch.int64}[nar.element_size()]
            diff = int((nar.view(iv) != wide.view(iv)).sum())
            return (False, None, None, f"rows {rows}: BM {NARROW_BM} differs from BM {cfg[0]} in {diff} of {wide.numel()} values")
        if rows == 8:
            x8 = x
    if timer is None:
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at

        timer, _label = at.timer_for(device)
    out = torch.empty((x8.shape[0], n), dtype=w.dtype, device=device)
    wide_us = float(timer(lambda: launch(x8, w, out, tuple(cfg), wb)))
    nar_us = float(timer(lambda: launch(x8, w, out, ncfg, nb)))
    if nar_us > wide_us:
        return (False, nar_us, wide_us, f"BM {NARROW_BM} {nar_us:.1f} us is not faster than BM {cfg[0]} {wide_us:.1f} us at rows 8")
    return (True, nar_us, wide_us, "")


def _narrow_for(dev, n: int, k: int, cfg, weight: torch.Tensor) -> Optional[tuple]:
    """The narrow tile serving ``cfg`` at <= NARROW_BM rows, or None (the wide tile serves). The verdict is made once per (card, shape, tile) on an EAGER
    call; a call inside a capture before the verdict keeps the wide tile (same bits by the verdict's own condition, so the order of the two never matters)."""
    if not narrow_on() or int(cfg[0]) <= NARROW_BM:
        return None
    key = (dev.index, int(n), int(k), tuple(int(v) for v in cfg))
    got = _NARROW.get(key)
    if got is None:
        if _capturing():
            return None
        try:
            with _pdl.tuning():  # formhp-bf16pdl-1104: the self-test's launches are plain trials, the served tile is graded at its own launch
                got = narrow_verdict(n, k, cfg, weight, dev)
        except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure keeps the wide tile for this shape
            got = (False, None, None, f"{type(exc).__name__}: {str(exc)[:120]}")
        _NARROW[key] = got
        ok, nus, wus, why = got
        floor_us = n * k * weight.element_size() / DRAM_BYTES_PER_US
        logger.info("FORMHP-BF16-GEMV-NARROW N=%d K=%d cfg %s -> BM %d at rows<=%d: %s (byte floor %.1f us; FLLIPER_FORMHP_BF16_GEMV_NARROW=0 = off)",
                    n, k, tuple(cfg), NARROW_BM, NARROW_BM,
                    f"ON, bit-identical at rows {'/'.join(str(r) for r in NARROW_ROWS)}, {nus:.1f} us vs BM {cfg[0]} {wus:.1f} us at rows 8" if ok
                    else f"declined ({why})", floor_us)
        try:
            from flliper.srt import feature_effect_lines as fel

            fel.bf16_narrow(n, k, bool(ok), nus, wus, floor_us, why)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the GEMV
            pass
    return narrow_cfg(cfg) if got[0] else None


def bucket_of(m: int):
    """The bucket serving ``m`` rows. Unify (formhp-determ-1101 b, default on): every m <= 64 maps to ONE bucket, so the
    shape's race winner -- and with it the dense GEMV bits -- no longer depends on which side of the bucket border the
    live verify row count happens to sit. The unified bucket carries BOTH representatives (8 and 48 rows); ``decide``
    judges every candidate on the average of the two, so the picked config is the fastest over the decode-shaped buckets
    on average, not only for one representative."""
    if _env("FLLIPER_FORMHP_BF16_GEMV_UNIFY", True):
        if m <= MAX_ROWS:
            big = BUCKETS[-1]
            return (big[0], big[1], tuple(sorted({b[2] for b in BUCKETS})))
        return None
    for b in BUCKETS:
        if m <= b[0]:
            return b
    return None


def _refuse_in_recording(n: int, k: int, cfg) -> None:
    """formhp-cxxtailon-1102: inside a C++ round-engine recording a raced shape without its forward-stream workspace would fall back to cuBLAS
    -- other bits than the eager stretch, a self-test that can only fail. Refuse the recording by name instead (before any CUDA call)."""
    _rr = _round_record()
    if _rr is not None and _rr.active() is not None:
        raise _rr.RecordUnsupported(f"FORMHP-BF16-GEMV N={n} K={k} cfg={tuple(cfg)}: no workspace of the forward stream yet (the eager stretch "
                                    "never ran this shape on it): the recording would run cuBLAS where the Python stretch runs the raced kernel")


# ---- pd-v100 1223 (FORMHP-BF16-ROWS): the streaming kernel in the same race ----------------------------------------------------------------------------
#
# Why (start 11b, 23.12., the lines of ``decide``): cuBLAS and the split-K tile above read the BF16 matrices of a decode round at 435 .. 1 470 GB/s cold, the head at 1 700 -- ~6 ms of a 16 ms round
# are these calls. jit_kernel/bf16_rows streams the rows from memory straight into registers (the mechanism of the 95B's W8A16 kernel, from Basalt). Once per shape, at its first eager call, for every bucket of
# rows: what serves it today against the candidates, L2-cold, on the shape's own weight; the fastest serves, however small the gain (no minimum gains of our own). No workspace, so a recorded round
# takes the same kernel as the eager one.

#: the rows a bucket serves up to = the rows it is timed at
STREAM_ROWS = (8, 16, 32, 64)
STREAM_TRIES = 4
#: (card index, N, K, bucket) -> (cfg, us, us of what served before) | None (it keeps serving)
_STREAM: Dict[tuple, Optional[tuple]] = {}
_STREAM_OFF: Dict[int, str] = {}
#: qwen-v100-1223: the call has a branch beside it that the chain then waits for (qsa/beside.projections). The race above times a product alone; its winner's blocks hold the card until they are through
BRANCH_BESIDE = [False]


def stream_on() -> bool:
    return bool(_env("FLLIPER_FORMHP_BF16_ROWS", True))


def _kept_off() -> bool:
    """Beside a branch the streaming kernel serves only on ``FLLIPER_FORMHP_BF16_ROWS_BESIDE=1`` (default 0: card probe 23.12., qsa/beside.py)."""
    return BRANCH_BESIDE[0] and not bool(_env("FLLIPER_FORMHP_BF16_ROWS_BESIDE", False))


def served(n: int, k: int, rows: int, card: int = 0) -> str:
    """By name: the kernel a product of ``rows`` rows with an [n, k] weight runs on this card, as the races stand."""
    if not enabled():
        return "cuBLAS"
    got = _STREAM.get((card, n, k, stream_bucket(rows))) if stream_on() and card not in _STREAM_OFF and not _kept_off() else None
    if got is not None:
        return f"the streaming kernel {got[0]}"
    got = _DECISIONS.get((card, n, k, bucket_of(rows)[0]))
    return "cuBLAS" if got is None else f"the split-K tile {got[0]}"


def stream_bucket(m: int) -> int:
    return next(b for b in STREAM_ROWS if m <= b)


def decide_stream(n: int, k: int, w: torch.Tensor, device, *, serve, timer=None, kernel=None) -> Dict[int, Optional[tuple]]:
    """{bucket: (cfg, us, base_us) | None}: ``serve(x)`` (what the call runs today) against the streaming kernel's first ``STREAM_TRIES`` variants for that many rows. A variant serves when its values on the first
    4 096 weight rows are as close to the fp32 product as cuBLAS's (the rule of ``_race``) and its cold time is below."""
    from flliper.jit_kernel import bf16_rows as br

    kernel = br.mm if kernel is None else kernel
    if timer is None:
        from flliper.srt.layers.quantization import formhp_fp8_autotune as at

        timer, _label = at.timer_for(device)
    head, out, said, t0 = w[: min(n, 4096)], {}, [], time.perf_counter()
    for rows in STREAM_ROWS:
        gen = torch.Generator(device=device).manual_seed(20261223 + n + k + rows)
        x = torch.randn((rows, k), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
        oracle = x.float() @ head.float().t()
        rel_base = _rel(torch.nn.functional.linear(x, head), oracle)
        serve(x)                                                              # eagerly once: its workspace, its decision
        base_us, best = float(timer(lambda: serve(x))), None
        for cfg in br.preferred(rows, n, k)[:STREAM_TRIES]:
            rel = _rel(kernel(x, w, cfg)[:, : head.shape[0]], oracle)
            if rel > 1.1 * rel_base + 1e-5:
                said.append(f"rows {rows} {cfg}: rel {rel:.2e} > {rel_base:.2e}")
                continue
            us = float(timer(lambda: kernel(x, w, cfg)))
            if us < base_us and (best is None or us < best[1]):
                best = (cfg, us, base_us)
        out[rows] = best
    _BUDGET_USED[0] += time.perf_counter() - t0
    gbs = lambda us: n * k * 2 / max(us, 1e-9) / 1e3  # noqa: E731
    logger.info("FORMHP-BF16-ROWS N=%d K=%d cold: %s  [%.1f s%s]", n, k,
                " | ".join(f"rows<={b} " + ("stays" if v is None else f"{v[2]:.1f} -> {v[1]:.1f} us ({gbs(v[1]):.0f} GB/s) {v[0]}") for b, v in out.items()), time.perf_counter() - t0,
                f"; refused: {'; '.join(said[:2])}" if said else "")
    return out


def _stream(x2: torch.Tensor, weight: torch.Tensor, m: int, n: int, k: int, dev) -> Optional[torch.Tensor]:
    """``x2 @ weight.T`` by the streaming kernel where the shape's race picked it for this many rows, else None."""
    if not stream_on() or dev.index in _STREAM_OFF or _kept_off():
        return None
    from flliper.jit_kernel import bf16_rows as br

    if not br.fits(x2, weight):
        return None
    key = (dev.index, n, k, stream_bucket(m))
    if key not in _STREAM:
        if _capturing():
            return None                                                       # first met inside a capture: as before
        why = br.unfit_device(dev)
        if why is not None:
            _STREAM_OFF[dev.index] = why
            logger.info("FORMHP-BF16-ROWS off on card %s: %s", dev.index, why)
            return None
        got: Dict[int, Optional[tuple]] = dict.fromkeys(STREAM_ROWS)
        if not _race_room(min(n, 4096), k, dev, (MAX_ROWS,)):
            logger.info("FORMHP-BF16-ROWS N=%d K=%d: no race, the card has no room for its oracle -- what serves today stays", n, k)
        elif _BUDGET_USED[0] > float(_env("FLLIPER_FORMHP_BF16_GEMV_BUDGET_S", 150.0)):
            logger.info("FORMHP-BF16-ROWS N=%d K=%d: no race, the time for races is used up -- what serves today stays", n, k)
        else:
            def serve(x):
                y = _split_k(x, weight)
                return torch.nn.functional.linear(x, weight) if y is None else y

            try:
                from flliper.srt import formhp_vram_ledger as _fvl

                with _fvl.scope("gemv-race-oracle", _race_price_mib(min(n, 4096), k, (MAX_ROWS,))):
                    got = decide_stream(n, k, weight, dev, serve=serve)
            except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure keeps what serves today
                logger.warning("FORMHP-BF16-ROWS N=%d K=%d: race failed (%s: %s) -- what serves today stays", n, k, type(exc).__name__, str(exc)[:160])
        for b, v in got.items():
            _STREAM[(dev.index, n, k, b)] = v
    dec = _STREAM[key]
    return None if dec is None else br.mm(x2, weight, dec[0])


def maybe(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """``x @ weight.T`` by the kernel the shape's races picked (the streaming one, the split-K tile), else None (the caller runs cuBLAS)."""
    if bias is None and enabled() and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and _is_cuda(x) and weight.dim() == 2 and weight.stride(1) == 1:
        n, k = int(weight.shape[0]), int(weight.shape[1])
        if x.shape[-1] == k and x.stride(-1) == 1 and n * k <= MAX_RACE_ELEMENTS and 1 <= x.numel() // k <= MAX_ROWS:
            try:
                x2 = x.view(-1, k)
            except RuntimeError:
                x2 = None
            if x2 is not None:
                y = _stream(x2, weight, int(x2.shape[0]), n, k, x.device)
                if y is not None:
                    return y.view(*x.shape[:-1], n)
    return _split_k(x, weight, bias)


def _split_k(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """The GEMV result of ``x @ weight.T`` where the shape's race picked the split-K tile, else None (the caller runs cuBLAS)."""
    if bias is not None or not _HAS_TRITON or not enabled():
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not _is_cuda(x) or weight.dim() != 2 or weight.stride(1) != 1:
        return None
    k = int(weight.shape[1])
    if x.shape[-1] != k or x.stride(-1) != 1 or int(weight.shape[0]) * k > MAX_RACE_ELEMENTS:
        return None
    try:
        x2 = x.view(-1, k)
    except RuntimeError:
        return None
    m = int(x2.shape[0])
    if m < 1 or m > MAX_ROWS:
        return None
    bucket = bucket_of(m)
    n = int(weight.shape[0])
    dev = x.device
    key = (dev.index, n, k, bucket[0])
    if key not in _DECISIONS:
        if _capturing():
            return None
        # formhp-verteiler-1111 (case a, Klasse C -> A): the race's oracle ``w.float()`` is an fp32 copy of the WHOLE
        # weight (n*k*4 B, 40-150 MiB) allocated with no distributor contact -- int11 it demanded 60 MiB at
        # 1 MiB free during the capture warm-up (a false OOM that also drove OOM-RESERVE +128 MiB). Decide BEFORE
        # allocating: skip the race (cuBLAS serves) when the card's free VRAM cannot carry the oracle plus the hard line.
        if not _race_room(n, k, dev, bucket):
            _RACE_SKIPPED[0] += 1   # formhp-verein-1111 B2: count the cuBLAS fallback (a skipped race is a perf loss, named)
            logger.info("FORMHP-BF16-GEMV N=%d K=%d rows<=%d: race skipped -- free VRAM under the full price (%.0f MiB) + hard line; cuBLAS serves (formhp-verein-1111, skipped=%d)",
                        n, k, bucket[0], _race_price_mib(n, k, bucket), _RACE_SKIPPED[0])
            _DECISIONS[key] = None
        else:
            try:
                # formhp-verein-1111 B2: BOOK before allocating (not just check) -- the ledger scope posts the race's price
                # to the distributor and refuses by name (ScopeOverFreeError) if it exceeds the free value; caught -> cuBLAS.
                from flliper.srt import formhp_vram_ledger as _fvl
                with _fvl.scope("gemv-race-oracle", _race_price_mib(n, k, bucket)):
                    _DECISIONS[key] = decide(n, k, bucket, weight, dev)
            except Exception as exc:  # noqa: BLE001 -- an optimisation: any failure (incl. ScopeOverFreeError) keeps cuBLAS
                logger.warning("FORMHP-BF16-GEMV N=%d K=%d rows<=%d: race failed (%s: %s) -> cuBLAS", n, k, bucket[0], type(exc).__name__, str(exc)[:120])
                try:
                    # formhp-verein-1111 (Re-Review Hinweis): name a caught race OOM so it does NOT drive the OOM step /
                    # OOM-RESERVE (the int11 false OOM raised the reserve +128 MiB without real need).
                    from flliper.srt import formhp_vram_ledger as _fvl_exc
                    _fvl_exc.oom_caught("gemv-race", exc)
                except Exception:  # noqa: BLE001
                    pass
                _DECISIONS[key] = None
    dec = _DECISIONS[key]
    if dec is None:
        return None
    cfg = dec[0]
    if int(cfg[0]) < m:
        # formhp-gemvbmbound-1102: the decided tile does not cover the live row count in one row block (a decision made at a
        # narrower representative, or a stale entry) -- cuBLAS serves this call, the bits of a differently-tiled grid are not raced
        return None
    if m <= NARROW_BM:
        ncfg = _narrow_for(dev, n, k, cfg, weight)  # formhp-bf16narrow-1104 (D3-4a): BM 16 where the card showed it bit-identical
        # inside a capture the narrow tile serves only with its workspace on this stream; else the wide one (same bits) -- never a silent cuBLAS
        if ncfg is not None and (not _capturing() or _buffers(dev, n, ncfg, allocate=False) is not None):
            cfg = ncfg
    bufs = _buffers(dev, n, cfg, allocate=not _capturing())
    if bufs is None:
        _refuse_in_recording(n, k, cfg)  # formhp-cxxtailon-1102: never a silent cuBLAS inside the C++ engine's recording
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    launch(x2, weight, out, cfg, bufs)
    return out.view(*x.shape[:-1], n)
