# SPDX-License-Identifier: Apache-2.0
"""formhp-samplerparity-1029 (FORMHP-SAMPLER-PARITY): the speculative verify's target distribution is the normal sampler's.

Decision 29.10. (correctness, no accuracy trade-off): a speculative verify is exact only against ITS target
distribution. ``build_dflash_verify_target_probs`` built one that differs from what ``layers/sampler.py`` samples from:

* min_p was ignored (``need_min_p_sampling`` / ``min_ps`` were never read) -- a request with min_p > 0 got another distribution
  with speculation than without;
* top-k and top-p were applied top-k FIRST (softmax over the top-k, renormalise, top-p on the renormalised row), while the
  normal sampler (backend flashinfer, no min_p) calls ``top_k_top_p_sampling_from_probs(..., filter_apply_order="joint")``:
  a token is kept iff ``#(probs > p_x) < top_k`` AND ``sum(probs > p_x) < top_p``, both on the ORIGINAL full-vocabulary
  probabilities (flashinfer ``TopKTopPSamplingFromProbKernel``: ``aggregate_gt_pivot.count < k && .value < p``), then the
  kept set is sampled proportionally. The top-k-first order puts the nucleus boundary at ``top_p * s`` of the original mass
  (s = mass of the top-k), so the boundary token differs.

The normal sampler's three cases (layers/sampler.py ``_sample_from_probs``), reproduced here:

  flashinfer, no min_p     joint                                  (``top_k_top_p_sampling_from_probs`` "joint")
  flashinfer, min_p batch  top-k renorm -> top-p renorm -> min_p  (``top_k_renorm_prob``, ``top_p_renorm_prob``,
                           ``min_p_sampling_from_probs``: keep ``p >= min_p * max(p)``)
  pytorch backend          joint, then min_p on the filtered row  (``top_k_top_p_min_p_sampling_from_probs_torch``)

``need_min_p_sampling`` is a BATCH flag in the normal sampler (any row with min_p > 0 puts the whole batch on the min_p
path), so it is here too: the verify sees the same ``sampling_info`` the sampler would.

Everything below is plain torch on a sorted-descending candidate row (no sgl-kernel, no host read): CPU-testable bit for
bit, and device-only for the captured selacc graph (FORMHP-SEGGRAPH name=selacc stages ``min_ps`` beside ``top_ks`` /
``top_ps``). The sparse path keeps the top-k candidate set (``torch.topk`` is already sorted) and normalises against the
full-vocabulary ``logsumexp`` -- one more pass over the logits, the joint filter needs the ORIGINAL mass.

Known, accepted differences (measure zero / kernel-internal): ties at the top-k boundary (the kernel counts ``probs > p_x``,
rank order keeps exactly k), float summation order of the kernel's rejection loop.

Switch ``FLLIPER_FORMHP_SAMPLER_PARITY`` (default on; 0 = the pre-1029 construction, byte for byte). The boot self-test
(``ensure_selftest``) grades the construction against an independent float64 reference and, on a CUDA device with the
flashinfer sampling kernels, against the normal sampler's own kernels (support exactly, frequencies within 5 sigma); a FAIL
switches back to the old construction for the process, named.

Fremdprojekte: flashinfer ``sampling.cuh`` (Apache-2.0) -- the joint rule read from the kernel, not copied; the in-tree
``layers/sampler.py`` torch backend -- the reference semantics. Nothing else applies: this is a correctness alignment.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

TAG = "FORMHP-SAMPLER-PARITY"
ENV = "FLLIPER_FORMHP_SAMPLER_PARITY"

MODE_JOINT = "joint"
MODE_TOPK_FIRST_MINP = "topk_first_minp"  # the flashinfer min_p path
MODE_LEGACY = "legacy"

_lock = threading.Lock()
_verdict: Optional[bool] = None  # None = not graded yet


def switch_on() -> bool:
    if _verdict is False:
        return False
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def normal_sampler_is_torch_backend() -> bool:
    """Does ``Sampler._sample_from_probs`` take the torch-native path (backend pytorch, or flashinfer without sgl kernels)?"""
    try:
        from flliper.srt.runtime_context import get_server_args

        backend = get_server_args().sampling_backend
    except Exception:  # noqa: BLE001 -- no server args (unit tests): the default backend
        backend = "flashinfer"
    if backend == "flashinfer":
        try:
            from flliper.srt.layers import sampler as _s

            return not bool(getattr(_s, "_has_sgl_sampling_kernels", True))
        except Exception:  # noqa: BLE001
            return False
    return backend == "pytorch"


def filter_mode(need_min_p: bool) -> str:
    """The normal sampler's filter order for this batch."""
    if need_min_p and not normal_sampler_is_torch_backend():
        return MODE_TOPK_FIRST_MINP
    return MODE_JOINT


def _renorm(p: torch.Tensor) -> torch.Tensor:
    return p / p.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(p.dtype).tiny)


def filter_sorted(
    p: torch.Tensor,
    *,
    top_ks: Optional[torch.Tensor],
    top_ps: Optional[torch.Tensor],
    min_ps: Optional[torch.Tensor],
    need_k: bool,
    need_p: bool,
    need_min_p: bool,
    mode: str,
) -> torch.Tensor:
    """Filter a candidate row set ``p`` [N, K], sorted DESCENDING, normalised against the full vocabulary (sum <= 1; the
    candidates hold every token the filters can keep). Returns the filtered, renormalised [N, K] rows (float32).

    ``top_ks`` int [N] (rank cut), ``top_ps`` float [N], ``min_ps`` float [N]; a flag False skips that stage."""
    p = p.float()
    n, k = p.shape
    if need_k:
        rank = torch.arange(k, device=p.device).view(1, k)
        p = torch.where(rank < top_ks.to(torch.int64).view(-1, 1), p, torch.zeros_like(p))
    if mode == MODE_TOPK_FIRST_MINP and need_k:
        p = _renorm(p)  # top_k_renorm_prob
    if need_p:
        # keep the tokens whose PRECEDING mass is < top_p (flashinfer: ``aggregate(probs > p_x) < top_p``); in the joint order
        # the mass is the original one, in the top-k-first order the renormalised one -- ``p`` is exactly that in each case
        prev = torch.cumsum(p, dim=-1) - p
        p = torch.where(prev < top_ps.float().view(-1, 1), p, torch.zeros_like(p))
    p = _renorm(p)
    if need_min_p:
        # keep p >= min_p * max(p); sorted descending, the max is column 0 (rows with min_p == 0 keep every non-zero entry)
        thr = min_ps.float().view(-1, 1) * p[:, :1]
        p = torch.where(p >= thr, p, torch.zeros_like(p))
        p = _renorm(p)
    return p


#: §96 (5-card form 230v5h, runs 3 and 4 dead at the same round, CXXWARM varmixgreedy-bs5: OOM 116 MiB in ``filter_dense``'s sort, selacc's capture having failed
#: so the key ran EAGER): the dense filter sorted ALL rows at once -- values fp32 + indices int64 + the filter's temporaries (~28 bytes per element at peak, 5-7
#: copies of the [rows, vocab] matrix) against the 3 copies the verify books (formhp_chunk_fit.VERIFY_PROB_COPIES: scaled logits, probs, target). Every
#: step of the filter is per ROW (sort / cumsum / where / renorm along the vocabulary), so the rows go through in chunks whose transient fits
#: ``FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB`` (default 48; 0 = one shot as before) and are written into ONE output matrix: the peak is the booked 3 copies
#: + one chunk's transient, bit for bit the single-shot rows (a stable sort on both sides: the radix sort of the GPU is stable, the CPU one is made so). The
#: same code is what the captured selacc graph records, so its capture pool's working set shrinks the same way.
DENSE_BYTES_PER_ELEMENT = 32
DENSE_CHUNK_DEFAULT_MIB = 48.0
STATS = {"calls": 0, "chunked_calls": 0, "chunks": 0, "max_transient_mib": 0.0, "shapes": set()}


def dense_chunk_mib() -> float:
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB.get())
    except Exception:  # noqa: BLE001 -- no registry (unit context): the raw variable
        try:
            return float(os.environ.get("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", DENSE_CHUNK_DEFAULT_MIB))
        except ValueError:
            return DENSE_CHUNK_DEFAULT_MIB


def dense_chunk_rows(n: int, vocab: int, budget_mib: Optional[float] = None) -> int:
    """Rows per chunk: the transient of one chunk (``DENSE_BYTES_PER_ELEMENT`` per element) within the budget; ``n`` (one shot) when the budget is 0 or covers all rows."""
    mib = dense_chunk_mib() if budget_mib is None else float(budget_mib)
    if mib <= 0.0 or n <= 0:
        return max(1, n)
    return max(1, min(n, int(mib * 2**20 // (max(1, vocab) * DENSE_BYTES_PER_ELEMENT))))


def _note_dense(n: int, vocab: int, rows: int, chunks: int) -> None:
    STATS["calls"] += 1
    if chunks > 1:
        STATS["chunked_calls"] += 1
        STATS["chunks"] += chunks
    tr = rows * vocab * DENSE_BYTES_PER_ELEMENT / 2**20
    if tr > STATS["max_transient_mib"]:
        STATS["max_transient_mib"] = tr
    key = (n, vocab, rows)
    _fe_dense(tr, chunks, key not in STATS["shapes"])
    if key not in STATS["shapes"] and len(STATS["shapes"]) < 32:
        STATS["shapes"].add(key)
        logger.info("%s dense filter rows=%d vocab=%d -> %d chunk(s) of %d row(s): transient <= %.1f MiB per chunk beside the booked 3 copies (%.1f MiB each); one-shot would "
                    "need %.1f MiB (§96: FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB=%g, 0 = one shot; bit for bit the same rows)", TAG, n, vocab, chunks, rows, tr,
                    n * vocab * 4 / 2**20, n * vocab * DENSE_BYTES_PER_ELEMENT / 2**20, dense_chunk_mib())


FE_NAME = "sampler-dense-chunk"


def _fe_dense(transient_mib: float, chunks: int, new_shape: bool) -> None:
    """FEATURE-EFFECT sampler-dense-chunk (§96): the dense filter's transient per chunk (MiB, analytic: 32 bytes an element) against the budget -- once per new shape;
    the calls and chunks as counters (a list append under an uncontended lock, no wait)."""
    try:
        from flliper.srt import feature_effect as fe

        if FE_NAME not in fe._FEATURES:
            fe.register(FE_NAME, "dense_chunk_transient_mib", max(1.0, dense_chunk_mib()), None, cost="a few more small kernels per dense verify (one sort per chunk instead of one in all)",
                        physics_src="the booked VERIFY_PROB_COPIES (3 copies of rows x vocab x 4 B) + one chunk's transient")
        fe.count(FE_NAME, "dense_calls", 1.0)
        if chunks > 1:
            fe.count(FE_NAME, "chunked_calls", 1.0)
        if new_shape:
            fe.observe(FE_NAME, float(transient_mib))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _row_slice(t: Optional[torch.Tensor], i: int, j: int) -> Optional[torch.Tensor]:
    return None if t is None else t[i:j]


def filter_dense(
    probs: torch.Tensor,
    *,
    top_ks: Optional[torch.Tensor],
    top_ps: Optional[torch.Tensor],
    min_ps: Optional[torch.Tensor],
    need_k: bool,
    need_p: bool,
    need_min_p: bool,
    mode: str,
) -> torch.Tensor:
    """The same filter over full dense rows [N, V] (softmax output): sort, ``filter_sorted``, scatter back. The fallback when
    the top-k candidate set cannot stand in for the vocabulary (no top-k, top_k >= vocab, sparse path off). Rows go through in
    chunks (§96, see ``DENSE_BYTES_PER_ELEMENT``): every stage is per row, so the chunked result equals the one-shot one bit for bit."""
    probs = probs.float()
    n, vocab = int(probs.shape[0]), int(probs.shape[-1])
    rows = dense_chunk_rows(n, vocab)
    chunks = (n + rows - 1) // rows if n else 1
    _note_dense(n, vocab, rows, chunks)
    out = torch.empty_like(probs)
    for i in range(0, max(n, 1), rows):
        j = min(n, i + rows)
        sp, idx = probs[i:j].sort(dim=-1, descending=True, stable=True)
        kept = filter_sorted(
            sp, top_ks=_row_slice(top_ks, i, j), top_ps=_row_slice(top_ps, i, j), min_ps=_row_slice(min_ps, i, j), need_k=need_k, need_p=need_p,
            need_min_p=need_min_p, mode=mode,
        )
        del sp
        out[i:j].zero_()
        out[i:j].scatter_(1, idx, kept)
        del idx, kept
    return out


def min_p_dense(probs: torch.Tensor, min_ps: torch.Tensor) -> torch.Tensor:
    """min_p alone on dense rows (no sort: keep ``p >= min_p * max(p)``), for the dense paths whose top-k / top-p stage is a
    kernel or absent. IN PLACE on ``probs`` (the caller's own tensor: a [rows, vocab] fp32 row set is the verify's transient,
    booked as 3 copies by formhp_chunk_fit.VERIFY_PROB_COPIES -- a fresh output beside it would be a fourth)."""
    thr = min_ps.float().view(-1, 1) * probs.max(dim=-1, keepdim=True).values
    probs.masked_fill_(probs < thr, 0.0)
    return probs.div_(probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(probs.dtype).tiny))


# ----------------------------------------------------------------------------------------------------------------------
# boot self-test


def reference_probs(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    *,
    flashinfer_minp_order: bool,
) -> torch.Tensor:
    """Independent float64 reference for ONE row [V]: the normal sampler's rule written as a per-token predicate
    (``#(probs > p_x) < k`` and ``sum(probs > p_x) < p`` for the joint order), no sorting machinery shared with the
    construction under test."""
    pr = torch.softmax(logits.double() / float(temperature), dim=-1)
    vocab = pr.shape[0]

    def top_k_keep(x):
        return torch.stack([(x > x[i]).sum() < top_k for i in range(vocab)]) if top_k < vocab else torch.ones_like(x, dtype=torch.bool)

    def top_p_keep(x):
        if top_p >= 1.0:
            return torch.ones_like(x, dtype=torch.bool)
        return torch.stack([x[x > x[i]].sum() < top_p for i in range(vocab)])

    if flashinfer_minp_order:
        pr = torch.where(top_k_keep(pr), pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
        pr = torch.where(top_p_keep(pr), pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    else:
        keep = top_k_keep(pr) & top_p_keep(pr)
        pr = torch.where(keep, pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    if min_p > 0.0:
        pr = torch.where(pr >= min_p * pr.max(), pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    return pr


class _Info:
    """The three-field sampling_info the target-prob builder reads."""

    def __init__(self, temps, top_ks, top_ps, min_ps):
        self.temperatures = temps
        self.top_ks = top_ks
        self.top_ps = top_ps
        self.min_ps = min_ps
        self.need_top_k_sampling = bool((top_ks < (1 << 29)).any())
        self.need_top_p_sampling = bool((top_ps < 1.0).any())
        self.need_min_p_sampling = bool((min_ps > 0).any())


def run_selftest(device: Any, *, vocab: int = 1024, seed: int = 20261029, samples: int = 16384) -> Tuple[bool, str]:
    """Grade ``build_dflash_verify_target_probs`` on synthetic logits over a (top_k, top_p, min_p) grid. Returns (ok, why)."""
    from flliper.srt.speculative import dflash_utils as du

    dev = torch.device(device)
    g = torch.Generator().manual_seed(seed)
    grid = [  # (top_k, top_p, min_p)
        (20, 0.8, 0.0), (20, 0.8, 0.1), (1 << 30, 0.8, 0.0), (20, 1.0, 0.0), (5, 0.95, 0.05), (1 << 30, 1.0, 0.2), (3, 0.5, 0.0),
    ]
    rows = len(grid)
    base = torch.randn(rows, vocab, generator=g) * 2.0
    base[:, :3] += 4.0  # a head, so top-p / min_p cut something
    temps = torch.full((rows,), 0.7)
    top_ks = torch.tensor([x[0] for x in grid], dtype=torch.int32)
    top_ps = torch.tensor([x[1] for x in grid], dtype=torch.float32)
    min_ps = torch.tensor([x[2] for x in grid], dtype=torch.float32)
    info = _Info(temps.to(dev).view(-1, 1), top_ks.to(dev), top_ps.to(dev), min_ps.to(dev))
    flashinfer_order = info.need_min_p_sampling and filter_mode(True) == MODE_TOPK_FIRST_MINP
    # bs = rows, one verify row per seat (draft_token_num 1): each grid point is its own seat
    got = du.build_dflash_verify_target_probs(
        next_token_logits=base.to(dev), sampling_info=info, draft_token_num=1, bs=rows,
        max_top_k=min(int(top_ks.max()), vocab), uniform_top_k_value=None,
    ).view(rows, vocab).double().cpu()
    worst = 0.0
    for r, (k, p, mp) in enumerate(grid):
        ref = reference_probs(base[r], 0.7, min(k, vocab), p, mp, flashinfer_minp_order=flashinfer_order)
        worst = max(worst, float((got[r] - ref).abs().max()))
    if worst > 2e-5:
        return False, f"construction differs from the float64 reference by {worst:.3g} (grid {grid})"
    leg = ""
    if dev.type == "cuda":
        try:
            leg = _normal_sampler_leg(dev, info, got, base, samples)
        except Exception as e:  # noqa: BLE001 -- the kernels are not here: the reference leg stands
            leg = f"; normal-sampler leg skipped ({type(e).__name__}: {e})"
        if leg.startswith("FAIL"):
            return False, leg
    return True, f"{rows} (top_k, top_p, min_p) rows, max |diff| to the float64 reference {worst:.2g}, mode={'topk_first_minp' if flashinfer_order else 'joint'}{leg}"


def _normal_sampler_leg(dev, info, got, base, samples) -> str:
    """The normal sampler's own kernels, exactly as ``Sampler._sample_from_probs`` calls them, sampled ``samples`` times per
    row: no token outside the construction's support, frequencies within 5 sigma."""
    from flliper.srt.layers import sampler as _s

    if not hasattr(_s, "top_k_top_p_sampling_from_probs"):
        raise RuntimeError("flashinfer sampling kernels not imported by layers.sampler")
    # a PRIVATE generator: the global CUDA RNG belongs to the verify (rank-uniform draws, the selacc graph's philox bookkeeping)
    gen = torch.Generator(device=dev).manual_seed(7)
    rows, vocab = got.shape
    # the normal sampler works on the temperature-softmax of the same logits the construction was fed
    probs_all = torch.softmax(base.to(dev) / 0.7, dim=-1)
    bad = []
    for r in range(rows):
        prow = probs_all[r : r + 1].expand(samples, vocab).contiguous()
        ks = info.top_ks[r : r + 1].expand(samples).contiguous()
        ps = info.top_ps[r : r + 1].expand(samples).contiguous()
        mps = info.min_ps[r : r + 1].expand(samples).contiguous()
        if info.need_min_p_sampling:
            if not hasattr(_s, "top_k_renorm_prob") or _s.top_k_renorm_prob is None:
                raise RuntimeError("sgl_kernel renorm kernels unavailable")
            pr = _s.top_k_renorm_prob(prow, ks)
            pr = _s.top_p_renorm_prob(pr, ps)
            ids = _s.min_p_sampling_from_probs(pr, mps, generator=gen)
        else:
            ids = _s.top_k_top_p_sampling_from_probs(prow, ks, ps, filter_apply_order="joint", generator=gen)
        freq = torch.bincount(ids.to(torch.int64), minlength=vocab).double().cpu() / samples
        tgt = got[r]
        outside = float(freq[tgt <= 0].sum())
        sig = (tgt * (1 - tgt) / samples).sqrt()
        dev_ = ((freq - tgt).abs() - 5 * sig - 2e-3).max()
        if outside > 0 or float(dev_) > 0:
            bad.append(f"row {r}: outside-support mass {outside:.4g}, worst excess {float(dev_):.3g}")
    if bad:
        return "FAIL: the normal sampler's kernels disagree with the construction: " + "; ".join(bad)
    return f"; normal-sampler kernels agree ({samples} draws/row, support exact, 5 sigma)"


def ensure_selftest(device: Any) -> bool:
    """Once per process, before the first sampling verify (never while a stream captures). True = the parity construction is
    in force. A FAIL (or an error) puts the old construction back for the process and says so."""
    global _verdict
    if _verdict is not None:
        return bool(_verdict) and switch_on()
    if not switch_on():
        return False
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return True  # graded at the first eager round; the construction itself is graph-safe
    except Exception:  # noqa: BLE001
        pass
    with _lock:
        if _verdict is not None:
            return bool(_verdict) and switch_on()
        try:
            ok, why = run_selftest(device)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"self-test raised {type(e).__name__}: {e}"
        _verdict = bool(ok)
        (logger.info if ok else logger.error)(
            "%s self-test %s: %s (verify target = the normal sampler's distribution: min_p applied, joint top-k/top-p; "
            "%s=0 / a FAIL = the pre-1029 construction)", TAG, "PASSED" if ok else "FAILED", why, ENV,
        )
        return bool(ok)


def reset_for_tests() -> None:
    global _verdict
    _verdict = None
