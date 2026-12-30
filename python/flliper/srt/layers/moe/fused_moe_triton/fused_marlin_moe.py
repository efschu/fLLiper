import logging
import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from flliper.srt.environ import envs
from flliper.srt.utils import is_cuda
from flliper.srt.utils.custom_op import register_custom_op

from flliper.srt.layers.moe.marlin_call_rules import marlin_act_epilogue, marlin_act_on, marlin_cache_numels  # noqa: F401  # what a planner without this module's kernels reads too

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()

# --- Task #49 (20.09.): the Marlin lock-workspace discriminator -------------
#
# Every caller of this function hands in a workspace that was allocated ONCE
# and is then reused by every call: the wNa16 MoE scheme allocates
# ``layer.workspace`` in process_weights_after_loading
# (compressed_tensors_wNa16_moe.py: ``marlin_make_workspace(device, 4)``), the
# MoE runner keeps a process-global ``MARLIN_MOE_WORKSPACE``. Marlin uses it as
# its inter-threadblock lock buffer and is expected to leave it zeroed; if a
# launch ever does not, the NEXT launch starts with locks already taken and its
# parallel-k reduction can read a partial tile. Under expert-major prefill one
# layer issues many launches back to back over the same buffer, which is the
# shape that would make such a leak visible only sporadically.
#
# FLLIPER_MOE_MARLIN_PRIVATE_WORKSPACE=1 drops the supplied buffer and allocates
# a freshly ZEROED one per call (the same size the None-branch below computes),
# so the second needle boot can decide the question by A/B instead of argument.
# It costs one small zeroed int allocation per MoE GEMM; it is a probe, not a
# fix. Scope it per rank the way the launcher scopes every other per-rank env.
_PRIVATE_WS = {"on": None}
_WS_LOGGED = {"done": False}


def marlin_private_workspace_on() -> bool:
    if _PRIVATE_WS["on"] is None:
        _PRIVATE_WS["on"] = str(
            os.environ.get("FLLIPER_MOE_MARLIN_PRIVATE_WORKSPACE", "0")
        ).strip().lower() in ("1", "true", "on")
    return bool(_PRIVATE_WS["on"])


def _log_workspace_provenance(workspace) -> None:
    """Once per process, name whether this path uses a SHARED workspace at all.

    That is the 'probe and prove' half of the switch: a probe that turns off
    a mechanism the path never used would be a null result misread as an
    exoneration, so the log states the mechanism's presence before the A/B."""
    if _WS_LOGGED["done"]:
        return
    _WS_LOGGED["done"] = True
    try:
        logger.error(
            "[nan-disc2] marlin MoE workspace: supplied=%s numel=%s ptr=%s nonzero=%s "
            "private=%s -- a supplied buffer is the SHARED lock workspace (allocated "
            "once at load, reused by every call/wave/slice); private=on replaces it "
            "with a freshly zeroed one per call",
            workspace is not None,
            int(workspace.numel()) if workspace is not None else None,
            hex(workspace.data_ptr()) if workspace is not None else None,
            int((workspace != 0).sum().item()) if workspace is not None else None,
            marlin_private_workspace_on(),
        )
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a GEMM
        logger.debug("[nan-disc2] workspace provenance log skipped: %s", exc)


# --- Task #49 (20.09.): the C-buffer discriminator, '[nan-probe-c]' ---------
#
# What the fn8ap/fn8aq needle boots established, and what is left after it:
#
#   * the NaN originates on rank 0 ONLY (fn8ap call 1129, fn8aq call 525; the
#     other two ranks log 'finite in' at that call and only see it after the
#     combine all-reduce). Rank 0 is the RTX 5090 -- the boot's own ledger line
#     names GPU 0 as the 5090, and the shared lock workspace is 680 = 170 SMs
#     x 4 there against 272 = 68 x 4 on the two 3080s.
#   * fn8aq's per-wave guard puts 8684 of 32073 non-finite rows in WAVE 0 --
#     the resident-only wave, whose ``resolve()`` returns an EMPTY fetch plan,
#     so not one byte crosses PCIe in it. A fetch/slot race cannot produce
#     that, and the partials table is written AFTER the guard reads the wave's
#     output, so it cannot either. The fault is inside ONE fused_marlin_moe
#     call, on one card.
#
# The only thing this call does differently on that one card is
# ``use_atomic_add`` (see the rule below): bf16 + compute capability >= 9 is
# true on sm120 and false on sm86, and with it true AND a k-split slice the
# kernel accumulates into C with atomicAdd after zeroing C from inside the
# kernel and hand-shaking through the lock buffer -- on top of a C that came
# from ``torch.empty``. Two candidate faults remain, and they need different
# repairs:
#
#   (U) UNWRITTEN -- rows of ``intermediate_cache3`` that no thread block ever
#       stores to, read by moe_sum_reduce as allocator garbage. Repair: zero
#       the cache.
#   (W) WRITTEN-NONFINITE -- the rows ARE written and the value is wrong, i.e.
#       the accumulate/lock protocol. Repair: do not take that path.
#
# FLLIPER_MOE_MARLIN_C_SENTINEL=1 separates them in ONE boot: the shared
# cache13 arena is pre-filled with a finite sentinel instead of being left
# uninitialised, and whenever the GEMM's own output has non-finite rows the
# probe counts how many of those rows are still ENTIRELY sentinel (= never
# written) and logs the verdict. FLLIPER_MOE_MARLIN_ATOMIC_ADD=0/1 then forces
# the branch the verdict names; 0 is the deterministic lock-based reduce the
# two 3080s already run without a fault, so it is a candidate FIX, not only a
# probe.
#
# HOW IT ENDED (fn8c8b..fn8c12, the same day): neither U nor W. The NaN came in
# with the router's weights -- the fused gate read its logits before they were
# written, launched as a dependent kernel on sm_120. Repaired there
# (jit_kernel/moe_fused_gate.py, jit_kernel/utils.py is_arch_support_pdl). The
# atomic accumulate was a suspect only: never convicted, and never run again
# since, so no accepted run speaks for it either (resolve_atomic_add).
_C_SENTINEL = {"on": None}
_ATOMIC_ADD = {"mode": None}
_ATOMIC_LOGGED = {"done": False}

# -2**-14: exact in bf16 AND fp16 (fp16's smallest normal), so the fill
# survives the dtype round-trip bit-for-bit and an equality test is exact. A
# real activation hitting it in every one of K columns of a row is not a
# failure mode this probe has to price.
C_SENTINEL_VALUE = -6.103515625e-05


# --- Task #49 (2026-09-20, fn8c2 fallout): the STAGE discriminator ----------
#
# fn8c2 ran with the epilogue barrier ON and stayed red. Its 1293 VERDICT lines
# decompose as follows, and the decomposition is the reason this probe exists:
#
#   * 1290 of them are `M=8192 topk=10 bad_rows=8192` -- EVERY row bad, on all
#     three ranks, 430 times each. That is the poisoned residual being carried
#     forward, not 430 independent faults.
#   * exactly THREE are originating calls, all on TP0, all wave-slice
#     (`topk=1`): M=29948 bad=525, M=40960 bad=806, M=8853 bad=109 -- between
#     1.2 % and 2.0 % of the rows.
#   * two of those three report the IDENTICAL first_bad rows [17..24] for two
#     different M. A timing race producing the same row set in two independent
#     launches is a coincidence; the same rows carrying bad DATA is not.
#   * the third reports [6, 7, 8, 10, 180, 181, 182, 184] -- rows 9 and 183 are
#     FINE inside the run. Warp-fragment corruption does not leave holes; a
#     per-token defect does.
#
# And the verdict the existing probe can produce says nothing about this:
# `W-WRITTEN-NONFINITE` means "the row was written and is not finite". It never
# looks at the INPUT. "The kernel computed garbage" and "the kernel faithfully
# multiplied a NaN it was handed" are the same verdict today.
#
# Level 2 separates them. It walks the four stages of one fused_marlin_moe call
# in order -- A (hidden_states) -> GEMM1 -> activation -> GEMM2 -- and names the
# FIRST one that carries a non-finite row, plus whether the bad output rows are
# a SUBSET of the bad input rows. A subset is the signature of transport; a
# disjoint or larger set is the signature of production.
_PROBE_LEVEL = {"n": None}
_STAGE_LOGGED = {"n": 0}

#: How many stage reports one process emits before it goes quiet. The residual
#: poisoning repeats the same finding hundreds of times (1290 of fn8c2's 1293
#: lines); the first handful carry all the information.
_STAGE_LOG_BUDGET = 24

#: The four stages of one call, in dataflow order. Named here so the classifier
#: and the report cannot disagree about the order.
#: Task #49, after fn8c6. The walk gained a stage between ACT and GEMM2, and
#: the reason is the whole finding of that boot.
#:
#: fn8c6 put the origin on GEMM2 and NOWHERE else: bad_A=0, bad_gemm1=0,
#: bad_act=0, bad_gemm2=396 with transport GEMM2:PRODUCED-HERE, on the three
#: eager wave-slice calls of TP0. So the question became: what does GEMM2
#: consume that GEMM1 does not?
#:
#: Reading the two call sites, there are exactly three differences, and only
#: one of them is DATA:
#:   * ``size_k`` -- intermediate (640) instead of hidden (2560);
#:   * ``top_k=1`` instead of ``topk``;
#:   * ``mul_topk_weights=True`` instead of False.
#:
#: The third one is the only one that feeds a new TENSOR into the kernel.
#: With it set, ``write_result`` does
#: ``res = __hmul2(res, sh_block_topk_weights[row])`` per half2 -- and
#: ``__hmul2`` of a finite product with a non-finite weight is non-finite. A
#: NaN in ``topk_weights`` therefore lands in GEMM2's output while GEMM1,
#: ACT and A stay provably clean: EXACTLY the fn8c6 pattern, with no kernel
#: defect required.
#:
#: ``weights_scales_finite`` did not cover this: it checks the QUANTIZATION
#: scales (w1_scale/w2_scale), never the ROUTER weights. That gap is why
#: fn8c6 could report "finite weights and scales" next to a GEMM2 that
#: produced NaN.
STAGE_ORDER = ("INPUT-A", "ROUTER-W", "GEMM1", "ACT", "GEMM2")


def _read_probe_level() -> int:
    """The env, read fresh. Unmemoized on purpose: each of the two public
    accessors owns its OWN memo slot, so clearing one of them (which is how the
    existing #49 tests drive this switch) re-reads the environment instead of
    being shadowed by the other one's cache."""
    raw = str(os.environ.get("FLLIPER_MOE_MARLIN_C_SENTINEL", "0")).strip().lower()
    if raw in ("2", "stage", "stages"):
        return 2
    if raw in ("1", "true", "on", "yes"):
        return 1
    return 0


def marlin_probe_level() -> int:
    """FLLIPER_MOE_MARLIN_C_SENTINEL: 0 off, 1 sentinel, 2 sentinel + stages.

    '1'/'true'/'on' stay level 1, so every existing boot line keeps its exact
    meaning; only the new literal '2' turns the stage walk on."""
    if _PROBE_LEVEL["n"] is None:
        _PROBE_LEVEL["n"] = _read_probe_level()
    return int(_PROBE_LEVEL["n"])


def marlin_c_sentinel_on() -> bool:
    """FLLIPER_MOE_MARLIN_C_SENTINEL>=1: pre-fill the Marlin MoE intermediate
    arena with :data:`C_SENTINEL_VALUE` and, on a non-finite GEMM output, name
    how many bad rows were never written at all (Task #49 probe, default off).
    """
    if _C_SENTINEL["on"] is None:
        _C_SENTINEL["on"] = _read_probe_level() >= 1
    return bool(_C_SENTINEL["on"])


def marlin_stage_probe_on() -> bool:
    """FLLIPER_MOE_MARLIN_C_SENTINEL=2: also walk A -> GEMM1 -> ACT -> GEMM2."""
    return marlin_probe_level() >= 2


_CAPTURE_LOGGED = {"done": False}


def _capture_active() -> bool:
    """Is this thread currently recording into a CUDA graph?

    Wrapped, and a failure to answer counts as YES. Under capture the only safe
    answer is 'do not measure': a probe that cannot tell must not gamble with
    the boot."""
    try:
        if not _is_cuda or not torch.cuda.is_available():
            return False
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return True


def marlin_stage_probe_active() -> bool:
    """The level-2 probe, gated on CUDA-graph capture. fn8c5 is why.

    Every number the stage walk produces needs a DEVICE-TO-HOST SYNC --
    `_n()` is `.item()`, `_first()` is `.tolist()`, `_weights_scales_finite()`
    is `.item()`. None of those may run while a CUDA graph is being recorded.
    fn8c5 (2026-09-20) proved it the expensive way: all three ranks died in
    `decode_cuda_graph_runner.capture_one_shape` ->
    `full_cuda_graph_backend.capture_one` -> `graphs.py capture_end` with
    `cudaErrorStreamCaptureInvalidated` ("operation failed due to a previous
    error during capture", first at log line 1427), the boot never reached
    /health, and the probe emitted ZERO ORIGIN lines -- a dead boot instead of
    a measurement.

    Level 1 never had this defect because `_c_probe_report` opens with exactly
    this check; the level-2 path simply did not inherit it.

    Losing the captured decode path costs nothing here: all three originating
    calls of fn8c2 are eager prefill (EXTEND / wave-slice, `topk=1` on TP0),
    and a captured decode replay is the same recorded kernel sequence every
    time -- there is nothing for a per-call probe to discover in it.

    Logged once per process so a boot can never mistake 'measured and clean'
    for 'never measured'."""
    if not marlin_stage_probe_on():
        return False
    if not _capture_active():
        return True
    if not _CAPTURE_LOGGED["done"]:
        _CAPTURE_LOGGED["done"] = True
        try:
            logger.error(
                "[nan-probe-in] UNMEASURED-UNDER-CAPTURE: the stage walk is a "
                "no-op while a CUDA graph is recording (every stage count needs "
                "a device-to-host sync, which invalidates the capture -- fn8c5). "
                "Absence of ORIGIN lines for captured decode is NOT evidence of "
                "a clean decode; the probe covers the eager prefill only."
            )
        except Exception:  # noqa: BLE001
            pass
    return False


# The #49 boots reset `_C_SENTINEL["on"]` to re-read the switch; keep the two
# memos independent so neither can shadow the other (see `_read_probe_level`).


def classify_nonfinite_origin(stage_bad_rows) -> str:
    """Name the FIRST stage of one call that carries a non-finite row.

    ``stage_bad_rows`` maps a stage name from :data:`STAGE_ORDER` to its bad-row
    count. A stage that was not measured is absent from the mapping and is
    reported as such rather than silently treated as clean -- an unmeasured
    stage is not a clean stage.

    Pure, so the verdict logic is proven without a GPU."""
    seen_any = False
    for stage in STAGE_ORDER:
        if stage not in stage_bad_rows:
            return f"UNMEASURED-AT-{stage}"
        seen_any = True
        if int(stage_bad_rows[stage]) > 0:
            return f"ENTERS-AT-{stage}"
    if not seen_any:
        return "UNMEASURED-AT-INPUT-A"
    return "CLEAN"


def classify_transport(n_bad_in: int, n_bad_out: int, n_bad_out_also_in: int) -> str:
    """Is this stage carrying somebody else's NaN, or making its own?

    ``n_bad_out_also_in`` counts output rows that were ALREADY bad on input.
    All of them -> TRANSPORT (the stage faithfully propagated what it was
    handed). None of them, with bad input present -> PRODUCED-ELSEWHERE is not
    claimable either, so the honest names are kept coarse and the numbers do
    the talking."""
    n_bad_in, n_bad_out = int(n_bad_in), int(n_bad_out)
    n_bad_out_also_in = int(n_bad_out_also_in)
    if n_bad_out_also_in > n_bad_out or n_bad_out_also_in > max(n_bad_in, 0):
        raise ValueError(
            f"classify_transport: overlap {n_bad_out_also_in} exceeds "
            f"bad_out={n_bad_out} / bad_in={n_bad_in}"
        )
    if n_bad_out == 0:
        return "CLEAN"
    if n_bad_in == 0:
        return "PRODUCED-HERE"
    if n_bad_out_also_in == n_bad_out:
        return "TRANSPORT"
    if n_bad_out_also_in == 0:
        return "PRODUCED-HERE-DESPITE-BAD-INPUT"
    return "MIXED"


def marlin_atomic_add_override():
    """FLLIPER_MOE_MARLIN_ATOMIC_ADD (srt/environ.py), read once per process:
    '1' = the atomic accumulate, '0' = the lock-based global reduce, None = not
    set."""
    if _ATOMIC_ADD["mode"] is None:
        switch = envs.FLLIPER_MOE_MARLIN_ATOMIC_ADD
        _ATOMIC_ADD["mode"] = bool(switch.get()) if switch.is_set() else "unset"
    mode = _ATOMIC_ADD["mode"]
    return None if mode == "unset" else bool(mode)


def resolve_atomic_add():
    """(value, source): the switch where it is set ('env'), else the lock-based
    global reduce on every card ('default').

    Until 27.12.2026 the hardware decided where nothing was set: atomic for
    fp16, and for bf16 from compute capability 9 on. The models that passed
    their runs had the switch at 0 or MXFP4 experts, so the default was a path
    nobody had accepted, and a start without the switch took it.

    Pure; the desk tests drive it without CUDA. ``source`` lets the one-shot log
    below never claim a branch the run did not take."""
    override = marlin_atomic_add_override()
    return (False, "default") if override is None else (override, "env")


def classify_c_probe(bad_rows: int, untouched_bad_rows: int) -> str:
    """Verdict of the C-buffer probe for ONE GEMM output.

    ``bad_rows``            -- output rows with a non-finite element.
    ``untouched_bad_rows``  -- of those, the rows whose whole cache3 row is
                               still the sentinel, i.e. no thread block ever
                               stored to them.

    Pure, so the verdict logic is proven without a GPU."""
    bad_rows = int(bad_rows)
    untouched_bad_rows = int(untouched_bad_rows)
    if bad_rows < 0 or untouched_bad_rows < 0 or untouched_bad_rows > bad_rows:
        raise ValueError(
            f"classify_c_probe: untouched_bad_rows={untouched_bad_rows} must lie "
            f"in [0, bad_rows={bad_rows}]"
        )
    if bad_rows == 0:
        return "CLEAN"
    if untouched_bad_rows == bad_rows:
        return "U-UNWRITTEN"
    if untouched_bad_rows == 0:
        return "W-WRITTEN-NONFINITE"
    return "MIXED"


def _log_atomic_add_choice(use_atomic_add: bool, source: str, device) -> None:
    """Once per process: which reduce branch this rank's Marlin MoE takes, and
    whether the default or the env decided it. Without this line a boot
    that shows no hit cannot tell 'the probe worked' from 'this rank never took
    the branch anyway' -- the same null-result trap the workspace log closes."""
    if _ATOMIC_LOGGED["done"]:
        return
    _ATOMIC_LOGGED["done"] = True
    try:
        cap = torch.cuda.get_device_capability(device) if _is_cuda else None
        logger.error(
            "[nan-probe-c] marlin MoE reduce branch: use_atomic_add=%s source=%s "
            "capability=%s sentinel=%s -- atomic accumulate needs C zeroed from "
            "inside the kernel and a lock hand-shake; the lock-based global "
            "reduce (use_atomic_add=0) does neither",
            bool(use_atomic_add), source, cap, marlin_c_sentinel_on(),
        )
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a GEMM
        logger.debug("[nan-probe-c] reduce-branch log skipped: %s", exc)


def _live_lanes_only(bad, topk_ids, is_ep: bool, M: int, topk: int):
    """#49 stage walk, W2-APPLY: per token, a bad (token, k) lane counts only when its expert id is live. In the
    EP form (an expert map, or a pool EM wave's filtered lanes) a -1 lane's GEMM1 / ACT rows are never written
    (the GEMMs skip their blocks) -- whatever they hold is not a defect and must not be reported as one."""
    lanes = bad.reshape(M, topk)
    if is_ep:
        lanes = lanes & (topk_ids.reshape(M, topk) >= 0)
    return lanes.any(dim=1)


def _bad_rows(t):
    """Row indices of a [rows, ...] tensor that carry a non-finite element.

    Returns ``None`` when the tensor is absent, so 'not measured' never reads
    as 'measured and clean'."""
    if t is None:
        return None
    flat = t.reshape(t.shape[0], -1)
    return ~torch.isfinite(flat).all(dim=1)


def _n(mask) -> int:
    return 0 if mask is None else int(mask.sum().item())


def _first(mask, k: int = 8):
    if mask is None:
        return None
    return torch.nonzero(mask).reshape(-1)[:k].tolist()


def _stage_probe_report(stages, weights_finite, M, topk, block_size_m) -> None:
    """Level 2: name the first stage of THIS call that carries a NaN.

    ``stages`` is an ordered mapping stage-name -> row mask (or None). Only
    emitted when something is actually bad, and only for the first
    :data:`_STAGE_LOG_BUDGET` findings of the process -- the residual poisoning
    repeats the same finding hundreds of times and the first few carry all of
    it."""
    # Defence in depth behind `marlin_stage_probe_active()`: this function is
    # where every device-to-host sync actually happens, so it refuses to touch
    # a mask at all while a graph is recording -- even if a future caller
    # forgets the gate. fn8c5 cost a boot to this.
    if _capture_active():
        return
    try:
        counts = {k: _n(v) for k, v in stages.items()}
        origin = classify_nonfinite_origin(counts)
        if origin == "CLEAN":
            return
        if _STAGE_LOGGED["n"] >= _STAGE_LOG_BUDGET:
            return
        _STAGE_LOGGED["n"] += 1

        # Either call INPUT can be the source, so the transport comparison is
        # against their union: a GEMM2 row whose router weight was already bad
        # is transported, not produced, even though A itself was clean.
        in_mask = stages.get("INPUT-A")
        rw_mask = stages.get("ROUTER-W")
        if in_mask is not None and rw_mask is not None:
            in_mask = in_mask | rw_mask
        elif in_mask is None:
            in_mask = rw_mask
        # Per-stage transport verdict against the CALL INPUT, which is the one
        # comparison that separates 'this kernel made it' from 'this kernel was
        # handed it'. Row identity holds: every stage here is indexed by the
        # same M token rows as hidden_states.
        transport = {}
        for name in ("GEMM1", "ACT", "GEMM2"):
            m = stages.get(name)
            if m is None or in_mask is None:
                transport[name] = "unmeasured"
                continue
            overlap = int((m & in_mask).sum().item())
            transport[name] = classify_transport(_n(in_mask), _n(m), overlap)

        logger.error(
            "[nan-probe-in] ORIGIN %s: M=%d topk=%d block_size_m=%d "
            "bad_A=%d bad_routerw=%d bad_gemm1=%d bad_act=%d bad_gemm2=%d "
            "transport=%s weights_scales_finite=%s "
            "first_bad_A=%s first_bad_routerw=%s first_bad_gemm1=%s "
            "first_bad_gemm2=%s "
            "-- ENTERS-AT-INPUT-A means this GEMM was HANDED the NaN; "
            "ENTERS-AT-ROUTER-W means topk_weights carries it and GEMM2 only "
            "multiplies it in (mul_topk_weights is GEMM2-only, so GEMM1 stays "
            "clean -- the fn8c6 pattern WITHOUT a kernel defect); "
            "ENTERS-AT-GEMM1/GEMM2 with transport=PRODUCED-HERE means the "
            "kernel made it",
            origin, int(M), int(topk), int(block_size_m),
            counts.get("INPUT-A", -1), counts.get("ROUTER-W", -1),
            counts.get("GEMM1", -1),
            counts.get("ACT", -1), counts.get("GEMM2", -1),
            transport, weights_finite,
            _first(stages.get("INPUT-A")), _first(stages.get("ROUTER-W")),
            _first(stages.get("GEMM1")), _first(stages.get("GEMM2")),
        )
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a GEMM
        logger.debug("[nan-probe-in] stage report skipped: %s", exc)


def _weights_scales_finite(*tensors) -> bool:
    """One scalar per call: are the quantization scales themselves finite?

    Cheap (a handful of reductions over the scale tensors, not the weights) and
    it closes the one remaining way an 'input was clean' verdict could still be
    wrong."""
    try:
        for t in tensors:
            if t is None or not t.is_floating_point():
                continue
            if not bool(torch.isfinite(t).all().item()):
                return False
        return True
    except Exception:  # noqa: BLE001
        return True


def _c_probe_report(out, cache3_rows, M, topk, block_size_m, use_atomic_add) -> None:
    """After the second GEMM: if the output carries non-finite rows, say how
    many of them were NEVER WRITTEN (still sentinel) and name the class.

    Only runs with the sentinel on, and only reads the device when the output
    is already bad -- one ``isfinite`` over [M, K] per apply is the probe's
    standing cost, the row scan is paid on a hit."""
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        finite_rows = torch.isfinite(out).reshape(out.shape[0], -1).all(dim=1)
        bad_mask = ~finite_rows
        n_bad = int(bad_mask.sum().item())
        if n_bad == 0:
            return
        untouched = (cache3_rows == C_SENTINEL_VALUE).all(dim=1).reshape(M, topk)
        untouched_any = untouched.any(dim=1)
        n_untouched_bad = int((bad_mask & untouched_any).sum().item())
        verdict = classify_c_probe(n_bad, n_untouched_bad)
        logger.error(
            "[nan-probe-c] VERDICT %s: M=%d topk=%d block_size_m=%d "
            "use_atomic_add=%s bad_rows=%d untouched_bad_rows=%d "
            "untouched_rows_total=%d first_bad=%s -- U means moe_sum_reduce read "
            "rows no thread block ever stored to (repair: zero the cache); W "
            "means the rows were written and the value is wrong (repair: "
            "FLLIPER_MOE_MARLIN_ATOMIC_ADD=0)",
            verdict, int(M), int(topk), int(block_size_m), bool(use_atomic_add),
            n_bad, n_untouched_bad, int(untouched.sum().item()),
            torch.nonzero(bad_mask).reshape(-1)[:8].tolist(),
        )
    except Exception as exc:  # noqa: BLE001 -- an instrument never kills a GEMM
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

        note_poison("fused_marlin_moe nan probe", exc)
        logger.debug("[nan-probe-c] report skipped: %s", exc)


if _is_cuda:
    # qwen-uebertrag-1223: a V100 member of a Form B world runs under its own environment (CUDA 12, no sgl_kernel). It computes no Marlin product, but it solves the same boot plan
    # and asks this module's sizing functions (marlin_cache_numels, marlin_act_epilogue) -- since c9765eb9c7 the import below ended both V100 ranks of the Qwen at their start
    try:
        from sgl_kernel import moe_sum_reduce

        from flliper.jit_kernel.activation import gelu_and_mul, silu_and_mul
        from flliper.jit_kernel.moe_wna16_marlin import moe_wna16_marlin_gemm
    except ModuleNotFoundError as exc:
        if exc.name not in ("sgl_kernel", "tvm_ffi"):
            raise

        def moe_sum_reduce(*_a, **_k):
            raise RuntimeError("fused_marlin_moe: sgl_kernel / tvm_ffi are not installed in this rank's environment (a V100 rank computes no Marlin experts)")

        gelu_and_mul = silu_and_mul = moe_wna16_marlin_gemm = moe_sum_reduce


def get_scalar_type(
    num_bits: int,
    has_zp: bool,
    scales: Optional[torch.Tensor] = None,
    global_scale: Optional[torch.Tensor] = None,
    is_fp8: bool = False,
):
    from sgl_kernel.scalar_type import scalar_types

    if is_fp8:
        # Weight-only FP8 (e4m3) fallback for GPUs without native FP8
        # compute — same scalar type the dense apply_fp8_marlin_linear uses.
        assert num_bits == 8 and not has_zp
        return scalar_types.float8_e4m3fn
    if (
        not has_zp
        and num_bits == 4
        and scales is not None
        and (scales.dtype == torch.float8_e8m0fnu or global_scale is not None)
    ):
        return scalar_types.float4_e2m1f
    if has_zp:
        assert num_bits == 4
        return scalar_types.uint4
    else:
        return scalar_types.uint4b8 if num_bits == 4 else scalar_types.uint8b128


def swiglu_limit_func(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:
    d = input.shape[1] // 2
    gate = input[:, :d]
    up = input[:, d:]

    if swiglu_limit > 0:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)

    output.copy_(F.silu(gate) * up)


def swiglu_gpt_oss_sigmoid_alpha_contiguous(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    gemm1_alpha: float,
    gemm1_limit: float,
) -> None:
    d = input.shape[1] // 2
    gate = input[:, :d].clamp(max=gemm1_limit)
    up = input[:, d:].clamp(min=-gemm1_limit, max=gemm1_limit)
    output.copy_(gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1))


#: v100 A1: the cards whose epilogue activation was checked against the separate kernel (one check a process and card)
_MARLIN_ACT_CHECKED: set = set()
MARLIN_ACT_CHECK_ROWS = 512


def _marlin_act_unchecked(x: torch.Tensor) -> bool:
    """The first EAGER call on this card (a capture cannot host-read: it is left to the next eager call)."""
    key = (x.device.type, x.device.index)
    if key in _MARLIN_ACT_CHECKED:
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
    except Exception:  # noqa: BLE001
        return False
    return True


def _marlin_act_reference(c2: torch.Tensor, topk_ids: torch.Tensor, clamp: float, num_slots: int):
    """v100 A1, the reference half of a card's check: ``c2`` holds the first GEMM's PRODUCT (the same call without the epilogue, act_kind 0,
    written into the second cache -- gemm1_n == N, so it has the first cache's shape). The first MARLIN_ACT_CHECK_ROWS SERVED lanes of the
    WHOLE call are gathered (a copy, never a view of the cache) and get the separate kernel. Returns ``(served, reference, lanes)``, or
    None when the call serves none of its lanes (the card waits for its next eager call). Small transients only."""
    from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_out

    # nemochonk-1222 (device 36df9d3a16). The first 320 lanes of the
    # 3080s' first call served none of their experts, the check compared nothing, and the card still counted as checked. Now the first
    # MARLIN_ACT_CHECK_ROWS SERVED lanes of the WHOLE call are compared, and a call that serves none leaves the card for its next eager call.
    ids = topk_ids.reshape(-1)[: int(c2.shape[0])]
    served = torch.nonzero((ids >= 0) & (ids < int(num_slots))).reshape(-1)[:MARLIN_ACT_CHECK_ROWS]   # the GEMMs store no other lane
    if int(served.numel()) == 0:
        logger.info("MARLIN-ACT CHECK card %s: this call serves none of its %d lanes -- the check waits for the card's next eager call",
                    c2.device, int(ids.numel()))
        return None
    ref = c2[served]                                                # advanced indexing: a fresh tensor of the picked lanes
    clamped_relu2_out(ref, ref, clamp)
    return served, ref, int(ids.numel())


def _marlin_act_check(fused: torch.Tensor, pick) -> None:
    """v100 A1, the comparison half: the served lanes of ``fused`` (the second cache after the epilogue's GEMM) must hold the reference
    activation of :func:`_marlin_act_reference` within the ONE tolerance contract (layers/formhp_tolerance.tol_pair at the activation's dtype).
    no bit identity -- a CUDA epilogue against a Triton kernel may round a value one bf16 step apart (FMA contraction,
    tanhf's implementation), and that is nothing wrong. A violation (a wrong activation, O(1) off, a non-finite value on one side) raises,
    so the rank stops at its first prefill, inside the warm-up. The OK line names how many values are bit-equal and how many bf16 steps the
    others are apart."""
    from flliper.srt.layers.formhp_tolerance import TOL_REL, tol_pair

    served, b, lanes = pick
    if b.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr():
        # nemochonk-1222: the reference inside the buffer it is compared with is a check of a buffer against itself (the A1 call site did
        # exactly that until the A1 check fix: "524288 of 524288 values bit-equal" on every card) -- never an OK line
        raise RuntimeError("MARLIN-ACT CHECK: the epilogue's output and the reference share one buffer -- the check would compare it with "
                           "itself (FLLIPER_ML5_MARLIN_ACT=0 is the way back)")
    n = int(served.numel())
    a = fused.reshape(-1, int(b.shape[-1]))[served]
    ok, why, worst = tol_pair(b, a)                                 # the reference: the separate kernel
    if not ok:
        raise RuntimeError(f"MARLIN-ACT CHECK: the clamped relu2 in the first Marlin GEMM's epilogue against the separate kernel: {why} "
                           f"({n} served lanes; the tolerance contract of layers/formhp_tolerance) -- FLLIPER_ML5_MARLIN_ACT=0 is the "
                           f"way back")
    fa, fb = a.float(), b.float()
    fin = torch.isfinite(fa) & torch.isfinite(fb)
    same = int(((fa == fb) | (torch.isnan(fa) & torch.isnan(fb))).sum())
    d = (fa - fb).abs()[fin]
    step = torch.exp2(torch.floor(torch.log2(torch.maximum(fa.abs(), fb.abs())[fin].clamp_min(1e-30))) - 7)
    steps = float((d / step).max()) if d.numel() else 0.0
    _MARLIN_ACT_CHECKED.add((fused.device.type, fused.device.index))
    logger.info("MARLIN-ACT CHECK OK card %s: the clamped relu2 in the first Marlin GEMM's epilogue against the separate kernel -- %d of %d "
                "values bit-equal, the rest up to %.1f bf16 steps (worst deviation %.2e of the allowed %.2e; %d served lanes of %d; "
                "FLLIPER_ML5_MARLIN_ACT=0 = the separate kernel)", fused.device, same, int(a.numel()), steps, float(worst),
                float(TOL_REL.get(a.dtype, 2.0 ** -12)), n, lanes)


def _first_gemm(run, cache1, cache2, act_in_gemm: bool, check) -> Optional[torch.Tensor]:
    """The first GEMM of :func:`fused_marlin_moe`. ``run(c, act)`` runs it into ``c`` (``act`` = the clamped relu2 in its epilogue) and
    returns ``c``. Without the epilogue the product goes into the first cache, which is returned. With it the GEMM writes the activation
    into the SECOND cache and there is no first cache (None: :func:`marlin_cache_numels` gives cache13 no room for one).

    ``check`` = ``(topk_ids, clamp, num_slots)`` at a card's first eager call (v100 A1): the REFERENCE first -- the same GEMM without the
    epilogue into the second cache, the separate kernel on its first served lanes (a small gather) -- then the epilogue's GEMM over it, then
    the served lanes compared (:func:`_marlin_act_check`). No first-cache buffer is needed for the check, and the reference is never the
    buffer it is compared with."""
    if not act_in_gemm:
        return run(cache1, False)
    pick = None
    if check is not None:
        run(cache2, False)
        pick = _marlin_act_reference(cache2, *check)
    run(cache2, True)
    if pick is not None:
        _marlin_act_check(cache2, pick)
    return None


def marlin_use_atomic_add(device, is_mxfp4: bool, *, log: bool = True) -> bool:
    """The reduce branch of the Marlin GEMMs, the same on every card (:func:`resolve_atomic_add`); MXFP4 never takes the atomic one, whatever
    the switch says. ONE source for the calls (here and formhp_moe_lean) and for whoever sizes their caches ahead (formhp_peer_scratch: the
    epilogue activation needs the lock-based branch)."""
    if is_mxfp4:
        return False
    use, src = resolve_atomic_add()
    if log:
        _log_atomic_add_choice(use, src, device)
    return use


def clamped_relu2_rounded(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """relu(clamp * tanh(x / clamp))^2 with the clamped value rounded to x's dtype before squaring."""
    return torch.square(F.relu((clamp * torch.tanh(x.float() / clamp)).to(x.dtype)))


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    w1_global_scale: Optional[torch.Tensor] = None,
    w2_global_scale: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    num_bits: int = 8,
    is_fp8: bool = False,
    is_k_full: bool = True,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    clamp_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    activation: str = "silu",
    is_gated: bool = True,
    compact_lanes: bool = False,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states (torch.Tensor): The input tensor to the MoE layer.
    - w1 (torch.Tensor): The first set of expert weights.
    - w2 (torch.Tensor): The second set of expert weights.
    - w1_scale (torch.Tensor): Scale to be used for w1.
    - w2_scale (torch.Tensor): Scale to be used for w2.
    - gating_output (torch.Tensor): The output of the gating operation
        (before softmax).
    - g_idx1 (Optional[torch.Tensor]): The first set of act_order indices.
    - g_idx2 (Optional[torch.Tensor]): The second set of act_order indices.
    - sort_indices1 (Optional[torch.Tensor]): The first act_order input
        permutation.
    - sort_indices2 (Optional[torch.Tensor]): The second act_order input
        permutation.
    - topk_weights (torch.Tensor): Top-k weights.
    - topk_ids (torch.Tensor): Indices of topk-k elements.
    - w1_zeros (Optional[torch.Tensor]): Optional zero points to be used for w1.
    - w2_zeros (Optional[torch.Tensor]): Optional zero points to be used for w2.
    - num_bits (int): The number of bits in expert weights quantization.
    - compact_lanes (bool): FORM-B COMPACT CALL. Replaces ``moe_align_block_size`` by
        ``formhp_compact_align.compact_align`` (same output format): lanes with id < 0 get NO block at all
        (neither a -1 block nor padding), so only the present experts' blocks exist. Rows of the unaligned
        lanes are never written by the GEMMs, hence the EP form's zeroing of the second GEMM's output
        applies (``is_ep`` is forced on). (A bool, not a callable: this function is a registered custom op.)

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """
    from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size

    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"
    assert hidden_states.shape[1] == w1.shape[1] * 16, "Hidden size mismatch w1"
    assert hidden_states.shape[1] == w2.shape[2] // (
        num_bits // 2
    ), "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    is_mxfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
    )
    is_nvfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_global_scale is not None
        and w2_global_scale is not None
    )
    if is_mxfp4_marlin:
        assert hidden_states.dtype == torch.bfloat16, (
            "MXFP4 Marlin with E8M0 scales is only instantiated for bfloat16 "
            f"activations, got {hidden_states.dtype}"
        )
    elif not is_nvfp4_marlin:
        assert (
            hidden_states.dtype == w1_scale.dtype
        ), f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w1_scale.dtype ({w1_scale.dtype})"
        assert (
            hidden_states.dtype == w2_scale.dtype
        ), f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w2_scale.dtype ({w2_scale.dtype})"
    assert num_bits in [4, 8]

    M, K = hidden_states.shape
    E = w1.shape[0]
    N = w2.shape[1] * 16
    topk = topk_ids.shape[1]
    gemm1_n = 2 * N if is_gated else N

    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break

    if global_num_experts == -1:
        global_num_experts = E
    # W2-APPLY: a pool EM wave's unserved lanes carry expert id -1 -- the upstream EP form (moe_align puts them
    # in blocks with expert id -1, the GEMMs skip those blocks); no expert map is needed for that
    from flliper.srt.layers.moe.filtered_lanes import ep_form

    is_ep = ep_form(expert_map)
    if compact_lanes:
        from flliper.srt.layers.moe.formhp_compact_align import compact_align

        sorted_token_ids, expert_ids, num_tokens_post_padded = compact_align(
            topk_ids, block_size_m, global_num_experts
        )
        is_ep = True  # lanes outside the compact set are never stored to: cache3 is zeroed below
    else:
        # formhp-p3-1107: the in-tree sgl align (~5 us per layer). The deterministic lane-order drop-in (formhp-detalign-1031, one Triton program, 15 us
        # at bs1, +70 us a layer at bs6) is REMOVED: determinism of the inference is not a goal, the order of an expert's lanes may change
        # from launch to launch.
        from flliper.srt.layers.moe.fused_moe_triton import moe_align_block_size

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, block_size_m, global_num_experts
        )

    _log_workspace_provenance(workspace)
    if marlin_private_workspace_on():
        # Task #49 probe: forget the shared lock buffer, take a private one.
        workspace = None

    if workspace is None:
        max_workspace_size = (max(2 * N, K) // 64) * (
            sorted_token_ids.size(0) // block_size_m
        )
        device = hidden_states.device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        max_workspace_size = min(max_workspace_size, sms * 4)
        workspace = torch.zeros(
            max_workspace_size, dtype=torch.int, device=device, requires_grad=False
        )

    scalar_type1 = get_scalar_type(
        num_bits, w1_zeros is not None, w1_scale, w1_global_scale, is_fp8
    )
    scalar_type2 = get_scalar_type(
        num_bits, w2_zeros is not None, w2_scale, w2_global_scale, is_fp8
    )

    use_atomic_add = marlin_use_atomic_add(hidden_states.device, is_mxfp4_marlin)

    # v100 A1: Mistral Large 5's clamped relu2 in the first GEMM's epilogue -- the GEMM writes the
    # activation straight into the second cache (no first-cache round trip, no separate kernel); bit for bit the kernel it replaces
    # (marlin_template.h marlin_act_clamped_relu2 = kernels/ops/activation/clamped_relu2.py op for op). FLLIPER_ML5_MARLIN_ACT=0 = that kernel.
    act_in_gemm = marlin_act_epilogue(activation, is_gated, clamp_limit, hidden_states.is_cuda, use_atomic_add, gemm1_n, N)

    # formhp-peeroom-1029: inside a peer's prefill window both caches come out of the peer's HELD scratch (booked at construction,
    # formhp_peer_scratch) -- formb190 TP2 died here asking the allocator for 100 MiB at the prefill spike; None = as before.
    # nemochonk-1222: with the epilogue activation the first
    # cache does not exist -- cache13 holds the second GEMM's output alone (marlin_cache_numels; Mistral at 2048 rows 160 -> 30 MiB)
    from flliper.srt.layers.moe.formhp_peer_scratch import take_caches as _take_caches

    numel13, numel2 = marlin_cache_numels(M, topk_ids.shape[1], K, N, gemm1_n, act_in_gemm)
    _held = _take_caches(numel13, numel2, hidden_states.dtype, hidden_states.device)
    if _held is not None:
        intermediate_cache13, intermediate_cache2 = _held[0], _held[1].view(M * topk_ids.shape[1], N)
    else:
        intermediate_cache2 = torch.empty(
            (M * topk_ids.shape[1], N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        intermediate_cache13 = torch.empty(
            (numel13,),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
    # Task #49 level 2: the call's INPUT, measured BEFORE the first GEMM runs.
    # This is the single number the fn8ar/fn8c2 verdict could not produce.
    _stage_masks = {}
    # Decided ONCE per call: a half-measured call would report
    # UNMEASURED-AT-<stage> for a stage that was simply skipped later, which is
    # noise dressed as a finding. Under capture this is False for every site.
    _stage_on = marlin_stage_probe_active()
    if _stage_on:
        try:
            _stage_masks["INPUT-A"] = _bad_rows(hidden_states)
            # The ONE tensor GEMM2 consumes and GEMM1 does not. Folded to the M
            # token rows so it lines up with every other stage of this report.
            _stage_masks["ROUTER-W"] = _bad_rows(topk_weights.reshape(M, -1))
        except Exception as exc:  # noqa: BLE001
            logger.debug("[nan-probe-in] input scan skipped: %s", exc)

    if marlin_c_sentinel_on():
        # Task #49 probe: the arena is normally handed out uninitialised, so a
        # row no thread block stores to is read back as allocator garbage and
        # is indistinguishable from a row that WAS written wrong. A finite
        # sentinel makes the two separable (see _c_probe_report).
        intermediate_cache13.fill_(C_SENTINEL_VALUE)
    # nemochonk-1223 (ml5_experts_way): a wide pass of Mistral Large 5's experts on the 5090 -- both products and the activation on the kernel the boot found faster for its width,
    # over the same lanes, weights and caches (the second cache is its scratch)
    if act_in_gemm and is_mxfp4_marlin and block_size_m == 64 and w1_bias is None and w2_bias is None:
        from flliper.srt.layers.moe import ml5_experts_way as _way

        if _way.takes(M, w1, w1_scale, w2, w2_scale, K, N, float(clamp_limit), intermediate_cache2.numel() * 2):
            cache3 = intermediate_cache13[: M * topk * K]
            if is_ep:
                cache3.zero_()
            _way.run(hidden_states, w1, w1_scale, w2, w2_scale, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, cache3, intermediate_cache2, N, topk, float(clamp_limit))
            return torch.sum(cache3.view(-1, topk, K), dim=1, out=hidden_states if inplace else torch.empty_like(hidden_states))
    # the first cache only without the epilogue (with it cache13 has no room for one: the first GEMM writes into the second cache)
    intermediate_cache1 = None if act_in_gemm else intermediate_cache13[: M * topk_ids.shape[1] * gemm1_n].view(-1, gemm1_n)
    intermediate_cache3 = intermediate_cache13[: M * topk_ids.shape[1] * K]
    intermediate_cache3 = intermediate_cache3.view(-1, K)

    def _gemm1(c, act):
        return moe_wna16_marlin_gemm(
            hidden_states,
            c,
            w1,
            w1_bias,
            w1_scale,
            w1_global_scale,
            w1_zeros,
            g_idx1,
            sort_indices1,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=topk,
            mul_topk_weights=False,
            is_ep=is_ep,
            b_q_type=scalar_type1,
            size_m=M,
            size_n=gemm1_n,
            size_k=K,
            is_k_full=is_k_full,
            use_atomic_add=use_atomic_add,
            use_fp32_reduce=True,
            is_zp_float=False,
            **(dict(act_kind=1, act_clamp=float(clamp_limit)) if act else {}),   # the call unchanged without the epilogue
        )

    intermediate_cache1 = _first_gemm(
        _gemm1, intermediate_cache1, intermediate_cache2, act_in_gemm,
        (topk_ids, float(clamp_limit), global_num_experts) if act_in_gemm and _marlin_act_unchecked(hidden_states) else None)

    if _stage_on:
        try:
            # GEMM1 writes [M*topk, gemm1_n]; fold back to the M token rows so
            # every stage of this report is indexed the same way.
            _g1 = _bad_rows((intermediate_cache2 if act_in_gemm else intermediate_cache1).view(-1, gemm1_n))
            _stage_masks["GEMM1"] = _live_lanes_only(_g1, topk_ids, is_ep, M, topk)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[nan-probe-in] gemm1 scan skipped: %s", exc)

    if activation == "silu" and is_gated and gemm1_alpha is not None:
        if clamp_limit is None:
            raise ValueError("GPT-OSS Marlin activation requires clamp_limit.")
        swiglu_gpt_oss_sigmoid_alpha_contiguous(
            intermediate_cache2,
            intermediate_cache1.view(-1, gemm1_n),
            gemm1_alpha,
            clamp_limit,
        )
    elif activation == "silu" and is_gated and clamp_limit is not None:
        swiglu_limit_func(
            intermediate_cache2,
            intermediate_cache1.view(-1, gemm1_n),
            clamp_limit,
        )
    elif activation == "silu" and is_gated:
        silu_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    elif activation == "gelu" and is_gated:
        # Gated GeLU (Gemma-family MoE). Mirrors the triton fused-moe
        # runner's `gelu_and_mul` branch so both backends stay numerically
        # aligned for the same checkpoint.
        assert gemm1_alpha is None, "gemm1_alpha is not supported for gelu"
        assert clamp_limit is None, "clamp_limit is not supported for gelu"
        gelu_and_mul(intermediate_cache1.view(-1, gemm1_n), intermediate_cache2)
    elif activation == "silu" and not is_gated:
        intermediate_cache2 = F.silu(intermediate_cache1.view(-1, N))
    elif activation == "clamped_relu2" and not is_gated:
        # nemochonk-1219: Mistral Large 5's routed experts -- relu(c * tanh(x / c))^2, the clamp in float32 and ROUNDED to
        # the activation dtype before the square (reference moe.clamped_relu2).
        if clamp_limit is None:
            raise ValueError("clamped_relu2 needs clamp_limit (the tanh clamp scale).")
        if act_in_gemm:
            pass                                                   # v100 A1: the first GEMM wrote the activation into the second cache
        elif intermediate_cache1.is_cuda:
            # ONE kernel into the caller's (booked) second cache: the torch chain below allocates four temporaries of the cache's
            # size (a 3080 peer's prefill sub-chunk: 320 MiB of float32 each, unbooked -> OOM 19.12.2026)
            from flliper.kernels.ops.activation.clamped_relu2 import clamped_relu2_out

            clamped_relu2_out(intermediate_cache1.view(-1, N), intermediate_cache2, clamp_limit)
        else:
            intermediate_cache2 = clamped_relu2_rounded(intermediate_cache1.view(-1, N), clamp_limit)
    elif activation == "relu2" and not is_gated:
        intermediate_cache2 = torch.square(F.relu(intermediate_cache1.view(-1, N)))
    else:
        raise ValueError(f"Unsupported activation: {activation=}, with {is_gated=}")

    if _stage_on:
        try:
            _act = _bad_rows(intermediate_cache2.view(-1, intermediate_cache2.shape[-1]))
            _stage_masks["ACT"] = _live_lanes_only(_act, topk_ids, is_ep, M, topk)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[nan-probe-in] act scan skipped: %s", exc)

    if is_ep:
        intermediate_cache3.zero_()

    intermediate_cache3 = moe_wna16_marlin_gemm(
        intermediate_cache2,
        intermediate_cache3,
        w2,
        w2_bias,
        w2_scale,
        w2_global_scale,
        w2_zeros,
        g_idx2,
        sort_indices2,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=True,
        is_ep=is_ep,
        b_q_type=scalar_type2,
        size_m=M * topk,
        size_n=K,
        size_k=N,
        is_k_full=is_k_full,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=True,
        is_zp_float=False,
    ).view(-1, topk, K)

    output = hidden_states if inplace else torch.empty_like(hidden_states)

    if is_mxfp4_marlin:
        return torch.sum(intermediate_cache3, dim=1, out=output)
    else:
        if routed_scaling_factor is None:
            routed_scaling_factor = 1.0

        moe_sum_reduce(
            intermediate_cache3,
            output,
            routed_scaling_factor,
        )
        if _stage_on:
            try:
                _g2 = _bad_rows(intermediate_cache3.reshape(-1, K))
                _stage_masks["GEMM2"] = _live_lanes_only(_g2, topk_ids, is_ep, M, topk)
            except Exception as exc:  # noqa: BLE001
                logger.debug("[nan-probe-in] gemm2 scan skipped: %s", exc)
            _stage_probe_report(
                _stage_masks,
                _weights_scales_finite(w1_scale, w2_scale, w1_global_scale, w2_global_scale),
                M,
                topk,
                block_size_m,
            )
        if marlin_c_sentinel_on():
            _c_probe_report(
                output,
                intermediate_cache3.reshape(-1, K),
                M,
                topk,
                block_size_m,
                use_atomic_add,
            )
        return output


# formhp-pfmarlin-1028: the op keeps its name (torch.ops.flliper.fused_marlin_moe) for torch.compile users; the Python body is
# also reachable directly -- Form B's eager / graph-captured tier calls skip the dispatcher round trip (~40 us a call, GIL held)
fused_marlin_moe_impl = fused_marlin_moe
fused_marlin_moe = register_custom_op(out_shape="hidden_states")(fused_marlin_moe_impl)
