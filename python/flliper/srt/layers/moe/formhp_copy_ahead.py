# SPDX-License-Identifier: Apache-2.0
"""Form B prefill, ROUTED rounds: the estimate of layer L+1's experts by the router of L+1 on the MoE input of L, and its measured hit
rate (P3 step 1, ``FORMHP-COPYAHEAD-EST``, one line per window). An INSTRUMENT: nothing is copied, no result and no copy order changes.

TERMS. Which experts layer L+1 uses is known only after ITS router ran. What this module computes before that is an ESTIMATE: the
router of L+1 applied to the MoE input of L (the residual stream changes slowly from layer to layer). Every layer computes with its real
top-k, always. Whether an early host->device copy on this estimate (Basalt's ``copy_ahead``, P3 step 2) pays for its PCIe bytes -- the
uplink is the bottleneck, a copy that misses costs link time exactly there -- is what this line measures first.

Finding that asks the question (boot 230au, ``boot_weg2_dkrnfnvfp4bbar1sw311030514_bae6650708_1103_051439.D.log``, FORMHP-PREFILLCLOCK
rank=0 round=961, 182 tokens at 406k): ``cold_h2d_ms=104.8 cold_experts=581 cold_mib=1532``, 95.3 ms of it exposed. A routed round copies
nothing early: the stream-all ring prefetch (``GpuStreamColdWave._prefetch_ahead``) and the 3080s' ``PeerColdExecutor.prefetch_next`` run
only in stream-all rounds (their rows are a pure function of (layer, T) there; a routed window's rows exist only after its router).

THE ESTIMATOR IS NOT NEW, ITS SCORES DO NOT EXIST IN A FORM B PREFILL WINDOW. It is the one the repo uses for the 27B offload pool
(``Qwen2MoeSparseMoeBlock._pool_em_prefetch_next_block``, EM-PREFETCH, Mixtral-Offloading: "the next block's router on THIS block's MoE
input, plain top-k of the logits", refused for grouped top-k / a correction bias), for the CPU tier's L3 warm-up (``formhp_nvfp4_avx2.cpp``
CpuWarm: int8 router of l+1 on l's FFN input, Basalt's CpuWarm) and in Basalt's ``copy_ahead`` (``Basalt`` @ b9f9b125, MIT,
``src/prefill/prefill.cpp`` 2063-2073). In a Form B prefill window neither existing one runs: ``formhp_host_mlp`` replaces the block forward
that calls EM-PREFETCH (devindex call_path formhp_host_mlp -> _pool_em_prefetch_next_block: no path; its pool target is never set under
Form B), and the CPU door receives an EMPTY request for a prefill window (``FormhpHostRuntime._window`` ``submit_empty``; ``warm_launch``
returns at ``n_rows <= 0``), so CpuWarm scores nothing there. :func:`estimate_ids` is therefore the same estimator, run here: one
[T x H] @ [H x E] router GEMM + one top-k per routed window on the compute stream (the price of this instrument).

WHAT ONE WINDOW DOES. Window L stores the estimate of L+1 (ids on the card; per-expert counts copied to pinned host memory without a sync);
window L+1 compares it with its REAL top-k ``ids`` on the card (per-token matches, the real per-expert counts) and copies the result to
pinned host memory without a sync; after window L+1's collect (its own host sync has passed the copy) one line:

``FORMHP-COPYAHEAD-EST round layer T k tok_hit union_recall union_prec real_experts est_experts cold_streamed sel=n/ahead_n sel_hit sel_prec
wasted_mib saved_h2d_ms_est wasted_h2d_ms_est cand cand_hit cand_wasted_mib thr uplink_gbps hit_ewma``

* ``tok_hit``: share of the real top-k ids of the window's tokens that the estimate named (per token, averaged);
* ``union_recall`` / ``union_prec``: the pass's real expert set vs the estimated one;
* ``cold_streamed``: real experts of L+1 the host would stream -- a CPU row of the layer (``host_cpu_rows``), not a CPU candidate of the
  split (rows >= ``PrefillCpuSplit.r_star``, Basalt's ``rows > MAXT`` when R* is not finite);
* ``sel``: what Basalt's ``copy_ahead`` would copy -- the cold estimated experts with the most estimated rows, at most
  ``ahead_n = min(64, T / 32, wave / 2)`` (Basalt ``ahead_slots(T)``, prefill.cpp 70-72, capped at half our wave); ``sel_hit`` of them
  really streamed, ``wasted_mib`` = the rest's bytes, ``saved_h2d_ms_est`` / ``wasted_h2d_ms_est`` = those bytes at ``FLLIPER_FORMHP_UPLINK_GBPS``
  (DERIVED: whether the saving is realised depends on the copy chain);
* ``cand``: the same without the slot cap (what a deeper ahead ring would copy);
* ``hit_ewma``: EWMA of ``sel_prec`` over the windows with a selection (the quantity a later copy would be gated by).

The round's sums ride in the PREFILLCLOCK line (``copy_ahead=win:..,evals:..``). FEATURE-EFFECT ``copy-ahead-estimate``: metric = the
selection hit rate per routed round, target ``FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT`` (0.6: on a saturated uplink a wrong copy costs what a hit
saves, break-even 0.5, plus margin), physics 1.0. Switch ``FLLIPER_FORMHP_COPY_AHEAD_EST`` (default ON, rule 14.10.).
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-COPYAHEAD"
EST_MARK = "FORMHP-COPYAHEAD-EST"
#: Basalt ``kAheadSlots`` (prefill.cpp 71)
K_AHEAD_SLOTS = 64
#: Basalt ``ahead_slots(T) = min(kAheadSlots, T / 32)`` (prefill.cpp 72)
AHEAD_ROWS_PER_SLOT = 32
#: Basalt ``basalt::kernels::cpu::MAXT`` (include/basalt/kernels/cpu/expert.hpp 111): the CPU share's rows per expert
MAXT = 8
#: gate reasons that are no refusal (the window is outside the scope): counted, never logged
SILENT = ("door_window", "stream_all", "last_layer", "split_window", "learned_off")
EWMA = 0.1
#: Paket 2c (review B2): the instrument runs in the scheduler's main thread; it measures a SAMPLE of the layer pairs: every
#: ``stride``-th layer estimates its successor; the instrument times itself and widens the stride when a round's own HOST DISPATCH
#: cost exceeds ``budget_us`` (FLLIPER_FORMHP_COPY_AHEAD_BUDGET_US). The event waits are timed separately (``sync_us``, P-f2 F3):
#: they are GPU-bound waiting the window pays for anyway, not the thread cost the budget guards.
#: P-f2 v2 (review 05.11., findings a+F2+F3): the old 13/1000 us self-collapsed (230bu: "stride 13 -> 26",
#: "stride 26 -> 47", last round 3975/2068 us WITH the sync waits inside py_us) and left ONE pair of 48 -- the pool
#: stayed empty. The layer pattern is 3 x GDN + 1 x attention (period 4): the stride must stay ODD (coprime to 4) or the sampled
#: targets land on one layer type only (6 -> types {1,3}, 12 -> {1}, the worst target 1 class). New: start 7 (7 pairs, targets
#: 1/8/15/22/29/36/43 = all four types), widening 7 -> 13 (13 keeps targets 1/14/27/40 = all four types, the old working set),
#: cap 13 -- never fewer than the four type-complete pairs the boot ran before. Budget from the 230bu per-pair table (0.77 ms
#: dispatch without a fill, 1.27 ms with): 7 pairs x ~0.8 ms dispatch ~= 5.6 ms -> 6000 us, dispatch only, sync excluded.
DEFAULT_STRIDE = 7
DEFAULT_BUDGET_US = 6000.0
MAX_STRIDE = 13
#: per-window lines: the first WINDOW_LINES_FIRST evaluated windows of a boot, then every WINDOW_LINES_EVERY-th (the round's figures ride the PREFILLCLOCK line)
WINDOW_LINES_FIRST = 8
WINDOW_LINES_EVERY = 512
DEFAULT_MIN_HIT = 0.6
EST_EFFECT = "copy-ahead-estimate"
ENV_EFFECT = "FLLIPER_FORMHP_COPYAHEAD_EFFECT"
LOG_EVERY = 256
#: formhp-copyahead2-1104 (step 2): FEATURE-EFFECT pf-copyahead -- the narrow pass's wall against the goal and its measured copy
#: rate against the uplink physics. Soll 550 ms (package F), Physik = the round's cold bytes over 25 GB/s (one Gen4 x16 uplink,
#: pcie-topologie-ein-switch-ein-uplink-1031) + the dense half -- never against the previous boot.
FIXED_EFFECT = "pf-copyahead"
FIXED_TARGET_MS = 550.0
FIXED_BAND_ROWS = 512
UPLINK_PHYS_GBPS = 25.0


def _env_bool(name: str, default: bool = True) -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- no registry (unit context): the raw variable
        return str(os.environ.get(name, "1" if default else "0")).strip().lower() not in ("0", "false", "off", "no")


def est_enabled() -> bool:
    """``FLLIPER_FORMHP_COPY_AHEAD_EST`` (default ON): the estimate and its per-window measurement."""
    return _env_bool("FLLIPER_FORMHP_COPY_AHEAD_EST")


def copy_enabled() -> bool:
    """``FLLIPER_FORMHP_COPY_AHEAD`` (default ON, formhp-copyahead2-1104 = P3 step 2): the selection measured by step 1 also
    FEEDS the copy stream (heavy cold experts of layer + 1 into the pool of ``GpuStreamColdWave``, gated per window by the
    measured hit rate against the round's break-even). 0 = step 1 only: measure, never copy."""
    return _env_bool("FLLIPER_FORMHP_COPY_AHEAD")


def min_hit() -> float:
    """``FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT`` (default 0.6): the FEATURE-EFFECT target of the selection hit rate."""
    try:
        from flliper.srt.environ import envs

        return float(envs.FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT.get())
    except Exception:  # noqa: BLE001
        try:
            return float(os.environ.get("FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT", DEFAULT_MIN_HIT))
        except ValueError:
            return DEFAULT_MIN_HIT


def _env_num(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001
        try:
            return float(os.environ.get(name, default))
        except ValueError:
            return float(default)


#: Paket 2c (review Ist-Karte 233-236): the gain threshold of a copy is no fixed 0.6 -- it follows the round's link use. A copy of a selected expert moves its
#: bytes over the uplink; a HIT saves that expert's exposed copy time (gain g), a MISS costs link time only where the link is busy otherwise (u = the share
#: of the round the host's copy stream moves bytes, ``cold_h2d_ms / wall``): break-even h* = u / (1 + u) (g = 1 per hit, u per miss) -- 0.5 on a saturated
#: link (the old reasoning), 0.29 at u = 0.4 (routed rounds have an unsaturated uplink) -- plus ``BREAK_EVEN_MARGIN``.
BREAK_EVEN_MARGIN = 0.1
BREAK_EVEN_MAX = 0.95


def break_even_hit(link_busy: Optional[float]) -> Tuple[float, str]:
    """(the selection hit rate a copy needs this round, derivation): ``u / (1 + u) + BREAK_EVEN_MARGIN`` from the link use ``u`` (0..1); an unmeasured
    link (None / negative) falls back to the fixed ``FLLIPER_FORMHP_COPY_AHEAD_MIN_HIT`` and says so."""
    if link_busy is None or not (float(link_busy) >= 0.0):
        return min_hit(), "fixed_min_hit(link use not measured)"
    u = min(1.0, float(link_busy))
    return min(BREAK_EVEN_MAX, u / (1.0 + u) + BREAK_EVEN_MARGIN), f"u/(1+u)+{BREAK_EVEN_MARGIN:g} at link_busy={u:.2f}"


def rows_per_slot() -> int:
    """§73 ``FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT`` (default 32 = Basalt ``ahead_slots``' T / 32, unchanged): rows of the chunk per copy-ahead slot. The
    small agent passes (230eb: T p50 212 -> 6 experts per window, ``prefetch_capped`` 507-837, h2d_exposed 161 ms of 662) are the case where fewer rows per slot
    lets a window's estimate-selected copy cover more of its cold experts (at most wave / 2 = 16 on a 32-expert wave). The break-even gate (hit rate vs the
    uplink's use) still decides per window whether the copy is issued; the line FORMHP-COPYAHEAD-EST names sel=n/ahead_n and the wasted bytes."""
    try:
        from flliper.srt.environ import envs

        return max(1, int(envs.FLLIPER_FORMHP_COPY_AHEAD_ROWS_PER_SLOT.get()))
    except Exception:  # noqa: BLE001 -- no registry (unit context): Basalt's constant
        return AHEAD_ROWS_PER_SLOT


def ahead_slots(T: int) -> int:
    """Basalt ``ahead_slots(T)``: slots per layer parity for a ``T``-row chunk."""
    return int(min(K_AHEAD_SLOTS, max(0, int(T)) // rows_per_slot()))


def ahead_n(T: int, wave: int) -> int:
    """The selection size measured here: Basalt's ``ahead_slots(T)``, at most half a wave (both parities = one wave of our routed ring)."""
    return int(max(0, min(ahead_slots(T), int(wave) // 2)))


#: nemochonk-1219 (q3): the name under which a model CLASS hands the estimator its routed blocks. ONE attribute, read by the gate
#: (:meth:`CopyAheadEstimate.install_layers`: the layers the windows' ``gate`` looks its router up in) AND by the boot plan
#: (:func:`class_gate`, before the model is built), so the plan's 'copy-ahead slots' post and the gate cannot disagree:
#:   * the class does not define it  -- the decoder layers are walked on the built model (``model.layers[i].mlp`` with ``.experts``
#:     and ``.gate``: the Qwen layer models; the plan books the slots as it always did);
#:   * a method ``(layer_ids) -> {MoE ordinal: block}`` -- the model's adapter: each ``block.mlp`` is what :func:`estimate_ids` reads
#:     (``.gate(h)`` -> logits, ``.topk.topk_config``); the gate opens, the plan books the slots;
#:   * ``None``                      -- the class has no router the estimator can use: every window's gate says ``no_router``,
#:     no slot pair is ever allocated, and the plan books none.
LAYERS_ATTR = "formhp_copy_ahead_layers"


def class_gate(model_cls: Any) -> Tuple[bool, str]:
    """The gate's ``no_router`` question for a model CLASS -- ``(open, why)`` without an instance (the boot plan sizes the arenas the
    model is built with, so it cannot ask the built model). See :data:`LAYERS_ATTR`; a class that cannot be read counts as open
    (the slots stay booked, as before)."""
    if model_cls is None or not hasattr(model_cls, LAYERS_ATTR):
        return True, "decoder layers (model.layers[i].mlp.gate), read off the built model"
    return (True, "model adapter") if callable(getattr(model_cls, LAYERS_ATTR)) else (False, "no_router")


class EstimateRefused(ValueError):
    """The next block routes in a way the plain top-k of its logits does not reproduce (the refusal of EM-PREFETCH)."""


def estimate_ids(mlp: Any, h: torch.Tensor) -> torch.Tensor:
    """The estimate of block ``mlp``'s experts on rows ``h``: int64 ``[T, k]`` -- the same estimator as
    ``Qwen2MoeSparseMoeBlock._pool_em_prefetch_next_block`` (``pred_logits, _ = nxt.gate(h); torch.topk(pred_logits, k)``, k = top_k minus
    the fused shared experts; refused for grouped top-k / a correction bias). Never calls ``mlp.topk`` (no routed-experts capture, no EPLB
    statistics of a routing that does not happen)."""
    cfg = getattr(getattr(mlp, "topk", None), "topk_config", None)
    if cfg is None:
        raise EstimateRefused("the block has no topk_config")
    if bool(getattr(cfg, "use_grouped_topk", False)) or getattr(cfg, "correction_bias", None) is not None:
        raise EstimateRefused("grouped top-k / a correction bias: the plain top-k of the logits does not reproduce it")
    k = int(cfg.top_k) - int(getattr(cfg, "num_fused_shared_experts", 0) or 0)
    if k <= 0:
        raise EstimateRefused(f"top_k {cfg.top_k} leaves no routed expert")
    out = mlp.gate(h)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    return torch.topk(logits, min(k, int(logits.shape[-1])), dim=-1).indices.to(torch.int64)


#: pinned host buffers + events, reused (Paket 2c, review B2: a fresh ``torch.empty(pin_memory=True)`` per copy costs ~50-100 us of host time on a card).
#: Per (shape, dtype) a ring of this many slots: a slot is read in the window after it was written, so a few suffice.
_POOL_SLOTS = 4


def _gated(what: str):
    """Review (capture invalidation 230ba): every CUDA-touching step of the instrument runs under ``formhp_capture_gate.foreign_cuda_gate`` -- a
    pooled ``cudaHostAlloc`` / caching-allocator ``cudaMalloc`` / event wait is capture-UNSAFE when ANOTHER thread records a decode graph (the prefill
    windows of rank 0 can run on a wavefront child thread). Outside a capture it is one uncontended lock (~1 us); inside one it waits (bounded, named in
    the CAPTURE-GATE line); on the capturing thread itself it passes through. Without the gate module: no-op."""
    try:
        from flliper.srt import formhp_capture_gate as _g

        return _g.foreign_cuda_gate(what)
    except Exception:  # noqa: BLE001 -- no gate module (bare unit context)
        import contextlib

        return contextlib.nullcontext()
_POOL: Dict[Tuple[Any, ...], List[Any]] = {}


def _to_host(t: torch.Tensor) -> Tuple[torch.Tensor, Any]:
    """``t`` into host memory without a sync on a card (a pooled pinned buffer + non_blocking + its event), a plain copy elsewhere."""
    if t.device.type == "cuda":
        ent = _POOL.setdefault((tuple(t.shape), t.dtype, t.device.index), [[], 0])
        slots, nxt = ent
        if len(slots) < _POOL_SLOTS:
            from flliper.srt.formhp_pin_fallback import alloc_pinned_or_pageable

            slots.append((alloc_pinned_or_pageable(torch.empty, (t.shape,), {"dtype": t.dtype}, "copy_ahead.pool"), torch.cuda.Event()))
            slot = slots[-1]
        else:
            slot = slots[nxt % _POOL_SLOTS]
            ent[1] = nxt + 1
        host, ev = slot
        host.copy_(t, non_blocking=True)
        ev.record()
        return host, ev
    return t.clone(), None


_ONES: Dict[Tuple[Any, ...], torch.Tensor] = {}


def _ones_like_len(flat: torch.Tensor) -> torch.Tensor:
    key = (int(flat.numel()), flat.device.type, flat.device.index)
    o = _ONES.get(key)
    if o is None:
        if len(_ONES) > 16:
            _ONES.clear()
        o = _ONES[key] = torch.ones(int(flat.numel()), dtype=flat.dtype, device=flat.device)
    return o


def learn_enabled() -> bool:
    """§76 ``FLLIPER_FORMHP_COPY_AHEAD_LEARN`` (default ON): the breadth of the copy-ahead is learned (:class:`AheadLearner`); 0 = the fixed §73 rule."""
    return _env_bool("FLLIPER_FORMHP_COPY_AHEAD_LEARN")


#: strides the learner moves between: odd, so the sampled layers cover all four types of the 3 x GDN + 1 x attention period (see DEFAULT_STRIDE)
STRIDES = (1, 3, 5, 7, 11, 13)
#: a slab of the selection: a quarter of it (at least 2 experts) -- the unit whose marginal hit rate decides widening / shrinking
SLAB_FRAC = 0.25
#: nemochonk-1219 (e26): the slab samples (experts of the next / last slab looked up) a decision on that slab needs -- GATHERED over rounds. The
#: widening asked for 4 within ONE round while a slab of a 2-expert selection is 2 and a decode round samples one window (stride 13): the
#: ladder boot ncl11 showed only "next=2/2" or "0/0", never a widening -- while the shrink acted on a single sample (the two rules locked the
#: breadth at its floor)
SLAB_EVIDENCE = 4
#: the learned rows-per-slot moves by this factor per round (widen = n x 1.25, shrink = n / 1.25), inside [RPS_MIN, 4 x seed]
RPS_STEP = 0.8
RPS_MIN = 2.0
#: hysteresis of the coverage rule: a pair must be worth its dispatch (value >= cost) to widen the coverage, below half of it to narrow
COVER_HYST = 0.5
#: share of the free room above the corridor line the pool may hold (two layers' entries live at once); the pool is soft (an OOM falls back inline)
ROOM_SHARE = 0.5


#: §94 USE GATE (the 1 % of 230ej: ca_pool_hit_rate 0.01, pool_rows 7349 / used 105 a minute at ahead_n 32 with ~5 cold rows a window; 200055 0.00-0.02 at ahead_n 2-11): the learner
#: judged the copies by the ESTIMATE's precision (sel_prec 0.44) -- what the cold stream really TOOK from the pool (rows used / rows copied) was never fed back. The copy pays when
#: used / copied >= the round's break-even (u / (1 + u) + margin: a copied row costs its link time whether it is used or not, a used one saves it once). A realized use below
#: USE_GATE_FRAC x break-even over USE_GATE_MIN_ROWS copied rows closes the copy (and with it the estimate: no router GEMM, no event sync, no host python) for USE_CLOSE_START rounds,
#: doubling up to USE_CLOSE_MAX after every probe that did not pay; a probe (USE_PROBE_N experts a window) that pays opens it again. FLLIPER_FORMHP_COPY_AHEAD_USE_GATE=0 = no gate.
USE_GATE_MIN_ROWS = 24
USE_GATE_FRAC = 0.5
USE_CLOSE_START = 4
USE_CLOSE_MAX = 64
USE_PROBE_N = 4
#: experts per window never exceed this many times the cold rows the host really STREAMS per window (EWMA of the evaluated windows' ``heavy_real``)
STREAMED_CAP_MARGIN = 1.25
STREAMED_EWMA = 0.3


def use_gate_enabled() -> bool:
    return _env_bool("FLLIPER_FORMHP_COPY_AHEAD_USE_GATE")


class UseGate:
    """Realized-use gate of the copy-ahead (see the constants above). Pure arithmetic; the rounds feed it, ``CopyAheadEstimate.gate`` asks it."""

    def __init__(self) -> None:
        self.closed_left = 0
        self.close_len = USE_CLOSE_START
        self.state = "open"            # open | closed | probe
        self.pc = 0
        self.pu = 0
        self.use_ewma: Optional[float] = None
        self.closes = 0
        self.opens = 0
        self.closed_rounds = 0

    def is_closed(self) -> bool:
        return self.closed_left > 0

    def probing(self) -> bool:
        return self.state == "probe"

    def tick(self) -> None:
        """One more round of the copy-ahead's candidates went by (closed or not)."""
        if self.closed_left > 0:
            self.closed_left -= 1
            self.closed_rounds += 1
            if self.closed_left == 0:
                self.state = "probe"
                self.pc = self.pu = 0

    def note(self, copied: int, used: int, thr: float) -> Optional[str]:
        """The round's pool service: rows COPIED into the pool, rows the cold stream USED from it. Decides once USE_GATE_MIN_ROWS rows were copied since the last decision;
        returns the decision text (None = not enough rows yet)."""
        self.pc += max(0, int(copied))
        self.pu += max(0, int(used))
        if self.pc < USE_GATE_MIN_ROWS:
            return None
        u = self.pu / float(self.pc)
        self.use_ewma = u if self.use_ewma is None else 0.5 * self.use_ewma + 0.5 * u
        pc, pu = self.pc, self.pu
        self.pc = self.pu = 0
        need = USE_GATE_FRAC * float(thr)
        if u < need:
            n = self.close_len
            self.closed_left = n
            self.close_len = min(USE_CLOSE_MAX, self.close_len * 2)
            self.state = "closed"
            self.closes += 1
            return f"close(use {pu}/{pc}={u:.3f} < {need:.3f} = {USE_GATE_FRAC:g} x break-even {thr:.2f}; closed {n} rounds, next {self.close_len})"
        was = self.state
        self.state = "open"
        self.close_len = USE_CLOSE_START
        if was != "open":
            self.opens += 1
            return f"open(use {pu}/{pc}={u:.3f} >= {need:.3f}; the probe paid)"
        return f"hold(use {pu}/{pc}={u:.3f} >= {need:.3f})"


class AheadLearner:
    """§76 (prefill-fixkosten-230eb Hebel 1, plan-1106 P1): the breadth of the copy-ahead -- experts per window and the covered layers -- LEARNED from the
    boot's own rounds instead of one fixed number. Pure arithmetic, no CUDA (the estimator feeds it).

    Experts per window ``n = min(cap, T / rps)`` with ``rps`` (rows per slot) LEARNED, seeded by ``rows_per_slot()``: per round the estimator reports, summed over
    its windows, the hit rate of the NEXT slab (the experts ranked just beyond the selection: what widening would add) and of the LAST slab (what the
    selection's tail adds). Break-even is the round's own (:func:`break_even_hit`, from the uplink use). The next slab pays and there is something to win
    (``h2d_exposed_ms`` > 0 -- the compute stream stalled on a cold copy) and the room holds -> widen (n x 1.25); the last slab does not pay -> shrink;
    otherwise hold. ``cap`` = min(64, wave) (the pool is its own tensors; half a wave was the ring's limit), cut by the free room above the corridor line.

    Covered layers: ``stride`` (odd) with a rotating offset (``round % stride``: every layer is sampled over rounds). Per round the value of one covered pair
    (hits x expert bytes at the uplink rate, ms) is held against its dispatch cost (the instrument's host ms per pair): value >= cost and the whole sweep
    affordable inside half the exposed ms (cost of covering L layers <= 0.5 x exposed) -> one step narrower; value < half the cost -> one step wider."""

    def __init__(self, seed_rps: float, stride: int, n_layers: int):
        self.seed_rps = max(1.0, float(seed_rps))
        self.rps = self.seed_rps
        self.n_layers = max(1, int(n_layers))
        self.stride = int(stride)
        self.rounds = 0
        self.last_why = "seed"
        self.exposed_ewma: Optional[float] = None
        self.moves = 0
        #: the pool's cap on experts per window starts at the ring's old limit (half a wave) and rises to a whole wave only once a round's measurement asked
        #: for more than half a wave (next slab pays, something to win) -- the first rounds of a boot select exactly what §73 did
        self.widened = False
        #: (e26) the slabs' samples gathered since their last judgement: [hits, looked up] of the next and of the last slab
        self._next = [0, 0]
        self._tail = [0, 0]

    def n_for(self, T: int, wave: int, room_n: Optional[int] = None) -> int:
        cap = min(K_AHEAD_SLOTS, max(1, int(wave) if self.widened else int(wave) // 2))
        if room_n is not None:
            cap = min(cap, max(0, int(room_n)))
        return int(max(0, min(cap, int(max(0, int(T)) // max(1.0, self.rps)))))

    def slab(self, n: int) -> int:
        return max(2, int(math.ceil(SLAB_FRAC * max(1, n))))

    def offset(self, round_no: int) -> int:
        # the first round of a boot samples the seed layers (the pairs measured before §76); the rotation starts with the first decision
        return int(round_no) % max(1, self.stride) if (int(round_no) >= 0 and self.rounds > 0) else 0

    def sampled(self, layer: int, round_no: int) -> bool:
        return (int(layer) + self.offset(round_no)) % max(1, self.stride) == 0

    def budget_us(self) -> Optional[float]:
        """What the instrument may spend a round: half of what it can win (the exposed copy ms, smoothed); None until a round measured one."""
        return None if self.exposed_ewma is None else 0.5 * self.exposed_ewma * 1000.0

    def end_round(self, *, exposed_ms: Optional[float], thr_hit: float, next_hit: int, next_tot: int, tail_hit: int, tail_tot: int, evals: int, pairs: int,
                  saved_ms: float, py_us: float, wasted_ms: float, room_n: Optional[int], n_now: int, wave: int) -> str:
        """Fold one round in; returns the decision text (``rps a->b stride c->d why``)."""
        self.rounds += 1
        old_rps, old_stride = self.rps, self.stride
        why = []
        if exposed_ms is not None and exposed_ms >= 0.0:
            self.exposed_ewma = exposed_ms if self.exposed_ewma is None else 0.8 * self.exposed_ewma + 0.2 * exposed_ms
        # (e26) both slabs are judged on SLAB_EVIDENCE samples gathered over rounds, the same bound for widening and shrinking
        self._next[0] += int(next_hit)
        self._next[1] += int(next_tot)
        self._tail[0] += int(tail_hit)
        self._tail[1] += int(tail_tot)
        nxt = (self._next[0] / self._next[1]) if self._next[1] >= SLAB_EVIDENCE else None
        tail = (self._tail[0] / self._tail[1]) if self._tail[1] >= SLAB_EVIDENCE else None
        next_tot = int(self._next[1])
        if nxt is not None:
            self._next = [0, 0]      # judged: the next judgement gathers anew
        if tail is not None:
            self._tail = [0, 0]
        cap = min(K_AHEAD_SLOTS, max(1, int(wave)))
        half = max(1, int(wave) // 2)
        have_exposed = exposed_ms is not None and exposed_ms > 0.0
        # -- experts per window
        if tail is not None and tail < thr_hit - 0.1 * thr_hit and n_now > 1:
            self.rps = min(4.0 * self.seed_rps, self.rps / RPS_STEP)
            why.append(f"shrink(tail {tail:.2f}<{thr_hit:.2f})")
        elif nxt is not None and next_tot >= SLAB_EVIDENCE and nxt >= thr_hit and have_exposed and n_now < cap and (room_n is None or n_now < room_n):
            self.rps = max(RPS_MIN, self.rps * RPS_STEP)
            if n_now >= half:
                self.widened = True      # the selection already fills half a wave and the next slab still pays: the cap rises to a whole wave
            why.append(f"widen(next {nxt:.2f}>={thr_hit:.2f}, exposed {exposed_ms:.0f} ms)")
        elif room_n is not None and n_now > room_n:
            self.rps = min(4.0 * self.seed_rps, self.rps / RPS_STEP)
            why.append(f"room(n {n_now}>{room_n})")
        else:
            why.append("hold_n" + ("" if nxt is not None else f"(next slab {self._next[0]}/{self._next[1]} gathering to {SLAB_EVIDENCE})"))
        # -- covered layers
        if evals > 0 and pairs > 0 and saved_ms >= 0.0:
            v = saved_ms / evals
            c = py_us / pairs / 1000.0
            i = STRIDES.index(self.stride) if self.stride in STRIDES else min(range(len(STRIDES)), key=lambda k: abs(STRIDES[k] - self.stride))
            exp_ms = self.exposed_ewma
            afford = (0.5 * exp_ms / c) if (exp_ms is not None and c > 0.0) else None
            sweep = -(-self.n_layers // max(1, STRIDES[max(0, i - 1)]))
            if c > 0.0 and v >= c and afford is not None and i > 0 and sweep <= afford:
                self.stride = STRIDES[i - 1]
                why.append(f"cover_up(v {v:.2f}>=c {c:.2f} ms/pair, sweep {sweep}<=afford {afford:.0f})")
            elif c > 0.0 and v < COVER_HYST * c and i < len(STRIDES) - 1:
                self.stride = STRIDES[i + 1]
                why.append(f"cover_down(v {v:.2f}<{COVER_HYST:g}x c {c:.2f} ms/pair)")
            else:
                why.append(f"hold_cover(v {v:.2f} c {c:.2f} ms/pair)")
        if self.rps != old_rps or self.stride != old_stride:
            self.moves += 1
        self.last_why = ";".join(why)
        return f"rps {old_rps:.1f}->{self.rps:.1f} stride {old_stride}->{self.stride} {self.last_why}"


def _new_round() -> Dict[str, Any]:
    return {"windows": 0, "evals": 0, "tok_hit": 0.0, "union_recall": 0.0, "sel": 0, "sel_hit": 0, "wasted_bytes": 0, "saved_ms": 0.0,
            "wasted_ms": 0.0, "cand": 0, "cand_hit": 0, "heavy_real": 0, "rows_streamed": 0, "rows_sel_hit": 0, "py_us": 0.0,
            "sync_us": 0.0, "closed": {}, "next_hit": 0, "next_tot": 0, "tail_hit": 0, "tail_tot": 0, "n_sum": 0}


class CopyAheadEstimate:
    """One per host card (``FormhpHostRuntime.copy_ahead``)."""

    def __init__(self, cold_stream: Any, tier_map: Any, *, cpu_split: Any = None):
        self.cs = cold_stream
        self.tm = tier_map
        self.cpu_split = cpu_split
        self.layers: Dict[int, Any] = {}  # MoE ordinal -> decoder layer (its ``mlp`` holds the router)
        #: the estimate of the next layer: (target, ids [T, k] on the card, host counts [E], event, T)
        self._est: Optional[Tuple[int, torch.Tensor, torch.Tensor, Any, int]] = None
        #: this window's comparison: (layer, host pack [E + 1], event, T, k, est host counts, est event, round)
        self._eval: Optional[Tuple[Any, ...]] = None
        self.round = _new_round()
        self.stats: Dict[str, int] = {"windows": 0, "evals": 0, "est_failed": 0}
        self.hit_ewma: Optional[float] = None
        self.sel_windows = 0
        #: formhp-copyahead2-1104 (step 2): the uplink use of the last round that ended (gain-threshold input for the windows
        #: between two take_round calls; None until the first round measured one) + the round's pool counters (take_round drains them)
        self._last_busy: Optional[float] = None
        self.pool_win = 0
        self.pool_rows = 0
        #: P-f2 F4: the cold stream's boot-wide ca_pool_hits / ca_pool_stale as seen last (the EFFECT line gets per-round deltas)
        self.pool_last = {"ca_pool_hits": 0, "ca_pool_stale": 0, "ca_pool_used": 0}
        #: P-f2 F3: the event waits of the CURRENT begin/end call (us); py_us (the budget input) is dispatch WITHOUT them
        self._call_sync_us = 0.0
        self._closed_n: Dict[str, int] = {}
        self.disabled_why = ""
        self.stride = max(2, int(_env_num("FLLIPER_FORMHP_COPY_AHEAD_STRIDE", DEFAULT_STRIDE)))
        if self.stride % 2 == 0:  # P-f2 v3 (re-review): the layer pattern is 3 x GDN + 1 x attention (period 4) -- an EVEN stride
            logger.warning("%s EVEN stride %d: the sampled targets hit only a SUBSET of the layer types (odd values 7/11/13 cover "
                           "all four; the defaults 7 and the cap 13 are odd on purpose)", MARK, self.stride)
        self.budget_us = float(_env_num("FLLIPER_FORMHP_COPY_AHEAD_BUDGET_US", DEFAULT_BUDGET_US))
        self._py_hist: List[float] = []   # the last rounds' own host cost (us), for the stride widening
        self.last_py_us = 0.0
        self._per_bytes: Optional[int] = None
        self.emit = logger.info  # the per-window FORMHP-COPYAHEAD-EST line (tests replace it)
        #: §76: the learned breadth (None = the fixed §73 rule); its n_layers/stride follow ``install_layers``
        self.learner: Optional[AheadLearner] = (AheadLearner(rows_per_slot(), self.stride, 48) if learn_enabled() else None)
        self.room_n: Optional[int] = None      # §76: experts per window the free room allows (None = not measured yet)
        self.room_mib: Optional[float] = None
        self.learn_lines = 0
        self.round_no_seen = -1
        #: §94: the realized-use gate (None = FLLIPER_FORMHP_COPY_AHEAD_USE_GATE=0) and the cold rows the host streams per evaluated window (EWMA, None = unmeasured)
        self.use_gate: Optional[UseGate] = UseGate() if use_gate_enabled() else None
        self.streamed_pw: Optional[float] = None
        self.gate_lines = 0

    # -- wiring --------------------------------------------------------------------------------------------------
    def install_layers(self, model: Any, layer_ids: Sequence[int]) -> int:
        """The decoder layers by MoE ordinal (``layer_ids`` = the runtime's): the router of ordinal L + 1 is ``layers[L + 1].mlp``.
        nemochonk-1219 (q3): a model class that defines :data:`LAYERS_ATTR` answers itself -- its adapter's blocks, or none at all."""
        if hasattr(type(model), LAYERS_ATTR):
            fn = getattr(model, LAYERS_ATTR, None)
            self.layers = {int(o): blk for o, blk in dict(fn(layer_ids)).items()} if callable(fn) else {}
            if self.learner is not None and self.layers:
                self.learner.n_layers = len(self.layers)
            return len(self.layers)
        layers = getattr(model, "layers", None)
        if layers is None:
            return 0
        start = int(getattr(model, "start_layer", 0))
        by_id: Dict[int, Any] = {}
        for off, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is None or getattr(mlp, "experts", None) is None:
                continue
            by_id[int(getattr(layer, "layer_id", start + off))] = layer
        self.layers = {o: by_id[int(lid)] for o, lid in enumerate(layer_ids) if int(lid) in by_id}
        if self.learner is not None and self.layers:
            self.learner.n_layers = len(self.layers)
        return len(self.layers)

    # -- §76: the learned breadth ------------------------------------------------------------------------------------
    def n_for(self, T: int, wave: int) -> int:
        """Experts per window for a ``T``-row chunk: the learner's (rows-per-slot learned, room-cut), else the fixed §73 rule."""
        n = self.learner.n_for(T, wave, self.room_n) if self.learner is not None else ahead_n(T, wave)
        if self.streamed_pw is not None:   # §94: never more experts than the host really streams a window (the rest can only be wasted link time)
            n = min(n, max(2, int(math.ceil(STREAMED_CAP_MARGIN * self.streamed_pw))))
        if self.use_gate is not None and self.use_gate.probing():
            n = min(n, USE_PROBE_N)
        return int(n)

    def _sampled(self, layer: int, round_no: int) -> bool:
        if self.learner is not None:
            self.learner.stride = self.stride      # one source of truth (a configured / test-set stride is honoured; the learner moves it at round ends)
            return self.learner.sampled(layer, round_no)
        return int(layer) % self.stride == 0

    def _measure_room(self) -> None:
        """Once a round: the free VRAM above the corridor line -> how many experts per window the pool may hold (two layers' entries live, ROOM_SHARE of it)."""
        try:
            dev = getattr(self.cs, "device", None)
            if dev is None or getattr(dev, "type", "cpu") != "cuda":
                return
            free, _tot = torch.cuda.mem_get_info(dev)
            try:
                from flliper.srt.managers.corridor_guard import corridor_law_mib

                line = float(corridor_law_mib())
            except Exception:  # noqa: BLE001 -- the 1 GB planning line
                line = 1024.0
            per = self._per() / 2**20
            self.room_mib = max(0.0, free / 2**20 - line)
            self.room_n = int(ROOM_SHARE * self.room_mib // (2.0 * per)) if per > 0 else None
        except Exception:  # noqa: BLE001 -- room unmeasured: no room cut (the OOM fallback stays)
            self.room_n = None

    def on_line(self) -> str:
        routers = sum(1 for l in self.layers.values() if getattr(getattr(l, "mlp", None), "gate", None) is not None)
        wave = int(getattr(self.cs, "wave", 32))
        return (f"{MARK} estimate on: layers={len(self.layers)} routers={routers} estimate=router of layer L+1 on the MoE input of layer L, "
                f"top-k of the logits (EM-PREFETCH's estimator; every layer computes with its real top-k) measure=one {EST_MARK} line per "
                f"routed window (door < T < stream_all_min) sel=min({K_AHEAD_SLOTS},T/{rows_per_slot()},wave/2={wave // 2}) "
                f"threshold={'cpu-split R*' if self.cpu_split is not None else 'none'} fallback_MAXT={MAXT} "
                f"gain_threshold=break-even u/(1+u)+{BREAK_EVEN_MARGIN:g} from the round's uplink use u (fixed {min_hit():g} while unmeasured) "
                f"heavy_experts=est rows>=R* apart (heavy_recall, rows_cov) "
                f"copy=on(formhp-copyahead2-1104: the sel experts of layer L+1 cross at the end of window L into the cold stream's pool "
                f"(<= half a wave of slots), gated by hit_ewma >= this round's break-even; unpicked rows cross inline unchanged; "
                f"FLLIPER_FORMHP_COPY_AHEAD=0 = instrument only) use_gate={'on' if self.use_gate is not None else 'off'}(§94: closes the copy below "
                f"{USE_GATE_FRAC:g} x break-even of rows used / rows copied, probes with {USE_PROBE_N} experts; experts per window <= {STREAMED_CAP_MARGIN:g} x the "
                f"heavy experts the host streams per window; FLLIPER_FORMHP_COPY_AHEAD_USE_GATE=0) effect=pf-copyahead(wall<=512 rows vs 550 ms, gbps vs bytes/{UPLINK_PHYS_GBPS:g} GB/s) "
                f"switch FLLIPER_FORMHP_COPY_AHEAD_EST")

    # -- the gate ------------------------------------------------------------------------------------------------
    def gate(self, layer: int, T: int, n_layers: int, door_rows: int, split: bool = False) -> Tuple[bool, str, Dict[str, Any]]:
        """Whether window ``layer`` of ``T`` rows estimates layer + 1: (open, reason, inputs)."""
        cs = self.cs
        thr = int(getattr(cs, "stream_all_min", 1 << 30)) if cs is not None else 0
        wave = int(getattr(cs, "wave", 0) or 0) if cs is not None else 0
        inp = {"layer": int(layer), "target": int(layer) + 1, "T": int(T), "door_rows": int(door_rows), "stream_all_min": thr,
               "n_layers": int(n_layers), "wave": wave, "ahead_n": self.n_for(T, wave)}
        if not est_enabled():
            return False, "switch_off", inp
        if self.disabled_why:
            return False, self.disabled_why, inp
        if self.use_gate is not None and self.use_gate.is_closed():
            return False, "learned_off", inp     # §94: the realized use of the pool is below the break-even: no estimate, no copy, no host python this round
        if cs is None or not getattr(cs, "arenas", None):
            return False, "no_cold_stream", inp
        if int(T) <= int(door_rows):
            return False, "door_window", inp
        if split:
            return False, "split_window", inp
        if int(T) >= thr:
            return False, "stream_all", inp
        if int(layer) + 1 >= int(n_layers):
            return False, "last_layer", inp
        tgt = self.layers.get(int(layer) + 1)
        if tgt is None or getattr(getattr(tgt, "mlp", None), "gate", None) is None:
            inp["registered"] = len(self.layers)
            return False, "no_router", inp
        return True, "open", inp

    def _closed(self, why: str, inp: Mapping[str, Any]) -> None:
        c = self.round["closed"]
        c[why] = c.get(why, 0) + 1
        if why in SILENT:
            return
        n = self._closed_n[why] = self._closed_n.get(why, 0) + 1
        if n == 1 or n % LOG_EVERY == 0:
            logger.info("%s GATE closed reason=%s count=%d inputs=%s", MARK, why, n, " ".join(f"{k}={v}" for k, v in inp.items()))

    # -- one window ----------------------------------------------------------------------------------------------
    def _sync(self, ev: Any) -> None:
        """``ev.synchronize()`` with its own clock (P-f2 F3): the wait is the compute stream reaching the D2H, not host work of
        this instrument. It counts into ``sync_us`` (line/FEATURE view), never into ``py_us`` -- the stride budget measures
        DISPATCH (230bu priced a pair at 1.27 ms with the waits, 0.77 ms without: charging the wait inflates the cost and the
        widening halves coverage for a price the window pays anyway)."""
        if ev is None:
            return
        _t = time.perf_counter()
        try:
            ev.synchronize()
        finally:
            dt = (time.perf_counter() - _t) * 1e6
            self.round["sync_us"] += dt
            self._call_sync_us += dt

    def begin_window(self, layer: int, h: torch.Tensor, ids: Optional[torch.Tensor], T: int, n_layers: int, door_rows: int,
                     split: bool = False, round_no: int = -1) -> bool:
        """Before window ``layer``'s host sync: (a) compare its REAL top-k ``ids`` with the estimate window ``layer - 1`` made for it,
        (b) estimate layer + 1 -- only for the SAMPLED layer pairs (every ``stride``-th layer, :data:`DEFAULT_STRIDE`). Device work + non-blocking
        copies only. True = :meth:`end_window` has something to read."""
        self._eval = None
        self.round_no_seen = int(round_no)
        if int(layer) == 0:
            self._est = None
        est = self._est
        self._est = None
        if est is None and not self._sampled(layer, round_no):
            return False                      # not a sampled pair: no gate, no torch call (~1 us)
        t0 = time.perf_counter()
        self._call_sync_us = 0.0
        try:
            with _gated("copy_ahead.begin_window"):
                return self._begin_sampled(est, layer, h, ids, T, n_layers, door_rows, split, round_no)
        finally:
            self.round["py_us"] += max(0.0, (time.perf_counter() - t0) * 1e6 - self._call_sync_us)

    def _begin_sampled(self, est: Any, layer: int, h: torch.Tensor, ids: Optional[torch.Tensor], T: int, n_layers: int, door_rows: int,
                       split: bool, round_no: int) -> bool:
        if est is not None and est[0] == int(layer) and ids is not None and est[4] == int(T):
            try:
                E = int(self.tm.num_experts)
                real = ids.reshape(int(T), -1).to(device=est[1].device, dtype=torch.int64)
                tok = (est[1].unsqueeze(-1) == real.unsqueeze(1)).any(-1).sum().reshape(1)  # estimated ids that a token really uses
                flat = real.reshape(-1).clamp(0, E - 1)
                cnt = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)           # E counts + the token matches in one buffer
                cnt[:E].index_add_(0, flat, _ones_like_len(flat))
                cnt[E:] = tok
                host, ev = _to_host(cnt)
                self._eval = (int(layer), host, ev, int(T), int(real.shape[1]), est[2], est[3], int(round_no))
            except Exception as exc:  # noqa: BLE001 -- an instrument
                self._est_failed(layer, exc)
        if not self._sampled(layer, round_no):
            return self._eval is not None
        ok, why, inp = self.gate(layer, T, n_layers, door_rows, split)
        if not ok:
            self._closed(why, inp)
            return self._eval is not None
        try:
            est_ids = estimate_ids(self.layers[int(layer) + 1].mlp, h)
            E = int(self.tm.num_experts)
            flat = est_ids.reshape(-1)                                                   # topk indices are valid ids: no clamp
            counts = torch.zeros(E, dtype=torch.int64, device=flat.device)
            counts.index_add_(0, flat, _ones_like_len(flat))
            host, ev = _to_host(counts)
            self._est = (int(layer) + 1, est_ids, host, ev, int(T))
            self.round["windows"] += 1
            self.stats["windows"] += 1
            # formhp-copyahead2-1104 (review 1104 F4): step 2 feeds its copies RIGHT HERE, inside begin -- begin's return
            # value keeps its step-1 meaning (True only with a comparison), so the capture gate tests hold. The copies of
            # layer + 1 queue behind everything this card already has on the copy stream and land during the dense half and
            # layer + 1's own collect; its call takes them from the pool (GpuStreamColdWave._ca_take).
            self._fill_selection(self._est)
        except EstimateRefused as exc:
            self.disabled_why = "estimate_refused"
            logger.warning("%s estimate off: %s (layer %d)", MARK, exc, int(layer) + 1)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self._est_failed(layer, exc)
        return self._eval is not None

    def _est_failed(self, layer: int, exc: BaseException) -> None:
        self.stats["est_failed"] += 1
        if self.stats["est_failed"] == 1 or self.stats["est_failed"] % LOG_EVERY == 0:
            logger.warning("%s estimate failed at layer %d (count=%d): %s: %s -- this window is not measured", MARK, layer,
                           self.stats["est_failed"], type(exc).__name__, str(exc)[:300])

    def threshold(self) -> float:
        """Rows per expert from which it counts as streamed (below = a CPU candidate of the split: Basalt skips ``rows <= MAXT``)."""
        sp = self.cpu_split
        if sp is None:
            return 1.0
        try:
            r = float(sp.r_star())
        except Exception:  # noqa: BLE001
            r = float("inf")
        return r if math.isfinite(r) else float(MAXT + 1)

    def _per(self) -> int:
        if self._per_bytes is None:
            experts = next(iter(self.cs.arenas.values()), None) or []
            e0 = experts[0] if experts else None
            self._per_bytes = (int(e0.gu.numel()) * int(e0.gu.element_size()) + int(e0.down.numel()) * int(e0.down.element_size())) if e0 is not None else 0
        return self._per_bytes

    def end_window(self, layer: int, uplink: float = 0.0) -> None:
        """After window ``layer``'s collect: this window's figures into the round (vectorised: numpy masks over the expert axis, no Python loop over E;
        review B2: 442 us of set comprehensions and numpy-scalar loops before) and, for the first few windows of a boot, its FORMHP-COPYAHEAD-EST line."""
        ev_ = self._eval
        self._eval = None
        if ev_ is None or ev_[0] != int(layer):
            return
        t0 = time.perf_counter()
        self._call_sync_us = 0.0
        L, host, ev, T, k, est_host, est_ev, round_no = ev_
        try:
            with _gated("copy_ahead.event_sync"):
                self._sync(ev)
                self._sync(est_ev)
            E = int(self.tm.num_experts)
            vals = host.numpy()
            real, tok = vals[:E], int(vals[E])
            est = est_host.numpy()
            n_rows = len(self.cs.arenas.get(L) or [])
            per = self._per()
            thr = self.threshold()                                   # once per window (it asks the CPU split)
            rows_of = self.tm.host_cpu_rows()[int(L)]
            cold = (rows_of >= 0) & (rows_of < n_rows)              # a CPU row of this layer (Basalt prefill.cpp 1831-1840: not resident)
            ur, ue = real > 0, est > 0
            n_ur, n_ue = int(ur.sum()), int(ue.sum())
            both = int((ur & ue).sum())
            cand_m = cold & ue & (est >= thr)                       # estimated heavy experts (rows >= R*, or > MAXT)
            real_m = cold & ur & (real >= thr)                      # really streamed
            ci = np.flatnonzero(cand_m)
            cand = ci[np.lexsort((ci, -est[ci]))]                   # most estimated rows first, ties by expert id
            n = self.n_for(T, int(getattr(self.cs, "wave", 32)))
            sel = cand[:n]
            n_streamed = int(real_m.sum())
            sel_hit = int(real_m[sel].sum())
            cand_hit = int(real_m[cand].sum())
            gbps = float(uplink) if uplink and uplink > 0 else 0.0

            def ms(nb: float) -> float:
                return nb / (gbps * 1e9) * 1000.0 if gbps > 0 else 0.0

            tok_hit = tok / float(max(1, T * k))
            rec = both / n_ur if n_ur else 0.0
            prec = both / n_ue if n_ue else 0.0
            sel_prec = sel_hit / len(sel) if len(sel) else 0.0
            # Paket 2c: the HEAVY experts apart (estimated rows >= the CPU split's R*: ``cand``; really streamed = rows >= R* of the real top-k) --
            # their recall (how many of the streamed experts the estimate named) and the share of the streamed ROWS the selection covers
            heavy_recall = cand_hit / n_streamed if n_streamed else 0.0
            rows_streamed = int(real[real_m].sum())
            rows_sel_hit = int(real[sel][real_m[sel]].sum()) if len(sel) else 0
            rows_cov = rows_sel_hit / rows_streamed if rows_streamed else 0.0
            wasted = (len(sel) - sel_hit) * per
            if self.learner is not None and len(sel):   # §76: the marginal slabs the learner decides on (next = ranked just beyond the selection, last = its tail)
                sl = self.learner.slab(len(sel))
                nx = cand[len(sel):len(sel) + sl]
                tl = sel[-sl:] if len(sel) >= 2 * sl else sel[:0]
                self.round["next_hit"] += int(real_m[nx].sum()) if len(nx) else 0
                self.round["next_tot"] += int(len(nx))
                self.round["tail_hit"] += int(real_m[tl].sum()) if len(tl) else 0
                self.round["tail_tot"] += int(len(tl))
            self.round["n_sum"] += int(len(sel))
            if len(sel):
                self.sel_windows += 1
                self.hit_ewma = sel_prec if self.hit_ewma is None else (1.0 - EWMA) * self.hit_ewma + EWMA * sel_prec
            r = self.round
            r["evals"] += 1
            r["tok_hit"] += tok_hit
            r["union_recall"] += rec
            r["sel"] += len(sel)
            r["sel_hit"] += sel_hit
            r["wasted_bytes"] += wasted
            r["saved_ms"] += ms(sel_hit * per)
            r["wasted_ms"] += ms(wasted)
            r["cand"] += len(cand)
            r["cand_hit"] += cand_hit
            r["heavy_real"] += n_streamed
            r["rows_streamed"] += rows_streamed
            r["rows_sel_hit"] += rows_sel_hit
            self.stats["evals"] += 1
            ne = self.stats["evals"]
            if ne <= WINDOW_LINES_FIRST or ne % WINDOW_LINES_EVERY == 0:
                self.emit(f"{EST_MARK} round={round_no} layer={L} T={T} k={k} tok_hit={tok_hit:.3f} union_recall={rec:.3f} union_prec={prec:.3f} "
                          f"real_experts={n_ur} est_experts={n_ue} cold_streamed={n_streamed} sel={len(sel)}/{n} sel_hit={sel_hit} "
                          f"sel_prec={sel_prec:.3f} wasted_mib={wasted / 2**20:.1f} saved_h2d_ms_est={ms(sel_hit * per):.2f} "
                          f"wasted_h2d_ms_est={ms(wasted):.2f} cand={len(cand)} cand_hit={cand_hit} "
                          f"cand_wasted_mib={(len(cand) - cand_hit) * per / 2**20:.1f} heavy_recall={heavy_recall:.3f} rows_cov={rows_cov:.3f} "
                          f"thr={thr:.1f} uplink_gbps={gbps:.1f} "
                          f"hit_ewma={'-' if self.hit_ewma is None else f'{self.hit_ewma:.3f}'} stride={self.stride} "
                          f"(first {WINDOW_LINES_FIRST} windows of the boot, then every {WINDOW_LINES_EVERY}th; the round's sums ride the PREFILLCLOCK line)")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self._est_failed(L, exc)
        finally:
            self.round["py_us"] += max(0.0, (time.perf_counter() - t0) * 1e6 - self._call_sync_us)

    def _fill_selection(self, est: Tuple[Any, ...]) -> None:
        """formhp-copyahead2-1104 (step 2, review 1104): the estimate of layer + 1, made in THIS begin_window, selects the heavy
        cold experts and they go into the cold stream's pool at once -- the copies queue behind everything the card already
        holds and land while the dense half and layer + 1's collect run (every routed window's first-wave copy is otherwise
        exposed at its start: the round's FORMHP-PREFILLBW ``wait_copy_ms``). Gate (review: optional line adopted): ONLY a
        MEASURED selection hit opens it -- hit_ewma None = no copies yet decided, below THIS round's break-even
        (:func:`break_even_hit`) = no copies either; a bad estimate costs nothing. The event wait runs under the capture gate
        like end_window's (Klasse 230ba: a foreign event wait must not invalidate a running graph capture). The pool never
        changes what computes: an unpicked or stale row crosses inline (``GpuStreamColdWave._ca_take`` / ``_picked_srcs``)."""
        if not copy_enabled():
            return
        target, _ids, host, ev, T = est
        fill = getattr(self.cs, "copy_ahead_fill", None)
        if fill is None:
            return
        hit = self.hit_ewma
        if hit is None:  # no measured selection yet: the gate opens with the first EWMA (review: optional, adopted)
            return
        thr_hit, _why = break_even_hit(self._last_busy)
        if float(hit) < thr_hit:
            return
        cs, tm = self.cs, self.tm
        arenas = getattr(cs, "arenas", None) or {}
        n_rows = len(arenas.get(int(target)) or [])
        if n_rows <= 0:
            return
        with _gated("copy_ahead.event_sync"):
            self._sync(ev)                                        # timed apart (P-f2 F3): dispatch vs wait
        cnt = np.asarray(host)
        rows_of = np.asarray(tm.host_cpu_rows()[int(target)])
        thr = float(self.threshold())
        cand = np.flatnonzero(cnt >= max(thr, 1.0))
        cand = cand[np.lexsort((cand, -cnt[cand]))]  # most estimated rows first, ties by expert id -- step 1's order
        sel = [int(rows_of[e]) for e in cand if 0 <= int(rows_of[e]) < n_rows]
        n = self.n_for(int(T), int(getattr(cs, "wave", 32)))
        if not sel or n <= 0:
            return
        with _gated("copy_ahead.fill"):
            k = fill(int(target), sel[:n])
        self.pool_win += 1 if k else 0
        self.pool_rows += int(k or 0)

    def _learn_round(self, r: Dict[str, Any], thr: float, exposed_ms: Optional[float], wall_ms: float, tokens: int) -> str:
        """§76: fold the round into the learner, log the decision (FORMHP-COPYAHEAD-LEARN: the first rounds, every change, else every 16th) and return the
        PREFILLCLOCK suffix ``,learn:...`` (ahead_n, exposed_ms, wasted_mib of this pass, the new rps / stride)."""
        ln = self.learner
        self._measure_room()
        ne = max(1, int(r["evals"]))
        wave = int(getattr(self.cs, "wave", 32))
        n_now = int(round(r["n_sum"] / max(1, r["evals"]))) if r["evals"] else ln.n_for(int(tokens), wave, self.room_n)
        old = (ln.rps, ln.stride)
        dec = ln.end_round(exposed_ms=exposed_ms, thr_hit=thr, next_hit=r["next_hit"], next_tot=r["next_tot"], tail_hit=r["tail_hit"],
                           tail_tot=r["tail_tot"], evals=int(r["evals"]), pairs=int(r["windows"]), saved_ms=float(r["saved_ms"]), py_us=float(r["py_us"]),
                           wasted_ms=float(r["wasted_ms"]), room_n=self.room_n, n_now=n_now, wave=wave)
        self.stride = ln.stride
        self.learn_lines += 1
        if self.learn_lines <= 8 or (ln.rps, ln.stride) != old or self.learn_lines % 16 == 0:
            logger.info("%s LEARN round=%d tokens=%d windows=%d evals=%d ahead_n=%d exposed_ms=%s wall_ms=%.0f wasted_mib=%.0f saved_h2d_ms_est=%.1f py_us=%.0f "
                        "next=%d/%d tail=%d/%d thr=%.2f room_mib=%s room_n=%s -> %s (§76: the copy-ahead breadth is learned from the boot's own rounds: "
                        "next = hits/experts of the slab ranked just beyond the selection, tail = of the selection's last slab; widen while next >= the round's break-even "
                        "and exposed_ms > 0, shrink when the tail is below it; stride from the pair's value vs its dispatch cost and half the exposed ms; "
                        "FLLIPER_FORMHP_COPY_AHEAD_LEARN=0 = the fixed rule)", MARK, self.round_no_seen, int(tokens), int(r["windows"]), int(r["evals"]), n_now,
                        "-" if exposed_ms is None else f"{exposed_ms:.1f}", float(wall_ms), r["wasted_bytes"] / 2**20, float(r["saved_ms"]), float(r["py_us"]),
                        r["next_hit"], r["next_tot"], r["tail_hit"], r["tail_tot"], thr, "-" if self.room_mib is None else f"{self.room_mib:.0f}",
                        "-" if self.room_n is None else self.room_n, dec)
        b = ln.budget_us()
        if b is not None:
            self.budget_us = b      # the stride-widening guard follows what the instrument can win (not the fixed seed)
        return (f",learn:ahead_n={n_now},exposed_ms={'-' if exposed_ms is None else format(exposed_ms, '.1f')},"
                f"wasted_mib={r['wasted_bytes'] / 2**20:.0f},rps={ln.rps:.1f},stride={ln.stride},room_n={'-' if self.room_n is None else self.room_n}")

    # -- the round -----------------------------------------------------------------------------------------------
    def _pool_deltas(self) -> Tuple[int, int, int]:
        """This round's pool service: the cold stream's boot-wide ``ca_pool_hits`` (rows of a fresh entry TAKEN -- NOT a hit
        counter, F4'), ``ca_pool_stale`` (entries the stale guard refused) and ``ca_pool_used`` (rows of the entry THIS call
        really streams, formhp_cold_stream.py) as DELTAS -- a FEATURE-EFFECT window shows what IT did, not the boot sum.
        ``max(0, .)`` absorbs counter resets."""
        st = getattr(self.cs, "stats", None) or {}
        out = {}
        for k in ("ca_pool_hits", "ca_pool_stale", "ca_pool_used"):
            now = int(st.get(k, 0))
            out[k] = max(0, now - int(self.pool_last.get(k, 0)))
            self.pool_last[k] = now
        return out["ca_pool_hits"], out["ca_pool_stale"], out["ca_pool_used"]

    def release(self) -> None:
        """Round end: no estimate crosses into the next round; the cold stream's persistent copy-ahead slot pairs go back (§93)."""
        self._est = None
        self._eval = None
        rel = getattr(self.cs, "ca_release_slots", None)
        if rel is not None:
            try:
                rel("round end")
            except Exception:  # noqa: BLE001 -- an instrument/optimisation: the slots are re-made at the next fill
                pass

    def take_round(self, link_busy: Optional[float] = None, wall_ms: float = 0.0, tokens: int = 0,
                   h2d_ms: float = 0.0, cold_mib: float = 0.0, exposed_ms: Optional[float] = None) -> str:
        """The round's ``copy_ahead=...`` text for the PREFILLCLOCK line (empty: no routed window) + the FEATURE-EFFECT observation. ``link_busy`` =
        the round's uplink use (cold_h2d ms / wall, None = unmeasured) -- the gain threshold of the round (:func:`break_even_hit`), kept for the
        windows until the next round measures one (step 2 gates its copies by it). ``wall_ms`` / ``tokens`` / ``h2d_ms`` / ``cold_mib`` = the round's
        own figures for FEATURE-EFFECT pf-copyahead (formhp-copyahead2-1104)."""
        if link_busy is not None and float(link_busy) >= 0.0:
            self._last_busy = float(link_busy)
        r, self.round = self.round, _new_round()
        if self.use_gate is not None and (r["windows"] or r["evals"] or r["closed"].get("learned_off")):
            self.use_gate.tick()      # §94: a round of candidates went by (a closed one counts down, the next after the last is the probe)
        if r["evals"]:
            _s = float(r["heavy_real"]) / float(r["evals"])
            self.streamed_pw = _s if self.streamed_pw is None else (1.0 - STREAMED_EWMA) * self.streamed_pw + STREAMED_EWMA * _s
        closed = ",".join(f"{k}:{v}" for k, v in sorted(r["closed"].items()) if k not in SILENT)
        pw, prs = self.pool_win, self.pool_rows
        self.pool_win = self.pool_rows = 0
        if self.use_gate is not None and r["closed"].get("learned_off"):
            _observe_gate(self.use_gate, True)     # a round the gate kept the copy-ahead closed (it has no text of its own: learned_off is silent)
        if not r["windows"] and not r["evals"] and not closed:
            return ""
        ne = max(1, int(r["evals"]))
        thr, thr_src = break_even_hit(link_busy)
        py_us = float(r["py_us"])
        self.last_py_us = py_us
        if r["windows"] or r["evals"]:
            self._py_hist.append(py_us)
            del self._py_hist[:-8]
            if len(self._py_hist) >= 8 and self.stride < MAX_STRIDE and sum(self._py_hist) / len(self._py_hist) > self.budget_us:
                old_s, self.stride = self.stride, min(MAX_STRIDE, self.stride * 2)
                self._py_hist.clear()
                logger.info("%s stride %d -> %d: the instrument's own host cost averaged more than its budget of %.0f us a round over 8 rounds "
                            "(last round %.0f us); it measures fewer layer pairs, never fewer rounds", MARK, old_s, self.stride, self.budget_us, py_us)
        sel_prec = r["sel_hit"] / r["sel"] if r["sel"] else 0.0
        learn_txt = ""
        stride_used = self.stride    # the stride THIS round ran with (the learner may move it for the next)
        if self.learner is not None and (r["windows"] or r["evals"]):
            try:
                learn_txt = self._learn_round(r, thr, exposed_ms, wall_ms, tokens)
            except Exception as exc:  # noqa: BLE001 -- an instrument / controller: the last breadth stays
                logger.warning("%s learner failed: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        txt = (f"copy_ahead=win:{r['windows']},evals:{r['evals']},tok_hit:{r['tok_hit'] / ne:.3f},union_recall:{r['union_recall'] / ne:.3f},"
               f"sel:{r['sel']},sel_hit:{r['sel_hit']},sel_prec:{sel_prec:.3f},wasted_mib:{r['wasted_bytes'] / 2**20:.0f},"
               f"saved_h2d_ms_est:{r['saved_ms']:.1f},wasted_h2d_ms_est:{r['wasted_ms']:.1f},cand:{r['cand']},cand_hit:{r['cand_hit']},"
               f"heavy_recall:{(r['cand_hit'] / r['heavy_real']) if r['heavy_real'] else 0.0:.3f},"
               f"rows_cov:{(r['rows_sel_hit'] / r['rows_streamed']) if r['rows_streamed'] else 0.0:.3f},"
               f"gain_thr:{thr:.2f}({thr_src}),py_us:{py_us:.0f},sync_us:{r['sync_us']:.0f},stride:{stride_used}"
               + (f",closed:{closed}" if closed else "") + learn_txt)
        if prs:  # step 2: experts the estimate already brought to the card this round (pool windows / rows)
            txt += f",pool:{pw}/{prs}"
        if r["windows"]:
            dh, ds, du = self._pool_deltas()
            observe_fixed(float(wall_ms), int(tokens), float(h2d_ms), float(cold_mib), prs, pool_hits=dh, pool_stale=ds,
                          pool_used=du)
            if self.use_gate is not None:   # §94: what the pool really served against what it cost
                dec = self.use_gate.note(prs, du, thr)
                if dec is not None:
                    self.gate_lines += 1
                    if self.gate_lines <= 8 or not dec.startswith("hold") or self.gate_lines % 16 == 0:
                        logger.info("%s USE-GATE %s state=%s use_ewma=%s streamed_per_window=%s closes=%d opens=%d (§94: the copy pays when rows used / rows copied >= the round's "
                                    "break-even; below %g x it the copy-ahead closes for a growing number of rounds and probes with %d experts a window; "
                                    "FLLIPER_FORMHP_COPY_AHEAD_USE_GATE=0 = no gate)", MARK, dec, self.use_gate.state,
                                    "-" if self.use_gate.use_ewma is None else f"{self.use_gate.use_ewma:.3f}",
                                    "-" if self.streamed_pw is None else f"{self.streamed_pw:.1f}", self.use_gate.closes, self.use_gate.opens, USE_GATE_FRAC, USE_PROBE_N)
        if self.use_gate is not None:
            txt += (f",use_gate:{self.use_gate.state},use_ewma:{'-' if self.use_gate.use_ewma is None else format(self.use_gate.use_ewma, '.3f')},"
                    f"closed_left:{self.use_gate.closed_left},streamed_pw:{'-' if self.streamed_pw is None else format(self.streamed_pw, '.1f')}")
            _observe_gate(self.use_gate, False)
        if r["evals"]:
            observe_estimate(r["tok_hit"] / ne, r["union_recall"] / ne, int(r["sel"]), int(r["sel_hit"]), float(r["saved_ms"]),
                             float(r["wasted_ms"]), thr=thr,
                             heavy_recall=(r["cand_hit"] / r["heavy_real"]) if r["heavy_real"] else None,
                             rows_cov=(r["rows_sel_hit"] / r["rows_streamed"]) if r["rows_streamed"] else None,
                             link_busy=link_busy)
        return txt


# ---------------------------------------------------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------------------------------------------------
def attach(runtime: Any, cold_stream: Any, tier_map: Any, cpu_split: Any = None) -> Optional[CopyAheadEstimate]:
    """``attach_cold_stream``: the estimate + measurement of the host card's routed rounds."""
    if not est_enabled():
        logger.info("%s estimate off (FLLIPER_FORMHP_COPY_AHEAD_EST=0): routed prefill rounds are not measured", MARK)
        return None
    if cold_stream is None or tier_map is None or not hasattr(tier_map, "host_cpu_rows"):
        logger.info("%s estimate off: %s", MARK, "no GPU cold stream" if cold_stream is None else
                    "the tier map has no host mirror of the CPU rows")
        return None
    ca = CopyAheadEstimate(cold_stream, tier_map, cpu_split=cpu_split)
    runtime.copy_ahead = ca
    return ca


def install_layers(runtime: Any, model: Any) -> str:
    """After the model's MoE blocks are known (construct, role host): the routers by ordinal + the ON line (logged and returned)."""
    ca = getattr(runtime, "copy_ahead", None)
    if ca is None:
        return ""
    n = ca.install_layers(model, getattr(runtime, "layer_ids", None) or [])
    if n == 0:
        ca.disabled_why = "no_router"
        line = f"{MARK} estimate off: no MoE decoder layer registered (model has no `layers` with routed blocks)"
        logger.warning(line)
        return line
    line = ca.on_line()
    logger.info(line)
    return line


# ---------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT copy-ahead-estimate
# ---------------------------------------------------------------------------------------------------------------------
def _effect_on() -> bool:
    return str(os.environ.get(ENV_EFFECT, "1")).strip().lower() not in ("0", "false", "off", "no")


def _est_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    c, s = f.counters, f.samples
    extra = (f"tok_hit_p50={fe.fmt(fe.pct(s.get('tok_hit', []), 0.5))} union_recall_p50={fe.fmt(fe.pct(s.get('union_recall', []), 0.5))} "
             f"heavy_recall_p50={fe.fmt(fe.pct(s.get('heavy_recall', []), 0.5))} rows_cov_p50={fe.fmt(fe.pct(s.get('rows_cov', []), 0.5))} "
             f"gain_thr_p50={fe.fmt(fe.pct(s.get('gain_thr', []), 0.5))} link_busy_p50={fe.fmt(fe.pct(s.get('link_busy', []), 0.5))} "
             f"sel={int(c.get('sel', 0))} sel_hit={int(c.get('sel_hit', 0))} saved_h2d_ms_est_p50={fe.fmt(fe.pct(s.get('saved_ms', []), 0.5))} "
             f"wasted_h2d_ms_est_p50={fe.fmt(fe.pct(s.get('wasted_ms', []), 0.5))} (instrument: nothing is copied)")
    if not s.get("metric"):
        return "OK", "no routed round with a selection in the window", extra
    margins = s.get("margin", [])
    if margins:   # Paket 2c: per round, the hit rate against THAT round's break-even (link use), not one fixed number
        m50 = fe.pct(margins, 0.5)
        v = fe.pct(s.get("metric", []), 0.5)
        t = fe.pct(s.get("gain_thr", []), 0.5)
        if m50 >= 0.0:
            return "OK", f"selection hit p50 {fe.fmt(v)} >= the rounds' break-even p50 {fe.fmt(t)} (margin p50 {m50:+.2f})", extra
        return "IMPL_GAP", f"selection hit p50 {fe.fmt(v)} < the rounds' break-even p50 {fe.fmt(t)} (margin p50 {m50:+.2f}): a copy would not pay", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def observe_estimate(tok_hit: float, union_recall: float, sel: int, sel_hit: int, saved_ms: float, wasted_ms: float, *, thr: Optional[float] = None,
                     heavy_recall: Optional[float] = None, rows_cov: Optional[float] = None, link_busy: Optional[float] = None) -> None:
    """One routed round: metric = the selection hit rate (what a copy of ``sel`` experts would have hit); ``thr`` = the round's break-even hit rate
    (:func:`break_even_hit`), ``margin`` = hit - thr."""
    if not _effect_on() or sel <= 0:
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(EST_EFFECT, "selection_hit_rate_per_routed_round", min_hit(), 1.0, lower_is_better=False,
                    cost="router_gemm_of_L+1_per_routed_window(instrument)", physics_src="1.0=every_selected_expert_streamed_by_L+1",
                    verdict_fn=_est_verdict)
        hit = sel_hit / float(sel)
        fe.observe(EST_EFFECT, hit)
        fe.observe(EST_EFFECT, tok_hit, key="tok_hit")
        fe.observe(EST_EFFECT, union_recall, key="union_recall")
        fe.observe(EST_EFFECT, saved_ms, key="saved_ms")
        fe.observe(EST_EFFECT, wasted_ms, key="wasted_ms")
        if thr is not None:
            fe.observe(EST_EFFECT, float(thr), key="gain_thr")
            fe.observe(EST_EFFECT, hit - float(thr), key="margin")
        if heavy_recall is not None:
            fe.observe(EST_EFFECT, float(heavy_recall), key="heavy_recall")
        if rows_cov is not None:
            fe.observe(EST_EFFECT, float(rows_cov), key="rows_cov")
        if link_busy is not None and link_busy >= 0.0:
            fe.observe(EST_EFFECT, min(1.0, float(link_busy)), key="link_busy")
        fe.count(EST_EFFECT, "sel", float(sel))
        fe.count(EST_EFFECT, "sel_hit", float(sel_hit))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _observe_gate(g: "UseGate", closed_round: bool) -> None:
    """FEATURE-EFFECT pf-copyahead: the rounds the use gate kept the copy-ahead closed, its closes / opens and the realized use (§94)."""
    if not _effect_on():
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FIXED_EFFECT, "pass_wall_ms_rows_le_512", FIXED_TARGET_MS, FIXED_TARGET_MS, lower_is_better=True,
                    cost="one router GEMM + <= half a wave of ahead copies per sampled window",
                    physics_src=f"cold bytes / {UPLINK_PHYS_GBPS:g} GB/s uplink + the dense half between the windows", verdict_fn=_fixed_verdict)
        if closed_round:
            fe.count(FIXED_EFFECT, "gate_closed_rounds", 1.0)
        elif g.use_ewma is not None:
            fe.observe(FIXED_EFFECT, float(g.use_ewma), key="use_ewma")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fixed_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    s = f.samples
    c = f.counters
    extra = (f"gbps_p50={fe.fmt(fe.pct(s.get('gbps', []), 0.5))} floor_ms_p50={fe.fmt(fe.pct(s.get('floor_ms', []), 0.5))} "
             f"pool_rows={int(c.get('pool_rows', 0))} ca_pool_hits={int(c.get('ca_pool_hits', 0))} "
             f"ca_pool_stale={int(c.get('ca_pool_stale', 0))} ca_pool_used={int(c.get('ca_pool_used', 0))} "
             f"ca_pool_hit_rate={(int(c.get('ca_pool_used', 0)) / int(c.get('pool_rows', 0))) if int(c.get('pool_rows', 0)) else 0.0:.2f} "
             f"gate_closed_rounds={int(c.get('gate_closed_rounds', 0))} use_ewma_p50={fe.fmt(fe.pct(s.get('use_ewma', []), 0.5))} "
             f"narrow_rounds={len(s.get('metric', []))} "
             f"(physics = the round's cold bytes / {UPLINK_PHYS_GBPS:g} GB/s)")
    if not s.get("metric"):
        return "OK", "no narrow round (rows <= 512) with the estimate active in the window", extra
    v, why = fe.default_verdict(f, win_s)
    return v, why, extra


def observe_fixed(wall_ms: float, tokens: int, h2d_ms: float, cold_mib: float, pool_rows: int, *,
                  pool_hits: int = 0, pool_stale: int = 0, pool_used: int = 0) -> None:
    """FEATURE-EFFECT pf-copyahead (formhp-copyahead2-1104, package F): one routed round -- the pass wall of the narrow band
    (tokens <= 512) against the Soll ``FIXED_TARGET_MS``; the round's measured busy copy rate (cold bytes / cold_h2d ms) and its
    physics floor (bytes / ``UPLINK_PHYS_GBPS``) ride as samples. P-f2 v2 (review F4): ``pool_hits`` / ``pool_stale`` = the round's
    deltas of the cold stream's ``ca_pool_hits`` / ``ca_pool_stale``; with rows pooled this round the line also carries the honest
    POOL HIT RATE ``ca_pool_hits / pool_rows`` (rows the wave took over bytes the estimate sent) -- a ``hits > 0`` at 1 % is not green.
    Guarded like every instrument: never breaks the round."""
    if not _effect_on() or int(tokens) <= 0 or int(tokens) > FIXED_BAND_ROWS or float(wall_ms) <= 0.0:
        return
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FIXED_EFFECT, "pass_wall_ms_rows_le_512", FIXED_TARGET_MS, FIXED_TARGET_MS, lower_is_better=True,
                    cost="one router GEMM + <= half a wave of ahead copies per sampled window",
                    physics_src=f"cold bytes / {UPLINK_PHYS_GBPS:g} GB/s uplink + the dense half between the windows",
                    verdict_fn=_fixed_verdict)
        fe.observe(FIXED_EFFECT, float(wall_ms))
        if h2d_ms > 0.0 and cold_mib > 0.0:
            gib = float(cold_mib) * 2**20
            fe.observe(FIXED_EFFECT, (gib / 1e9) / (float(h2d_ms) / 1000.0), key="gbps")
            fe.observe(FIXED_EFFECT, gib / (UPLINK_PHYS_GBPS * 1e9) * 1000.0, key="floor_ms")
        if pool_rows:
            fe.count(FIXED_EFFECT, "pool_rows", float(pool_rows))
        if pool_hits:
            fe.count(FIXED_EFFECT, "ca_pool_hits", float(pool_hits))
        if pool_stale:
            fe.count(FIXED_EFFECT, "ca_pool_stale", float(pool_stale))
        if pool_used:  # F4': the honest numerator -- rows of a taken entry the wave actually streamed (hits alone read ~1.0)
            fe.count(FIXED_EFFECT, "ca_pool_used", float(pool_used))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
