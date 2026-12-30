# SPDX-License-Identifier: Apache-2.0
"""Runtime-derived parameters of the decayed-LFU expert cascade (formhp-swaptune-1026).

The rule of 26.10.: every knob of the
``decayed_lfu`` swap policy is DERIVED from what this boot measures; a constant is only a NAMED SEED used until the
first measurement of that quantity exists, and the ``FORMHP-SWAP-TUNE`` line names the source of every value
(``measured`` | ``seed``).

What is measured, and what each value is derived from:

* ``t_round_s`` -- the decode window time: the median ``span_ms`` of the ``FORMHP-GRAPHCLOCK`` samples (the captured
  verify window, CUDA events) when the graph clock runs, else the median wall time between two round boundaries of the
  cascade's own ``tick``.
* ``sec_per_pair[route]`` -- staging seconds per pair, per route (host<->peer, host<->cpu, peer<->cpu): the staging
  units of every job are timed and their bytes counted per route (``bw[route] = bytes / seconds``, logged), so
  ``sec_per_pair = seconds / pairs`` of that route. The pairs of one job are admitted best gain first while their
  summed ``sec_per_pair`` fits the staging time the job's protocol leaves: ``t_round_s`` x the rounds the state machine
  stages in (one for a host<->cpu-only job: plan -> commit; two with a peer item: down, then up after the PREPARE ack).
  That is "moves per round = link bandwidth x window time / bytes per move", per route.
* ``cost_lookup_s[tier]`` -- decode time one routed lookup costs on a tier, from the graph clock: ``host_tier_ms`` / L,
  ``peer_rtt_layer_us``, ``cpu_rtt_layer_us`` (per layer), each divided by the lookups that tier served per layer and
  window over the same samples (the executor's ``tier_lookups`` deltas). The two peers serve in parallel: per-peer
  lookups = peer lookups / 2.
* ``swap_cost_s`` -- the decode time one pair costs: the commit's foreground seconds per pair + the staging's slowdown of
  the rounds it overlaps (median round time with a job in flight minus without, x busy rounds / pairs; formb20 showed
  peer_rtt 5.5 -> 7-11 ms during peer staging and door_wait up to 6 ms around host<->cpu moves).
* ``gap[route]`` -- (with the tier order of formhp-swaplfu-1026b this is an ADDITIONAL hysteresis where finite; the
  order itself is restored against one Poisson sigma of noise) how much more decayed usage the candidate needs than its victim: a move pays when the usage
  difference, in lookups/s, times the per-lookup saving ``dc = cost_lookup_s[worse] - cost_lookup_s[better]``, over the
  usage's own memory time ``tau = t_round_s / (1 - decay)``, exceeds ``swap_cost_s``. The usage counts lookups over
  exactly that memory (``du = d_rate * tau``), so ``gap = swap_cost_s / dc`` in lookups. ``dc <= 0`` (the slower tier is
  not slower) = no moves on that route. The host card's peer margin is ``gap[host<->peer]`` -- no separate number.
* ``decay`` (per round) -- from the measured stability of the heat: the raw lookup counts of the re-rank blocks are
  correlated block to block; ``rho(t, t-2) / rho(t, t-1)`` is the persistence per block with the Poisson sampling noise
  divided out (it attenuates both correlations alike), and ``decay = persistence ** (1 / rounds per block)``.
* ``waste_boost`` -- damping against measured ping-pong only: every moved expert's lookups in its new tier are counted
  until it moves again; a move that is reversed before its saving (lookups x dc) covered its half of the pair cost is
  WASTE (cost - saving). Reversing pairs need ``gap x (1 + waste / saving)`` over all moves so far: the boost is the
  measured loss ratio, 1 while nothing was wasted.
* the prefill seed: a window that alone carries more lookups than the usage's memory holds (``mean decode lookups per
  round x 1 / (1 - decay)``) is a prompt; the usage keeps the share that resembles it (cosine of the two rows, per layer)
  and adds the prompt scaled to one memory's worth of lookups.
* ``convert_batch`` -- experts per re-layout launch from the host card's free VRAM above its corridor floor
  (``corridor_floor_for_current_device``) / (3 x expert bytes: ggml in, Marlin out, one temporary); all at once on a CPU
  device.
* ``pace_s`` -- background staging per round boundary: one ``t_round_s``.

formhp-heatfix-1030 (HOSTEXP-31-8-1030, formb206: under FLLIPER_FORMHP_SWAP_HEAT_SPLIT the re-rank blocks are thin bs1 DECODE
blocks; their block-to-block correlation measures the token-scale burst of one sequence, not the expert residency: decay 0.64,
memory 2.8 rounds, cost_lookup_host 21.4 us > peer 17.3 us (an average over few host lookups incl. the host's fixed share and its
zero-copy work for CPU experts), gap_host_peer inf -> every promoted expert unmovable -> host_experts_med 31 -> 8). Master switch
FLLIPER_FORMHP_SWAP_HEATFIX, each part its own switch (environ.py):

* ``TUNE_BLOCK_MIN`` -- the decay is estimated over DECODE blocks of at least that many lookups per expert and layer (the
  re-rank blocks are pooled until then; one common mask over the three blocks of a pair). A two-timescale model of decode
  routing (a burst of a few rounds over a persistent popularity) reproduces formb206 with the old blocks (0.656 / 2.9 rounds)
  and gives the persistent component with pooled blocks (>= 0.98).
* ``TUNE_DECAY_FLOOR`` -- the measured decay never below the named seed ``seed_decay ** (1 / seed_decay_rounds)``.
* ``TUNE_MARGINAL`` -- ``cost_lookup`` for the gaps is the MARGINAL price: the FORMHP-TIER-COST fit's per-expert term (us per
  touched expert = per lookup at bs1; its fixed term is not divided by the lookups), else the mean as before; projected onto
  the tier order c_host <= c_peer <= c_cpu (the rule 5090 > 3080 > CPU); a route with dc <= 0 takes its seed gap (never inf).
* ``TUNE_JOB_FLOOR`` -- the staging overhead per pair is charged over at least ``adapt_swaps`` pairs per job: the busy rounds'
  slowdown is the price of having a job in flight, its marginal cost per pair is that over the job's capacity.
* ``PROMPT_FLOOR`` -- the prompt threshold never below the decode door's rows x top_k (``max_window_lookups``): every decode
  window fits the door (wider windows go to ``observe_prefill_row``), so a multi-seat decode window is never a prompt.

Fremdprojekte: none -- running sums, a median and a Pearson correlation (numpy). k46e: the rolling medians as a sorted mirror (stdlib
``bisect``, exact = ``np.median``); looked at: ``sortedcontainers.SortedList`` (Apache-2.0; not in the image, an O(log n) list is not
needed at <= 16384 values), the P-square quantile estimator (Jain / Chlamtac 1985; approximate -- the exact median costs one insort).
"""

from __future__ import annotations

import bisect
import dataclasses
import logging
import math
import threading
from array import array
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: formhp-peertier-1110: + "peer_peer" (two partner cards of different speed: 3080 | v100a | v100b), appended so the indices of the three old routes do not move
ROUTES = ("host_peer", "host_cpu", "peer_cpu", "peer_peer")
#: tier ROLES (0 host, 1 partner, 2 cpu) -> route (the v2 table's classes are the roles)
ROUTE_OF_CLASSES = {(0, 1): "host_peer", (0, 2): "host_cpu", (1, 2): "peer_cpu", (1, 1): "peer_peer"}


def role_of_class(cls: int, cpu_cls: int) -> Optional[int]:
    """formhp-peertier-1110: the ROLE (0 host / 1 swapping partner / 2 cpu) of an order class in a table whose CPU class is ``cpu_cls`` (2 in the v2 table, 4 in the five-class one);
    None for a STATIC partner (its class is the sentinel above every real class)."""
    c = int(cls)
    if c == 0:
        return 0
    if c == int(cpu_cls):
        return 2
    return 1 if 0 < c < int(cpu_cls) else None
#: rounds a job stages in, by protocol (state machine), not a tuning number: a host<->cpu-only job stages between its
#: plan boundary and its commit boundary; a job with a peer item stages DOWN, sends PREPARE, then stages UP after the ack
STAGING_ROUNDS_LOCAL = 1
STAGING_ROUNDS_PEER = 2

__all__ = ["ROUTES", "ROUTE_OF_CLASSES", "SwapTuner", "TuneValue", "publish_clock", "register", "unregister"]


#: formhp-hostmem-1027: the window-time histories keep the last this many samples (trimmed at twice that, amortised O(1))
HISTORY_KEEP = 8192


def _trim_history(arr) -> None:
    if len(arr) > 2 * HISTORY_KEEP:
        del arr[: len(arr) - HISTORY_KEEP]


class _SortedMirror:
    """k46e: an exact rolling median of one history (``array('d')``): the same values kept sorted (``bisect.insort``, O(log n) search +
    a memmove), rebuilt from the history after a trim (every HISTORY_KEEP rounds). ``median()`` is ``np.median`` of the history -- the
    middle value, or the mean of the two middle values for an even count -- without sorting 8192..16384 values at every read (the
    py-spy frames of ace55ab8ff: swap_cost -> staging_overhead -> np.median(_snap(_busy_dt / _idle_dt)) once a settled MOVE)."""

    __slots__ = ("vals",)

    def __init__(self) -> None:
        self.vals: list = []

    def __len__(self) -> int:
        return len(self.vals)

    def add(self, x: float) -> None:
        bisect.insort(self.vals, float(x))

    def rebuild(self, arr) -> None:
        self.vals = sorted(float(v) for v in arr)

    def median(self) -> float:
        v = self.vals
        n = len(v)
        if n % 2:
            return float(v[n // 2])
        return float((v[n // 2 - 1] + v[n // 2]) / 2.0)


def _snap(arr) -> np.ndarray:
    """formhp-tunerace-1028: a private copy of a history. ``np.frombuffer`` on the live ``array('d')`` held a buffer export
    while ``np.median`` sorted with the GIL released; the scheduler thread's ``on_tick`` append then raised ``BufferError``
    (formb163 TP0, the plan thread reads these since planasync). ``arr[:]`` copies under the GIL, no export."""
    return np.frombuffer(arr[:], dtype=np.float64)


@dataclass
class TuneValue:
    value: float
    source: str  # "measured" | "seed"

    def fmt(self) -> str:
        v = self.value
        s = "inf" if math.isinf(v) else (f"{v:.4g}")
        return f"{s}({self.source})"


def heatfix_switches() -> Dict[str, Any]:
    """formhp-heatfix-1030: the switches of the fix, read once per tuner (the prompt test runs per layer and round). The
    master FLLIPER_FORMHP_SWAP_HEATFIX=0 turns every part off (the 12725d328 form)."""
    out: Dict[str, Any] = {"block_min": 2.0, "decay_floor": True, "marginal": True, "job_floor": True, "prompt_floor": True}
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_SWAP_HEATFIX.get()):
            return {"block_min": 0.0, "decay_floor": False, "marginal": False, "job_floor": False, "prompt_floor": False}
        out = {"block_min": max(0.0, float(envs.FLLIPER_FORMHP_SWAP_TUNE_BLOCK_MIN.get())),
               "decay_floor": bool(envs.FLLIPER_FORMHP_SWAP_TUNE_DECAY_FLOOR.get()),
               "marginal": bool(envs.FLLIPER_FORMHP_SWAP_TUNE_MARGINAL.get()),
               "job_floor": bool(envs.FLLIPER_FORMHP_SWAP_TUNE_JOB_FLOOR.get()),
               "prompt_floor": bool(envs.FLLIPER_FORMHP_SWAP_PROMPT_FLOOR.get())}
    except Exception:  # noqa: BLE001 -- no registry (unit context): the defaults (on)
        pass
    return out


def tier_cost_marginal() -> Optional[Dict[int, Tuple[float, str]]]:
    return _feed_memo("tier_cost_marginal", _tier_cost_marginal)


def _tier_cost_marginal() -> Optional[Dict[int, Tuple[float, str]]]:
    """formhp-heatfix-1030: ``{class: (seconds per touched expert, 'fit'|'kept')}`` from the live FORMHP-TIER-COST recorder
    (this boot's NNLS fit, else the store entry it started from); None when no recorder is armed or a tier has no positive
    per-expert term. formhp-tiercost-class-1107: through :meth:`TierCostRecorder.marginals` (the same numbers; the class fits come from there
    too -- a young fit's uncertainty is judged by its standard error in ``SwapTuner._resolved_gap``, not by dropping it)."""
    try:
        from flliper.srt import formhp_tier_cost as tc

        rec = tc.active()
        if rec is None:
            return None
        m = rec.marginals()
        out: Dict[int, Tuple[float, str]] = {}
        for c, t in enumerate(tc.TIERS):
            if t not in m:
                return None
            out[c] = (float(m[t][0]) * 1e-6, "fit" if m[t][2] == "young" else m[t][2])
        return out
    except Exception:  # noqa: BLE001 -- an instrument feed
        return None


#: formhp-tiercost-class-1107: the two-sided 95 % t quantile at ``df`` degrees of freedom (review F3: with a handful of lines the standard error
#: itself is unsure -- n = 3 lines is df 1, where the quantile is 12.7, not 2). A table, the next lower row for an in-between df; 1.96 beyond.
_T95 = ((1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (6, 2.447), (7, 2.365), (8, 2.306), (9, 2.262), (10, 2.228),
        (12, 2.179), (15, 2.131), (20, 2.086), (30, 2.042), (60, 2.000), (120, 1.980))


def t_quantile(df: Optional[float]) -> float:
    """Two-sided 95 % t quantile for ``df`` degrees of freedom (None / huge -> the normal 1.96). Conservative between table rows."""
    if df is None or not (df >= 1.0):
        return _T95[0][1] if df is not None else 1.96
    q = 1.96
    for d, v in _T95:
        if df >= d:
            q = v
    return q


#: the confidence a price difference between two classes must reach to count as RESOLVED (95 % two-sided, the t quantile above); it is not a
#: tuning knob of the planner
RESOLVE_CONF = 0.95
RESOLVE_SIGMA = 1.96   # the asymptote of :func:`t_quantile`, for the texts


@dataclass
class PartnerGap:
    """One partner tier's host_peer route price (formhp-tiercost-class-1107): ``gap`` lookups a pair must win to repay its cost, from the
    tier's CLASS per-expert cost against the host's; ``state`` = ``resolved`` (the difference reaches the 95 % band: gap = swap cost / dc), ``floor``
    (inside the band: the band's edge stands in for dc -- the gap is then a LOWER bound of the true gap, because the true saving per lookup is at most
    that edge; it GROWS with sqrt(lines) while the difference stays unresolved), ``upper`` (the class is known by its one-sided 95 % bound b_ub only:
    the gap is a LOWER bound and drives no promotion to the host), ``prior`` (a NAMED seed price), ``seed`` (no pair cost / no standard error / young
    fit / no positive difference: the old threshold stays). ``df`` = lines - 2 of the weaker fit. ``unit`` is always ``lookup`` now."""

    tier: int
    cls: str
    c_us: float
    host_us: float
    dc_us: float
    se_us: Optional[float]
    gap: "TuneValue"
    state: str
    src: str
    df: Optional[float] = None
    gap_pre: float = float("nan")   # the gap BEFORE the prefill part: what the reversal protection reads (a gap that fell to 0 would protect nothing)
    prefill_sub: float = 0.0   # lookups the gap LOSES to the measured prefill price of the seat (formhp-classcost-lookup-1107): moving a hot expert off a seat that takes many prefill rows frees them
    unit: str = "lookup"   # c_us / host_us / dc_us are us PER LOOKUP (formhp-classcost-lookup-1107): ONE unit for every row


#: formhp-classcost-lookup-1107: how a class without this boot's evidence is priced PER LOOKUP -- by name, never by another class's fit
SEED_PRICE_NOTE = "seed(initial constant {boot}: {per:g} us/lookup)"


def partner_marginals() -> Optional[Dict[str, Any]]:
    return _feed_memo("partner_marginals", _partner_marginals)


def _partner_marginals() -> Optional[Dict[str, Any]]:
    """formhp-classcost-lookup-1107: the partner classes priced in ONE unit, us per LOOKUP (the unit of the heat ``u`` the plan compares gap and margin
    against: ``plan_lfu_layer`` ranks every partner tier in one list by ``u - margin``; the V100 seats are bound by their lookups, a per-touched-expert
    fit hardly sees the slope: 230v7c x16 1.98 +- 27.7 us/expert). ``{'host': (us, se, src, df), 'ref': row-of-the-reference-class-or-None,
    'tiers': {tier: (class, us, se, src, df, host, unit)}, 'unit': 'lookup'}`` or None without a recorder / a multi-class form / the host's per-lookup
    price. Source / state of a class, by precedence: ``fit`` (point + se) / ``upper`` (the one-sided 95 % bound b_ub of an (almost) all-censored class)
    > ``kept`` / ``kept-upper`` (the previous boot) > the NAMED seed (:func:`formhp_class_cost.initial_cost`, ``seed(...)``, state prior; no se) --
    NEVER another class's fit (230v7c: the x4 was lent the 3080 fit as ``ref:fit`` and sat at gap 1659). A class with none of these is absent (its tier
    keeps the scalar margin). The plan's A1 floor applies (a slow-link class costs at least the same kernel on the fast link per unit)."""
    try:
        from flliper.srt import formhp_class_cost as cc
        from flliper.srt import formhp_tier_cost as tc

        rec = tc.active()
        if rec is None or not rec.multi_class:
            return None
        m = rec.lookup_marginals()
        if "host" not in m or m["host"][2] == "young":
            return None
        by: Dict[str, Any] = {}
        info: Dict[str, Tuple[Optional[float], str, Optional[float]]] = {}
        for c in rec.class_order:
            v = m.get(c)
            if v is not None and v[2] != "young":
                by[c] = cc.ClassCost(c, 0.0, v[0], "lookups", 0.0, v[2], "upper" if "upper" in v[2] else "measured")   # review B3: a ceiling is not floored against
                info[c] = (v[1], v[2], v[3])
                continue
            init = cc.initial_cost(c)
            if init is not None:
                by[c] = cc.ClassCost(c, 0.0, init.per_us, "lookups", 0.0, "seed", "initial")
                info[c] = (None, SEED_PRICE_NOTE.format(boot=cc.SEED_BOOT.split(" (")[0], per=init.per_us) + ("+young" if v is not None else ""), None)
        if not by:
            return None
        floors = cc.apply_floor(by, rec.class_rank)
        h = tuple(m["host"])
        tiers: Dict[int, Tuple[Any, ...]] = {}
        for t, c in sorted(rec.peer_classes.items()):
            if c in by:
                se, src, df = info[c]
                to = cc.floored_to(floors, c)
                if to is not None:   # raised to a faster class: it carries that class's standard error and says so
                    base = info.get(to, (se, src, df))
                    se, df, src = base[0], base[2], f"{src}+floor: raised to {to}"
                tiers[int(t)] = (c, float(by[c].per_us), se, src, df, h, "lookup")
        ref = tiers.get(next((int(t) for t, c in sorted(rec.peer_classes.items()) if c == rec.class_order[0]), -1))
        return {"host": h, "ref": ref[1:5] if ref else None, "tiers": tiers, "unit": "lookup", "rank": rec.class_rank}
    except Exception:  # noqa: BLE001 -- an instrument feed
        return None


#: k46e: the tuner's own feeds -- only with these is the memo's external key known (a test's stub is computed at every call)
_TIER_COST_MARGINAL = tier_cost_marginal
_PARTNER_MARGINALS = partner_marginals


class _NoLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return False


_NO_LOCK = _NoLock()
_TC: list = [None]   # the tier-cost module, imported at the first external key (it imports this module)
#: k46e: the price computation in progress on this thread -- ``(tuner, external key)``: its nested reads (``tier_costs`` inside
#: ``gap``, the feeds) take that key instead of reading the recorder again, the feeds are memoised under it
_CTX = threading.local()
_FEED_MEMO: Dict[str, Tuple[Any, Any]] = {}


def _feed_memo(name: str, fn: Callable[[], Any]) -> Any:
    """A feed of the tuner (``tier_cost_marginal`` / ``partner_marginals``: functions of the armed recorder's data only) once per
    recorder key -- inside a tuner's price computation (its key is known); every call elsewhere (a log line, a test), as before."""
    cur = getattr(_CTX, "cur", None)
    key = cur[1] if cur is not None else None
    if key is None:
        return fn()
    hit = _FEED_MEMO.get(name)
    if hit is not None and hit[0] == key:
        return hit[1]
    val = fn()
    _FEED_MEMO[name] = (key, val)
    return val


class _ExtContext:
    """``with tuner.ext_context(ext):`` -- the computation in progress on this thread prices under ``ext`` and the tuner's
    :meth:`SwapTuner.memo_key` ``own`` of it (read once per computation)."""

    __slots__ = ("cur", "prev")

    def __init__(self, tuner: Any, ext: Any, own: Any) -> None:
        self.cur = (tuner, ext, own)
        self.prev = None

    def __enter__(self) -> None:
        self.prev = getattr(_CTX, "cur", None)
        _CTX.cur = self.cur

    def __exit__(self, *exc: Any) -> bool:
        _CTX.cur = self.prev
        return False


def _tier_order(c: Dict[int, float]) -> Dict[int, float]:
    """Isotonic (pool-adjacent-violators, equal weights) projection onto c[0] <= c[1] <= c[2] -- the rule 5090 > 3080 >
    CPU as an invariant of the prices. Only the classes present take part."""
    keys = [k for k in (0, 1, 2) if c.get(k) is not None]
    blocks = [[c[k], 1, [k]] for k in keys]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            n = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / n, n, a[2] + b[2]]
            del blocks[i + 1]
            i = max(0, i - 1)
        else:
            i += 1
    out = dict(c)
    for v, _n, ks in blocks:
        for k in ks:
            out[k] = v
    return out


# -- the graph clock -> tuner bus (the clock lives in the graph wiring, the tuner in the cascade) ---------------------
_TUNERS: list = []


def register(t: "SwapTuner") -> None:
    if t not in _TUNERS:
        _TUNERS.append(t)


def unregister(t: "SwapTuner") -> None:
    if t in _TUNERS:
        _TUNERS.remove(t)


def publish_clock(rec: Mapping[str, float]) -> None:
    """Called by ``FormhpGraphClock`` with the medians of one line (``span_ms``, ``host_tier_ms``,
    ``peer_rtt_layer_us``, ``cpu_rtt_layer_us``, ``layers``). Never raises."""
    for t in list(_TUNERS):
        try:
            t.on_clock(rec)
        except Exception as exc:  # noqa: BLE001 -- an instrument feed, never a gate
            logger.debug("FORMHP-SWAP-TUNE clock feed failed: %s", exc)


def _route_on() -> bool:
    """FLLIPER_FORMHP_SWAP_GAP_ROUTE (the cascade's brake for the measured route gaps); True where the cascade module is not importable."""
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import _gap_route_on

        return bool(_gap_route_on())
    except Exception:  # noqa: BLE001
        return True


class SwapTuner:
    """The measurements and the derived values (see module docstring). Seeds come from ``CascadeSettings.seed_*``."""

    # formhp-heatfix-1030: class defaults = every part OFF (an instance built without __init__, e.g. formhp-tunerace's
    # SwapTuner.__new__, keeps the 12725d328 form); __init__ sets the instance's own values from the switches
    fix: Mapping[str, Any] = MappingProxyType({})
    _pend: Optional[np.ndarray] = None
    _pend_rounds = 0
    pooled_blocks = 0
    commit_jobs = 0
    max_window_lookups: Optional[float] = None
    marginal_fn: Optional[Callable[[], Optional[Dict[int, Tuple[float, str]]]]] = None
    partner_fn: Optional[Callable[[], Optional[Dict[str, Any]]]] = None
    #: k46e: the histories' sorted mirrors (``_median``); None for an instance built without __init__ (np.median then)
    _med: Optional[Dict[str, _SortedMirror]] = None

    def __init__(self, settings: Any, *, layers: int, lookups_fn: Optional[Callable[[], Mapping[int, int]]] = None,
                 tier_class: Optional[Mapping[int, int]] = None, device: Any = None, expert_bytes: int = 0,
                 top_k: int = 8):
        self.s = settings
        self.L = int(layers)
        self.lookups_fn = lookups_fn
        self.tier_class = dict(tier_class) if tier_class is not None else {0: 0, 1: 1, 2: 1, 3: 2}
        self.device = device
        self.expert_bytes = int(expert_bytes)
        self.top_k = max(1, int(top_k))
        # window time
        self._tick_dt = array("d")
        self._busy_dt = array("d")
        self._idle_dt = array("d")
        self._busy_prev = False
        self.busy_rounds = 0
        self.idle_rounds = 0   # formhp-ladder-1109 L3: the rounds without a swap job in flight (the denominator side of ``staging_overhead``)
        self._t_last_tick: Optional[float] = None
        self._spans = array("d")
        # per route staging
        self.r_bytes = {r: 0 for r in ROUTES}
        self.r_sec = {r: 0.0 for r in ROUTES}
        self.r_pairs = {r: 0 for r in ROUTES}
        # commit (foreground) cost
        self.commit_s = 0.0
        self.commit_pairs = 0
        # per-lookup tier costs: sums of (cost per layer-window) and (lookups per layer-window) over clock samples
        self._lk_prev: Optional[Tuple[Dict[int, int], int]] = None
        self.rounds = 0
        self.c_sum = {0: 0.0, 1: 0.0, 2: 0.0}
        self.n_sum = {0: 0.0, 1: 0.0, 2: 0.0}
        self.clock_samples = 0
        # heat stability (blocks of raw counts between re-ranks)
        self._blocks: list = []
        self.rho1_sum = 0.0
        self.rho2_sum = 0.0
        self.rho_n = 0
        self.block_rounds_sum = 0
        self.blocks_n = 0
        # decode lookups per round (for the prefill seed)
        self.decode_lookups = 0.0
        self.decode_windows = 0
        # ping-pong waste
        self.waste_s = 0.0
        self.saved_s = 0.0
        self.reversed_moves = 0
        # formhp-heatfix-1030
        self.fix = heatfix_switches()
        self._pend: Optional[np.ndarray] = None  # re-rank blocks pooled until a decode block holds block_min lookups/expert
        self._pend_rounds = 0
        self.pooled_blocks = 0  # re-rank blocks pooled into the committed decode blocks
        self.commit_jobs = 0
        #: the decode door's lookups per layer window (rows x top_k), set by the wiring; None = no prompt floor known
        self.max_window_lookups: Optional[float] = None
        #: ``() -> {class: (s per lookup, source)}`` of the marginal prices; default the live FORMHP-TIER-COST recorder
        self.marginal_fn = tier_cost_marginal
        #: formhp-tiercost-class-1107: ``() -> partner_marginals()`` shape; default the live recorder's class fits
        self.partner_fn = partner_marginals
        self._med = {"tick": _SortedMirror(), "busy": _SortedMirror(), "idle": _SortedMirror(), "spans": _SortedMirror()}
        self._med_lock = threading.Lock()
        register(self)

    def __getstate__(self) -> Dict[str, Any]:
        """k46e: a copy (``copy.deepcopy`` of an executor in the tests, a pickle) without the histories' lock (it cannot be copied; the copy
        gets its own) and without the memo (its keys hold the armed recorder: the copy prices afresh)."""
        st = self.__dict__.copy()
        st.pop("_med_lock", None)
        st.pop("_memo_d", None)
        return st

    def __setstate__(self, st: Dict[str, Any]) -> None:
        self.__dict__.update(st)
        if self.__dict__.get("_med") is not None:
            self._med_lock = threading.Lock()

    # -- feeds ------------------------------------------------------------------------------------------------------
    def on_tick(self, now: float, busy: bool = False) -> None:
        """A round boundary; ``busy`` = a swap job was in flight during the round that just ended (its staging DMAs,
        conversions and the commit compete with decode: formb20 read peer_rtt 5.5 -> 7-11 ms during peer staging and
        door_wait up to 6 ms around host<->cpu moves). The window time of busy rounds against idle ones is the decode
        price of the staging, charged to the pairs (``swap_cost``)."""
        self.rounds += 1
        if self._t_last_tick is not None:
            dt = max(0.0, now - self._t_last_tick)
            with self._hist_lock():
                self._tick_dt.append(dt)
                (self._busy_dt if self._busy_prev else self._idle_dt).append(dt)
                # formhp-hostmem-1027: rolling windows -- every round appended 8 B to two histories for the whole boot and each
                # median sorted ALL of it (the medians now read the last HISTORY_KEEP rounds)
                for arr in (self._tick_dt, self._busy_dt, self._idle_dt):
                    _trim_history(arr)
                self._mirror("tick", self._tick_dt, dt)
                self._mirror("busy" if self._busy_prev else "idle", self._busy_dt if self._busy_prev else self._idle_dt, dt)
            if self._busy_prev:
                self.busy_rounds += 1
            else:
                self.idle_rounds += 1
        self._t_last_tick = now
        self._busy_prev = bool(busy)

    def on_clock(self, rec: Mapping[str, float]) -> None:
        span = rec.get("span_ms")
        if span is not None and span > 0:
            with self._hist_lock():
                self._spans.append(float(span) / 1e3)
                _trim_history(self._spans)
                self._mirror("spans", self._spans, float(span) / 1e3)
        if self.lookups_fn is None:
            return
        now = (dict(self.lookups_fn()), self.rounds)
        prev, self._lk_prev = self._lk_prev, now
        if prev is None:
            return
        d_rounds = now[1] - prev[1]
        if d_rounds <= 0:
            return
        per_cls = {0: 0.0, 1: 0.0, 2: 0.0}
        cpu_c = int(self.tier_class.get(3, 2))   # formhp-peertier-1110: the class of the CPU tier (2 in the v2 table, 4 in the five-class one)
        for t, n in now[0].items():
            c = self.tier_class.get(int(t))
            c = role_of_class(c, cpu_c) if c is not None else None   # the ROLE: every partner class feeds the one 'peer' cost term
            if c is not None and c in per_cls:   # formhp-p1cascade-1107: a STATIC_CLASS partner has no cost term -- it raised KeyError
                per_cls[c] += float(n - prev[0].get(t, 0))   # here and the clock feed died silently (debug line) in every 5-card boot
        lw = float(d_rounds * self.L)  # layer-windows in the interval
        n_swapping = max(1, sum(1 for t_, c_ in self.tier_class.items() if int(t_) != 3 and role_of_class(c_, cpu_c) == 1))   # the swapping partners (2 on the v2 pair)
        n_host, n_peer, n_cpu = per_cls[0] / lw, per_cls[1] / lw / float(n_swapping), per_cls[2] / lw
        terms = ((0, rec.get("host_tier_ms"), 1e-3 / max(self.L, 1), n_host),
                 (1, rec.get("peer_rtt_layer_us"), 1e-6, n_peer),
                 (2, rec.get("cpu_rtt_layer_us"), 1e-6, n_cpu))
        for c, v, unit, n in terms:
            if v is None or n <= 0:
                continue
            self.c_sum[c] += float(v) * unit
            self.n_sum[c] += n
        self.clock_samples += 1

    def on_unit(self, route: str, nbytes: int, seconds: float, pairs: float) -> None:
        self.r_bytes[route] += int(nbytes)
        self.r_sec[route] += float(seconds)
        self.r_pairs[route] += float(pairs)

    def on_commit(self, pairs: int, seconds: float) -> None:
        if pairs > 0:
            self.commit_pairs += int(pairs)
            self.commit_s += float(seconds)
            self.commit_jobs += 1

    def on_window(self, lookups: float, is_seed: bool) -> None:
        if not is_seed:
            self.decode_lookups += float(lookups)
            self.decode_windows += 1

    def block_min_lookups(self, counts: np.ndarray) -> float:
        """formhp-heatfix-1030: lookups per layer a decode block needs (``block_min`` x experts per layer); 0 = off."""
        bm = float(self.fix.get("block_min", 0.0))
        if bm <= 0:
            return 0.0
        a = np.asarray(counts)
        e = int(a.shape[-1]) if a.ndim >= 2 else int(a.size) // max(self.L, 1)
        return bm * float(max(e, 1))

    def on_block(self, counts: np.ndarray, rounds: int) -> None:
        """Raw lookup counts ``[L, E]`` accumulated since the previous re-rank (a block of ``rounds`` rounds).
        formhp-heatfix-1030 (TUNE_BLOCK_MIN): pooled until the block holds ``block_min_lookups`` per layer."""
        if rounds <= 0 or not np.any(counts):
            return
        need = self.block_min_lookups(counts)
        if need <= 0:
            self._commit_block(np.asarray(counts, np.float64).reshape(-1).copy(), int(rounds), common=False)
            return
        c = np.asarray(counts, np.float64).reshape(-1)
        self._pend = c.copy() if self._pend is None or self._pend.shape != c.shape else self._pend + c
        self._pend_rounds += int(rounds)
        self.pooled_blocks += 1
        if float(self._pend.sum()) / max(self.L, 1) >= need:
            b, r = self._pend, self._pend_rounds
            self._pend, self._pend_rounds = None, 0
            self._commit_block(b, r, common=True)

    def _commit_block(self, b: np.ndarray, rounds: int, common: bool) -> None:
        self._blocks.append(b)
        self.block_rounds_sum += int(rounds)
        self.blocks_n += 1
        if len(self._blocks) > 3:
            self._blocks.pop(0)
        if len(self._blocks) == 3:
            b2, b1, b0 = self._blocks
            if common:  # formhp-heatfix-1030: one mask for both correlations (the per-pair masks biased the ratio)
                m = (b0 > 0) | (b1 > 0) | (b2 > 0)
                r1, r2 = _pearson(b0, b1, m), _pearson(b0, b2, m)
            else:
                r1, r2 = _pearson(b0, b1), _pearson(b0, b2)
            if r1 is not None and r2 is not None and r1 > 0:
                self.rho1_sum += r1
                self.rho2_sum += r2
                self.rho_n += 1

    def on_move_settled(self, saving_s: float, half_cost_s: float, reversed_early: bool) -> None:
        """A moved expert moved again: what its move saved, its half of the pair cost, and whether it went back
        before the saving covered that cost."""
        self.saved_s += max(0.0, saving_s)
        if reversed_early:
            self.reversed_moves += 1
            self.waste_s += max(0.0, half_cost_s - max(0.0, saving_s))

    # -- derived values ------------------------------------------------------------------------------------------------
    # -- k46e: the rolling medians and the memo ---------------------------------------------------------------------
    def _hist_lock(self) -> Any:
        """The lock of the histories and their mirrors (the scheduler thread appends, the plan / exchange threads read the
        medians); an instance built without __init__ has none -- a no-op context then (its medians take the np.median path)."""
        lk = self.__dict__.get("_med_lock")
        return lk if lk is not None else _NO_LOCK

    def _mirror(self, which: str, arr, x: float) -> None:
        """Keep the sorted mirror of ``arr`` in step after ``x`` was appended (and ``arr`` maybe trimmed): one insort, a rebuild
        when the lengths disagree (a trim, or a history filled some other way). Under :meth:`_hist_lock`."""
        med = self._med
        if med is None:
            return
        m = med[which]
        if len(m) + 1 == len(arr):
            m.add(x)
        else:
            m.rebuild(arr)

    def _median(self, which: str, arr) -> float:
        """``np.median`` of the history ``arr`` -- the middle of its sorted mirror (rebuilt when its length is not the history's:
        a history filled directly), or, for an instance without mirrors, the old path."""
        med = self._med
        if med is None:
            return float(np.median(_snap(arr)))
        with self._hist_lock():
            m = med[which]
            if len(m) != len(arr):
                m.rebuild(arr)
            return m.median()

    def memo_key(self, ext: Any) -> Optional[Tuple[Any, ...]]:
        """The dependency key of a derived price (k46e point 4):
        everything the memoised prices read inside the tuner -- the switches (``fix``, tests set them in place), the commit sums,
        the round counters and the histories' lengths (a history changes only by an append in ``on_tick`` / ``on_clock``, which
        moves ``rounds`` / its length, or by a trim inside the same call), the per-tier clock sums, the decay sums, the settings
        object -- and ``ext`` (the external sources, :meth:`_ext_key`). None when ``ext`` is None (a feed this module does not
        know). The feeds move it once a round; the settle / plan / scan read the prices many times a round."""
        if ext is None:
            return None
        return (tuple(self.fix.items()), self.commit_pairs, self.commit_s, self.commit_jobs, self.busy_rounds,
                self.idle_rounds, self.rounds, len(self._busy_dt), len(self._idle_dt), len(self._spans), len(self._tick_dt),
                tuple(self.c_sum.values()), tuple(self.n_sum.values()), self.rho1_sum, self.rho2_sum, self.rho_n, self.blocks_n,
                self.block_rounds_sum, self.s, ext)

    def _memo(self, name: str, key: Any, fn: Callable[[], Any], extra: Any = None) -> Any:
        """The derived value ``name`` computed once per :meth:`memo_key` of ``key`` (the external sources) and ``extra`` (a switch of
        this value alone). ``key`` None = a feed this module does not know (a test's stub): computed at every call, as before. The
        computation runs under ``key`` (:class:`_ExtContext`): its nested reads take it."""
        if key is None:
            return fn()
        cur = getattr(_CTX, "cur", None)
        own = cur[2] if cur is not None and cur[0] is self and cur[1] is key else self.memo_key(key)
        full = own if extra is None else (own, extra)
        memo = self.__dict__.get("_memo_d")
        if memo is None:
            memo = self.__dict__["_memo_d"] = {}
        hit = memo.get(name)
        if hit is not None and hit[0] == full:
            return hit[1]
        with _ExtContext(self, key, own):
            val = fn()
        memo[name] = (full, val)
        return val

    def ext_context(self, ext: Any, own: Any = None) -> Any:
        """The cascade's gaps price four routes under ONE external key (:meth:`_ext_key` read once) and one :meth:`memo_key`."""
        if ext is None:
            return _NO_LOCK
        return _ExtContext(self, ext, own if own is not None else self.memo_key(ext))

    def _ext_key(self) -> Optional[Tuple[Any, ...]]:
        """What the marginal prices read outside the tuner: the armed FORMHP-TIER-COST recorder (the object -- a re-armed one is
        another key) and its data key (:meth:`TierCostRecorder.data_key`: the fits' point counts, the lookup table's reference,
        ...). None when a feed is not this module's own (``marginal_fn`` / ``partner_fn`` replaced): no memo then."""
        if self.marginal_fn is not _TIER_COST_MARGINAL or self.partner_fn is not _PARTNER_MARGINALS:
            return None
        cur = getattr(_CTX, "cur", None)
        if cur is not None and cur[0] is self and cur[1] is not None:
            return cur[1]   # a nested read of the computation in progress: its key (one recorder read per computation)
        try:
            tc = _TC[0]
            if tc is None:
                from flliper.srt import formhp_tier_cost as tc

                _TC[0] = tc
            rec = tc.active()
            return (rec, rec.data_key() if rec is not None else None)
        except Exception:  # noqa: BLE001 -- no recorder module / an older recorder: no memo
            return None

    def t_round(self) -> TuneValue:
        if len(self._spans):
            return TuneValue(self._median("spans", self._spans), "measured")
        if len(self._tick_dt):
            return TuneValue(self._median("tick", self._tick_dt), "measured")
        return TuneValue(float(self.s.seed_round_s), "seed")

    def bw(self, route: str) -> TuneValue:
        if self.r_sec[route] > 0 and self.r_bytes[route] > 0:
            return TuneValue(self.r_bytes[route] / self.r_sec[route], "measured")
        return TuneValue(float("nan"), "seed")

    def sec_per_pair(self, route: str) -> TuneValue:
        if self.r_pairs[route] > 0 and self.r_sec[route] > 0:
            return TuneValue(self.r_sec[route] / self.r_pairs[route], "measured")
        # seed: the seed pair count fills the staging rounds of a peer job
        t = self.t_round()
        return TuneValue(t.value * STAGING_ROUNDS_PEER / max(1.0, float(self.s.seed_pairs_per_job)), "seed")

    def budget_s(self, with_peer: bool) -> float:
        return self.t_round().value * (STAGING_ROUNDS_PEER if with_peer else STAGING_ROUNDS_LOCAL)

    def cost_lookup(self, cls: int) -> Optional[float]:
        """The MEAN per-lookup cost of a tier (graph clock / lookups; logged as ``cost_lookup_*_us``)."""
        if self.n_sum[cls] > 0:
            return self.c_sum[cls] / self.n_sum[cls]
        return None

    def tier_costs(self) -> Tuple[Dict[int, Optional[float]], str]:
        c, src = self._memo("tier_costs", self._ext_key(), self._tier_costs)
        return dict(c), src

    def _tier_costs(self) -> Tuple[Dict[int, Optional[float]], str]:
        """formhp-heatfix-1030: the per-lookup prices the gaps use, and their source. TUNE_MARGINAL off: the means
        (``cost_lookup``, the old form). On: the FORMHP-TIER-COST fit's per-expert terms ('fit'/'kept'), else the means
        ('mean'), both projected onto c_host <= c_peer <= c_cpu."""
        mean = {c: self.cost_lookup(c) for c in (0, 1, 2)}
        if not self.fix.get("marginal"):
            return mean, "mean"
        got = None
        try:
            got = self.marginal_fn() if self.marginal_fn is not None else None
        except Exception:  # noqa: BLE001 -- an instrument feed
            got = None
        if got and all(c in got for c in (0, 1, 2)):
            src = "fit" if all(got[c][1] == "fit" for c in (0, 1, 2)) else "kept"
            return _tier_order({c: float(got[c][0]) for c in (0, 1, 2)}), src
        return _tier_order(mean), "mean"

    def staging_overhead(self) -> Optional[float]:
        """Decode seconds per pair the staging costs beside the commit: (median busy round - median idle round) x busy
        rounds / pairs committed. ``None`` until both kinds of round were seen. formhp-heatfix-1030 (TUNE_JOB_FLOOR): over
        at least ``adapt_swaps`` pairs per committed job (formb206: 1-6 pair jobs made swap_cost 20-30x)."""
        if not len(self._busy_dt) or not len(self._idle_dt) or self.commit_pairs <= 0:
            return None
        mb = self._median("busy", self._busy_dt)
        mi = self._median("idle", self._idle_dt)
        den = float(self.commit_pairs)
        if self.fix.get("job_floor"):
            den = max(den, float(self.commit_jobs) * float(max(1, int(getattr(self.s, "adapt_swaps", 1) or 1))))
        return max(0.0, mb - mi) * self.busy_rounds / den

    def round_medians(self) -> Tuple[Optional[float], Optional[float]]:
        """formhp-swapbw-1026: median window time (s) of rounds WITH a swap job in flight and WITHOUT -- the stall the
        staging costs decode, per window (instrument; ``staging_overhead`` charges it to the pairs)."""
        b = self._median("busy", self._busy_dt) if len(self._busy_dt) else None
        i = self._median("idle", self._idle_dt) if len(self._idle_dt) else None
        return b, i

    def swap_cost(self) -> TuneValue:
        cur = getattr(_CTX, "cur", None)
        if cur is not None and cur[0] is self:   # k46e: inside a price computation (a gap reads it per route) once under its key
            v = self._memo("swap_cost", cur[1], self._swap_cost)
            return TuneValue(v.value, v.source)
        return self._swap_cost()

    def _swap_cost(self) -> TuneValue:
        """Decode seconds one pair costs: the commit's foreground seconds per pair + the staging's measured slowdown of
        the rounds it overlaps (``staging_overhead``)."""
        if self.commit_pairs > 0:
            ov = self.staging_overhead()
            return TuneValue(self.commit_s / self.commit_pairs + (ov or 0.0), "measured")
        return TuneValue(float("nan"), "seed")

    def _resolved_gap(self, h: Tuple[Any, ...], c: Tuple[Any, ...]) -> Tuple[TuneValue, str, float]:
        """formhp-tiercost-class-1107: the host_peer gap from the pair cost and a class's price difference, the difference judged against its
        standard error. ``h`` / ``c`` = ``(per-expert us, se, source, df)`` of the host / the class. ``dc`` inside the 95 % band (``t_quantile(df)``
        x the combined se, df of the weaker fit = lines - 2) -> ``floor``: dc stands at the band's edge, so the gap is a LOWER bound of the true
        gap (the true saving per lookup is at most that edge) that GROWS with sqrt(lines) while the difference stays unresolved (se falls as 1/sqrt);
        ``dc`` at or beyond it -> ``resolved`` (gap = swap cost / dc). ``upper`` = a class known by its one-sided bound only (see below). A young fit (below the stored entry's evidence), no standard error and
        no positive difference, or no pair cost -> ``seed`` (the old threshold; a stored number with a positive difference prices as before).
        Cause of 230v6b's flicker: the host (n=3..8 points) and the 3080 class per-expert costs are the same within noise (1.0-2.7 against
        0.7-2.1 us); the old isotonic pooling made the difference EXACTLY 0 (seed 11.5 -> fallback 3.0, margin -6.4..-44.5) on 10 of 12 lines and
        a noise-sized positive one (0.1 us -> gap 584, 38764, 160239) on the rest."""
        sc = self.swap_cost()
        dc = (float(c[0]) - float(h[0])) * 1e-6
        if sc.source != "measured" or "young" in str(h[2]) or "young" in str(c[2]):
            return TuneValue(float("nan"), "seed"), "seed", dc
        if "upper" in str(c[2]):
            # formhp-classcost-lookup-1107: b_ub is only a CEILING of the class's per-lookup cost (nearly every leg censored: the class is hidden behind
            # the 5090's own wait) -> the saving of a move off it is at most b_ub - host, the gap from it a LOWER bound; state ``upper``. No
            # cost-driven promotion to the host from it (the cascade keeps its scalar margin): a promotion saves nothing on the critical path.
            return (TuneValue(sc.value / dc, "measured") if dc > 0.0 else TuneValue(float("nan"), "seed")), "upper", dc
        if h[1] is not None and c[1] is not None:
            dfs = [d for d in (h[3], c[3]) if d is not None]
            lim = t_quantile(min(dfs) if dfs else None) * math.hypot(float(h[1]), float(c[1])) * 1e-6
            if lim > 0.0:
                eff = max(dc, lim)
                return TuneValue(sc.value / eff, "measured"), ("resolved" if dc >= lim else "floor"), dc
        if dc > 0.0:   # a stored number or a NAMED seed price (no standard error): the gap is sized by it, labelled ``prior`` for a seed
            return TuneValue(sc.value / dc, "measured"), ("prior" if str(c[2]).startswith("seed") else "resolved"), dc
        return TuneValue(float(getattr(self.s, "seed_gap_host_peer")), "seed"), "seed", dc

    def _prefill_terms(self) -> Dict[str, Dict[str, float]]:
        """The measured prefill price per compact class (:func:`formhp_class_cost.live_prefill_terms`), ``{}`` without a clock; the layers of the tuner."""
        try:
            from flliper.srt import formhp_class_cost as cc

            fn = getattr(self, "prefill_terms_fn", None)
            return (fn() if callable(fn) else cc.live_prefill_terms(self.L)) or {}
        except Exception:  # noqa: BLE001 -- an instrument feed
            return {}

    def partner_gaps(self) -> Dict[int, PartnerGap]:
        ext = self._ext_key()
        if ext is not None and "prefill_terms_fn" not in self.__dict__:
            ext = (ext, self._prefill_terms())   # the clock's dict, swapped by reference at every fit: the object is the key
        else:
            ext = None
        got = self._memo("partner_gaps", ext, self._partner_gaps)
        return {t: dataclasses.replace(g, gap=TuneValue(g.gap.value, g.gap.source)) for t, g in got.items()}

    def _partner_gaps(self) -> Dict[int, PartnerGap]:
        """formhp-tiercost-class-1107: the host_peer route per PARTNER TIER, priced with the tier's own card class (3080 / V100 x16 / V100 x4:
        kernel and the put over its link are in the class's fit). {} without class fits (the three-card form keeps the one route)."""
        if not self.fix.get("marginal") or self.partner_fn is None:
            return {}
        try:
            pm = self.partner_fn()
        except Exception:  # noqa: BLE001 -- an instrument feed
            pm = None
        if not pm or not pm.get("tiers"):
            return {}
        out: Dict[int, PartnerGap] = {}
        pterms = self._prefill_terms()   # ONCE per call, outside the loop (review A5: a reference, O(1) -- the clock's side thread computed it)
        memr = float(self.memory_rounds()) if pterms else 0.0
        for t, row in pm["tiers"].items():
            cls, c_us, c_se, src = row[0], row[1], row[2], row[3]
            c_df = row[4] if len(row) > 4 else None
            host = tuple(row[5]) if len(row) > 5 and row[5] else tuple(pm["host"])   # the row's OWN host price: a gap is a difference inside one unit
            g, state, dc = self._resolved_gap(host, (c_us, c_se, src, c_df))
            dfs = [d for d in ((host[3] if len(host) > 3 else None), c_df) if d is not None]
            pre = float(g.value)
            sub = 0.0
            if state in ("resolved", "floor", "prior") and math.isfinite(pre) and dc > 0.0:
                # formhp-classcost-lookup-1107 (prefill price): promoting an expert off this seat also frees the prefill rows it would take -- ``d_expert_us``
                # (decode-equivalent us per round, the plan's PrefillPrice numbers) over the usage's memory in rounds, in lookups of the same decayed usage;
                # review A3: never more than 3/4 of the gap (a lower bound 0.25 x the gap before the deduction: a gap that fell to 0 makes the cascade swap without end)
                pt = pterms.get(cls)
                if pt:
                    sub = min(0.75 * pre, float(pt["d_expert_us"]) * 1e-6 * memr / dc)
                    g = TuneValue(pre - sub, g.source)
            out[int(t)] = PartnerGap(int(t), cls, float(c_us), float(host[0]), dc * 1e6, c_se, g, state, f"{src}/host:{host[2]}",
                                     min(dfs) if dfs else None, pre, sub, "lookup")
        # review A3: rank monotony AFTER the deduction -- a slower tier (the card's link rate, ``class_rank``) never has a HIGHER gap than a faster one (a
        # pfcompact-x16 deduction larger than the x4's must not open the x16 before the x4)
        try:
            from flliper.srt import formhp_class_cost as _cc

            cl = sorted({g.cls for g in out.values()})
            key = _cc.rank_of(cl, pm.get("rank"))
            for t, g in out.items():
                if not math.isfinite(g.gap.value):
                    continue
                faster = [h.gap.value for u, h in out.items() if math.isfinite(h.gap.value) and key[h.cls] < key[g.cls] - 1e-12 * max(abs(key[g.cls]), 1.0)]
                if faster and g.gap.value > min(faster):
                    g.gap = TuneValue(min(faster), g.gap.source)
                    g.prefill_sub = max(0.0, g.gap_pre - g.gap.value)
        except Exception:  # noqa: BLE001 -- the net is an instrument of the order
            pass
        return out

    def partner_pair_gap(self, src_tier: int, dst_tier: int) -> Optional[Tuple[TuneValue, str]]:
        got = self._memo(f"partner_pair_gap:{int(src_tier)}:{int(dst_tier)}", self._ext_key(),
                         lambda: self._partner_pair_gap(src_tier, dst_tier))
        return None if got is None else (TuneValue(got[0].value, got[0].source), got[1])

    def _partner_pair_gap(self, src_tier: int, dst_tier: int) -> Optional[Tuple[TuneValue, str]]:
        """formhp-classcost-lookup-1107 (review recommendation (2)): the gap of a move from partner tier ``src_tier`` to ``dst_tier`` (e.g. x16 ->
        3080), in lookups: swap cost / (per-lookup price of the source - of the destination). A destination known by its bound b_ub only (``upper``)
        makes the saving AT LEAST b_src - b_ub, so the gap is an UPPER bound (conservative: ``upper_bound``); fit against fit is judged against
        the combined standard error like the host route (``resolved`` / ``floor``). None without both prices or a measured pair cost. For the
        ladder / the partner-to-partner planner -- one function, no second model."""
        if not self.fix.get("marginal") or self.partner_fn is None:
            return None
        try:
            pm = self.partner_fn()
        except Exception:  # noqa: BLE001
            pm = None
        sc = self.swap_cost()
        if not pm or sc.source != "measured" or int(src_tier) not in pm.get("tiers", {}) or int(dst_tier) not in pm["tiers"]:
            return None
        a, b = pm["tiers"][int(src_tier)], pm["tiers"][int(dst_tier)]
        if "young" in str(a[3]) or "young" in str(b[3]) or "upper" in str(a[3]):
            return None   # a source known by a ceiling only saves nothing certain
        d = (float(a[1]) - float(b[1])) * 1e-6
        if d <= 0.0:
            return None
        if "upper" in str(b[3]):
            return TuneValue(sc.value / d, "measured"), "upper_bound"
        if a[2] is not None and b[2] is not None:
            dfs = [x for x in (a[4], b[4]) if x is not None]
            lim = t_quantile(min(dfs) if dfs else None) * math.hypot(float(a[2]), float(b[2])) * 1e-6
            if lim > 0.0:
                return TuneValue(sc.value / max(d, lim), "measured"), ("resolved" if d >= lim else "floor")
        return TuneValue(sc.value / d, "measured"), "resolved"

    def gap(self, route: str) -> TuneValue:
        got = self._memo(f"gap:{route}", self._ext_key(), lambda: self._gap(route), extra=_route_on())
        return TuneValue(got.value, got.source)

    def _gap(self, route: str) -> TuneValue:
        if route == "peer_peer":   # formhp-peertier-1110: no pair of the tuner's three cost roles; its named seed here, the class-priced gap per boundary in the executor (_pp_gaps)
            return TuneValue(float(getattr(self.s, "seed_gap_peer_peer", getattr(self.s, "seed_gap_host_peer"))), "seed")
        better, worse = {"host_peer": (0, 1), "host_cpu": (0, 2), "peer_cpu": (1, 2)}[route]
        c, _src = self.tier_costs()
        cb, cw, sc = c.get(better), c.get(worse), self.swap_cost()
        seed = float(getattr(self.s, f"seed_gap_{route}"))
        if route == "host_peer" and self.fix.get("marginal") and self.partner_fn is not None and _route_on():
            # formhp-tiercost-class-1107: the reference class's raw (un-pooled) price against the host's, judged against the standard errors.
            # Review F4: bound to FLLIPER_FORMHP_SWAP_GAP_ROUTE -- =0 keeps the old gap for the plan AND for the reversal protection / gap_host_peer.
            try:
                pm = self.partner_fn()
            except Exception:  # noqa: BLE001 -- an instrument feed
                pm = None
            if pm and pm.get("ref") and pm.get("host"):
                g, state, _dc = self._resolved_gap(tuple(pm["host"]), tuple(pm["ref"]))
                if state not in ("seed", "upper"):   # an ``upper`` reference class drives nothing: the old gap stands
                    return g
        if cb is not None and cw is not None and sc.source == "measured":
            dc = cw - cb
            if dc > 0:
                return TuneValue(sc.value / dc, "measured")
            if self.fix.get("marginal"):
                # formhp-heatfix-1030: the order is an invariant -- an unresolved price difference is not "no moves"
                return TuneValue(seed, "seed")
            return TuneValue(float("inf"), "measured")
        return TuneValue(seed, "seed")

    def decay_floor(self) -> Optional[float]:
        """formhp-heatfix-1030 (TUNE_DECAY_FLOOR): the named seed per round, ``seed_decay ** (1 / seed_decay_rounds)``."""
        if not self.fix.get("decay_floor"):
            return None
        return float(self.s.seed_decay) ** (1.0 / float(self.s.seed_decay_rounds))

    def decay_measured(self) -> Optional[float]:
        if self.rho_n > 0 and self.rho1_sum > 0 and self.blocks_n > 0:
            p = min(1.0, max(0.0, self.rho2_sum / self.rho1_sum))
            rb = self.block_rounds_sum / self.blocks_n
            return p ** (1.0 / max(rb, 1e-9)) if p > 0 else 0.0
        return None

    def decay_per_round(self) -> TuneValue:
        m = self.decay_measured()
        if m is not None:
            fl = self.decay_floor()
            if fl is not None and m < fl:
                return TuneValue(fl, "floor")
            return TuneValue(m, "measured")
        return TuneValue(float(self.s.seed_decay) ** (1.0 / float(self.s.seed_decay_rounds)), "seed")

    def memory_rounds(self) -> float:
        d = self.decay_per_round().value
        return 1.0 / (1.0 - d) if d < 1.0 else float("inf")

    def prompt_floor(self) -> float:
        """formhp-heatfix-1030 (PROMPT_FLOOR): the decode door's lookups per layer window (0 = none known / off)."""
        if not self.fix.get("prompt_floor") or not self.max_window_lookups:
            return 0.0
        return float(self.max_window_lookups)

    def seed_threshold(self) -> TuneValue:
        """Lookups above which one window is a prompt: more than the usage's whole memory holds -- and (PROMPT_FLOOR) never
        below the decode door, so a multi-seat decode window is never a prompt."""
        if self.decode_windows > 0:
            v = self.decode_lookups / self.decode_windows * self.memory_rounds()
            fl = self.prompt_floor()
            if v < fl:
                return TuneValue(fl, "floor")
            return TuneValue(v, "measured")
        return TuneValue(max(float(self.s.seed_prompt_tokens) * self.top_k, self.prompt_floor()), "seed")

    def waste_boost(self) -> TuneValue:
        if self.saved_s > 0 or self.waste_s > 0:
            return TuneValue(1.0 + self.waste_s / max(self.saved_s, 1e-12), "measured")
        return TuneValue(1.0, "seed")

    def saving_per_lookup(self, route: str) -> Optional[float]:
        better, worse = {"host_peer": (0, 1), "host_cpu": (0, 2), "peer_cpu": (1, 2)}[route]
        c, _src = self.tier_costs()
        cb, cw = c.get(better), c.get(worse)
        return None if cb is None or cw is None else cw - cb

    def free_above_floor(self) -> Optional[int]:
        """Bytes of the host card's free VRAM above its corridor floor (``corridor_floor_for_current_device``), read now;
        ``None`` without a CUDA device (no VRAM to protect) or when it cannot be read. formhp-swapbw-1026: sizes the
        re-layout batches AND decides whether a host-slot landing may wait on the card (commit = D2D only)."""
        dev = self.device
        if dev is None or getattr(dev, "type", "cpu") != "cuda":
            return None
        try:
            import torch

            from flliper.srt.layers.moe.formhp_swap_cascade import _corridor_floor_bytes

            free, _total = torch.cuda.mem_get_info(dev)
            return max(0, int(free) - _corridor_floor_bytes())  # formhp-bs6r3-1027: the floor cached (a card constant)
        except Exception:  # noqa: BLE001
            return None

    def convert_batch(self, n_items: int) -> TuneValue:
        n = max(1, int(n_items))
        dev = self.device
        if dev is None or getattr(dev, "type", "cpu") != "cuda" or self.expert_bytes <= 0:
            return TuneValue(float(n), "measured")  # no VRAM to protect: one launch
        # formhp-p2p2-1026: the staging room incl. the soft allowance at the corridor floor (formb55: batch=1 at
        # free_above_floor_mib=0 -- one conversion launch + sync per expert)
        from flliper.srt.layers.moe.formhp_swap_cascade import staging_room_bytes

        free = staging_room_bytes(dev)
        if free is None:
            return TuneValue(float(max(1, min(n, int(self.s.seed_convert_batch)))), "seed")
        b = max(1, min(n, free // (3 * self.expert_bytes)))
        try:  # formhp-swapbook-1102: a conversion batch holds 3 x the expert bytes -- the job's measured staging size
            from flliper.srt.layers.moe.formhp_swap_cascade import _note_stage_bytes

            _note_stage_bytes(b * 3 * self.expert_bytes)
        except Exception:  # noqa: BLE001 -- an instrument of the booking
            pass
        return TuneValue(float(b), "measured")

    #: formhp-swappace-1027: the recent rounds the wall-clock round time is read over
    ROUND_WALL_RECENT = 32

    def round_wall(self) -> Optional[float]:
        """formhp-swappace-1027: the median WALL time between round boundaries over the last ROUND_WALL_RECENT rounds (s);
        None before two ticks. ``t_round`` is the GPU window span (GRAPHCLOCK span_ms) over the whole history: formb82
        FORMHP-SWAP-TUNE t_round_s=0.01706 while the bs6 rounds took 113-124 ms (HOSTCLOCK wall_ms)."""
        n = len(self._tick_dt)
        if n == 0:
            return None
        tail = _snap(self._tick_dt)[max(0, n - self.ROUND_WALL_RECENT):]
        return float(np.median(tail))

    def pace_s(self) -> TuneValue:
        """The staging work per round boundary: the window span, and -- formhp-swappace-1027 -- at least
        FLLIPER_FORMHP_SWAP_PACE_WALL_FRAC of the measured wall round (formb82 bs6 job 145: 218 pace waits x ~17 ms = 3.7 s of
        a 16.7 s job while each round lasted ~115 ms)."""
        t = self.t_round()
        rw = self.round_wall()
        frac = _env_frac("FLLIPER_FORMHP_SWAP_PACE_WALL_FRAC", 0.25)
        if rw is not None and frac > 0.0 and frac * rw > t.value:
            return TuneValue(frac * rw, "measured")
        return t

    def line(self) -> str:
        ov = self.staging_overhead()
        parts = [f"t_round_s={self.t_round().fmt()}", f"decay_per_round={self.decay_per_round().fmt()}",
                 f"staging_overhead_s_per_pair={'%.3g(measured)' % ov if ov is not None else '-(seed)'}",
                 f"memory_rounds={self.memory_rounds():.3g}", f"swap_cost_s={self.swap_cost().fmt()}",
                 f"waste_boost={self.waste_boost().fmt()}", f"prompt_lookups={self.seed_threshold().fmt()}"]
        for c, name in ((0, "host"), (1, "peer"), (2, "cpu")):
            v = self.cost_lookup(c)
            parts.append(f"cost_lookup_{name}_us={'%.3g(measured)' % (v * 1e6) if v is not None else '-(seed)'}")
        for r in ROUTES:
            b = self.bw(r)
            parts.append(f"gap_{r}={self.gap(r).fmt()} sec_per_pair_{r}={self.sec_per_pair(r).fmt()} "
                         f"bw_{r}_gbps={'%.3g(measured)' % (b.value / 1e9) if b.source == 'measured' else '-(seed)'}")
        parts.append(f"clock_samples={self.clock_samples} blocks={self.blocks_n} rho_pairs={self.rho_n} "
                     f"reversed_moves={self.reversed_moves}")
        # formhp-heatfix-1030: the fix's quantities (the fields above keep their names and meaning: cost_lookup_* = means)
        dm, fl = self.decay_measured(), self.decay_floor()
        c, src = self.tier_costs()
        bm = float(self.fix.get("block_min", 0.0))
        parts.append(
            f"heatfix decay_raw={'%.4g' % dm if dm is not None else '-'} decay_floor={'%.4g' % fl if fl is not None else 'off'} "
            f"block_min_per_expert={bm:g} pooled_blocks={self.pooled_blocks} pend_rounds={self._pend_rounds} "
            + " ".join(f"cost_marg_{n}_us={'%.3g' % (c[k] * 1e6) if c.get(k) is not None else '-'}"
                       for k, n in ((0, "host"), (1, "peer"), (2, "cpu")))
            + f" cost_src={src} order={'on' if self.fix.get('marginal') else 'off'} commit_jobs={self.commit_jobs} "
            f"job_floor={'on' if self.fix.get('job_floor') else 'off'} prompt_floor={self.prompt_floor():g}")
        try:   # formhp-tiercost-class-1107: the host_peer gap per partner tier by card class, with state and source
            pg = self.partner_gaps()
        except Exception:  # noqa: BLE001 -- an instrument
            pg = {}
        if pg:
            parts.append("gap_host_peer_by_class " + " ".join(
                f"t{t}[{g.cls}]={g.gap.fmt()}:{g.state}:{g.src}" for t, g in sorted(pg.items())))
        try:   # formhp-partnerbal-1108: partner_finish_ms per partner tier, spread_ms (max - min), the last balance step
            from flliper.srt import formhp_partner_balance as _pb

            pb = _pb.active()
            if pb is not None:
                parts.append(pb.summary())
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        # formhp-ladder-1109 L3 (audit v100-kaskade-audit-1109 Stelle 1): swap_cost fell 9x under bs5/6 load in 7w5 -- ``staging_overhead`` = median(busy round) -
        # median(idle round) shrinks when almost every round is busy; the idle round count and both medians (ms) show it (new fields at the END of the line)
        try:
            mb, mi = self.round_medians()
            parts.append(f"idle_rounds={self.idle_rounds} busy_rounds={self.busy_rounds} "
                         f"busy_round_med_ms={'%.2f' % (mb * 1e3) if mb is not None else '-'} idle_round_med_ms={'%.2f' % (mi * 1e3) if mi is not None else '-'}")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return "FORMHP-SWAP-TUNE " + " ".join(parts)


def _env_frac(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(getattr(envs, name).get()))
    except Exception:  # noqa: BLE001 -- no registry (unit context)
        return default


def _pearson(a: np.ndarray, b: np.ndarray, m: Optional[np.ndarray] = None) -> Optional[float]:
    if m is None:
        m = (a > 0) | (b > 0)
    if int(m.sum()) < 3:
        return None
    x, y = a[m], b[m]
    sx, sy = float(x.std()), float(y.std())
    if sx <= 0 or sy <= 0:
        return None
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
