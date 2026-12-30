# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CLASS-COST: the boot placement per card class (3080 / V100 x16 / V100 x4), fed by the per-class costs of FORMHP-TIER-COST
(formhp-p1v100class-1107, P1 hebel (3), V100 part) -- NO second cost concept: the measured source is ``formhp_tier_cost``'s class fits
(``peer`` = the reference class, ``peer_classes/<class>`` = every other class, ``class_costs(entry)``, ``card_class``; part B,
631b6783a / d2a8839fa / 66a52e3bb), this
module only adapts them for the planner and places the experts with them.

Why (230v5m, 5 cards, swaps=0): FORMHP-TIER-COST priced every partner seat with ONE ``peer=98+6.1/expert`` (the 3080 and the two V100s
were fitted together), the placement filled the V100s by capacity (the x16 up to what it buys, the x4 the rest), and from bs3 on the V100
x16 was the LATEST seat in 68-82 % of the layers (PEERSKEW last_share .68/.82 at bs3/bs6) -- it carries too many experts at a slower
kernel (sm70 fp16). Per seat the arrival is another function of the experts: the 3080's tracks its MEASURED active experts (3 real
windows: 96 + 3.2 us per distinct expert), the x4's is flat (~262-298 us per layer, link bound).

What is here (numpy-only):

* :func:`class_name` -- the cost class of a ``PeerCard`` (= ``formhp_tier_cost.card_class``);
* :func:`class_costs_for` -> :class:`ClassCosts`: per partner seat the ``(fixed_us, per_expert_us)`` -- the store entry of the plan key
  first (measured: ``formhp_tier_cost.class_costs``), else ``FLLIPER_FORMHP_CLASS_COST_US`` (explicit seed), else the tier-cost peer
  cost x the cards' ``seat_scales`` (the cost model of before); ``seat_scales()`` is the ``BranchCosts.seat_scale`` form that
  ``formhp_layer_slots.with_peer_cards(.., seat_scale=..)`` consumes;
* :class:`ExternalBalance` (+ :class:`WindowModel`) -- the placement rule behind ``formhp_construct.fill_external``: the external cards
  (the cold end, seat order x16 then x4) take the rest of the experts so that the modelled per-card layer time is level; the HOT
  experts stay on the 5090 / 3080s (they buy what their VRAM holds), the coldest go to the slowest class;
* :func:`touched_by_seat` / :class:`SeatHits` -- THE number nothing logged before 230v5m: per layer and per partner seat the distinct
  active experts and the routed lookups of the decode rounds (FORMHP-SEAT-HITS line, FEATURE-EFFECT ``class-balance``); the round path
  snapshots ``[L, E]`` every 16th round, a FEATURE-EFFECT side thread counts;
* :func:`fit_from_logs` + CLI -- the OFFLINE seed writer: pairs the host log's FORMHP-PEERSKEW per-seat arrivals with FORMHP-SEAT-HITS
  windows and writes per class ``peer`` / ``peer_classes`` into the tier-cost entry (the store format of ``class_costs``) -- a seed
  for a boot whose recorder has no class evidence yet; both units (distinct / lookups) are fitted and their residuals printed (the
  tier-cost fit counts distinct experts only; the sm70 per-route kernel may track lookups -- ``formhp_v100_experts``).

Fremdprojekte: none adopted -- the fit is ``formhp_tier_cost.Fit2`` (in-tree), the touch model the same formula as
``formhp_layer_slots.WindowCurves`` (``sum 1 - (1 - p)^R``, its lookups sibling ``R p`` added here).
"""

import logging
import math
import os
import re
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-CLASS-COST"
MARK_HITS = "FORMHP-SEAT-HITS"
ENV = "FLLIPER_FORMHP_CLASS_COST"
ENV_US = "FLLIPER_FORMHP_CLASS_COST_US"
ENV_HITS = "FLLIPER_FORMHP_SEAT_HITS"
ENV_STEP = "FLLIPER_FORMHP_CLASS_COST_STEP"
ENV_MIN_R2 = "FLLIPER_FORMHP_CLASS_COST_MIN_R2"
UNITS = ("distinct", "lookups")
#: one sample deque per (seat, layer): as ``formhp_peerskew.WINDOW_MAX``
WINDOW_MAX = 256
#: samples waiting for the side thread (a stalled side thread costs samples, never memory)
QUEUE_MAX = 8
#: a gap between two sampled decode rounds longer than this per round (s) is idle time or a prefill in between, not decode busy time
DECODE_IDLE_S = 0.5

KERNEL_MARLIN = "marlin"

# Two derivations of the per-class speed exist, by design (do not merge them):
#   * ``ClassCosts.seat_scales`` (this module) -> ``formhp_layer_slots.with_peer_cards(seat_scale=..)``: per seat (compute, fixed) multipliers
#     of the planner's window model at BOOT PLAN time (which experts / how many per layer on which card);
#   * ``formhp_tier_cost.TierCostRecorder.measured_scale`` (part B): per tier the speed of the class, for the swap CASCADE at run time (which
#     hot expert leaves which seat, where a victim lands). Same class fits, other question -- but since formhp-cascade-x4cost-1107 the same
#     class model: :func:`equal_work_speeds` prices every class at EQUAL WORK (fixed part incl. the put over its link + per expert) and applies
#     the same A1 floor (:func:`apply_floor`); the old window cost at each class's own load made a class that carries fewer experts look fast.

#: the initial class costs (formhp-p1v100class-1107): the V100 peers'
#: compute + put per ROUND at 48 decode rows (ms, p50 of the 256-round window) -- boot 230v5m (the boot of the 5-card swaps=0 measurement), host
#: D.log boot_weg2_dkrnfnvfp4bbar1sw311070809_272b278638_1107_080951.D.log, V100 peer logs host:/var/log/v100-peer-r3.log (x16)
#: and -r4.log (x4), read 07.11.2026. (230v5p is not identifiable in the logs -- no boot tag, its V100 windows of
#: 09:55-10:09 are sparse; 230v5m is the boot whose V100 and host windows align.) Keyed by ``card_class``; a class that is not here is priced by the
#: tier-cost peer cost x its scales, as before.
SEED_BOOT = "230v5m 07.11.2026 (D.log ..._1107_080951, v100-peer-r3/r4.log 09:39-09:40)"
SEED_ROUNDCLOCK_ROWS = 48
SEED_ROUNDCLOCK_MS = {
    "sm70_nvfp4_fp16/fp16": (17.31, 1.21),             # x16: compute_ms, put_ms p50 at rows_p50=48
    "sm70_nvfp4_fp16/fp16/slowlink": (9.31, 3.99),     # x4
}
#: v100-1226, for whoever sets ``FLLIPER_FORMHP_CLASS_COST_US``: what a layer costs each class on 39cf3cfaa7 by the cards' own clocks (compute + put of FORMHP-PEER-ROUNDCLOCK against the lookups of
#: FORMHP-TIER-HITS; the Qwen on five cards, 219 lines, 8 to 24 rows a round): 3080 24.5 us + 2.33 a lookup (+- 0.03), V100 x16 26.6 + 3.70 (+- 0.07), V100 x4 25.7 + 5.32 (+- 0.23). Prices of 0.1 to 0.6 us
#: a lookup, from legs the main card had not waited for, are 10 to 20 times too small. The constants below are older and of the V100s' first kernels.
#: the per-lookup cost both V100 classes share (one kernel, one unit): the slope of the x16's per-layer arrival against its routed lookups in
#: the same boot's FORMHP-PEERSKEW windows (7.1 / 8.6 us per lookup on two readings, planner-modelled lookups, low r2) -- the x4's arrival
#: is flat in the lookups, so its own fit says 0; the same kernel cannot be cheaper per lookup on the slower link (A1 floor).
SEED_PER_LOOKUP_US = 8.5
SEED_LAYERS = 48
#: routed lookups per layer at 48 rows on each V100 class in that boot (planner model: the boot's placement x its heat prior; PEER logs carry no
#: hits -- the missing number FORMHP-SEAT-HITS now measures): x16 19.3, x4 1.86
SEED_LOOKUPS_PER_LAYER = {"sm70_nvfp4_fp16/fp16": 19.31, "sm70_nvfp4_fp16/fp16/slowlink": 1.86}


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def on() -> bool:
    """``FLLIPER_FORMHP_CLASS_COST`` (default ON): 0 = the NEUTRAL CAPACITY SPLIT of the external cards (each card in
    proportion to what it buys, whatever its prefill role) without the class balance and without the measured class scales. Named an
    emergency brake for the first boot, not a mode."""
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def step_limit() -> float:
    """``FLLIPER_FORMHP_CLASS_COST_STEP`` (0.25): at most this share of EACH external card's count of the NEUTRAL CAPACITY SPLIT (each
    external card in proportion to what it buys, whatever its prefill role) leaves that card per plan -- in both directions
    (nemochonk-1220 v11: c20bfdd17a, the x4 lost 95 % in one plan because the
    bound held only the FIRST card; before, at most this share of the first card moved to the later cards and nothing bounded the way back). It is measured against
    that neutral split, NOT against the sequential fill of the boots before 230v6 (x16 up to what it buys, the x4 the rest -- a defect, gone):
    the x4 therefore starts at about the x16's places and the step moves it further from there. With the prefill price in the balance
    (:class:`PrefillCost`) the balance weighs the x4's prefill hits itself; the step stays as the bound of one plan's move. Acceptance of the
    first boot: PREFILLCLOCK tok/s against the best values, PFCOMPACT rows share of the x4, PEERSKEW last_share per seat; 0.5 only after that."""
    return min(1.0, max(0.0, _env_f(ENV_STEP, 0.25)))


def hits_every() -> int:
    """``FLLIPER_FORMHP_SEAT_HITS`` (16): the recorder samples every this many drained decode rounds; 0 = off."""
    try:
        return max(0, int(float(os.environ.get(ENV_HITS, "") or 16)))
    except ValueError:
        return 16


# ---------------------------------------------------------------------------------------------------------------------------
# the class of a card
# ---------------------------------------------------------------------------------------------------------------------------
def class_name(card: Any) -> str:
    """The cost class of a ``PeerCard``: ``formhp_tier_cost.card_class`` (``marlin/bf16``, ``sm70_nvfp4_fp16/fp16``,
    ``sm70_nvfp4_fp16/fp16/slowlink``). No card name, no rig constant."""
    from flliper.srt import formhp_tier_cost as tc

    return str(tc.card_class(card))


def reference_seat(cards: Sequence[Any]) -> int:
    """The reference card of ``BranchCosts`` / the tier-cost ``peer`` fit (the first partner seat)."""
    return 0


def kernel_of(cls: str) -> str:
    return str(cls).split("/", 1)[0]


def _entry_class(entry: Mapping[str, Any], cls: str) -> Optional[Mapping[str, Any]]:
    return entry.get("peer") if cls == entry.get("peer_ref_class") else (entry.get("peer_classes") or {}).get(cls)


ENV_SEED_FILE = "FLLIPER_FORMHP_CLASS_COST_SEED_FILE"


def seed_origin(env: Optional[Mapping[str, str]] = None) -> str:
    """Where :func:`seed_path` took its directory from (``explicit-file`` / ``FLLIPER_PDFLIP_EVIDENCE_DIR`` / ``evidence-mount`` / ``tempdir-FALLBACK``)."""
    from flliper.srt import formhp_tier_cost as tc

    return tc.store_path_info(env, "formhp-class-seed.json", ENV_SEED_FILE)[1]


def seed_path(env: Optional[Mapping[str, str]] = None) -> str:
    """The online seed's OWN store (``FLLIPER_FORMHP_CLASS_COST_SEED_FILE``, else formhp-class-seed.json in the boot's EVIDENCE directory --
    the same directory the tier-cost store defaults to: :func:`formhp_tier_cost.evidence_dir_info`). It no longer follows
    ``FLLIPER_FORMHP_TIER_COST_FILE``: a tier-cost file set to a container path (/tmp/tiercost-fresh-1106.json, 230do..230v7b) carried the seed
    with it into the container's /tmp, and every boot started from the initial constants again. Part B's recorder rebuilds its tier-cost entry
    from its own fits and replaces the key, so anything of ours inside it would be lost or -- kept as its ``previous`` -- come back as a
    'measured' class in the wrong unit. Nothing of B's touches this file."""
    from flliper.srt import formhp_tier_cost as tc

    return tc.store_path_info(env, "formhp-class-seed.json", ENV_SEED_FILE)[0]


def read_seed(key: str, path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """{class: {fixed_us, per_us, unit, n, boot}} of the online seed stored for the plan ``key`` ({} when none)."""
    from flliper.srt import formhp_tier_cost as tc

    ent = tc._load(path or seed_path()).get(key) if key else None
    return dict(ent.get("classes") or {}) if isinstance(ent, dict) else {}


def write_seed(key: str, classes: Mapping[str, Mapping[str, Any]], path: Optional[str] = None, boot: str = "") -> bool:
    from flliper.srt import formhp_tier_cost as tc

    old = read_seed(key, path)
    old.update({c: dict(v) for c, v in classes.items()})
    ent: Dict[str, Any] = {"classes": old, "t": time.time(), "boot": boot, "schema": "formhp.class-seed/2"}
    pf = read_prefill(key, path)
    if pf:
        ent["prefill"] = pf
    return bool(tc.write_entry(key, ent, path or seed_path()))


def read_prefill(key: str, path: Optional[str] = None) -> Dict[str, Any]:
    """The MEASURED prefill price of the plan ``key`` ({share, round_us, tok_s, per_class: {class: {us_per_row, fixed_us, n, t}}} -- the keys
    that passed their gate; {} when none): written by :class:`PrefillClock`, read by :func:`prefill_price_for` (the NEXT plan)."""
    from flliper.srt import formhp_tier_cost as tc

    ent = tc._load(path or seed_path()).get(key) if key else None
    pf = ent.get("prefill") if isinstance(ent, dict) else None
    if not isinstance(pf, dict):
        return {}
    pf = dict(pf)
    if pf.get("rounds") != "real" and ("round_us" in pf or "share" in pf):
        # formhp-cost-store-1107 (F3): before the real round numbers SeatHits counted drain CALLS as rounds -- round_us was ~13-16x too large and the
        # share built on it; those two are not taken as measured (tok_s and the per-class us_per_row do not depend on the round count)
        dropped = [k for k in ("round_us", "share") if pf.pop(k, None) is not None]
        if (key, path) not in _STALE_NAMED:
            _STALE_NAMED.add((key, path))
            logger.info("%s ignores %s of the stored prefill price (written before the real round numbers, rounds=%r): the NEXT plan prices with the "
                        "initial constants for them until this boot measures them", MARK_PF_FIT, dropped, pf.get("rounds"))
    return pf


_STALE_NAMED: set = set()


def write_prefill(key: str, prefill: Mapping[str, Any], path: Optional[str] = None) -> bool:
    from flliper.srt import formhp_tier_cost as tc

    p = path or seed_path()
    ent = dict(tc._load(p).get(key) or {})
    ent.update(prefill={**dict(prefill), "rounds": "real"}, t=time.time(), schema="formhp.class-seed/2")   # "real": round_us / share in real rounds
    ent.setdefault("classes", {})
    return bool(tc.write_entry(key, ent, p))


def fit_quality(sums: Any, min_n: float = 30.0) -> Dict[str, Any]:
    """The gate of a tier-cost class fit (A1): from its running sums ``[n, spp, spd, sdd, spy, sdy, syy]`` (``Fit2.to_list``) -- the store
    carries no sum of y or d, so the centred r2 is not computable; the same question is asked by the t statistic of the per-expert slope
    (``t = b / se(b)``, a slope with t < 3 is 'no per-expert cost shown' -- the x4's flat arrival) and the conditioning of the two
    regressors (``1 - cos^2`` of p and d: too small = no spread of the experts, a fixed part and a per-expert part cannot be told apart) --
    ``{ok, why, t, cond, n}``."""
    from flliper.srt import formhp_tier_cost as tc

    f = tc.Fit2.from_list(sums)
    if f is None:
        return {"ok": False, "why": "no sums", "t": 0.0, "cond": 0.0, "n": 0.0}
    ab = f.solve()
    det = f.spp * f.sdd - f.spd * f.spd
    cond = det / (f.spp * f.sdd) if f.spp * f.sdd > 0 else 0.0
    if ab is None:
        return {"ok": False, "why": "not identified (rank / n)", "t": 0.0, "cond": float(cond), "n": float(f.n)}
    a, b = ab
    sse = max(0.0, f._sse(a, b))
    var = sse / max(1.0, f.n - 2.0)
    se = float(np.sqrt(var * f.spp / det)) if det > 0 and var > 0 else float("inf")
    t = (b / se) if se > 0 else 0.0
    why = ""
    if f.n < min_n:
        why = f"n={f.n:.0f} < {min_n:.0f}"
    elif cond < 0.02:
        why = f"regressor spread too small (1-cos2={cond:.3f})"
    elif t < 3.0:
        why = f"per-expert slope not shown (t={t:.1f} < 3)"
    return {"ok": not why, "why": why, "t": float(t), "cond": float(cond), "n": float(f.n)}


def _entry_class_costs(entry: Mapping[str, Any]) -> Dict[str, Tuple[float, float, float, Dict[str, Any]]]:
    """{class: (fixed_us, per_expert_us, n, quality)} of a tier-cost store entry (``formhp_tier_cost.class_costs``: the reference class from
    ``peer``, the others from ``peer_classes``; quality = :func:`fit_quality` of the entry's sums -- an entry class without sums is not gated here)."""
    from flliper.srt import formhp_tier_cost as tc

    out = {}
    for cls, (f, p) in tc.class_costs(entry).items():
        e = _entry_class(entry, cls) or {}
        q = fit_quality(e["sums"]) if e.get("sums") else {"ok": True, "why": "", "t": 0.0, "cond": 0.0, "n": float(e.get("n", 0.0))}
        out[str(cls)] = (float(f), float(p), float(e.get("n", 0.0)), q)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# hits per seat (the missing number)
# ---------------------------------------------------------------------------------------------------------------------------
def _entry_lookup_class(entry: Mapping[str, Any], cls: str) -> Optional[Tuple[float, float, float, str]]:
    """formhp-classcost-lookup-1107: ``(fixed_us, per_lookup_us, n, state)`` of a class from the store entry's ``lookup_classes`` (the recorder's
    Tobit fits per lookup): ``fit`` of this evidence (>= ``min_lines`` lines, a finite standard error, converged), ``upper`` (the one-sided 95 %
    bound b_ub of an (almost) all-censored class: a CEILING, named so in the class source), or a ``kept`` copy of either (``was``). A young entry
    is no measurement. Non-negative finite numbers only; else None."""
    from flliper.srt import formhp_tier_cost as _tc

    e = (entry.get("lookup_classes") or {}).get(cls)
    if not isinstance(e, dict):
        return None
    st = e.get("was") if e.get("status") == "kept" else e.get("status")
    if st not in ("fit", "upper"):
        return None
    try:
        f, b, se, n, lines = float(e["fixed_us"]), float(e["per_lookup_us"]), e.get("se_us"), float(e.get("n", 0.0)), float(e.get("lines", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(f) and np.isfinite(b)) or f < 0.0 or b < 0.0 or lines < _tc.min_lines():
        return None
    if st == "fit" and e.get("status") != "kept" and (se is None or not np.isfinite(float(se)) or e.get("converged") is False):
        return None
    if st == "fit" and _tc.wide_price(e):
        return None
    return f, b, n, st


def touched_by_seat(heat: Any, tier_of: Any, tiers: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """One decode window: ``heat[L, E]`` = routed lookups per (layer, expert), ``tier_of[L, E]`` the live map -> (distinct ``[L, S]``,
    lookups ``[L, S]``) for the tiers in ``tiers`` (one column per tier, in that order). Pure, vectorised (a boolean mask and a masked sum
    per tier, no Python loop over layers)."""
    h = np.asarray(heat)
    t = np.asarray(tier_of)
    L = min(h.shape[0], t.shape[0])
    E = min(h.shape[1], t.shape[1])
    h, t = h[:L, :E], t[:L, :E]
    d = np.empty((L, len(tiers)), np.float64)
    k = np.empty((L, len(tiers)), np.float64)
    for j, tier in enumerate(tiers):
        hm = np.where(t == tier, h, 0)
        d[:, j] = (hm > 0).sum(axis=1)
        k[:, j] = hm.sum(axis=1)
    return d, k


def _pq(xs: Sequence[float], q: float) -> Optional[float]:
    if not len(xs):
        return None
    s = sorted(xs)
    return s[len(s) // 2] if q <= 0.5 else s[min(len(s) - 1, int(q * len(s) + 0.999999) - 1)]


def _side_alive() -> bool:
    try:
        from flliper.srt import feature_effect as _fe

        return bool(_fe.side_alive())
    except Exception:  # noqa: BLE001 -- no feature_effect: inline
        return False


class SeatHits:
    """FORMHP-SEAT-HITS: the distinct active experts and routed lookups per partner seat and layer of the decode rounds.

    ``tiers`` = the tier code of every partner seat in seat order (``formhp_placement.peer_tier(s)``), ``host_tier`` the host's (counted
    too: the FEATURE-EFFECT compares the slowest seat with the host's own work). The round path (:meth:`on_rows`, the observer's drain)
    only counts a call and, on every ``every``-th, snapshots ``heat`` and ``tier_of`` (~6 us at L=48, E=512, measured; the side thread counts ~1 ms) into a bounded mailbox; the
    FEATURE-EFFECT side thread (or, in tests / without it, the call itself) counts per seat (:func:`touched_by_seat`) into per-(seat,
    layer) deques. One line per ``per_line`` samples::

        FORMHP-SEAT-HITS rank=0 samples=<n> every=<k> rows_med=<r> seats=<S> tiers=<t0,t1,..> seat0_distinct_med=<L numbers> ...
        seat0_lookups_med=<L numbers> ... host_distinct_med=.. host_lookups_med=.. seat_sum_distinct=<per seat SUM over layers> ...

    plus FEATURE-EFFECT ``class-balance`` (metric ``seat_excess_ms``: the modelled slowest seat's round time minus the host's own expert
    time, target <= 0) when class costs were handed in (``costs``: :class:`ClassCosts`, ``host_costs`` = (host_fixed_us, host_us))."""

    def __init__(self, tiers: Sequence[int], *, layers: int, top_k: int = 10, host_tier: int = 0, every: int = 16, per_line: int = 64,
                 rank: int = 0, costs: Optional["ClassCosts"] = None, host_costs: Tuple[float, float] = (0.0, 0.0),
                 emit: Optional[Callable[[str], None]] = None) -> None:
        self.tiers = tuple(int(t) for t in tiers)
        #: formhp-cost-store-1107: the observer's drain does NOT come every round (it follows the stats event's completion, RUN with a lag), so the
        #: stride and the decode busy time are counted in the REAL round numbers the drain hands over (``on_rows(.., rnd)``), not in calls.
        #: 230v7b: 4600 rounds = 0 windows, decode round period 311.9 ms against DSTEP 24 ms. ``pf_counter`` (set by PrefillClock) = prefill rounds
        #: ended so far: a gap in which one ended is prefill time, not decode busy time.
        self._rnd_last: Optional[int] = None
        self.pf_counter: Optional[Callable[[], int]] = None
        self._pf_last = 0
        self.host_tier = int(host_tier)
        self.layers = int(layers)
        self.top_k = max(1, int(top_k))
        self.every, self.per_line, self.rank = max(1, int(every)), max(1, int(per_line)), int(rank)
        self.costs = costs
        self.host_costs = (float(host_costs[0]), float(host_costs[1]))
        self.emit = emit if emit is not None else logger.info
        self.side = True
        self._calls = 0
        self._q: Deque[Any] = deque(maxlen=QUEUE_MAX)
        self._collector = False
        self.skipped = 0
        self.lines = 0
        self.callbacks: List[Callable[[Dict[str, Any]], None]] = []
        #: formhp-v100prefdec-1107: ``fn(busy_s, rounds)`` per sampled round -- the decode busy time (PrefillClock's share and round period)
        self.decode_cbs: List[Callable[[float, int], None]] = []
        self._t_last = 0.0
        self._reset()

    def _reset(self) -> None:
        n = len(self.tiers) + 1  # column 0 = host
        self._d = [[deque(maxlen=WINDOW_MAX) for _ in range(self.layers)] for _ in range(n)]
        self._k = [[deque(maxlen=WINDOW_MAX) for _ in range(self.layers)] for _ in range(n)]
        self._rows: List[float] = []

    def on_line(self) -> str:
        return (f"{MARK_HITS} ON: every {self.every}th decode round (counted in the real round numbers of the drain) the distinct active experts and routed lookups per partner seat "
                f"(tiers {list(self.tiers)}) and per layer; one line per {self.per_line} samples; FEATURE-EFFECT class-balance "
                f"metric=seat_excess_ms (the modelled slowest seat's round time - the host's own expert time, target <= 0); the round "
                f"path snapshots [L, E] (~6 us), the FEATURE-EFFECT side thread counts ({ENV_HITS}=0 = off)")

    def on_rows(self, heat: Any, tier_of: Any, rnd: Optional[int] = None) -> Optional[str]:
        """The observer's drain. ``rnd`` = the round the snapshot belongs to (None: every call is one round, as in the tests). ``heat`` None
        (nemochonk-1222) = a take over several rounds: distinct experts of ONE round cannot be told from it -- no sample, the decode clock
        (``decode_cbs``: real round numbers) goes on."""
        self._calls += 1
        if rnd is None:
            if self._calls % self.every:
                return None
            rounds: Optional[int] = self.every
        else:
            r, last = int(rnd), self._rnd_last
            if last is not None and 0 <= r - last < self.every:
                return None
            self._rnd_last = r
            rounds = (r - last) if (last is not None and r > last) else None
        if self.decode_cbs:          # formhp-v100prefdec-1107: the decode busy time between two SAMPLED rounds (one clock read per sample)
            now = time.perf_counter()
            last_t, self._t_last = self._t_last, now
            pfc = self.pf_counter() if self.pf_counter is not None else 0
            clean = pfc == self._pf_last         # a prefill round that ended inside the gap: its time is not decode busy time
            self._pf_last = pfc
            if last_t and clean and rounds and (now - last_t) / rounds < DECODE_IDLE_S:   # a longer gap is idle
                for fn in self.decode_cbs:
                    fn(now - last_t, rounds)
        if heat is None:
            return None
        if self.side and _side_alive():
            try:
                self._q.append((np.array(heat, copy=True), np.array(tier_of, copy=True)))
                if not self._collector:
                    from flliper.srt import feature_effect as _fe

                    _fe.add_collector(self.drain)
                    self._collector = True
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
                logger.debug("%s snapshot failed: %s", MARK_HITS, exc)
            return None
        return self._take(heat, tier_of)

    def drain(self) -> None:
        while True:
            try:
                h, t = self._q.popleft()
            except IndexError:
                return
            self._take(h, t)

    def _take(self, heat: Any, tier_of: Any) -> Optional[str]:
        try:
            d, k = touched_by_seat(heat, tier_of, (self.host_tier,) + self.tiers)
            hh = np.asarray(heat)
            rows = float(np.median(hh.sum(axis=1))) / self.top_k if hh.size else 0.0
        except Exception as exc:  # noqa: BLE001 -- an instrument (the mirror was edited in place under the side thread)
            self.skipped += 1
            logger.debug("%s count failed: %s", MARK_HITS, exc)
            return None
        L = min(self.layers, d.shape[0])
        for j in range(d.shape[1]):
            for l in range(L):
                self._d[j][l].append(float(d[l, j]))
                self._k[j][l].append(float(k[l, j]))
        self._rows.append(rows)
        if len(self._rows) < self.per_line:
            return None
        return self.flush()

    def window(self) -> Optional[Dict[str, Any]]:
        """The current window's per-layer medians: {rows, distinct [S+1][L], lookups [S+1][L]} (column 0 = host), None when empty."""
        if not self._rows:
            return None
        med = lambda dq: [(_pq(x, 0.5) if len(x) else float("nan")) for x in dq]  # noqa: E731
        return {"rows": float(_pq(self._rows, 0.5)), "samples": len(self._rows),
                "distinct": [med(r) for r in self._d], "lookups": [med(r) for r in self._k]}

    def flush(self) -> Optional[str]:
        w = self.window()
        if w is None:
            return None
        fv = lambda v: ",".join("-" if not np.isfinite(x) else f"{x:.2f}" for x in v)  # noqa: E731
        S = len(self.tiers)
        parts = [f"{MARK_HITS} rank={self.rank} samples={w['samples']} every={self.every} rows_med={w['rows']:.1f} seats={S} "
                 f"tiers={','.join(str(t) for t in self.tiers)}"]
        for j in range(S):
            parts.append(f"seat{j}_distinct_med={fv(w['distinct'][j + 1])}")
        for j in range(S):
            parts.append(f"seat{j}_lookups_med={fv(w['lookups'][j + 1])}")
        parts.append(f"host_distinct_med={fv(w['distinct'][0])} host_lookups_med={fv(w['lookups'][0])}")
        parts.append("seat_sum_distinct=" + ",".join(f"{np.nansum(w['distinct'][j + 1]):.1f}" for j in range(S)))
        parts.append("seat_sum_lookups=" + ",".join(f"{np.nansum(w['lookups'][j + 1]):.1f}" for j in range(S)))
        parts.append(f"(a sample every {self.every} decode rounds; per layer, median over the window's samples; distinct = experts of that seat's tier with a routed lookup in the "
                     "round, lookups = their routed (row, expert) pairs; host = the 5090's own tier; rows_med = lookups per layer / top_k)")
        line = " ".join(parts)
        self._effect(w)
        for cb in list(self.callbacks):
            try:
                cb(w)
            except Exception:  # noqa: BLE001 -- a consumer never breaks the instrument
                pass
        self._reset()
        self.lines += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line

    def _effect(self, w: Mapping[str, Any]) -> None:
        if self.costs is None:
            return
        try:
            ms = seat_round_ms(self.costs, w)
            hd = np.asarray(w["distinct"][0], dtype=np.float64)
            host_ms = (self.host_costs[0] * float((hd > 0).sum()) + self.host_costs[1] * float(np.nansum(hd))) / 1e3
            from flliper.srt import feature_effect as _fe

            _fe.register("class-balance", "seat_excess_ms", 0.0, 0.0, lower_is_better=True,
                         cost="no round-path cost beyond the SEAT-HITS snapshot; the model runs on the side thread",
                         physics_src="no_partner_seat_holds_the_layer_longer_than_the_host_own_expert_work")
            _fe.set_active("class-balance", len(ms))
            if ms:
                _fe.observe("class-balance", max(ms) - host_ms)
                for j, v in enumerate(ms):
                    _fe.observe("class-balance", float(v), key=f"seat{j}_model_ms")
                _fe.observe("class-balance", float(host_ms), key="host_model_ms")
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def seat_round_ms(costs: "ClassCosts", w: Mapping[str, Any]) -> List[float]:
    """Per partner seat the modelled expert + link time of one round (ms): ``fixed x (layers with a request) + per x SUM_l units`` of the
    class's unit over the window's per-layer medians ``w`` (:meth:`SeatHits.window`) -- the tier-cost form (fixed per request)."""
    out: List[float] = []
    for j, cls in enumerate(costs.seat_class):
        c = costs.by_class[cls]
        arr = np.asarray(w["distinct" if c.unit == "distinct" else "lookups"][j + 1], dtype=np.float64)
        out.append((c.fixed_us * float((arr > 0).sum()) + c.per_us * float(np.nansum(arr))) / 1e3)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# the class costs of a boot
# ---------------------------------------------------------------------------------------------------------------------------
class ClassCost:
    """One class: ``time(layer window) = fixed_us x [a request] + per_us x units`` (us; the tier-cost form: the time the host waits for
    this seat's partial after its request). ``unit`` = what ``units`` counts (``distinct`` -- the tier-cost fit's -- / ``lookups``).
    ``kind``: ``measured`` (a store fit that passed the gate) / ``explicit`` (FLLIPER_FORMHP_CLASS_COST_US) / ``initial`` (the ROUNDCLOCK
    constants of :data:`SEED_BOOT`) / ``seed`` (the tier-cost peer cost x the topology scales, as before)."""

    __slots__ = ("cls", "fixed_us", "per_us", "unit", "n", "source", "kind")

    def __init__(self, cls: str, fixed_us: float, per_us: float, unit: str = "distinct", n: float = 0.0, source: str = "seed",
                 kind: str = "seed") -> None:
        self.cls, self.fixed_us, self.per_us, self.unit, self.n, self.source = cls, float(fixed_us), float(per_us), unit, float(n), source
        self.kind = kind if kind in ("measured", "explicit", "initial", "seed", "upper") else ("measured" if kind is True else "seed")

    @property
    def measured(self) -> bool:
        return self.kind in ("measured", "explicit")

    def __repr__(self) -> str:
        return f"ClassCost({self.describe()})"

    def describe(self) -> str:
        return f"{self.cls} {self.fixed_us:.4g}+{self.per_us:.4g}/{self.unit} us ({self.source})"


def initial_cost(cls: str) -> Optional[ClassCost]:
    """The initial class cost of ``cls`` from :data:`SEED_ROUNDCLOCK_MS` (None for a class without a constant): ``fixed = (compute + put) /
    layers - per x lookups per layer`` at the seed boot's 48 rows, ``per`` = :data:`SEED_PER_LOOKUP_US` for both V100 classes (one
    kernel, one unit). The lookups per layer are the seed boot's planner-modelled ones (:data:`SEED_LOOKUPS_PER_LAYER`)."""
    ms = SEED_ROUNDCLOCK_MS.get(cls)
    if ms is None:
        return None
    lam = SEED_LOOKUPS_PER_LAYER[cls]
    fixed = max(0.0, (ms[0] + ms[1]) * 1e3 / SEED_LAYERS - SEED_PER_LOOKUP_US * lam)
    return ClassCost(cls, fixed, SEED_PER_LOOKUP_US, "lookups", 0.0,
                     f"initial constant {SEED_BOOT}: compute+put {ms[0]}+{ms[1]} ms at {SEED_ROUNDCLOCK_ROWS} rows, {lam:g} lookups per layer",
                     "initial")


def speed_rank(cls: str) -> int:
    """The class NAME's rank -- a TIE-BREAKER and the last fallback ONLY (no link rates known): the Marlin class 0 > other kernels on a fast link 1 >
    ``/slowlink`` 2. NOT the order source: that is the card's static link rate, :func:`flliper.srt.formhp_topology.class_rank_keys` /
    ``tier_rank_keys`` (the displacement ladder reads the same), handed in as ``rank`` below."""
    if cls.endswith("/slowlink"):
        return 2
    return 0 if kernel_of(cls) == KERNEL_MARLIN else 1


def rank_of(classes: Sequence[str], rank: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """``{class: key}`` (smaller = faster) for ``classes``: the link-rate keys of ``rank`` when it names EVERY class, else the name tie-breaker for all
    (never a mixture of the two scales)."""
    if rank is not None and all(c in rank and np.isfinite(float(rank[c])) for c in classes):
        return {c: float(rank[c]) for c in classes}
    return {c: float(speed_rank(c)) for c in classes}


def apply_floor(by_class: Dict[str, ClassCost], rank: Optional[Mapping[str, float]] = None) -> List[str]:
    """A1 (monotony by card speed, formhp-classcost-lookup-1107 on the 230v7e evidence): a slower class NEVER costs less than a faster one over the whole
    work range. The store loaded marlin/bf16 74.1 + 2.393/distinct and sm70 63.8 + 4.359/distinct: below ~5 distinct experts per layer the model priced
    the V100 CHEAPER than the 3080 -- exactly the decode range bs1-6 -- and the swaps moved hot experts onto the V100 (PEERSKEW last_share of the V100 seats
    0.35-0.49 at swaps=1 against 0.06-0.23 at swaps=0). The cost curve is ``fixed x P + per x units``: the floor is COMPONENTWISE, ``fixed_slow >=
    fixed_fast`` and ``per_slow >= per_fast`` for EVERY faster class of the SAME unit, which gives ``cost_slow(d) >= cost_fast(d)`` for every d and P.
    "Faster" = the card's static link rate (``rank``, :func:`flliper.srt.formhp_topology.class_rank_keys`; classes of EQUAL key are one pool, no floor
    between them; no ``rank`` for every class: the name tie-breaker, :func:`speed_rank`). Applied in rank order, so a raised class floors the next.
    Against EVERY faster class -- an ``upper`` one included: its ceiling is the floor of the slower classes (conservative: it moves load away from the V100);
    a slow ``upper`` class is raised too; only an ``explicit`` value was set by hand and stays. -> notes ``"<class> ... (raised to <faster class>)"``."""
    notes: List[str] = []
    key = rank_of(list(by_class), rank)
    for cls, c in sorted(by_class.items(), key=lambda kv: (key[kv[0]], kv[0])):
        if c.kind == "explicit":
            continue
        fast = [(k, v) for k, v in by_class.items() if key[k] < key[cls] - 1e-12 * max(abs(key[cls]), 1.0) and v.unit == c.unit]
        if not fast:
            continue
        f_src = max(fast, key=lambda kv: kv[1].fixed_us)
        p_src = max(fast, key=lambda kv: kv[1].per_us)
        parts = []
        if c.per_us < p_src[1].per_us:
            parts.append(f"per {c.per_us:.4g} -> {p_src[1].per_us:.4g}")
            c.per_us = p_src[1].per_us
        if c.fixed_us < f_src[1].fixed_us:
            parts.append(f"fixed {c.fixed_us:.4g} -> {f_src[1].fixed_us:.4g}")
            c.fixed_us = f_src[1].fixed_us
        if parts:
            to = p_src[0] if any(x.startswith("per") for x in parts) else f_src[0]
            notes.append(f"{cls} {', '.join(parts)} (raised to {to})")
            c.source += f"; floor: raised to {to}"
    return notes


def floored_to(notes: Sequence[str], cls: str) -> Optional[str]:
    """The faster class ``cls`` was raised to according to :func:`apply_floor`'s notes, or None."""
    for n in notes:
        if n.startswith(cls + " ") and "(raised to " in n:
            return n[n.rindex("(raised to ") + len("(raised to "):-1]
    return None


def equal_work_speeds(by_class: Mapping[str, ClassCost], ops: Mapping[str, Tuple[float, float]],
                      rank: Optional[Mapping[str, float]] = None, extra: Optional[Mapping[str, float]] = None) -> Optional[Dict[str, Dict[str, Any]]]:
    """formhp-cascade-x4cost-1107: the swap CASCADE's per-class speed, out of the SAME class model the boot placement uses
    (:class:`ClassCost` ``fixed x P(request) + per x units``, the A1 floor :func:`apply_floor` included) -- every class priced at EQUAL WORK.

    ``ops`` = per class the live operating point ``(touched experts per layer window, chance the class has a request)``. The cascade's old
    speed was ``best window cost / own window cost`` taken at each class's OWN load (230v6b: x16 and x4 window costs 121 / 129 us at
    3.8 / 2.6 touched experts -> speed 0.86 / 0.81): a class that carries FEWER experts looked as fast as one that carries more, and the
    planner's load per bandwidth then sent the slow-link card the load of a card 94 % as fast (PEERSKEW last_share of the x4 73-82 %). Here
    every class is priced at the SAME work -- the mean touched-expert count ``d_ref`` AND the mean request chance ``p_ref`` of the classes
    (review F1: with the class's own chance the dear fixed part -- the request and the put over a slow link -- of a card with few experts
    was discounted again: bs1 x16 fixed 60 / per 15 / d 0.6 / p 0.45 against x4 fixed 120 / per 15 / d 0.3 / p 0.25 gave x4 / x16 = 0.92,
    at p_ref 0.35 it is 0.57): ``t_c = fixed_c p_ref + per_c d_ref`` (fixed part = request + the rows-proportional put over the card's
    link, per part = the kernel), ``speed_c = min t / t_c`` in ``[0.05, 1]``.

    -> ``{class: {speed, t_us, fixed_us, per_us, d_ref, p_ref, d_own, p_own, source, floor}}``; None when a class has no operating point, the
    units differ or a cost is not a finite non-negative number (the caller then keeps the scale it last had -- the link rates before the
    first measured one)."""
    costs = {c: ClassCost(v.cls, v.fixed_us, v.per_us, v.unit, v.n, v.source, v.kind) for c, v in by_class.items()}
    if not costs or len({v.unit for v in costs.values()}) != 1:
        return None   # a fixed part is only comparable inside one unit
    for v in costs.values():
        if not (np.isfinite(v.fixed_us) and np.isfinite(v.per_us)) or v.fixed_us < 0.0 or v.per_us < 0.0:
            return None
    ds, ps = [], []
    for c in costs:
        op = ops.get(c)
        if op is None or not (np.isfinite(float(op[0])) and float(op[0]) > 0.0) or not np.isfinite(float(op[1])):
            return None
        ds.append(float(op[0]))
        ps.append(min(1.0, max(0.0, float(op[1]))))
    floors = apply_floor(costs, rank)
    d_ref, p_ref = sum(ds) / len(ds), sum(ps) / len(ps)
    # formhp-classcost-lookup-1107: ``extra`` = the class's PREFILL price per layer window in decode-equivalent us (:func:`prefill_terms` ``seat_us_layer``): a seat
    # that takes many prefill rows is dearer in the speed the cascade balances by -- the same number the plan's :class:`PrefillPrice` weighs
    t = {c: v.fixed_us * p_ref + v.per_us * d_ref + float((extra or {}).get(c, 0.0)) for c, v in costs.items()}
    pos = [x for x in t.values() if x > 0.0]
    if not pos:
        return None
    best = min(pos)
    sp = {c: (max(0.05, min(1.0, best / t[c])) if t[c] > 0.0 else 1.0) for c in costs}
    # review R3: the NET of the order -- a slower class (by the card's link rate) is never FASTER than any faster one (the floor above already makes the
    # costs monotone at equal work; this holds the speeds even where the operating points differ)
    key = rank_of(list(costs), rank)
    for c in sorted(costs, key=lambda k: (key[k], k)):
        for f in costs:
            if key[f] < key[c] - 1e-12 * max(abs(key[c]), 1.0):
                sp[c] = min(sp[c], sp[f])
    return {c: {"speed": sp[c], "t_us": t[c], "fixed_us": costs[c].fixed_us,
                "per_us": costs[c].per_us, "d_ref": d_ref, "p_ref": p_ref, "d_own": float(ops[c][0]),
                "p_own": min(1.0, max(0.0, float(ops[c][1]))), "source": costs[c].source, "unit": costs[c].unit, "prefill_us": float((extra or {}).get(c, 0.0)),
                "floor": next((n for n in floors if n.startswith(c + " ")), "")} for c in costs}


class ClassCosts:
    """The per-class costs of a boot, for its partner seats in seat order. ``measured`` = a class comes from a gated store fit or an explicit
    value; ``scales_ready`` = any class is not the plain topology seed (the planner's per-seat scales then come from here, else from the
    topology: byte for byte the model of before)."""

    def __init__(self, by_class: Mapping[str, ClassCost], seat_class: Sequence[str], reference: str, source: str, key: str = "",
                 notes: Sequence[str] = (), topo_scales: Optional[Sequence[Tuple[float, float]]] = None,
                 rank: Optional[Mapping[str, float]] = None) -> None:
        #: the classes' link-rate keys (smaller = faster, ``formhp_topology.class_rank_keys``): THE order the monotony rules read (None: the name tie-breaker)
        self.rank = dict(rank) if rank else None
        #: the topology scales per seat (``formhp_topology.seat_scales``): what a seat priced in another unit than the reference keeps
        self.topo_scales = tuple((float(a), float(b)) for a, b in topo_scales) if topo_scales is not None else tuple((1.0, 1.0) for _ in seat_class)
        self.by_class = dict(by_class)
        self.seat_class = tuple(seat_class)
        self.reference = reference
        self.source = source
        self.key = key
        self.notes = list(notes)
        self.measured = any(c.measured for c in self.by_class.values())
        self.scales_ready = any(c.kind != "seed" for c in self.by_class.values())

    def seat_cost(self, seat: int) -> ClassCost:
        return self.by_class[self.seat_class[int(seat)]]

    def seat_scales(self) -> Tuple[Tuple[float, float], ...]:
        """Per seat (compute_scale, fixed_scale) = (per_us / reference per_us, fixed_us / reference fixed_us): the multipliers of
        ``BranchCosts.peer_us`` / ``peer_fixed_us`` -- ``formhp_topology.seat_scales``'s form, what
        ``formhp_layer_slots.with_peer_cards(.., seat_scale=..)`` takes. BOTH only against a reference of the SAME unit (a lookups-priced
        V100 against the distinct-priced 3080 has no comparable fixed part either: the fit's intercept depends on the unit): such a seat keeps
        its TOPOLOGY scale (link-rate guess; (1, 1) would price a V100 like a 3080)."""
        ref = self.by_class[self.reference]
        out = []
        for i, cls in enumerate(self.seat_class):
            c = self.by_class[cls]
            if c.unit != ref.unit:
                out.append(self.topo_scales[i])
                continue
            a = (c.per_us / ref.per_us) if ref.per_us > 0 else 1.0
            b = (c.fixed_us / ref.fixed_us) if ref.fixed_us > 0 else 1.0
            # review R1: a seat SLOWER than the reference (by the card's link rate) never gets a scale below 1 -- a reference known only by its ceiling
            # (``upper``: b_ub, a 0) would otherwise make a V100 fit (120 + 3.0 against 0 + 4.0) look cheaper than the 3080 (scale 0.75) and the plan
            # would deal it MORE; with an ``upper`` reference the TOPOLOGY scale is the lower bound
            key = rank_of(list(self.by_class), self.rank)
            if key[cls] > key[self.reference] + 1e-12 * max(abs(key[self.reference]), 1.0):
                a, b = max(a, 1.0), max(b, 1.0)
                if ref.kind == "upper":
                    a, b = max(a, float(self.topo_scales[i][0])), max(b, float(self.topo_scales[i][1]))
            out.append((float(a), float(b)))
        return tuple(out)

    def describe(self) -> str:
        return "; ".join(self.by_class[c].describe() for c in dict.fromkeys(self.seat_class)) + \
            f" | seats {','.join(self.seat_class)} | reference {self.reference} | {self.source}" + \
            (f" | floor: {'; '.join(self.notes)}" if self.notes else "")


def parse_override_rates(text: str) -> Dict[str, float]:
    """``FLLIPER_FORMHP_CLASS_COST_US``'s fourth number, ``<class>=<fixed_us>,<per_us>,<unit>,<GB/s>``: the rate of the card's link when that price was measured. {class: GB/s}; without one the price
    holds at any rate."""
    out: Dict[str, float] = {}
    for part in str(text or "").split(";"):
        key, _, val = part.strip().partition("=")
        f = [x.strip() for x in val.split(",")]
        if key.strip() and len(f) > 3 and f[3]:
            rate = float(f[3])
            if not 0.0 < rate < float("inf"):
                raise ValueError(f"{ENV_US}: {part.strip()!r}: {f[3]!r} is no link rate in GB/s")
            out[key.strip()] = rate
    return out


def at_link_rate(cls: str, over: Mapping[str, Tuple[float, float, str]], rates: Mapping[str, float], link: float) -> Optional[Tuple[float, float]]:
    """FORMHP-PEER-LINK: the explicit price of class ``cls`` at the link rate ``link`` this start measured: (fixed us, us a unit), or None = as written.

    A window on a partner is its kernel's time and the bytes that cross its link, so a price is a straight line in 1 / rate, and two prices of ONE kernel at two rates are that line: the same card type
    in a wide slot and in a narrow one (``<kernel>`` and ``<kernel>/slowlink``). One price alone does not tell how much of it the link is: it stays."""
    kernel = cls[: -len("/slowlink")] if cls.endswith("/slowlink") else cls
    at = [(rates[c], over[c]) for c in (kernel, kernel + "/slowlink") if c in over and rates.get(c, 0.0) > 0.0 and over[c][2] == over[cls][2]]
    if len(at) != 2 or not float(link) > 0.0 or abs(at[0][0] - at[1][0]) < 0.05 * at[0][0]:
        return None
    (r1, p1), (r2, p2) = at
    x = (1.0 / float(link) - 1.0 / r1) / (1.0 / r2 - 1.0 / r1)
    fast = p1 if r1 > r2 else p2
    # (a link faster than the faster of the two takes nothing off the kernel's own time that nobody measured: half of the faster price is the floor)
    return tuple(max(0.5 * fast[i], p1[i] + x * (p2[i] - p1[i])) for i in (0, 1))


def parse_override(text: str) -> Dict[str, Tuple[float, float, str]]:
    """``FLLIPER_FORMHP_CLASS_COST_US``: ``<class>=<fixed_us>,<per_us>[,<unit>[,<GB/s>]];...`` (the class names of :func:`class_name`; the fourth number: :func:`parse_override_rates`)."""
    out: Dict[str, Tuple[float, float, str]] = {}
    for part in str(text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition("=")
        f = [x.strip() for x in val.split(",")]
        if not key.strip() or len(f) < 2:
            raise ValueError(f"{ENV_US}: {part!r} is not <class>=<fixed_us>,<per_us>[,<unit>]")
        unit = f[2] if len(f) > 2 and f[2] else "distinct"
        if unit not in UNITS:
            raise ValueError(f"{ENV_US}: unit {unit!r} is not one of {UNITS}")
        out[key.strip()] = (float(f[0]), float(f[1]), unit)
    return out


def class_costs_for(cards: Sequence[Any], base: Any, *, key: str = "", path: Optional[str] = None,
                    env: Optional[Mapping[str, str]] = None) -> ClassCosts:
    """The class costs of this boot's partner ``cards``, per class: the explicit ``FLLIPER_FORMHP_CLASS_COST_US``; else the MEASURED
    tier-cost store entry of ``key`` (``formhp_tier_cost.class_costs``) if its fit passes :func:`fit_quality` (a rejected fit is named and
    treated as no measurement); else the INITIAL constant of the class (:func:`initial_cost`, the ROUNDCLOCK of :data:`SEED_BOOT`); else the SEED =
    the tier-cost ``base`` peer cost times the card's ``seat_scales`` (the model of before). Then the per-unit floor (:func:`apply_floor`)."""
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as _topo

    env = os.environ if env is None else env
    seats = tuple(class_name(c) for c in cards)
    sc = _topo.seat_scales(cards, env)
    over = parse_override(str(env.get(ENV_US, "") or ""))
    rates = parse_override_rates(str(env.get(ENV_US, "") or ""))
    spath = path or tc.store_path(env)
    ent = tc.lookup(key, spath) if key else None
    meas = _entry_class_costs(ent) if ent else {}
    seeds = read_seed(key, seed_path(env)) if key else {}
    by: Dict[str, ClassCost] = {}
    for s, c in enumerate(cards):
        cls = seats[s]
        if cls in by:
            continue
        why = ""
        if cls in over:
            f, p, u = over[cls]
            said = f"explicit {ENV_US}"
            now = at_link_rate(cls, over, rates, float(c.link_gbs)) if getattr(c, "link_measured", False) else None
            if now is not None:
                said += f": {f:g}+{p:g} at {rates[cls]:g} GB/s, taken at the {float(c.link_gbs):.3g} this start measured"
                f, p = now
            by[cls] = ClassCost(cls, f, p, u, 0.0, said, "explicit")
            continue
        lkm = _entry_lookup_class(ent, cls) if ent else None
        if lkm is not None:   # formhp-classcost-lookup-1107: the per-LOOKUP fit of a previous boot (legs' censoring handled) before the per-expert one
            k = ((ent or {}).get("lookup_classes") or {}).get(cls, {}).get("starts")     # v100-1225: its slope is the mean over so many starts
            by[cls] = ClassCost(cls, lkm[0], lkm[1], "lookups", lkm[2],
                                f"measured per lookup{' (UPPER bound b_ub: legs almost all censored)' if lkm[3] == 'upper' else ''}{f' (slope over {k} starts)' if k else ''} "
                                f"{os.path.basename(spath)} boot={(ent or {}).get('boot', '?')}", "upper" if lkm[3] == "upper" else "measured")
            continue
        stored = ((ent or {}).get("lookup_classes") or {}).get(cls)
        if isinstance(stored, dict) and stored.get("status") != "upper" and stored.get("was") != "upper" and tc.wide_price(stored):     # v100-1226
            why = f"the store's price is not read, its error is larger than itself ({float(stored['per_lookup_us']):.3g} +- {float(stored['se_us']):.3g} us/lookup); "
        elif cls in meas:   # formhp-classcost-lookup-1107: the per-DISTINCT entry is no longer read (230v7e: it priced the V100 below the 3080 at d <= 5)
            why = "per-distinct store entry not read (per lookup or a named seed instead); "
        sd = seeds.get(cls)
        if isinstance(sd, dict) and all(k in sd for k in ("fixed_us", "per_us", "unit")) and sd["unit"] in UNITS:
            by[cls] = ClassCost(cls, float(sd["fixed_us"]), float(sd["per_us"]), str(sd["unit"]), float(sd.get("n", 0.0)),
                                f"{why}online seed {os.path.basename(seed_path(env))} boot={sd.get('boot', '?')}", "initial")
            continue
        init = initial_cost(cls)
        if init is not None:
            init.source = why + init.source
            by[cls] = init
            continue
        a, b = sc[s]
        by[cls] = ClassCost(cls, float(base.peer_fixed_us) * b, float(base.peer_us) * a, "distinct", 0.0,
                            f"{why}seed: tier-cost peer {base.peer_fixed_us:.4g}+{base.peer_us:.4g} x seat scales x{a:.3g}/x{b:.3g}")
    rank = _topo.class_rank_keys(cards, seats)   # THE order: the cards' static link rates (the ladder reads the same key); {} classes without a rate -> name tie-breaker
    notes = apply_floor(by, rank or None)
    srcs = sorted({c.kind for c in by.values()})
    return ClassCosts(by, seats, seats[reference_seat(cards)], "+".join(srcs), key, notes, sc, rank or None)


# ---------------------------------------------------------------------------------------------------------------------------
# offline seed writer: PEERSKEW arrivals x SEAT-HITS -> per class costs in the tier-cost store format
# ---------------------------------------------------------------------------------------------------------------------------
_NUM = r"([-\d.,nan]+)"


def _vec(s: str) -> List[float]:
    out = []
    for x in s.split(","):
        try:
            out.append(float(x))
        except ValueError:
            out.append(float("nan"))
    return out


_TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def _ts(line: str) -> float:
    m = _TS.match(line)
    return time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) if m else 0.0


def parse_peerskew(line: str) -> Optional[Dict[str, Any]]:
    """A rank-0 N-seat FORMHP-PEERSKEW line -> {'t', 'seats': [per-layer median arrival us per seat]}."""
    if "FORMHP-PEERSKEW rank=0" not in line or "seat0_med_us=" not in line:
        return None
    seats, k = [], 0
    while True:
        m = re.search(rf"seat{k}_med_us={_NUM}", line)
        if not m:
            break
        seats.append(_vec(m.group(1)))
        k += 1
    return {"t": _ts(line), "seats": seats}


def parse_seat_hits(line: str) -> Optional[Dict[str, Any]]:
    if MARK_HITS + " rank=" not in line or "rows_med=" not in line:
        return None
    n = int(re.search(r"seats=(\d+)", line).group(1))
    return {"t": _ts(line), "rows": float(re.search(r"rows_med=([\d.]+)", line).group(1)),
            "distinct": [_vec(re.search(rf"seat{j}_distinct_med={_NUM}", line).group(1)) for j in range(n)],
            "lookups": [_vec(re.search(rf"seat{j}_lookups_med={_NUM}", line).group(1)) for j in range(n)]}


def pair_windows(lines: Sequence[str], max_dt_s: float = 120.0) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Every PEERSKEW window with the SEAT-HITS window nearest in time (each used once). Both carry per-layer medians of a few dozen sampled
    rounds of the same stretch of load, not the same rounds -- the pairing is by time."""
    sk = [p for p in (parse_peerskew(l) for l in lines) if p]
    ht = [p for p in (parse_seat_hits(l) for l in lines) if p]
    out, used = [], set()
    for s in sk:
        cand = [(abs(h["t"] - s["t"]), i) for i, h in enumerate(ht) if i not in used and abs(h["t"] - s["t"]) <= max_dt_s]
        if cand:
            _dt, i = min(cand)
            used.add(i)
            out.append((s, ht[i]))
    return out


def min_r2() -> float:
    """``FLLIPER_FORMHP_CLASS_COST_MIN_R2`` (0.3): the centred r2 an offline class fit needs (A1) -- with a regressor span of >= 10 % (std / mean
    of the experts) and n >= 30 points; below it the class is 'rejected' with the reason and nothing is written."""
    return _env_f(ENV_MIN_R2, 0.3)


def fit_from_logs(lines: Sequence[str], cards: Sequence[Any], skip_layers: Sequence[int] = (0,)) -> Dict[str, Any]:
    """Per class ``arrival = fixed + per x units`` over the paired windows (p = 1, ``formhp_tier_cost.Fit2``, layer 0 = the round's start left
    out; the seats of one class pool their points) -> ``{class: {status, fixed_us, per_expert_us, n, r2, span, rms_us, sse: {unit: sse},
    sums}}`` in the DISTINCT unit (the tier-cost store's) plus the lookups residual for comparison. A1 gate: ``status`` is ``fit`` only with
    r2 >= :func:`min_r2`, a regressor span >= 10 % and n >= 30 -- else ``rejected`` with ``why`` (merge_into_entry writes none of those)."""
    from flliper.srt import formhp_tier_cost as tc

    names = [class_name(c) for c in cards]
    fits = {n: {u: tc.Fit2() for u in UNITS} for n in dict.fromkeys(names)}
    pts: Dict[str, List[Tuple[float, float]]] = {n: [] for n in fits}
    for s, h in pair_windows(lines):
        if len(s["seats"]) < len(cards) or len(h["distinct"]) < len(cards):
            continue
        for j, cls in enumerate(names):
            for l, y in enumerate(s["seats"][j]):
                if l in skip_layers or l >= len(h["distinct"][j]):
                    continue
                d, k = h["distinct"][j][l], h["lookups"][j][l]
                if np.isfinite(y) and np.isfinite(d) and np.isfinite(k):
                    fits[cls]["distinct"].add(1.0, float(d), float(y))
                    fits[cls]["lookups"].add(1.0, float(k), float(y))
                    pts[cls].append((float(d), float(y)))
    out: Dict[str, Any] = {}
    for cls, f in fits.items():
        ab = f["distinct"].solve()
        if ab is None:
            out[cls] = {"status": "rejected", "why": "not identified (n / rank)", "n": round(f["distinct"].n, 2)}
            continue
        d = np.asarray([x for x, _ in pts[cls]])
        y = np.asarray([v for _, v in pts[cls]])
        sse = {u: (f[u]._sse(*f[u].solve()) if f[u].solve() else None) for u in UNITS}
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - sse["distinct"] / sst if sst > 0 else 0.0
        span = float(d.std() / d.mean()) if d.mean() > 0 else 0.0
        why = ""
        if f["distinct"].n < 30:
            why = f"n={f['distinct'].n:.0f} < 30"
        elif span < 0.10:
            why = f"regressor span {span:.2f} < 0.10"
        elif r2 < min_r2():
            why = f"r2 {r2:.2f} < {min_r2():g}"
        out[cls] = {"status": "rejected" if why else "fit", "why": why, "fixed_us": round(ab[0], 3), "per_expert_us": round(ab[1], 4),
                    "n": round(f["distinct"].n, 2), "r2": round(r2, 3), "span": round(span, 3),
                    "rms_us": round(float(np.sqrt(max(0.0, sse["distinct"]) / max(1.0, f["distinct"].n))), 2),
                    "sse": sse, "sums": f["distinct"].to_list(), "carried": 0.0, "rejected": 0}
    return out


def merge_into_entry(entry: Mapping[str, Any], fits: Mapping[str, Any], cards: Sequence[Any]) -> Dict[str, Any]:
    """The tier-cost entry ``entry`` (host / cpu / ... untouched) with the class fits written in the ``class_costs`` store format:
    ``peer`` = the reference class (seat 0's), ``peer_classes/<class>`` the others, ``peer_class_of_tier``, ``peer_ref_class``."""
    from flliper.srt.formhp_placement import peer_tier

    names = [class_name(c) for c in cards]
    ref = names[0]
    out = dict(entry)
    fits = {c: f for c, f in fits.items() if f.get("status") == "fit"}   # A1: a rejected class is never written as measured
    keep = ("fixed_us", "per_expert_us", "status", "n", "sums", "carried", "rejected")
    if ref in fits:
        out["peer"] = {k: fits[ref][k] for k in keep}
    pcs = {c: {k: f[k] for k in keep} for c, f in fits.items() if c != ref}
    if pcs:
        out["peer_classes"] = pcs
    out["peer_class_of_tier"] = {str(peer_tier(s)): n for s, n in enumerate(names)}
    out["peer_ref_class"] = ref
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# placement: the external cards share the cold end by level layer time
# ---------------------------------------------------------------------------------------------------------------------------
class WindowModel:
    """The cumulative work of the sorted heat at ``rows`` decode rows: per layer ``touch[l, r]`` = expected distinct experts among the ``r``
    hottest (``sum 1 - (1 - p)^R``, p = top_k x heat / layer sum, clipped below 1 -- ``WindowCurves``), ``look`` = the expected routed
    lookups (``R p``), ``logmiss`` = the log chance that NONE of them is touched; ``r`` may be fractional (linear in between), the
    experts ranked [a, b) in EVERY layer (the cold end the external cards hold, uniform counts)."""

    def __init__(self, heat: Any, *, top_k: int, rows: int) -> None:
        h = np.asarray(heat, dtype=np.float64)
        v = -np.sort(-h, axis=1)
        self.L, self.E = v.shape
        lsum = v.sum(axis=1, keepdims=True)
        p = np.divide(float(top_k) * v, lsum, out=np.zeros_like(v), where=lsum > 0)
        p = np.clip(p, 0.0, 1.0 - 1e-12)
        R = max(1, int(rows))
        self.rows = R
        z = np.zeros((self.L, 1))
        self._touch = np.concatenate([z, np.cumsum(1.0 - (1.0 - p) ** R, axis=1)], axis=1)
        self._look = np.concatenate([z, np.cumsum(R * p, axis=1)], axis=1)
        self._miss = np.concatenate([z, np.cumsum(R * np.log1p(-p), axis=1)], axis=1)
        self._miss1 = np.concatenate([z, np.cumsum(np.log1p(-p), axis=1)], axis=1)   # one token (prefill rows): the same, R = 1

    def _at(self, c: np.ndarray, r: float) -> np.ndarray:
        r = min(max(float(r), 0.0), float(self.E))
        i = min(int(np.floor(r)), self.E - 1)
        f = r - i
        return c[:, i] * (1.0 - f) + c[:, i + 1] * f

    def units(self, a: float, b: float, unit: str) -> float:
        """Layer-summed units of the experts ranked [a, b) in every layer."""
        c = self._touch if unit == "distinct" else self._look
        return float((self._at(c, b) - self._at(c, a)).sum())

    def hit_layers(self, a: float, b: float) -> float:
        """Layer-summed chance that ONE token's top-k hits the block [a, b) (SUM_l 1 - exp(sum log(1 - p))): the expected number of layers a
        prefill row reaches a card holding that block -- times the chunk's tokens = the rows a COMPACT card receives per chunk."""
        return float((1.0 - np.exp(self._at(self._miss1, b) - self._at(self._miss1, a))).sum())

    def requests(self, a: float, b: float) -> float:
        """Layer-summed chance that the block [a, b) carries a request (SUM_l 1 - exp(logmiss)): the layers a fixed per-request cost is paid."""
        return float((1.0 - np.exp(self._at(self._miss, b) - self._at(self._miss, a))).sum())


def _seq_fill(caps: Sequence[int], take: int) -> List[int]:
    """The sequential fill (first card up to its capacity, then the next): only the ExternalBalance fallback when no base split is handed in."""
    out, rest = [], int(take)
    for c in caps:
        n = min(int(c), rest)
        out.append(n)
        rest -= n
    return out


ENV_PF_SHARE = "FLLIPER_FORMHP_CLASS_COST_PREFILL_SHARE"
#: INITIAL CONSTANTS of the prefill price (named, with source; no online fit exists yet -- no log carries prefill ms per card, see the report):
#: * the prefill share of the load's wall time: 230v5m D.log (boot_weg2_dkrnfnvfp4bbar1sw311070809_..._080951.D.log, 07.11.2026): PREFILLCLOCK wall
#:   189 s against DSTEP 40512 rounds x median wall = 1156 s -> 0.14 (a test load; the agent load is more prefill-heavy -- override with
#:   ``FLLIPER_FORMHP_CLASS_COST_PREFILL_SHARE``);
#: * the decode round wall the share is spread over: the same log's DSTEP wall median at 48 rows, 42.5 ms;
#: * the prefill chunk wall: the chunk tokens / 6648 tok/s (the plan's best-value PREFILLCLOCK acceptance, plan-5k P1/PF1 "tok/s >= 6648").
PREFILL_SHARE_INITIAL = 0.15
DECODE_ROUND_US_INITIAL = 42500.0
PREFILL_TOK_S_INITIAL = 6648.0
PREFILL_SOURCE = ("initial constants: share 0.15 (230v5m D.log PREFILLCLOCK 189 s vs DSTEP 1156 s = 0.14, rounded up), decode round 42.5 ms "
                  "(DSTEP wall median at 48 rows, same log), chunk wall = tokens / 6648 tok/s (PREFILLCLOCK best value)")


def seat_arrivals(seats: Mapping[int, Mapping[str, float]], order: str = "serial") -> Dict[int, Dict[str, Any]]:
    """formhp-classcost-lookup-1107: per seat the ARRIVAL LATENCY of its partial in one prefill round -- ``lat_ms`` = request -> flag seen, summed over the chunk
    windows (the collect's t0 is the request) -- and whether it is CENSORED. This (not the leave-one-out marginal) is what a level split equalises (review A1).
    ``arr_ms`` in the seat's note (the collect that serves the seats in COMPLETION order, ``collect_order == "arrival"``, writes the absolute arrival, summed over
    the windows) is taken as is: uncensored. Without it (the serial collect, seats 0, 1, 2, 3 in order, ``pull=False``) the arrival is rebuilt from the host's own
    chain: the host reaches seat k at ``reach_k`` = the earlier seats' spin + pull; a seat with spin > 0 arrived at ``reach_k + spin_k`` (exact), a seat with no spin
    was already in before the host got there -- its arrival is only known to be <= ``reach_k``: LEFT-CENSORED at ``reach_k`` (``cens_ms`` = reach, ``lat_ms`` = reach).
    -> ``{seat: {lat_ms, cens_ms (None = exact), reach_ms, spin_ms, pull_ms}}``."""
    ids = sorted(int(k) for k in seats)
    sp = {k: max(0.0, float(seats[k].get("spin_ms", 0.0))) for k in ids}
    pu = {k: max(0.0, float(seats[k].get("pull_ms", 0.0))) for k in ids}
    tol_ms = 1e-3
    out: Dict[int, Dict[str, Any]] = {}
    if order == "arrival" and all("arr_ms" in seats[k] for k in ids) and ids:
        for k in ids:
            lat = max(0.0, float(seats[k]["arr_ms"]))
            # formhp-pfcollect-1107: ``arr_cens_ms`` = the part of arr_ms the host booked while it was NOT blocked for the flag (the flag was already
            # in when it looked, e.g. it came during the read of the seat before): an UPPER bound. A seat whose arrival is ALL such time is
            # left-censored at it (it was in by then); a seat with an exact (blocked-for) share keeps its arrival as it is.
            cn = float(seats[k].get("arr_cens_ms", 0.0) or 0.0)
            cens = lat if (cn > tol_ms and cn >= 0.999 * lat) else None
            out[k] = {"lat_ms": lat, "cens_ms": cens, "reach_ms": None, "spin_ms": sp[k], "pull_ms": pu[k]}
        return out
    t = 0.0
    for k in ids:                      # the serial chain
        if sp[k] > tol_ms:
            out[k] = {"lat_ms": t + sp[k], "cens_ms": None, "reach_ms": t, "spin_ms": sp[k], "pull_ms": pu[k]}
        else:
            out[k] = {"lat_ms": t, "cens_ms": t, "reach_ms": t, "spin_ms": sp[k], "pull_ms": pu[k]}
        t += sp[k] + pu[k]
    return out


def _replay_ms(ids: Sequence[int], arr: Mapping[int, float], pu: Mapping[int, float], order: str, skip: Optional[int] = None) -> float:
    """Collect completion time of the seats ``ids`` (without ``skip``): serial = seat order, arrival = arrival order (credit at once)."""
    seq = [k for k in ids if k != skip]
    if order == "arrival":
        seq.sort(key=lambda k: (arr[k], k))
    t = 0.0
    for k in seq:
        t = max(t, arr[k]) + pu[k]
    return t


def seat_marginals(seats: Mapping[int, Mapping[str, float]], order: str = "serial") -> Dict[int, Dict[str, Any]]:
    """formhp-classcost-lookup-1107: the SEAT MARGINAL time of one prefill round -- the time the collect would be SHORTER without the seat (leave one out), from
    the arrivals of :func:`seat_arrivals` replayed in the collect's order -- and the CRITICAL seat = the one that ARRIVED LAST (review A2: in the
    completion-order collect a spin is only the gap to the previous arrival, 300 / 320 ms arrivals have the spins 300 and 20, the critical one is the 320).
    NOT the price a level split equalises (the max is already in the minimax: a non-critical seat costs 0, gets load until it is critical, then jumps -- the
    oscillation over boots of review A1; the price is the arrival latency): it is the SWAP GAIN of one expert (what the pass gains when a seat takes less)
    and the display (``crit_share``). A censored seat's arrival is its lower bound ``reach``: it is critical only when no seat has an exact later arrival.
    -> ``{seat: {marg_ms, lat_ms, crit}}``."""
    ar = seat_arrivals(seats, order)
    ids = sorted(ar)
    arr = {k: (0.0 if ar[k]["cens_ms"] is not None else float(ar[k]["lat_ms"])) for k in ids}   # a censored seat was already in: arrival 0 in the replay
    pu = {k: float(ar[k]["pull_ms"]) for k in ids}
    total = _replay_ms(ids, arr, pu, order)
    exact = [k for k in ids if ar[k]["cens_ms"] is None]
    last = max(exact, key=lambda k: (arr[k], k), default=None)
    out: Dict[int, Dict[str, Any]] = {}
    for k in ids:
        without = _replay_ms(ids, arr, pu, order, skip=k)
        out[k] = {"marg_ms": max(0.0, total - without), "lat_ms": None if ar[k]["cens_ms"] is not None else arr[k], "crit": k == last}
    return out


def hit_probability(share: float, n_per_layer: float) -> Optional[float]:
    """The per-expert, per-token, per-layer probability ``q`` that a seat holding ``n_per_layer`` experts of a layer is hit, from its MEASURED hit share
    of the (row, layer) pairs: ``1 - (1 - q)^n = share`` -> ``q = 1 - (1 - share)^(1/n)``. Prefill routing is far flatter than the decode heat the
    plan ranks by (230v7e: modelled x4 hit share 0.019 against 0.59-0.74 measured), so the hit share is calibrated, not modelled. None without a usable pair."""
    if not (np.isfinite(share) and np.isfinite(n_per_layer)) or n_per_layer <= 0.0 or share <= 0.0:
        return None
    return float(1.0 - (1.0 - min(float(share), 0.999999)) ** (1.0 / float(n_per_layer)))


def hit_layers_cal(q: float, n_per_layer: float, layers: float) -> float:
    """Layer-summed hit chance of a seat with ``n_per_layer`` experts per layer at the calibrated per-expert probability ``q``: ``L (1 - (1 - q)^n)`` --
    monotone in n, saturating (the marginal of one more expert falls as the seat fills)."""
    return float(layers) * (1.0 - (1.0 - float(q)) ** max(0.0, float(n_per_layer)))


class PrefillPrice:
    """The PREFILL price of the external cards that receive COMPACT rows (and, once measured, of the FULL seats: shown, not weighed) (``formhp_prefill_compact``: only the rows whose top-k hit the card's
    experts cross its link, request + partial per row). Per seat: ``us_per_row`` = host-side microseconds per hit row and layer -- the SEED is
    bytes per row / link (GB/s) (bytes per row = request 2 H + 8 K + partial H x the prefill partial bytes, the figure ``CompactStats`` books
    as saved per row), the FIT (:class:`PrefillClock`) is the card's measured host-thread ms per hit row (spin for its flag + read + add);
    a seat without a compact role or without a link has None (its prefill cost does not depend on its placement). One chunk costs the card
    ``chunk_tokens x hit_layers x us_per_row``; busy fraction = (1 - share) D / T_round + share P / T_chunk, so a prefill microsecond counts
    ``w = share / (1 - share) x T_round / T_chunk`` decode-microseconds (:meth:`weight`). ``src`` names where each quantity came from
    (initial / measured / explicit); ``seed_us_per_row`` keeps the link-based seed beside a fitted value. Generic: no card names."""

    def __init__(self, us_per_row: Sequence[Optional[float]], chunk_tokens: int, share: float, round_us: float = DECODE_ROUND_US_INITIAL,
                 tok_s: float = PREFILL_TOK_S_INITIAL, source: str = PREFILL_SOURCE, *, seed_us_per_row: Optional[Sequence[Optional[float]]] = None,
                 src: Optional[Mapping[str, Any]] = None, full: Optional[Sequence[bool]] = None,
                 hit_q: Optional[Sequence[Optional[float]]] = None, surcharge_ms: Optional[Sequence[Optional[float]]] = None,
                 surcharge_tokens: Optional[Sequence[Optional[float]]] = None) -> None:
        #: nemochonk-1220 v11: per seat the MEASURED round surcharge of a COMPACT seat (ms per prefill round: its marginal time, PFSEAT
        #: ``marg_ms``) and the tokens of those rounds -- placement-independent (c20bfdd17a: 100.1 ms at 152 hit rows against 103.1 ms at 6862 in the boot
        #: before), so SHOWN and never weighed in the minimax (:meth:`ExternalBalance.prefill_us`); None = no surcharge measured
        self.surcharge_ms = [None if v is None else float(v) for v in (surcharge_ms if surcharge_ms is not None else [None] * len(us_per_row))]
        self.surcharge_tokens = [None if v is None else float(v) for v in (surcharge_tokens if surcharge_tokens is not None else [None] * len(us_per_row))]
        #: formhp-classcost-lookup-1107: per seat the MEASURED per-expert hit probability (:func:`hit_probability`); None = the modelled hit layers
        self.hit_q = [None if v is None else float(v) for v in (hit_q if hit_q is not None else [None] * len(us_per_row))]
        self.us_per_row = [None if v is None else float(v) for v in us_per_row]
        #: formhp-cost-store-1107: seats that get FULL prefill rows (every row of every layer) and are priced by their MEASURED host ms per dense
        #: row -- the rows do not depend on the placement, so the cost is a constant per chunk (``seat_us`` takes ``layers`` for them)
        self.full = [bool(v) for v in (full if full is not None else [False] * len(self.us_per_row))]
        self.seed_us_per_row = [None if v is None else float(v) for v in (seed_us_per_row if seed_us_per_row is not None else us_per_row)]
        self.chunk_tokens = max(1, int(chunk_tokens))
        self.share = min(0.95, max(0.0, float(share)))
        self.round_us = float(round_us)
        self.tok_s = float(tok_s)
        self.chunk_us = self.chunk_tokens / max(1.0, float(tok_s)) * 1e6
        self.source = source
        self.src = dict(src or {})

    def weight(self) -> float:
        return (self.share / (1.0 - self.share)) * (self.round_us / self.chunk_us) if self.share > 0 else 0.0

    def active(self) -> bool:
        return self.weight() > 0 and (any(v for v in self.us_per_row) or any(v for v in self.surcharge_ms))

    def surcharge_us(self, i: int) -> float:
        """v11: seat ``i``'s round surcharge in DECODE-EQUIVALENT us (its ms per prefill round, scaled to one chunk of ``chunk_tokens``); 0 without one."""
        s_ = self.surcharge_ms[i] if i < len(self.surcharge_ms) else None
        if not s_:
            return 0.0
        tok = (self.surcharge_tokens[i] if i < len(self.surcharge_tokens) else None) or float(self.chunk_tokens)
        return self.weight() * float(s_) * 1e3 * (float(self.chunk_tokens) / max(1.0, float(tok)))

    def seat_us(self, i: int, hit_layers: float, layers: float = 0.0, n: Optional[float] = None) -> float:
        v = self.us_per_row[i] if i < len(self.us_per_row) else None
        if not v:
            return self.surcharge_us(i)         # v11: a compact seat priced by its measured round surcharge (shown; the minimax leaves it out)
        if v and i < len(self.full) and self.full[i] and layers > 0:
            hit_layers = float(layers)          # a full seat is sent every row at every layer
        elif v and n is not None and layers > 0 and i < len(self.hit_q) and self.hit_q[i]:
            hit_layers = hit_layers_cal(self.hit_q[i], n, layers)   # the MEASURED hit share, calibrated at the seat's measured count (not the decode-heat model)
        return 0.0 if not v else self.weight() * self.chunk_tokens * float(hit_layers) * v

    def describe(self) -> str:
        sv = self.src or {}
        fl = [i for i, f in enumerate(self.full) if f]
        return (f"prefill price: share {self.share:g} [{sv.get('share', 'initial')}], decode round {self.round_us / 1e3:.1f} ms [{sv.get('round', 'initial')}], "
                f"chunk wall at {self.tok_s:.0f} tok/s [{sv.get('tok_s', 'initial')}], weight {self.weight():.4g} decode-us per chunk-us, chunk "
                f"{self.chunk_tokens} tokens, us per hit row per layer {[None if v is None else round(v, 2) for v in self.us_per_row]} "
                f"[seed {[None if v is None else round(v, 2) for v in self.seed_us_per_row]}; {sv.get('rows', 'seed')}]; hit q per expert {[None if v is None else round(v, 5) for v in self.hit_q]} [{sv.get('hit', 'modelled hit layers')}] ({self.source})"
                + (f"; compact seats priced by their MEASURED round surcharge {[None if v is None else round(v, 1) for v in self.surcharge_ms]} ms per prefill round "
                   "(PFSEAT marg_ms; placement-independent -- c20bfdd17a 100.1 ms at 152 hit rows, the boot before 103.1 ms at 6862 -- so SHOWN, not weighed in the "
                   "minimax)" if any(v for v in self.surcharge_ms) else "")
                + (f"; full seats (external index {fl}) are SHOWN with their measured constant per chunk but not weighed in the minimax "
                   "(a placement-independent constant changes no argmin: prefill and decode run one after the other)" if fl else ""))


def prefill_share() -> float:
    return min(0.95, max(0.0, _env_f(ENV_PF_SHARE, PREFILL_SHARE_INITIAL)))


def prefill_price_for(cards: Sequence[Any], n_external: int, *, hidden: int, top_k: int, chunk_tokens: int, part_bytes: int = 4,
                      share: Optional[float] = None, key: str = "", path: Optional[str] = None) -> Optional[PrefillPrice]:
    """The prefill price of the LAST ``n_external`` cards. A seat with COMPACT prefill rows (``formhp_prefill_compact.seat_prefill_rows``) is priced by its
    class's MEASURED round surcharge (``round_surcharge`` of the store, ``key`` / :func:`read_prefill`: the mean marginal ms per prefill round) -- shown, never
    weighed: it does not depend on the placement (nemochonk-1220 v11; before: a price per hit row, fit or bytes / link -- the link seed
    stays shown); a FULL seat by its measured host ms per dense row (shown, not weighed). Share / round / chunk rate: explicit
    ``FLLIPER_FORMHP_CLASS_COST_PREFILL_SHARE`` > measured > the initial constants. None when no seat is priced or the share is 0."""
    from flliper.srt.layers.moe import formhp_prefill_compact as _pc

    meas = read_prefill(key, path) if key else {}
    src: Dict[str, Any] = {}
    if share is not None:
        sh, src["share"] = float(share), "explicit"
    elif str(os.environ.get(ENV_PF_SHARE, "") or "").strip():
        sh, src["share"] = prefill_share(), "explicit"
    elif meas.get("share") is not None:
        sh, src["share"] = float(meas["share"]), "measured"
    else:
        sh, src["share"] = PREFILL_SHARE_INITIAL, "initial"
    round_us, src["round"] = (float(meas["round_us"]), "measured") if meas.get("round_us") else (DECODE_ROUND_US_INITIAL, "initial")
    tok_s, src["tok_s"] = (float(meas["tok_s"]), "measured") if meas.get("tok_s") else (PREFILL_TOK_S_INITIAL, "initial")
    bytes_row = 2 * int(hidden) + 8 * int(top_k) + int(hidden) * int(part_bytes)
    ext = range(len(cards) - int(n_external), len(cards))
    seed, us, fitted, full, hq, sur, stok, surs = [], [], [], [], [], [], [], []
    for s in ext:
        c = cards[s]
        link = float(getattr(c, "link_gbs", 0.0) or 0.0)
        compact = bool(getattr(c, "prefill", True)) and _pc.seat_prefill_rows(s, c) == "compact"
        v = bytes_row / (link * 1e3) if (compact and link > 0) else None
        seed.append(v)
        if compact:
            # nemochonk-1220 v11: a COMPACT seat is priced by its MEASURED round surcharge (PFSEAT marg_ms per prefill round), no longer per
            # hit row -- the price per hit row (10.76 us, fit PASS t=14.2 in the 1-Mio boot 20.12.) moved the x4 from 855 to 44 expert-layers (c20bfdd17a)
            # and its marginal stayed 100.1 ms at 152 hit rows against 103.1 ms at 6862: the cost of the seat is per round, not per row. A per-round constant
            # does not depend on the placement: shown, not weighed (the full seats' rule). Unmeasured: no prefill price for the seat (the link seed stays shown)
            rs = (meas.get("round_surcharge") or {}).get(class_name(c))
            ok_rs = isinstance(rs, dict) and float(rs.get("marg_ms", 0.0) or 0.0) > 0
            us.append(None)
            full.append(False)
            hq.append(None)
            sur.append(float(rs["marg_ms"]) if ok_rs else None)
            stok.append(float(rs.get("tokens", 0.0) or 0.0) or None if ok_rs else None)
            if ok_rs:
                surs.append(s)
            continue
        sur.append(None)
        stok.append(None)
        # formhp-cost-store-1107: a FULL prefill seat has no link seed (its rows do not depend on the placement) -- priced only when MEASURED
        mf = (meas.get("per_class_full") or {}).get(class_name(c)) if (bool(getattr(c, "prefill", True)) and not compact) else None
        if isinstance(mf, dict) and float(mf.get("us_per_row", 0.0) or 0.0) > 0:
            us.append(float(mf["us_per_row"]))
            fitted.append(s)
            full.append(True)
            hq.append(None)
        else:
            us.append(v)
            full.append(False)
            hq.append(None)
    src["rows"] = (("measured for seats %s%s" % (fitted, " (full seats %s: host ms per dense row, a constant per chunk)" % [s for s, f in zip(ext, full) if f]
                    if any(full) else ""))) if fitted else "no seat priced per row"
    src["rows"] += ("; compact seats %s: measured round surcharge (shown, not weighed)" % surs) if surs else "; compact seats: no round surcharge measured yet (not priced; link seed shown)"
    src["hit"] = "measured hit probability (PFSEAT hit rows / dense rows at the seat's measured count)" if any(hq) else "modelled hit layers"
    pp = PrefillPrice(us, chunk_tokens, sh, round_us, tok_s, seed_us_per_row=seed, src=src, full=full, hit_q=hq, surcharge_ms=sur, surcharge_tokens=stok)
    return pp if pp.active() else None


class ExternalBalance:
    """The rule behind ``fill_external``: the external cards take the experts the TP cards cannot hold, ranked from the colder end of the
    layer's heat in SEAT ORDER (the placement deals the x16 the warmer block, the x4 the coldest: ``cold_tiers``); how many each takes is
    chosen so that their modelled round time ``fixed x SUM_l P(request) + per x SUM_l units(block)`` is LEVEL (minimax by bisection on the
    level), within each card's capacity, at least one expert per layer, and moving at most ``step`` of EACH card's capacity-fill count away
    from it (both directions, v11). The hot experts stay on the 5090 / 3080s (their slots are what their VRAM buys); the cold end goes to the slowest
    class. ``seat_costs`` = the :class:`ClassCost` of every external card in seat order; ``wm`` the :class:`WindowModel`."""

    def __init__(self, wm: WindowModel, seat_costs: Sequence[ClassCost], *, step: Optional[float] = None,
                 prefill: Optional["PrefillPrice"] = None) -> None:
        self.wm = wm
        self.seat_costs = list(seat_costs)
        #: the prefill price of the external cards (None / weight 0 = the decode-only balance of before)
        self.prefill = prefill if (prefill is not None and prefill.active()) else None
        self.step = step_limit() if step is None else float(step)
        self.note = ""
        #: {scale: the last ``fill_external`` call's numbers} -- the plan-time effect line reads them (scale 1 = experts per layer,
        #: scale = layers = expert-layers)
        self.last_calls: Dict[int, Dict[str, Any]] = {}
        #: False = ``fill_external`` does not write ``last_calls`` (a counterfactual call, e.g. the kv-top delta of the plan note)
        self.record = True

    def decode_us(self, c: ClassCost, a: float, n: float) -> float:
        return c.fixed_us * self.wm.requests(a, a + n) + c.per_us * self.wm.units(a, a + n, c.unit)

    def prefill_us(self, i: Optional[int], a: float, n: float) -> float:
        """Seat ``i``'s PREFILL cost in DECODE-EQUIVALENT us (busy fraction): its compact rows per chunk x bytes per row / link, weighted by the
        expected prefill share of the load (:class:`PrefillPrice`); 0 for a card without a placement-dependent prefill cost."""
        if self.prefill is None or i is None:
            return 0.0
        if not (self.prefill.us_per_row[int(i)] if int(i) < len(self.prefill.us_per_row) else None):
            return 0.0      # nemochonk-1220 v11: a compact seat priced by its measured ROUND surcharge -- placement-independent like the
                            # full seat's constant below: shown (prefill_modelled_us), never weighed
        if self.prefill.full[int(i)] if int(i) < len(self.prefill.full) else False:
            return 0.0      # formhp-cost-store-1107: a placement-independent constant p_i does not change the argmin of w_d max d + w_p max p
                            # (prefill and decode run one after the other) and would only push the full seat to the minimum at the cost of the
                            # decode: shown (:meth:`prefill_modelled_us`, parts_us, describe, the ON line), not in the minimax -- until it is
                            # modelled over the rows that really are hit
        return self.prefill.seat_us(int(i), self.wm.hit_layers(a, a + n), float(self.wm.L), n=n)

    def prefill_modelled_us(self, i: Optional[int], a: float, n: float) -> float:
        """:meth:`prefill_us` plus the full seats' measured constant -- what the lines show, never what the minimax weighs."""
        if self.prefill is None or i is None:
            return 0.0
        return self.prefill.seat_us(int(i), self.wm.hit_layers(a, a + n), float(self.wm.L), n=n)

    def seat_time_us(self, c: ClassCost, a: float, n: float, i: Optional[int] = None) -> float:
        return self.decode_us(c, a, n) + self.prefill_us(i, a, n)

    def times_us(self, start: float, ns: Sequence[float]) -> List[float]:
        out, a = [], float(start)
        for i, (c, n) in enumerate(zip(self.seat_costs, ns)):
            out.append(self.seat_time_us(c, a, n, i) if n > 0 else 0.0)
            a += n
        return out

    def parts_us(self, start: float, ns: Sequence[float]) -> List[Tuple[float, float]]:
        """Per card (decode us, prefill-equivalent us) of the split ``ns`` -- the ON line's two shares."""
        out, a = [], float(start)
        for i, (c, n) in enumerate(zip(self.seat_costs, ns)):
            out.append((self.decode_us(c, a, n), self.prefill_modelled_us(i, a, n)) if n > 0 else (0.0, 0.0))
            a += n
        return out

    def _backward(self, tau: float, start: float, take: float, caps: Sequence[float], mins: Sequence[float], lo0: float) -> Optional[List[float]]:
        """The split at level ``tau``: the block of the external cards is the experts ranked [start, start + take), the LAST card holds its
        coldest end -- so from the cold end backwards every later card takes the most it can within ``tau`` (and its capacity, leaving the
        earlier cards their minimum), the FIRST card the rest. None when that rest does not fit the first card (capacity / ``tau``)."""
        n_ext = len(caps)
        ns = [0.0] * n_ext
        remaining = float(take)
        end = float(start) + float(take)
        for k in range(n_ext - 1, 0, -1):
            reserve = lo0 + sum(mins[j] for j in range(1, k))          # what the earlier cards keep at least
            room = min(float(caps[k]), remaining - reserve)
            if room <= 0:
                n = 0.0
            else:
                c = self.seat_costs[k]
                if self.seat_time_us(c, end - room, room, k) <= tau:
                    n = room
                else:
                    lo, hi = 0.0, room
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        if self.seat_time_us(c, end - mid, mid, k) <= tau:
                            lo = mid
                        else:
                            hi = mid
                    n = lo
                n = min(room, max(n, min(mins[k], room)))
            ns[k] = n
            remaining -= n
            end -= n
        if remaining > float(caps[0]) + 1e-9 or remaining < 0:
            return None
        ns[0] = remaining
        if remaining > 0 and self.seat_time_us(self.seat_costs[0], start, remaining, 0) > tau + 1e-9:
            return None
        return ns

    def split(self, caps: Sequence[int], take: int, start: int, scale: float = 1.0,
              seq: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
        """How many expert-layers (``scale`` = the layers when the counts are expert-layers, 1 for experts per layer) each external card
        takes of ``take``, given the TP cards hold ``start`` of them below. ``seq`` = the capacity-fill split (the reference of the step
        limit; None = computed). Sum = ``take`` (never beyond a capacity: the caller passes ``take <= sum(caps)``)."""
        n_ext = len(caps)
        base_i = [int(x) for x in (seq if seq is not None else _seq_fill(caps, take))]
        if n_ext < 2 or take <= 0 or n_ext != len(self.seat_costs):
            return tuple(base_i)
        sc = max(1.0, float(scale))
        pc = [float(c) / sc for c in caps]
        t = float(take) / sc
        a0 = float(start) / sc
        base = [x / sc for x in base_i]
        mins = [min(1.0, c) for c in pc]
        # the step limit: the first card gives up at most ``step`` of its capacity-fill count (and never below one expert per layer)
        lo0 = min(t, pc[0], max(mins[0], base[0] * (1.0 - self.step)))
        # (v11): in BOTH directions -- every later card, too, gives up at most ``step`` of its capacity-fill count per plan (its floor
        # in the backward fill below; c20bfdd17a moved the x4 from 855 to 44 expert-layers in one plan)
        mins = [mins[0]] + [min(pc[k], max(mins[k], base[k] * (1.0 - self.step))) for k in range(1, n_ext)]
        lo_t = 0.0
        hi_t = max(self.seat_time_us(c, a0, p, i) for i, (c, p) in enumerate(zip(self.seat_costs, pc))) + 1.0
        hi_t = max(hi_t, 2.0 * sum(self.seat_time_us(c, a0, p, i) for i, (c, p) in enumerate(zip(self.seat_costs, pc))))
        best = self._backward(hi_t, a0, t, pc, mins, lo0)
        if best is None:                                                  # no level fits (capacities): the capacity fill stands
            self.note = f"no level fits the capacities: capacity fill {base_i} kept"
            return tuple(base_i)
        for _ in range(60):
            tau = 0.5 * (lo_t + hi_t)
            got = self._backward(tau, a0, t, pc, mins, lo0)
            if got is None:
                lo_t = tau
            else:
                hi_t, best = tau, got
        out = [int(round(x * sc)) for x in best]
        diff = int(take) - sum(out)  # integer rounding: the card with the most room takes the rest, never beyond its capacity
        order = sorted(range(n_ext), key=lambda i: -(int(caps[i]) - out[i])) if diff > 0 else sorted(range(n_ext), key=lambda i: -out[i])
        for i in order:
            if diff == 0:
                break
            add = min(diff, int(caps[i]) - out[i]) if diff > 0 else -min(-diff, out[i])
            out[i] += add
            diff -= add
        self.note = f"level {hi_t / 1e3:.3f} ms per round, capacity fill {base_i} -> {out}"
        return tuple(int(x) for x in out)


def balance_for(heat: Any, cards: Sequence[Any], n_external: int, costs: ClassCosts, *, top_k: int, rows: int,
                step: Optional[float] = None, hidden: int = 0, chunk_tokens: int = 4096) -> Optional[ExternalBalance]:
    """The balance of a boot with ``n_external`` external cards (the LAST ones of ``cards``), None when there is nothing to balance (fewer
    than two external cards, no heat, the switch off)."""
    if not on() or n_external < 2 or heat is None:
        return None
    ext = list(range(len(cards) - n_external, len(cards)))
    pp = (prefill_price_for(cards, n_external, hidden=hidden, top_k=top_k, chunk_tokens=chunk_tokens, key=costs.key)
          if hidden > 0 else None)
    return ExternalBalance(WindowModel(heat, top_k=top_k, rows=rows), [costs.seat_cost(s) for s in ext], step=step, prefill=pp)


def plan_effect(bal: ExternalBalance, start: int, caps: Sequence[int], take: int, scale: float, host_us: float = 0.0,
                host_fixed_us: float = 0.0, host_count: float = 0.0, seq: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The plan-time FEATURE-EFFECT numbers: modelled round time per external card (ms) and the slowest minus the host's own expert time
    (``host_count`` experts per layer, ``host_us`` / ``host_fixed_us`` of its tier cost). ``before`` = the NEUTRAL CAPACITY SPLIT (``seq``, the
    base ``fill_external`` hands the balance; NOT the boot before), ``after`` = the balanced split. ``before_hit`` / ``after_hit`` = per external
    card the modelled share of the routed lookups (= prefill token hits: the same top-k routing) that its experts take."""
    sc = max(1.0, float(scale))
    a0 = float(start) / sc
    base = list(seq) if seq is not None else _seq_fill(caps, take)
    seq = [x / sc for x in base]
    new = [x / sc for x in bal.split(caps, take, start, scale, seq=base)]
    host_ms = (host_fixed_us * bal.wm.requests(0.0, host_count) + host_us * bal.wm.units(0.0, host_count, "distinct")) / 1e3
    t0 = [x / 1e3 for x in bal.times_us(a0, seq)]
    t1 = [x / 1e3 for x in bal.times_us(a0, new)]
    tot = bal.wm.units(0.0, float(bal.wm.E), "lookups") or 1.0

    def hits(ns):
        out, a = [], a0
        for n in ns:
            out.append(bal.wm.units(a, a + n, "lookups") / tot)
            a += n
        return out

    pb = [(d / 1e3, q / 1e3) for d, q in bal.parts_us(a0, seq)]
    pa = [(d / 1e3, q / 1e3) for d, q in bal.parts_us(a0, new)]
    return {"before_ms": t0, "after_ms": t1, "host_ms": host_ms, "before_excess_ms": max(t0) - host_ms,
            "after_excess_ms": max(t1) - host_ms, "note": bal.note, "before_hit": hits(seq), "after_hit": hits(new),
            "before_parts": pb, "after_parts": pa, "prefill": bal.prefill.describe() if bal.prefill is not None else "",
            "chosen": [round(x * sc) for x in new], "neutral": [round(x * sc) for x in seq]}


def on_line(costs: ClassCosts, eff: Optional[Mapping[str, Any]] = None) -> str:
    """The ``FORMHP-CLASS-COST ON`` line: the class costs and where each came from, what acts when, the meaning and release rule of the step
    limit, the acceptance of the first boot and the plan-time FEATURE-EFFECT numbers. Says so when there is NO seed and NO measurement."""
    kinds = sorted({c.kind for c in costs.by_class.values()})
    s = (f"{MARK} ON: per card class {costs.describe()}; the external cards share the cold end by LEVEL modelled layer time, starting from the "
         f"NEUTRAL CAPACITY SPLIT (each card in proportion to what it buys, whatever its prefill role; the sequential x16-first fill of the boots "
         f"before is gone) -- step limit {step_limit():g}: at most that share of each external card's count of the neutral split leaves it per plan, "
         f"both directions; the x4 therefore holds about the x16's places already at the first boot (explicit decision) -- ACCEPTANCE of the first boot: "
         f"PREFILLCLOCK tok/s against the best values, PFCOMPACT rows share of the x4 (FEATURE-EFFECT class-balance key "
         f"compact_seat<k>_row_share next to the modelled prefill_hit_share), PEERSKEW last_share per seat (x16 < ~0.4) and peer_wait bs6 <= 4 ms; "
         f"release of the step to 0.5 only after that; the prefill price starts from its initial constants and is followed ONLINE by FORMHP-PFSEAT / "
         f"FORMHP-PFSEAT-FIT (seed against fit per class, share, round period, chunk rate; gated values reach the NEXT plan); sources {'+'.join(kinds)}: the BOOT PLACEMENT (fill_external) is built before the first "
         f"window and uses these values; the online seed (first PEERSKEW x SEAT-HITS window of every external card, its own file "
         f"formhp-class-seed.json) and B's fit (once it passes the A1 gate, in the tier-cost entry) act on the NEXT plan only -- the cascade takes "
         f"tc.measured_scale from B's in-process fits alone ({ENV}=0 = the neutral capacity split, no balance, no class scales; emergency brake)")
    if not costs.scales_ready:
        s += ("; UNMEASURED: no store fit and no initial constant for these classes -- every class is priced by the tier-cost link guess, so the "
              "balance follows the heat alone and has little or no effect at bs >= 2")
    if eff:
        same = abs(eff["after_excess_ms"] - eff["before_excess_ms"]) < 1e-6
        s += (f"; FEATURE-EFFECT name=class-balance metric=seat_excess_ms (modelled slowest external card's round time - the host's own "
              f"expert time, target <= 0) before(=neutral capacity split)={eff['before_excess_ms']:.2f} after={eff['after_excess_ms']:.2f}"
              + (" NO EFFECT (before = after)" if same else "")
              + f" (cards before {[round(x, 2) for x in eff['before_ms']]} -> after {[round(x, 2) for x in eff['after_ms']]} ms, host "
              f"{eff['host_ms']:.2f} ms; modelled prefill_hit_share of the external cards (their routed-lookup share = prefill token hits) "
              f"before {[round(x, 3) for x in eff['before_hit']]} -> after {[round(x, 3) for x in eff['after_hit']]}; modelled cost per card = "
              f"decode + prefill-equivalent ms, before {[(round(d, 2), round(q, 2)) for d, q in eff['before_parts']]} -> after "
              f"{[(round(d, 2), round(q, 2)) for d, q in eff['after_parts']]}; chosen expert-layers {eff['chosen']} (neutral {eff['neutral']}); "
              f"{eff['prefill'] or 'prefill price: none (no compact card with a measured round surcharge -- v11: compact seats are no longer priced per hit row --, no measured full-seat price, or the share is 0)'}; "
              f"{eff['note']}); measured at "
              "run time: FEATURE-EFFECT class-balance keys late_seat_last_share / seat_sum_max_ms (PEERSKEW) and compact_seat<k>_row_share "
              "(PFCOMPACT) next to the modelled seat_excess_ms; acceptance reads GRAPHCLOCK peer_wait_ms and the effective round")
    return s


# ---------------------------------------------------------------------------------------------------------------------------
# online: PEERSKEW seat arrivals x SEAT-HITS windows -> the online seed and a running fit (the offline writer, as events)
# ---------------------------------------------------------------------------------------------------------------------------
MARK_SEED = "FORMHP-CLASS-SEED"
MARK_FIT = "FORMHP-CLASS-FIT"


class OnlineClassFit:
    """The offline seed writer as an EVENT consumer (no timer). It subscribes to the N-seat PEERSKEW window
    (``formhp_peerskew.subscribe_window``: per seat the per-layer median arrival) and to the recorder's SEAT-HITS window (``SeatHits.callbacks``:
    per seat the distinct experts / lookups per layer) and pairs every PEERSKEW window with the latest hits window -- each hits window ONCE (no double points in the running fit).

    * FEATURE-EFFECT ``class-balance`` gets the MEASURED sizes next to the modelled ones: ``late_seat_last_share`` (the share of layer samples in
      which the late seat answered last), ``seat_sum_max_ms`` (the slowest seat's measured request->partial time per round) and
      ``seat_sum_gap_ms`` (slowest - fastest);
    * the FIRST valid window of each EXTERNAL class sets that class's ONLINE SEED once (``FORMHP-CLASS-SEED`` when all are set; a class
      without a valid window yet is tried again at the next one): per class ``fixed = mean arrival - per x mean lookups`` with the shared
      per-lookup cost :data:`SEED_PER_LOOKUP_US`, in the lookups unit of the sm70 kernel -- kept in process (``self.seed``) and written ONCE to
      the seed's own file (:func:`seed_path`, never into B's tier-cost entry, which B rebuilds from its own fits); the NEXT plan reads it after
      B's passing fit and before the initial constants (:func:`class_costs_for`);
    * every ``fit_every`` windows ``FORMHP-CLASS-FIT``: per class the running fit in both units with their quality (the unit question the
      distinct-only tier-cost fit cannot answer).

    Nothing here runs in the round path: PEERSKEW calls it from its line builder, the recorder from its flush."""

    def __init__(self, cards: Sequence[Any], key: str, hits: SeatHits, *, n_external: int, emit: Optional[Callable[[str], None]] = None,
                 path: Optional[str] = None, fit_every: int = 4, persist: bool = True) -> None:
        from flliper.srt import formhp_tier_cost as tc

        self.names = [class_name(c) for c in cards]
        self.n_ext = int(n_external)
        self.ext = list(range(len(cards) - self.n_ext, len(cards)))
        self.key, self.path, self.persist = key, path, bool(persist)   # path = the seed file ("" / None: seed_path())
        self.emit = emit if emit is not None else logger.info
        self.fit_every = max(1, int(fit_every))
        self.fits = {n: {u: tc.Fit2() for u in UNITS} for n in dict.fromkeys(self.names)}
        self.last_hits: Optional[Dict[str, Any]] = None
        self.windows = 0
        self.seed: Dict[str, ClassCost] = {}
        hits.callbacks.append(self._on_hits)

    def attach(self) -> "OnlineClassFit":
        from flliper.srt import formhp_peerskew as _ps

        _ps.subscribe_window(self.on_skew)
        return self

    def detach(self) -> None:
        from flliper.srt import formhp_peerskew as _ps

        _ps.unsubscribe_window(self.on_skew)

    def _on_hits(self, w: Dict[str, Any]) -> None:
        self.last_hits = w

    @staticmethod
    def _arr(v: Sequence[Any]) -> np.ndarray:
        return np.asarray([float("nan") if x is None else float(x) for x in v], dtype=np.float64)

    def on_skew(self, meds: Sequence[Sequence[Any]], info: Mapping[str, Any]) -> None:
        try:
            self._measured_effect(info)
            w = self.last_hits
            if w is None or len(meds) < len(self.names):
                return
            self.last_hits = None              # every SEAT-HITS window pairs ONCE
            self._pair(meds, w)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.debug("%s window failed: %s", MARK_FIT, exc)

    def _measured_effect(self, info: Mapping[str, Any]) -> None:
        from flliper.srt import feature_effect as _fe

        share = [x for x in (info.get("last_share") or []) if x is not None]
        sums = [x for x in (info.get("seat_sum_med_ms") or []) if x is not None]
        _fe.register("class-balance", "seat_excess_ms", 0.0, 0.0, lower_is_better=True,
                     cost="no round-path cost beyond the SEAT-HITS snapshot; the model and the pairing run on the side thread / the line builder",
                     physics_src="no_partner_seat_holds_the_layer_longer_than_the_host_own_expert_work")
        if share:
            _fe.observe("class-balance", float(max(share)), key="late_seat_last_share")
        if sums:
            _fe.observe("class-balance", float(max(sums)), key="seat_sum_max_ms")
            _fe.observe("class-balance", float(max(sums) - min(sums)), key="seat_sum_gap_ms")

    def _pair(self, meds: Sequence[Sequence[Any]], w: Mapping[str, Any]) -> None:
        self.windows += 1
        per_cls: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for j, cls in enumerate(self.names):
            y = self._arr(meds[j])
            d = self._arr(w["distinct"][j + 1])
            k = self._arr(w["lookups"][j + 1])
            n = min(len(y), len(d), len(k))
            y, d, k = y[:n], d[:n], k[:n]
            ok = np.isfinite(y) & np.isfinite(d) & np.isfinite(k)
            ok[0] = False                      # layer 0 = the round's start
            for l in np.flatnonzero(ok):
                self.fits[cls]["distinct"].add(1.0, float(d[l]), float(y[l]))
                self.fits[cls]["lookups"].add(1.0, float(k[l]), float(y[l]))
            per_cls.setdefault(cls, []).append((y, d, k))
        if len(self.seed) < len(set(self.names[j] for j in self.ext)):
            self._set_seed(per_cls, w)
        if self.windows % self.fit_every == 0:
            self._fit_line()

    def _set_seed(self, per_cls: Mapping[str, Any], w: Mapping[str, Any]) -> None:
        ext_classes = list(dict.fromkeys(self.names[j] for j in self.ext))
        fresh = []
        for cls in ext_classes:
            if cls in self.seed:
                continue
            ys = np.concatenate([np.asarray(y)[1:] for y, _d, _k in per_cls[cls]])
            ks = np.concatenate([np.asarray(k)[1:] for _y, _d, k in per_cls[cls]])
            ok = np.isfinite(ys) & np.isfinite(ks)
            if int(ok.sum()) < 20:             # this class has no valid window yet: the others are set, this one tries again next time
                continue
            fixed = max(0.0, float(ys[ok].mean()) - SEED_PER_LOOKUP_US * float(ks[ok].mean()))
            self.seed[cls] = ClassCost(cls, fixed, SEED_PER_LOOKUP_US, "lookups", float(ok.sum()),
                                       f"online seed: first window rows~{w['rows']:.0f}, mean arrival {ys[ok].mean():.0f} us, "
                                       f"{ks[ok].mean():.2f} lookups per layer", "initial")
            fresh.append(cls)
        if fresh and len(self.seed) == len(ext_classes):
            self.emit(f"{MARK_SEED} (event: the first valid paired PEERSKEW x SEAT-HITS window of every external class): "
                      + "; ".join(c.describe() for c in self.seed.values())
                      + f"; shared per-lookup cost {SEED_PER_LOOKUP_US:g} us (initial constant, {SEED_BOOT}); written once to its own file "
                      "(formhp-class-seed.json) and read by the NEXT plan after B's passing fit; the boot placement used the initial constants; "
                      "the cascade is not fed by it (tc.measured_scale comes from B's in-process fits)")
            if self.persist and self.key:
                self.persist_seed()

    def persist_seed(self) -> bool:
        """Write the seed ONCE to its own file (never into B's tier-cost entry, which B rebuilds from its fits); True when written."""
        return write_seed(self.key, {c: {"fixed_us": round(v.fixed_us, 3), "per_us": round(v.per_us, 4), "unit": v.unit, "n": round(v.n, 1),
                                         "boot": os.environ.get("HOSTNAME", "")} for c, v in self.seed.items()}, self.path or None)

    def _fit_line(self) -> None:
        parts = []
        for cls, f in self.fits.items():
            seg = []
            for u in UNITS:
                ab = f[u].solve()
                if ab is None:
                    seg.append(f"{u}=unidentified")
                    continue
                q = fit_quality(f[u].to_list())
                seg.append(f"{u}={ab[0]:.0f}+{ab[1]:.3g}/unit(n={f[u].n:.0f} t={q['t']:.1f} cond={q['cond']:.2f} "
                           f"{'PASS' if q['ok'] else 'REJECT: ' + q['why']} sse={f[u]._sse(*ab):.3g})")
            parts.append(f"{cls}: " + " ".join(seg))
        self.emit(f"{MARK_FIT} windows={self.windows} " + " | ".join(parts)
                  + " (running fit of PEERSKEW seat arrival per layer against the SEAT-HITS units of the same seat, layer 0 left out; the lower sse "
                    "unit is the one the kernel tracks; the tier-cost fit counts distinct experts only)")


# ---------------------------------------------------------------------------------------------------------------------------
# the per-seat PREFILL clock: one line per prefill round (the chunk-end event) and the online fit of the prefill price
# ---------------------------------------------------------------------------------------------------------------------------
MARK_PF = "FORMHP-PFSEAT"
MARK_PF_FIT = "FORMHP-PFSEAT-FIT"
#: rounds (points) a class's prefill fit needs before it replaces the seed (a point is a whole prefill round of 48 x chunks windows)
PF_MIN_ROUNDS = 12.0
#: prefill rounds / decode rounds of evidence before the measured share / round period / chunk rate replace the initial constants
PF_MIN_SHARE_ROUNDS = 8
PF_MIN_DECODE_ROUNDS = 64
#: the fit line / store write every this many prefill rounds (an event count, no timer)
PF_FIT_EVERY = 4
#: rounds the latency window keeps per class
PF_LAT_ROUNDS = 400


class PrefillClock:
    """FORMHP-PFSEAT: the per-seat PREFILL milliseconds of the compact external cards, on the chunk-end event, and their online fit.

    Source (nothing new measured, nothing in the round path): ``formhp_pfpy.PfPyClock`` emits its FORMHP-PFPY line at the end of every host
    prefill round and now hands ``info`` to its ROUND_LISTENERS -- ``tokens``, ``chunks``, the round ``wall_ms`` and, per seat, the host-thread
    ms it spent waiting for the seat's flag (``spin_ms``) and reading + adding its partial (``pull_ms``) -- both from the timestamps the collect
    already takes -- and, for a COMPACT seat, its hit rows / dense rows of every chunk window (``_compact_read``). This class snapshots ``info``
    (a tuple copy) and the FEATURE-EFFECT side thread (inline in tests) does the rest: the line, the fit, the store.

    Line (per round): ``FORMHP-PFSEAT rank=0 round=.. tokens=.. chunks=.. wall_ms=.. seat3[class]=rows:n/c,share:..,host_ms:spin+pull,us_per_row:..``.
    Fit (per class, ``formhp_tier_cost.Fit2``): ``spin+pull us = a x chunks + b x hit rows`` over the rounds -- ``b`` is the card's host-side cost
    per hit row and layer, the quantity :class:`PrefillPrice` carries; it replaces the link seed (bytes per row / link) once it passes the gate
    (``fit_quality`` with :data:`PF_MIN_ROUNDS` points). The prefill SHARE of the load is ``prefill wall / (prefill wall + decode busy)`` with the
    decode busy time from the SEAT-HITS sampled rounds (:class:`SeatHits.decode_cbs`), the decode round period and the chunk rate (tokens per prefill
    wall second) likewise; each replaces its initial constant after :data:`PF_MIN_SHARE_ROUNDS` / :data:`PF_MIN_DECODE_ROUNDS` rounds of evidence.
    Every :data:`PF_FIT_EVERY` rounds a ``FORMHP-PFSEAT-FIT`` line shows seed against fit and the gated values are stored (own file, ``read_prefill``)
    for the NEXT plan; FEATURE-EFFECT ``class-balance`` carries the same as keys."""

    def __init__(self, cards: Sequence[Any], n_external: int, key: str, *, bytes_row: int, emit: Optional[Callable[[str], None]] = None,
                 path: Optional[str] = None, persist: bool = True, rank: int = 0,
                 counts_fn: Optional[Callable[[], Mapping[int, float]]] = None, layers: int = 0) -> None:
        from flliper.srt import formhp_tier_cost as tc

        #: ``() -> {card index: experts per layer the seat holds NOW}`` (the live tier table; None = no hit calibration) -- the count the measured hit share belongs to
        self.counts_fn = counts_fn
        #: review M2: the PREVIOUS boot's measured prefill price of this plan key (read ONCE here, off the hot path): the latency price of a class whose seat is
        #: (almost) always censored this boot is kept as a LOWER bound -- without it the price falls back to the pull and the plan swings back next boot
        try:
            self.prev = dict(read_prefill(key, path)) if key else {}
        except Exception:  # noqa: BLE001 -- no store: no previous price
            self.prev = {}
        from flliper.srt import formhp_prefill_tempo as _tempo

        _tempo.guess(self.prev.get("tok_s"))
        #: layers of the model (the cascade's prefill terms need them; 0 = unknown: the terms are then computed lazily by the caller's ``layers``)
        self.layers = int(layers)
        self.cards = list(cards)
        self.names = [class_name(c) for c in self.cards]
        self.ext = list(range(len(self.cards) - int(n_external), len(self.cards)))
        self.key, self.path, self.persist, self.rank = key, path, bool(persist), int(rank)
        self.emit = emit if emit is not None else logger.info
        self.bytes_row = int(bytes_row)
        self.fits = {n: tc.Fit2() for n in dict.fromkeys(self.names[j] for j in self.ext)}
        #: formhp-cost-store-1107: the FULL seats' fit (a full seat is sent every row of every chunk window: regressor = dense rows) -- a class apart
        #: from the compact fit above, so a class with both kinds never mixes them
        self.fits_full = {n: tc.Fit2() for n in dict.fromkeys(self.names[j] for j in self.ext)}
        #: formhp-classcost-lookup-1107: the SEAT MARGINAL ms (:func:`seat_marginals`: the time the pass would be shorter without the seat) regressed on the same
        #: (chunks, hit rows) -- the price a placement / a swap changes; the spin of the serial collect is NOT the seat's cost
        self.fits_marg = {n: tc.Fit2() for n in dict.fromkeys(self.names[j] for j in self.ext)}
        #: review A1: the PRICE a level split equalises = the ARRIVAL LATENCY per hit row. Per class the newest rounds' (chunks, hit rows, arrival latency us, censoring level us)
        #: (bounded deque, appended on the side thread); the Tobit fit (the left-censored arrivals of the seats that were already in) runs every PF_FIT_EVERY rounds
        self.lat_pts = {n: deque(maxlen=PF_LAT_ROUNDS) for n in self.fits_marg}
        self.lat_fit: Dict[str, Dict[str, Any]] = {}
        self.terms: Dict[str, Dict[str, float]] = {}   # the cascade's prefill terms, rebuilt at every fit (:func:`prefill_terms`), swapped by reference
        self.hit_rows = {n: 0.0 for n in self.fits_marg}
        self.dense_rows = {n: 0.0 for n in self.fits_marg}
        #: nemochonk-1220 v11: per COMPACT class [sum of the marginal ms per round, rounds, sum of tokens, sum of hit rows] -- the seat's PRICE
        #: in prefill is its mean marginal per round (``measured()['round_surcharge']``), not a price per hit row
        self.round_marg = {n: [0.0, 0, 0.0, 0.0] for n in self.fits_marg}
        self.npl_w = {n: 0.0 for n in self.fits_marg}      # sum of (experts per layer x dense rows)
        self.crit = {n: 0.0 for n in self.fits_marg}
        self.crit_n = {n: 0.0 for n in self.fits_marg}
        self.seed_us = {}
        for j in self.ext:
            link = float(getattr(self.cards[j], "link_gbs", 0.0) or 0.0)
            self.seed_us[self.names[j]] = self.bytes_row / (link * 1e3) if link > 0 else None
        self.rounds = 0
        self.pf_events = 0          # prefill rounds ENDED (counted on the event, not on the side thread): SeatHits drops decode gaps they fall in
        self.pf_wall_ms = 0.0
        self.pf_tokens = 0
        self.pf_chunks = 0
        self.dec_busy_s = 0.0
        self.dec_rounds = 0
        self.side = True
        self._q: Deque[Any] = deque(maxlen=QUEUE_MAX * 4)
        self._collector = False
        self.skipped = 0
        self.last: Dict[str, Any] = {}

    def attach(self, hits: Optional["SeatHits"] = None) -> "PrefillClock":
        from flliper.srt import formhp_pfpy as _pp

        PF_LIVE[:] = [self]   # the live clock

        if self.on_round not in _pp.ROUND_LISTENERS:
            _pp.ROUND_LISTENERS.append(self.on_round)
        if hits is not None:
            hits.decode_cbs.append(self.on_decode)
            hits.pf_counter = lambda: self.pf_events
        return self

    def detach(self) -> None:
        from flliper.srt import formhp_pfpy as _pp

        if self.on_round in _pp.ROUND_LISTENERS:
            _pp.ROUND_LISTENERS.remove(self.on_round)

    def on_line(self) -> str:
        return (f"{MARK_PF} ON: at every host prefill round's end (the FORMHP-PFPY event) one line with every external seat's rows (compact: hit rows; full: dense rows) and host-thread ms "
                f"(spin for the flag + read + add; the timestamps the collect already takes), the online fit of the prefill price (bytes per row / link "
                f"is the SEED, {PREFILL_SOURCE}; the fit replaces it per class once it passes the gate, {PF_MIN_ROUNDS:g} rounds); a FULL seat's fit regresses chunks and dense rows, which are collinear when every prompt is long: the spread gate then rejects it, named in the FIT line every {PF_FIT_EVERY} "
                f"rounds as {MARK_PF_FIT}; the side thread does the work, the round path hands over a tuple")

    # -- events ---------------------------------------------------------------------------------------------------------------
    def on_decode(self, busy_s: float, rounds: int) -> None:
        self.dec_busy_s += float(busy_s)
        self.dec_rounds += int(rounds)

    def on_round(self, info: Mapping[str, Any]) -> None:
        """The PFPY listener (the prefill thread, at the round's end): a tuple copy into the mailbox; the work is the side thread's."""
        self.pf_events += 1
        snap = (int(info.get("round", -1)), int(info.get("tokens", 0)), int(info.get("chunks", 0)), float(info.get("wall_ms", 0.0)),
                {int(k): dict(v) for k, v in (info.get("seat_ms") or {}).items() if int(k) >= 0}, str(info.get("collect_order", "serial")))
        if self.side:
            # review M1: NEVER fit inline. The PFPY listener runs on the prefill path between RUNs; before the FEATURE-EFFECT side thread lives (boot start, before
            # start_side) or with FLLIPER_FEATURE_EFFECT_SIDE=0 the round is only laid into the bounded deque (the collector registered once: it runs when the side
            # thread starts and drains what waited) -- no Tobit, no measured(), no prefill_terms here
            self._q.append(snap)
            if not self._collector:
                try:
                    from flliper.srt import feature_effect as _fe

                    _fe.add_collector(self.drain)
                    self._collector = True
                except Exception:  # noqa: BLE001 -- an instrument: the rounds wait in the deque
                    pass
            return
        self._take(snap)   # ``side = False`` is the TEST hook (an explicit inline clock); no production path sets it

    def drain(self) -> None:
        while True:
            try:
                snap = self._q.popleft()
            except IndexError:
                return
            self._take(snap)

    # -- the work (side thread) -----------------------------------------------------------------------------------------------
    def _take(self, snap: Tuple[Any, ...]) -> None:
        try:
            rno, tokens, chunks, wall, seats = snap[:5]
            order = snap[5] if len(snap) > 5 else "serial"
            mg = seat_marginals(seats, order)
            ar = seat_arrivals(seats, order)
            try:
                counts = dict(self.counts_fn()) if self.counts_fn is not None else {}
            except Exception:  # noqa: BLE001 -- an instrument
                counts = {}
            self.rounds += 1
            self.pf_wall_ms += wall
            self.pf_tokens += tokens
            self.pf_chunks += int(chunks)
            parts = []
            for j in self.ext:
                d = seats.get(j)
                if not d:
                    continue
                full = "hit_rows" not in d
                if full and not d.get("full_rows"):
                    continue
                if full:       # a FULL seat: every row of every chunk window is sent, hit rows = dense rows
                    n = c = float(d["full_rows"])
                else:
                    n, c = float(d["hit_rows"]), float(d.get("dense_rows", 0.0))
                ms = float(d.get("spin_ms", 0.0)) + float(d.get("pull_ms", 0.0))
                cls = self.names[j]
                m_ = mg.get(j, {})
                a_ = ar.get(j)
                if n > 0 and chunks > 0 and not full and a_ is not None:
                    self.lat_pts[cls].append((float(chunks), n, float(a_["lat_ms"]) * 1e3,
                                              float(a_["cens_ms"]) * 1e3 if a_["cens_ms"] is not None else float("nan")))
                if n > 0 and chunks > 0:
                    (self.fits_full if full else self.fits)[cls].add(float(chunks), n, ms * 1e3)
                    if not full and m_:
                        self.fits_marg[cls].add(float(chunks), n, float(m_.get("marg_ms", 0.0)) * 1e3)
                if not full and m_ and chunks > 0:
                    rm = self.round_marg[cls]          # v11: the round surcharge (every round the seat took part in, hits or not)
                    rm[0] += float(m_.get("marg_ms", 0.0))
                    rm[1] += 1
                    rm[2] += float(tokens)
                    rm[3] += n
                if not full and c > 0:
                    self.hit_rows[cls] += n
                    self.dense_rows[cls] += c
                    if j in counts:
                        self.npl_w[cls] += float(counts[j]) * c
                if m_:
                    self.crit_n[cls] += 1.0
                    self.crit[cls] += 1.0 if m_.get("crit") else 0.0
                parts.append(f"seat{j}[{cls}]={'full' if full else 'rows'}:{int(n)}/{int(c)},share:{(n / c) if c else 0.0:.4f},host_ms:"
                             f"{d.get('spin_ms', 0.0):.1f}+{d.get('pull_ms', 0.0):.1f},arr_ms:{(a_ or {}).get('lat_ms', 0.0):.1f}{'<=' if (a_ or {}).get('cens_ms') is not None else ''},marg_ms:{m_.get('marg_ms', 0.0):.1f}{'*' if m_.get('crit') else ''},us_per_row:{(ms * 1e3 / n) if n else 0.0:.2f}")
                self.last[cls] = {"ms": ms, "rows": n, "dense": c, "chunks": chunks, "full": full}
            if parts:
                self.emit(f"{MARK_PF} rank={self.rank} round={rno} tokens={tokens} chunks={chunks} wall_ms={wall:.1f} " + " ".join(parts)
                          + " (host-thread ms of the compact + full seats' share of the round, from the collect's own timestamps; rows = hit rows / dense rows (compact), full = dense rows (full seat) "
                            "summed over the chunk windows; us_per_row = (spin+read) / hit rows; arr_ms = the seat's ARRIVAL latency (request -> flag, summed over the windows; <= = censored: it was already in when the host got there) = the PRICE basis, marg_ms = its MARGINAL time (the pass would be that much shorter without it: the swap gain, not the price), * = the critical seat = the LAST arrival)")
            if self.rounds % PF_FIT_EVERY == 0:
                self._fit_line()
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.skipped += 1
            logger.debug("%s round failed: %s", MARK_PF, exc)

    def measured(self) -> Dict[str, Any]:
        """The gated measured quantities: share / round period / chunk rate (with enough evidence), per class us_per_row (fit passed the gate)."""
        out: Dict[str, Any] = {}
        if self.rounds >= PF_MIN_SHARE_ROUNDS and self.pf_wall_ms > 0 and self.pf_tokens > 0:
            out["tok_s"] = self.pf_tokens / (self.pf_wall_ms / 1e3)
            if self.dec_rounds >= PF_MIN_DECODE_ROUNDS and self.dec_busy_s > 0:
                out["round_us"] = self.dec_busy_s / self.dec_rounds * 1e6
                out["share"] = (self.pf_wall_ms / 1e3) / ((self.pf_wall_ms / 1e3) + self.dec_busy_s)
        per = {}
        for cls, f in self.fits.items():
            ab = f.solve()
            if ab is None:
                continue
            q = fit_quality(f.to_list(), min_n=PF_MIN_ROUNDS)
            if q["ok"] and ab[1] > 0:
                ent = {"us_per_row": round(ab[1], 4), "fixed_us": round(ab[0], 2), "n": round(f.n, 1), "t": round(q["t"], 1), "basis": "spin+pull",
                       "legacy_us_per_row": round(ab[1], 4)}
                fm = self.fits_marg.get(cls)
                am = fm.solve() if fm is not None else None
                if am is not None and am[1] > 0:
                    qm = fit_quality(fm.to_list(), min_n=PF_MIN_ROUNDS)
                    if qm["ok"]:   # the seat's MARGINAL time per hit row: the SWAP GAIN of one expert and the display, never the plan's price (review A1)
                        ent["marg_us_per_row"] = round(am[1], 4)
                lf = self.lat_fit.get(cls)
                if lf is not None and lf.get("per_lookup_us", 0.0) > 0:
                    ent["lat_us_per_row"] = round(float(lf["per_lookup_us"]), 4)
                    se = lf.get("se_us")
                    tl = (float(lf["per_lookup_us"]) / float(se)) if se and np.isfinite(se) and se > 0 else 0.0
                    if lf.get("state") == "fit" and tl >= 3.0:   # the PRICE = the arrival latency per hit row (Tobit, left-censored arrivals)
                        ent.update(us_per_row=round(float(lf["per_lookup_us"]), 4), fixed_us=round(float(lf["fixed_us"]), 2), t=round(tl, 1), basis="latency",
                                   cens_share=round(float(lf.get("cens_share", 0.0)), 3))
                    elif ent["us_per_row"] < float(lf["per_lookup_us"]):
                        ent["us_per_row"] = round(float(lf["per_lookup_us"]), 4)   # no price below the latency price when one exists
                        ent["basis"] = "spin+pull>=latency"
                if self.crit_n.get(cls):
                    ent["crit_share"] = round(self.crit[cls] / self.crit_n[cls], 3)
                if self.dense_rows.get(cls, 0.0) > 0:
                    share = self.hit_rows[cls] / self.dense_rows[cls]
                    ent["hit_share"] = round(share, 4)
                    if self.npl_w.get(cls, 0.0) > 0:
                        npl = self.npl_w[cls] / self.dense_rows[cls]
                        hq = hit_probability(share, npl)
                        if hq:
                            ent.update(n_per_layer=round(npl, 2), hit_q=round(hq, 6))
                per[cls] = ent
        # review M2: a class whose latency fit this boot is missing / failed its gate (< min_lines uncensored points: the seat was almost always already in) keeps the
        # PREVIOUS boot's latency price as a lower bound (``latency(kept)``); a class with no entry at all this boot is carried over whole
        for cls, pe in ((self.prev.get("per_class") or {}).items() if self.prev else ()):
            pl = float(pe.get("lat_us_per_row", 0.0) or 0.0) or (float(pe.get("us_per_row", 0.0) or 0.0) if str(pe.get("basis", "")).startswith("latency") else 0.0)
            if pl <= 0.0 or cls not in self.fits:
                continue
            cur = per.get(cls)
            if cur is None:
                per[cls] = dict(pe, us_per_row=round(pl, 4), lat_us_per_row=round(pl, 4), basis="latency(kept)")
            elif cur.get("basis") != "latency" and float(cur["us_per_row"]) < pl:
                cur["us_per_row"] = round(pl, 4)
                cur["basis"] = "latency(kept)"
                for k_ in ("hit_q", "n_per_layer", "hit_share"):
                    if not cur.get(k_) and pe.get(k_):
                        cur[k_] = pe[k_]
        if per:
            out["per_class"] = per
        # nemochonk-1220 v11: the compact seat's PRICE in prefill = its mean marginal per round (PF_MIN_ROUNDS rounds of evidence); a class
        # without enough rounds this boot keeps the previous boot's surcharge (the store is rewritten whole)
        sur = {}
        for cls, (ms_, k_, tok_, rows_) in self.round_marg.items():
            if k_ >= PF_MIN_ROUNDS and tok_ > 0:
                sur[cls] = {"marg_ms": round(ms_ / k_, 3), "rounds": int(k_), "tokens": round(tok_ / k_, 1), "hit_rows": round(rows_ / k_, 1)}
        for cls, pe in ((self.prev.get("round_surcharge") or {}).items() if self.prev else ()):
            if cls not in sur and cls in self.round_marg and isinstance(pe, dict) and float(pe.get("marg_ms", 0.0) or 0.0) > 0:
                sur[cls] = dict(pe, kept=True)
        if sur:
            out["round_surcharge"] = sur
        perf = {}
        for cls, f in self.fits_full.items():
            ab = f.solve()
            if ab is None:
                continue
            q = fit_quality(f.to_list(), min_n=PF_MIN_ROUNDS)
            if q["ok"] and ab[1] > 0:
                perf[cls] = {"us_per_row": round(ab[1], 4), "fixed_us": round(ab[0], 2), "n": round(f.n, 1), "t": round(q["t"], 1)}
        if perf:
            out["per_class_full"] = perf       # formhp-cost-store-1107: the full seats' measured host ms per dense row (priced by prefill_price_for)
        return out

    def _lat_refresh(self) -> None:
        """The Tobit fits of the arrival latency per hit row (one per compact class), on the side thread every PF_FIT_EVERY rounds: ``us = a x chunks + b x hit rows``
        over the newest rounds, a seat with no spin = left-censored at the host's reach time (:func:`seat_arrivals`)."""
        from flliper.srt import formhp_tier_cost as tc

        for cls, dq in self.lat_pts.items():
            pts = list(dq)
            if len(pts) < 8:
                continue
            arr = np.array(pts, dtype=np.float64)
            try:
                f = tc.tobit_line(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], 1.0, float(len(pts)))
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.debug("%s latency fit failed: %s", MARK_PF_FIT, exc)
                f = None
            if f is not None:
                f["state"] = "fit" if f.get("converged") else "young"
                self.lat_fit[cls] = f

    def _feed_owner_rates(self, m: Mapping[str, Any]) -> None:
        """pf2b5k-1110 (Ae1): the PASSED prefill fit of each external seat -> the PF2b stage planner's owner share of that card (``formhp_pf2b_stages.note_owner``,
        ms per prompt row over all layers = (b x hit share x L + a x windows per row) / 1000). The card name is the seat's PF2b rank name (card = seat + 1). Only
        a class that passed its gate (``measured`` lists it), only on this side thread (``_fit_line``), never the round path. The seeds of the planner stay only
        the start value. Never raises."""
        try:
            if self.layers <= 0 or self.pf_chunks <= 0 or self.pf_tokens <= 0:
                return
            from flliper.srt import formhp_pf2b_stages as _st
            from flliper.srt.formhp_pf2b_program import RANKS

            name_of = {int(r): c for c, r in RANKS.items()}
            wpr = float(self.pf_chunks) / float(self.pf_tokens)
            for j in self.ext:
                cls = self.names[j]
                full = False
                ent = (m.get("per_class") or {}).get(cls)
                if ent is None:
                    ent, full = (m.get("per_class_full") or {}).get(cls), True
                card = name_of.get(int(j) + 1)
                if ent is None or card is None:
                    continue
                v = _st.owner_ms_per_row(float(ent["us_per_row"]), float(ent.get("fixed_us", 0.0)), layers=self.layers, windows_per_row=wpr,
                                         hit_share=1.0 if full else float(ent.get("hit_share", 1.0) or 1.0))
                _st.note_owner(card, v)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.debug("%s owner feed failed: %s", MARK_PF_FIT, exc)

    def _fit_line(self) -> None:
        self._lat_refresh()
        mall = self.measured()
        segs = []
        for cls, f in self.fits.items():
            ff = self.fits_full.get(cls)
            if ff is not None and ff.n > 0 and f.n <= 0:     # this class' seats are FULL in prefill: the full fit is its fit (formhp-cost-store-1107)
                ab = ff.solve()
                if ab is None:
                    segs.append(f"{cls} [full seat]: fit unidentified (n={ff.n:.0f}; every row of every window is sent: price = host ms per dense row)")
                    continue
                q = fit_quality(ff.to_list(), min_n=PF_MIN_ROUNDS)
                segs.append(f"{cls} [full seat]: no link seed (placement-independent rows) -> fit {ab[1]:.3f} us/dense row + {ab[0]:.0f} us/chunk "
                            f"(n={ff.n:.0f} t={q['t']:.1f} {'PASS' if q['ok'] else 'REJECT: ' + q['why']})")
                continue
            rs_ = (mall.get("round_surcharge") or {}).get(cls)
            if rs_:   # v11: the compact seat's PRICE; the per-row figures that follow stay the cascade's swap gain and the display
                segs.append(f"{cls}: PRICE round surcharge {rs_['marg_ms']:.1f} ms per prefill round ({rs_['rounds']} rounds{' kept' if rs_.get('kept') else ''}, "
                            f"{rs_['hit_rows']:.0f} hit rows, {rs_['tokens']:.0f} tokens; placement-independent: shown, not weighed)")
            ab = f.solve()
            seed = self.seed_us.get(cls)
            if ab is None:
                segs.append(f"{cls}: seed {seed if seed is None else round(seed, 2)} us/row, fit unidentified (n={f.n:.0f})")
                continue
            q = fit_quality(f.to_list(), min_n=PF_MIN_ROUNDS)
            mm = (mall.get("per_class") or {}).get(cls, {})
            segs.append(f"{cls}: seed {seed if seed is None else round(seed, 2)} us/row -> fit {ab[1]:.2f} us/row + {ab[0]:.0f} us/chunk "
                        f"(n={f.n:.0f} t={q['t']:.1f} {'PASS' if q['ok'] else 'REJECT: ' + q['why']})"
                        + (f"; price {mm['us_per_row']:.2f} us/row basis {mm['basis']} (latency {mm.get('lat_us_per_row', '-')}, marginal {mm.get('marg_us_per_row', '-')}), the last to arrive in "
                           f"{100 * mm.get('crit_share', 0.0):.0f} % of the rounds, hit share {mm.get('hit_share', '-')} at {mm.get('n_per_layer', '-')} experts/layer"
                           f" -> q {mm.get('hit_q', '-')}" if mm else ""))
        m = self.measured()
        self._feed_owner_rates(m)
        self.terms = prefill_terms(self, self.layers, m) if self.layers > 0 else self.terms
        PF_TERMS[:] = [self.terms]   # reference swap: live_prefill_terms returns this dict, nothing is computed on the reader's thread
        share = (f"share seed {PREFILL_SHARE_INITIAL:g} -> " + (f"measured {m['share']:.3f}" if "share" in m else
                 f"measured: not yet ({self.rounds}/{PF_MIN_SHARE_ROUNDS} prefill rounds, {self.dec_rounds}/{PF_MIN_DECODE_ROUNDS} decode rounds)"))
        rate = (f"chunk rate seed {PREFILL_TOK_S_INITIAL:.0f} -> " + (f"{m['tok_s']:.0f} tok/s" if "tok_s" in m else "not yet")
                + f"; decode round seed {DECODE_ROUND_US_INITIAL / 1e3:.1f} ms -> " + (f"{m['round_us'] / 1e3:.1f} ms" if "round_us" in m else "not yet"))
        self.emit(f"{MARK_PF_FIT} rounds={self.rounds} " + " | ".join(segs) + f" | {share}; {rate}; gated values go to the next plan "
                  f"({'stored' if self.persist and self.key else 'not stored'})")
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register("class-balance", "seat_excess_ms", 0.0, 0.0, lower_is_better=True,
                         cost="no round-path cost beyond the SEAT-HITS snapshot; the model and the pairing run on the side thread / the line builder",
                         physics_src="no_partner_seat_holds_the_layer_longer_than_the_host_own_expert_work")
            for j in self.ext:
                cls = self.names[j]
                ls_ = self.last.get(cls)
                if ls_ and ls_["chunks"]:
                    _fe.observe("class-balance", ls_["ms"] / ls_["chunks"], key=f"prefill_seat{j}_ms_per_chunk_window")
                if self.seed_us.get(cls):
                    _fe.observe("class-balance", float(self.seed_us[cls]), key=f"prefill_seat{j}_us_per_row_seed")
                ab = self.fits[cls].solve()
                if ab is not None and cls in m.get("per_class", {}):
                    _fe.observe("class-balance", float(ab[1]), key=f"prefill_seat{j}_us_per_row_fit")
                abf = self.fits_full[cls].solve()
                if abf is not None and cls in m.get("per_class_full", {}):
                    _fe.observe("class-balance", float(abf[1]), key=f"prefill_seat{j}_full_us_per_row_fit")
            if "share" in m:
                _fe.observe("class-balance", float(m["share"]), key="prefill_share_measured")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        if self.persist and self.key and m:
            key = (round(m.get("share", -1), 2), round(m.get("tok_s", 0) / 100.0), tuple(sorted((c, round(v["us_per_row"], 1)) for c, v in m.get("per_class", {}).items())),
                   tuple(sorted((c, round(v["us_per_row"], 2)) for c, v in m.get("per_class_full", {}).items())),
                   tuple(sorted((c, round(v["marg_ms"])) for c, v in m.get("round_surcharge", {}).items())))
            if key != getattr(self, "_stored", None):
                self._stored = key
                try:
                    write_prefill(self.key, m, self.path or None)
                except Exception as exc:  # noqa: BLE001 -- an instrument
                    logger.debug("%s store failed: %s", MARK_PF_FIT, exc)


# ---------------------------------------------------------------------------------------------------------------------------
# CLI: seed the tier-cost store's class entries from a boot's host log
# ---------------------------------------------------------------------------------------------------------------------------
#: the live PrefillClock of this boot (one; set by ``attach``) -- the cascade's prefill terms read it (:func:`live_prefill_terms`)
PF_LIVE: List["PrefillClock"] = []


def prefill_terms(clock: "PrefillClock", layers: int, m: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, float]]:
    """formhp-classcost-lookup-1107: per COMPACT class the prefill price in DECODE-EQUIVALENT us, from the clock's MEASURED quantities (hit share calibrated at the
    seat's measured expert count, the ARRIVAL LATENCY per hit row as the price (review A1), the measured prefill share / decode round / chunk rate; the initial
    constants only for the ones not measured yet) -- the SAME numbers :class:`PrefillPrice` carries into the plan, one function for the plan and the cascade:
      ``seat_us_layer`` = what the seat costs per decode round and layer window now (``weight x chunk tokens x L (1 - (1 - q)^n) x lat_us_per_row / L``): the
      term the cascade's equal-work SPEED adds;
      ``d_expert_us`` = what ONE more expert of a layer adds (``weight x tokens x b_marg x -ln(1 - q) (1 - q)^n``) -- the SWAP GAIN: priced with the seat's
      MARGINAL ms per hit row (what the pass gains when the seat takes less; ``crit_share`` x the latency price while that fit is not there), because only a
      move off the critical seat shortens the pass;
      plus the inputs (``q``, ``n``, ``us_per_row``, ``marg_us_per_row``, ``weight``, ``hit_share``, ``crit_share`` = the share of rounds the seat ARRIVED LAST, ``basis``).
    Classes without a calibrated hit probability or a price are absent. Called on the PFSEAT SIDE thread (``_fit_line``); readers take :func:`live_prefill_terms`."""
    m = clock.measured() if m is None else m
    share = float(m.get("share", PREFILL_SHARE_INITIAL))
    round_us = float(m.get("round_us", DECODE_ROUND_US_INITIAL))
    tok_s = float(m.get("tok_s", PREFILL_TOK_S_INITIAL))
    tokens = (clock.pf_tokens / clock.pf_chunks) if clock.pf_chunks > 0 else 0.0
    if tokens <= 0 or share <= 0.0 or share >= 1.0 or layers <= 0:
        return {}
    w = (share / (1.0 - share)) * (round_us / (tokens / max(1.0, tok_s) * 1e6))
    out: Dict[str, Dict[str, float]] = {}
    for cls, e in (m.get("per_class") or {}).items():
        q, n, b = float(e.get("hit_q", 0.0) or 0.0), float(e.get("n_per_layer", 0.0) or 0.0), float(e.get("us_per_row", 0.0) or 0.0)
        if q <= 0.0 or n <= 0.0 or b <= 0.0:
            continue
        crit = float(e.get("crit_share", 0.0))
        bm = float(e["marg_us_per_row"]) if e.get("marg_us_per_row") else b * crit
        out[cls] = {"seat_us_layer": w * tokens * hit_layers_cal(q, n, 1.0) * b, "d_expert_us": w * tokens * bm * (-math.log1p(-q)) * (1.0 - q) ** n,
                    "q": q, "n": n, "us_per_row": b, "marg_us_per_row": bm, "weight": w, "hit_share": float(e.get("hit_share", 0.0)), "crit_share": crit,
                    "basis": str(e.get("basis", "?"))}
    return out


#: the cascade's prefill terms, computed on the PFSEAT side thread at every fit and stored BY REFERENCE (one dict per fit): the readers (the plan thread, the
#: tuner's line, the gaps) take this reference and compute nothing -- review A5: ``clock.measured()`` cost 110 us per call, 3-4 calls per ``partner_gaps``
PF_TERMS: List[Dict[str, Dict[str, float]]] = [{}]


def live_prefill_terms(layers: int = 0) -> Dict[str, Dict[str, float]]:
    """The prefill terms of the live clock -- the dict the clock's side thread last stored (O(1): a reference, nothing is computed here; ``layers`` is kept for the
    old signature). Never raises. STABLE INTERFACE for the compact x16 decision (``decide_seats``): ``{class: {seat_us_layer, d_expert_us, q, n, us_per_row,
    marg_us_per_row, weight, hit_share, crit_share, basis}}``, ``crit_share`` = the share of prefill rounds the class ARRIVED LAST."""
    return PF_TERMS[0]


def live_row_share(cls: str, n_per_layer: float) -> Optional[float]:
    """STABLE INTERFACE (A4): the MEASURED prefill row share ``1 - (1 - q)^n`` a class's seat would get with ``n_per_layer`` experts of a layer, from the live
    calibrated per-expert hit probability ``q`` (:func:`hit_probability`); None without a measurement (the caller then uses its modelled prior). O(1)."""
    t = PF_TERMS[0].get(cls)
    if not t or n_per_layer <= 0:
        return None
    return float(1.0 - (1.0 - float(t["q"])) ** float(n_per_layer))


def _main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover - thin wrapper over fit_from_logs
    import argparse

    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as _topo

    ap = argparse.ArgumentParser(description="FORMHP-CLASS-COST: seed the tier-cost store's per-class entries from a host log "
                                             "(FORMHP-PEERSKEW seat arrivals x FORMHP-SEAT-HITS windows)")
    ap.add_argument("log")
    ap.add_argument("--peer-cards", default=os.environ.get("FLLIPER_FORMHP_PEER_CARDS", ""))
    ap.add_argument("--key", default="", help="the tier-cost store key (formhp_tier_cost.plan_key) whose entry gets the classes")
    ap.add_argument("--store", default="")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    cards = _topo.parse_peer_cards(a.peer_cards, len(a.peer_cards.split(";"))) if a.peer_cards else ()
    with open(a.log, errors="replace") as fh:
        lines = fh.read().splitlines()
    fits = fit_from_logs(lines, cards)
    for cls, e in fits.items():
        print(cls, "REJECTED: " + e.get("why", "") if e.get("status") == "rejected" else "measured", {k: v for k, v in e.items() if k != "sums"})
    if a.write and a.key and fits:
        path = a.store or tc.store_path()
        ent = tc.lookup(a.key, path)
        if ent is None:
            print("no tier-cost entry for the key: nothing to merge into")
            return 1
        ent = merge_into_entry(ent, fits, cards)
        print("written" if tc.write_entry(a.key, ent, path) else "NOT written", path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
