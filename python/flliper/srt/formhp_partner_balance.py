# SPDX-License-Identifier: Apache-2.0
"""formhp-partnerbal-1108: partner balance in the decode -- experts move by the MEASURED finish time of the partner cards, not by heat alone.

Why: in 230v7m the two 3080s answer last in 84 % of the layer samples (PEERSKEW last_share 0.43 / 0.41),
their seat time is 11.8-12.4 ms per round against 6.3-6.7 ms on the V100 x16 and 8.3-9.0 ms on the x4 (bs4-6); the host waits 8.5-9.1 ms per round
for the partners (GRAPHCLOCK peer_wait). The heat-ranked LFU keeps the order host > 3080 > V100 > CPU: the 3080s hold the next-hottest experts after
the 5090 and stand still (gap host_peer 2414-3346 lookups, no 3080 <-> 5090 pair in 35 min), the V100s hold colder experts and wait.

What it does: ONE balance step per measured PEERSKEW window, on the plan thread inside ``CascadeExecutor.plan_lfu`` (no round-path work, no timer;
the measurement arrives as an event from the PEERSKEW line builder and the SEAT-HITS flush). Per layer the slowest partner by its MEASURED per-layer
finish time (PEERSKEW ``seat<k>_med_us``) gives its hottest expert to the 5090, the 5090's coldest goes to the FASTEST partner of that layer, that
partner's coldest goes to the CPU row and the CPU's hottest takes the slow partner's freed slot -- a 4-cycle

    c (slow partner) -> 5090,  v (5090) -> fast partner,  w (fast partner) -> CPU,  z (CPU) -> slow partner

of which every leg is an existing route (host<->peer up, host<->peer down, peer<->cpu both ways); there is no card-to-card path in this tree
(``no_path``), so a 3080 -> V100 transfer has to pass the 5090 and the CPU row. The 5090 gets hotter (c in, its coldest out), the CPU row does not.

The decision is priced in the units the boot measured, nothing invented here:

* per partner seat the class price of its card (``formhp_class_cost.ClassCosts``: per touched expert for the Marlin class, per lookup for the sm70
  class -- the unit of each class), the 5090's own price per touched expert (the plan's host costs);
* per expert its touch probability / lookups per round from the decayed heat and the SEAT-HITS rows (``formhp_place_cost.expected_touched``);
* per seat the probability that it is the one the host waits for (PEERSKEW ``last_share``): the first-order gain of a cycle is
  ``last_share[slow] x d_slow - last_share[fast] x d_fast`` us per round (the CPU row's extra touches at their full price);
* no overshoot: after the cycle the fast partner and the 5090 stay at or below the slow partner's predicted finish time in that layer;
* it pays back: gain x horizon >= the measured price of two pairs (``SwapTuner.swap_cost``; a cycle moves four experts). The horizon is how long the
  CURRENT fastest partner has been the fastest (consecutive PEERSKEW windows), in rounds of ``t_round``, never below the usage memory -- a SMALL
  gain waits until the imbalance has proven itself (review N5: a large one may act on a young imbalance, the floor is the usage memory), and the horizon
  restarts whenever the fastest partner changes;
* one step per window: after a step the next waits for a window that measured it (``seq + 2``) -- the step never acts twice on one picture.

Instrument: ``partnerbal`` on the FORMHP-SWAP-TUNE summary line (``partner_finish_ms`` per partner tier, ``spread_ms`` = max - min, horizon, cycles)
and FEATURE-EFFECT ``partner-balance`` (metric ``spread_ms``, lower is better; ``cycles`` counted). Switch ``FLLIPER_FORMHP_PARTNERBAL`` (default ON),
``FLLIPER_FORMHP_PARTNERBAL_PER_LAYER`` (2) = cycles per layer and step.

Prior art (Fremdprojekte): DeepSeek EPLB (MIT) -- greedy balanced packing by measured load per rank; here with
heterogeneous per-card prices (EPLB assumes equal ranks) and a payback gate, because every move costs decode time. Basalt ``spread_experts`` (MIT,
already ported: the load-per-bandwidth choice of the CPU chain) is the heat form this step replaces by the measured finish time.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["ENV_ON", "ENV_PER_LAYER", "FE", "WHY_KEYS", "Cycle", "PartnerBalance", "Snapshot", "active", "on", "per_layer", "plan_layer_cycles",
           "set_active"]

ENV_ON = "FLLIPER_FORMHP_PARTNERBAL"
ENV_PER_LAYER = "FLLIPER_FORMHP_PARTNERBAL_PER_LAYER"
FE = "partner-balance"
MARK = "FORMHP-PARTNERBAL"


def on() -> bool:
    """``FLLIPER_FORMHP_PARTNERBAL`` (default ON): the balance step of the plan."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PARTNERBAL.get())
    except Exception:  # noqa: BLE001
        return os.environ.get(ENV_ON, "1").strip().lower() not in ("0", "false", "off", "no", "")


#: v100-1225: what decides the exchanges of this server in place of the plan the balance step is a part of (:func:`replaced_by`); "" = that plan runs
_REPLACED: List[str] = [""]


def replaced_by(what: str) -> None:
    """v100-1225: ``what`` decides this server's exchanges, not ``CascadeExecutor.plan_lfu``. The balance step sits in that plan and nowhere else, so it never runs then, whatever the switch says: every start
    with FORMHP-BUFSWAP said "partnerbal on ... steps=0 last_why=no_window_yet" to its end. Said once here, and by the summary, the ON line and the FEATURE-EFFECT from then on."""
    _REPLACED[0] = str(what or "")
    if _REPLACED[0] and on():
        logger.info("%s IDLE: %s decides the exchanges of this server and has no balance step. %s=1 changes nothing here; the partners' finish times are measured all the same", MARK, _REPLACED[0], ENV_ON)


def state() -> str:
    """``off`` (the switch), ``idle(<who decides instead>)`` or ``on``."""
    return "off" if not on() else f"idle({_REPLACED[0]})" if _REPLACED[0] else "on"


def per_layer() -> int:
    """``FLLIPER_FORMHP_PARTNERBAL_PER_LAYER`` (2): cycles per layer and step (the rate bound of one step; the payback gate and the overshoot rule
    end a layer earlier)."""
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_PARTNERBAL_PER_LAYER.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0, int(float(os.environ.get(ENV_PER_LAYER, "2"))))
        except (TypeError, ValueError):
            return 2


# ---------------------------------------------------------------------------------------------------------------------------
# the pure per-layer rule
# ---------------------------------------------------------------------------------------------------------------------------
class Cycle(NamedTuple):
    """One balance cycle of a layer: ``c`` slow partner -> 5090, ``v`` 5090 -> fast partner, ``w`` fast partner -> CPU, ``z`` CPU -> slow partner.
    ``gain_us`` = the first-order gain per round (us), ``d_slow_us`` / ``d_fast_us`` / ``d_host_us`` = the predicted change of the three cards'
    finish times in this layer (us; slow: decrease, fast and host: increase)."""

    c: int
    slow: int
    v: int
    fast: int
    w: int
    z: int
    gain_us: float
    d_slow_us: float
    d_fast_us: float
    d_host_us: float


def _units(share: np.ndarray, lookups: float, unit: str) -> np.ndarray:
    """Per expert the units its class is priced in, per round: ``distinct`` = the probability it is touched at least once among the layer's
    ``lookups`` routed lookups of a round, ``lookups`` = its expected lookups per round."""
    if unit == "lookups":
        return share * float(lookups)
    from flliper.srt.layers.moe.formhp_place_cost import expected_touched

    return expected_touched(share, float(lookups))


#: formhp-ladder-1109 L3: the reasons one layer's balance ends WITHOUT a cycle (``no_cycle_passes`` of the SWAP-TUNE line was these eight conditions in one word,
#: audit v100-kaskade-audit-1109 Stelle 3). ``took`` = the layer took at least one cycle, ``refused`` = its cycles were planned but caps / admission refused the
#: first (set by the executor's step). One key per layer and step, so the counts sum to the layers evaluated (layer 0 is skipped).
WHY_KEYS = ("took", "refused", "pre_empty", "no_finish", "no_cand", "balanced", "z_none", "v_none", "pick_none", "heat_order", "d_slow",
            "overshoot", "host_late", "cpu_hotter", "payback")


def plan_layer_cycles(u: np.ndarray, tier_row: Sequence[int], *, tiers: Sequence[int], finish_us: Sequence[float], prices: Sequence[Tuple[str, float]],
                      share: Sequence[Optional[float]], lookups: float, horizon_rounds: float, cycle_cost_us: float,
                      host_per_us: float = 0.0, host_us: Optional[float] = None, cpu_per_us: Optional[float] = None,
                      blocked: Optional[Any] = None, max_cycles: int = 2, tier_host: int = 0, tier_cpu: int = 3,
                      why: Optional[Dict[str, int]] = None) -> List[Cycle]:
    """The balance cycles of ONE layer (pure) -- see :func:`_plan_layer_cycles`. ``why`` (formhp-ladder-1109 L3, optional) is a counter dict that gets ONE key
    of :data:`WHY_KEYS` incremented: ``took`` when the layer took a cycle, else the condition that ended it."""
    out, reason = _plan_layer_cycles(u, tier_row, tiers=tiers, finish_us=finish_us, prices=prices, share=share, lookups=lookups, horizon_rounds=horizon_rounds,
                                     cycle_cost_us=cycle_cost_us, host_per_us=host_per_us, host_us=host_us, cpu_per_us=cpu_per_us, blocked=blocked,
                                     max_cycles=max_cycles, tier_host=tier_host, tier_cpu=tier_cpu)
    if why is not None:
        k = "took" if out else reason
        why[k] = why.get(k, 0) + 1
    return out


def _plan_layer_cycles(u: np.ndarray, tier_row: Sequence[int], *, tiers: Sequence[int], finish_us: Sequence[float], prices: Sequence[Tuple[str, float]],
                       share: Sequence[Optional[float]], lookups: float, horizon_rounds: float, cycle_cost_us: float,
                       host_per_us: float = 0.0, host_us: Optional[float] = None, cpu_per_us: Optional[float] = None,
                       blocked: Optional[Any] = None, max_cycles: int = 2, tier_host: int = 0, tier_cpu: int = 3) -> Tuple[List[Cycle], str]:
    """The balance cycles of ONE layer (pure). ``u`` = the layer's decayed heat per expert, ``tier_row`` its tier per expert, ``tiers`` the swapping
    partner tiers, ``finish_us`` per tier the MEASURED finish time of that partner in this layer (PEERSKEW per-layer median, us; nan = unstamped),
    ``prices`` per tier (unit, us per unit), ``share`` per tier the PEERSKEW last_share (None = equal shares), ``lookups`` the routed lookups of the
    layer per round, ``horizon_rounds`` / ``cycle_cost_us`` the payback gate, ``host_per_us`` / ``host_us`` the 5090's price per touched expert and its
    modelled own time in this layer (None = not checked), ``cpu_per_us`` the CPU row's price per touched expert (None = the CPU row must not get
    hotter: ``u[w] <= u[z]``), ``blocked`` experts that take no move (pins, experts this plan already moves).

    Each step: slow = the partner with the LATEST finish (that has an expert to give), fast = the partner with the EARLIEST finish among the others;
    c = the slow partner's hottest, v = the 5090's coldest, w = the fast partner's coldest, z = the CPU row's hottest. Taken when the 5090 gets hotter
    (``u[c] > u[v]``), the slow partner gets lighter, neither the fast partner nor the 5090 overshoots the slow partner, and the first-order gain pays
    back the two pairs' price within the horizon. The predicted finish times carry over to the next step of the same layer."""
    out: List[Cycle] = []
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    row = np.asarray(tier_row).astype(np.int64).reshape(-1)
    tot = float(u.sum())
    if tot <= 0.0 or u.size == 0 or max_cycles <= 0 or lookups <= 0.0 or not (horizon_rounds > 0.0):
        return out, "pre_empty"
    tiers = [int(t) for t in tiers]
    T = {t: float(f) for t, f in zip(tiers, finish_us) if f is not None and math.isfinite(float(f))}
    if len(T) < 2:
        return out, "no_finish"
    pr = {t: (str(p[0]), float(p[1])) for t, p in zip(tiers, prices) if p is not None}
    if any(t not in pr for t in T):
        return out, "no_finish"
    known = [s for s in share if s is not None]
    lam = {t: (float(s) if s is not None else (1.0 / len(tiers))) for t, s in zip(tiers, share)} if known else {t: 1.0 / len(tiers) for t in tiers}
    sh = u / tot
    p_touch = _units(sh, lookups, "distinct")
    units = {unit: _units(sh, lookups, unit) for unit in {p[0] for p in pr.values()}}
    free = np.ones(u.size, dtype=bool)
    if blocked is not None:
        b = np.asarray(sorted(blocked) if isinstance(blocked, (set, frozenset)) else blocked)
        if b.dtype == bool:
            free &= ~b.reshape(-1)[: u.size]
        elif b.size:
            free[b.astype(np.int64)] = False
    th = float(host_us) if host_us is not None and math.isfinite(float(host_us)) else None

    def pick(tier: int, hottest: bool) -> Optional[int]:
        m = np.flatnonzero((row == tier) & free)
        if m.size == 0:
            return None
        # ties: the lower expert id (deterministic order of the plan, like the LFU)
        k = np.lexsort((m, -u[m])) if hottest else np.lexsort((m, u[m]))
        return int(m[k[0]])

    reason = "took"   # the loop ends without a break only after ``max_cycles`` cycles (then ``out`` is non-empty and the wrapper counts ``took``)
    for _ in range(int(max_cycles)):
        cand = [t for t in T if pick(t, True) is not None]
        if len(cand) < 2:
            reason = "no_cand"
            break
        slow = max(cand, key=lambda t: (T[t], -t))
        fast = min((t for t in cand if t != slow), key=lambda t: (T[t], t))
        if not T[slow] > T[fast]:
            reason = "balanced"
            break
        c, v, w, z = pick(slow, True), pick(tier_host, False), pick(fast, False), pick(tier_cpu, True)
        if c is None or v is None or w is None or z is None:
            reason = "z_none" if z is None else ("v_none" if v is None else "pick_none")   # c / w cannot be None: ``slow`` and ``fast`` are candidates
            break
        if not u[c] > u[v]:
            reason = "heat_order"
            break   # the 5090 would get colder: the heat order host > partner stays (the LFU would reverse it)
        us, uf = units[pr[slow][0]], units[pr[fast][0]]
        d_slow = pr[slow][1] * float(us[c] - us[z])
        d_fast = pr[fast][1] * float(uf[v] - uf[w])
        d_host = float(host_per_us) * float(p_touch[c] - p_touch[v])
        if not d_slow > 0.0:
            reason = "d_slow"
            break
        if T[fast] + d_fast > T[slow] - d_slow:
            reason = "overshoot"
            break   # overshoot: the fast partner would end later than the slow one
        if th is not None and th + d_host > T[slow] - d_slow:
            reason = "host_late"
            break   # the 5090's own work would become the late seat
        if cpu_per_us is None:
            if u[w] > u[z]:
                reason = "cpu_hotter"
                break   # no CPU price: the CPU row must not get hotter
            cpu_cost = 0.0
        else:
            cpu_cost = float(cpu_per_us) * max(0.0, float(p_touch[w] - p_touch[z]))
        gain = lam.get(slow, 0.0) * d_slow - lam.get(fast, 0.0) * d_fast - cpu_cost
        if gain * float(horizon_rounds) < float(cycle_cost_us):
            reason = "payback"
            break   # does not pay back within the horizon (the next cycle of this layer gains less)
        out.append(Cycle(c, slow, v, fast, w, z, gain, d_slow, d_fast, d_host))
        T[slow] -= d_slow
        T[fast] += d_fast
        if th is not None:
            th += d_host
        free[[c, v, w, z]] = False
    return out, reason


# ---------------------------------------------------------------------------------------------------------------------------
# the measurement: PEERSKEW window x SEAT-HITS window -> snapshot (events, no timer)
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Snapshot:
    """What one PEERSKEW window measured, frozen for the plan thread: ``tiers`` = the partner tier of every seat (seat order), ``finish_us`` [S, L] the
    per-layer median finish time of every seat (nan = unstamped), ``sums_ms`` per seat the SUM over layers (the seat's time per round), ``share`` the
    last_share per seat, ``host_us`` [L] the 5090's modelled own time per layer (None before a SEAT-HITS window), ``lookups`` routed lookups per layer
    and round (None before a SEAT-HITS window), ``fastest`` the seat with the earliest round finish, ``age_s`` how long it has been the fastest."""

    seq: int
    t: float
    tiers: Tuple[int, ...]
    finish_us: np.ndarray
    sums_ms: Tuple[Optional[float], ...]
    share: Tuple[Optional[float], ...]
    host_us: Optional[np.ndarray]
    lookups: Optional[float]
    fastest: Optional[int]
    age_s: float

    @property
    def spread_ms(self) -> Optional[float]:
        s = [x for x in self.sums_ms if x is not None]
        return (max(s) - min(s)) if len(s) >= 2 else None


_ACTIVE: List[Optional["PartnerBalance"]] = [None]


def active() -> Optional["PartnerBalance"]:
    """The process's armed balance (the host rank's), None without one."""
    return _ACTIVE[0]


def set_active(pb: Optional["PartnerBalance"]) -> None:
    _ACTIVE[0] = pb


class PartnerBalance:
    """The host side's measured picture for the balance step. ``tiers`` = the partner tier of every seat in seat order, ``costs`` the boot's
    :class:`formhp_class_cost.ClassCosts` (per seat class price and unit), ``host_costs`` = (host fixed us, host us per touched expert),
    ``top_k`` the router's. :meth:`attach` subscribes to the PEERSKEW window and the SEAT-HITS flush; nothing here runs in the round path."""

    def __init__(self, tiers: Sequence[int], *, layers: int, top_k: int, costs: Any = None, host_costs: Tuple[float, float] = (0.0, 0.0),
                 emit: Optional[Callable[[str], None]] = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.tiers = tuple(int(t) for t in tiers)
        self.layers = int(layers)
        self.top_k = max(1, int(top_k))
        self.costs = costs
        self.host_costs = (float(host_costs[0]), float(host_costs[1]))
        self.emit = emit if emit is not None else logger.info
        self.clock = clock
        self._lock = threading.Lock()
        self._snap: Optional[Snapshot] = None
        self._seq = 0
        self._fastest: Optional[int] = None
        self._fastest_t = 0.0
        self._host_us: Optional[np.ndarray] = None
        self._lookups: Optional[float] = None
        self.cycles_total = 0
        self.steps = 0
        self.last_cycles = 0
        self.last_gain_us = 0.0
        self.last_horizon = 0.0
        self.last_why = "no window yet"
        #: formhp-ladder-1109 L3: layers by the reason their balance ended (:data:`WHY_KEYS`), cumulative and of the last step; steps the plan did NOT run
        #: (``peers_only`` = a prefill room is held, ``seq_wait`` = the window after the last step has not measured it yet); step-level early exits
        self.why_total: Dict[str, int] = {}
        self.why_last: Dict[str, int] = {}
        self.skips: Dict[str, int] = {}
        self._hits = None

    # -- prices ------------------------------------------------------------------------------------------------------------
    def prices(self) -> Optional[List[Tuple[str, float]]]:
        """Per seat (unit, us per unit) of its card class; None without class costs (the step then does nothing -- no price is invented)."""
        c = self.costs
        if c is None:
            return None
        try:
            out = []
            for j in range(len(self.tiers)):
                k = c.seat_cost(j)
                unit = "lookups" if str(getattr(k, "unit", "distinct")) == "lookups" else "distinct"
                out.append((unit, float(k.per_us)))
            return out
        except Exception:  # noqa: BLE001 -- a foreign cost object
            return None

    # -- events ------------------------------------------------------------------------------------------------------------
    def attach(self, hits: Any = None) -> "PartnerBalance":
        from flliper.srt import formhp_peerskew as _ps

        if hits is not None and hasattr(hits, "callbacks"):
            hits.callbacks.append(self.on_hits)
            self._hits = hits
        _ps.subscribe_window(self.on_skew)
        set_active(self)
        return self

    def detach(self) -> None:
        from flliper.srt import formhp_peerskew as _ps

        _ps.unsubscribe_window(self.on_skew)
        if self._hits is not None:
            try:
                self._hits.callbacks.remove(self.on_hits)
            except ValueError:
                pass
        if active() is self:
            set_active(None)

    def on_hits(self, w: Mapping[str, Any]) -> None:
        """SEAT-HITS window: the routed lookups per layer and round (rows_med x top_k) and the 5090's modelled own time per layer."""
        try:
            rows = float(w.get("rows", float("nan")))
            if math.isfinite(rows) and rows > 0.0:
                self._lookups = rows * self.top_k
            hd = np.asarray([float("nan") if x is None else float(x) for x in w["distinct"][0]], dtype=np.float64)
            if self.host_costs[1] > 0.0:
                self._host_us = self.host_costs[0] + self.host_costs[1] * hd
        except Exception as exc:  # noqa: BLE001 -- an instrument feed
            logger.debug("%s hits window failed: %s", MARK, exc)

    def on_skew(self, meds: Sequence[Sequence[Any]], info: Mapping[str, Any]) -> None:
        """PEERSKEW window: per seat the per-layer median finish time and the round sums -> a new snapshot (and the FEATURE-EFFECT)."""
        try:
            S = len(self.tiers)
            if len(meds) < S:
                return
            fin = np.full((S, self.layers), np.nan, dtype=np.float64)
            for j in range(S):
                for l, x in enumerate(list(meds[j])[: self.layers]):
                    if x is not None:
                        fin[j, l] = float(x)
            sums = tuple((None if x is None else float(x)) for x in list(info.get("seat_sum_med_ms") or [None] * S)[:S])
            share = tuple((None if x is None else float(x)) for x in list(info.get("last_share") or [None] * S)[:S])
            now = self.clock()
            have = [(v, j) for j, v in enumerate(sums) if v is not None]
            fastest = min(have)[1] if have else None
            with self._lock:
                if fastest is None or fastest != self._fastest:
                    self._fastest, self._fastest_t = fastest, now
                self._seq += 1
                self._snap = Snapshot(self._seq, now, self.tiers, fin, sums, share,
                                      None if self._host_us is None else self._host_us.copy(), self._lookups, fastest, now - self._fastest_t)
            self._effect(self._snap)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.debug("%s window failed: %s", MARK, exc)

    def snapshot(self) -> Optional[Snapshot]:
        return self._snap

    def _effect(self, snap: Snapshot) -> None:
        try:
            from flliper.srt import feature_effect as _fe

            _fe.register(FE, "spread_ms", 0.0, 0.0, lower_is_better=True,
                         cost="one balance step per PEERSKEW window on the plan thread (4-cycles through the 5090 and the CPU row, each paid back by the "
                              "measured pair price within the horizon); no round-path work",
                         physics_src="equal_partner_finish_time_per_layer")
            _fe.set_active(FE, 1 if state() == "on" else 0)
            try:   # formhp-ladder-1109 L3: FEATURE-EFFECT ladder (the 3080 ladder, formhp_v100_room) books its zeros at every PEERSKEW window too
                from flliper.srt import formhp_v100_room as _vr

                _vr.ladder_touch()
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            sp = snap.spread_ms
            if sp is not None:
                _fe.observe(FE, float(sp))
            for j, v in enumerate(snap.sums_ms):
                if v is not None:
                    _fe.observe(FE, float(v), key=f"t{self.tiers[j]}_finish_ms")
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    # -- the plan's report -------------------------------------------------------------------------------------------------
    def note_step(self, cycles: int, gain_us: float, horizon: float, why: str, seq: Optional[int] = None,
                  layers: Optional[Mapping[str, int]] = None) -> None:
        """The plan's report of one step. ``layers`` (formhp-ladder-1109 L3) = per layer the reason it ended (:data:`WHY_KEYS` counts of THIS step); a step that
        ended before any layer was looked at (no prices, no SEAT-HITS window, < 2 partners) is counted under ``step_<why>``."""
        self.last_cycles, self.last_gain_us, self.last_horizon, self.last_why = int(cycles), float(gain_us), float(horizon), str(why)
        step = dict(layers) if layers is not None else {"step_" + str(why).replace(" ", "_"): 1}
        self.why_last = step
        for k, v in step.items():
            self.why_total[k] = self.why_total.get(k, 0) + int(v)
        if cycles:
            self.steps += 1
            self.cycles_total += int(cycles)
            try:
                from flliper.srt import feature_effect as _fe

                _fe.count(FE, "cycles", float(cycles))
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    def note_skip(self, kind: str) -> None:
        """formhp-ladder-1109 L3: a plan that did not run the step -- ``peers_only`` (a prefill room is held: a cycle takes a 5090 slot) or ``seq_wait`` (the
        window after the last step has not measured it yet). A counter store, no timer."""
        self.skips[kind] = self.skips.get(kind, 0) + 1

    @staticmethod
    def _fmt_counts(d: Mapping[str, int]) -> str:
        items = [(k, int(v)) for k, v in d.items() if int(v)]
        return ",".join(f"{k}:{v}" for k, v in sorted(items, key=lambda kv: (-kv[1], kv[0]))) or "-"

    def summary(self) -> str:
        """The ``partnerbal`` part of the FORMHP-SWAP-TUNE summary line: per partner tier its measured finish time per round (ms), the spread (max - min),
        the fastest seat's age, the last step (cycles, predicted gain per round, horizon, why it ended) and the totals."""
        s = self._snap
        if s is None:
            fin = "-"
            spread = "-"
            age = "-"
            seq = 0
        else:
            fin = ",".join(f"t{t}:{'-' if v is None else f'{v:.2f}'}" for t, v in zip(s.tiers, s.sums_ms))
            sp = s.spread_ms
            spread = "-" if sp is None else f"{sp:.2f}"
            age = f"{s.age_s:.0f}"
            seq = s.seq
        return (f"partnerbal {state()} partner_finish_ms={fin} spread_ms={spread} fastest_age_s={age} window={seq} "
                f"last_cycles={self.last_cycles} last_gain_us={self.last_gain_us:.1f} horizon_rounds={self.last_horizon:.0f} "
                f"last_why={self.last_why.replace(' ', '_')} cycles_total={self.cycles_total} steps={self.steps} "
                f"why_last={self._fmt_counts(self.why_last)} why_total={self._fmt_counts(self.why_total)} skips={self._fmt_counts(self.skips)}")

    def on_line(self) -> str:
        p = self.prices()
        return (f"{MARK} {state().upper() if not _REPLACED[0] else state()}: partner tiers {list(self.tiers)}, prices "
                + (",".join(f"t{t}:{u_}:{v:.3g}us" for t, (u_, v) in zip(self.tiers, p)) if p else "NONE (no class costs: the step does nothing)")
                + f", host {self.host_costs[1]:.3g} us/touched expert; ONE step per PEERSKEW window on the plan thread: per layer the latest partner by its "
                  "measured finish gives its hottest expert to the 5090, the 5090's coldest goes to the earliest partner, its coldest to the CPU row, the "
                  "CPU's hottest to the freed slot; taken when gain x horizon >= 2 x swap_cost (horizon = how long the fastest partner has been the "
                  f"fastest), no overshoot, <= {per_layer()} per layer ({ENV_ON}=0 = off, {ENV_PER_LAYER})")
