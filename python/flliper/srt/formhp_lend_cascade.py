# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LEND-CASCADE (formhp-opferkette-1110): the FIXED chain of the 5090's lend victims.

The rule is of 10.11.,
the order of the stages below.
Since 08.11.: the CPU last, never while a VRAM place is free; the prefill waits for the relocation briefly; the relocation is never slowed.

THE CHAIN (stages, in this order; NO expert ever jumps a stage, never 5090 -> V100 directly):

  1. ``3080``   a host victim (the 5090's COLDEST experts: the grow's victim band) goes to a FREE home of a 3080 (both 3080s: the one with the most free homes in the
                layer first, ties by the Hauptverteiler's measured ``target_order`` -- the order INSIDE a stage may follow the measurement, the stage order never).
  2. ``v100a``  no free 3080 home in the layer: the 3080's COLDEST expert moves over the PEER RELAY (3080 -> V100, the existing data path) to a free home of the
                x16 V100 and so makes the home: the next plan places the victim there (stage 1).
  3. ``v100b``  no free x16 home in the layer: the x16 V100 hands ITS coldest expert to the x4 V100 (kind ``ladder``, a V100 -> V100 move over the host mailbox: the
                v100a's UP slot is copied into the v100b's DOWN slot, ``CascadeSwapDriver._stage_up`` ``v2v``), which frees an x16 home for stage 2 in the next plan.
  4. ``cpu``    only when no 3080 home and no V100 home is free (physics) -- named by FORMHP-LEND-VICTIMS' reason, counted here as ``stage=cpu``.

NAMED EXCEPTION (planner 10.11.): when the FIRST stage cannot make room for a victim -- every 3080
expert of the layer is pinned or lent, no 3080 tier is live, or the peer relay is off -- the victim takes the next free V100 home in chain order (v100a, then v100b) instead
of the CPU: ``FORMHP-LEND-CASCADE stage=v100a ... role=victim-no-room reason=3080_no_room``, own counter ``no_room_victims`` in FEATURE-EFFECT ``lend-cascade``. The CPU
comes only when NO stage has a home.

INVARIANT (checked by :func:`inversions`, FEATURE-EFFECT ``lend-cascade``): per layer no slower card holds a hotter expert than a faster card above it (5090 > 3080 >
v100a > v100b, by the heat the cascade plans with). Every stage gives its COLDEST expert, so a move never creates a new inversion; the instrument counts the pairs
that are inverted (a pre-existing one included) per stage boundary.

Pure functions + the instrument; the cascade (``CascadeSwapDriver._plan_room_v100``) feeds the pure planner with its live free homes and launches the result as
FLIP jobs (kind ``out`` = victims host -> 3080 home, kind ``ladder`` = 3080 -> V100 relays and V100 -> V100 shifts that make the homes). Nothing here runs in the
round path; no switch: the chain is the rule (new features ON; a switch that brings the old V100-first rule back does not exist).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-LEND-CASCADE"
FE_NAME = "lend-cascade"
TIER_HOST, TIER_CPU = 0, 3

Move = Tuple[int, int, int, int, int, int]

#: stage names; the V100 stages are lettered in chain order (the x16 first): v100a, v100b, ...
STAGE_3080, STAGE_CPU = "3080", "cpu"

#: cumulative per boot (the lines' ``total_*`` fields); ``reset_for_tests`` clears them
STATS: Dict[str, int] = {"jobs": 0, "victims_3080": 0, "relay_moves": 0, "shift_moves": 0, "cpu": 0, "deferred": 0, "no_room": 0, "no_room_victims": 0, "inv_checks": 0}
#: the last planning pass's waits / refusals (the plan thread stores it as ONE dict update -- idempotent, no counter; the launch line prints it)
LAST_PLAN: Dict[str, int] = {"deferred": 0, "no_place": 0, "no_room": 0}
#: MiB of one expert-layer payload (the cascade sets it from its mailbox codec; 0 = unknown -> ``mib=n/a``)
EXPERT_MIB: Dict[str, float] = {"v": 0.0}


def reset_for_tests() -> None:
    for k in STATS:
        STATS[k] = 0
    LAST_PLAN.update(deferred=0, no_place=0, no_room=0)
    EXPERT_MIB["v"] = 0.0


def set_expert_mib(mib: float) -> None:
    EXPERT_MIB["v"] = max(0.0, float(mib))


class Chain(NamedTuple):
    """The live chain of this boot: ``t3080`` = the 3080 tiers (stage 1; their order is the Hauptverteiler's measured order, a tie-break only), ``v100`` = the
    V100 tiers in FIXED link order (x16 first: ``room_tiers``), one stage each."""
    t3080: Tuple[int, ...]
    v100: Tuple[int, ...]


def stage_of(chain: Chain, tier: int) -> str:
    t = int(tier)
    if t in chain.t3080:
        return STAGE_3080
    if t in chain.v100:
        return "v100" + chr(ord("a") + chain.v100.index(t))
    return STAGE_CPU if t == TIER_CPU else f"tier{t}"


class Plan(NamedTuple):
    """One planning pass. ``direct`` = host victim -> free 3080 home (job kind ``out``); ``ladder`` = the moves that MAKE homes (job kind ``ladder``): a 3080's coldest
    expert -> a free x16 home over the relay (stage 2) and an x16's coldest -> a free x4 home (stage 3) -- their commit frees the home the victim takes in the next plan;
    ``deferred`` = victims that wait for the next plan (a per-job cap, a hold, a home a ladder move is making); ``no_place`` = victims no home exists for in any stage
    (physics: the grow sends them to the CPU, stage 4); ``no_room_moves`` = victims whose layer's FIRST stage cannot make room (no 3080 tier live, the peer relay
    off, every 3080 expert pinned or lent): the rule 08.11. -- they go to the next free home in chain order
    (v100a, then v100b), named ``reason=<first stage>_no_room``; ``no_room`` = how many (the counter). The CPU only when no stage has a home."""
    direct: List[Move]
    ladder: List[Move]
    deferred: int
    no_place: int
    no_room: int
    no_room_moves: List[Move] = []


def job_of(plan: Plan) -> Tuple[List[Move], str]:
    """The ONE job to launch from a plan (the cascade runs one job at a time): the victims that have a free 3080 home go first (the prefill waits for them), then the
    ladder's homes-making moves. ``([], '')`` = nothing to launch."""
    if plan.direct or plan.no_room_moves:
        return list(plan.direct) + list(plan.no_room_moves), "out"
    if plan.ladder:
        return plan.ladder, "ladder"
    return [], ""


def _coldest(tier_of_row: np.ndarray, tiers: Sequence[int], heat_row: Optional[np.ndarray], skip: set, l: int) -> List[int]:
    es = [int(x) for x in np.nonzero(np.isin(tier_of_row, list(tiers)))[0].tolist() if (l, int(x)) not in skip]
    es.sort(key=lambda x: ((float(heat_row[x]) if heat_row is not None else 0.0), x))
    return es


def plan_cascade(tier_of: np.ndarray, slot_of: np.ndarray, victims: Mapping[int, Sequence[int]], heat: Optional[np.ndarray], chain: Chain,
                 spares: Callable[[int, int], List[int]], caps_down: Dict[int, int], caps_up: Dict[int, int],
                 held: Callable[[int, int], bool] = lambda l, t: False, pinned: Callable[[int], Any] = lambda l: (),
                 lent: Optional[Mapping[Tuple[int, int], int]] = None, relay_ok: bool = True,
                 cell_caps: Optional[Mapping[Tuple[int, int], int]] = None) -> Plan:
    """The chain over the host victims -- pure over its inputs.

    ``victims`` = ``{layer: [experts]}`` (the pending room's lend victims = the 5090's coldest); only those still on the host and not pinned count, the hottest first
    across layers (the colder ones are the CPU tier's if the homes run out, as in ``formhp_v100_room.room_moves``). ``spares(l, tier)`` = the free homes of the tier in
    the layer; ``caps_down[tier]`` = DOWN items the tier's lane / mailbox takes in one job, ``caps_up[tier]`` = UP items of a seat (the relay's / shift's source half),
    both decremented as used. ``held(l, tier)`` = a NACK hold on (layer, tier). ``lent`` = ``{(layer, expert): tier}`` of experts lent earlier (never displaced by a
    ladder move: they are the 5090's, on loan). ``relay_ok`` False = the PEER RELAY path is off (``FLLIPER_FORMHP_PEER_RELAY=0``): no ladder is possible.
    ``cell_caps`` = ``{(layer, tier): homes a victim may take}`` of a STAGE grow's lane (``VictimSet.caps``: the places above the room's share and the ring's spares;
    a cell it does not name has none) -- None = every free home (a room target's own set)."""
    cand = []
    for l, vs in victims.items():
        l = int(l)
        pin = set(int(x) for x in (pinned(l) or ()))
        for e in vs:
            e = int(e)
            if int(tier_of[l][e]) == TIER_HOST and e not in pin:
                h = float(heat[l][e]) if heat is not None else 0.0
                cand.append((-h, l, e))
    cand.sort()
    free: Dict[Tuple[int, int], List[int]] = {}

    def homes(l: int, t: int) -> List[int]:
        k = (int(l), int(t))
        if k not in free:
            free[k] = list(spares(int(l), int(t)))
            if cell_caps is not None:   # a stage grow's lane: only the places above the room's share and the ring's spares (a cell the set does not name has none)
                free[k] = free[k][:max(0, int(cell_caps.get(k, 0)))]
        return free[k]

    # the stages that EXIST in this boot: the 3080s as one stage (when a 3080 is live), then one stage per V100 in chain order. A stage that does not exist is not
    # skipped: with no live 3080 (both seats off / static) the chain starts at the v100a, victims go to ITS homes first.
    t3080 = tuple(int(t) for t in chain.t3080)
    stages: List[Tuple[int, ...]] = ([t3080] if t3080 else []) + [(int(v),) for v in chain.v100]
    direct: List[Move] = []
    rest: List[Tuple[int, int]] = []
    if not stages:
        return Plan([], [], 0, len(cand), 0, [])
    first = stages[0]
    order = {int(t): i for i, t in enumerate(first)}
    # stage 1: the first stage's homes. Inside the stage: the tier with the most free homes in the layer, ties by the measured order (``chain.t3080``)
    pre_deferred = 0
    for _h, l, e in cand:
        best = None
        blocked = False
        for t in first:
            n = len(homes(l, int(t)))
            if n <= 0:
                continue
            if caps_down.get(int(t), 0) <= 0 or held(l, int(t)):
                blocked = True   # a free home behind a per-job cap / a hold: the victim waits for it, the first stage is not "full"
                continue
            if best is None or (n, -order[int(t)]) > best[0]:
                best = ((n, -order[int(t)]), int(t))
        if best is None:
            if blocked:
                pre_deferred += 1
            else:
                rest.append((l, e))
            continue
        t = best[1]
        direct.append((l, e, TIER_HOST, int(slot_of[l][e]), t, int(homes(l, t).pop(0))))
        caps_down[t] -= 1
    ladder: List[Move] = []
    deferred = pre_deferred
    no_place = no_room = 0
    nr_moves: List[Move] = []

    def no_room_to_v100(l: int, e: int, stage_j: int) -> None:
        """the first stage cannot make room for victim (l, e): it takes the home of stage ``stage_j`` (the first LATER stage with a free home: v100a, else v100b) -- never the CPU while a home is free"""
        nonlocal no_room
        tv = int(stages[stage_j][0])
        nr_moves.append((l, e, TIER_HOST, int(slot_of[l][e]), tv, int(homes(l, tv).pop(0))))
        caps_down[tv] -= 1
        no_room += 1
    lent_keys = set((int(k[0]), int(k[1])) for k in (lent or {}))
    moved: set = set()          # (layer, expert) already given a ladder move in this pass
    cold: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}   # per (layer, tiers): the coldest-first candidates, sorted ONCE (the plan thread's GIL: not per victim)

    def cands(l: int, tiers: Tuple[int, ...]) -> List[int]:
        k = (l, tiers)
        if k not in cold:
            pin_ = set(int(x) for x in (pinned(l) or ()))
            cold[k] = _coldest(np.asarray(tier_of[l]), tiers, heat[l] if heat is not None else None, {(l, x) for x in pin_} | lent_keys, l)
        return cold[k]

    def drop(l: int, x: int) -> None:
        moved.add((l, x))
        for (ll, _t), lst in cold.items():
            if ll == l and x in lst:
                lst.remove(x)

    for l, e in rest:
        row = np.asarray(tier_of[l])
        # the first LATER stage with a free home (a capped / held stage is transient: the victim waits, never skips ahead)
        stage_i = None
        transient = False
        for j in range(1, len(stages)):
            tv = int(stages[j][0])
            if held(l, tv) or caps_down.get(tv, 0) <= 0:
                transient = True   # a capped / held stage is never skipped: the victim waits for it (the next job / the hold's end)
                break
            if homes(l, tv):
                stage_i = j
                break
        if stage_i is None:
            if transient:
                deferred += 1
            else:
                no_place += 1   # no home in the first stage and none in any later one: physics -> the grow sends the victim to the CPU (stage 4)
            continue
        if stage_i == 1:
            # the first stage's COLDEST expert whose seat can send (cap) -> stage 2's free home: a 3080 over the peer relay, a V100 over the host mailbox (v2v)
            if t3080 and not relay_ok:
                no_room_to_v100(l, e, stage_i)   # the peer relay is off: a 3080 expert has no way to a V100 -- the victim takes the V100 home itself (named)
                continue
            ws = cands(l, first)
            if not ws:
                no_room_to_v100(l, e, stage_i)   # no expert of the first stage can leave (all pinned / lent): the victim takes the next free V100 home (named, not the CPU)
                continue
            w = None
            for x in ws:
                ts = int(row[x])
                if caps_up.get(ts, 0) > 0 and not held(l, ts):
                    w = x
                    break
            if w is None:
                deferred += 1
                continue
            ts = int(row[w])
            tv = int(stages[1][0])
            ladder.append((l, w, ts, int(slot_of[l][w]), tv, int(homes(l, tv).pop(0))))
            caps_up[ts] -= 1
            caps_down[tv] -= 1
            drop(l, w)
            continue
        # a later stage (3, 4, ...) has the home: the stage before it is full in this layer -- it hands ITS coldest expert on; the freed home takes the displaced
        # expert of the stage above in the next plan. The victim waits for it.
        src_t = int(stages[stage_i - 1][0])
        dst_t = int(stages[stage_i][0])
        cs = cands(l, (src_t,))
        c = next((x for x in cs if caps_up.get(src_t, 0) > 0 and not held(l, src_t)), None)
        if c is None:
            if cs:
                deferred += 1
            else:
                no_room_to_v100(l, e, stage_i)   # the stage before the free home has no expert that could move on (pinned / lent): the victim takes that home
            continue
        ladder.append((l, c, src_t, int(slot_of[l][c]), dst_t, int(homes(l, dst_t).pop(0))))
        caps_up[src_t] -= 1
        caps_down[dst_t] -= 1
        drop(l, c)
        deferred += 1
    return Plan(direct, ladder, deferred, no_place, no_room, nr_moves)


def plan_inversion_reduce(tier_of: np.ndarray, slot_of: np.ndarray, heat: Optional[np.ndarray], chain: Chain,
                          caps_up: Dict[int, int], caps_down: Dict[int, int],
                          pinned: Callable[[int], Any] = lambda l: (), lent: Optional[Mapping[Tuple[int, int], int]] = None,
                          held: Callable[[int, int], bool] = lambda l, t: False,
                          layers: Optional[Sequence[int]] = None) -> List[Move]:
    """formhp-invreduce-1111 (the order 5090 > 3080 > v100a > v100b > CPU must HOLD; review B4/B5 rework).

    At every stage boundary (INCLUDING v100b|CPU) the HOTTEST expert of the slower stage swaps with the COLDEST of the faster stage
    above it, until the boundary is ordered. Each swap is a 2-cycle permutation of two occupied homes -- no free home needed; the device
    lands it in place (formhp-inplace-1111: _check_flip / stale_moves / _aux_check_moves accept a permutation). Review B4: a GLOBAL used-set
    of experts and homes -- every expert and every home is used AT MOST ONCE per plan (the earlier form planned all boundaries against the
    same row and gave an expert two destinations in 289/400 probe worlds); the pools skip used experts, each swap marks both experts and
    both homes. Bounded by caps_up/caps_down per tier; skips pinned/lent/held. Pure; returns the swap moves (two per pair)."""
    if heat is None:
        return []
    groups: List[Tuple[str, Tuple[int, ...]]] = [("5090", (TIER_HOST,)), (STAGE_3080, tuple(int(t) for t in chain.t3080))]
    groups += [(stage_of(chain, t), (int(t),)) for t in chain.v100]
    groups += [(STAGE_CPU, (TIER_CPU,))]
    groups = [(n, ts) for n, ts in groups if ts]
    lent_keys = set((int(k[0]), int(k[1])) for k in (lent or {}))
    tier_of = np.asarray(tier_of)
    slot_of = np.asarray(slot_of)
    L = int(tier_of.shape[0])
    used_e: set = set()                          # (layer, expert) already given a move in this plan
    used_h: set = set()                          # (layer, tier, slot) already a source or destination in this plan
    moves: List[Move] = []
    for a in range(len(groups) - 1):
        _fn, fast_ts = groups[a]
        _sn, slow_ts = groups[a + 1]
        for l in (range(L) if layers is None else [int(x) for x in layers]):
            row = tier_of[l]
            hr = np.asarray(heat[l], np.float64)
            pin = set(int(x) for x in (pinned(l) or ())) | {e for (ll, e) in lent_keys if ll == l}

            def pool(ts: Tuple[int, ...]) -> List[int]:
                return [int(x) for x in np.nonzero(np.isin(row, list(ts)))[0].tolist()
                        if int(x) not in pin and (l, int(x)) not in used_e and not held(l, int(row[int(x)]))]

            fast = pool(fast_ts)
            slow = pool(slow_ts)
            if not fast or not slow:
                continue
            fast.sort(key=lambda x: (float(hr[x]), x))          # coldest first
            slow.sort(key=lambda x: (-float(hr[x]), x))         # hottest first
            fi = si = 0
            while fi < len(fast) and si < len(slow):
                cf, hs = fast[fi], slow[si]
                if float(hr[hs]) <= float(hr[cf]):
                    break                                       # boundary ordered
                ft, st = int(row[cf]), int(row[hs])
                fs, ss = int(slot_of[l][cf]), int(slot_of[l][hs])
                if (l, ft, fs) in used_h or (l, st, ss) in used_h:
                    fi += 1; si += 1; continue                  # a home already taken by an earlier boundary's swap
                if caps_up.get(ft, 0) <= 0 or caps_down.get(st, 0) <= 0 or caps_up.get(st, 0) <= 0 or caps_down.get(ft, 0) <= 0:
                    break                                       # a cap of either tier is spent
                moves.append((l, cf, ft, fs, st, ss))
                moves.append((l, hs, st, ss, ft, fs))
                caps_up[ft] -= 1; caps_down[st] -= 1; caps_up[st] -= 1; caps_down[ft] -= 1
                used_e.add((l, cf)); used_e.add((l, hs))
                used_h.add((l, ft, fs)); used_h.add((l, st, ss))
                fi += 1; si += 1
    return moves


def inversions(tier_of: np.ndarray, heat: Optional[np.ndarray], chain: Chain, layers: Optional[Sequence[int]] = None, host_tier: int = TIER_HOST) -> Dict[str, int]:
    """The ordering invariant, counted: per stage boundary the PAIRS (x on the faster card, y on the slower one) with ``heat[y] > heat[x]`` -- a slower card holding a
    hotter expert than a faster one above it, summed over ``layers`` (default all). Keys ``<fast>|<slow>`` for 5090|3080, 3080|v100a, v100a|v100b ... (the 3080s are one
    stage; the V100s in chain order). Pure; O(layers x E log E). 0 everywhere = the invariant holds."""
    out: Dict[str, int] = {}
    if heat is None:
        return out
    groups = [("5090", (int(host_tier),)), (STAGE_3080, tuple(int(t) for t in chain.t3080))] + [(stage_of(chain, t), (int(t),)) for t in chain.v100]
    groups = groups + [(STAGE_CPU, (TIER_CPU,))]   # formhp-invreduce-1111 (review): the v100b|CPU boundary was missing
    groups = [(n, ts) for n, ts in groups if ts]
    names = [n for n, _ in groups]
    for a in range(len(groups) - 1):
        out[f"{names[a]}|{names[a + 1]}"] = 0
    L = int(np.asarray(tier_of).shape[0])
    for l in (range(L) if layers is None else [int(x) for x in layers]):
        row = np.asarray(tier_of[l])
        hr = np.asarray(heat[l], np.float64)
        sets = [np.sort(hr[np.isin(row, list(ts))]) for _n, ts in groups]
        for a in range(len(groups) - 1):
            fast = sets[a]
            for b in range(a + 1, len(groups)):   # every slower card against every faster one above it (not only the neighbour)
                slow = sets[b]
                if fast.size and slow.size:
                    # pairs (x in fast, y in slow) with heat[x] < heat[y]
                    n_pairs = int(np.searchsorted(fast, slow, side="left").sum())
                    key = f"{names[a]}|{names[b]}"
                    out[key] = out.get(key, 0) + n_pairs
    return out


# ----------------------------------------------------------------------------------------------------------------------- instruments
#: at most this many layers per job are checked for inversions (the check runs where the job is launched: bounded, named in the line)
INV_LAYERS_MAX = 12


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    m = f.samples.get("metric", [])
    c = f.counters
    n = lambda k: int(c.get(k, 0.0))  # noqa: E731
    v3, vc = n("victims_3080"), n("victims_cpu")
    tot = v3 + vc
    stages = ",".join(f"{k[6:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("stage_")) or "-"
    inv = ",".join(f"{k[4:]}:{int(v)}" for k, v in sorted(c.items()) if k.startswith("inv_") and k != "inv_checks") or "-"
    invs = f.samples.get("inv_pairs", [])
    share = (lambda x: f"{(x / tot):.3f}" if tot else "-")  # noqa: E731
    extra = (f"jobs={len(m)} share_3080_p50={fe.fmt(fe.pct(m, 0.5))} victims_3080={v3} ({share(v3)}) victims_cpu={vc} ({share(vc)}) relay_moves={n('relay_moves')} "
             f"shift_moves={n('shift_moves')} moves_by_stage={stages} deferred={n('deferred')} no_room_victims={n('no_room_victims')} (first stage could not make room: pinned / lent / relay off -> the next free V100 home, never the CPU) "
             f"inversion_pairs_by_boundary={inv} (the invariant: no slower card holds a hotter expert than a faster one above it; checks={n('inv_checks')} "
             f"pairs_per_check_p50={fe.fmt(fe.pct(invs, 0.5))} max={fe.fmt(max(invs) if invs else 0.0)}) "
             f"total_victims_3080={STATS['victims_3080']} total_relay={STATS['relay_moves']} total_shift={STATS['shift_moves']} total_cpu={STATS['cpu']} "
             f"(the chain: 3080 -> v100a x16 -> v100b x4 -> CPU)")
    ninv = sum(int(v) for k, v in c.items() if k.startswith("inv_") and k != "inv_checks")
    if not tot and not n("relay_moves") and not n("shift_moves") and not n("no_room_victims"):
        return "OK", "no lend victim in the window", extra
    if ninv:
        return "IMPL_GAP", (f"{ninv} inverted pair(s) seen at the jobs' launch (a slower card holding a hotter expert than a faster one above it: {inv}) -- the chain moves "
                            "only each stage's coldest, so these are older placements the heat balance has not yet ordered"), extra
    if n("no_room_victims"):
        return "IMPL_GAP", (f"{n('no_room_victims')} victim(s) found no 3080 expert that could leave (pinned / lent / relay off) and took a V100 home directly "
                            "(reason 3080_no_room; the CPU was not used)"), extra
    if vc:
        return "AT_PHYSICS", f"{vc} victim(s) to the CPU tier: no 3080 and no V100 home was free (chain exhausted)", extra
    return "OK", "every victim of the window followed the chain (3080 first)", extra


def _reg() -> Any:
    from flliper.srt import feature_effect as fe

    fe.register(FE_NAME, "share_of_victims_on_3080_per_job", 1.0, 1.0, cost="a counter per room job; the inversion check over <= %d touched layers per job" % INV_LAYERS_MAX,
                lower_is_better=False,
                physics_src="a free 3080 home (or one the 3080's coldest expert vacates over the relay) costs the prefill and the decode less than a V100 place",
                verdict_fn=_verdict)
    return fe


def on_line(chain: Chain) -> str:
    return (f"{MARK} ON: 5090 lend victims (the coldest) follow the fixed chain 3080 {list(chain.t3080)} (measured order inside the stage) -> "
            f"{' -> '.join(f'{stage_of(chain, t)} tier {t}' for t in chain.v100) or '(no V100)'} -> CPU, no stage skipped, a victim reaches a V100 directly only when the 3080 stage cannot make room (reason=3080_no_room); a full 3080 hands its "
            f"coldest experts to the v100a over the peer relay, a full v100a its coldest to the v100b (kind ladder), the victim then takes the home; one line per job and stage "
            f"(stage= moves= mib=), FEATURE-EFFECT {FE_NAME} = share per stage + inversion pairs per stage boundary; no switch (the chain is the rule)")


def _mib(n: int) -> str:
    return f"{n * EXPERT_MIB['v']:.0f}" if EXPERT_MIB["v"] > 0 else "n/a"


def note_launch(chain: Chain, moves: Sequence[Move], kind: str, job_id: int = -1, tier_of: Optional[np.ndarray] = None,
                heat: Optional[np.ndarray] = None) -> Optional[str]:
    """One room job LAUNCHED (scheduler thread, O(moves) + the bounded inversion check): one ``FORMHP-LEND-CASCADE`` line per (stage, role) the job's moves went to
    (``stage=3080|v100a|v100b moves=N mib=M``), the counters and FEATURE-EFFECT ``lend-cascade``. ``kind`` 'out' = victims (host -> a 3080 home), 'ladder' = the moves that
    make homes (role ``relay`` = a 3080's expert -> a V100, role ``shift`` = a V100's expert -> the next V100). With ``tier_of`` / ``heat`` the touched layers'
    inversion pairs per stage boundary (max INV_LAYERS_MAX layers). Returns the lines (tests); None = not a cascade job."""
    if kind not in ("out", "ladder") or not moves:
        return None
    per: Dict[Tuple[str, str], int] = {}
    first_tiers = tuple(chain.t3080) or tuple(chain.v100[:1])
    first_name = stage_of(chain, first_tiers[0]) if first_tiers else "?"
    for m in moves:
        if kind == "out":
            # a victim on the FIRST stage follows the chain; one on a later stage means the first stage could not make room (never the CPU while a home is free)
            role = "victim" if int(m[4]) in first_tiers else "victim-no-room"
        else:
            role = "relay" if int(m[2]) in chain.t3080 else "shift"
        key = (stage_of(chain, int(m[4])), role)
        per[key] = per.get(key, 0) + 1
    STATS["jobs"] += 1
    n_relay = sum(n for (s, r), n in per.items() if r == "relay")
    n_shift = sum(n for (s, r), n in per.items() if r == "shift")
    n_vic = sum(n for (s, r), n in per.items() if r == "victim")
    n_nr = sum(n for (s, r), n in per.items() if r == "victim-no-room")
    STATS["victims_3080"] += n_vic
    STATS["no_room_victims"] += n_nr
    STATS["relay_moves"] += n_relay
    STATS["shift_moves"] += n_shift
    inv: Dict[str, int] = {}
    nl = 0
    if tier_of is not None and heat is not None:
        try:
            layers = sorted({int(m[0]) for m in moves})[:INV_LAYERS_MAX]
            nl = len(layers)
            inv = inversions(tier_of, heat, chain, layers)
            STATS["inv_checks"] += 1
        except Exception:  # noqa: BLE001 -- an instrument
            inv = {}
    inv_txt = (" inversion_pairs{" + ",".join(f"{k}:{v}" for k, v in sorted(inv.items())) + f"}} (layers_checked={nl})") if inv else ""
    lines: List[str] = []
    for (s, r), n in sorted(per.items()):
        lines.append(f"{MARK} job={job_id} stage={s} moves={n} mib={_mib(n)} kind={kind} role={r}"
                     f"{(' reason=' + first_name + '_no_room') if r == 'victim-no-room' else ''}{inv_txt if not lines else ''} "
                     f"last_plan{{deferred:{LAST_PLAN['deferred']},no_place:{LAST_PLAN['no_place']},no_room:{LAST_PLAN['no_room']}}} totals: victims_3080={STATS['victims_3080']} "
                     f"relay={STATS['relay_moves']} shift={STATS['shift_moves']} cpu={STATS['cpu']}")
    for ln in lines:
        logger.info("%s", ln)
    try:   # the instrument of formhp-ladder-1109 (FEATURE-EFFECT ``ladder``): the chain IS that ladder -- victims on 3080 homes = hits, displaced 3080 experts on V100 homes = relay moves
        from flliper.srt import formhp_v100_room as _vr

        hv = (lambda m: float(heat[int(m[0])][int(m[1])]) if heat is not None else 0.0)  # noqa: E731
        if kind == "out":
            _vr.ladder_note("hits", float(n_vic))
            _vr.ladder_note("heat_to_3080", sum(hv(m) for m in moves))
        else:
            _vr.ladder_note("relay_jobs", 1.0)
            _vr.ladder_note("relay_moves", float(n_relay))
            _vr.ladder_note("pairs", float(n_relay + n_shift))
            _vr.ladder_note("v100_places", float(n_relay + n_shift))
            _vr.ladder_note("heat_cold_to_v100", sum(hv(m) for m in moves))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        fe = _reg()
        if kind == "out":
            fe.count(FE_NAME, "victims_3080", float(n_vic))
        if n_nr:
            fe.count(FE_NAME, "no_room_victims", float(n_nr))
        if n_relay:
            fe.count(FE_NAME, "relay_moves", float(n_relay))
        if n_shift:
            fe.count(FE_NAME, "shift_moves", float(n_shift))
        for (s, r), n in per.items():
            fe.count(FE_NAME, f"stage_{s}_{r}", float(n))
        for k, v in inv.items():
            if v:
                fe.count(FE_NAME, "inv_" + k, float(v))
        if inv:
            fe.count(FE_NAME, "inv_checks", 1.0)
            fe.observe(FE_NAME, float(sum(inv.values())), key="inv_pairs")
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return "\n".join(lines)


def note_grow(partner: int, cpu: int, kind: str = "", reason: str = "") -> Optional[str]:
    """One grow's victims (called by FORMHP-LEND-VICTIMS' grow line): ``partner`` = victims that left the host tier for a chain place since the previous grow (always
    a 3080 home: the chain never sends a victim to a V100 directly), ``cpu`` = victims the grow demoted to the CPU tier -- STAGE 4, with its named reason / kind (one
    line). The metric of FEATURE-EFFECT ``lend-cascade``: the share of the grow's victims that stayed on the chain (target 1)."""
    p, n = max(0, int(partner)), max(0, int(cpu))
    if p + n <= 0:
        return None
    STATS["cpu"] += n
    line = None
    try:
        fe = _reg()
        fe.observe(FE_NAME, p / float(p + n))
        if n:
            fe.count(FE_NAME, "victims_cpu", float(n))
            fe.count(FE_NAME, "stage_cpu", float(n))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    if n:
        line = (f"{MARK} stage=cpu moves={n} mib={_mib(n)} kind={kind or '-'} reason={str(reason)[:200]} totals: victims_3080={STATS['victims_3080']} "
                f"relay={STATS['relay_moves']} shift={STATS['shift_moves']} cpu={STATS['cpu']}")
        logger.info("%s", line)
    return line
