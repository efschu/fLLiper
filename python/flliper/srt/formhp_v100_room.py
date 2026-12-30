# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-room-1106: the victims of the prefill ROOM lend go to FREE places of the external V100 partners before the CPU tier.

The chunk room (``formhp_chunk_fit.ChunkFit.room`` -> ``HostKvElastic.set_transient`` -> ``_room_grow`` -> ``grow(why=room)``) gives host
expert slots to a prefill chunk's transient; ``plan_layer_shrink`` picks the victims (the coldest host experts) and demoted them to the CPU
tier (``dst=cpu``) only. With the V100s as partners (tiers 4 = x16, 5 = x4; host-RAM mailbox, PREPARE / LAND / COMMIT) three parts:

(i) RESERVE: each swapping V100 keeps free local slots per layer (handshake ``spare_per_layer``) and the cascade's map has as many free
    homes of its tier (``CascadeSwapDriver.add_spare_slots``). Size: the PEAK of the measured lends (``formhp_tier_cost.plan_lend_peak_mib``,
    the store's ``lend_mib_samples`` that ``plan_lend_rows`` prices the plan's lend with) over the host's expert-layer bytes, spread over
    the layers, x16 first; per V100 at most what its VRAM holds above the 1-GB plan corridor (``formhp_v100_experts.vram_plan``) and
    128 experts per layer (``MAX_EXPERTS_PER_LAYER``); at least ``RING_MIN`` (the cascade's own V100 swaps commit as flips into them).
    The free homes stay the cascade's: a pair move may land in one (the count of free homes is unchanged by a pair).
(ii) LEND VICTIMS -> V100: the victims are decided where the grow decides them -- the KV-AHEAD target of a pending ROOM
    (``HostKvElastic.ahead_room_victims``, the grow's own ``_victim_band`` at the predicted level) -- and the cascade moves them, beside the
    rounds, as one FLIP job host slot -> free V100 home (mailbox DOWN, LAND on the V100's swap thread, COMMIT = tier flip by table
    record; :func:`room_moves`, hottest victim to the faster link). The grow then finds those slots empty and demotes only the rest
    (to the CPU as before). No free V100 home left: the cascade's LADDER also pairs a victim with a colder V100 expert
    (``ladder_pairs(peer_tiers=...)``), so the coldest GPU expert of the layer is the one that goes to the CPU.
(iii) BACK: once no room is held and none is pending, the lent experts still on a V100 come back into free host slots (one FLIP job
    V100 -> host: PREPARE, UP staging, COMMIT; the V100 releases the local slot at that COMMIT) -- :func:`return_moves`.

Only with external partners (``FLLIPER_FORMHP_EXTERNAL_PEERS`` > 0) and swapping V100 seats; without them nothing here runs (the three
cards' path is byte-identical). ``FLLIPER_FORMHP_V100_ROOM`` (default ON) = 0 only to bisect. Nothing here runs in
the round path: the moves are cascade jobs (its plan step, its staging threads, its commit at a boundary).

Lines: ``FORMHP-V100-ROOM ON`` once per boot (reserve per seat, source, ladder tiers); ``FEATURE-EFFECT name=v100-room`` at the end of
every room hold (hand-back): lend victims on V100 against CPU, back / still out, the decode's cold lookups and door wait per round while
the room is lent / right after / without a lend (``formhp_chunk_fit.DECODE_COLD`` / ``DECODE_DOOR``)."""

from __future__ import annotations

import importlib
import logging
import math
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: F401 -- the tier codes are the placement's (einecode S2 C8)
from flliper.srt.formhp_vram_haus import PLAN_FREE_MIB  # THE planning corridor: the main distributor's one definition (einecode S2 L1/L2)

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-ROOM"
FE_NAME = "v100-room"
ENV = "FLLIPER_FORMHP_V100_ROOM"
SPARE_ENV = "FLLIPER_FORMHP_V100_SPARE_SLOTS"  # an explicit spare per layer (every swapping V100) wins over the computed reserve
#: formhp-room-plan-start-1106 (F6): without a lend history the reserve starts at the plan's priced chunk-room lend (default ON)
PLAN_START_ENV = "FLLIPER_FORMHP_ROOM_EXT_PLAN_START"
#: the reserve of this boot: its source (history / env / plan / explicit / none) and the free homes per layer summed over the seats
RESERVE: Dict[str, Any] = {"src": "-", "per_layer": 0, "start_mib": 0.0, "free_min": 0, "room_per_layer": 0, "surplus_per_layer": 0,
                           "room_by_tier": {}, "margin_mib": {}}
#: formhp-growlane-1107: places above the room peak (the stage grow's victims, FLLIPER_FORMHP_GROW_LANE) up to what each card's VRAM holds
SURPLUS_ENV = "FLLIPER_FORMHP_V100_STAGE_SURPLUS"
#: free homes per layer a swapping V100 keeps at least (its own cascade swaps commit as flips into them)
RING_MIN = 2
NO_ROW = -1

#: per boot: moves of the room jobs, the CPU victims of room grows (formhp_kv_elastic ``_ahead_line``), refusals, holds
#: formhp-nocpu-1108: out_capped = launched 'out' jobs that carried a tier's whole mailbox share, out_dropped = 'out' jobs a KV grow (or the commit
#: entry after one) dropped, out_kept = 'out' jobs a KV grow kept (staged, FLLIPER_FORMHP_ROOM_KEEP_THROUGH_GROW) -- FORMHP-LEND-VICTIMS' causes
STATS: Dict[str, int] = {"out_launched": 0, "out_jobs": 0, "out_moves": 0, "back_jobs": 0, "back_moves": 0, "nacks": 0, "hold_v100": 0, "hold_cpu": 0,
                         "hold_back": 0, "holds": 0, "cpu_total": 0, "out_capped": 0, "out_dropped": 0, "out_kept": 0}


def reset_for_tests() -> None:
    for k in STATS:
        STATS[k] = 0
    RESERVE.update(src="-", per_layer=0, start_mib=0.0, free_min=0, room_per_layer=0, surplus_per_layer=0, room_by_tier={}, margin_mib={})
    ladder_reset_for_tests()


def plan_start_on(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(PLAN_START_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def switch_on(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def armed(env: Optional[Mapping[str, str]] = None) -> bool:
    """External partners in this boot (``FLLIPER_FORMHP_EXTERNAL_PEERS`` > 0) and the switch on."""
    from flliper.srt import formhp_topology as _topo

    try:
        n = _topo.external_peers(env)
    except ValueError:
        return False
    return n > 0 and switch_on(env)


# -------------------------------------------------------------------------------------------------------------------- (i) reserve
def _experts_mod():
    """The V100 experts library, the normal import (ONE module object per process; einecode S2: was a second instance loaded by file path)."""
    return importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts")


def vram_fit(assignment: Mapping[int, Sequence[int]], vram_mib: int, prefill_graph: bool = True) -> Callable[[int], bool]:
    """``fits(spare)``: the V100's arena + buffers (``formhp_v100_experts.vram_plan`` with that spare per layer) stay below its VRAM minus
    the 1-GB plan corridor (``PLAN_FREE_MIB``; VRAM rule 24.10.: planned on 1 GB free). ``vram_mib`` <= 0: no bound.
    ``prefill_graph`` (v100pfpass-1109 review D4): False for a seat that takes no prefill rows -- it allocates no static prefill-piece buffers, so none are booked.
    formhp-v100vramconst2-1110: ``vram_plan``'s total now holds ALL fixed items (arena + buffers, both graph pools, CUDA context + peer window + lane staging,
    post-init seed; the 7xc3 default ladders: 64 decode buckets, prefill rungs 128..2048), so ``vram_mib`` is the card's real NVML total (16144), not a number
    with a hand-made deduction."""
    if int(vram_mib) <= 0:
        return lambda r: True
    X = _experts_mod()
    budget = (int(vram_mib) - int(PLAN_FREE_MIB)) << 20
    asg = {int(L): list(v) for L, v in assignment.items()}
    kw = {} if prefill_graph else {"prefill_graph": False}
    return lambda r: int(X.vram_plan(asg, spare=int(r), **kw)["total"]) <= budget


def surplus_on(env: Optional[Mapping[str, str]] = None) -> bool:
    e = os.environ if env is None else env
    return str(e.get(SURPLUS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def reserve_plan(counts: Mapping[int, Sequence[int]], fits: Mapping[int, Callable[[int], bool]], lend_rows: int, L: int,
                 order: Sequence[int], *, ring_min: int = RING_MIN, max_per_layer: int = 128,
                 surplus: bool = False, room_out: Optional[Dict[int, int]] = None) -> Tuple[Dict[int, int], str]:
    """Spare places per layer of each swapping V100 seat -> ``({seat: spare_per_layer}, note)``. Pure.

    ``counts[seat]`` = the experts the card loads per layer (own tier + mirror copies); ``fits[seat](spare)`` = its VRAM holds that spare
    per layer; ``lend_rows`` = the expert-layers of the measured lend peak; ``order`` = the seats in preference (x16 first). The target
    per layer is ``ceil(lend_rows / L)``; each seat takes what is left of it, at most what its VRAM holds and 128 minus its fullest layer,
    at least ``ring_min`` when that fits.

    formhp-growlane-1107 (``surplus``; the system may use the whole VRAM minus the user's reserve, the 1-GB line is a plan
    target): each seat then keeps EVERY place its VRAM holds above the 1-GB plan corridor (``hi``), not only the room's share. The room's
    share stays the first part (``room_out[seat]`` = what the old rule gave: ``min(hi, max(left, ring_min))``) and is the floor the stage
    grow's victims never take (review A2: the room that is pending finds its places free); the places above it are the stage grow's
    (``ahead_room_victims`` with ``lane_wait``) and the cascade's own swaps'."""
    target = int(math.ceil(max(0, int(lend_rows)) / max(1, int(L))))
    left = target
    out: Dict[int, int] = {}
    parts = []
    for s in order:
        n_max = int(max(counts[s])) if len(counts[s]) else 0
        hi = max(0, int(max_per_layer) - n_max)
        f = fits[s]
        while hi > 0 and not f(hi):  # monotone in the spare: the largest that fits
            hi -= 1
        want = max(left, int(ring_min))
        r = min(hi, want)
        if room_out is not None:
            room_out[int(s)] = int(r)
        out[int(s)] = int(hi if surplus else r)
        left = max(0, left - r)
        parts.append(f"seat{s}={out[int(s)]}(room {r}, vram<= {hi})" if surplus else f"seat{s}={r}(vram<= {hi})")
    note = (f"target {target}/layer = ceil({int(lend_rows)} lend expert-layers / {int(L)} layers); " + " ".join(parts)
            + (f"; {left}/layer of the peak find no V100 place (the CPU tier takes them)" if left else ""))
    return out, note


def per_layer_spares(counts: Sequence[int], spare: int, max_per_layer: int = 128) -> List[int]:
    """The free homes of each layer: ``spare``, cut where the layer's experts + spare pass 128 (``formhp_v100_experts.layer_capacity``)."""
    return [max(0, min(int(spare), int(max_per_layer) - int(n))) for n in counts]


def peer_headroom(bought_slots: int, counts: Sequence[int], max_per_layer: int = 128, env: Optional[Mapping[str, str]] = None) -> int:
    """formhp-z2b-1116 PEER HEADROOM (any partner card): the free homes per layer a peer's expert arena is born with -- the slots
    the main plan BOUGHT for the card (``plan.slots``, cut at the card profile's ``max_per_layer``) less the card's fullest layer. The plan places only what the model needs of them (the
    clip of an over-bought plan, ``fill_external``): V100b 88 bought, 40 placed. The difference is arena rows no expert sits on = the places the 5090's KV-ladder victims and the cascade's
    ascents land on before a CPU row (``add_spare_slots``). A PURE function of the plan: the host and the card's rank compute the same number, no handshake. 0 for a full card
    (bought <= its fullest layer: 3080a/b 138 vs 154, V100a 85 vs 96). ``FLLIPER_FORMHP_V100_SPARE_SLOTS`` set = that number (cut the same way)."""
    e = os.environ if env is None else env
    full = int(max(counts)) if len(counts) else 0
    hi = max(0, int(max_per_layer) - full)
    raw = str(e.get(SPARE_ENV, "") or "").strip()
    if raw:
        return min(hi, max(0, int(raw)))
    return max(0, min(hi, min(int(bought_slots), int(max_per_layer)) - full))


def peer_headroom_layers(bought_slots: int, counts: Sequence[int], max_per_layer: int = 128, env: Optional[Mapping[str, str]] = None) -> List[int]:
    """formhp-z2r4-1116 LAYER-WISE PEER HEADROOM: the free homes of EACH layer = the slots the plan bought (cut at ``max_per_layer``) less THAT layer's own
    experts -- not less the fullest layer's (:func:`peer_headroom` gave v100a headroom 0 on all 48 layers because ONE layer held 96 against 85 bought, while 29 layers hold 79..84). The bought slots are
    uniform per layer and ``bought x layers`` is within the card's expert space (``floor(space / slot)``), so the sum of the homes fits the bytes the plan paid. A PURE function of the plan (host and
    rank, no handshake). ``FLLIPER_FORMHP_V100_SPARE_SLOTS`` set = that many on every layer, cut where the layer's experts + spare pass ``max_per_layer``."""
    e = os.environ if env is None else env
    top = int(max_per_layer)
    raw = str(e.get(SPARE_ENV, "") or "").strip()
    if raw:
        return [max(0, min(top - int(n), int(raw))) for n in counts]
    cap = min(int(bought_slots), top)
    return [max(0, cap - int(n)) for n in counts]


def arena_in_one_piece() -> bool:
    """Do the V100s of this start hold their experts in one allocation the other cards reach (``formhp_card_paths.born_library``: EXL3 and GGUF, whose rows are the same bytes on every card)? There every row has its memory
    from the start: a free one costs what a taken one does, so the arena has those the plan bought, each in its layer. The other forms give a row its memory when an expert lands in it. Host and rank ask the boot's expert
    format, so they say the same."""
    try:
        from flliper.srt import formhp_expert_format as ef
        from flliper.srt.layers.moe.formhp_formstore import one_form

        return one_form(getattr(ef.current(), "name", ""))
    except Exception:  # noqa: BLE001 -- no format yet (a tool, a test): as every form before these two
        return False


def rows_by_need_on() -> bool:
    """formhp-central-1118 ll ``FLLIPER_FORMHP_V100_ROWS_BY_NEED`` (default ON):
    the V100 arena is born with VA rows up to ``rows_max()`` per layer (a free row costs no VRAM: claim_slot backs a slot when its expert lands), and the host's
    distributor moves FREE homes between the layers of a V100 tier at run time -- a layer the cards cannot hold gets rows, a layer with free top rows gives them; the tier's
    total homes (the bytes the main distributor booked) stay. Host and rank read the same switch (one container env). Never where the arena is in one piece: its layers have the rows they have."""
    return os.environ.get("FLLIPER_FORMHP_V100_ROWS_BY_NEED", "1").strip().lower() not in ("0", "false", "off", "no", "") and not arena_in_one_piece()


def rows_max() -> int:
    """formhp-central-1118 ll: the VA rows per layer of a V100 arena (the kernel cut, max_per_layer=128)."""
    try:
        return max(1, int(os.environ.get("FLLIPER_FORMHP_V100_ROWS_MAX", "128")))
    except ValueError:
        return 128


def homes_by_need_on() -> bool:
    """formhp-v100homes-1118 ``FLLIPER_FORMHP_V100_HOMES_BY_NEED`` (default ON): the partner seats' free homes go to the layers that NEED them (see :func:`homes_by_need`)."""
    return os.environ.get("FLLIPER_FORMHP_V100_HOMES_BY_NEED", "1").strip().lower() not in ("0", "false", "off", "no", "")


def homes_by_need(vecs: Mapping[int, Sequence[int]], counts: Mapping[int, Sequence[int]], caps: Mapping[int, int], need: Sequence[int],
                  order: Sequence[int]) -> Dict[int, List[int]]:
    """formhp-v100homes-1118 (P2B44 467597b78b single long decode: CPU experts in EVERY round, all in layers 0..8, the
    Soll 217 CPU experts: those layers hold more experts than all cards have rows, while the V100 x4 had ~2100 free rows in the other layers). The plan bought the same slots
    for every layer, so a seat's free homes were ``bought - own experts`` per layer -- uniform where the need is not. PURE (host and rank call it on the same plan), MINIMAL:
    a layer whose homes over all seats cover ``need[l]`` (the layer's experts no card row holds at the boot: its CPU experts plus one buffer row per card) keeps them; for an
    open layer ONE home at a time moves inside a seat from the layer with the largest surplus (homes over its need) -- every seat keeps its TOTAL homes (the arena bytes the
    plan paid) and the kernel cut (experts + homes <= cap per layer). ``order`` = the seats, the most homes first. -> {seat: homes per layer}."""
    L = len(need)
    out: Dict[int, List[int]] = {int(s): [int(x) for x in vecs[s]] for s in order}
    tot = [sum(out[s][l] for s in out) for l in range(L)]
    nd = [max(0, int(x)) for x in need]
    room = {int(s): [max(0, int(caps.get(s, 128)) - int(n)) for n in counts[s]] for s in order}
    guard = sum(sum(v) for v in out.values()) + 1
    while guard > 0:
        guard -= 1
        short = [l for l in range(L) if tot[l] < nd[l]]
        if not short:
            break
        moved = False
        for t in sorted(short, key=lambda l: (tot[l] - nd[l], l)):            # the biggest open need first
            for s in order:
                s = int(s)
                if out[s][t] >= room[s][t]:
                    continue
                donors = [l for l in range(L) if l != t and out[s][l] > 0 and tot[l] > nd[l]]
                if not donors:
                    continue
                d = max(donors, key=lambda l: (tot[l] - nd[l], -l))            # the largest surplus gives
                out[s][d] -= 1
                out[s][t] += 1
                tot[d] -= 1
                tot[t] += 1
                moved = True
                break
            if moved:
                break
        if not moved:
            break   # no seat has a home left to give or room in the open layer: the rest stays open (named in the reserve note)
    return out


def headroom_fingerprint(seat: int, headroom: int, per_layer: Sequence[int], who: str) -> str:
    """formhp-z2b-1116: ONE comparable line per side (``who`` = host / rank): seat, headroom, free homes and a crc of the per-layer homes. The host's line and the card's rank line must
    carry the same ``crc`` -- a divergence (different env or plan on the two sides) is read here, not first as a NACK at the first lend."""
    import zlib

    pl = [int(x) for x in per_layer]
    crc = zlib.crc32(np.asarray(pl, np.int32).tobytes()) & 0xFFFFFFFF
    return f"FORMHP-V100-ROOM peer headroom CHECK {who} seat={int(seat)} headroom={int(headroom)}/layer homes={sum(pl)} layers={len(pl)} crc={crc:08x} (host and rank must print the same crc)"


def peer_headroom_reserve(seats: Sequence[int], counts_by_seat: Mapping[int, Sequence[int]], bought_by_seat: Mapping[int, int],
                          cap_by_seat: Optional[Mapping[int, int]] = None, why_zero: Optional[Mapping[int, str]] = None, *,
                          env: Optional[Mapping[str, str]] = None, need: Optional[Sequence[int]] = None) -> Tuple[Dict[int, int], Dict[int, List[int]], str]:
    """formhp-z2b-1116: ``({seat: headroom per layer}, {tier: free homes per layer}, note)`` of the partner seats -- the shape of :func:`boot_reserve`, from :func:`peer_headroom`. ``why_zero[seat]``
    = a seat whose arena cannot be born with free rows (a Marlin card: one exportable VMM allocation per layer, built full) -> headroom 0 with that NAMED reason. The note names every seat
    with its numbers (bought, fullest layer, headroom, reason) -- never a silent 0."""
    from flliper.srt.formhp_placement import peer_tier

    spare: Dict[int, int] = {}
    vecs: Dict[int, List[int]] = {}
    parts = []
    for s in seats:
        s = int(s)
        cnt = counts_by_seat[s]
        full = int(max(cnt)) if len(cnt) else 0
        vec = peer_headroom_layers(int(bought_by_seat[s]), cnt, int((cap_by_seat or {}).get(s, 128)), env)
        n = max(vec) if vec else 0
        z = (why_zero or {}).get(s)
        if n == 0:
            parts.append(f"seat{s}: headroom=0 reason=card full: bought {int(bought_by_seat[s])} <= fewest experts of any layer {min(int(x) for x in cnt) if len(cnt) else 0}")
        elif z:
            parts.append(f"seat{s}: headroom=0 reason={z} (bought {int(bought_by_seat[s])}, fullest layer {full}, would be {n})")
            n = 0
            vec = [0] * len(vec)
        else:
            parts.append(f"seat{s}: headroom={min(vec)}..{n}/layer, {sum(vec)} homes (bought {int(bought_by_seat[s])} - each layer's own experts {min(int(x) for x in cnt)}..{full}; layer-wise, formhp-z2r4-1116)")
        spare[s] = n
        vecs[int(peer_tier(s))] = vec
    e_ = os.environ if env is None else env
    if need is not None and homes_by_need_on() and not str(e_.get(SPARE_ENV, "") or "").strip():
        # formhp-v100homes-1118: the same total homes per seat, per layer where the layers need them
        by_seat = {int(s): vecs[int(peer_tier(int(s)))] for s in seats}
        order = sorted((int(s) for s in seats if sum(by_seat[int(s)]) > 0), key=lambda x: (-sum(by_seat[x]), x))
        if order:
            moved = homes_by_need(by_seat, {int(s): counts_by_seat[int(s)] for s in seats}, {int(s): int((cap_by_seat or {}).get(int(s), 128)) for s in seats}, need, order)
            for s in order:
                vecs[int(peer_tier(s))] = moved[s]
                spare[s] = max(moved[s]) if moved[s] else 0
            open_ = [max(0, int(need[l]) - sum(moved[s][l] for s in order)) for l in range(len(need))]
            parts.append(f"homes by need: {sum(int(x) for x in need)} needed in {sum(1 for x in need if int(x) > 0)} layers, {sum(open_)} left open in "
                         f"{sum(1 for x in open_ if x > 0)} layers (formhp-v100homes-1118)")
    per = vecs
    RESERVE.update(src="peer-headroom", per_layer=int(sum(spare.values())), start_mib=0.0, room_by_tier={}, margin_mib={},
                   free_min=int(sum(min(v) if v else 0 for v in per.values())), room_per_layer=0, surplus_per_layer=int(sum(spare.values())))
    note = ("peer headroom (the plan's bought slots less the fullest layer; free arena rows, backed when an expert lands; room_by_tier stays empty = NO room share is held back, "
            "a stage grow may take every headroom row: the whole VRAM is usable): " + "; ".join(parts))
    return spare, per, note


def boot_reserve(tier_of: np.ndarray, cards: Sequence[Any], swap_seats: Sequence[int], *, model_dir: str, budgets_mib: Sequence[int],
                 layer_bytes: int, mirror_experts: Optional[Mapping[int, Sequence[int]]] = None,
                 env: Optional[Mapping[str, str]] = None,
                 plan_start: Optional[Tuple[float, str]] = None,
                 user_reserve_mib: Sequence[int] = ()) -> Tuple[Dict[int, int], Dict[int, List[int]], str]:
    """The boot's reserve -> ``({seat: spare_per_layer}, {tier: free homes per layer}, source note)`` for the swapping V100 seats.

    Source: the peak of the measured lends (``formhp_tier_cost.plan_lend_peak_mib``) / ``layer_bytes`` (the host's expert-layer bytes,
    ``formhp_plan.expert_layer_bytes``: what one lend victim frees) = expert-layers, then :func:`reserve_plan` (faster link first, VRAM
    and 128 per layer). ``FLLIPER_FORMHP_V100_SPARE_SLOTS`` set = that spare for every swapping seat (still cut at 128 per layer).

    formhp-room-plan-start-1106 (F6; boot 1106_214156: "no lend history on this key -> 0 expert-layers; target 0/layer", 2 places per layer
    per seat while every chunk asked 900-970 MiB): no measured lend and no assumed one -> ``plan_start`` = (MiB, note), the plan's priced
    chunk-room lend (``formhp_construct.room_plan_start_mib``: CHUNK-FIT's price of the boot's chunk less the decode cache the plan booked),
    switch ``FLLIPER_FORMHP_ROOM_EXT_PLAN_START`` (default ON). ``tier_of`` is the boot map AFTER ``fill_external`` (and the kv-top
    booking), so the places are what is free there; :func:`reserve_plan` never gives more than a card's VRAM and 128 per layer hold."""
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as _topo
    from flliper.srt.formhp_placement import peer_tier

    e = os.environ if env is None else env
    tier_of = np.asarray(tier_of)
    L = int(tier_of.shape[0])
    seats = [int(s) for s in swap_seats]
    if not seats:
        return {}, {}, "no swapping V100 seat"
    ext = [s for s, c in enumerate(cards) if getattr(c, "kernel", "") == _topo.KERNEL_SM70_NVFP4_FP16]
    seat0 = min(ext) if ext else min(seats)
    holders: Dict[int, int] = {}
    try:  # S5d mirror holders load the mirrored experts too (their local capacity counts them)
        for h, _ms in _topo.prefill_mirrors([cards[s] for s in ext]).items():
            holders[seat0 + int(h)] = 1
    except Exception:  # noqa: BLE001 -- no mirror information: own experts only
        holders = {}
    counts: Dict[int, List[int]] = {}
    fits: Dict[int, Callable[[int], bool]] = {}
    plans: Dict[int, Tuple[Dict[int, List[int]], int]] = {}  # seat -> (assignment, MiB the plan may use) for the margin line
    for s in seats:
        t = int(peer_tier(s))
        own = [np.flatnonzero(tier_of[l] == t).tolist() for l in range(L)]
        extra = [list((mirror_experts or {}).get(l, ())) if s in holders else [] for l in range(L)]
        asg = {l: sorted(set(own[l]) | set(int(x) for x in extra[l])) for l in range(L)}
        counts[s] = [len(asg[l]) for l in range(L)]
        # review 1107 (hard): the user's reserve of this card (plan index seat + 1) is a floor -- the spare fits the VRAM
        # above it only (0 when unset: as before)
        res = int(user_reserve_mib[s + 1]) if s + 1 < len(user_reserve_mib) else 0
        plans[s] = (asg, max(0, int(getattr(cards[s], "vram_mib", 0) or 0) - max(0, res)))
        try:
            # review D4: only a seat WITHOUT prefill rows says so (no static prefill-piece buffers there); the default stays the old two-argument call
            fits[s] = vram_fit(asg, max(0, int(getattr(cards[s], "vram_mib", 0) or 0) - max(0, res)),
                               **({} if getattr(cards[s], "prefill", True) else {"prefill_graph": False}))
        except Exception as exc:  # noqa: BLE001 -- no VRAM arithmetic: the ring minimum only
            logger.warning("%s seat %d: VRAM plan unavailable (%s: %s) -- the ring minimum only", MARK, s, type(exc).__name__, exc)
            fits[s] = (lambda r: r <= RING_MIN)
    order = sorted(seats, key=lambda s: (-float(getattr(cards[s], "link_gbs", 0.0) or 0.0), s))
    raw = str(e.get(SPARE_ENV, "") or "").strip()
    if raw:
        n = max(0, int(raw))
        spare = {s: n for s in seats}
        room_share = dict(spare)
        note = f"{SPARE_ENV}={n} (explicit, every swapping V100)"
        src, start = "explicit", 0.0
    else:
        peak_mib, n_s, how = tc.plan_lend_peak_mib(model_dir, budgets_mib, e)
        src, start = ("history" if n_s > 0 else ("env" if peak_mib > 0 else "none")), 0.0
        if peak_mib <= 0 and plan_start is not None and float(plan_start[0]) > 0 and plan_start_on(e):
            # F6: no lend measured on this key -- the plan's priced chunk-room lend is the start size (the places stay capped below)
            peak_mib, how, src, start = float(plan_start[0]), f"{how}; start = {plan_start[1]} ({PLAN_START_ENV})", "plan", float(plan_start[0])
        rows = int(math.ceil(float(peak_mib) * (1 << 20) / max(1, int(layer_bytes)))) if peak_mib > 0 else 0
        room_share: Dict[int, int] = {}
        spare, rnote = reserve_plan(counts, fits, rows, L, order, surplus=surplus_on(e), room_out=room_share)
        note = f"lend {how} -> {rows} expert-layers of {int(layer_bytes)} B; {rnote}"
    per = {int(peer_tier(s)): per_layer_spares(counts[s], spare[s]) for s in seats}
    margins: Dict[int, int] = {}
    try:  # what is left of each card after the surplus: its VRAM (less the user's reserve) minus the plan with that spare
        X = _experts_mod()
        for s in seats:
            asg, mib = plans[s]
            if mib > 0:
                margins[int(s)] = int(mib - int(X.vram_plan(asg, spare=int(spare[s]),
                                                            **({} if getattr(cards[s], "prefill", True) else {"prefill_graph": False}))["total"]) // (1 << 20))
    except Exception:  # noqa: BLE001 -- an instrument
        margins = {}
    RESERVE.update(room_by_tier={int(peer_tier(s)): int(room_share.get(s, spare[s])) for s in seats}, margin_mib=dict(margins))
    RESERVE.update(src=src, per_layer=int(sum(int(v) for v in spare.values())), start_mib=float(start),
                   free_min=int(sum(min(v) if v else 0 for v in per.values())),
                   room_per_layer=int(sum(int(v) for v in room_share.values())),
                   surplus_per_layer=int(sum(int(spare[s]) - int(room_share.get(s, spare[s])) for s in seats)))
    if raw:
        note += f"; {SPARE_ENV} is set: spare = room share, so the STAGE cap is 0 (no surplus above it)"
    note += (f"; room share {RESERVE['room_per_layer']}/layer + stage surplus {RESERVE['surplus_per_layer']}/layer "
             f"(spare_per_layer per seat {{{', '.join(f'{s}: {int(spare[s])}' for s in sorted(seats))}}}; {SURPLUS_ENV}=0 = the room share only)")
    if margins:
        note += ("; V100 margin after the surplus {" + ", ".join(f"{s}: {m} MiB" for s, m in sorted(margins.items())) + "} of the card's "
                 f"vram_mib less the user's reserve (formhp-v100vramconst2-1110: the plan now carries EVERY fixed item itself -- the CUDA context + BAR1 window + lane "
                 "staging (resident), both CUDA graph pools and the post-init seed -- so this margin is the card's real predicted free memory and the "
                 f"{int(PLAN_FREE_MIB)} MiB planning corridor is met by it; vram_mib is operator-supplied "
                 "(FLLIPER_FORMHP_PEER_CARDS vram=) and must be the card's NVML total, e.g. 16144 -- it is NOT read from the card, and a hand-made deduction "
                 "in it is counted twice)")
    return spare, per, note


# -------------------------------------------------------------------------------------------------------------------- (ii) / (iii)
Move = Tuple[int, int, int, int, int, int]


class VictimSet(dict):
    """``{layer: [victim experts]}`` that carries ``caps`` -- ``{(layer, tier): places a lane victim may take}`` (formhp-growlane-1107, review M2) --
    with it, so the set and its caps travel together (no module state). ``caps`` None = no per-(layer, tier) bound (a room target's own set)."""

    caps: Optional[Dict[Tuple[int, int], int]] = None


def room_moves(tier_of: np.ndarray, slot_of: np.ndarray, victims: Mapping[int, Sequence[int]], heat: Optional[np.ndarray],
               tiers: Sequence[int], spares: Callable[[int, int], List[int]], caps: Dict[int, int],
               held: Callable[[int, int], bool] = lambda l, t: False, pinned: Callable[[int], Any] = lambda l: (),
               caps_by_layer_tier: Optional[Mapping[Tuple[int, int], int]] = None) -> List[Move]:
    """Host -> V100 moves of the room victims: ``(layer, expert, TIER_HOST, slot, tier, free home)``. Pure over its inputs.

    The victims still on the host (not pinned), the hottest first across layers -- the colder ones are the CPU tier's if the free homes
    run out; each to the first tier of ``tiers`` (the faster link first) with a free home in its layer and a mailbox slot left
    (``caps[tier]``, decremented). A (layer, tier) under a NACK hold takes none.
    ``caps_by_layer_tier`` (formhp-cascade-api-1107, a PARAMETER instead of module state such as a lane-capacity table): when given, each (layer, tier) takes at
    most that many moves and a (layer, tier) ABSENT from it takes none (formhp-growlane-1107: the caps are the places above the room's share and the ring's
    spares -- a cell the victim set does not name has none), decremented as it is used. None = the behaviour as before (no per-cell limit)."""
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
    out: List[Move] = []
    for _h, l, e in cand:
        for t in tiers:
            if caps.get(int(t), 0) <= 0 or held(l, int(t)):
                continue
            k = (l, int(t))
            if caps_by_layer_tier is not None and k in caps_by_layer_tier and caps_by_layer_tier[k] <= 0:
                continue
            if k not in free:
                free[k] = list(spares(l, int(t)))
                if caps_by_layer_tier is not None:  # a stage / room grow waits for the lane: only the places above the room's share and the ring's spares
                    free[k] = free[k][:max(0, int(caps_by_layer_tier.get(k, 0)))]
            if not free[k]:
                continue
            out.append((l, e, TIER_HOST, int(slot_of[l][e]), int(t), int(free[k].pop(0))))
            caps[int(t)] -= 1
            if caps_by_layer_tier is not None and k in caps_by_layer_tier:
                caps_by_layer_tier[k] -= 1
            break
    return out


def peer_room_victims(tier_of: np.ndarray, slot_of: np.ndarray, src_tier: int, kept_by_layer: Mapping[int, int]) -> Dict[int, List[int]]:
    """formhp-vramboss-s4-1109 S4d: ``{layer: [experts]}`` living on the 3080 tier ``src_tier`` in a slot at/above the rows the layer keeps
    (``kept_by_layer[l]``) -- the tail a peer room empties. A ROWS LEND is acked only when no live expert of the tier sits at/above the rows kept
    (``formhp_peer_rows.apply``), so every one of these must leave. Pure."""
    out: Dict[int, List[int]] = {}
    for l, kept in kept_by_layer.items():
        l = int(l)
        es = [int(e) for e in np.nonzero((np.asarray(tier_of[l]) == int(src_tier)) & (np.asarray(slot_of[l]) >= int(kept)))[0]]
        if es:
            out[l] = es
    return out


def peer_room_moves(tier_of: np.ndarray, slot_of: np.ndarray, src_tier: int, kept_by_layer: Mapping[int, int], heat: Optional[np.ndarray],
                    tiers: Sequence[int], spares: Callable[[int, int], List[int]], caps: Dict[int, int],
                    held: Callable[[int, int], bool] = lambda l, t: False, pinned: Callable[[int], Any] = lambda l: ()) -> List[Move]:
    """formhp-vramboss-s4-1109 S4d: 3080 -> elsewhere moves that empty the tail a peer room lends: ``(layer, expert, src_tier, slot, dst_tier, free home)``,
    the hottest first (the colder ones are the CPU tier's when the free homes run out). Each victim goes to the first tier of ``tiers`` (the Hauptverteiler's
    order -- ``target_order(.., src_card=..)``: the V100s by measured price, TIER_CPU LAST) with a free home in its layer and a mailbox slot left
    (``caps[tier]``, decremented); a (layer, tier) under a NACK hold takes none. A victim no tier can take stays out of the list (the caller compares
    with :func:`peer_room_victims`: a short list = the room cannot be emptied, nothing is lent). No move INSIDE the 3080 (compaction): the cascade has no
    3080 -> 3080 data path (``_build_items``), so the tail is emptied by moving every expert in it away. Pure.
    ``pinned(l)`` (formhp-vramboss-s4d-1109 D1): the layer's pinned experts never move -- a pinned expert in the tail makes the list short (the room cannot be
    emptied: the caller compares with :func:`peer_room_victims`)."""
    vic = peer_room_victims(tier_of, slot_of, src_tier, kept_by_layer)
    cand = []
    for l, es in vic.items():
        pin = set(int(x) for x in (pinned(int(l)) or ()))
        for e in es:
            if int(e) in pin:
                continue
            h = float(heat[l][e]) if heat is not None else 0.0
            cand.append((-h, l, e))
    cand.sort()
    free: Dict[Tuple[int, int], List[int]] = {}
    out: List[Move] = []
    for _h, l, e in cand:
        capped = False          # a partner (GPU) card has a free home in this layer but its per-job share is used up
        for t in tiers:
            t = int(t)
            k = (l, t)
            if k not in free:
                free[k] = list(spares(l, t))
            if not free[k]:
                continue
            if held(l, t):   # A2 (review s4d): a partner under a NACK hold with a FREE home is no reason for the CPU either -- the victim waits for the hold's end (the next job)
                capped = capped or t != TIER_CPU
                continue
            if caps.get(t, 0) <= 0:
                capped = capped or t != TIER_CPU
                continue
            if t == TIER_CPU and capped:
                # F4 (the cap is a limit of THIS JOB, not of the card's room):
                # the victim waits for the next job, it does not go to the CPU while a partner place is free
                break
            out.append((l, e, int(src_tier), int(slot_of[l][e]), t, int(free[k].pop(0))))
            caps[t] -= 1
            break
    return out


def tier_swap_pairs(tier_of: np.ndarray, slot_of: np.ndarray, victims: Mapping[int, Sequence[int]], heat: Optional[np.ndarray], tiers: Sequence[int],
                    spares: Callable[[int, int], List[int]], held: Callable[[int, int], bool] = lambda l, t: False,
                    pinned: Callable[[int], Any] = lambda l: (), margin: float = 1.0) -> List[Tuple[int, int, int, int]]:
    """formhp-vramboss-s4d-1109 F3 (b), the PLAN of the exchange when the best tier is full -- pure, ``(layer, hot victim, cold expert, tier)``: a HOT room victim (on the host)
    takes the place of the COLDEST unpinned expert of the best tier ``tiers[0]`` (the fastest link, e.g. the x16 V100) in a layer where that tier has no free home and
    the victim is hotter than that expert (x ``margin``); the cold expert then goes where the victim would have gone -- the next tier's free home (x4: never refused). The
    best tier's free homes are used first (``spares``), the hottest victims first. NOT wired into a job: the exchange host slot <-> V100 slot is a PAIR
    (the pair rule's ladder), and there is no V100 -> V100 data path for the cold expert to move on its own (``_build_items``: only host / CPU <-> a card and the 3080 -> V100 relay)."""
    t0 = int(tiers[0]) if tiers else -1
    out: List[Tuple[int, int, int, int]] = []
    if t0 < 0:
        return out
    for l, vs in victims.items():
        l = int(l)
        if held(l, t0):
            continue
        pin = set(int(x) for x in (pinned(l) or ()))
        hot = sorted((int(e) for e in vs if int(tier_of[l][int(e)]) == TIER_HOST and int(e) not in pin),
                     key=lambda e: -(float(heat[l][e]) if heat is not None else 0.0))
        free = len(spares(l, t0))
        over = hot[free:]                                   # the victims the best tier has no free home for
        cold = sorted((int(e) for e in np.nonzero(np.asarray(tier_of[l]) == t0)[0].tolist() if int(e) not in pin),
                      key=lambda e: (float(heat[l][e]) if heat is not None else 0.0))
        for e_hot, e_cold in zip(over, cold):
            h_hot = float(heat[l][e_hot]) if heat is not None else 0.0
            h_cold = float(heat[l][e_cold]) if heat is not None else 0.0
            if h_hot > h_cold * float(margin):
                out.append((l, int(e_hot), int(e_cold), t0))
    return out


def peer_tail_plan(tier_of: np.ndarray, slot_of: np.ndarray, heat: Optional[np.ndarray], src_tier: int, slots_per_layer: Sequence[int], slot_bytes: int,
                   need_bytes: int, min_range_bytes: int, pinned: Callable[[int], Any] = lambda l: (),
                   yield_fn: Optional[Callable[[int, int], int]] = None) -> Tuple[Dict[int, int], float, int]:
    """formhp-vramboss-s4d-1109 D2: which tail of the 3080 tier ``src_tier`` a peer room takes -- ``(kept_by_layer, moved_heat, moves)``. Pure.

    No move inside the 3080 (the cascade has no 3080 -> 3080 data path), so the tail is not compacted: it is CHOSEN where the fewest hot experts sit. The cost of a
    slot = the heat of the expert in it (a free slot = 0, a pinned expert = infinity). Per layer the tail grows from the top slot down, contiguous; the FIRST
    extension of a layer is at least ``ceil(min_range_bytes / slot_bytes)`` slots (the peer's largest single allocation must fit into ONE range), then one slot
    at a time. Greedy by the smallest heat per byte of the next extension, until the sum of the tails >= ``need_bytes``. ``kept[l]`` = ``slots_per_layer[l] -``
    the layer's tail slots (the rows the layer KEEPS for experts, as ``set_peer_row_bound`` / the ROWS record take them). Impossible (pinned experts, too
    few slots) -> ``({}, inf, 0)``. ``moves`` = the experts in the chosen tails (every one must leave: ``peer_room_moves``)."""
    import heapq

    sb = max(1, int(slot_bytes))
    need = max(0, int(need_bytes))
    first = max(1, -(-max(0, int(min_range_bytes)) // sb))
    if need <= 0:
        return {}, 0.0, 0
    if yield_fn is not None:
        return _peer_tail_plan_yield(tier_of, slot_of, heat, src_tier, slots_per_layer, sb, need, pinned, yield_fn)
    L = len(slots_per_layer)
    tier_of = np.asarray(tier_of)
    slot_of = np.asarray(slot_of)
    cost: Dict[int, np.ndarray] = {}
    occupied: Dict[int, np.ndarray] = {}
    for l in range(L):
        cap = int(slots_per_layer[l])
        if cap <= 0:
            continue
        c = np.zeros(cap, np.float64)
        occ = np.zeros(cap, bool)
        es = np.nonzero(tier_of[l] == int(src_tier))[0]
        sl = slot_of[l][es].astype(np.int64)
        ok = (sl >= 0) & (sl < cap)                       # one numpy pass per layer (the scheduler thread decides at the pass-start event)
        es, sl = es[ok], sl[ok]
        occ[sl] = True
        c[sl] = heat[l][es].astype(np.float64) if heat is not None else 1.0
        pin = np.asarray(sorted(int(x) for x in (pinned(l) or ())), np.int64)
        if pin.size and es.size:
            c[sl[np.isin(es, pin)]] = float("inf")
        cost[l], occupied[l] = c, occ
    n_tail: Dict[int, int] = {}

    def block(l: int) -> Tuple[int, float]:
        """the next extension of layer l: (slots, heat); heat inf = not possible"""
        cap = int(slots_per_layer[l])
        have = n_tail.get(l, 0)
        k = first if have == 0 else 1
        if have + k > cap:
            return k, float("inf")
        c = cost[l]
        return k, float(c[cap - have - k: cap - have].sum())

    heap: List[Tuple[float, int]] = []
    for l in cost:
        k, h = block(l)
        if h != float("inf"):
            heapq.heappush(heap, (h / (k * sb), l))
    got = 0
    heat_sum = 0.0
    while got < need and heap:
        _p, l = heapq.heappop(heap)
        k, h = block(l)
        if h == float("inf"):
            continue
        n_tail[l] = n_tail.get(l, 0) + k
        got += k * sb
        heat_sum += h
        k2, h2 = block(l)
        if h2 != float("inf"):
            heapq.heappush(heap, (h2 / (k2 * sb), l))
    if got < need:
        return {}, float("inf"), 0
    kept = {l: int(slots_per_layer[l]) - n for l, n in sorted(n_tail.items())}
    moves = int(sum(int(occupied[l][int(slots_per_layer[l]) - n:].sum()) for l, n in n_tail.items()))
    return kept, float(heat_sum), moves


def _peer_tail_plan_yield(tier_of: np.ndarray, slot_of: np.ndarray, heat: Optional[np.ndarray], src_tier: int, slots_per_layer: Sequence[int], sb: int,
                          need: int, pinned: Callable[[int], Any], yield_fn: Callable[[int, int], int]) -> Tuple[Dict[int, int], float, int]:
    """v100lend-host-1110 H3 (contract v2 §6): the tail plan of a RELEASE card (a V100: the tail's physical chunks leave the card). What a tail is worth is its YIELD, not
    slots x a price: ``yield_fn(layer, t)`` = the bytes a tail of ``t`` slots at the top of the layer gives back (whole granules, rounded inward: a tail shorter than a
    granule gives 0). Greedy by the smallest heat per YIELD byte of the next extension, until the summed yield >= ``need``. An extension is the SMALLEST ``k`` that
    raises the layer's yield (the first one is the smallest tail with yield > 0: no minimum range, free bytes are re-allocable anywhere); the slots inside a granule that
    add nothing are carried by the extension that reaches the next one. Few big tails instead of many small ones (a tail of 1 slot that yields 0 is never chosen alone).
    Returns as :func:`peer_tail_plan`: ``(kept_by_layer, moved_heat, moves)``; impossible -> ``({}, inf, 0)``. Pure."""
    import heapq

    L = len(slots_per_layer)
    tier_of = np.asarray(tier_of)
    slot_of = np.asarray(slot_of)
    cost: Dict[int, np.ndarray] = {}
    occupied: Dict[int, np.ndarray] = {}
    for l in range(L):
        cap = int(slots_per_layer[l])
        if cap <= 0:
            continue
        c = np.zeros(cap, np.float64)
        occ = np.zeros(cap, bool)
        es = np.nonzero(tier_of[l] == int(src_tier))[0]
        sl = slot_of[l][es].astype(np.int64)
        ok = (sl >= 0) & (sl < cap)
        es, sl = es[ok], sl[ok]
        occ[sl] = True
        c[sl] = heat[l][es].astype(np.float64) if heat is not None else 1.0
        pin = np.asarray(sorted(int(x) for x in (pinned(l) or ())), np.int64)
        if pin.size and es.size:
            c[sl[np.isin(es, pin)]] = float("inf")
        cost[l], occupied[l] = c, occ
    n_tail: Dict[int, int] = {}

    def block(l: int) -> Tuple[int, int, float]:
        """the next extension of layer l: (slots k, added yield bytes, heat); heat inf = not possible"""
        cap = int(slots_per_layer[l])
        have = n_tail.get(l, 0)
        y0 = int(yield_fn(l, have)) if have else 0
        for k in range(1, cap - have + 1):
            dy = int(yield_fn(l, have + k)) - y0
            if dy > 0:
                h = float(cost[l][cap - have - k: cap - have].sum())
                return k, dy, h
        return 0, 0, float("inf")

    heap: List[Tuple[float, int]] = []
    for l in cost:
        k, dy, h = block(l)
        if h != float("inf"):
            heapq.heappush(heap, (h / float(dy), l))
    got, heat_sum = 0, 0.0
    while got < need and heap:
        _p, l = heapq.heappop(heap)
        k, dy, h = block(l)
        if h == float("inf"):
            continue
        n_tail[l] = n_tail.get(l, 0) + k
        got += dy
        heat_sum += h
        k2, dy2, h2 = block(l)
        if h2 != float("inf"):
            heapq.heappush(heap, (h2 / float(dy2), l))
    if got < need:
        return {}, float("inf"), 0
    kept = {l: int(slots_per_layer[l]) - n for l, n in sorted(n_tail.items())}
    moves = int(sum(int(occupied[l][int(slots_per_layer[l]) - n:].sum()) for l, n in n_tail.items()))
    return kept, float(heat_sum), moves


def peer_back_moves(tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: Optional[np.ndarray], heat: Optional[np.ndarray], tier: int,
                    freed_homes_by_layer: Mapping[int, Sequence[int]], cap: int, only: Optional[Any] = None) -> List[Move]:
    """formhp-vramboss-s4d-1109 D3 ("peer-back"): the way home of a peer room's CPU victims -- CPU -> the 3080 ``tier`` (a one-way DOWN item, a flip job with more
    DOWN than UP is allowed). ``(layer, expert, TIER_CPU, cpu row, tier, home)``: only experts that live on the CPU tier now (the V100 victims STAY where
    they are: they compute on a GPU, there is no V100 -> 3080 path and none is built), only into the freed tail homes (``freed_homes_by_layer[l]``, the homes
    at/above the kept rows that the RETURN released), the hottest first across layers, at most ``cap`` moves. ``only`` = the set of (layer, expert) the
    room's victims were (None: every CPU expert is a candidate). Pure."""
    homes = {int(l): list(h) for l, h in freed_homes_by_layer.items() if h}
    cand = []
    for l in homes:
        for e in np.nonzero(np.asarray(tier_of[l]) == TIER_CPU)[0].tolist():
            if only is not None and (int(l), int(e)) not in only:
                continue
            h = float(heat[l][e]) if heat is not None else 0.0
            cand.append((-h, int(l), int(e)))
    cand.sort()
    out: List[Move] = []
    for _h, l, e in cand:
        if len(out) >= int(cap):
            break
        if not homes.get(l):
            continue
        row = int(np.asarray(cpu_row)[l][e]) if cpu_row is not None else -1
        out.append((l, e, TIER_CPU, row, int(tier), int(homes[l].pop(0))))
    return out


def return_moves(tier_of: np.ndarray, slot_of: np.ndarray, lent: Mapping[Tuple[int, int], int], heat: Optional[np.ndarray],
                 host_spares: Callable[[int], List[int]], caps: Dict[int, int],
                 held: Callable[[int, int], bool] = lambda l, t: False,
                 caps_by_layer_tier: Optional[Dict[Tuple[int, int], int]] = None) -> List[Move]:
    """V100 -> host moves of the lent experts still on the V100 tier they went to: ``(layer, expert, tier, slot, TIER_HOST, free host
    slot)``, the hottest first, while the layer has a free host slot and the tier's seat a mailbox slot left. Pure."""
    cand = []
    for (l, e), t in lent.items():
        if int(tier_of[int(l)][int(e)]) == int(t) and not held(int(l), int(t)):
            h = float(heat[int(l)][int(e)]) if heat is not None else 0.0
            cand.append((-h, int(l), int(e), int(t)))
    cand.sort()
    free: Dict[int, List[int]] = {}
    out: List[Move] = []
    for _h, l, e, t in cand:
        if caps.get(t, 0) <= 0:
            continue
        if caps_by_layer_tier is not None and (l, t) in caps_by_layer_tier and caps_by_layer_tier[(l, t)] <= 0:
            continue   # formhp-cascade-api-1107: the same per-(layer, tier) limit as room_moves
        if l not in free:
            free[l] = list(host_spares(l))
        if not free[l]:
            continue
        out.append((l, e, t, int(slot_of[l][e]), TIER_HOST, int(free[l].pop(0))))
        caps[t] -= 1
        if caps_by_layer_tier is not None and (l, t) in caps_by_layer_tier:
            caps_by_layer_tier[(l, t)] -= 1
    return out


def cells_of(moves: Sequence[Move]) -> np.ndarray:
    """The COMMIT cells of one-way moves into GPU homes: (layer, expert, tier, slot, NO_ROW).

    Called once per LAUNCHED room job by ``CascadeSwapDriver._launch_moves``; ``STATS['out_launched']`` is counted there (formhp-cascade-api-1107; the
    stopgap count that stood here is removed -- it double-counted)."""
    return np.asarray([(l, e, dt, da, NO_ROW) for l, e, _st, _sa, dt, da in moves], np.int32).reshape(-1, 5)


# -------------------------------------------------------------------------------------------------------------------- instruments
def note_out(n: int, t0: Optional[float] = None) -> None:
    """A room 'out' job committed with ``n`` moves. ``t0`` = the job's own plan / launch time (``_Job.t_plan``, monotonic): launch -> commit is an end-to-end
    lane sample (PREPARE, LAND, COMMIT, the wait for the boundary), independent of any grow's wait. Carried by the job itself -- a job that was dropped
    never commits and so shifts no other job's sample (review C2: the stamp FIFO did)."""
    STATS["out_jobs"] += 1
    STATS["out_moves"] += int(n)
    if t0 is not None:  # the end-to-end sample of this job: its moves x one expert-layer / launch -> commit
        import time as _t

        try:
            from flliper.srt import formhp_v100_lane_effect as _lfx
            from flliper.srt.formhp_plan import expert_layer_bytes

            _lfx.note_e2e(int(n) * int(expert_layer_bytes()), _t.monotonic() - float(t0))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    STATS["hold_v100"] += int(n)


def note_back(n: int) -> None:
    STATS["back_jobs"] += 1
    STATS["back_moves"] += int(n)
    STATS["hold_back"] += int(n)


def note_cpu_victims(n: int) -> None:
    """A room grow demoted ``n`` host experts to the CPU tier (formhp_kv_elastic ``_ahead_line``, why room*)."""
    STATS["hold_cpu"] += int(n)
    STATS["cpu_total"] += int(n)


def note_nack(n: int) -> None:
    STATS["nacks"] += int(n)


def on_line(spare_by_seat: Mapping[int, int], tiers: Mapping[int, int], spares_by_tier: Mapping[int, Sequence[int]], source: str,
            ladder_tiers: Sequence[int]) -> str:
    """The ON line of the boot: the reserve per seat (per layer, min..max after the 128 cut), its source, the ladder's tiers."""
    seats = " ".join(f"seat{s}/tier{tiers.get(s, '?')}={r}/layer(free {min(spares_by_tier.get(tiers.get(s), [0]) or [0])}.."
                     f"{max(spares_by_tier.get(tiers.get(s), [0]) or [0])})" for s, r in sorted(spare_by_seat.items()))
    return (f"{MARK} ON: lend victims -> free V100 places before the CPU tier; reserve {seats or 'none'} (reserve_src={RESERVE['src']} "
            f"start_mib={RESERVE['start_mib']:.0f}); source: {source}; ladder tiers "
            f"{tuple(int(t) for t in ladder_tiers)}; moves are cascade FLIP jobs (mailbox LAND / PREPARE, COMMIT at a boundary), back "
            f"after the hold ({ENV}=0 = the CPU tier only)")


def _cls(d: Mapping[str, Sequence[float]], k: str) -> str:
    v = d.get(k)
    return "-" if not v or int(v[1]) <= 0 else f"{float(v[0]):.1f}"


def hold_end_line(open_lent: int, spares_left: int) -> str:
    """``FEATURE-EFFECT name=v100-room`` of the room hold that just ended (hand-back) -- the counters of this hold are reset after it."""
    try:
        from flliper.srt import formhp_chunk_fit as cf

        cold, door = cf.DECODE_COLD, cf.DECODE_DOOR
    except Exception:  # noqa: BLE001 -- the decode classes unavailable: the counts alone
        cold, door = {}, {}
    v, c, b = STATS["hold_v100"], STATS["hold_cpu"], STATS["hold_back"]
    STATS["holds"] += 1
    share = (v / float(v + c)) if (v + c) else float("nan")
    if v + c == 0:
        verdict, why = "NO_DATA", "no lend victim in this hold"
    elif c == 0:
        verdict, why = "OK", "every lend victim went to a V100 place"
    elif spares_left <= 0:
        verdict, why = "AT_PHYSICS", f"{c} victim(s) to the CPU: no free V100 place left"
    else:
        verdict, why = "IMPL_GAP", f"{c} victim(s) to the CPU while {spares_left} V100 place(s) were free (the room job came too late)"
    line = (f"FEATURE-EFFECT name={FE_NAME} metric=lend_victims_on_v100_share value={'nan' if v + c == 0 else f'{share:.3f}'} target=1.000 "
            f"v100={v} cpu={c} back={b} still_out={int(open_lent)} free_v100_places={int(spares_left)} nacks={STATS['nacks']} "
            f"cold_per_round_lent={_cls(cold, 'lent')} cold_after={_cls(cold, 'after')} cold_free={_cls(cold, 'free')} "
            f"door_ms_lent={_cls(door, 'lent')} door_ms_free={_cls(door, 'free')} holds={STATS['holds']} "
            f"reserve_src={RESERVE['src']} reserve_spare_per_layer={RESERVE['per_layer']} reserve_free_min_per_layer={RESERVE['free_min']} "
            f"reserve_start_mib={RESERVE['start_mib']:.0f} "
            f"verdict={verdict} why={why}")
    STATS["hold_v100"] = STATS["hold_cpu"] = STATS["hold_back"] = 0
    return line


# -------------------------------------------------------------------------------------------------------------------- formhp-ladder-1109: the 3080 ladder's instrument
LADDER_FE = "ladder"
#: formhp-ladder-1109 (review L3 G1): the FEATURE-EFFECT line was an instrument only (``active=0``, verdict ``NOT_BUILT``) until the ladder was wired. formhp-opferkette-1110:
#: it IS wired now -- the lend victims' fixed chain 3080 -> v100a -> v100b -> CPU (``formhp_lend_cascade``, kind ``ladder`` jobs) books this line's counters at every launch.
LADDER_BUILT = True
#: the per-window counters of FEATURE-EFFECT ``ladder`` (booked at the events that happen; ``ladder_touch`` books every key with 0 so the line EXISTS from the
#: first plan on, also before the ladder has ever moved anything -- L3 of audit v100-kaskade-audit-1109)
LADDER_KEYS = ("plans", "pairs", "relay_moves", "relay_jobs", "hits", "v100_places", "discarded", "bal_pairs", "bal_discarded")
#: why a ladder candidate was discarded (counted as ``r_<reason>`` and named in the line)
LADDER_REASONS = ("no_v100_home", "no_cold_3080", "gap", "overshoot", "no_picture", "held", "peer_room", "cap", "pinned")
#: cumulative per boot (the line's ``total_*`` fields; reset by ``reset_for_tests``)
LADDER_TOTAL: Dict[str, float] = {k: 0 for k in LADDER_KEYS}
LADDER_TOTAL.update(heat_to_3080=0.0, heat_cold_to_v100=0.0)


def ladder_reset_for_tests() -> None:
    for k in list(LADDER_TOTAL):
        LADDER_TOTAL[k] = 0 if k in LADDER_KEYS else 0.0
    for r in LADDER_REASONS:
        LADDER_TOTAL.pop("r_" + r, None)


def _ladder_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    n = lambda k: int(c.get(k, 0.0))  # noqa: E731
    reasons = ",".join(f"{r}:{n('r_' + r)}" for r in LADDER_REASONS if n("r_" + r)) or "-"
    heat = float(c.get("heat_to_3080", 0.0))
    cold = float(c.get("heat_cold_to_v100", 0.0))
    delay = f.samples.get("b_delay_ms", [])
    d50 = sorted(delay)[len(delay) // 2] if delay else 0.0
    dmax = max(delay) if delay else 0.0
    extra = (f"plans={n('plans')} pairs={n('pairs')} relay_moves={n('relay_moves')} relay_jobs={n('relay_jobs')} hits={n('hits')} "
             f"v100_places_used={n('v100_places')} discarded={n('discarded')} discarded_by={reasons} "
             f"heat_to_3080={heat:.1f} heat_cold_to_v100={cold:.1f} victim_delay_p50_ms={d50:.0f} victim_delay_max_ms={dmax:.0f} "
             f"bal_pairs={n('bal_pairs')} bal_discarded={n('bal_discarded')} "
             f"total_pairs={int(LADDER_TOTAL['pairs'])} total_relay_moves={int(LADDER_TOTAL['relay_moves'])} total_hits={int(LADDER_TOTAL['hits'])} "
             f"(places used = relay moves + victims placed on V100: the ladder moves WHO sits on a V100 place, never how many; delay = launch of the relay "
             f"job -> launch of the victims' job)")
    if not LADDER_BUILT:
        return "NOT_BUILT", "instrument only: the 3080 ladder is not built in this image (the counters exist, nothing can move)", extra
    if n("pairs") == 0 and n("discarded") == 0:
        return "IDLE", "no ladder candidate in the window (no room victims, or none with a measured gain)", extra
    if n("hits") == 0 and n("relay_moves") == 0:
        return "DISCARDED", f"{n('discarded')} candidate(s) discarded ({reasons}), no move", extra
    if n("relay_moves") > 0 and n("hits") == 0:
        return "RELAYED", f"{n('relay_moves')} cold 3080 expert(s) moved to V100 places, the victims' homes not taken in this window", extra
    return "LADDER", f"{n('hits')} hot victim(s) on 3080 homes, {n('relay_moves')} cold 3080 expert(s) on V100 places", extra


def ladder_register() -> Any:
    """Register FEATURE-EFFECT ``ladder`` (idempotent); -> the module or None when unavailable. Instrument: a FINDING label, no target."""
    try:
        from flliper.srt import feature_effect as _fe

        _fe.register(LADDER_FE, "heat_to_3080", 0.0, None, cost="one relay job (3080 -> V100 homes, no 5090 staging) ahead of the room's victims; no round-path work",
                     lower_is_better=False, physics_src="unknown(instrument: a FINDING label, no target)", verdict_fn=_ladder_verdict)
        return _fe
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def ladder_note(key: str, n: float = 1.0, *, reason: Optional[str] = None) -> None:
    """Book ``n`` of ``key`` (a :data:`LADDER_KEYS` entry or ``heat_*``); ``reason`` also counts ``r_<reason>``. Never raises."""
    try:
        fe = ladder_register()
        LADDER_TOTAL[key] = LADDER_TOTAL.get(key, 0) + n
        if fe is not None:
            fe.count(LADDER_FE, key, float(n))
        if reason:
            LADDER_TOTAL["r_" + reason] = LADDER_TOTAL.get("r_" + reason, 0) + n
            if fe is not None:
                fe.count(LADDER_FE, "r_" + reason, float(n))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def ladder_delay(ms: float) -> None:
    """The victims' delay: the relay job's launch -> the launch of the job that places the victims on the freed 3080 homes."""
    try:
        fe = ladder_register()
        if fe is not None:
            fe.observe(LADDER_FE, float(ms), key="b_delay_ms")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def ladder_touch() -> None:
    """Event-driven (a plan / a PEERSKEW window, no timer): register the feature and book every counter with 0, so the window's FEATURE-EFFECT ``ladder`` line
    exists with its zeros before the ladder moves anything (7xc carries only the instrument)."""
    try:
        fe = ladder_register()
        if fe is None:
            return
        for k in LADDER_KEYS:
            fe.count(LADDER_FE, k, 0.0)
        fe.set_active(LADDER_FE, 1 if (LADDER_BUILT and switch_on_ladder()) else 0)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


LADDER_ENV = "FLLIPER_FORMHP_V100_LADDER"


def switch_on_ladder(env: Optional[Mapping[str, str]] = None) -> bool:
    """``FLLIPER_FORMHP_V100_LADDER`` (default ON; 0 = bisect only): the 3080 ladder of the room's victims."""
    e = os.environ if env is None else env
    return str(e.get(LADDER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
