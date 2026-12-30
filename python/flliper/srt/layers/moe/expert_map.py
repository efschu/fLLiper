"""THE EXPERTEN-KARTE -- who holds which expert, and where the rest lies.

The
Dense weights have one (``tp_widths``/``src_widths``), the Draft has
one (``region_tag=weights_draft``); the experts had none. Their
split was derived independently at FOUR places from the same two vectors
-- ``slot_base_for_rank``, ``global_rows``,
``_hotset_global_ids`` and ``shared_geometry`` -- and exactly this
"computing the same thing twice" cost eight boots on 22.09.:

    w42-44  P computed 451 store slots, D 512
    w45     both 512 -> 59 GB tmpfs -> oom_kill 27->28, P dead
    w46-49  #97: the global residency set contained ids that P never holds

THE CARD IS THE SWAP, NOT THE UNION:


The store therefore holds ``total - resident`` rows at EVERY POINT IN TIME, not
the union of all ids that were ever cold. Both phases here hold 188 of 512
resident, so the store has 324 slots -- exactly the number measured on the metal
from fnFL2w24 and w30 (506,25 MiB per tensor, 36,71 instead of 58,01 GiB).
On the flip only the ids that the phases do NOT share migrate: the
intersection stays on the cards, the rest trades slot against
slot. The occupancy stays constant throughout.

SCALED LIMITS, NOT THE RAW RATIOS. ``--rank-moe-ratio
183,137,168`` sums to 488, not 512; the server scales to
``[192,144,176]`` with the limits ``[0,192,336]``. fnFL2w49 died from exactly
five ids (183..187) because I took the raw numbers as range limits.
The scaling therefore belongs HERE -- once, at the source of the card
-- and not in every reader.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec

#: The card that the launcher publishes; both groups read the same one.
MAP_ENV = "FLLIPER_MOE_EXPERT_MAP"

PHASE_PP = "P"
PHASE_TP = "D"


#: More bands than that per layer-chunk makes to tags, will the plan
#: NICHT -- 16 Chunks x 32 bands are already 512 Tags. The number is a
#: PLAN size, no physics; it stands here so it has ONE place.
MAX_BANDS = 32


def band_geometry(ratios: Sequence[int], total: int) -> tuple:
    """The width of an EXPERTEN-BANDES and its count.

    The width is the GREATEST COMMON DIVISOR of the D-spans, and that is
    not a matter of taste: a band is the unit that the flip tags and
    moves in one piece. If it cuts a D ownership boundary, one
    half belongs to rank r and the other to rank r+1 -- then there is
    no ONE holder for the band, and that is exactly what the card
    failed ("298 ids are resident AND in the store").

    With ``ratios=[183,137,168]`` and ``total=512`` the spans are 192/144/176
    (``scaled_spans``); ggT = 16, so 32 bands, and every D boundary
    (0/192/336/512) falls on a band boundary. The width is thus computed
    FROM THE GEOMETRY instead of being pinned in the arm -- different ratios, different
    width, without anyone having to think about it.

    Returns ``(0, 0)`` if the ratios do not yield a usable division
    -- then the band split is OFF, and that is the SLOW
    fallback direction, never the wrong one: the flip then transports as
    before per layer chunk. Two cases lead there, and both are preferable to
    a band with two owners:
      * the ggT does not divide ``total`` (one id would fall out of every band),
      * the ggT is so small that more than ``MAX_BANDS`` bands
        would result -- with 512 experts and ggT 1 that would be 512 tags PER
        CHUNK, so 8192 in the plan, and a band of 1,5 MiB lies below the
        size from which transport even runs asynchronously
        (``piece_histogram``: >= 2 MiB).
    """
    from math import gcd

    spans = [int(x) for x in scaled_spans(ratios, total) if int(x) > 0]
    if not spans or int(total) <= 0:
        return 0, 0
    size = spans[0]
    for x in spans[1:]:
        size = gcd(size, x)
    if size <= 0 or int(total) % size != 0:
        return 0, 0
    count = int(total) // size
    if count > MAX_BANDS:
        return 0, 0
    return size, count


def scaled_spans(ratios: Sequence[int], total: int) -> List[int]:
    """The experts PER RANK, scaled to ``total`` -- the way the server computes it.

    ``--rank-moe-ratio`` is a RATIO, not a piece count: 183,137,168
    sums to 488. The sum is exactly ``total``, no Id disappears
    between two bands.

    rc12z29c-blocker 2 (rc12z29c D load, 'slot-swap card names 61
    resident rows for layer 0 rank 1'): here ``round`` stood per rank and
    the remainder on the last. The rank cuts its window, however, with
    ``distributed.utils.partition_units`` (largest remainder, tie goes to the
    smaller rank; fused_moe_triton/layer.py ``tp_partition_offset/size``
    with units = num_experts). For 183,137,168 the two happen to agree
    (192,144,176); for the resolved D vector 215,113,160 they do not: card
    226,119,167, rank 226,118,168 (TP2 lo=344 in the D log). The card writes down
    what the rank does -- so it computes with the SAME function.
    ``allow_zero``: a ratio of 0 owns nothing (byte-identical to the classic
    division for positive weights).
    """
    r = [max(0, int(x)) for x in ratios]
    s = sum(r)
    if s <= 0 or total <= 0:
        return [0] * len(r)
    from flliper.srt.distributed.utils import partition_units

    return [int(x) for x in partition_units(int(total), r, allow_zero=True)]


def bounds(spans: Sequence[int]) -> List[int]:
    """The first global id per rank (the ``lo`` from the STORE-SLOTS rows)."""
    lo, acc = [], 0
    for span in spans:
        lo.append(acc)
        acc += int(span)
    return lo


def resident_count_like_the_rank(n: int, fraction: float) -> int:
    """How many experts a rank with ``n`` experts holds at ``fraction``.

    This number does NOT belong here, and it is two sides of a seam asking the same.
    It belongs to the rank that really puts the experts
    on the card -- ``expert_offload.resident_slot_count``, which the
    VRAM sizing and the #439 latch hang off of. The card WRITES DOWN what
    happens; it does not decide it.

    Before, it computed ``round(n * f)`` and the rank ``max(1, ceil(f*n))``.
    Across the eight fractions that were really run on 22.09.,
    SEVEN diverged -- each time by exactly one id, and each time such
    that the card explained an expert as cold that the rank holds
    resident:

        P  512 x 0.459  ->  rank 236, card 235   (fnFL2w133)
        P  512 x 0.309  ->  rank 159, card 158   (fnFL2w132)
        D  144 x 0.545  ->  rank  79, card  78
        D  176 x 0.449  ->  rank  80, card  79
        D  183 x 0.006  ->  rank   2, card   1   (the max(1,...) edge)

    Without the mirror the shift hides itself -- the store has one
    row too many, nobody dies. With the mirror it becomes the abort
    ``#107: N eigene kalte Experten haben in der KARTE keinen Platz``.

    NO FALLBACK to an own formula if the import fails: a
    wrong residency set is a wrong slot assignment, and that is
    data loss, not memory loss (same reasoning as #91/3).
    """
    from flliper.srt.layers.moe.expert_offload import resident_slot_count

    n = int(n)
    if n <= 0:
        return 0
    try:
        f = float(fraction)
    except (TypeError, ValueError):
        f = 0.0
    return resident_slot_count(n, min(max(f, 0.0), 1.0))


def resident_sharded(ratios: Sequence[int], fractions: Sequence[float],
                     total: int) -> List[List[int]]:
    """Per rank the GLOBAL Ids that this group holds on its cards.

    The selection is "the first ``resident_count_like_the_rank(span,
    fraction)`` of its own band" -- that is what the offload plan without
    hotset does, and the counting has been THAT OF THE RANK instead of its
    own since before (before ``round``, off by one seven times over). fnFL2w48
    showed on the metal that a hotset does not change this (P did not
    follow it). So the card writes down what REALLY happens, not
    what should happen.
    """
    spans = scaled_spans(ratios, total)
    lo = bounds(spans)
    out: List[List[int]] = []
    for i, span in enumerate(spans):
        try:
            f = float(fractions[i])
        except (IndexError, TypeError, ValueError):
            f = 0.0
        out.append(list(range(lo[i],
                              lo[i] + resident_count_like_the_rank(span, f))))
    return out


def resident_unsharded(fraction, total: int) -> List[List[int]]:
    """Per PP-STUFE the global ids that it holds on its card.

    PP splits by LAYERS: each stage holds all ``total`` experts of ITS
    layer and resides of these the first
    ``resident_count_like_the_rank(total, f_i)``. The
    stages have different cards and different fractions -- exactly
    for that there are two layouts, and one number for all three throws the
    optimization away.

    ``fraction`` may therefore be a VECTOR (one fraction per stage); a
    scalar stays the old form, a list with one entry too.
    """
    try:
        fs = [float(x) for x in fraction]          # Vektor
    except TypeError:
        try:
            fs = [float(fraction)]                 # Skalar
        except (TypeError, ValueError):
            fs = [0.0]
    except ValueError:
        fs = [0.0]
    if not fs:
        fs = [0.0]
    return [list(range(resident_count_like_the_rank(total, f))) for f in fs]


def mirror_tp_selection(res_d: Sequence[Sequence[int]],
                        fr_pp, total: int) -> List[List[int]]:
    """The PP stages hold the SAME ids as the TP group.

    The swap is a change of ownership -- it can only re-hang bytes
    that BOTH sides describe as the same tensor. `resident_unsharded`
    takes for P the first ``resident_count_like_the_rank(total, f)``
    ids from 0..total-1,
    `resident_sharded` for D per rank the first of its BAND. Two
    different prefixes over two different base sets, and therefore
    the intersection is tiny: measured fnFL2w132 two ids out of 193, and
    even with the same COUNT (158 against 158) exactly one.

    This function sets P's selection to the union of the D bands. The
    SET thus determines D (via --rank-moe-ratio and
    --rank-moe-resident-fraction of the D group); ``fr_pp`` stays as an
    UPPER LIMIT per stage: if a stage does not hold the set, it is
    shortened here and the caller sees it from the length difference.

    The price must be stated honestly: the set is the same for ALL
    layers, because the TP group carries all layers. A stage on the
    big card can therefore hold no more than one on the small one --
    not because the software forbids it, but because a byte that the
    other side does not have cannot change owner.
    """
    common_ids = sorted({int(g) for ids in res_d for g in ids})
    try:
        fs = [float(x) for x in fr_pp]
    except TypeError:
        fs = [float(fr_pp)]
    if not fs:
        fs = [1.0]
    out: List[List[int]] = []
    for f in fs:
        cap = resident_count_like_the_rank(total, f)
        out.append(list(common_ids[:cap]) if cap < len(common_ids)
                   else list(common_ids))
    return out


def build(total: int,
          ratios: Sequence[int],
          fr_pp: float,
          fr_tp: Sequence[float],
          mirror: bool = False) -> dict:
    """The card of both phases, with ONE slot number for both.

    ``slots`` is the maximum of the two cold sets, not their
    union: more slots never requires the swap, fewer would make it
    impossible. ``moves`` says how many rows a flip moves --
    the intersection stays put, and that is exactly the saving that
    costs no additional system RAM.
    """
    res_d = resident_sharded(ratios, fr_tp, total)
    # with `mirror` P holds the same Ids as D -- the only form that
    # that can connect the exchange. Without `mirror` the old selection stays
    # byte-identical, so that existing computations don't silently change.
    res_p = (mirror_tp_selection(res_d, fr_pp, total) if mirror
             else resident_unsharded(fr_pp, total))
    # #132 KALT IST, WAS MINDESTENS EINE STUFE NICHT HAELT.
    #
    # Not "what no stage holds" (the union): the store must the
    # WORST supplied stage must be served. At 0.367/0.75/0.95
    # stage 0 holds only 188 of 512 -- it needs 324 rows, even if
    # stage 2 almost everything is on the card. The union would have 26
    # said and the runtime would be with "95 own cold experts have in
    # the CARD no slot" died (fnFL2w64).
    _sets_p = [set(ids) for ids in res_p] or [set()]
    # `flat_p` stays the union -- it answers "who lies
    # SOMEWHERE in P on a card" and carries `moves`/`shared_resident`.
    # `kalt_p` answers the OTHER question and must not be the same.
    flat_p = {g for ids in res_p for g in ids}
    flat_d = {g for ids in res_d for g in ids}
    cold_p = [g for g in range(total)
              if any(g not in s_ for s_ in _sets_p)]
    cold_d = [g for g in range(total) if g not in flat_d]
    slots = max(len(cold_p), len(cold_d))
    return {
        "version": 1,
        "total": int(total),
        "slots": int(slots),
        "spans": scaled_spans(ratios, total),
        "bounds": bounds(scaled_spans(ratios, total)),
        "phases": {
            PHASE_PP: {"resident": [list(x) for x in res_p],
                       "slot_of": {str(g): i for i, g in enumerate(cold_p)}},
            PHASE_TP: {"resident": [list(x) for x in res_d],
                       "slot_of": {str(g): i for i, g in enumerate(cold_d)}},
        },
        #: How many rows the flip moves (both directions together), and
        #: how many remain on the cards.
        "moves": len(flat_p - flat_d) + len(flat_d - flat_p),
        "shared_resident": len(flat_p & flat_d),
    }


#: Card whose residency is NESTED:
#: each phase holds its OWN count, and only
#: die WAHL der Ids wird koordiniert. Version 1 (`build`) bleibt fuer die
#: stand with old readers.
NESTED_VERSION = 2


def _proportional_subset(groups: Sequence[Sequence[int]], m: int) -> List[int]:
    """``m`` ids from ``groups``, proportional to their size, per group the
    first ones. So that no D span ends up empty when a P stage holds less
    than D in total -- a width of 0 would be a holder without a piece in the join."""
    sizes = [len(g) for g in groups]
    total = sum(sizes)
    if m >= total:
        return sorted(int(x) for g in groups for x in g)
    take = [m * s // total if total else 0 for s in sizes]
    rest = m - sum(take)
    # the rest goes to the groups with the largest fraction, stable by index
    order = sorted(range(len(groups)),
                   key=lambda i: (-(m * sizes[i] % total) if total else 0, i))
    for i in order[:rest]:
        take[i] += 1
    out: List[int] = []
    for g, t in zip(groups, take):
        out.extend(int(x) for x in list(g)[: min(t, len(g))])
    return sorted(out)


def build_nested(total: int,
                 ratios: Sequence[int],
                 fr_pp: Sequence[float],
                 fr_tp: Sequence[float],
                 p_layer_stage: Sequence[int],
                 pad_tp: int = 1) -> dict:
    """The card of both phases with NESTED residency (version 2).

    Each phase holds as many experts as its layout fits
    on the card alone; only WHICH ones is coordinated. The mirror (#159)
    set P to D's union and pulled both layouts to the same count --
    measured w139: P 0,323 everywhere where 0,58/1,0/1,0 fit.

    For each P stage ``s``, ``common[s]`` is the set that BOTH phases hold on
    one card for the layers of that stage:
      * if the stage holds at least as many as D in total, ``common[s]`` is
        D's whole residency, and P adds ``extra`` on top;
      * if it holds fewer, ``common[s]`` is a proportional part of D's
        residency, and D carries the rest as its own extra for THESE layers.

    The flip moves only ``common`` through the exchange (row cut: P's
    prefix is sorted by id, hence grouped by D span). Everything else
    lives permanently in the store: ``slot_of`` applies to the ids outside the
    intersection of ALL stages and is the same mapping in BOTH phases --
    weights never change, so nothing has to be written back at the flip. The
    store size is ``total - |common_all|`` rows per layer, the minimum of every
    form in which the smaller phase finds its cold experts.

    ``pad_tp``: D's ranks carry local 0 as a zero-padding expert (#82). The
    rank counts it in ``resident_slot_count(span + pad, f)``; the card
    therefore counts the same way and names ``slots - pad`` real ids (w139
    died of exactly this one-id difference).
    """
    spans = scaled_spans(ratios, total)
    lo = bounds(spans)
    pad = max(0, int(pad_tp))
    res_d: List[List[int]] = []
    for i, span in enumerate(spans):
        try:
            f = float(fr_tp[i])
        except (IndexError, TypeError, ValueError):
            f = 0.0
        n = max(0, resident_count_like_the_rank(int(span) + pad, f) - pad)
        n = min(n, int(span))
        res_d.append(list(range(lo[i], lo[i] + n)))
    d_all = sorted(g for ids in res_d for g in ids)
    d_set = set(d_all)
    try:
        fs = [float(x) for x in fr_pp]
    except TypeError:
        fs = [float(fr_pp)]
    res_p: List[List[int]] = []
    common: List[List[int]] = []
    for f in fs:
        m = resident_count_like_the_rank(total, f)
        if m >= len(d_all):
            c = list(d_all)
            extra = [g for g in range(total) if g not in d_set][: m - len(d_all)]
        else:
            c = _proportional_subset(res_d, m)
            extra = []
        common.append(c)
        # THE ORDER IS THE CONTRACT: the prefix [0, |common|) is what
        # the swap moves, and it is sorted by Id -- so the
        # Ids of each D-span as ONE block in sequence.
        res_p.append(c + sorted(extra))
    common_all = set(common[0]) if common else set()
    for c in common[1:]:
        common_all &= set(c)
    cold_ids = [g for g in range(total) if g not in common_all]
    slot_of = {str(g): i for i, g in enumerate(cold_ids)}
    # D per rank and per P-stage: the prefix (shared, sorted) and the extra
    # (only D holds it on the card, P fetches it from the store on wake).
    d_prefix = [[sorted(set(c) & set(ids)) for c in common] for ids in res_d]
    d_extra = [[sorted(set(ids) - set(c)) for c in common] for ids in res_d]
    stages = [int(s) for s in p_layer_stage]
    if stages and (min(stages) < 0 or max(stages) >= max(1, len(fs))):
        raise ValueError(
            f"p_layer_stage names stage {max(stages)} at {len(fs)} "
            f"P-Fractions -- card and PP-cut do not describe the same "
            f"Pipeline")
    return {
        "version": NESTED_VERSION,
        "total": int(total),
        "slots": len(cold_ids),
        "spans": list(spans),
        "bounds": list(lo),
        "pad_tp": pad,
        "p_layer_stage": stages,
        "phases": {
            PHASE_PP: {"resident": [list(x) for x in res_p],
                       "common": [list(x) for x in common],
                       "slot_of": dict(slot_of)},
            PHASE_TP: {"resident": [list(x) for x in res_d],
                       "prefix_by_stage": d_prefix,
                       "extra_by_stage": d_extra,
                       "slot_of": dict(slot_of)},
        },
        "moves": sum(len(c) for c in common),
        "shared_resident": len(common_all),
    }


def is_nested(emap: Optional[dict]) -> bool:
    return bool(emap) and int(emap.get("version", 0)) >= NESTED_VERSION


class UnbuiltBuffer(msgspec.Struct, frozen=True):
    """A rank that the card gives a slot-swap buffer, which it does not
    build (W120). ``layers`` are the layers it carries."""

    phase: str
    index: int
    experts: int
    resident: int
    layers: Tuple[int, ...]
    max_fraction: float


def unbuilt_platztausch_buffers(emap: dict) -> Tuple[UnbuiltBuffer, ...]:
    """Which P-stage / which D-rank builds NO slot-swap buffer?

    fnFL2x100 (FR_P 0.45/0.95/1.0): the card gave P-stage 2 the prefix 182
    and 512 resident ids, but ``plan_load_time_staging`` builds, at
    ``R >= E``, no buffer (at ``E - R < MIN_SCRATCH_ROWS`` ``scratch_slot_count``
    refused): the stage held the bare [512] stack under
    the OTHER name, the join found no counterpart for layers 40-47, and
    D TP1 died in the first sleep leg at W106 -- five minutes after READY.

    The same count as the rank: P-stages hold all ``total`` experts
    of their layers, D-ranks ``span + pad`` (the pad counts too, #82). Empty =
    every rank builds its buffer. ``max_fraction`` is the largest
    fraction at which it still does; the buffer then still spans every row.
    """
    from flliper.srt.layers.moe.expert_offload import MIN_SCRATCH_ROWS

    if not is_nested(emap):
        return ()
    total = int(emap["total"])
    pad = int(emap.get("pad_tp", 0))
    stages = [int(s) for s in emap.get("p_layer_stage", [])]
    out: List[UnbuiltBuffer] = []

    def _top(e: int) -> float:
        return math.floor((e - MIN_SCRATCH_ROWS) / e * 1000) / 1000

    for s, ids in enumerate(emap["phases"][PHASE_PP]["resident"]):
        if total - len(ids) < MIN_SCRATCH_ROWS:
            out.append(UnbuiltBuffer(
                phase=PHASE_PP, index=s, experts=total, resident=len(ids),
                layers=tuple(l for l, st in enumerate(stages) if st == s),
                max_fraction=_top(total)))
    for r, ids in enumerate(emap["phases"][PHASE_TP]["resident"]):
        e = int(emap["spans"][r]) + pad
        held = len(ids) + pad
        if e - held < MIN_SCRATCH_ROWS:
            out.append(UnbuiltBuffer(
                phase=PHASE_TP, index=r, experts=e, resident=held,
                layers=tuple(range(len(stages))), max_fraction=_top(e)))
    return tuple(out)


def stage_of_layer(emap: dict, layer_id: int) -> Optional[int]:
    """The P-stage that carries this layer -- from the card, not guessed."""
    try:
        return int(emap["p_layer_stage"][int(layer_id)])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def rank_layout(emap: dict, phase: str, layer_id: int,
                tp_rank: int) -> Optional[Tuple[List[int], List[int], List[int]]]:
    """``(praefix, extra, slot_ids)`` in GLOBAL ids for this layer and rank.

    ``praefix`` is what the swap moves for this layer (sorted),
    ``extra`` is what this phase additionally keeps resident and fetches from the
    store on wake. P is addressed via the layer's STAGE, not via
    ``moe_tp_rank`` -- under tp=1 that is 0 for all stages, and the card
    would have given every stage the residency of stage 0.
    """
    if not is_nested(emap):
        return None
    s = stage_of_layer(emap, layer_id)
    if s is None:
        return None
    try:
        if phase == PHASE_PP:
            c = list(emap["phases"][PHASE_PP]["common"][s])
            res = list(emap["phases"][PHASE_PP]["resident"][s])
            extra = res[len(c):]
            return c, extra, res
        r = int(tp_rank)
        pre = list(emap["phases"][PHASE_TP]["prefix_by_stage"][r][s])
        ext = list(emap["phases"][PHASE_TP]["extra_by_stage"][r][s])
        return pre, ext, pre + ext
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def nested_join_verdict(emap: dict) -> List[str]:
    """Can the swap connect the prefixes? At each stage P's prefix must
    exactly be the union of the D prefixes, in the same Id order."""
    out: List[str] = []
    try:
        commons = emap["phases"][PHASE_PP]["common"]
        pre = emap["phases"][PHASE_TP]["prefix_by_stage"]
    except (KeyError, TypeError):
        return ["Card without common/prefix_by_stage -- not checkable"]
    for s, c in enumerate(commons):
        unified: List[int] = []
        for r in range(len(pre)):
            unified.extend(int(x) for x in pre[r][s])
        if unified != [int(x) for x in c]:
            out.append(f"Stage {s}: P-prefix {len(c)} Ids, D-prefixes "
                       f"together {len(unified)} -- not same sequence")
    slot_of = emap["phases"][PHASE_PP].get("slot_of", {})
    if slot_of != emap["phases"][PHASE_TP].get("slot_of", {}):
        out.append("slot_of differs between the phases -- the "
                   "Store haette zwei Belegungen")
    return out


def _refuse_if_inconsistent_nested(emap: dict, total: int) -> Optional[str]:
    """Version 2: the store holds all EXCEPT the intersection of all
    prefixes permanently; every id for which a phase for a layer does NOT have a card,
    requires a slot, and no id of the intersection may have one."""
    try:
        commons = emap["phases"][PHASE_PP]["common"]
        res_p = emap["phases"][PHASE_PP]["resident"]
        res_d = emap["phases"][PHASE_TP]["resident"]
        slot_of_ = emap["phases"][PHASE_PP]["slot_of"]
    except (KeyError, TypeError):
        return "Version-2-card without common/resident/slot_of"
    cold_ids = {int(k) for k in slot_of_}
    common_all = set(int(x) for x in commons[0]) if commons else set()
    for c in commons[1:]:
        common_all &= set(int(x) for x in c)
    if common_all & cold_ids:
        return (f"{len(common_all & cold_ids)} ids of the intersection have one "
                f"Store slot -- they sit in both phases on one card")
    if len(common_all) + len(cold_ids) != total:
        return (f"Schnittmenge {len(common_all)} + Store {len(cold_ids)} != {total}")
    d_all = {int(g) for ids in res_d for g in ids}
    for s, ids in enumerate(res_p):
        missing_ids = [g for g in range(total) if g not in set(ids) and g not in cold_ids]
        if missing_ids:
            return (f"P stage {s}: {len(missing_ids)} cold ids without store slot "
                    f"(erste {missing_ids[:4]})")
        if [int(x) for x in ids[: len(commons[s])]] != [int(x) for x in commons[s]]:
            return f"P stage {s}: the prefix is not `common` in order"
    missing_d = [g for g in range(total) if g not in d_all and g not in cold_ids]
    if missing_d:
        return f"D: {len(missing_d)} cold Ids without Store-Platz (first {missing_d[:4]})"
    if cold_ids and max(int(v) for v in slot_of_.values()) >= int(emap["slots"]):
        return f"a slot lies behind the end of the file ({emap['slots']})"
    reason = nested_join_verdict(emap)
    return reason[0] if reason else None


def phase_of(group: str) -> str:
    """``P`` for the PP group, ``D`` otherwise -- the card only knows two."""
    return PHASE_PP if str(group).upper().startswith("P") else PHASE_TP


def slot_of(emap: dict, phase: str, global_id: int) -> Optional[int]:
    """The slot of this id in THIS phase, or ``None`` if it is resident
    (then it belongs on a card, not in the store)."""
    try:
        return emap["phases"][phase]["slot_of"].get(str(int(global_id)))
    except (KeyError, TypeError, ValueError):
        return None


def resident_of(emap: dict, phase: str, rank: int) -> List[int]:
    """The global ids that this rank holds resident in this phase."""
    try:
        res = emap["phases"][phase]["resident"]
        return list(res[int(rank)]) if int(rank) < len(res) else list(res[0])
    except (KeyError, IndexError, TypeError, ValueError):
        return []


def join_verdict(emap: dict) -> List[str]:
    """Can the FLIP connect the two layouts at all?

    `refuse_if_inconsistent` checks the card against ITSELF. This
    function checks the two phases AGAINST EACH OTHER -- and that is the
    question fnFL2w130/w131/w132 died on, every single time only at
    Wake, 40 minutes after the start:

        W68 PdFlipXchgPlanDisagree: ...experts.pdflip_experts_w13_weight_packed:
        the PP side holds (36160, 2560), the TP rows [(9600,2560),
        (20480,2560),(20480,2560)] -- neither row cut nor column cut
        nor replica nor PADDED cut, so the two groups cannot
        describe the same tensor.

    The exchange compares PER LAYER. A layer belongs to exactly one
    PP stage; D carries all layers, so it holds the same set for each.
    Both sides must have the SAME global ids resident
    for this layer -- not the same count, the same ids.

    Measured against the shape of w132: P stage 0 holds 193 experts, D holds
    158, and the intersection is TWO. Both say "the first N", but mean
    different base sets: P the first N of 0..511, D per rank the
    first N OF ITS band.

    Return: one row per stage that doesn't fit; empty list = joinable.
    NO exception -- the caller decides whether to refuse or only warn.
    """
    try:
        res_p = emap["phases"][PHASE_PP]["resident"]
        res_d = emap["phases"][PHASE_TP]["resident"]
    except (KeyError, TypeError):
        return ["Card without phases -- join not checkable"]
    d_ids = set()
    for ids in res_d:
        d_ids |= set(int(x) for x in ids)
    out: List[str] = []
    for i, ids in enumerate(res_p):
        p_ids = set(int(x) for x in ids)
        if p_ids == d_ids:
            continue
        out.append(
            f"Stufe {i}: P haelt {len(p_ids)} Experten, D haelt {len(d_ids)}, "
            f"gemeinsam {len(p_ids & d_ids)} -- P-only {len(p_ids - d_ids)}, "
            f"D-only {len(d_ids - p_ids)}. The swap compares per layer "
            f"und requires DIESELBEN Ids auf beiden Seiten."
        )
    return out


def refuse_if_inconsistent(emap: dict) -> Optional[str]:
    """The ONE place where the card is checked against itself.

    After the rebuild, ``#97`` can no longer arise from two diverging
    derivations -- only from the card itself being wrong.
    Then it says so here, once, with a number.
    """
    total = int(emap.get("total", 0))
    if total <= 0:
        return "total <= 0"
    if is_nested(emap):
        return _refuse_if_inconsistent_nested(emap, total)
    for phase, p in emap.get("phases", {}).items():
        _listen = [set(ids) for ids in p.get("resident", [])] or [set()]
        # SECOND SIDE OF THE SAME SEAM: `build` forms `kalt` for the
        # PP phase as "holds NOT EVEN ONE stage" -- the store
        # must serve the worst-supplied stage. This checker read
        # against it the UNION and therefore reported each Id as "resident AND
        # in Store", which holds one stage and not another (measured at
        # FR_P 0.377/0.700/0.442: 165 Ids, the card was REJECTED and the
        # Run fell back to the global set).
        #
        # "Resident" in the sense of the store therefore means: from EACH stage
        # kept -- the intersection. For the TP phase, the lists are
        # disjoint bands, there intersection = union, as soon as more than
        # a rank exists; the special case ONE rank falls together with both
        # together. One set operation for both phases, and it is
        # same as the one `build` uses.
        if len(_listen) > 1 and any(a & b for i, a in enumerate(_listen)
                                    for b in _listen[i + 1:]):
            res = set.intersection(*_listen)      # PP: ueberlappende Listen
        else:
            res = set().union(*_listen)           # TP: disjoint bands
        slot_of_ = p.get("slot_of", {})
        cold_ids = {int(k) for k in slot_of_}
        if res & cold_ids:
            overlap = sorted(res & cold_ids)[:4]
            return (f"Phase {phase}: {len(res & cold_ids)} Ids are resident AND "
                    f"in Store (first {overlap}) -- an Id can only be one thing")
        if len(res) + len(cold_ids) != total:
            return (f"Phase {phase}: resident {len(res)} + Store {len(cold_ids)} "
                    f"= {len(res) + len(cold_ids)}, erwartet {total}")
        if slot_of_ and max(int(v) for v in slot_of_.values()) >= int(emap["slots"]):
            return (f"Phase {phase}: a slot lies behind the end of the "
                    f"Datei ({emap['slots']} Plaetze)")
    return None
