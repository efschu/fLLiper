# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (11): the HOST side of a layer-bound episode -- the placement, the 5090's own stage MoE, the put-back.

Every stage card computes its block of layers ALONE. This module is what the
5090 process does for it, on the parts that exist:

* :class:`LayerSwap` has PlaceSwap's surface (formhp_pf2b_xfer: ``ready`` / ``step`` / ``request_end`` / ``plan.dense`` / ``state``), so the executor
  (formhp_pf2b_exec) drives it where it drove the place swap. It changes NO routing table. Its three acts:
    ``place()``   ONE blocking act right before the ARM (the point of no return): ROWS LEND of the lent layers (formhp_peer_rows, the layer-bound mark),
                  the experts of each card's stage layers into its pool rows -- card -> card for what the 5090 holds (DirectLanes.write_cross), the form
                  record from the host-RAM ring for the rest (formhp_pf2b_pool.RawFill: the heat exchange's lane and loader) --, the dense weights into
                  the lent layers (DeviceXferOps.start_dense: BAR1, as the place swap wrote them).
    the episode   only stage passes run. A forward of today's path would read rows that carry other experts: :func:`ensure_back` is called before
                  every such forward (executor: a pass that is no stage pass; the cascade's decode RUN) and puts the rows back first.
    ``request_end()``  the put-back of every overwritten row from the ring (blocking: prefill and decode run one after the other), then
                  the ROWS RETURN at the events (it changes no row).
* :func:`host_sender`: the 5090's stage MoE = its resident experts of the layer (the live tier map at the call) + every other expert of the layer
  streamed host -> device from the form ring in waves (:class:`FormWave`: FormStore.get_many, formhp_swap_cascade.land_records, the tier's Marlin call --
  the parts of formhp_cold_stream._form_grouped). No request leaves the card ("der rest kommt h2d").

Not built yet (named in the lines): a pool on the 5090 (its stream is whole layers per pass), the V100 stages, 3080 <-> 3080 copies.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt import formhp_pf2b_lbpool as LB

logger = logging.getLogger(__name__)

#: formhp-pf2b-nosync-1124 (101): the keyword of ExpertTierMap.classify for a PF2b stage pass (FLLIPER_FORMHP_PF2B_NOSYNC=0 = the range read of before)
_NOREAD = {"noread": True}


def _noread() -> Dict[str, bool]:
    """Read per call: the runtime switch file turns (101) off as a whole."""
    from flliper.srt import formhp_blocking_sync as _bs

    return _NOREAD if _bs.pf2b_nosync("noread") else {}

MARK = LB.MARK
WORK_MIB_ENV = "FLLIPER_FORMHP_PF2B_LB_WORK_MIB"       # the stage's working memory in the lent layers, per card (beside the dense views)
WAVE_ENV = "FLLIPER_FORMHP_PF2B_LB_WAVE"               # experts per wave of the 5090's form stream
CACHE_ENV = "FLLIPER_FORMHP_PF2B_LB_STREAM_CACHE"
PLACE_S_ENV = "FLLIPER_FORMHP_PF2B_LB_PLACE_S"         # deadline of the placement / of the put-back
P2P_JOB = 256                                          # experts per card -> card job
LEND_WAIT_S = 5.0                                      # the ROWS LEND's ack (the cards were rung IDLE before: they apply a record within milliseconds)
#: the CUT: layers per partner card, e.g. ``3080a:9,3080b:9`` -- the 5090 takes the rest.
#: Unset = the planner's cut, each partner card capped at MAX_LAYERS (what a 3080 holds layer-bound: its pool rows + dense views + working memory)
CUT_ENV = "FLLIPER_FORMHP_PF2B_LB_CUT"
MAX_LAYERS_ENV = "FLLIPER_FORMHP_PF2B_LB_MAX_LAYERS"

#: every LayerSwap whose rows are OUT (overwritten, not put back yet): read by :func:`ensure_back`
OUT: List["LayerSwap"] = []
#: formhp-auditrows-1126 (278): placements in flight (``place_begin`` entered, the swap not yet in OUT -- or refused) and the count of
#: placements begun in this process (a background reader compares it before and after a read)
_PLACING: Dict[str, int] = {"n": 0, "gen": 0}
READERS_CLEAR_STATS: Dict[str, float] = {"asked": 0, "waited": 0, "wait_ms_max": 0.0, "not_clear": 0}


def rows_foreign() -> bool:
    """(278) Do rows of the tier map carry ANOTHER expert than the map names right now -- a layer-bound episode between the begin of its
    placement and the end of its put-back? The placement overwrites pool rows and lent rows of the stage cards and edits NO table ("no
    table changed; the rows' own experts come back at the episode's end"): whoever compares a live home with host storage meanwhile reads
    a finding that is none.

    Z1D66 (b7e98e2b82): "LIVE-AUDIT audit=119 ... peer2=16/4/0 ... findings=4 audit_ms=2170.5" (layers 4, 5, 6, 9 on the 3080b:
    pool rows) in the second of "SWITCH place episode=51 ... place_ms=1264.9" -- the audits around it 0 findings in 630-660 ms;
    audit=138 one finding beside "SWITCH place episode=60"; Z1D62 two such findings. A home found twice is CONFIRMED and re-landed from
    host storage (formhp_nan_response.confirmed) -- into a row that carries a stage's expert during an episode. Episode 51 is also the
    one episode of 22 five-card needle chains of that boot that read wrong (59 of 96 marks, each answer the NEXT mark's value from mark
    037 on); whether the audit's BAR reads beside the placement did that is NOT known -- they no longer happen."""
    return bool(OUT) or int(_PLACING["n"]) > 0


def placements_begun() -> int:
    return int(_PLACING["gen"])


def _readers_clear(episode: int) -> None:
    """(278) a background reader's pick in flight ends before the first row is lent or overwritten (the fence a pick reads under,
    formhp_kv_elastic.ARENA_TAKE_LOCK: taken and given back at once -- every later pick sees :func:`rows_foreign`). Bounded by the fence's
    own wait; never raises."""
    S = READERS_CLEAR_STATS
    S["asked"] += 1
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        if not _ke.arena_take_fence_on():
            return
        t0 = time.perf_counter()
        got = _ke.ARENA_TAKE_LOCK.acquire(timeout=float(_ke.ARENA_TAKE_WAIT_S))
        ms = (time.perf_counter() - t0) * 1e3
        if got:
            _ke.ARENA_TAKE_LOCK.release()
        else:
            S["not_clear"] += 1
        if ms > 1.0:
            S["waited"] += 1
            S["wait_ms_max"] = max(float(S["wait_ms_max"]), ms)
        if not got or ms > 50.0:
            logger.info("%s episode=%d READERS-CLEAR: the placement waited %.0f ms for a background reader's pick%s (waited %d of %d, max %.0f "
                        "ms; formhp-auditrows-1126)", MARK, int(episode), ms, "" if got else " and goes on WITHOUT it (the pick still runs)",
                        int(S["waited"]), int(S["asked"]), float(S["wait_ms_max"]))
    except Exception as exc:  # noqa: BLE001 -- the placement goes on
        logger.info("%s episode=%d READERS-CLEAR not asked (%s: %s)", MARK, int(episode), type(exc).__name__, str(exc)[:100])
STATS: Dict[str, Any] = {"placed": 0, "back": 0, "back_by_guard": 0, "place_ms": 0.0, "back_ms": 0.0}


def _env_f(name: str, default: float) -> float:
    try:
        return float(str(os.environ.get(name, "") or default))
    except ValueError:
        return float(default)


STREAM_ENV = "FLLIPER_FORMHP_PF2B_LB_STREAM"
STREAM_BLOCK_ENV = "FLLIPER_FORMHP_PF2B_LB_STREAM_BLOCK"
STREAM_RING_FRAC_ENV = "FLLIPER_FORMHP_PF2B_LB_STREAM_RING_FRAC"


def stage_stream_on() -> bool:
    """formhp-pf2b-stagestream-1123 (86), default ON: a stage card whose rows do not hold every expert of its stage layers lands the rest itself, in
    waves out of the system RAM ring (formhp_pf2b_lbpool.plan_card). 0 = such a cut is refused by name (the form before)."""
    return str(os.environ.get(STREAM_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def stage_stream_block() -> int:
    """The experts a stage card's stream block holds at most (default 128 = about one lent layer's rows: the block's fields each lie in ONE field tail
    of a lent layer; a layer with more to land goes in waves of the block)."""
    return max(1, int(_env_f(STREAM_BLOCK_ENV, 128)))


STREAM_WORK_ENV = "FLLIPER_FORMHP_PF2B_LB_STREAM_WORK_MIB"


def stage_stream_work_mib() -> float:
    """(87) the working memory a stage card needs MORE when it lands experts itself: it runs a group of micro-batches layer by layer and holds the
    group's streams meanwhile (8 x 2048 rows x 4 x 2560 x bf16 = 336 MiB) -- default 384 MiB, kept lent beside WORK_MIB."""
    return max(0.0, _env_f(STREAM_WORK_ENV, 384.0))


def stage_stream_ring_frac() -> float:
    """The share of the ring's slots the stage cards' stream may hold for an episode (default 0.5: the placement, the put-back and the 5090's own
    stream need the rest). A cut that needs more is refused by name -- the ring is a setting (FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB)."""
    return min(1.0, max(0.0, _env_f(STREAM_RING_FRAC_ENV, 0.5)))


def work_mib() -> float:
    return max(0.0, _env_f(WORK_MIB_ENV, 1536.0))


# formhp-pf2b-workdepth-1202 (463): the stage's working
# memory on a partner card is no fixed figure -- its pools grow with the episode's depth and with the QSA layers of its range.
#
# DEVICE (Z1E88 e0dab1aabb, Kette g25zr38kg = no hand-set cut, 02.12., 1 008 556 tokens): "CUT ... -> 5090 0-29, 3080b 30-38, 3080a 39-47 (...
# cap 9 layers per partner card ...)", "card=3080a episode=2 ARM refused: ... ARM step pools: OutOfMemoryError: CUDA out of memory. Tried to allocate
# 510.00 MiB" -- the request ran today's way (276.9 / 270.2 / 273.9 s against 158-167 s as a stage episode). Layers 39-47 hold three QSA layers: six
# pieces of 510 MiB, plus the index keys and the RoPE window; the card's plan reserved ``work_mib`` = 1536 MiB at every depth. The hand-set cut of the
# operating chain (3080a:8, 3080b:8 = two QSA layers a card) avoids it by a number somebody tried out.
#
# THE RULE: working memory = ``work_mib`` (the activations of a pass and the pools of the depth the figure was set for, WORK_BASE_TOKENS) + what the
# stage's pools need BEYOND that depth, counted by the pools' own constructors (``formhp_pf2b_pools.stage_pool_bytes``) + the RoPE window of a
# staged-YaRN stage >= 2. Checked against the stage pool's own peaks at 523 695 tokens (``FORMHP-PEER-ROWS POOL ... peak_mib``): 8 layers / 2 QSA
# 3620 MiB (rule 3671), 9 layers / 2 QSA 3700 + 80 spilled (3816), 5 layers / 2 QSA 3186 (3236).
WORK_DEPTH_ENV = "FLLIPER_FORMHP_PF2B_LB_WORK_DEPTH"      # default ON; 0 = the fixed work_mib at every depth (the form before)
#: the depth ``work_mib`` covers (formhp_pf2b_bootspec.DEFAULT_PREFIX: the largest prefix the boot sized for when the figure was set, 21.11.)
WORK_BASE_TOKENS = 131072
WORK_DEPTH_STATS: Dict[str, float] = {"plans": 0, "extra_mib_max": 0.0, "unknown": 0}


def work_depth_on() -> bool:
    return (os.environ.get(WORK_DEPTH_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def stage_token_rows(max_ctx: int, width: int) -> int:
    """The KV token rows a stage card's pools take for an episode that ends at ``max_ctx`` -- the arithmetic of ``formhp_pf2b_stagesvc.stage_budget``."""
    mc = -(-max(0, int(max_ctx)) // 64) * 64
    return mc + max(64, int(width or 0)) + 1


def _rope_row_bytes(model: Any, layer: int) -> int:
    """Bytes of one row of the RoPE table of ``layer``'s rotary module on the host (0 = unreadable: the window is not counted, named)."""
    for root in (getattr(model, "model", None), model):
        layers = getattr(root, "layers", None)
        if layers is None:
            continue
        try:
            c = getattr(layers[int(layer)].rotary_emb, "cos_sin_cache", None)
            if c is not None:
                return int(c.shape[1]) * int(c.element_size())
        except Exception:  # noqa: BLE001 -- another tree shape: the next root
            continue
    return 0


def episode_shape(plan: Any, model_runner: Any, model: Any = None, requests: int = 0) -> Optional[Dict[str, Any]]:
    """What a stage card's pools are sized by at its ARM, as far as the HOST knows it at the placement: the host geometry, the token rows of the
    episode's end, the request slots, the QSA layers and one RoPE row. None = unreadable (the fixed figure stands, counted). Never raises."""
    try:
        from flliper.srt import formhp_pf2b_pools as PO
        from flliper.srt import formhp_pf2b_stages as ST

        geo = PO.host_geometry(model_runner.model_config.hf_config, model_runner.server_args)
        end = int(getattr(plan, "prefix0", 0) or 0) + int(getattr(plan, "tokens", 0) or 0)
        width = int(getattr(plan, "width", 0) or 0)
        if end <= 0:
            return None
        fam = tuple(bool(x) for x in ST.families())
        lim1 = getattr(ST, "_ROPE_STAGE1", None)
        return {"geo": geo, "tokens": stage_token_rows(end, width), "max_ctx": end, "requests": max(1, int(requests or getattr(plan, "requests", 1) or 1)),
                "fam": fam, "rope_window": bool(lim1 and end > int(lim1)), "model": model}
    except Exception as exc:  # noqa: BLE001 -- no geometry: the fixed figure
        logger.debug("%s episode_shape unreadable: %r", MARK, exc)
        return None


def work_extra_mib(layers: Sequence[int], shape: Optional[Mapping[str, Any]]) -> Tuple[float, str]:
    """(463) The MiB a stage card's working memory needs BEYOND ``work_mib`` for ITS ``layers`` at THIS episode, and how it was counted."""
    if not work_depth_on():
        return 0.0, f"{WORK_DEPTH_ENV}=0"
    if not shape:
        WORK_DEPTH_STATS["unknown"] += 1
        return 0.0, "episode shape unknown: the fixed figure"
    try:
        from flliper.srt import formhp_pf2b_pools as PO

        fam = shape["fam"]
        ls = [int(l) for l in layers]
        attn = [l for l in ls if 0 <= l < len(fam) and fam[l]]
        gdn = [l for l in ls if l not in attn]
        tokens, reqs, geo = int(shape["tokens"]), int(shape["requests"]), shape["geo"]
        now = PO.stage_pool_bytes(len(attn), len(gdn), geo, tokens=tokens, requests=reqs)
        base = PO.stage_pool_bytes(len(attn), len(gdn), geo, tokens=min(tokens, stage_token_rows(WORK_BASE_TOKENS, 0)), requests=reqs)
        extra = max(0, int(now["total"]) - int(base["total"]))
        rope = 0
        if attn and shape.get("rope_window"):
            rope = (int(shape["max_ctx"]) + 1) * _rope_row_bytes(shape.get("model"), attn[0])
        mib = (extra + rope) / float(1 << 20)
        WORK_DEPTH_STATS["plans"] += 1
        WORK_DEPTH_STATS["extra_mib_max"] = max(float(WORK_DEPTH_STATS["extra_mib_max"]), mib)
        return mib, (f"{len(attn)} QSA + {len(gdn)} GDN layer(s) at {tokens} token rows: pools {now['total'] / (1 << 20):.0f} MiB (largest piece "
                     f"{now['largest'] / (1 << 20):.0f}) - {base['total'] / (1 << 20):.0f} at the base depth, RoPE window {rope / (1 << 20):.0f}")
    except Exception as exc:  # noqa: BLE001 -- uncountable: the fixed figure, named
        WORK_DEPTH_STATS["unknown"] += 1
        return 0.0, f"not counted ({type(exc).__name__}: {str(exc)[:80]}): the fixed figure"


CHAIN_SIDE_MIB_ENV = "FLLIPER_FORMHP_PF2B_LB_CHAIN_SIDE_MIB"


# formhp-pf2b-cutfit-1202 (464): what a partner card HOLDS layer-bound is counted from the card, not a fixed "9 layers".
#
# The cap came from one card kind at one depth ("9: a 3080 holds ~138 experts of a layer -> ~374 to place per stage layer = 2.7 pool layers each; with 9 stage
# layers 14 foreign layers are left to lend, with 10 only 10 -- not enough"). It is the SAME arithmetic for every card and depth: the experts the stage
# layers miss take whole foreign layers as pool; the rows of the foreign layers that are left are lent to the stage and must hold its dense views (2 x,
# as ``_plan_now`` counts them) and its working memory (``work_mib`` + chain + depth, (463)). Checked against the device: 9 / 9 at 523 695 tokens over
# three cards ran (peak 3700 of 3760 MiB lent), 9 at 1 008 556 tokens died at the ARM (three QSA layers), 8 / 8 runs at every depth.
CUT_FIT_ENV = "FLLIPER_FORMHP_PF2B_LB_CUT_FIT"            # default ON; 0 = the fixed cap MAX_LAYERS_ENV (default 9) as before
CUT_FIT_STATS: Dict[str, int] = {"asked": 0, "unknown": 0, "shrunk": 0, "grown": 0, "pace_held": 0}
# formhp-pf2b-cutgrow-1202 (469): a partner card without a hand-set size takes as many layers as it HOLDS at the episode -- the planner's size is no upper
# bound any more -- while the measured hand-over clock shows the 5090 as the chain's pace.
#
# Device (Z1E90 fb18d5e4c3, chain g25zr38kg = no hand-set cut, 02.12., 784 999 tokens): "READY stages=5090:[0,36),3080b:[36,43),3080a:[43,48)" --
# the planner's 7 / 5 layers, 142.6 s; the hand-set 8 / 8 of the operating chain runs the same request in 116.6-121.6 s. At 1 008 556 tokens the planner
# gives the 3080s 3 and 1 layers ("CUT 3080b 0-2, 3080a 3-3, ..."): its depth rates are from before (454). What a card holds is counted ((464)); what
# sets the pace is MEASURED: "HANDOVER-CLOCK ... the collect behind it 212.3 | until the next block's put 69.9 (the piece's compute it waits for)" --
# in every measured chain of 01. / 02.12. (three and five cards, 524k - 1 M) the hand-over stream waits 49-117 ms of 262-344 ms a block for the 5090's
# OWN layers: the partner cards have room in the period, the 5090 has too many layers.
# The rule: grow one layer at a time while every partner card still holds its range ((464)'s question) -- unless the LAST episode's clock said the partner
# cards are the pace (the stream waited less than ``PACE_HOST_SHARE`` of the period for the 5090): then the planner's size stays the bound.
# ``FLLIPER_FORMHP_PF2B_LB_CUT_GROW`` (default on; 0 = the planner's size is the upper bound, as (464)).
CUT_GROW_ENV = "FLLIPER_FORMHP_PF2B_LB_CUT_GROW"
PACE_HOST_SHARE = 0.05
_PACE: Dict[str, Any] = {"share": None, "period_ms": None, "blocks": 0, "episode": None}


def cut_grow_on() -> bool:
    return str(os.environ.get(CUT_GROW_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note_pace(period_ms: float, gap_ms: float, blocks: int, episode: Any = None) -> None:
    """The episode's hand-over clock (formhp_pf2b_exec.handover_clock): ms a block of the whole period and of the stream's wait for the 5090's own
    compute. Kept for the next cut. Never raises."""
    try:
        if float(period_ms) > 0.0 and int(blocks) > 0:
            _PACE.update(share=max(0.0, float(gap_ms)) / float(period_ms), period_ms=float(period_ms), blocks=int(blocks), episode=episode)
    except Exception:  # noqa: BLE001 -- an instrument's figure
        pass


def pace_lets_grow() -> Tuple[bool, str]:
    """(may a partner card take more than the planner gave it?, why not). Unmeasured = yes."""
    sh = _PACE.get("share")
    if sh is None or float(sh) >= PACE_HOST_SHARE:
        return True, ""
    return False, (f"the last measured episode ({_PACE.get('episode')}) had the partner cards as the pace: the hand-over stream waited {100.0 * float(sh):.1f} % "
                   f"of {float(_PACE.get('period_ms') or 0.0):.0f} ms a block for the 5090's own layers (< {100.0 * PACE_HOST_SHARE:.0f} %)")


def _boot_lb() -> Any:
    """The boot's derived layer-bound cut (formhp_pf2b_bootspec.lb_cut, (468)) or None. Never raises."""
    try:
        from flliper.srt import formhp_pf2b_bootspec as _BS

        return _BS.lb_cut()[0]
    except Exception:  # noqa: BLE001 -- no boot cut: the planner's order
        return None


def cut_fit_on() -> bool:
    return (os.environ.get(CUT_FIT_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def partner_fits(card: str, layers: Sequence[int], shape: Optional[Mapping[str, Any]], stage_cards: int, peer_layers: Sequence[int] = (),
                 ing: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[bool], str]:
    """(464) Does partner card ``card`` hold the stage ``layers`` WHOLE at this episode -- every missing expert a pool row, and the rows that are left
    enough for the stage itself? ``_plan_now``'s and ``plan_card``'s arithmetic over the card's own born arena and the tier tables of this moment.
    -> (True / False, the numbers) or (None, why) when the host cannot tell (no ingredients: a test, another form) -- the caller keeps the cap."""
    CUT_FIT_STATS["asked"] += 1
    try:
        from flliper.srt import formhp_pf2b_program as P
        from flliper.srt import formhp_pf2b_swapbuild as SB

        ing = SB._ING if ing is None else ing
        lanes, live_map, tiers, seat_of = ing.get("lanes"), ing.get("live_map"), ing.get("tiers"), ing.get("seat_of")
        if lanes is None or live_map is None or not tiers or not seat_of:
            CUT_FIT_STATS["unknown"] += 1
            return None, "no swap ingredients on this host"
        rank = int(P.RANKS[str(card)])
        ar = (ing["arenas_fn"]([rank]) if ing.get("arenas_fn") else SB.arenas_from_lanes(lanes, live_map, tiers, seat_of, [rank]))[0]
        T = np.asarray(live_map.host_tables()[0].cpu() if hasattr(live_map.host_tables()[0], "cpu") else live_map.host_tables()[0])
        E = int(T.shape[1])
        stage = sorted({int(l) for l in layers})
        slots = {int(l): max(int(g.slots) for g in fs.values()) for l, fs in ar.fields.items() if fs}
        row_b = max(1, max(sum(int(g.per) for g in fs.values()) for fs in ar.fields.values() if fs))
        foreign = [l for l in sorted(slots) if l not in stage]
        live = {l: 0 for l in foreign}
        for (l, _e) in ar.slot_of:
            if int(l) in live:
                live[int(l)] += 1
        miss = sum(E - int((T[l] == int(ar.tier)).sum()) for l in stage)
        peer_l = {int(l) for l in peer_layers}
        cap, pool = 0, 0
        for l in sorted(foreign, key=lambda l: (l in peer_l, -live[l], l)):
            if cap >= miss:
                break
            cap += live[l]
            pool += 1
        lent_rows = sum(slots[l] for l in sorted(foreign, key=lambda l: (l in peer_l, -live[l], l))[pool:])
        need, _srcs = ing["dense_need_fn"]({rank: stage}) if ing.get("dense_need_fn") else SB.dense_need(ing["model"], {rank: stage})
        dn = sum(int(n) for _k, n in need.get(rank, ()))
        wx, wx_how = work_extra_mib(stage, shape)
        work = float(work_mib()) + float(chain_work_mib(int(stage_cards))) + float(wx)
        min_rows = int(-(-2 * dn // row_b)) + int(-(-int(work * (1 << 20)) // row_b))
        ok = cap >= miss and lent_rows >= min_rows
        return ok, (f"{len(stage)} layer(s) {stage[0]}-{stage[-1]}: {miss} expert(s) to place take {pool} of {len(foreign)} foreign layer(s), "
                    f"{lent_rows} row(s) are left for {min_rows} the stage needs ({dn >> 20} MiB dense x 2 + {work:.0f} MiB working memory: {wx_how})")
    except Exception as exc:  # noqa: BLE001 -- uncountable: the cap of before decides, named
        CUT_FIT_STATS["unknown"] += 1
        return None, f"not countable ({type(exc).__name__}: {str(exc)[:100]})"


def chain_work_mib(stage_cards: int) -> float:
    """formhp-pf2b-chainwork-1125 (214): the working memory a stage card needs MORE for the blocks the host lets run behind its hand-overs
    ((213): stage cards - 1). What a block sends HOME -- its K/V, its DFLASH feature rows -- stays live in the card's stage pool until the
    host COLLECTS that block (formhp_pf2b_stagesvc._emit_side: 'their buffers stay live in the stage pool until then'); with the host three
    blocks behind instead of one, two more blocks' worth stands there.

    Device, Z1D18 (ad888d12fe), the first boot with (213), 206k, five cards: 'VRAMLEDGER OOM rank=2 card=2 role=peer tried 162 MiB with 3 MiB
    free (torch allocated 20055) booked=20077 open scopes={}' (3 x) (3 x, '65 MiB free') -- the last stage card, no
    scope open: an allocation no plan had booked (an OOM is a booking error; find it, book it). The episodes ran on (the
    allocator waited), the answers were right. 162 MiB = what one block of that card sends home at width 2048; booked here as
    ``FLLIPER_FORMHP_PF2B_LB_CHAIN_SIDE_MIB`` (default 176) for every block behind beyond the first -- inside the rows the card lends for
    the episode, beside ``work_mib``. Two stage cards (the three-card form): 0, nothing changes."""
    try:
        from flliper.srt import formhp_pf2b_exec as _ex

        behind = int(_ex.collect_behind_for(int(stage_cards)))
    except Exception:  # noqa: BLE001 -- the executor's rule unreadable: the chain's length - 1
        behind = max(1, int(stage_cards) - 1)
    return max(0, behind - 1) * max(0.0, _env_f(CHAIN_SIDE_MIB_ENV, 176.0))


#: (252) how often the put-back's ring fill asks its side step (seconds): a read of the record channel's acks, not a poll of the device
SIDE_STEP_S = 0.005


def place_deadline_s() -> float:
    return max(1.0, _env_f(PLACE_S_ENV, 30.0))


PEER_SWAP_ENV = "FLLIPER_FORMHP_PF2B_LB_PEER_SWAP"
#: cells per ROWS XPUT record (the control channel takes 1024; a card's exchange is a few dozen runs)
XPUT_CELLS = 960


def peer_swap_on() -> bool:
    """formhp-pf2b-xput-1123, ``FLLIPER_FORMHP_PF2B_LB_PEER_SWAP`` (default on): the experts of a stage card's layers that ANOTHER stage card
    holds come card -> card over BAR1 (the holder writes them, ROWS XPUT) and go back the same way at the episode's end -- the form ring / NVMe is not asked for
    them. Plan 0a item 5: "TAUSCH statt Ueberschreiben: Marlin-Karten tauschen per P2P ... auch 3080 <-> 3080".
    0 = these experts come from the ring like the others, as before."""
    return str(os.environ.get(PEER_SWAP_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


class LayerSwapRefused(RuntimeError):
    pass


#: formhp-pf2b-layerwhole-1124 (97): the 5090's stream lands EVERY expert of a layer the card does not hold at the layer's first call and computes each
#: block of the layer with one tier call over a look-up table that stays on the card -- no id read (a stream sync) per block. Default on; 0 = (54).
LAYER_WHOLE_ENV = "FLLIPER_FORMHP_PF2B_LB_LAYER_WHOLE"


def layer_whole_on() -> bool:
    return (os.environ.get(LAYER_WHOLE_ENV, "1") or "1").strip() != "0"


def stream_cache() -> int:
    """FLLIPER_FORMHP_PF2B_LB_STREAM_CACHE (default 512 = every expert of a layer; 0 = one wave, the form before (54)): the experts the 5090's stream block holds."""
    return max(0, int(_env_f(CACHE_ENV, 512)))


#: formhp-pf2b-layerahead-1124 (111): the 5090 lands the NEXT layer's experts into a SECOND block on a stream of its own while the card computes the
#: current layer. Default on; 0 = one block, the copies on the compute stream ((97)). Read when the episode's stream is built (the booking) and per call.
LAYER_AHEAD_ENV = "FLLIPER_FORMHP_PF2B_LB_LAYER_AHEAD"


def layer_ahead_on() -> bool:
    return layer_whole_on() and (os.environ.get(LAYER_AHEAD_ENV, "1") or "1").strip() != "0"


#: formhp-pf2b-lanecopy-1124 (123): the copies of a layer landed ahead are issued by the swap engine's lane thread (formhp_swap_engine.submit_async),
#: not by the pass's thread. 1 = on. Read per layer.
#: (123b) DEFAULT OFF (the own trial feature without an effect is switched off). Measured, one boot each, 72 064 tokens, every
#: answer right: Z1C42 (c051bb8097), 77.6-84.7 ms a layer call of the 5090 with it against 72.8 without (25.5 / 25.6 / 24.4 s the
#: request against 23.9); Z1C47 (339a289feb) with (130): 93.2-93.4 ms against 64.1-69.9 (26.7 / 26.2 s against 22.0 / 23.3;
#: "tok_s=3661 / 3756" an episode against "4700 / 4423"), and with (128) beside it 89.3 / 117.2 ms against 62.5 (26.2 / 29.1 s). The lane's
#: job frees the pass's thread ("land=136-181" ms against 5190-6108) and loses more than that: the layer's tier call waits for the WHOLE job.
LANE_COPY_ENV = "FLLIPER_FORMHP_PF2B_LB_LANE_COPY"


AHEAD_EARLY_ENV = "FLLIPER_FORMHP_PF2B_LB_AHEAD_EARLY"
HOST_TIMES_ENV = "FLLIPER_FORMHP_PF2B_HOST_TIMES"


def ahead_early_on() -> bool:
    """formhp-pf2b-aheadearly-1124 (130), default on: the copies of the layer landed ahead wait for the second block's LAST READER, not for the
    compute stream as it stands.

    (111) / (123) let the copies' stream (the lane's job) wait for "the compute stream as it stands now" -- and "now" is inside layer l's MoE call:
    layer l's attention is already queued there. The copies of layer l + 1 therefore START only when the card has finished layer l's attention,
    although the block they go into was last read by the tier calls of layer l - 1, long through. Measured, Z1C42 (c051bb8097), per
    layer call of the 5090 (30 layers x the pieces): 72.8 ms with the copies issued by the pass's thread (episode 9: "land=6349" of "layer by
    layer ... calls=120 ms=8741" -- 1.2 GiB a layer at the bus's ~23 GiB/s is 53 ms, the thread sits in it and issues the layer's tier call only
    behind it) and 77.6-84.7 ms with the lane's job (episodes 5-8, "land=135-175"): the job is free of the thread but starts as late, and the
    next layer's tier call waits for it. With the block's own event (recorded behind each tier call that reads it) the copies run beside the
    WHOLE layer l. 0 = wait for the compute stream, as before."""
    return str(os.environ.get(AHEAD_EARLY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def host_times_on() -> bool:
    """formhp-pf2b-hosttimes-1124 (129), an instrument, default OFF (it waits for the card three times a layer): for ONE run through the 5090's
    layers per episode (the second: the first carries the episode's first allocations) the wall time of a layer's parts with the card drained
    between them -- ``other`` = from the end of the layer before to this layer's MoE call with the compute stream empty (the layer's attention,
    the router, the hand-over of the block before), ``copy_wait`` = what the layer's experts landed ahead still needed beyond that (the bus
    behind the compute: 0 = the copies were through, the card is compute-bound), ``tier`` = the layer's MoE calls. The question it answers:
    is a 16k piece on the 5090 bound by the bus or by the card (Z1C42: nvidia-smi 100 % while the thread sat 73 % of its time in copy calls)."""
    return str(os.environ.get(HOST_TIMES_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def lane_copy_on() -> bool:
    return (os.environ.get(LANE_COPY_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def _room_measured() -> bool:
    try:
        from flliper.srt import formhp_pf2b_hostroom as _hr

        return _hr.measured() is not None
    except Exception:  # noqa: BLE001 -- unknown: as unmeasured
        return False


def ahead_booked() -> bool:
    """formhp-pf2b-firstep-1124 (117): the second block is booked -- and made -- only in an episode whose host room is sized by the block's
    MEASURED need (formhp_pf2b_hostroom.measured: from the boot's second episode on). The first episode of a boot runs on today's ask; there
    the second 1408 MiB were an allocation the room never covered. Z1C31 (6244e1c7a2), the boot's first request with the
    defaults: "the 5090's stream block is not allocated at the stage's build (OutOfMemoryError ... 800.00 MiB ... 553.06 MiB is free)", "the
    next layer could not be landed ahead (OutOfMemoryError ... 50.00 MiB ...)", then 46 x "VRAMLEDGER OOM rank=0 ... tried 96 MiB with 7 MiB
    free" in the 8192-row host calls -- the pass was aborted, the put-back failed ("BACK(episode end) of card 1 incomplete: done 0 of 5273")."""
    return layer_ahead_on() and _room_measured()


def host_stream_mib() -> float:
    """The VRAM of the 5090's form-stream block (FormWave: its experts of 2.64 MiB + their scale side tensors), to be BOOKED in the episode's host need
    (an allocation the distributor does not know is the cause of an OOM). (54): the block holds a whole layer's experts (``stream_cache``).
    (111): TWO such blocks while the next layer is landed ahead."""
    one = float(max(1, int(_env_f(WAVE_ENV, 64)), stream_cache())) * 2.75
    # (117) the second block only where the room is sized by measurement; (310) + the transient of one conversion batch of raw CPU rows
    return one * (2.0 if ahead_booked() else 1.0) + host_raw_mib()


RAW_ROWS_ENV = "FLLIPER_FORMHP_PF2B_LB_RAW_ROWS"
RAW_BATCH_ENV = "FLLIPER_FORMHP_PF2B_LB_RAW_BATCH"


def raw_rows_on() -> bool:
    """formhp-pf2b-rawrows-1128 (310), default ON: an expert of the 5090's stage layers that lives in a CPU row (the experts the 5090's room
    displaced: tier CPU, a filled, page-locked ggml row -- the copy the decode computes with) is streamed FROM THAT ROW and re-laid to the
    Marlin form on the card (``ExpertLayoutMover.cpu_to_marlin_stacked``, the fused one-pass kernels, bit-exact) -- not from a second copy
    in the form ring. Counted on the dump
    pf2b-snap-977-ep12: 2586 of the 2592 CPU-tier experts lie in the 5090's 26 stage layers and ALL of them were ring records too
    (6.7 GiB twice); the decode's zero-copy kernel reads the raw rows, so the raw row is the copy that stays. 0 = every missing expert from
    the form ring / the form file, as before."""
    return str(os.environ.get(RAW_ROWS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def raw_batch() -> int:
    """(310) CPU rows of ONE conversion launch (default 32): its transient on the card -- the rows' bytes + the converted fields -- is booked
    (:func:`host_raw_mib`)."""
    return max(1, int(_env_f(RAW_BATCH_ENV, 32)))


def host_raw_mib() -> float:
    """(310) the VRAM one conversion batch of raw rows holds for a moment (the ggml bytes on the card + the Marlin fields made of them:
    2 x 2.75 MiB an expert), part of :func:`host_stream_mib` -- 0 with the switch off."""
    return float(raw_batch()) * 2.75 * 2.0 if raw_rows_on() else 0.0


V100_QSA_ENV = "FLLIPER_FORMHP_PF2B_LB_V100_QSA"
V100_STAGE_ENV = "FLLIPER_FORMHP_PF2B_LB_V100_STAGE"


def v100_qsa_on() -> bool:
    """(218) default ON (was OFF since (146), 24.11.: my own speed judgment -- "QSA on a V100: 27.9 ms per 2048 rows, 3.7 x a 3080", the bench figure of
    formhp_pf2b_stages.SEED). (no layer is excluded from a V100);
    rule 14.10.: a new feature is ON. Device, Z1D22 (fd0bea9532), the first cut that gave both V100 an attention layer
    (FLLIPER_FORMHP_PF2B_FIXED_CUT=v100b:27-28,v100a:37-40): "episode=1 refused: layer-bound cut: PoolRefused: ... a V100 stage takes GDN layers only" -- every
    episode of that boot was refused by this default. Which layers a V100 gets is the cut's (and the planner's price's) business, not a refusal's. 0 = GDN layers only."""
    return str(os.environ.get(V100_QSA_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def v100_stage_on() -> bool:
    """(146) default ON: a V100 named by the cut is a stage card of the layer-bound episode (0 = refused by name, as before)."""
    return str(os.environ.get(V100_STAGE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def cut_from_env() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for part in str(os.environ.get(CUT_ENV, "") or "").split(","):
        name, _, n = part.strip().partition(":")
        if name and n.strip().isdigit():
            out[name.strip()] = int(n)
    return out


def recut(plan: Any, requests: int = 1, without: Optional[Mapping[str, str]] = None, shape: Optional[Mapping[str, Any]] = None) -> Tuple[Any, str]:
    """The plan with the layer-bound cut: every partner card's segment at the size ``CUT_ENV`` names (else the planner's, capped at ``MAX_LAYERS_ENV``, default 9), the
    5090's segment takes what is left AND COMES FIRST, the partner cards follow in the planner's order. -> (plan, what changed or ""). A plan without a 5090 stage
    is left as it is.

    The 5090 first (formhp-pf2b-layerbound-1121 (25)), two reasons found at the device and in the pass runner:
    * the PLE layer (NF: layer 1) needs the request's n-gram history, its short-conv state and the pinned n-gram table -- the stage service has no port for any
      of them (``StageReqPool``; Z1B49: the 3080b's pass over layers 0-8 died in ``_prepare_ple_batch``). On the 5090 it runs as in every forward.
    * ``_PassRunner.execute`` computes the 5090's segment of block k and then collects block k - 1: with the 5090 FIRST the partner cards work on block k - 1
      while the 5090 computes block k (one block of overlap, the period is max(5090, partners)); with the 5090 LAST ``_block`` waits for the same block to
      come back through the partner cards before its own layers run -- the stages would run one after the other, never beside each other."""
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_stages as ST

    stages = [s for s in plan.stages if int(s.l1) > int(s.l0)]
    if not stages:
        return plan, ""
    lo_all, hi_all = min(int(s.l0) for s in stages), max(int(s.l1) for s in stages)
    # formhp-pf2b-recutmerge-1126 (260): ONE stage a card before the cut. The planner's five-card plan may give a card several segments -- Z1D56
    # (d6247c60cd), the first unforced 206k episode: "plan episode: verdict=stages ... stages=5090[0,26)v100b[26,27)5090[27,28)3080a[28,36)
    # v100a[36,39)5090[39,40)3080b[40,48)". With three 5090 segments the check below ("a plan without ONE 5090 stage is left as it is") returned that
    # plan UNCUT: FLLIPER_FORMHP_PF2B_LB_CUT (3080a 9, 3080b 9, the 5090 first) was never applied, the chain stood on Z1D54 / Z1D55 ("a flag never
    # came", the server restarted) and is refused by name since (259) -- 58-59 s on today's path where the forced episode of the same boot (a
    # three-card plan, cut to "5090:[0,26),v100b:[26,27),3080a:[27,36),v100a:[36,39),3080b:[39,48)") takes 46 s. The cut names sizes and order; the
    # planner's segments only say which cards take part.
    merged_note = ""
    _by: Dict[str, List[Any]] = {}
    for s_ in stages:
        _by.setdefault(str(s_.card), []).append(s_)
    if any(len(v) > 1 for v in _by.values()):
        merged_note = f"; the planner's {len(stages)} segments of {len(_by)} cards are one stage a card for the cut"
        stages = [ST.Stage(c, min(int(x.l0) for x in v), min(int(x.l0) for x in v) + sum(int(x.l1) - int(x.l0) for x in v),
                           sum(int(getattr(x, "attn", 0) or 0) for x in v)) for c, v in _by.items()]
    host = [s for s in stages if int(P.RANKS[s.card]) == 0]
    if len(host) != 1 or len(stages) < 2:
        return plan, ""
    want = cut_from_env()
    # (468) without the setting the BOOT's derived cut names the partner cards' order, the V100 sizes (their boot ranges) and the size of a CUDA partner
    # card that stands behind a V100 (it keeps that V100 on its range). Those sizes are SOFT: the card is still asked whether it holds its range at this
    # episode ((464)) -- one that does not gives layers back, and the V100 it moves is left out by name. A CUDA card in front of every V100 has no size
    # there: this episode's ((464) / (469)). With the setting nothing of the boot's cut is read.
    boot_order: List[str] = []
    boot_note = ""
    soft = False
    if not want:
        _lb = _boot_lb()
        if _lb is not None:
            boot_order = [str(c) for c, _n in _lb.order]
            want = {str(c): int(n) for c, n in _lb.order if n}
            soft = True
            boot_note = "; order and sizes behind a V100: the boot's derived cut (" + ", ".join(f"{c} {n}" if n else str(c) for c, n in _lb.order) + ")"
    # formhp-pf2b-v100stage-1124 (146): the setting is the WHOLE cut of the partner cards -- their sizes AND their order behind the 5090 (the
    # order of its entries), and it names stage cards the planner left out (a V100: the planner's forced plans are three-card plans). The
    # V100's ranges must line up with the model: only GDN layers (QSA = every 4th layer on this model: at most three in a row), checked below.
    seen = {s.card for s in stages}
    lo0, hi0 = lo_all, hi_all      # (260) of the planner's segments (a merged stage's own range is nominal)
    added = [c for c in want if c not in seen and c in P.RANKS and int(P.RANKS[c]) != 0 and int(want[c]) > 0]
    # formhp-pf2b-cutfit-1125 (206): the cut ADDS a card only to an episode the card can serve. Z1D06 (632029ea8d), 206k: the
    # planner had named the reason -- "stage_dropped={'v100a': 'the episode ends at 206478 tokens, its boot pools hold 139264 per
    # request', 'v100b': ...}" -- the cut put both V100 back, "card=v100a episode=5 ARM refused: ... warm rewire refused: hand-off inbox
    # layout differs" three times, "card v100a excluded from PF2b (3 ERRORs this boot)". A card the planner left out BY NAME stays out
    # (its layers go to the 5090: it stands first and takes what is left, the ranges behind it do not move); a forced plan carries no
    # such list (it is a three-card plan), so the boot pools' capacity is asked here for a V100 it adds.
    v100c = frozenset(getattr(ST, "V100_CARDS", ()) or ())
    drop_why = dict(getattr(plan, "dropped", None) or {})
    left: Dict[str, str] = {}
    # (206b) NOT a reason to stay out: "not in FLLIPER_FORMHP_PF2B_STAGE_CARDS" -- a forced three-card plan is planned over the 5090 and the
    # 3080s only and names every V100 that way; adding exactly those cards is what the cut's entries are for ((146)). Z1D10 (db4045ac85),
    # the first boot with (206): "CUT ... -> 5090 0-35, 3080a 36-41, 3080b 42-47 (... left out of the cut: v100b (not in
    # FLLIPER_FORMHP_PF2B_STAGE_CARDS), v100a (not in ...))" -- every episode of the boot ran with three cards.
    set_why = f"not in {getattr(ST, 'STAGE_CARDS_ENV', 'FLLIPER_FORMHP_PF2B_STAGE_CARDS')}"
    # formhp-pf2b-recutboot-1126 (263): ``without`` = the stage cards THIS EPISODE has already lost (card -> why: a degrade for room, a V100 dropped at the
    # booking). The cut names them, the plan no longer holds them -- the cut must not bring them back. Z1D55 (42241b544b): "DEGRADE episode: no
    # stage is rejected for lack of room -- re-planning WITHOUT v100a (booking refused: card 3: household refused 7849 MiB (room ceiling 5882 MiB ...)"; a
    # cut that adds v100a again books the same 7849 MiB again, three degrades long.
    gone = {str(c): str(w) for c, w in dict(without or {}).items()}
    for c in added:
        why_c = drop_why.get(c)
        if why_c and str(why_c).startswith(set_why):
            why_c = None
        if c in gone:
            why_c = gone[c]
        if not why_c and c in v100c and callable(getattr(ST, "boot_cap_short", None)):
            why_c = ST.boot_cap_short(c, max(1, int(requests or 1)), int(getattr(plan, "prefix0", 0)) + int(getattr(plan, "tokens", 0)))
        if why_c:
            left[c] = str(why_c)
    added = [c for c in added if c not in left]
    stages = stages + [ST.Stage(c, hi0, hi0 + 1, 0) for c in added]          # placeholders: sized and placed below
    # the ORDER of the entries binds only a cut that names a V100 (its ranges must hit GDN runs); a pure 3080 cut keeps the planner's order
    v100_named = any(c in (getattr(ST, "V100_CARDS", ()) or ()) for c in want)
    named = [c for c in (boot_order or want) if any(x.card == c for x in stages)] if v100_named else []
    # 9: a 3080 holds ~138 experts of a layer -> ~374 to place per stage layer = 2.7 pool layers each; with 9 stage layers 14 foreign layers are left to lend
    # (dense views + the stage's working memory), with 10 only 10 -- not enough for both (plan_card names it)
    # (464) the fixed 9 is the fall-back only: with the fit on and no cap set by hand a partner card takes what the planner gave it, less what does not fit
    # the card at THIS episode (``partner_fits``, asked below once the ranges are laid)
    fit = cut_fit_on()
    cap_set = bool(str(os.environ.get(MAX_LAYERS_ENV, "") or "").strip())
    cap = max(1, int(_env_f(MAX_LAYERS_ENV, 9)))
    fit_cap = (cap if cap_set else int(hi_all - lo_all)) if fit else cap
    shrink: Dict[str, int] = {}
    fit_said: List[str] = []
    fit_unknown = ""
    # (469) growth beyond the planner's size, one layer at a time: ``trying`` = the card whose last layer is being asked, ``no_grow`` = the cards that hold no more
    grow: Dict[str, int] = {}
    no_grow: set = set()
    trying: Optional[str] = None
    grow_ok, grow_why = (pace_lets_grow() if (fit and cut_grow_on()) else (False, ""))
    if fit and cut_grow_on() and not grow_ok:
        CUT_FIT_STATS["pace_held"] += 1
    if not shape:
        grow_ok = False                              # without the episode's shape the fit is the fixed figure's: nothing is taken on it beyond the planner's size
    ple_top = max([int(x) for x in getattr(ST, "PLE_LAYERS", ()) or ()] + [-1])
    lo, hi = lo0, hi0
    fam = ST.families(max(hi, int(getattr(ST, "LAYERS", hi))))
    # (263) a V100 with a boot capture computes EXACTLY its boot range (formhp_pf2b_stages.boot_ranges: "a card with a boot capture gets exactly this range
    # or no stage"; the planner keeps to it, the cut did not check). The cut lays the cards one behind the other by their sizes, so a card that is missing
    # (a degrade, a V100 left out above) moves every card behind it: g25y without v100a puts v100b on 31-32, its capture is for 26-27 -- the seat refuses
    # the ARM ("warm rewire refused", the card is locked after three). Such a V100 is left out of the cut, said by name, and the cut is laid again
    # without it (which may move the next one: the loop ends when every V100 left sits on its range, at the latest with none).
    boot = dict(ST.boot_ranges()) if callable(getattr(ST, "boot_ranges", None)) else {}
    off_range: Dict[str, str] = {}
    while True:
        cut_stages = [s for s in stages if s.card not in off_range]
        size = {s.card: (max(1, int(want[s.card]) - (int(shrink.get(s.card, 0)) if soft else 0)) if s.card in want
                         else max(1, min(int(s.l1) - int(s.l0) + int(grow.get(s.card, 0)), fit_cap) - int(shrink.get(s.card, 0))))
                for s in cut_stages if s is not host[0]}
        rest = (hi - lo) - sum(size.values())
        if trying is not None and (rest < 1 or lo + rest <= ple_top):
            grow[trying] -= 1                         # (469) the layer would leave the 5090 none / take a PLE layer from it: this card holds no more
            no_grow.add(trying)
            trying = None
            continue
        if rest < 1:
            raise LB.PoolRefused(f"{MARK}: the cut {size} leaves the 5090 {rest} layer(s) of {hi - lo}")
        size[host[0].card] = rest
        new, l = [], lo
        partners = sorted((x for x in cut_stages if x is not host[0]), key=lambda x: named.index(x.card) if x.card in named else len(named))
        for s in [host[0]] + partners:
            n = int(size[s.card])
            if n > 0:
                new.append(ST.Stage(s.card, l, l + n, sum(1 for x in range(l, l + n) if fam[x])))
            l += n
        moved = [s for s in new if s.card in v100c and s.card in boot and (int(s.l0), int(s.l1)) != (int(boot[s.card][0]), int(boot[s.card][1]))]
        if moved and trying is not None:
            grow[trying] -= 1                         # (469) the layer would move a V100 off its boot range: not taken
            no_grow.add(trying)
            trying = None
            continue
        if not moved:
            # (464) every partner card whose size no setting names is asked whether it holds its range at this episode; the first that does not gives
            # one layer back to the 5090 and the ranges are laid again (the layers behind it move: a QSA layer may enter or leave a range)
            tight = None
            partners_new = [s for s in new if s is not new[0] and s.card not in v100c and s.card in P.PARTNER_CARDS]
            if fit and not fit_unknown:
                for s in partners_new:
                    if s.card in want and not soft:
                        continue
                    others = [x for o in partners_new if o is not s for x in range(int(o.l0), int(o.l1))]
                    ok, why = partner_fits(s.card, range(int(s.l0), int(s.l1)), shape, len(new) - 1, others)
                    if ok is None:
                        fit_unknown = why
                        break
                    if ok is False and int(s.l1) - int(s.l0) > 1:
                        tight = (s.card, why)
                        break
            if fit_unknown and not cap_set and fit_cap != cap:
                fit_cap = cap                     # the host cannot count: the cap of before, laid again
                shrink.clear()
                grow.clear()
                trying = None
                continue
            if trying is not None and (tight is not None or fit_unknown):
                grow[trying] -= 1                 # (469) with that layer a card no longer holds its range (this one, or one the ranges moved): back
                no_grow.add(trying)
                trying = None
                continue
            trying = None                         # (469) the layer it tried holds
            if tight is None:
                nxt = None
                if grow_ok and not fit_unknown:
                    nxt = next((s.card for s in partners_new if s.card not in want and s.card not in no_grow
                                and int(size[s.card]) < int(fit_cap) and not int(shrink.get(s.card, 0))), None)
                if nxt is None:
                    break
                grow[nxt] = int(grow.get(nxt, 0)) + 1
                trying = nxt
                continue
            shrink[tight[0]] = int(shrink.get(tight[0], 0)) + 1
            CUT_FIT_STATS["shrunk"] += 1
            fit_said.append(f"{tight[0]} -1 ({tight[1]})")
            continue
        for s in moved:
            off_range[s.card] = (f"this cut would give it layers {int(s.l0)}-{int(s.l1) - 1}, its boot capture is for "
                                 f"{int(boot[s.card][0])}-{int(boot[s.card][1]) - 1} only")
    left.update(off_range)
    # the planner's own PLE rule (ST._ple_free) binds the V100 only; the stage service has the port on NO partner card
    raw = os.environ.get("FLLIPER_FORMHP_PF2B_PLE_LAYERS")
    ple_l = frozenset(int(x) for x in raw.split(",") if x.strip()) if raw is not None else frozenset(ST.PLE_LAYERS)
    ple = [f"{s.card} {int(s.l0)}-{int(s.l1) - 1}" for s in new if int(P.RANKS[s.card]) != 0 and any(x in ple_l for x in range(int(s.l0), int(s.l1)))]
    if ple:
        raise LB.PoolRefused(f"{MARK}: the cut gives a PLE layer to {', '.join(ple)} -- the stage service has no PLE port (n-gram history, short-conv state, "
                             f"the pinned table); the 5090's segment must cover the PLE layers {sorted(ple_l)}")
    v100 = frozenset(getattr(ST, "V100_CARDS", ()) or ())
    qsa = [f"{s.card} {int(s.l0)}-{int(s.l1) - 1} (QSA layer(s) {[x for x in range(int(s.l0), int(s.l1)) if fam[x]]})" for s in new
           if s.card in v100 and any(fam[x] for x in range(int(s.l0), int(s.l1)))]
    if qsa and not v100_qsa_on():
        raise LB.PoolRefused(f"{MARK}: the cut gives a QSA (attention) layer to {', '.join(qsa)} -- {V100_QSA_ENV}=0 keeps a V100 stage to GDN layers "
                             f"(order and sizes in {CUT_ENV}; the default allows every layer)")
    # (206) an episode with a boot-captured V100 stage runs at the width its graphs and its inbox were recorded for: the planner prices such
    # a pool at that width only (ST._pinned_widths), a FORCED three-card plan is priced free -- Z1D08 (60af31b853), 125k:
    # "forced #3 ... cards=5090+3080a+3080b", "REGION PARTS MiB (... width 4096 ...)", the cut added both V100, "card=v100a episode=3 ARM
    # refused: ... hand-off inbox layout differs" (the same request ran at width 2048 in Z1D06). The cut that makes it a V100 episode
    # sets the width with it.
    width = int(getattr(plan, "width", 0) or 0)
    bw = ST.boot_width() if callable(getattr(ST, "boot_width", None)) else None
    pinned = [s.card for s in new if s.card in v100c and (s.card in (getattr(ST, "_BOOT_RANGES", None) or {})
                                                           or s.card in (getattr(ST, "_BOOT_CAPS", None) or {}))]
    w_note = ""
    if bw and pinned and int(bw) != width:
        w_note = f"; width {width} -> {int(bw)} (the boot width of {', '.join(pinned)})"
        width = int(bw)
    l_note = ("; left out of the cut: " + ", ".join(f"{c} ({w})" for c, w in left.items())) if left else ""
    same = [(s.card, int(s.l0), int(s.l1)) for s in new] == [(s.card, int(s.l0), int(s.l1)) for s in plan.stages if int(s.l1) > int(s.l0)]
    if same and not w_note:
        return plan, (f"unchanged{l_note}" if left else "")
    grown = {c: int(n) for c, n in grow.items() if int(n) > 0}
    CUT_FIT_STATS["grown"] += sum(grown.values())
    if fit and not fit_unknown:
        cap_txt = ("each partner card as many layers as it holds at this episode" + (f", at most {cap}" if cap_set else "")
                   + (f"; taken back: {'; '.join(fit_said)}" if fit_said else "")
                   + (f"; beyond the planner's size: {', '.join(f'{c} +{n}' for c, n in grown.items())}" if grown else "")
                   + (f"; the planner's size is the bound: {grow_why}" if (cut_grow_on() and not grow_ok and grow_why) else ""))
    else:
        cap_txt = f"cap {cap} layers per partner card" + (f" (the fit is unknown: {fit_unknown})" if fit_unknown else "")
    note = (f"{', '.join(f'{s.card} {int(s.l0)}-{int(s.l1) - 1}' for s in stages)} -> {', '.join(f'{s.card} {int(s.l0)}-{int(s.l1) - 1}' for s in new)} "
            f"({CUT_ENV}={os.environ.get(CUT_ENV, '') or 'unset'}, {cap_txt}, the 5090 first{boot_note}{w_note}{l_note}{merged_note})")
    if w_note:
        return dataclasses.replace(plan, stages=new, width=width, micro_batches=max(1, -(-int(getattr(plan, "tokens", 0)) // width))), note
    return dataclasses.replace(plan, stages=new), note


@dataclasses.dataclass
class _Plan:
    """What the executor reads of a place swap's plan (formhp_pf2b_exec.manifests: ``dense``; the END guard: nothing moved to the 5090)."""
    dense: List[Any] = dataclasses.field(default_factory=list)
    to_host: List[Any] = dataclasses.field(default_factory=list)
    intra: List[Any] = dataclasses.field(default_factory=list)
    to_cpu: List[Any] = dataclasses.field(default_factory=list)
    host_rows: Dict[int, List[int]] = dataclasses.field(default_factory=dict)
    cards: List[LB.CardPool] = dataclasses.field(default_factory=list)

    @property
    def dense_bytes(self) -> int:
        return sum(int(d.nbytes) for d in self.dense)

    def pool_of(self, card: int) -> List[Tuple[int, int, int, int]]:
        for c in self.cards:
            if int(c.card) == int(card):
                return list(c.pool)
        return []

    def stream_of(self, card: int) -> Tuple[List[Tuple[int, int, int]], int, int]:
        """(86) -> ([(stage layer, expert, ring offset)], record bytes, block experts) of ``card``: what it lands itself (empty: every expert has a row)."""
        for c in self.cards:
            if int(c.card) == int(card):
                return list(getattr(c, "stream_at", ()) or ()), int(getattr(c, "stream_rec", 0) or 0), int(getattr(c, "stream_block", 0) or 0)
        return [], 0, 0


ARM_EARLY_ENV = "FLLIPER_FORMHP_PF2B_LB_ARM_EARLY"


def arm_early_on() -> bool:
    """formhp-pf2b-armearly-1124 (131), default on: the stage cards build their stage WHILE their experts are placed.

    Measured, Z1C42 (c051bb8097), every episode: "PREP phases ms: ... arm 1177-1186 | armwait 617-775 | go 61-71 | ready 92-95" --
    2.0 s in which no forward runs. "arm" is the placement ("SWITCH place ... place_ms=1172-1181 [lend 56-58 | ... | 3080<->3080 308-358 |
    card->card 153 | ring 510-565 | dense 96]"), "armwait" the stage cards' build that starts only when the ARM goes out behind it ("ARM steps
    ms (sum 546-770): shells 420-587 | moe dense 108-160 | pool table 8-10 | ..." on the thread "pf2b-stage-arm"). The build reads the pool
    TABLE and the DENSE bytes -- no expert row.
    With it the placement is two halves: lend, the 3080 <-> 3080 writes (their sources lie in rows the dense write overwrites: they stay first)
    and the dense write; then the ARM; then, beside the cards' build, the card -> card writes, the 5090's take and the ring fill. Not with a
    stage card that lands experts itself ((86): its stream table is made with the ring's holds, behind the fill). 0 = the whole placement
    before the ARM, as before."""
    return str(os.environ.get(ARM_EARLY_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


HOST_TAKE_ENV = "FLLIPER_FORMHP_PF2B_LB_HOST_TAKE"


def host_take_on() -> bool:
    """formhp-pf2b-hosttake-1124 (128), ``FLLIPER_FORMHP_PF2B_LB_HOST_TAKE`` (default on): the 5090 TAKES in the exchange.

    Plan 0a item 5 --
     and the 5090 is a stage card.
    Measured, Z1C42 (c051bb8097), episode 9: "HOST-CENSUS layers=30 [0..29] experts=15360
    resident=1352 (9 %) ... [peer1=4136 peer2=4136 peer3=2886 cpu=2015 host=1352 peer4=835] -> streamed per pass at most 14008 experts = 36.1
    GiB", "gib=145.4" out of the system RAM ring in one episode -- 8272 of the 14 008 lay Marlin-packed on the two 3080 when the episode began and
    were overwritten there ("BOOK ... no expert moves to the 5090"); "SWITCH place ... card->card 1499": 1499 rows of the 5090 carry experts of
    the 3080s' layers it has just written to them, of no use to it for the episode; "SWITCH back ... ring 8076".

    With it: those rows take experts of the 5090's own layers straight from the stage cards (formhp_swap_direct.DirectLanes.read_cross, built
    21.11. for exactly this and never called), before the ring fill overwrites them there; the 5090 computes them from those rows (:class:`HostPool`,
    the stage cards' pool table) and does not land them per piece; at the end they go back card -> card and the rows' own experts come back the
    same way. No byte of VRAM more, nothing through the system RAM. 0 = the 5090 only gives, as before."""
    return str(os.environ.get(HOST_TAKE_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def takes_alive(takes: Sequence[Any], tables: Any, host_tier: int) -> List[Any]:
    """(128) the takes whose 5090 row still carries what was read into it: the tables (host copies, [layers, experts] tier / slot) still name the
    row's own expert for it."""
    T, SL = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in tables[:2])
    return [t for t in takes
            if int(T[int(t.pool_layer), int(t.own_expert)]) == int(host_tier) and int(SL[int(t.pool_layer), int(t.own_expert)]) == int(t.pool_row)]


#: formhp-pf2b-ringtaken-1127 (288b): {the 5090's stage layer: how often its pool left as a WHOLE in this boot} (HostPool.drop). Z1D71
#: (12af352e9e): in 12 of 12 episodes two layers left 1-2 s after the GO -- "5090 pool: layer 14 leaves the pool (144 experts)",
#: "layer 20 leaves the pool (141 experts): the tables no longer name the row's own expert for one of its rows (a room lend took the row)";
#: over the boot layers 13, 14, 15, 16, 19, 20 (24 times in 29 episodes). Such a layer's taken experts are streamed from the form ring after
#: all: the ring keeps them (formhp_pf2b_exec._ring_table_taken).
POOL_DROPPED_EVER: Dict[int, int] = {}


class HostPool:
    """formhp-pf2b-hosttake-1124 (128): the 5090's pool of one layer-bound episode -- (its stage layer, expert) -> (pool layer, row) for the experts
    it took card -> card (formhp_pf2b_lbpool.HostTake), as formhp_pf2b_lbpool.PoolTable the stage cards compute with.

    LIVE: a pool row is a row of the 5090's own arena that the tables still name for ANOTHER expert (the one the 5090 wrote to a stage card). A room
    lend may discard that expert during the episode and hand the row's bytes to a pass -- then the taken expert is gone with it. ``live(layer)`` reads
    the host's copy of the tables (no device read) before every use; a layer with one stale row leaves the pool as a whole (its experts are streamed
    like the others), named once."""

    def __init__(self, takes: Sequence[Any], n_experts: int, host_tier: int, tables_fn: Callable[[], Any]):
        self.takes = list(takes)
        self.table = LB.PoolTable([(t.layer, t.expert, t.pool_layer, t.pool_row) for t in self.takes], int(n_experts))
        self.n_experts, self.host_tier, self.tables_fn = int(n_experts), int(host_tier), tables_fn
        by: Dict[int, List[Tuple[int, int, int]]] = {}
        for t in self.takes:
            by.setdefault(int(t.layer), []).append((int(t.pool_layer), int(t.own_expert), int(t.pool_row)))
        self._chk = {l: tuple(np.asarray(v, np.int64).T) for l, v in by.items()}
        self.dropped: Dict[int, int] = {}
        self.stats = {"calls": 0, "tier_calls": 0}

    def _tables(self) -> Tuple[Any, Any]:
        tabs = self.tables_fn()
        return tuple(np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in tabs[:2])       # type: ignore[return-value]

    def live(self, layer: int) -> bool:
        chk = self._chk.get(int(layer))
        if chk is None:
            return False
        T, SL = self._tables()
        pl, oe, row = chk
        if bool(((T[pl, oe] == self.host_tier) & (SL[pl, oe] == row)).all()):
            return True
        self.drop(int(layer), "the tables no longer name the row's own expert for one of its rows (a room lend took the row)")
        return False

    def drop(self, layer: int, why: str) -> int:
        """The layer leaves the pool as a whole (its experts are streamed like the others), named once. -> experts it had there."""
        chk = self._chk.pop(int(layer), None)
        if chk is None:
            return 0
        self.table.by.pop(int(layer), None)
        for k in [k for k in self.table._dev if k[0] == int(layer)]:
            self.table._dev.pop(k, None)
        n = int(chk[0].shape[0])
        self.dropped[int(layer)] = n
        POOL_DROPPED_EVER[int(layer)] = int(POOL_DROPPED_EVER.get(int(layer), 0)) + 1       # (288b) this boot: a layer whose pool does not last
        logger.warning("%s 5090 pool: layer %d leaves the pool (%d experts): %s -- its experts are streamed like the others", MARK, int(layer), n, why)
        return n

    def forget(self, takes: Sequence[Any], why: str) -> int:
        """formhp-pf2b-foreignrows-1125 (216b): SINGLE taken experts leave the pool -- their rows get the rows' own experts back mid-episode (LayerSwap.host_rows_home);
        the REST of their layers stays. (216) dropped the whole layer: Z1D21 (49f8edf515) "FOREIGN-ROWS home: 8 row(s) ... 8 taken expert(s) of layer(s)
        [13, 15, 18, 23] are streamed from here on" beside "layer 13 leaves the pool (151 experts)", 15 (151), 18 (145), 23 (135) -- 582 experts streamed for 8 rows,
        in every episode from the fifth on (3-14 rows a grow). The table's entry goes (the expert is streamed like the others), the layer's device tables are built again
        at its next use, the layer's liveness check keeps the remaining rows only; a layer whose last entry went leaves the pool. -> experts forgotten."""
        gone = {id(t) for t in takes}
        n, touched = 0, set()
        for t in takes:
            lut = self.table.by.get(int(t.layer), {}).get(int(t.pool_layer))
            if lut is not None and int(lut[int(t.expert)]) == int(t.pool_row):
                lut[int(t.expert)] = -1
                n += 1
                touched.add(int(t.layer))
        if not n:
            return 0
        self.takes = [t for t in self.takes if id(t) not in gone]
        for hl in touched:
            for k in [k for k in self.table._dev if k[0] == hl]:
                self.table._dev.pop(k, None)
            by = self.table.by.get(hl, {})
            for pl in [pl for pl, lut in by.items() if not bool((lut >= 0).any())]:
                by.pop(pl, None)
            rest = [(int(t.pool_layer), int(t.own_expert), int(t.pool_row)) for t in self.takes if int(t.layer) == hl]
            if rest and by and hl in self._chk:
                self._chk[hl] = tuple(np.asarray(rest, np.int64).T)
            else:
                self._chk.pop(hl, None)
                self.table.by.pop(hl, None)
        self.forgotten = int(getattr(self, "forgotten", 0)) + n
        logger.info("%s 5090 pool: %d taken expert(s) of layer(s) %s leave the pool (%s) -- they are streamed like the others, the rest of their layers stays "
                    "(%d expert(s) in %d layer(s) left; formhp-pf2b-foreignrows-1125 (216b))", MARK, n, sorted(touched), why, len(self.takes), len(self.table.by))
        return n

    def has(self, layer: int) -> Any:
        return self.table.has(int(layer)) if self.live(int(layer)) else np.zeros(self.n_experts, bool)

    def luts(self, layer: int, device: Any) -> List[Tuple[int, Any]]:
        return self.table.luts(int(layer), device)

    def warm(self, device: Any) -> int:
        """The look-up tables on the card NOW (the placement: nothing of the episode is queued yet) -- a first use inside a pass would be a host ->
        device copy that waits for the stream. -> tables."""
        return sum(len(self.table.luts(int(l), device)) for l in list(self.table.by))

    def line(self) -> str:
        pairs = sum(len(v) for v in self.table.by.values())
        by_card: Dict[int, int] = {}
        for t in self.takes:
            by_card[int(t.card)] = by_card.get(int(t.card), 0) + 1
        return (f"experts={len(self.takes)} ({len(self.takes) * 2.6367 / 1024.0:.1f} GiB) from " + " ".join(f"card{c}={n}" for c, n in sorted(by_card.items()))
                + f" in {len(self.table.by) + len(self.dropped)} of its layers, {pairs} (layer, pool layer) pair(s); calls={self.stats['calls']} "
                f"tier_calls={self.stats['tier_calls']} dropped_layers={len(self.dropped)} ({sum(self.dropped.values())} experts)")


class LayerSwap:
    """One episode's placement. ``by_card`` = {rank: stage layers}; ``ing`` = formhp_pf2b_swapbuild's ingredients (lanes, control, live_map, tiers,
    seat_of, host_blocks, driver, model, host_tier); the hooks below are what tests replace.

    ``state``: "idle" (built, nothing written -- the cascade and the END guard see no swap) -> "active" (placed) -> "unlend" (rows back, the ROWS RETURN
    is out) -> "idle"."""

    def __init__(self, by_card: Mapping[int, Sequence[int]], ing: Mapping[str, Any], *, episode: int = 0, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.perf_counter):
        self.by_card = {int(c): sorted(int(l) for l in ls) for c, ls in by_card.items()}
        self.ing, self.episode, self.sleep, self.clk = ing, int(episode), sleep, clock
        self.plan = _Plan()
        self.state = "idle"
        self.placed = False
        self.out = False                 # rows overwritten and not put back
        #: (141) asked FIRST by :meth:`back` while rows are out: the executor's wait for the stage cards' STOP after an abort inside a pass
        self.before_back: Any = None
        #: formhp-pf2b-v100home-early-1126 (252) asked BESIDE the put-back's ring fill (before it and at its pumps, never while the 3080 <-> 3080 exchange
        #: uses the record channel): the executor's step of the V100 residents' way home. Never waits, never raises.
        self.side_step: Any = None
        self.lent = False
        self.committed = {"moved": False, "intra": False, "lent": False}
        self.v100_jobs: List[Any] = []
        #: (146) {rank: stage layers} of the V100 stage cards of this episode (they place their own pool: nothing of them is planned here)
        self.v100_stages: Dict[int, List[int]] = {}
        self.ops: Any = None
        self.srcs: Mapping[str, Any] = {}
        self.clock: Dict[str, Any] = {"expert_moves": 0, "streamed": 0, "intra_moves": 0, "dense_puts": 0, "dense_bytes": 0, "steps": 0, "commit_waits": 0}
        self.on_returned: Optional[Callable[[], None]] = None
        #: formhp-pf2b-xput-1123: {source card: its XPUT of the placement was acked} -- only what really came card -> card goes back card -> card
        self.peer_done: Dict[int, bool] = {}
        self.peer_why: str = ""
        #: formhp-pf2b-epbuf-1123 (70): the episode buffer (set by the executor: ``epbuf_fn() -> EpBuf | None``, ``epbuf_release()``); ``saved`` = the cards
        #: whose displaced rows lie in it (their save was acked) -- only those are loaded back from it
        self.epbuf_fn: Optional[Callable[[], Any]] = None
        self.epbuf_release: Optional[Callable[[], None]] = None
        self.saved: Dict[int, bool] = {}
        self._eb: Any = None
        #: formhp-pf2b-hosttake-1124 (128): what the 5090 took card -> card and has not given back yet (formhp_pf2b_lbpool.HostTake); its pool of the
        #: episode (the 5090's sender computes with it); the 5090's stage layers (formhp_pf2b_lbswap.build: the plan's; None = every layer that is no
        #: stage layer of a partner card)
        self.host_taken: List[Any] = []
        self.host_pool: Optional[HostPool] = None
        self.host_layers: Optional[List[int]] = None
        self.take_why: str = ""
        #: (128b) the exact-scale sidecars of the 5090 rows that carry a taken expert: (pool layer, sidecar name) -> {row: the row's own value}
        self._side_saved: Dict[Tuple[int, str], Dict[int, float]] = {}
        #: (131) the placement's first half is done (lend, 3080 <-> 3080, dense); its clock for the SWITCH line
        self.begun = False
        self._pm: Dict[str, float] = {}

    # -- PlaceSwap's surface ------------------------------------------------------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return True          # the executor's "swap" phase: nothing is written before the ARM (``place``), there is nothing to wait for

    def dense_peer_src(self) -> Dict[str, Any]:
        return {}            # the 5090's dense reload reads its host mirror: the stage cards' copies are overwritten by the put-back

    def step(self) -> bool:
        self.clock["steps"] += 1
        if self.state == "unlend":
            self._unlend_step()
        return self.state != "idle"

    def request_begin(self, dense_src: Mapping[str, Any]) -> None:
        self.srcs = dense_src

    def request_end(self) -> None:
        """The episode is over (or never began): every overwritten row gets its own expert back NOW, then the lent layers return at the events."""
        if self.out:
            self.back("episode end")
        self._stream_release()       # (86) idempotent: a placement that failed before the rows were out holds nothing; ``back`` released the rest
        if self.lent and self.state != "unlend":
            self.state = "unlend"
            if self not in RETURNING:
                RETURNING.append(self)      # (38) no forward of today's path until the cards took their layers back (ensure_back waits, then raises)
            self._unlend_step()
        elif not self.lent:
            self._idle()

    # -- the plan (at the placement: the tables of THIS moment) ----------------------------------------------------------------------------------
    def _plan_now(self) -> None:
        from flliper.srt import formhp_pf2b_swapbuild as SB
        from flliper.srt import formhp_pf2b_xfer as X

        ing = self.ing
        lanes, live_map = ing["lanes"], ing["live_map"]
        tiers, seat_of = ing["tiers"], ing["seat_of"]
        host_tier = int(ing.get("host_tier", 0))
        driver = ing.get("driver")
        arenas = ing["arenas_fn"](sorted(self.by_card)) if ing.get("arenas_fn") else SB.arenas_from_lanes(lanes, live_map, tiers, seat_of,
                                                                                                        sorted(self.by_card))
        tabs = live_map.host_tables()
        T, SL = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in tabs[:2])
        heat = getattr(driver, "heat", None) if driver is not None else None
        heat = None if heat is None else np.asarray(heat, np.float64)
        need, srcs = ing["dense_need_fn"](self.by_card) if ing.get("dense_need_fn") else SB.dense_need(ing["model"], self.by_card)
        if not self.srcs:
            self.srcs = srcs
        p2p_ok = callable(getattr(lanes, "write_cross", None)) and bool(ing.get("host_blocks"))
        cards: List[LB.CardPool] = []
        dense: List[Any] = []
        rows_rec: Dict[int, Tuple[int, Dict[int, int], Dict[int, int]]] = {}
        peer_ok, self.peer_why = self._peer_path()
        card_of_tier = {int(a.tier): int(a.card) for a in arenas}
        slots_of_card = {int(a.card): a.slot_of for a in arenas}
        snap_cards: List[Dict[str, Any]] = []      # (86) what plan_card is given, per card: the snapshot's part (formhp_pf2b_snapshot)
        for ar in sorted(arenas, key=lambda a: a.card):
            psrc: Dict[Tuple[int, int], Tuple[int, int]] = {}
            if peer_ok:   # the experts of this card's stage layers that another STAGE card holds: (that card, its row)
                for l in self.by_card[int(ar.card)]:
                    for e in np.flatnonzero(T[int(l)] != int(ar.tier)).tolist():
                        c2 = card_of_tier.get(int(T[int(l), e]))
                        r2 = slots_of_card[c2].get((int(l), int(e))) if c2 is not None and c2 != int(ar.card) else None
                        if r2 is not None:
                            psrc[(int(l), int(e))] = (int(c2), int(r2))
            peer_layers = [int(l) for c2, ls in self.by_card.items() if int(c2) != int(ar.card) for l in ls] if peer_ok else []
            slots = {int(l): max(int(g.slots) for g in fs.values()) for l, fs in ar.fields.items() if fs}
            row_b = max(1, max(sum(int(g.per) for g in fs.values()) for fs in ar.fields.values() if fs))
            dn = sum(int(n) for _k, n in need.get(int(ar.card), ()))
            # dense tensors sit in ONE field's tail each (contiguous bytes): the rows they take are counted per field, not per row -- 2 x the plain quotient
            # covers the fields a dense row leaves unused; the working memory is counted in whole rows
            # (214) + what the blocks running behind the host's hand-overs keep live here until they are collected (0 with two stage cards)
            # (463) + what THIS card's pools need beyond the depth the fixed figure covers (its QSA layers x the episode's token rows; work_extra_mib)
            _wx, _wx_how = work_extra_mib(self.by_card[int(ar.card)], getattr(self, "episode_shape", None))
            work_all = float(work_mib()) + float(chain_work_mib(len(self.by_card) + len(getattr(self, "v100_stages", None) or {}))) + float(_wx)
            min_rows = int(-(-2 * dn // row_b)) + int(-(-int(work_all * (1 << 20)) // row_b))
            if _wx > 0.0 or "fixed figure" in _wx_how:
                logger.info("%s episode=%d WORK card=%d: %.0f MiB of working memory = %.0f fixed + %.0f chain + %.0f for the depth (%s) -> %d rows held "
                            "free for the stage beside %d for its dense views (%s=0 = the fixed figure at every depth; formhp-pf2b-workdepth-1202)", MARK,
                            self.episode, int(ar.card), work_all, float(work_mib()), work_all - float(work_mib()) - float(_wx), float(_wx), _wx_how,
                            int(-(-int(work_all * (1 << 20)) // row_b)), int(-(-2 * dn // row_b)), WORK_DEPTH_ENV)
            snap_cards.append({"card": int(ar.card), "tier": int(ar.tier), "slots": dict(slots), "slot_of": dict(ar.slot_of), "row_b": int(row_b),
                               "stage_layers": [int(l) for l in self.by_card[int(ar.card)]], "dense_bytes": int(dn), "min_rows": int(min_rows),
                               "work_mib": float(work_all), "work_extra_mib": float(_wx), "peer_src": dict(psrc), "peer_layers": list(peer_layers),
                               "p2p": bool(p2p_ok)})
            cp = LB.plan_card(int(ar.card), int(ar.tier), slots, ar.slot_of, self.by_card[int(ar.card)], T, SL, heat, host_tier=host_tier,
                              lend_min_rows=min_rows, p2p=p2p_ok, stream=stage_stream_on(), stream_block=stage_stream_block(),
                              stream_work_rows=int(-(-int(stage_stream_work_mib() * (1 << 20)) // row_b)) if LB.stage_group() > 1 else 0,
                              **({"peer_src": psrc, "peer_layers": peer_layers} if peer_ok else {}))
            lent_arena = X.CardArena(card=ar.card, tier=ar.tier, fields={l: ar.fields[l] for l in sorted(cp.lent)}, slot_of={})
            try:
                xp = X.plan_xfer([lent_arena], np.zeros(T.shape, np.float64), {int(ar.card): need.get(int(ar.card), [])}, {int(l): [] for l in cp.lent},
                                 host_tier=host_tier,
                                 align=int(ing.get("dense_align", 256)))
            except X.XferRefused as exc:
                raise LB.PoolRefused(f"{MARK}: card {ar.card}: the dense weights of its {len(cp.stage_layers)} stage layers ({dn >> 20} MiB) do not "
                                     f"fit the {len(cp.lent)} lent layers: {exc}") from exc
            dense += list(xp.dense)
            drows = xp.dense_rows([lent_arena])
            rows_rec[int(ar.card)] = (int(ar.tier), {int(l): 0 for l in cp.lent}, {int(l): int(drows.get((ar.card, l), 0)) for l in cp.lent})
            cards.append(cp)
        try:
            from flliper.srt import formhp_pf2b_snapshot as _snap

            _snap.note_plan(int(self.episode), T, SL, heat, self.by_card, snap_cards, host_tier=host_tier)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        self.plan = _Plan(dense=dense, cards=cards)
        self.rows_rec = rows_rec
        self._epbuf_plan(peer_ok)
        try:   # (61) an instrument for plan steps 4 / 5 (the swap card <-> card): WHERE the experts of each stage card's layers lie when the episode is planned
            logger.info("%s episode=%d WHERE %s (the tier that holds each expert of a stage card's layers at the plan: what a swap card <-> card could move "
                        "without the form ring -- formhp-pf2b-where-1123)", MARK, self.episode, where_line(T, {int(c): list(ls) for c, ls in self.by_card.items()},
                                                                                                      {int(a.card): int(a.tier) for a in arenas}))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.info("%s episode=%d WHERE unreadable (%s: %s)", MARK, self.episode, type(exc).__name__, str(exc)[:100])
        self.clock.update(expert_moves=sum(len(c.pool) for c in cards), dense_puts=len(dense), dense_bytes=self.plan.dense_bytes)
        missing = [d.key for d in dense if d.key not in self.srcs]
        if missing:
            raise LayerSwapRefused(f"{MARK}: no source tensor for {missing[:4]}")

    def _ops(self) -> Any:
        if self.ops is None:
            from flliper.srt import formhp_pf2b_xfer as X

            ing = self.ing
            driver = ing.get("driver")
            self.ops = ing["ops_fn"]() if ing.get("ops_fn") else X.DeviceXferOps(
                lanes=ing["lanes"], control=ing["control"], live_map=ing["live_map"], seat_of={int(r): int(ing["seat_of"][r]) for r in self.by_card},
                host_blocks=ing["host_blocks"], scratch_rows={}, at_boundary=lambda: True,
                cascade_idle=(lambda: driver is None or getattr(driver, "state", None) == getattr(driver, "IDLE", None)),
                release=None, plan=None, arenas=(), driver=driver, rows_api=ing.get("rows_api"))
        return self.ops

    def _lender(self) -> Any:
        from flliper.srt import formhp_pf2b_xfer as X

        ops = self._ops()
        if getattr(ops, "lender", None) is None or getattr(ops.lender, "rows", None) != self.rows_rec:
            ld = X.RowsLender.for_rows(control=self.ing["control"], live_map=self.ing["live_map"], rows=self.rows_rec, driver=self.ing.get("driver"),
                                       ready=ops.commit_ready, rows_api=self.ing.get("rows_api"))
            ld.lend_op = ld.api.OP_LEND          # PF2b's lend (the stage's pool only), not the peer room of the normal rounds
            ld.layerbound = True                 # the lent rows carry live experts on purpose (formhp_peer_rows.apply reads the mark)
            ops.lender = ld
        return ops.lender

    def _wait(self, fn: Callable[[], Optional[bool]], what: str, t_end: float) -> bool:
        """Poll ``fn`` (None = not yet) until it answers or the deadline passed (TimeoutError by name)."""
        ring_s, t_ring = return_ring_ms() / 1e3, None
        while True:
            r = fn()
            if r is not None:
                return bool(r)
            now = self.clk()
            if now > t_end:
                raise TimeoutError(f"{MARK} episode={self.episode}: {what} not answered within {place_deadline_s():.0f} s")
            if t_ring is None:
                t_ring = now
            elif ring_s > 0.0 and now - t_ring >= ring_s:
                t_ring = now
                _ctrl_again()              # (348) a card blocked in the host's IDLE looks again (sent only while the state is IDLE)
                self.clock["ctrl_again"] = int(self.clock.get("ctrl_again", 0)) + 1
            self.clock["commit_waits"] += 1
            self.sleep(0.0005)

    # -- formhp-pf2b-epbuf-1123 (70): the displaced rows into pinned RAM and back --------------------------------------------------------------
    def _epbuf_plan(self, peer_ok: bool) -> None:
        """Every row the placement overwrites or lends whose own expert no stage card takes over gets a record of the episode buffer (when one stands):
        the rows of the 5090's layers always; the rows of another stage card's layers only without the pair path (with it their experts travel card ->
        card). Nothing is written here."""
        self._eb, self.saved = None, {}
        fn = getattr(self, "epbuf_fn", None) or self.ing.get("epbuf_fn")
        eb = fn() if callable(fn) else None
        if eb is None:
            if callable(fn):
                logger.info("%s episode=%d the episode buffer is not ready at the placement: the displaced rows come back from the form ring", MARK, self.episode)
            return
        for c in self.plan.cards:
            other = {int(l) for c2, ls in self.by_card.items() if int(c2) != int(c.card) for l in ls} if peer_ok else set()
            items = [(int(l), int(r), int(e)) for l, e, _l, r in c.back if int(l) not in other]
            if items and eb.assign(int(c.card), items) is None:
                logger.info("%s episode=%d card=%d: the episode buffer has no room for its %d displaced rows (%d of %d records used) -- they come back from "
                            "the form ring", MARK, self.episode, c.card, len(items), eb.next, eb.n)
        self._eb = eb

    def _epbuf_move(self, save: bool, t_end: float) -> Tuple[Dict[int, bool], int]:
        """Every stage card's SAVE (rows -> its records) or LOAD (records -> rows) as ROWS XPUT runs with the buffer's seat word. -> ({card: done}, rows)."""
        from flliper.srt import formhp_pf2b_epbuf as EB

        eb = self._eb
        res: Dict[int, bool] = {}
        n = 0
        if eb is None or not eb.alive:
            return res, 0
        head = [(0, 0, EB.SEAT_META, 0, int(eb.token))]
        for c in self.plan.cards:
            rows = eb.rows.get(int(c.card))
            if not rows or (not save and not self.saved.get(int(c.card))):
                continue
            seat = EB.SEAT_SAVE if save else EB.SEAT_LOAD
            ok = self._xput_send(int(c.card), int(c.tier), [(l, r, seat, 0, rec) for l, r, rec in rows], f"episode buffer {'save' if save else 'load'}", t_end,
                                 head=head)
            res[int(c.card)] = ok
            if ok:
                n += len(rows)
        return res, n

    # -- formhp-pf2b-xput-1123: the exchange card <-> card between the stage cards ------------------------------------------------------------
    def _rows_api(self) -> Any:
        api = self.ing.get("rows_api")
        if api is None:
            from flliper.srt import formhp_peer_rows as api
        return api

    def _peer_path(self) -> Tuple[bool, str]:
        """(the stage cards can write each other's rows, why not): the switch, more than one stage card, the lanes' boot verdict for every stage seat
        (``DirectLanes.peer_seats``, formhp-p2ppeers-1123), and a ROWS api that knows the XPUT."""
        if not peer_swap_on():
            return False, f"{PEER_SWAP_ENV}=0"
        if len(self.by_card) < 2:
            return False, "one stage card"
        if not callable(getattr(self._rows_api(), "host_send_xput", None)):
            return False, "the ROWS api has no XPUT"
        lanes = self.ing["lanes"]
        have = set(int(x) for x in (getattr(lanes, "peer_seats", None) or ()))
        need = {int(self.ing["seat_of"][int(c)]) for c in self.by_card}
        if not need <= have:
            return False, f"no 3080 <-> 3080 path for seat(s) {sorted(need - have)} ({getattr(lanes, 'peer_why', '') or 'not probed'})"
        return True, ""

    def _xput_items(self, phase: str) -> Dict[int, List[Tuple[int, int, int, int, int]]]:
        """{writing card: [(src_layer, src_row, dst_seat, dst_layer, dst_row)]}. ``place``: the holder writes the expert into its pool row on the stage card;
        ``back``: the stage card writes it back into the holder's own row (only for holders whose placement XPUT was acked)."""
        seat_of = self.ing["seat_of"]
        out: Dict[int, List[Tuple[int, int, int, int, int]]] = {}
        for c in self.plan.cards:
            for l, _e, pl, r, sc, sr in getattr(c, "peer", ()) or ():
                if phase == "place":
                    out.setdefault(int(sc), []).append((int(l), int(sr), int(seat_of[int(c.card)]), int(pl), int(r)))
                elif self.peer_done.get(int(sc)):
                    out.setdefault(int(c.card), []).append((int(pl), int(r), int(seat_of[int(sc)]), int(l), int(sr)))
        return out

    def _xput(self, phase: str, t_end: float) -> Tuple[Dict[int, bool], int]:
        """Every writing card's ROWS XPUT, one record after the other (the channel's one-record rule), each waited to its ack. -> ({card: written}, experts
        written). A card whose record was refused or not answered counts as NOT written -- its rows are filled / restored from the ring by the caller."""
        tier_of = {int(c.card): int(c.tier) for c in self.plan.cards}
        res: Dict[int, bool] = {}
        n_done = 0
        for card, items in sorted(self._xput_items(phase).items()):
            ok = self._xput_send(int(card), tier_of[int(card)], items, f"3080 <-> 3080 write ({phase})", t_end)
            res[int(card)] = bool(ok)
            if ok:
                n_done += len(items)
        return res, n_done

    def _xput_send(self, card: int, tier: int, items: Sequence[Tuple[int, int, int, int, int]], what: str, t_end: float,
                   head: Sequence[Tuple[int, int, int, int, int]] = ()) -> bool:
        """``items`` (src_layer, src_row, dst_seat, dst_layer, dst_row) of ONE card as ROWS XPUT records (runs, at most XPUT_CELLS cells a record, ``head``
        first in every record), each waited to its ack. -> True when every record was acked; False = treat every row of ``items`` as NOT written."""
        api = self._rows_api()
        ops = self._ops()
        runs = api.xput_runs_of(items)
        hd = api.xput_runs_of(head) if head else []
        room = max(1, XPUT_CELLS - len(hd))
        ok = True
        for a in range(0, len(runs), room):
            part = hd + runs[a: a + room]
            job: List[int] = []

            def step(part=part, job=job) -> Optional[bool]:
                if not job:
                    if ops.commit_ready():
                        return None
                    refused, j = api.host_send_xput(self.ing["control"], self.ing["live_map"], int(tier), part)
                    if not refused:
                        job.append(int(j))
                    return None
                return api.host_result(self.ing["control"], job[0], int(tier), api.OP_XPUT, driver=self.ing.get("driver"), card=int(card))

            try:
                ok = self._wait(step, f"ROWS XPUT ({what}) of card {card}", t_end)
            except TimeoutError as exc:
                ok = False
                logger.warning("%s episode=%d: %s", MARK, self.episode, exc)
            if not ok:
                break
        if not ok:
            logger.warning("%s episode=%d: the %s of card %d (%d rows) was NOT done -- these rows come from the ring instead", MARK, self.episode, what, card,
                           len(items))
        return bool(ok)

    # -- the placement ---------------------------------------------------------------------------------------------------------------------------
    def place_ready(self) -> Optional[str]:
        """None = the control channel can take the ROWS record NOW (a boundary, the cascade idle, the previous record acked); else why not -- the caller asks again
        at its next event instead of blocking the scheduler thread on something only that thread can move (a cascade job in flight)."""
        try:
            return self._ops().commit_ready()
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    def place(self) -> None:
        """The point of no return, ONE blocking act on the scheduler thread (no forward of today's path may run between the first overwritten row and
        the put-back). Raises by name; whatever was written before the failure is put back before the exception leaves. (131) two halves --
        :meth:`place_begin` and :meth:`place_finish` -- so that the ARM can go out between them."""
        self.place_begin()
        self.place_finish()

    def arm_early_ok(self) -> bool:
        """(131) after :meth:`place_begin`: may the ARM go out before :meth:`place_finish`? Not with a stage card that lands experts itself (its
        stream table carries the ring offsets ``_stream_hold`` takes behind the fill)."""
        return bool(self.begun and not self.placed and arm_early_on() and not any(getattr(c, "stream", None) for c in self.plan.cards))

    def place_begin(self) -> None:
        """The first half: the plan, the ROWS LEND, (the episode buffer's save), the stage cards among each other, the dense write.

        formhp-auditrows-1126 (278): from here to the put-back's end rows of the tier map carry ANOTHER expert than the map names
        (:func:`rows_foreign`); a background reader of live homes (the live audit) stops, a pick of it in flight ends first."""
        if self.placed or self.begun:
            return
        _PLACING["n"] += 1
        _PLACING["gen"] += 1
        try:
            _readers_clear(int(self.episode))
            self._place_begin_rows()
        finally:
            _PLACING["n"] -= 1

    def _place_begin_rows(self) -> None:
        t0 = self.clk()
        t_end = t0 + place_deadline_s()
        self._plan_now()
        for c in self.plan.cards:
            logger.info("%s", c.line())
        ld = self._lender()
        marks: Dict[str, float] = {"t0": t0, "t_end": t_end}
        self._pm = marks
        try:
            self._v100_yield_go()        # (246) from here no forward of today's path runs until the put-back: the V100 tails' residents yield NOW

            def lend() -> Optional[bool]:
                ld.lend()
                return ld.lend_result()

            try:
                ok = self._wait(lend, "ROWS LEND", min(t_end, t0 + LEND_WAIT_S))
            except TimeoutError:
                if getattr(ld, "out", None) is not None:
                    # a LEND record is out and unanswered: the card may still apply it -- the swap keeps asking at the events and returns what was lent
                    self.lent = self.committed["lent"] = True
                    self._late_lend = True
                raise
            if not ok:
                raise LayerSwapRefused(f"{MARK} episode={self.episode}: ROWS LEND refused: {getattr(ld, 'why', '') or 'NACK'}")
            self.lent = self.committed["lent"] = True
            marks["lend"] = self.clk()
            self.out = True
            if self not in OUT:
                OUT.append(self)
            # formhp-pf2b-epbuf-1123 (70): BEFORE anything is written into a stage card's rows, the rows it gives up go into the episode buffer (its own link,
            # D2H). A card whose save was acked is published: the 5090's stream takes these experts out of pinned RAM, the end loads them back from there.
            n_saved = 0
            if self._eb is not None:
                done, n_saved = self._epbuf_move(True, t_end)
                for c in self.plan.cards:
                    if done.get(int(c.card)):
                        self.saved[int(c.card)] = True
                        self._eb.publish(int(c.card))
                    else:
                        self._eb.forget(int(c.card))
            marks["save"] = self.clk()
            marks["n_saved"] = float(n_saved)
            # formhp-pf2b-xput-1123: first the stage cards among each other -- every holder writes what the other needs BEFORE anything is written into its
            # own rows (its sources are rows of the other's stage layers; its destinations rows of the 5090's layers: no row is both)
            for c in self.plan.cards:
                c._peer_rest = []
            self.peer_done, _n = self._xput("place", t_end) if any(getattr(c, "peer", None) for c in self.plan.cards) else ({}, 0)
            for c in self.plan.cards:
                c._peer_rest = [(l, e, pl, r) for l, e, pl, r, sc, _sr in (getattr(c, "peer", ()) or ()) if not self.peer_done.get(int(sc))]
            marks["peer"] = self.clk()
            # (131) the dense write BEHIND the stage cards' own writes (their sources lie in the layers it goes into) and before everything else:
            # the stage's build reads these bytes, no expert row
            ops = self._ops()
            tk = ops.start_dense(self.plan.dense, self.srcs)
            self._wait(lambda: True if ops.done(tk) else None, "the dense write", t_end)
            marks["dense"] = self.clk()
        except BaseException:
            try:
                self.request_end()
            except Exception:  # noqa: BLE001 -- the first error is the one to name
                logger.error("%s episode=%d: the put-back after a failed placement raised too", MARK, self.episode, exc_info=True)
            raise
        self.begun = True

    def place_finish(self) -> None:
        """The second half: the 5090's card -> card writes, what it takes in exchange ((128)), the ring fill. With (131) the stage cards build
        their stage meanwhile."""
        if self.placed:
            return
        if not self.begun:
            raise LayerSwapRefused(f"{MARK} episode={self.episode}: the placement's second half without its first")
        marks = self._pm
        t0, t_end = marks["t0"], marks["t_end"]
        marks["rest"] = self.clk()
        try:
            self._fill_p2p()
            marks["p2p"] = self.clk()
            # formhp-pf2b-hosttake-1124 (128): the exchange's other half -- the rows the 5090 has just written out take experts of ITS layers from the
            # stage cards' rows the ring fill overwrites next (after the card -> card writes: the rows are free; before the fill: the sources intact)
            self._host_take()
            marks["take"] = self.clk()
            self._fill_ring([(c, c.ring + getattr(c, "_p2p_rest", []) + getattr(c, "_peer_rest", [])) for c in self.plan.cards], "FILL", t_end)
            self._stream_hold()          # (86) the experts the stage cards land themselves: their ring slots are held from here to the put-back
            marks["ring"] = self.clk()
        except BaseException:
            try:
                self.request_end()
            except Exception:  # noqa: BLE001 -- the first error is the one to name
                logger.error("%s episode=%d: the put-back after a failed placement raised too", MARK, self.episode, exc_info=True)
            raise
        self.placed = True
        self.state = "active"
        _listen()
        ms = (self.clk() - t0) * 1e3
        gap = (marks["rest"] - marks["dense"]) * 1e3
        n_saved = int(marks.get("n_saved", 0))
        STATS["placed"] += 1
        STATS["place_ms"] += ms
        self.clock["place_ms"] = round(ms, 1)
        n_p2p = sum(len(c.p2p) - len(getattr(c, "_p2p_rest", [])) for c in self.plan.cards)
        n_peer = sum(len(getattr(c, "peer", ()) or ()) - len(getattr(c, "_peer_rest", [])) for c in self.plan.cards)
        n_ring = sum(len(c.ring) + len(getattr(c, "_p2p_rest", [])) + len(getattr(c, "_peer_rest", [])) for c in self.plan.cards)
        self.clock.update(peer_moves=n_peer, ring_moves=n_ring, saved_rows=n_saved)
        logger.info("%s SWITCH place episode=%d cards=%s experts=%d (card->card %d, 3080<->3080 %d, ring %d) dense_mib=%.0f place_ms=%.1f [lend %.1f | "
                    "save %.1f (%d rows -> RAM) | 3080<->3080 %.1f | card->card %.1f | ring %.1f | dense %.1f]%s -- no table changed; the rows' own experts come "
                    "back at the episode's end%s", MARK, self.episode, sorted(self.by_card), n_p2p + n_peer + n_ring, n_p2p, n_peer, n_ring,
                    self.plan.dense_bytes / float(1 << 20), ms, (marks["lend"] - t0) * 1e3, (marks["save"] - marks["lend"]) * 1e3, n_saved,
                    (marks["peer"] - marks["save"]) * 1e3, (marks["p2p"] - marks["rest"]) * 1e3,
                    (marks["ring"] - marks["take"]) * 1e3, (marks["dense"] - marks["peer"]) * 1e3,
                    f" (no 3080<->3080: {self.peer_why})" if self.peer_why else "",
                    f" | the ARM went out between the dense write and the card->card writes ({gap:.1f} ms): the stage cards built their stage "
                    f"beside the last {(self.clk() - marks['rest']) * 1e3:.1f} ms of the placement (formhp-pf2b-armearly-1124)" if gap > 0.5 else "")
        logger.info("%s SWITCH take episode=%d the 5090 took %d expert(s) of its own layers card -> card in %.1f ms%s%s (the rows it wrote to the stage "
                    "cards carry them for the episode; back the same way at its end; %s=0 = the 5090 only gives; formhp-pf2b-hosttake-1124)", MARK,
                    self.episode, len(self.host_taken), (marks["take"] - marks["p2p"]) * 1e3,
                    f": {self.host_pool.line()}" if self.host_pool is not None else "", f" -- {self.take_why}" if self.take_why else "", HOST_TAKE_ENV)

    # (128b) the 5090's blocks carry fp32 exact-scale sidecars per row (MarlinExpertBlock.gs13_f32 / gs2_f32; a finite entry is "the exact scale",
    # NaN = "none: the processed field" -- nvfp4_expert_layouts.global_scale_exact_or_marlin); a 3080's born arena carries none
    # (formhp_swap_direct.born_layout: w13 / w2 / s13 / s2 / gs13 / gs2), so a cross read leaves the 5090 row's sidecar as it is: the OWN
    # expert's exact scale beside a FOREIGN expert's fields. The Marlin call reads the field, never the sidecar -- but every conversion of
    # the row would take the wrong scale. While a row carries a taken expert its sidecars say "none"; its own values come back with its own expert.
    def _side_hold(self, takes: Sequence[Any]) -> None:
        import torch

        from flliper.srt.layers.moe.formhp_swap_direct import SIDECARS

        hb = self.ing.get("host_blocks") or {}
        by: Dict[int, List[int]] = {}
        for t in takes:
            by.setdefault(int(t.pool_layer), []).append(int(t.pool_row))
        with torch.no_grad():
            for pl, rows in by.items():
                for name in SIDECARS:
                    side = getattr(hb.get(pl), name, None)
                    if side is None:
                        continue
                    flat = side.reshape(-1)
                    idx = torch.as_tensor(rows, dtype=torch.long, device=flat.device)
                    vals = flat[idx].to(torch.float32).cpu().tolist()     # the placement's blocking act: nothing of the episode is queued yet
                    self._side_saved.setdefault((pl, name), {}).update(zip(rows, vals))
                    flat[idx] = float("nan")

    def _side_home(self, takes: Sequence[Any], forget_only: bool = False) -> None:
        """The rows' own sidecar values back (``forget_only``: the row is not the swap's any more -- a room lend took it; whatever lands there next
        writes its own sidecar, "none" stays until then)."""
        import torch

        from flliper.srt.layers.moe.formhp_swap_direct import SIDECARS

        hb = self.ing.get("host_blocks") or {}
        by: Dict[int, List[int]] = {}
        for t in takes:
            by.setdefault(int(t.pool_layer), []).append(int(t.pool_row))
        with torch.no_grad():
            for pl, rows in by.items():
                for name in SIDECARS:
                    saved = self._side_saved.get((pl, name))
                    if not saved:
                        continue
                    rs = [r for r in rows if r in saved]
                    vals = [saved.pop(r) for r in rs]
                    side = getattr(hb.get(pl), name, None)
                    if forget_only or side is None or not rs:
                        continue
                    flat = side.reshape(-1)
                    flat[torch.as_tensor(rs, dtype=torch.long, device=flat.device)] = torch.tensor(vals, dtype=flat.dtype, device=flat.device)

    def _host_take(self) -> int:
        """formhp-pf2b-hosttake-1124 (128): read what formhp_pf2b_lbpool.plan_host_take names, card by card, in jobs of ``P2P_JOB``. A job the lanes do
        not take ends that card's takes (nothing was read by it); whatever WAS read stands in ``host_taken`` -- the put-back gives it back. -> experts."""
        self.host_taken, self.host_pool, self.take_why = [], None, ""
        if not host_take_on():
            self.take_why = f"{HOST_TAKE_ENV}=0"
            return 0
        lanes, hb = self.ing["lanes"], self.ing.get("host_blocks")
        if not (callable(getattr(lanes, "read_cross", None)) and callable(getattr(lanes, "write_cross", None)) and hb):
            self.take_why = "no direct lanes 3080 -> 5090 on this boot (read_cross)"
            return 0
        tabs = self.ing["live_map"].host_tables()
        T = np.asarray(tabs[0].cpu() if hasattr(tabs[0], "cpu") else tabs[0])
        stage = {int(l) for ls in self.by_card.values() for l in ls}
        hosts = [int(l) for l in (self.host_layers if self.host_layers is not None else range(int(T.shape[0]))) if int(l) not in stage]
        written = {}
        for c in self.plan.cards:
            rest = {(int(l), int(e)) for l, e, _pl, _r in getattr(c, "_p2p_rest", ())}
            written[int(c.card)] = [it for it in c.p2p if (int(it[0]), int(it[1])) not in rest]
        takes = LB.plan_host_take(self.plan.cards, hosts, written=written)
        if not takes:
            self.take_why = "no row of the 5090 came free card -> card, or no stage card row of its layers is on offer"
            return 0
        seat_of = self.ing["seat_of"]
        by_card: Dict[int, List[Any]] = {}
        for t in takes:
            by_card.setdefault(int(t.card), []).append(t)
        for card in sorted(by_card):
            ts = by_card[card]
            for a in range(0, len(ts), P2P_JOB):
                part = ts[a: a + P2P_JOB]
                self._side_hold(part)
                self._foreign_publish(part)        # (216) named BEFORE the first byte lands in them: no copy of the room reads them under the tables' name
                moved = lanes.read_cross(int(seat_of[int(card)]), 0, [(t.layer, t.expert, t.row, t.pool_layer, t.pool_row) for t in part], hb)
                if moved is None:
                    self._side_home(part)          # nothing was read: the rows carry their own experts, with their own exact scales
                    self._foreign_publish()
                    self.take_why = f"card {card}: the direct lanes did not take a read after {a} of its {len(ts)} experts -- the rest is streamed"
                    break
                self.host_taken += part
        if self.host_taken:
            self.host_pool = HostPool(self.host_taken, int(T.shape[1]), int(self.ing.get("host_tier", 0)), self.ing["live_map"].host_tables)
            try:   # the tables on the card before the episode's first pass (no copy that waits for the stream inside a pass)
                from flliper.srt.layers.moe.formhp_swap_direct import _fields

                self.host_pool.warm(getattr(next(iter(hb.values())), _fields()[0]).device)
            except Exception:  # noqa: BLE001 -- a block without that field (a test's stand-in): the tables go to the card at their first use
                pass
        self.clock["host_taken"] = len(self.host_taken)
        return len(self.host_taken)

    def _foreign_publish(self, extra: Sequence[Any] = ()) -> None:
        """formhp-pf2b-foreignrows-1125 (216): the 5090 rows that carry a taken expert NOW (``host_taken`` + ``extra``: a job about to be read) -- named to the arena's copies
        (formhp_kv_elastic._FOREIGN: a grow's move / convert, the copy-down thread, the standby prestage), with the way home. Never raises."""
        try:
            from flliper.srt import formhp_kv_elastic as _ke

            rows: Dict[int, set] = {}
            for t in list(self.host_taken) + list(extra):
                rows.setdefault(int(t.pool_layer), set()).add(int(t.pool_row))
            _ke.foreign_rows_set(self, rows, self.host_rows_home)
        except Exception:  # noqa: BLE001 -- no arena module (a test's stand-in): nothing copies rows there
            logger.warning("%s episode=%d: the 5090's foreign rows could not be named to the arena", MARK, self.episode, exc_info=True)

    def host_rows_home(self, reads: Mapping[int, Sequence[int]], why: str) -> int:
        """formhp-pf2b-foreignrows-1125 (216), DURING the episode: the arena is about to copy the named 5090 slots (``reads`` {pool layer: [rows]}) under the tables' name.
        A take the tables still name gets its own expert back from the stage card's pool row that carries it for the episode (``read_cross``: a read, the stage goes on
        computing with it); the taken expert is dropped (its row on the stage card comes from the ring at the end, as for a row a room lend took) and its layer leaves the
        5090's pool FIRST ((216b): this expert only, HostPool.forget -- the rest of its layer stays there). A take the tables no longer name is only forgotten: the row is not the swap's any more.
        Raises :class:`LayerSwapRefused` when the lanes do not take a read -- the caller must not copy those rows; they stay named. -> rows that carry their own expert again."""
        if not self.host_taken:
            return 0
        want = {(int(l), int(r)) for l, rows in (reads or {}).items() for r in rows}
        hit = [t for t in self.host_taken if (int(t.pool_layer), int(t.pool_row)) in want]
        if not hit:
            return 0
        lanes, hb, seat_of = self.ing["lanes"], self.ing.get("host_blocks"), self.ing["seat_of"]
        alive = takes_alive(hit, self.ing["live_map"].host_tables(), int(self.ing.get("host_tier", 0)))
        alive_ids = {id(t) for t in alive}
        dead = [t for t in hit if id(t) not in alive_ids]
        if dead:
            self._side_home(dead, forget_only=True)
        layers = sorted({int(t.layer) for t in alive})
        if self.host_pool is not None and alive:
            # (216b) BEFORE the first row changes: the pool must not name a row that is about to carry its own expert again. Only these experts -- not their layers
            self.host_pool.forget(alive, f"the arena copies their rows ({why}): the rows' own experts come home first")
        by_home: Dict[int, List[Any]] = {}
        for t in alive:
            by_home.setdefault(int(t.home_card), []).append(t)
        done: List[Any] = []
        failed = ""
        for card in sorted(by_home):
            ts = by_home[card]
            for a in range(0, len(ts), P2P_JOB):
                part = ts[a: a + P2P_JOB]
                moved = lanes.read_cross(int(seat_of[int(card)]), 0, [(t.home_layer, t.own_expert, t.home_row, t.pool_layer, t.pool_row) for t in part], hb)
                if moved is None:
                    failed = f"card {card}: the direct lanes did not take the read after {a} of its {len(ts)} rows"
                    break
                self._side_home(part)              # the row carries its own expert again: its own exact scales
                done += part
            if failed:
                break
        gone_ids = {id(t) for t in done} | {id(t) for t in dead}
        self.host_taken = [t for t in self.host_taken if id(t) not in gone_ids]
        self._foreign_publish()
        self.clock["host_homed"] = int(self.clock.get("host_homed", 0)) + len(done)
        STATS["host_homed"] = int(STATS.get("host_homed", 0)) + len(done)
        logger.warning("%s episode=%d FOREIGN-ROWS home: %d row(s) of the 5090 got their own expert back from the stage cards DURING the episode (%s), %d forgotten (the tables "
                       "no longer name them); these %d taken expert(s) (of layer(s) %s) are streamed from here on, %d take(s) stay%s (formhp-pf2b-foreignrows-1125)", MARK, self.episode,
                       len(done), why, len(dead), len(alive), layers, len(self.host_taken), f" -- {failed}" if failed else "")
        if failed:
            raise LayerSwapRefused(f"{MARK} episode={self.episode}: {len(alive) - len(done)} row(s) of the 5090 that the arena would copy did not get their own expert back "
                                   f"({failed}); they carry a foreign expert, no copy may read them")
        return len(done)

    def _host_give_back(self) -> Tuple[Dict[int, set], int]:
        """formhp-pf2b-hosttake-1124 (128), the way back, BEFORE the ring restores the stage cards' rows:
        (1) every taken expert the 5090 still holds goes card -> card into its own row on its stage card (``write_cross``) -- a job the lanes do not
            take leaves those rows to the ring, like every other overwritten row;
        (2) the 5090 row gets its own expert back from the pool row of the stage card it was written to (``read_cross``; that row still carries it:
            the ring's put-back comes after). A row this does not restore would carry a foreign expert under the tables' name: an ERROR by name, the
            swap stays out and ``ensure_back`` asks again -- only for the rows still open (what is done leaves ``host_taken``).
        A take whose 5090 row the tables no longer name (a room lend took the row) is neither: the stage card's row comes from the ring.
        -> ({card: rows (layer, row) that carry their own expert again}, experts given back)."""
        if not self.host_taken:
            return {}, 0
        lanes, hb, seat_of = self.ing["lanes"], self.ing.get("host_blocks"), self.ing["seat_of"]
        live = takes_alive(self.host_taken, self.ing["live_map"].host_tables(), int(self.ing.get("host_tier", 0)))
        gone = len(self.host_taken) - len(live)
        if gone:
            alive_ids = {id(t) for t in live}
            self._side_home([t for t in self.host_taken if id(t) not in alive_ids], forget_only=True)
        home: Dict[int, set] = {}
        n_home = 0
        by_card: Dict[int, List[Any]] = {}
        for t in live:
            by_card.setdefault(int(t.card), []).append(t)
        for card in sorted(by_card):
            ts = by_card[card]
            for a in range(0, len(ts), P2P_JOB):
                part = ts[a: a + P2P_JOB]
                moved = lanes.write_cross(int(seat_of[int(card)]), 0, [(t.pool_layer, t.expert, t.pool_row, t.layer, t.row) for t in part], hb)
                if moved is None:
                    logger.warning("%s episode=%d: the 5090's way back to card %d was not taken after %d of %d experts -- those rows come from the ring",
                                   MARK, self.episode, card, a, len(ts))
                    break
                home.setdefault(int(card), set()).update((int(t.layer), int(t.row)) for t in part)
                n_home += len(part)
        by_home: Dict[int, List[Any]] = {}
        for t in live:
            by_home.setdefault(int(t.home_card), []).append(t)
        open_: List[Any] = []
        for card in sorted(by_home):
            ts = by_home[card]
            for a in range(0, len(ts), P2P_JOB):
                part = ts[a: a + P2P_JOB]
                moved = lanes.read_cross(int(seat_of[int(card)]), 0, [(t.home_layer, t.own_expert, t.home_row, t.pool_layer, t.pool_row) for t in part], hb)
                if moved is None:
                    open_ += ts[a:]
                    break
                self._side_home(part)              # (128b) the row carries its own expert again: its own exact scales
        self.host_taken = open_
        self._foreign_publish()                    # (216) the rows that carry their own expert again are no foreign rows any more
        self.clock.update(host_back=n_home, host_gone=gone)
        if open_:
            raise LayerSwapRefused(f"{MARK} episode={self.episode}: {len(open_)} row(s) of the 5090 did not get their own expert back from the stage "
                                   f"cards (first: layer {open_[0].pool_layer} row {open_[0].pool_row} from card {open_[0].home_card}) -- the direct "
                                   "lanes did not take the read; the rows carry a foreign expert, no decode round may read them")
        self.host_pool = None
        return home, n_home

    def _fill_p2p(self) -> None:
        lanes, hb = self.ing["lanes"], self.ing.get("host_blocks")
        for c in self.plan.cards:
            c._p2p_rest = []
            if not c.p2p:
                continue
            seat = int(self.ing["seat_of"][int(c.card)])
            for a in range(0, len(c.p2p), P2P_JOB):
                items = c.p2p[a: a + P2P_JOB]
                moved = lanes.write_cross(seat, 0, items, hb) if not c._p2p_rest else None
                if moved is None:
                    # the moves path did not take the job (FORMHP-SWAP p2p=off, a refused run): these experts come from the ring like the others
                    c._p2p_rest += [(l, e, pl, r) for l, e, _s, pl, r in items]
            if c._p2p_rest:
                logger.info("%s episode=%d card=%d: %d of %d card->card experts were not taken by the direct lanes -- they come from the ring", MARK,
                            self.episode, c.card, len(c._p2p_rest), len(c.p2p))

    def _fill_ring(self, jobs: Sequence[Tuple[LB.CardPool, Sequence[Tuple[int, int, int, int]]]], what: str, t_end: float) -> None:
        from flliper.srt import formhp_pf2b_pool as PO

        board, store = self._ring()
        fills = []
        for c, items in jobs:
            if not items:
                continue
            f = PO.RawFill(board, int(self.ing["seat_of"][int(c.card)]), store, window=int(self.ing.get("window", 64)), gid=0, clock=self.clk, direct=True)
            f.submit(list(items))
            fills.append((c, f))
        step = self.ing.get("fill_step")           # tests: the stand-in cards' side of a boundary
        side = self._side if str(what).startswith("BACK(") else None      # (252) only the put-back has a side step (the signature stays: stand-ins take three arguments)
        t_side = self.clk()
        while fills and not all([f.pump() for _c, f in fills]):
            if self.clk() > t_end:
                break
            if side is not None and self.clk() - t_side >= SIDE_STEP_S:
                t_side = self.clk()
                side()                             # (252) the put-back's side step (the V100 residents' way home: acks read, a deferred RETURN asked again)
            if step is not None:
                step()
            else:
                self.sleep(0.001)                  # the cards' load threads and the ring's readers run meanwhile (never a tight poll: Z1B40, 0.28 GiB/s)
        for c, f in fills:
            r = f.result()
            logger.info("%s", f.line(what, f"rank{c.card}"))
            if r["failed"] or r["open"] or r["waiting"]:
                raise LayerSwapRefused(f"{MARK} episode={self.episode}: {what} of card {c.card} incomplete: done {r['done']} of {r['n']}, failed "
                                       f"{r['failed']}, open {r['open']}, waiting {r['waiting']} ({f.failures(3)})")

    # -- formhp-pf2b-stagestream-1123 (86): the ring slots of what the stage cards land themselves --------------------------------------------------
    def _stream_hold(self) -> int:
        """Every expert of a stage card's STREAM list (formhp_pf2b_lbpool.CardPool.stream) gets its form record into the shared ring and its slot HELD
        for the episode (``FormStore.lease``: the slot is no victim until ``release_now``); the offsets go to the card with its pool table
        (formhp_pf2b_exec.manifests -> LB.pack_stream). -> slots held. Raises by name: a ring too small for the cut, an unreadable record."""
        cards = [c for c in self.plan.cards if getattr(c, "stream", None)]
        total = sum(len(c.stream) for c in cards)
        if not total:
            return 0
        t0 = self.clk()
        _board, store = self._ring()
        n_slots = int(getattr(store, "n_slots", 0) or 0)
        lim = int(n_slots * stage_stream_ring_frac())
        if n_slots and total > lim:
            raise LayerSwapRefused(f"{MARK} episode={self.episode}: the stage cards land {total} experts themselves per piece ("
                                   + ", ".join(f"card {c.card}: {len(c.stream)}" for c in cards) + f") -- their records must lie in the system RAM "
                                   f"ring for the episode, the ring has {n_slots} slots and gives the stream {lim} ({STREAM_RING_FRAC_ENV}): a larger "
                                   "ring (FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB) or a smaller block for the stage cards (the cut)")
        held: List[Tuple[int, int]] = []
        self._stream_held = held
        pre = getattr(store, "prefetch", None)
        for c in cards:
            keys = [(int(l), int(e)) for l, e in c.stream]
            if callable(pre):
                try:   # the ring's own readers start on all of them; the lease below waits for a read in flight, reads what none started
                    pre(keys, limit=len(keys))
                except Exception:  # noqa: BLE001 -- a hint
                    pass
            at: List[Tuple[int, int, int]] = []
            rec = 0
            for a_ in range(0, len(keys), 64):
                part = keys[a_: a_ + 64]
                got = store.lease(part)
                held += [k for k, g in zip(part, got) if g is not None]
                bad = [k for k, g in zip(part, got) if g is None]
                if bad:
                    raise LayerSwapRefused(f"{MARK} episode={self.episode}: the form ring has no readable record of {bad[:3]} (card {c.card}'s stream)")
                at += [(l, e, int(off)) for (l, e), (off, _nb) in zip(part, got)]
                rec = int(got[0][1])
            c.stream_at, c.stream_rec = at, rec
        ms = (self.clk() - t0) * 1e3
        self.clock.update(stream_held=len(held), stream_hold_ms=round(ms, 1))
        logger.info("%s episode=%d STREAM hold: %d ring slot(s) of %d held for the episode (%s; %.1f ms) -- the stage cards land these experts "
                    "themselves, once per layer and piece, out of the system RAM ring", MARK, self.episode, len(held), n_slots,
                    ", ".join(f"card {c.card}: {len(c.stream)} experts, block {c.stream_block}" for c in cards), ms)
        return len(held)

    def _stream_release(self) -> int:
        """The stage cards compute no more (the rows go back / the placement failed): the held ring slots are free again. Idempotent."""
        held, self._stream_held = list(getattr(self, "_stream_held", ()) or ()), []
        if not held:
            return 0
        try:
            _board, store = self._ring()
            for l, e in held:
                store.release_now(int(l), int(e))
        except Exception as exc:  # noqa: BLE001 -- named: the slots stay held until the ring's owner goes
            logger.warning("%s episode=%d: the stream's ring slots could not be released (%s: %s)", MARK, self.episode, type(exc).__name__, exc)
            return 0
        return len(held)

    def _ring(self) -> Tuple[Any, Any]:
        if self.ing.get("board") is not None:
            return self.ing["board"], self.ing["store"]
        from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

        bx = getattr(self.ing.get("driver"), "_bufswap", None)
        store = bx.rings.get(LN.RING_MARLIN) if bx is not None else None
        if bx is None or store is None:
            raise LayerSwapRefused(f"{MARK}: no buffer-swap executor / no Marlin form ring on this boot (FLLIPER_FORMHP_BUFFER_SWAP): the pool cannot "
                                   "be filled or put back")
        return bx.board, store

    # -- the put-back ------------------------------------------------------------------------------------------------------------------------------
    def _side(self) -> None:
        fn = getattr(self, "side_step", None)
        if fn is None:
            return
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- a side step never stops the put-back; the swap's end steps the way home again
            if not getattr(self, "_side_warned", False):
                self._side_warned = True
                logger.warning("%s episode=%d: the put-back's side step raised %s: %s (named once; the swap's end asks again)", MARK, self.episode,
                               type(exc).__name__, str(exc)[:200])

    def back(self, why: str) -> None:
        """Every overwritten row gets its own expert back from the ring. Blocking. A row that could not be restored is an ERROR by name (the next
        decode round would read a foreign expert there) -- the swap stays in ``OUT`` and :func:`ensure_back` raises."""
        if not self.out:
            self._stream_release()
            return
        fn = getattr(self, "before_back", None)
        if fn is not None:
            # formhp-pf2b-backstop-1124 (141): nothing of a stage card's rows or tables moves while its stage may still compute on them
            try:
                fn(why)
            except Exception as exc:  # noqa: BLE001 -- a wait that cannot be made: named, the put-back goes on as before
                logger.warning("%s episode=%d: the wait in front of the put-back raised %s: %s", MARK, self.episode, type(exc).__name__, str(exc)[:200])
        self._stream_release()      # (86) BEFORE the put-back's own leases: a release behind them would free a slot a card still reads
        t0 = self.clk()
        quiet = self.ing.get("quiet") or _quiet
        # formhp-pf2b-xput-1123: what came card -> card goes back card -> card FIRST (the stage card still holds it in its pool row; the holder's own row carries a
        # copy from the 5090 / the ring or was lent -- nothing that has to travel). A card whose record is not acked: its rows come from the ring below.
        home: Dict[int, set] = {}
        n_peer, t_peer = 0, t0
        if any(self.peer_done.values()):
            quiet(True)
            try:
                back_ok, n_peer = self._xput("back", t0 + place_deadline_s())
            except Exception as exc:  # noqa: BLE001 -- the ring restores every row the exchange did not
                back_ok, n_peer = {}, 0
                logger.warning("%s episode=%d: the 3080 <-> 3080 way back raised %s: %s -- every row comes from the ring", MARK, self.episode,
                               type(exc).__name__, exc)
            finally:
                quiet(False)
            for c in self.plan.cards:
                if back_ok.get(int(c.card)):
                    for l, _e, _pl, _r, sc, sr in getattr(c, "peer", ()) or ():
                        if self.peer_done.get(int(sc)):
                            home.setdefault(int(sc), set()).add((int(l), int(sr)))
            t_peer = self.clk()
        # formhp-pf2b-epbuf-1123 (70): then every stage card loads the rows it saved back out of the episode buffer (H2D over its own link). A card whose
        # load is not acked: its rows come from the ring below.
        n_load, t_load = 0, t_peer
        if self._eb is not None and any(self.saved.values()):
            quiet(True)
            try:
                loaded, n_load = self._epbuf_move(False, t0 + place_deadline_s())
            except Exception as exc:  # noqa: BLE001
                loaded, n_load = {}, 0
                logger.warning("%s episode=%d: the load out of the episode buffer raised %s: %s -- those rows come from the ring", MARK, self.episode,
                               type(exc).__name__, exc)
            finally:
                quiet(False)
            for card, ok in loaded.items():
                if ok:
                    home.setdefault(int(card), set()).update((int(l), int(r)) for l, r, _rec in self._eb.rows.get(int(card), ()))
            self._eb.stats["loaded"] += n_load
            t_load = self.clk()
        n_take, t_take = 0, t_load
        if self.host_taken:
            quiet(True)
            try:
                took_home, n_take = self._host_give_back()      # (128) raises by name when a row of the 5090 stays foreign: the swap stays out
            finally:
                quiet(False)
            for card, rows in took_home.items():
                home.setdefault(int(card), set()).update(rows)
            t_take = self.clk()
        jobs, drift = [], 0
        for c in self.plan.cards:
            items, d = self._back_items(c, home.get(int(c.card), frozenset()))
            jobs.append((c, items))
            drift += d
        if drift:
            logger.warning("%s episode=%d: %d of the overwritten rows carry ANOTHER expert in the tables than at the placement (a table changed during the episode -- "
                           "the cascade should have been held): each row gets the expert the tables name for it NOW", MARK, self.episode, drift)
            STATS["back_drift"] = int(STATS.get("back_drift", 0)) + drift
        # formhp-pf2b-streamorder-1122 (36): the partner cards apply a lane's loads at a round head or on the IDLE ring only. The placement is rung by its caller
        # (formhp_pf2b_exec._arm); the put-back was not -- after a real stage pass the cards stand BUSY (Z1B57: "BACK(episode end) of card 1
        # incomplete: done 0 of 5215, failed 0, open 64, waiting 5151", twice the 90-s deadline). Every caller of back() gets the ring here; BUSY again behind it
        # (the next round is today's path), also when the fill ends by name.
        self._side()                # (252) the V100 tails' RETURN goes out here: their residents come home while the ring fills the 3080s' rows
        quiet(True)
        try:
            self._fill_ring(jobs, f"BACK({why})", t0 + place_deadline_s())      # (252) its pumps ask the side step too (``what`` begins with BACK)
        finally:
            quiet(False)
        self.out = False
        if self in OUT:
            OUT.remove(self)
        ms = (self.clk() - t0) * 1e3
        STATS["back"] += 1
        STATS["back_ms"] += ms
        self.clock["back_ms"] = round(ms, 1)
        n_ring = sum(len(it) for _c, it in jobs)
        self.clock.update(back_peer=n_peer, back_ring=n_ring, back_ram=n_load)
        logger.info("%s SWITCH back episode=%d rows=%d (3080<->3080 %d, RAM %d, ring %d) back_ms=%.1f [3080<->3080 %.1f | RAM %.1f | ring %.1f] why=%s (every "
                    "pool row and every lent row carries its own expert again)%s", MARK, self.episode, n_peer + n_load + n_ring + n_take, n_peer, n_load,
                    n_ring, ms, (t_peer - t0) * 1e3, (t_load - t_peer) * 1e3, (self.clk() - t_take) * 1e3, why,
                    (f" | 5090 <-> 3080: {n_take} expert(s) back card -> card and the 5090's rows restored in {(t_take - t_load) * 1e3:.1f} ms"
                     + (f", {self.clock.get('host_gone', 0)} lost to a room lend (ring)" if self.clock.get("host_gone") else "") if n_take or self.clock.get("host_gone") else "")
                    + (f" | read ahead (273): {self.clock.get('back_ahead_started', 0)} read(s) started and {self.clock.get('back_ahead_present', 0)} in the ring "
                       f"of {self.clock.get('back_ahead', 0)} expected, before the put-back" if self.clock.get("back_ahead") else ""))
        self._epbuf_end()

    def _epbuf_end(self) -> None:
        """The rows are back: the stage cards drop their mappings of the episode buffer (best effort -- a card that missed it drops at its next attach), the
        5090's process releases it."""
        eb, self._eb = self._eb, None
        if eb is None:
            return
        try:
            from flliper.srt import formhp_pf2b_epbuf as EB

            t_end = self.clk() + 2.0
            for c in (() if EB.keep_on() else self.plan.cards):    # EVERY stage card: each attached the buffer early, whether its save was done or not
                # (Z1B96: 22 GiB stayed pinned); a KEPT buffer ((75)) stays mapped on the cards: no drop is sent
                self._xput_send(int(c.card), int(c.tier), [(0, 0, EB.SEAT_DROP, 0, int(eb.token))], "episode buffer drop", t_end)
        except Exception as exc:  # noqa: BLE001
            logger.info("%s episode=%d: the drop of the episode buffer was not sent (%s: %s)", MARK, self.episode, type(exc).__name__, str(exc)[:100])
        rel = getattr(self, "epbuf_release", None) or self.ing.get("epbuf_release")
        if callable(rel):
            try:
                rel()
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s episode=%d: the episode buffer's release raised %s: %s", MARK, self.episode, type(exc).__name__, exc)

    def _back_items(self, c: LB.CardPool, returned: Any = frozenset()) -> Tuple[List[Tuple[int, int, int, int]], int]:
        """The put-back of card ``c`` from the tables of THIS moment: every overwritten row gets the expert the tier map names for it now (a row the map calls free
        gets nothing). -> (RawFill items, rows whose expert is not the one of the placement)."""
        tabs = self.ing["live_map"].host_tables()
        T, SL = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in tabs[:2])
        at: Dict[Tuple[int, int], int] = {}
        for l in sorted({int(x[0]) for x in c.back} | {int(l) for l in c.lent}):
            for e in np.flatnonzero(T[l] == int(c.tier)).tolist():
                at[(l, int(SL[l, e]))] = int(e)
        was = {(int(l), int(r)): int(e) for l, e, _dl, r in c.back}
        # every row the placement overwrote + EVERY row of a lent layer the tables call live now (the stage's memory covered the whole layer: an expert a table
        # change put there during the episode sits in overwritten bytes too)
        rows = set(was) | {k for k in at if k[0] in c.lent}
        items, drift = [], 0
        for l, r in sorted(rows):
            cur = at.get((l, r))
            if cur != was.get((l, r)):
                drift += 1
            elif (l, r) in returned:
                continue          # formhp-pf2b-xput-1123: the stage card that held this row's expert wrote it back card -> card (and the tables still name it)
            if cur is not None:
                items.append((l, int(cur), l, r))
        return items, drift

    # -- formhp-pf2b-backahead-1126 (273): the put-back's records are read into the ring BEFORE the put-back --------------------------------------
    def back_keys(self) -> List[Tuple[int, int]]:
        """The records the put-back's ring fill will ask for, as far as that is known BEFORE the put-back: every overwritten row's own expert by
        the tables of this moment (:meth:`_back_items`), without the rows that come home card -> card -- the stage cards' exchange where the
        placement's was acked (``peer_done``) and the 5090's takes (``host_taken``). An estimate for a read-ahead only: a key too many costs
        one read, a key too few is read by the put-back as before. [] while no row is out. Never raises."""
        try:
            plan = getattr(self, "plan", None)
            if not self.out or plan is None:
                return []
            home: Dict[int, set] = {}
            for c in plan.cards:
                for l, _e, _pl, _r, sc, sr in getattr(c, "peer", ()) or ():
                    if self.peer_done.get(int(sc)):
                        home.setdefault(int(sc), set()).add((int(l), int(sr)))
            for t in getattr(self, "host_taken", None) or ():
                home.setdefault(int(t.card), set()).add((int(t.layer), int(t.row)))
            keys: List[Tuple[int, int]] = []
            for c in plan.cards:
                items, _d = self._back_items(c, home.get(int(c.card), frozenset()))
                keys += [(int(sl), int(se)) for sl, se, _dl, _dr in items]
            return keys
        except Exception:  # noqa: BLE001 -- a read-ahead: the put-back reads what was not read ahead
            return []

    def back_ahead(self, unkeep: Any = ()) -> Tuple[int, int, int]:
        """(273) Start the reads of :meth:`back_keys` into the ring NOW, in the background (the ring's own readers) -- called when the 5090 has
        computed the last piece of the episode's last stage pass: the stage cards still compute for 1-2 s, the ring's records of the 5090's
        layers (``unkeep``: the keys the episode added to the ring's keep) are not asked for again and give their slots.
        -> (records the put-back will ask of the ring, of them in the ring already, reads started). Never raises.

        Why: the put-back's fill found its records in the FILE, not in the ring -- during the episode the ring belongs to the 5090's layers
        ((82)..(96)), and the form file is read O_DIRECT from the NVMe by four readers. Z1D64 (470320cf92), with the raw landing
        on ((269)): "BACK(episode end) card=rank1 rows=3122 mib=8232.4 wall_ms=1651.3 gib_s=4.87" (rank2 4.97; 4.1-5.8 over the boot) = 10 GiB/s
        for both cards, the readers' rate -- while the placement's fill, whose records ARE read ahead ((115) "FILL ahead ... two forwards before
        the LEND"), runs at 6.3-9.8 GiB/s a card: "FILL card=rank1 rows=1118 mib=2948.1 wall_ms=293.8 gib_s=9.80". The put-back stands in front
        of the request's answer: "SWITCH back ... back_ms=2396-2637 [3080<->3080 309-488 | RAM 0.0 | ring 1406-1917]"."""
        try:
            keys = self.back_keys()
            if not keys:
                return 0, 0, 0
            store = self._ring()[1]
            _rem = getattr(store, "remember", None)
            if callable(_rem):                      # (356) the next episode's put-back asks for these again
                try:
                    _rem("back", keys)
                except Exception:  # noqa: BLE001 -- a note
                    pass
            pre = getattr(store, "prefetch", None)
            lock, lru, has = getattr(store, "lock", None), getattr(store, "lru", None), getattr(store, "has", None)
            if not callable(pre) or lock is None or lru is None or not callable(has):
                return len(keys), 0, 0
            if unkeep and callable(getattr(store, "set_keep", None)):
                store.set_keep(frozenset(getattr(store, "keep", frozenset()) or ()) - frozenset(unkeep))
            with lock:
                todo = [k for k in keys if has(*k) and k not in lru]
            started = int(pre(todo, limit=len(todo))) if todo else 0
            self.clock.update(back_ahead=len(keys), back_ahead_present=len(keys) - len(todo), back_ahead_started=started)
            return len(keys), len(keys) - len(todo), started
        except Exception as exc:  # noqa: BLE001 -- a read-ahead: the put-back reads what was not read ahead
            logger.info("%s episode=%d: the put-back's read-ahead was not started (%s: %s)", MARK, self.episode, type(exc).__name__, str(exc)[:120])
            return 0, 0, 0

    def _v100_yield_go(self) -> None:
        """formhp-pf2b-v100yield-1126 (246): the yield LEND of every V100 tier that waits for this episode goes out (formhp_pf2b_v100yield.go). From here the swap
        is not idle before those residents are home (:meth:`_idle`)."""
        try:
            from flliper.srt import formhp_pf2b_v100yield as VY
        except ImportError:
            return
        if VY.go(self.ing.get("driver"), int(self.episode)):
            self.v100_yielded = True

    def _v100_home_pending(self) -> bool:
        """(246) ONE step of the V100 residents' way home; True while a tier is still away. Raises formhp_pf2b_v100yield.YieldLost when a card cannot bring them
        home (the forward that asked ends by name)."""
        if not getattr(self, "v100_yielded", False):
            return False
        from flliper.srt import formhp_pf2b_v100yield as VY

        if VY.step_home(self.ing.get("driver"), f"episode {int(self.episode)}"):
            return True
        self.v100_yielded = False
        return False

    def _unlend_step(self) -> None:
        if getattr(self, "_unlent_done", False):     # (246) the partner cards took their layers back; only the V100's residents are on their way
            self._idle()
            return
        ld = getattr(self.ops, "lender", None) if self.ops is not None else None
        if ld is None:
            self._idle()
            return
        if getattr(self, "_late_lend", False):
            r = ld.lend_result()            # the LEND that was not answered in time: its answer first (lent -> it comes back; refused -> nothing is lent)
            if r is None:
                return
            self._late_lend = False
        if "unlend_job" not in self.clock:
            if ld.unlend():
                self.clock["commit_waits"] += 1
                return
            self.clock["unlend_job"] = 1
        r = ld.unlend_result()
        if r is None:
            return
        self.clock.pop("unlend_job", None)
        if r is False:
            self.clock["unlend_nacks"] = self.clock.get("unlend_nacks", 0) + 1     # "the pool still holds N MiB": asked again at the next event
            return
        self._idle()

    def _idle(self) -> None:
        if self._v100_home_pending():                # (246) not idle before the V100 tails' residents are home: the gates of RETURNING hold today's path / a decode batch
            self._unlent_done = True
            self.state = "unlend"
            if self not in RETURNING:
                RETURNING.append(self)
            return
        self._unlent_done = False
        if self in RETURNING:
            RETURNING.remove(self)
        self.lent = self.committed["lent"] = False
        was = self.state
        self.state = "idle"
        cb, self.on_returned = self.on_returned, None
        if cb is not None and was != "idle":
            try:
                cb()
            except Exception:  # noqa: BLE001
                logger.warning("%s on_returned callback raised", MARK, exc_info=True)


_LISTEN = [False]


def chain_listen_on() -> bool:
    """formhp-pf2b-lastchunk-1122 (48) ``FLLIPER_FORMHP_PF2B_LB_CHAIN_LISTEN`` (default OFF since 22.11.; 1 = the listener of (21..)): the room's
    prefill-chain end is NOT the episode's. Z1B67 (33fd27ace6), a prompt in four chunks: "#969 EXTENT n=42 ... (28096, 44096 ...)" was the
    stage pass (16000 rows), then "#969 EXTENT n=43 ... (44096, 60085 ...)" + "PFGAP pass=43 rows=15989 ... chunked=0" -- the LAST chunk is batched, no
    request is 'chunked' any more, the room starts its early hand-back ("ROOM-HANDBACK ... why=last-chunk") and fires the chain end BEFORE that chunk's
    forward. This listener then put the episode's rows back ("a forward of today's path (the prefill chain ended) comes while the episode's rows are still
    out", 20.6 s), the episode ended with 1 pass, and today's path computed the last chunk in a half-returned household: "VRAMHAUS ... pass_end
    next_admitted=0 ... alles zurück", "VRAMLEDGER OVERBOOKED card=0 ... by 686 MiB", "OOM ... tried 376 MiB with 101 MiB free" -- the server died.
    (Z1B65 / Z1B66 had a SHORT last chunk: the event came after the last stage pass.) The listener is not needed any more: a pass of today's path is
    guarded by formhp_pf2b_exec._lb_guard, a decode batch by DfRun.offer / .switch (OUT or RETURNING, (46)), the episode's end by request_end."""
    return os.environ.get("FLLIPER_FORMHP_PF2B_LB_CHAIN_LISTEN", "0").strip().lower() in ("1", "true", "on", "yes")


def _listen() -> None:
    """Once per process: the scheduler's prefill-chain end (no prefill waits any more: formhp_chunk_fit.note_prefill_chain, the event the room's hand-back hangs on)
    puts rows back that are still out -- before the decode that follows."""
    if _LISTEN[0]:
        return
    _LISTEN[0] = True
    if not chain_listen_on():
        return
    try:
        from flliper.srt import formhp_chunk_fit as _cf

        _cf.add_chain_end_listener(lambda: ensure_back("the prefill chain ended"))
    except Exception:  # noqa: BLE001 -- the other guards stand (the executor's release, the pass guard, the decode batch guard)
        logger.warning("%s: the prefill-chain listener could not be registered", MARK, exc_info=True)


#: (38) swaps whose episode ended and whose lent layers the cards have not acknowledged back yet (request_end .. _idle)
RETURNING: List["LayerSwap"] = []


def _quiet(on: bool) -> None:
    """IDLE (``on``) / BUSY to the partner cards around a blocking fill -- formhp_pf2b_exec._lb_quiet's ring, here for the put-back. Never raises."""
    try:
        from flliper.srt import formhp_peerwake as _pw

        (_pw.ring_idle if on else _pw.ring_busy)()
    except Exception:  # noqa: BLE001 -- no ring on this boot: the fill then waits for the cards' next round head, as before
        pass


#: formhp-pf2b-returnring-1129 (348) -- WIEDERKEHREND, the class of (241) / haenger-7xb3-1109: a host thread that waits for a record's answer
#: tells the cards AGAIN every so many ms (0 = once at the wait's begin, as before). Read at every wait.
RETURN_RING_ENV = "FLLIPER_FORMHP_PF2B_LB_RETURN_RING_MS"
RETURN_RING_MS = 20.0
#: a wait for the lent layers that took longer than this is named with its rings (ms)
RETURN_SAY_MS = 500.0


def return_ring_ms() -> float:
    try:
        return max(0.0, float(os.environ.get(RETURN_RING_ENV, "") or RETURN_RING_MS))
    except ValueError:
        return RETURN_RING_MS


def _ring_again() -> None:
    """(348) IDLE once more and the control wake, to every partner card -- for a wait that OWNS the idle state (:func:`_await_return`: IDLE at its
    begin, BUSY at its end). A card blocked in the host's IDLE looks at its inbox only when an event wakes it (formhp_peerwake: no armed spin, no
    poll), and ``PeerRinger`` sends the control wake of a record only while its state is IDLE: a wake that was lost, or a BUSY another caller rang
    in between, left the record unanswered until a round came -- and no round comes while the scheduler thread waits here. Never raises."""
    try:
        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_idle()
        _pw.ring_ctrl()
    except Exception:  # noqa: BLE001 -- no ring on this boot: the wait of before
        pass


def _ctrl_again() -> None:
    """(348) the control wake alone (a wait inside a phase whose IDLE / BUSY another caller owns: sent only while the state is IDLE). Never raises."""
    try:
        from flliper.srt import formhp_peerwake as _pw

        _pw.ring_ctrl()
    except Exception:  # noqa: BLE001
        pass


def unlend_wait_s() -> float:
    """FLLIPER_FORMHP_PF2B_LB_UNLEND_S (default 20): how long a forward of today's path waits for the cards to take their lent layers back before it
    ends by name (the RETURN's round trip is milliseconds; a refusal means a stage still holds tensors in the lent rows)."""
    try:
        return max(0.05, float(os.environ.get("FLLIPER_FORMHP_PF2B_LB_UNLEND_S", "20") or 20))
    except ValueError:
        return 20.0


def v100_home_wait_s() -> float:
    """formhp-pf2b-v100homewait-1128 (309) FLLIPER_FORMHP_PF2B_LB_V100_HOME_S (default 120): how long a forward of today's path waits for the
    RESIDENTS of the V100s' lent tails once the 3080s' layers are back. Their way home is bounded WORK, not a round trip: every resident is read
    from the card's form copies and written into its slot again (Z1D80 "YIELD HOME: 1646 resident(s) of 39 layer(s) back in their
    slots in 6847.9 ms" on v100a; v100b had 2752 away), and it starts only when the card's stage is down. Never below :func:`unlend_wait_s`."""
    try:
        v = float(os.environ.get("FLLIPER_FORMHP_PF2B_LB_V100_HOME_S", "120") or 120)
    except ValueError:
        v = 120.0
    return max(unlend_wait_s(), v)


#: (309) seconds between two lines of a forward that waits for the V100 residents
V100_HOME_SAY_S = 5.0


def _await_return(why: str) -> None:
    """formhp-pf2b-endorder-1122 (38): the episode ended, the cards have not all taken their lent layers back. Z1B58: the 3080a refused the RETURN 960 times
    ("the stage pool still holds 22 MiB"), the host asked again at every event AND ran today's path meanwhile -- the layers' expert rows carried stage memory,
    every answer was garbage, /health stayed green. Now the forward waits (IDLE ring: the cards answer a record at a round head or on the ring) and, past
    :func:`unlend_wait_s`, ends BY NAME: a wrong answer is not a way on."""
    # formhp-pf2b-v100homewait-1128 (309): two bounds. The 3080s' RETURN is a round trip (:func:`unlend_wait_s`); the V100 residents' way home is
    # work that starts when the card's stage is down (:func:`v100_home_wait_s`). Z1D80 (d25530bf3b): an episode refused at the ARM,
    # v100a's stage came down, its 1646 residents were home -- in the second the ONE 20-s bound ended the scheduler
    # ("Scheduler hit an exception ... LayerSwapRefused ... not home within 20.0 s"), the whole server with it.
    # formhp-pf2b-returnring-1129 (348): the cards are told again while this waits. Z1E01 (2b32b9cf97) 29.11., the tail pass of a
    # 206 478-token request that a second request had joined ("PFGRAPH round=1552 eager tokens=54 reason=bs=2": eager, so the pass came by this
    # guard): "tier=4 RETURN ... YIELD HOME ... 2304.5 ms", "tier=1 REFUSED (NACK) RETURN job=1334: the stage pool still holds 20 MiB (1 block(s))"
    # (every episode: three of them, then the RETURN), and the next ask stayed unanswered by BOTH 3080s -- "CONTROL-ACK-LATE record=1905 kind=ROWS
    # job=1338 unacked 10.0 s of rounds (deadline 10 s) by seats/ranks [(0, 1), (1, 2)]", "FormhpControlError: table record 1905 not acked by
    # every peer", "Scheduler hit an exception", the server restarted; the 3080a's answer to job 1338 is in the log, when the
    # shutdown woke it. The same pass in Z1D99 (jobs 1334 / 1338 / 1342, answered in < 1 ms each) went through: one of two.
    t0 = time.monotonic()
    t_end, t_v100 = t0 + unlend_wait_s(), t0 + v100_home_wait_s()
    said = t0
    ring_s, t_ring, rings = return_ring_ms() / 1e3, t0, 0
    _quiet(True)
    try:
        while RETURNING:
            now = time.monotonic()
            only_v100 = all(getattr(sw_, "_unlent_done", False) for sw_ in RETURNING)
            if now >= (t_v100 if only_v100 else t_end):
                break
            if ring_s > 0.0 and now - t_ring >= ring_s:
                t_ring = now
                rings += 1
                _ring_again()
            if only_v100 and now - said >= V100_HOME_SAY_S:
                said = now
                STATS["v100_home_waits"] = int(STATS.get("v100_home_waits", 0)) + 1
                logger.warning("%s episode=%s: a forward of today's path (%s) waits %.1f s for the residents of a V100's lent tail (the 3080s' "
                               "layers are back; bound %.0f s, FLLIPER_FORMHP_PF2B_LB_V100_HOME_S)", MARK, RETURNING[0].episode, why, now - t0,
                               v100_home_wait_s())
            for sw in list(RETURNING):
                step = sw.ing.get("fill_step")       # tests: the stand-in cards' side of a boundary
                if step is not None:
                    step()
                sw.step()
            if RETURNING:
                time.sleep(0.001)
    finally:
        _quiet(False)
    if rings:
        STATS["return_rings"] = int(STATS.get("return_rings", 0)) + rings
    waited = (time.monotonic() - t0) * 1e3
    if not RETURNING and waited >= RETURN_SAY_MS:
        logger.info("%s a forward of today's path (%s) waited %.0f ms for the lent layers / a V100's residents; the cards were told again %d time(s) "
                    "meanwhile (every %.0f ms; %s=0 = once at the begin; formhp-pf2b-returnring-1129)", MARK, why, waited, rings, return_ring_ms(),
                    RETURN_RING_ENV)
    if RETURNING:
        sw = RETURNING[0]
        STATS["return_stuck"] = int(STATS.get("return_stuck", 0)) + 1
        if getattr(sw, "_unlent_done", False):       # (246) the 3080's layers are back: what is missing are the V100 tails' residents
            raise LayerSwapRefused(f"{MARK} episode={sw.episode}: the residents of a V100's lent tail are not home within {v100_home_wait_s():.1f} s (the card's "
                                   f"RETURN is not acked / refused: formhp-pf2b-v100yield-1126). A forward of today's path ({why}) would compute without "
                                   "those experts -- ended by name instead of a wrong answer")
        raise LayerSwapRefused(f"{MARK} episode={sw.episode}: the partner cards did not take their lent layers back within {unlend_wait_s():.1f} s "
                               f"({int(sw.clock.get('unlend_nacks', 0))} refusal(s): a stage still holds tensors in the lent rows). A forward of today's "
                               f"path ({why}) would compute with expert rows that carry stage memory -- ended by name instead of a wrong answer")


def ensure_back(why: str) -> int:
    """Called before every forward that is NOT a stage pass of the running episode (and by the cascade before a decode RUN): rows that are out are put
    back first; lent layers an ended episode has not got back are waited for (:func:`_await_return`). -> swaps put back. Two list truth tests while
    nothing is out and nothing is returning."""
    if RETURNING and not OUT:
        _await_return(why)
    if not OUT:
        return 0
    n = 0
    ended = False
    for sw in list(OUT):
        logger.warning("%s episode=%d: a forward of today's path (%s) comes while the episode's rows are still out -- they are put back first", MARK,
                       sw.episode, why)
        sw.back(f"guard: {why}")
        STATS["back_by_guard"] += 1
        n += 1
        if getattr(sw, "v100_yielded", False):       # (246) the rows are back, the V100 tails' residents are not: the swap ends here, the forward waits for them
            sw.request_end()
            ended = True
    if ended and RETURNING and not OUT:
        _await_return(why)
    return n


def build(plan: Any, booking: Any, model_runner: Any, ing: Mapping[str, Any], *, episode: int = 0) -> Optional[LayerSwap]:
    """formhp_pf2b_swapbuild.build's layer-bound branch: the swap of the 3080 stages of ``plan`` (None: no stage on a partner card)."""
    from flliper.srt import formhp_pf2b_program as P

    from flliper.srt import formhp_pf2b_stages as ST

    tp_world = int(ing.get("tp_world", 3))
    by_card: Dict[int, List[int]] = {}
    other: List[str] = []
    v100: Dict[int, List[int]] = {}
    v100_cards = frozenset(getattr(ST, "V100_CARDS", ()) or ())
    for s in plan.stages:
        r = int(P.RANKS[s.card])
        if r == 0 or int(s.l1) <= int(s.l0):
            continue
        if r >= tp_world or r not in ing.get("tiers", {}) or str(s.card) not in P.PARTNER_CARDS:
            if str(s.card) in v100_cards and v100_stage_on():
                # formhp-pf2b-v100stage-1124 (146): a V100 stage -- NOTHING of it is this swap's: the card lands the experts of its stage
                # layers itself at the ARM (its own form store: the ring, behind it the 1Cat file) into its own pool views and takes its
                # residents back at the END (formhp_pf2b_compute_1cat.lb_pool_routed); no rows are lent, nothing travels card -> card
                # (another expert format), no record of the Marlin ring is its
                v100.setdefault(r, []).extend(range(int(s.l0), int(s.l1)))
                continue
            other.append(str(s.card))          # another card kind: not built in this form
            continue
        by_card.setdefault(r, []).extend(range(int(s.l0), int(s.l1)))
    if other:
        raise LB.PoolRefused(f"{MARK}: a layer-bound stage on {sorted(set(other))} is not built (the 3080 and the V100 stages are; {V100_STAGE_ENV}=0 "
                             "refuses the V100's)")
    if not by_card:
        if v100:
            raise LB.PoolRefused(f"{MARK}: V100 stage(s) on rank(s) {sorted(v100)} without a 3080 stage -- the layer-bound swap is the 3080 stages' "
                                 "(the model's last layer is an attention layer: the last stage is a 3080's)")
        return None
    sw = LayerSwap(by_card, ing, episode=episode)
    sw.episode_shape = episode_shape(plan, model_runner, ing.get("model"))      # (463) what the stage pools of this episode are sized by
    sw.v100_stages = {int(r): sorted(ls) for r, ls in v100.items()}
    sw.host_layers = sorted(int(l) for st_ in plan.stages if int(P.RANKS[st_.card]) == 0 for l in range(int(st_.l0), int(st_.l1)))    # (128)
    return sw


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the 5090's own stage MoE
# ---------------------------------------------------------------------------------------------------------------------------------------------

ROOM_CACHE_ENV = "FLLIPER_FORMHP_PF2B_ROOM_CACHE"
ROOM_CACHE_KEEP_ENV = "FLLIPER_FORMHP_PF2B_ROOM_CACHE_KEEP_MIB"
ROOM_CACHE_MAX_ENV = "FLLIPER_FORMHP_PF2B_ROOM_CACHE_MIB"
ROOM_CACHE_BLOCK_ENV = "FLLIPER_FORMHP_PF2B_ROOM_CACHE_BLOCK"


def room_cache_on() -> bool:
    """formhp-pf2b-roomcache-1123 (79), default ON: the 5090 keeps experts of its stage layers in the part of the LENT ROOM its passes do not use.

    Measured, every
    episode: "ROOM-LAYOUT at the READY: ... room=11460 MiB alias_held=5962 MiB" (Z1C01; 8922 / 5834 in Z1C02) while the block's pass pool is 562-1400 MiB
    and "HOST-CENSUS ... experts=15360 resident=753 (5 %)" -- the held cells (the lent rows the alias keeps mapped: booked as ``chunk room lent (held)``,
    physically there) stood empty, and the 5090 landed ~14 000 experts of its layers again for every piece. The room is NOT given back for this (no
    map-up inside an episode: Z1B82): blocks of the stream are allocated INSIDE the held cells (formhp_room_alias: the allocator the pass pool rides)
    and keep what was landed into them until the episode's end.

    (105) 24.11.: default OFF (the own trial feature without an effect is switched off). Measured: no gain -- Z1C11 round 4, basis tok_s
    1157 / 1015 / 1298 with it, 1235 / 1303 without -- and a cost: Z1C19 (b32fdb0c5c), the cache's fill ("blocks=125 experts=1734 mib=4572")
    fell into the episode's first block and was MEASURED as that block's need -- "HOSTROOM episode=1 ASK sized 14284 MiB (block 10956 MiB ... allocated
    peak 4625 x 1.34] + outside 4758; 1 block(s)); today's ask 6385" -- and every later episode of the boot asked 14.3 GiB of room where today's path asks
    6.4-11.8: "room=12288 MiB", "LEND-VICTIMS why=room victims=4596", the 5090 down to "resident=30 (0 %)" of its layers' experts. The whole-layer
    stream ((97)) does not ask the cache at all. 1 = on."""
    return str(os.environ.get(ROOM_CACHE_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


#: the gap a growing pass pool looks for in the lent room (its segments are tens of MiB): the keep is counted in whole gaps of at least this size
ROOM_CACHE_KEEP_GAP = 64 << 20


def room_cache_keep_bytes() -> int:
    """What stays usable in the lent room beside the cache, in whole gaps of at least ROOM_CACHE_KEEP_GAP: the block's pass pool STANDS there already
    when the cache is cut (its bytes are live, not free) and may still grow (measured 562 -> 1400 MiB in one episode). Default 1024 MiB.

    (81) Z1C04 with the first rule (the keep of 1536 MiB asked in gaps as wide as the cache block's widest field): "room cache: blocks=105
    experts=1236 mib=3258 ... tier_calls=2821 ... full=... (usable 1764 MiB, live 3916 of 5974 MiB)" -- blocks of 12 experts (48 and 24 found no gap wide
    enough BESIDE such a keep), so a layer's cached experts lay in ~4x the blocks: "split_ms[... get=9634 ... tier=2590]" against "get=9966 ... tier=549"
    of Z1C01 with one piece less -- 0.9 s less file read a piece, 2 s more tier calls an episode."""
    return int(max(0.0, _env_f(ROOM_CACHE_KEEP_ENV, 1024.0)) * (1 << 20))


def _room_alias() -> Any:
    """The lent room's allocator (formhp_room_alias.RoomAlias) when rows are lent and held; None otherwise -- the cache then stays empty."""
    try:
        from flliper.srt import formhp_room_alias as _ra

        if not _ra.enabled() or _ra.total_bytes() <= 0:
            return None
        return _ra.get(create=False)
    except Exception:  # noqa: BLE001 -- no alias: no cache
        return None


def _outside_pass_pool() -> Any:
    """The context in which an allocation does NOT land in a standing pass pool (formhp_pfpool._outside_route: the pass's stream route suspended around it; a
    null context without the pool module or without a standing route -- the allocation is then a plain one anyway)."""
    try:
        from flliper.srt import formhp_pfpool as _pp

        return _pp._outside_route()
    except Exception:  # noqa: BLE001
        import contextlib

        return contextlib.nullcontext(False)


_NOT_WHOLE = object()     # (97) FormWave._whole: this layer is served by (54)'s per-call stream


class FormWave:
    """The experts of a layer that are NOT resident on this card, streamed host -> device from the form ring in waves of ``wave`` experts into ONE block
    of this card (allocated at the first wave, kept for the episode), each wave computed by the tier's Marlin call. The parts are
    formhp_cold_stream._form_grouped's: ``store.get_many`` -> ``land_records`` -> ``tier_fn`` -> the records released after the copies' event."""

    def __init__(self, store: Any, codec_fn: Callable[[int], Any], device: Any, *, wave: int = 0, tier_fn: Any = None, n_experts: int = 512,
                 cache: Optional[int] = None):
        self.store, self.codec_fn, self.device = store, codec_fn, device
        self.wave = max(1, int(wave or _env_f(WAVE_ENV, 64)))
        self.tier_fn = tier_fn
        self.n_experts = int(n_experts)
        #: (54) the block's experts: every expert of a layer by default (``stream_cache``); never below one wave. ``cache=0`` = one wave (the form before (54))
        self.cap = max(self.wave, int(stream_cache() if cache is None else cache))
        self._layer: Optional[int] = None
        self._slot: Dict[int, int] = {}
        #: (59) ``next_fn(layer) -> (the layer the pass computes next, its experts this card does not hold)``: set by ``host_sender``; the store reads them
        #: ahead while this layer computes (a store without ``read_ahead`` -- the shared ring -- is left alone)
        self.next_fn: Optional[Callable[[int], Tuple[int, Sequence[int]]]] = None
        self.blk: Any = None
        self.plan: Any = None
        #: (86) the block carries the exact fp32 scale sidecars: None = as the record layout says (the 5090's blocks do); False = a block like a 3080's
        #: own arena blocks (formhp_pf2b_lbpool.stage_wave: the stage card's stream computes as its own tier call does)
        self.side: Optional[bool] = None
        #: (86) ``keep_over``: a block SMALLER than a layer's stream keeps what fits landed for the layer (reused by the layer's later calls) and sends
        #: only the overflow through a few scratch slots at its end, wave by wave -- instead of landing everything again at every call (the form of
        #: (54) for a small block, which stays the default: the 5090's block holds a whole layer). ``layer_total(layer)`` = the experts the layer's
        #: stream can ask for at most (the stage card's stream table knows it); unknown = this call's experts.
        self.keep_over = False
        self.layer_total: Optional[Callable[[int], int]] = None
        #: (97) ``missing_fn(layer) -> the experts of the layer this card does not hold NOW`` (host side: the live tier table, no device read) -- set by
        #: ``host_sender``. With it a layer is landed WHOLE at its first call; ``_lut`` = expert -> slot of the landed layer, on the card.
        self.missing_fn: Optional[Callable[[int], Sequence[int]]] = None
        self._lut: Any = None
        self._whole_layer: Optional[int] = None
        self._whole_skip: Optional[int] = None
        #: (121) True = the stage's build left the blocks to the first wave and the second one is booked: ``_start_ahead`` makes it once
        self.lazy2 = False
        #: (111) the second block and its land plan; ``_ahead`` = {"layer", "slot_of"} of what was landed ahead into it; ``_cstream`` = the copies' stream
        self.blk2: Any = None
        self.plan2: Any = None
        self._ahead: Optional[Dict[str, Any]] = None
        self._cstream: Any = None
        #: (130) id(block) -> the event behind the LAST tier call that read the block (compute stream); ``_dstream`` = the stream a lane job's
        #: dependency is put on (the engine records its own event on the stream it is given)
        self._free_ev: Dict[int, Any] = {}
        self._dstream: Any = None
        #: (129) the sampled run through the layers: [layer, other ms, copy_wait ms, tier ms]; ``_ht_last`` = the end of the layer before
        self._ht: List[List[float]] = []
        self._ht_last: Optional[float] = None
        #: (79) the room cache: blocks inside the lent room's held cells ([block, land plan, experts in it, its size]); layer -> {expert: (block, slot)};
        #: ``pinned_fn(keys) -> [bool]`` = the store serves the record from pinned memory NOW (those are not cached first: they cost no file read)
        self.cache_on = room_cache_on()
        self._cpool: Any = None
        self._cblocks: List[List[Any]] = []
        self._cat: Dict[int, Dict[int, Tuple[int, int]]] = {}
        self._cfull: Optional[str] = None
        self.alias_fn: Callable[[], Any] = _room_alias
        self.pinned_fn: Optional[Callable[[Sequence[Tuple[int, int]]], List[bool]]] = getattr(store, "pinned_now", None)
        # formhp-pf2b-hostroom-1122 (53): where a wave's time goes, per call site, WITHOUT a sync of its own (nothing is slowed for the measure): ``sync`` =
        # the experts' id read (``.cpu()``: it waits for everything queued on the stream before -- the previous layer's copies and tier calls), ``pre`` = the
        # ring's prefetch hint, ``get`` = store.get_many (host side: the records' bytes), ``land`` = land_records (issuing the H2D copies; a pageable source
        # copies synchronously here), ``tier`` = issuing the tier call, ``rel`` = the records' release. Z1B78: 343.6 s of a 351.9 s episode were this stream.
        #: (54) ``landed`` = experts copied to the card, ``reused`` = experts a call found in the block (the same layer's earlier block), ``resets`` = layer changes
        self.stats = {"layers": 0, "experts": 0, "bytes": 0, "waves": 0, "ms": 0.0, "sync": 0.0, "pre": 0.0, "get": 0.0, "land": 0.0, "tier": 0.0, "rel": 0.0,
                      "landed": 0, "reused": 0, "resets": 0, "ahead": 0, "cached": 0, "cache_hits": 0, "cache_bytes": 0, "cache_tier": 0, "cache_ms": 0.0,
                      "raw": 0, "raw_bytes": 0, "raw_ms": 0.0, "raw_launches": 0, "raw_failed": 0, "raw_torn": 0}
        #: (310) ``raw_fn(layer, experts) -> (the experts of the list that live in a filled CPU row, their row objects, [(layer, row, expert)],
        #: the rows' write sequences or None)`` or None; ``raw_mover`` = the cascade's card mover; ``raw_seq_fn(layer, row) -> sequence``.
        #: Set by ``host_sender``; without them every missing expert comes from the store, as before.
        self.raw_fn: Optional[Callable[[int, Sequence[int]], Any]] = None
        self.raw_mover: Any = None
        self.raw_seq_fn: Optional[Callable[[int, int], int]] = None
        self._raw_chk: List[List[Any]] = []        # [age, [(layer, row, expert)], [sequence at the read]]
        self._raw_said = False

    def close(self) -> int:
        """formhp-pf2b-streamfree-1123 (67): the episode is over -- the stream block goes back NOW. -> its bytes (0 = there was none).

        The block (``cap`` experts, 1.35 GiB at 512) is booked as the episode's host need only while the episode stands (``host_stream_mib``). Nothing released
        it: it stayed allocated until the run object that holds this stream was collected -- an allocation NO book knew. Z1B94 23.11., 5 s after an
        episode's end: "FORMHP-VRAMLEDGER OOM rank=0 ... tried 14 MiB with 3 MiB free ... booked=31907 ... the allocation above was not booked by the plan --
        find it, book it" (a 42-row pass of another request with 218 666 tokens of history while the room's hand-back filled the card), the server died. In the
        last 40 boots an OOM of rank 0 occurred only in boots with a PF2b episode (Z1B67, Z1B94); P2B124: none in 5 h under the same use. An
        OOM is a booking error -- the unbooked allocation is found, not a reserve raised."""
        self.cache_close()
        cs = self._cstream
        if cs is not None:
            try:                               # (111) the copies queued ahead are through before their block goes
                cs.synchronize()
            except Exception:  # noqa: BLE001
                pass
        self._ahead_settle(self._ahead)        # (123) a lane job nobody took: through before its block and its records go
        try:
            self._raw_check(final=True)        # (310) nothing more is computed from the rows; a torn one is named (the episode's end decides)
        except LayerSwapRefused as exc:
            logger.error("%s", exc)
        self._free_ev = {}
        if self._ht:
            try:
                o_, c_, t_ = (sum(x[i] for x in self._ht) for i in (1, 2, 3))
                top = sorted(self._ht, key=lambda x: -(x[1] + x[2] + x[3]))[:4]
                logger.info("%s 5090 layer cycle, ONE run through its layers with the card drained between the parts: layers=%d other_ms=%.0f "
                            "copy_wait_ms=%.0f tier_ms=%.0f sum_ms=%.0f | per layer other %.1f copy_wait %.1f tier %.1f | slowest: %s (other = attention "
                            "+ router + hand-over with the compute stream empty; copy_wait = what the layer's experts landed ahead still needed beyond "
                            "that -- 0 = compute-bound, large = bus-bound; %s=0 = no such run; formhp-pf2b-hosttimes-1124)", MARK, len(self._ht), o_,
                            c_, t_, o_ + c_ + t_, o_ / len(self._ht), c_ / len(self._ht), t_ / len(self._ht),
                            " ".join(f"l{int(x[0])}:{x[1]:.0f}+{x[2]:.0f}+{x[3]:.0f}" for x in top), HOST_TIMES_ENV)
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            self._ht, self._ht_last = [], None
        blk, self.blk, self.plan = self.blk, None, None
        blk2, self.blk2, self.plan2, self._ahead = self.blk2, None, None, None
        self._slot, self._layer = {}, None
        self._lut, self._whole_layer = None, None
        if blk is None and blk2 is None:
            return 0
        n = 0
        for b_ in (blk, blk2):
            if b_ is None:
                continue
            for v in vars(b_).values():
                if hasattr(v, "numel") and hasattr(v, "element_size"):
                    n += int(v.numel()) * int(v.element_size())
        del blk, blk2
        return n

    # -- (79) the room cache -----------------------------------------------------------------------------------------------------------------
    def cache_line(self) -> str:
        st = self.stats
        return (f"room cache: blocks={int(st.get('cache_blocks', 0))} experts={int(st['cached'])} mib={int(st['cache_bytes']) >> 20} hits={int(st['cache_hits'])} "
                f"tier_calls={int(st['cache_tier'])} land_ms={float(st['cache_ms']):.0f} full={self._cfull or '-'}")

    def cache_close(self) -> int:
        """The episode is over: every cache block and the cache's pool go back to the lent room BEFORE the room's own give-back looks at its cells (the
        census of live blocks: formhp_kv_elastic ``alias_quiesce``). The device is synchronised first -- what was queued may still read a cached expert, and
        the room's free does not wait (formhp_peer_rows ``fhpr_free`` is bookkeeping). -> the bytes that went back."""
        n = int(self.stats.get("cache_bytes", 0)) if self._cblocks else 0
        if not self._cblocks and self._cpool is None:
            return 0
        try:
            import torch

            if getattr(self.device, "type", str(self.device)) == "cuda":
                torch.cuda.synchronize(self.device)
        except Exception:  # noqa: BLE001 -- no device to wait for
            pass
        self._cblocks, self._cat = [], {}
        self._cpool = None            # the pool's segments return through the room's allocator when the pool goes (torch frees a private pool with it)
        try:
            # (89) ... and NOW, not at some later empty_cache: the blocks' small fields (<= 2 MiB a tensor: formhp_room_alias.small_spill_bytes) did not
            # lie in the room but in the driver's memory, in segments of this pool. Z1C10 (ed66774118): "room cache: blocks=126 experts=1590
            # mib=4192", the episode's end, "DENSEFREE reload", and the first chunk of today's path died -- "VRAMLEDGER OOM rank=0 ... tried 286 MiB with
            # 251 MiB free", the host down, the peers' deadlines after it. The device is synchronised above; the cache was this pool's.
            import torch

            if getattr(self.device, "type", str(self.device)) == "cuda":
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        return n

    def _cache_block(self, codec: Any, want: int) -> Optional[int]:
        """A block of up to ``want`` experts INSIDE the lent room -> its index; None when the room has no place for one (named in ``_cfull``: the cache
        stays as it is). Never a byte outside the room: the place is asked first (whole gaps of the held ranges, beside what the pass pool keeps), and a
        block whose large fields went to the driver all the same (the allocator's spill) is dropped again."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

        if self._cfull is not None:
            return None
        alias = self.alias_fn()
        if alias is None:
            self._cfull = "no lent room (nothing held)"
            return None
        per = {}
        for f in codec.fields:
            shp, dt = codec.shapes[f][0], codec.shapes[f][1]
            k = 1
            for d in tuple(shp):
                k *= int(d)
            per[f] = k * int(torch.empty((), dtype=dt).element_size())
        try:
            from flliper.srt import formhp_room_alias as _ra

            small = int(_ra.small_spill_bytes())
        except Exception:  # noqa: BLE001
            small = 2 << 20
        keep = room_cache_keep_bytes()
        cap_b = int(max(0.0, _env_f(ROOM_CACHE_MAX_ENV, 0.0)) * (1 << 20))
        # always a whole block (default 48 experts ~ one held range of a layer's rows): the layers that follow fill what this one leaves, and a layer's
        # cached experts stay in few blocks (one tier call a block); smaller only where the room has no gap for it
        n = int(max(4.0, _env_f(ROOM_CACHE_BLOCK_ENV, 48.0)))
        while n >= 4:
            big = [n * b for b in per.values() if n * b > small]
            need = sum(big)
            if cap_b and int(self.stats["cache_bytes"]) + need > cap_b:
                n //= 2
                continue
            # the block's fields each find a whole gap, and beside them the pass pool keeps its gaps to grow into
            if not big or (int(alias.usable_bytes(max(big))) >= need and int(alias.usable_bytes(min(ROOM_CACHE_KEEP_GAP, max(big)))) - need >= keep):
                break
            n //= 2
        else:
            self._cfull = (f"the lent room has no whole gap left beside the pass pool's {keep >> 20} MiB "
                           f"(usable {int(alias.usable_bytes(max(per.values()) * 4)) >> 20} MiB, live {int(alias.live_bytes()) >> 20} of {int(alias.total_bytes()) >> 20} MiB)")
            return None
        if self._cpool is None:
            self._cpool = alias.make_pool()
            if self._cpool is None:
                self._cfull = "the lent room's allocator gives no pool"
                return None
        spill0 = int(alias.spill_bytes())
        with _outside_pass_pool(), torch.cuda.use_mem_pool(self._cpool):
            side = {} if "gs13" not in codec.fields else {"gs13_f32": torch.zeros(n, dtype=torch.float32, device=self.device),
                                                         "gs2_f32": torch.zeros(n, dtype=torch.float32, device=self.device)}
            from flliper.srt import formhp_expert_format as _ef

            # nemochonk-1220 (v15, device 20.12.2026 TP1: "ExpertFormatError: Marlin block with scales float8_e8m0fnu and global scale absent: no expert format ... has this arena"): a block filled from the boot's form records carries the boot's format by name, as every other builder -- the Marlin call asks format_of_arena first, and a non-built-in format (grouped MXFP4: e8m0, no global scale) is never guessed from its fields
            blk = MarlinExpertBlock(**{f: torch.empty((n,) + tuple(codec.shapes[f][0]), dtype=codec.shapes[f][1], device=self.device)
                                       for f in codec.fields}, **side, fmt=_ef.current().name)
        spilled = int(alias.spill_bytes()) - spill0
        if spilled > sum(n * b for b in per.values() if n * b <= small) + (4 << 20):
            del blk
            self._cfull = f"a block of {n} experts went to the driver ({spilled >> 20} MiB spilled), not into the lent room"
            return None
        pd = SC.record_land_plan(blk, codec)
        if pd is None:
            del blk
            self._cfull = "the form record layout does not fit a Marlin block"
            return None
        self._cblocks.append([blk, pd[0], 0, n])
        self.stats["cache_blocks"] = int(self.stats.get("cache_blocks", 0)) + 1
        self.stats["cache_bytes"] += sum(n * b for b in per.values())
        return len(self._cblocks) - 1

    def _cache_take(self, layer: int, missing: Sequence[int], codec: Any) -> List[int]:
        """Land what the store cannot serve from pinned memory of ``missing`` (experts of ``layer`` the card does not carry) into the room cache, as far as
        the room has place -> the experts now cached. The same parts as a wave: get_many -> land_records -> the records released after the copies' event."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        if not self.cache_on or self._cfull is not None or not missing:
            return []
        keys = [(int(layer), int(e)) for e in missing]
        try:
            pinned = list(self.pinned_fn(keys)) if callable(self.pinned_fn) else [False] * len(keys)
        except Exception:  # noqa: BLE001 -- unknown: every one is a candidate
            pinned = [False] * len(keys)
        cand = [int(e) for e, pin in zip(missing, pinned) if not pin]
        done: List[int] = []
        t0 = time.perf_counter()
        cuda = getattr(self.device, "type", str(self.device)) == "cuda"
        at = self._cat.setdefault(int(layer), {})
        while cand:
            bi = next((i for i, cb in enumerate(self._cblocks) if cb[2] < cb[3]), None)
            if bi is None:
                bi = self._cache_block(codec, len(cand))
                if bi is None:
                    break
            cb = self._cblocks[bi]
            part = cand[: min(self.wave, cb[3] - cb[2])]
            cand = cand[len(part):]
            slots = list(range(cb[2], cb[2] + len(part)))
            pk = [(int(layer), int(e)) for e in part]
            recs = self.store.get_many(pk)
            try:
                if any(r is None for r in recs):
                    raise LayerSwapRefused(f"{MARK}: the form ring has no readable record of {[k for k, r in zip(pk, recs) if r is None][:3]} (layer {layer})")
                if "gs13" in codec.fields:
                    eo = int(codec.exact_off)
                    if not all(bool(torch.isfinite(r[eo:eo + 8].view(torch.float32)).all()) for r in recs):
                        raise LayerSwapRefused(f"{MARK}: a form record of layer {layer} carries no finite exact scale pair")
                nb = SC.land_records(cb[0], cb[1], recs, slots, codec)
            finally:
                ev = None
                if cuda:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(self.device))
                for k, r in zip(pk, recs):
                    if r is None:
                        continue
                    if ev is not None:
                        self.store.release_after(k[0], k[1], ev)
                    else:
                        self.store.release_now(*k)
            cb[2] += len(part)
            for e, sl in zip(part, slots):
                at[int(e)] = (bi, int(sl))
            done += part
            self.stats["cached"] += len(part)
            self.stats["bytes"] += int(nb)
            self.stats["landed"] += len(part)
        self.stats["cache_ms"] += (time.perf_counter() - t0) * 1e3
        return done

    def prepare(self, layer: int) -> bool:
        """formhp-pf2b-hostroom-1122 (52d): the stream block is allocated NOW -- at the stage's build, before the first block's pass pool stands. -> True when
        this call allocated it. A refusal (no codec for the layer) is left to the first wave, which names it."""
        if self.blk is not None:
            return False
        codec = self.codec_fn(int(layer))
        self._block(codec)
        if self.blk is not None and self.missing_fn is not None and ahead_booked():
            try:
                self._block2(codec)             # (111) the second block, booked with the first (host_stream_mib)
            except Exception as exc:  # noqa: BLE001 -- (117) no second block: this episode lands every layer at its first call, nothing is tried again
                self.blk2, self.plan2 = None, None
                logger.info("%s the second stream block is not allocated (%s: %s) -- this episode lands each layer at its first call (no layer ahead)",
                            MARK, type(exc).__name__, str(exc)[:160])
        return self.blk is not None

    def _new_block(self, codec: Any) -> Tuple[Any, Any]:
        """A block of ``cap`` experts in the codec's form + its land plan, allocated outside a standing pass pool."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock

        n = self.cap
        with _outside_pass_pool():
            with_side = ("gs13" in codec.fields) if self.side is None else bool(self.side)
            side = {} if not with_side else {"gs13_f32": torch.zeros(n, dtype=torch.float32, device=self.device),
                                             "gs2_f32": torch.zeros(n, dtype=torch.float32, device=self.device)}
            from flliper.srt import formhp_expert_format as _ef

            # nemochonk-1220 (v15, device 20.12.2026 TP1: "ExpertFormatError: Marlin block with scales float8_e8m0fnu and global scale absent: no expert format ... has this arena"): a block filled from the boot's form records carries the boot's format by name, as every other builder -- the Marlin call asks format_of_arena first, and a non-built-in format (grouped MXFP4: e8m0, no global scale) is never guessed from its fields
            blk = MarlinExpertBlock(**{f: torch.empty((n,) + tuple(codec.shapes[f][0]), dtype=codec.shapes[f][1], device=self.device)
                                       for f in codec.fields}, **side, fmt=_ef.current().name)
        pd = SC.record_land_plan(blk, codec)
        if pd is None:
            raise LayerSwapRefused(f"{MARK}: the form record layout does not fit a Marlin block on this card")
        return blk, pd[0]

    def _block2(self, codec: Any) -> Any:
        """(111) the second block (the layer landed ahead), allocated at its first use / at the stage's build."""
        if self.blk2 is None:
            self.blk2, self.plan2 = self._new_block(codec)
        return self.blk2

    def _copy_stream(self) -> Any:
        """(111) the stream the copies of a layer landed ahead run on (None off a card: the copies are made where they are issued)."""
        if getattr(self.device, "type", str(self.device)) != "cuda":
            return None
        if self._cstream is None:
            from flliper.srt import formhp_devorder as _DO

            self._cstream = _DO.pf2b_stream(self.device, "pf2b-copy")      # (317) the process's own, never a torch pool stream
        return self._cstream

    def _block(self, codec: Any) -> Any:
        if self.blk is None:
            # formhp-pf2b-hostroom-1122 (52d). Z1B81 (1ed8ffd844): the episode's room reshape paid "9246 of 9303 MiB" and gave back 7 of 74
            # levels -- "ROOM-ALIAS alias busy: live pool blocks -- the map-up to 145 rows asks again" -- although the kept pass pool had been released:
            # the 168 MiB that stayed live in the FIRST pool were this block, allocated at the first wave INSIDE the first block's pass pool, on the cells
            # the room had lent, and kept for the episode. An episode-long block has no business in a pass pool (as the QSA context buffer, §92): the
            # pass's route is suspended around the allocation (formhp_pfpool._outside_route), and the stage's build allocates it before the first pass
            # (``prepare``). Its bytes are booked (``host_stream_mib`` in the episode's host need).
            self.blk, self.plan = self._new_block(codec)
        return self.blk

    def _whole(self, layer: int, h: Any, ids: Any, w: Any, want: Any) -> Any:
        """formhp-pf2b-layerwhole-1124 (97): the layer's stream WITHOUT a device read per block.

        Z1C16 (f643c21dbf), py-spy on the 5090's scheduler thread over one episode: the card's utilisation 8-36 %, the thread everywhere but
        waiting for it. (54) lands per CALL what the call's tokens ask for: ``torch.unique(ids[want]).cpu()`` (a stream sync -- 840 of them an episode,
        30 layers x 28 blocks), the missing list, the ring hint, the records, the copies, a look-up table from two more host->device copies, the tier
        call -- "waves=1407" for 120 layer loads. But a 16k piece asks a layer for nearly all of its experts anyway (HOST-CENSUS: "streamed per pass
        at most 14252 experts", landed 51 717 over four passes = 12 929 a pass).

        So: at a layer's FIRST call every expert of the layer the card does not hold (``missing_fn``: the live tier table, read on the host) is landed
        -- one ``get_many``, one ``land_records``, one release -- and the look-up table expert -> slot goes to the card once. Every call of the layer
        (its first included) is then: the host's look at the tier table (did the card lose an expert since? then the layer is landed again), a gather
        through the table, ONE tier call. No ``.cpu()``, no ``.any()``. -> the partial, or ``_NOT_WHOLE`` (the layer's stream does not fit the block:
        (54) serves this layer)."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        t0 = time.perf_counter()
        st = self.stats
        exps = [int(e) for e in self.missing_fn(int(layer))]
        if len(exps) > self.cap:
            self._whole_skip = int(layer)
            return _NOT_WHOLE
        codec = self.codec_fn(int(layer))
        blk = self._block(codec)
        first_call = self._whole_layer != int(layer)
        if first_call:
            self._raw_check()                  # (310) the CPU rows the layers before were streamed from: unwritten since
        ht = None
        if first_call and host_times_on():
            ht = self._ht_begin(int(layer))
        if self._whole_layer != int(layer) or self._layer != int(layer) or any(e not in self._slot for e in exps):
            if self._take_ahead(int(layer), exps):
                blk = self.blk                 # (111) the block the layer was landed ahead into
            else:
                self._layer, self._slot, self._whole_layer, self._lut = int(layer), {}, None, None
                st["resets"] += 1
                self._slot = self._land_layer(int(layer), exps, codec, blk, self.plan)
            lut = torch.full((self.n_experts,), -1, dtype=torch.int32)
            if self._slot:
                lut[torch.tensor(list(self._slot), dtype=torch.int64)] = torch.tensor(list(self._slot.values()), dtype=torch.int32)
            if getattr(ids.device, "type", "cpu") == "cuda":
                from flliper.srt import formhp_blocking_sync as _bsync

                lut = _bsync.h2d_small(lut, ids.device)
            self._lut = lut
            self._whole_layer = int(layer)
            st["whole"] = int(st.get("whole", 0)) + 1
            if ht is not None:
                self._ht_copy(ht)              # (129) BEFORE the next layer's copies start: what THIS layer's still needed
            self._start_ahead(int(layer))
        else:
            st["reused"] += len(exps)
        tier_fn = self.tier_fn
        if tier_fn is None:
            from flliper.srt.layers.moe.formhp_cold_stream import _default_tier_fn as tier_fn
        _tt = time.perf_counter()
        sl = self._lut[ids.clamp(min=0).long()]
        ok = want & (sl >= 0)
        wf = w.to(torch.float32)
        y = tier_fn(blk, h, torch.where(ok, sl, torch.full_like(sl, -1)), torch.where(ok, wf, torch.zeros_like(wf)))
        st["tier"] += (time.perf_counter() - _tt) * 1e3
        self._note_reader(blk)                 # (130) the block's last reader so far: the copies of the layer after next wait for THIS
        if self._ht and self._ht[-1][0] == float(layer) and host_times_on():
            self._ht_tier(_tt)
        elif self._ht_last == -1.0 and host_times_on():
            try:                               # the layer before the sampled run: its end (the card drained) is the first sampled layer's start
                self._ht_sync()
                self._ht_last = time.perf_counter()
            except Exception:  # noqa: BLE001
                self._ht_last = None
        st["layers"] += 1
        st["experts"] += len(exps)
        st["ms"] += (time.perf_counter() - t0) * 1e3
        return y

    def _note_reader(self, blk: Any) -> None:
        """(130) an event on the compute stream behind the tier call just issued: ``blk``'s last reader. No wait, no read."""
        if getattr(self.device, "type", str(self.device)) != "cuda":
            return
        try:
            import torch

            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._free_ev[id(blk)] = ev
        except Exception:  # noqa: BLE001 -- no event: the copies wait for the compute stream, as before
            self._free_ev.pop(id(blk), None)

    def _dep_stream(self) -> Any:
        if self._dstream is None:
            from flliper.srt import formhp_devorder as _DO

            self._dstream = _DO.pf2b_stream(self.device, "pf2b-dep")       # (317)
        return self._dstream

    # -- (129) the instrument ----------------------------------------------------------------------------------------------------------------
    def _ht_sync(self, stream: Any = None) -> None:
        if getattr(self.device, "type", str(self.device)) != "cuda":
            return
        import torch

        (stream if stream is not None else torch.cuda.current_stream(self.device)).synchronize()

    def _ht_begin(self, layer: int) -> Optional[List[float]]:
        """A layer's first MoE call inside the sampled run (the SECOND run through ``layers``): drain the compute stream -> ``other``."""
        lays = list(getattr(self, "layers", None) or ())
        n = int(self.stats.get("whole", 0))
        if not lays or not (len(lays) <= n < 2 * len(lays)):
            self._ht_last = None if n >= 2 * len(lays) else self._ht_last
            if lays and n == len(lays) - 1:
                self._ht_last = -1.0           # the run before the sampled one ends with this layer: its end is taken in _ht_tier
            return None
        try:
            self._ht_sync()
            now = time.perf_counter()
            rec = [float(layer), (now - self._ht_last) * 1e3 if (self._ht_last or 0.0) > 0.0 else 0.0, 0.0, 0.0]
            rec.append(now)
            return rec
        except Exception:  # noqa: BLE001 -- an instrument
            return None

    def _ht_copy(self, rec: List[float]) -> None:
        """The layer is taken / landed and its look-up table is out: drain the copies' stream and the compute stream -> ``copy_wait``."""
        try:
            if self._cstream is not None:
                self._ht_sync(self._cstream)
            self._ht_sync()
            now = time.perf_counter()
            rec[2] = (now - rec.pop()) * 1e3
            self._ht.append(rec)
            self._ht_last = now
        except Exception:  # noqa: BLE001
            pass

    def _ht_tier(self, t_issue: float) -> None:
        """Behind a tier call of the sampled layer: drain the compute stream -> ``tier`` (a layer's calls add up)."""
        try:
            self._ht_sync()
            now = time.perf_counter()
            self._ht[-1][3] += (now - t_issue) * 1e3
            self._ht_last = now
        except Exception:  # noqa: BLE001
            pass

    def _take_ahead(self, layer: int, exps: Sequence[int]) -> bool:
        """(111) ``layer`` was landed ahead into the second block and that still covers what the card does not hold: the blocks change places, the
        compute stream waits for the copies' stream (the layer's copies are through before its first tier call). -> True when taken."""
        a, self._ahead = self._ahead, None
        if a is None:
            return False
        if int(a["layer"]) != int(layer) or self.blk2 is None:
            self._ahead_settle(a)
            return False
        slot_of = a["slot_of"]
        if any(int(e) not in slot_of for e in exps):
            self.stats["ahead_miss"] = int(self.stats.get("ahead_miss", 0)) + 1      # the card lost an expert since: the layer is landed again, here
            self._ahead_settle(a)
            return False
        cs = self._cstream
        if cs is not None:
            import torch

            torch.cuda.current_stream(self.device).wait_stream(cs)
        if a.get("job") is not None and not self._ahead_job_taken(a):
            return False                       # (123) the lane's job failed: the layer is landed again at this call, on this stream
        self.blk, self.blk2 = self.blk2, self.blk
        self.plan, self.plan2 = self.plan2, self.plan
        self._layer, self._slot = int(layer), dict(slot_of)
        self.stats["ahead_hits"] = int(self.stats.get("ahead_hits", 0)) + 1
        return True

    def _start_ahead(self, layer: int) -> None:
        """formhp-pf2b-layerahead-1124 (111): the NEXT layer's experts go into the second block NOW, on the copies' own stream.

        With (97) a layer's ~470 experts (1.25 GiB) are copied on the compute stream right before the layer's first tier call -- 36 GiB a 16k pass at
        the bus's ~28 GiB/s = 1.3 s in which the card computes nothing (nvidia-smi during an episode: 8-58 % utilisation; a copy is no kernel). The
        second block lets the copies of layer l + 1 run WHILE the card computes layer l. The copies' stream first waits for the compute stream as it
        stands now: the second block's last readers -- the tier calls of layer l - 1 -- are all queued there (the 5090 runs a layer over every block
        before the next layer). A hint: any failure leaves the layer to be landed at its first call, as before."""
        # (117) only into a second block the stage's build made (``prepare``: booked, the room sized for it) -- never an allocation from here,
        # except ONCE where the build left both blocks to the first wave ((121) ``lazy2``: today's kept pass pool still held the bytes then)
        if self.blk2 is None and getattr(self, "lazy2", False):
            self.lazy2 = False
            try:
                self._block2(self.codec_fn(int(layer)))
            except Exception as exc:  # noqa: BLE001 -- no second block: this episode lands each layer at its first call
                self.blk2, self.plan2 = None, None
                logger.info("%s the second stream block is not allocated at the first wave (%s: %s) -- no layer ahead in this episode", MARK,
                            type(exc).__name__, str(exc)[:160])
        if self.next_fn is None or self.blk2 is None or not layer_ahead_on():
            return
        try:
            nxt, exps_n = self.next_fn(int(layer))
            nxt, exps_n = int(nxt), [int(e) for e in exps_n]
            if nxt == int(layer) or not exps_n or len(exps_n) > self.cap:
                return
            codec = self.codec_fn(nxt)
            blk2 = self.blk2
            cs = self._copy_stream()
            _t = time.perf_counter()
            # (130) what the copies wait for: the second block's last reader (its event), else the compute stream as it stands
            dep = self._free_ev.get(id(blk2)) if (cs is not None and ahead_early_on()) else None
            if dep is not None:
                self.stats["ahead_early"] = int(self.stats.get("ahead_early", 0)) + 1
            # (310) the experts that live in a CPU row are not asked of the store: the lane takes the others, the rows follow on the copies' stream
            ring_n, raw_n, rows_n, chk_n = self._raw_split(nxt, exps_n)
            lane = self._lane_land(nxt, ring_n, codec, blk2, self.plan2, cs, dep) if (cs is not None and lane_copy_on() and ring_n) else None
            if lane is not None:
                slot_of = dict(lane[0])
                if raw_n:
                    import torch

                    try:
                        with torch.cuda.stream(cs):      # the lane's side tensors made this stream wait for the block's last readers already
                            slot_of.update(self._raw_land(nxt, raw_n, rows_n, chk_n, blk2, len(ring_n)))
                    except Exception:
                        self._ahead_settle({"job": lane[1], "keys": lane[2]})      # the lane's job is through and its records are back first
                        self.stats["raw_failed"] += len(raw_n)
                        raise
                self._ahead = {"layer": nxt, "slot_of": slot_of, "job": lane[1], "keys": lane[2]}
            elif cs is not None:
                import torch

                if dep is not None:
                    cs.wait_event(dep)
                else:
                    cs.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(cs):
                    slot_of = self._land_layer(nxt, exps_n, codec, blk2, self.plan2)
                self._ahead = {"layer": nxt, "slot_of": slot_of}
            else:
                slot_of = self._land_layer(nxt, exps_n, codec, blk2, self.plan2)
                self._ahead = {"layer": nxt, "slot_of": slot_of}
            self.stats["ahead_ms"] = float(self.stats.get("ahead_ms", 0.0)) + (time.perf_counter() - _t) * 1e3
        except Exception as exc:  # noqa: BLE001 -- a hint: the layer is landed at its first call
            self._ahead = None
            if not getattr(self, "_ahead_said", False):
                self._ahead_said = True
                logger.info("%s the next layer could not be landed ahead (%s: %s) -- it is landed at its first call", MARK, type(exc).__name__, str(exc)[:160])

    def _lane_land(self, layer: int, exps: Sequence[int], codec: Any, blk: Any, plan: Any, cs: Any,
                   dep: Any = None) -> Optional[Tuple[Dict[int, int], int, List[Tuple[int, int]]]]:
        """formhp-pf2b-lanecopy-1124 (123): the records of ``exps`` of ``layer`` into ``blk`` as ONE job of the swap engine's lane thread
        (formhp_swap_engine.submit_async) -> ({expert: slot}, the job's handle, the keys whose records stay taken until the job is taken), or None
        = not this way (the caller lands them itself, as before).

        Z1C36 (fc857b23f0), every (101) / (113) part on: "split_ms[... land=5655 ...] ... gib=141.2" over four loads of the 5090's 30
        layers -- 25 GiB/s, the bus's rate: the runtime takes the copies only as fast as the bus carries them, and the pass's thread sat in
        those calls for 1.41 s of the 2.28 s it needs per 16k piece ("layer by layer ... blocks=24 ... ms=6855"). A lane thread issues them
        instead; the pass's thread builds one op array (a few numpy operations a layer) and goes on with the piece's layers.

        Only where every record lies in pinned memory NOW (``pinned_now``: the ring / the episode buffer) -- the file reader's records come
        from a staging block of 128 that a whole layer would hold at once ((102)). The exact side tensors go the old way, on the copies'
        stream ``cs`` (small). Order: the engine records its event on the COMPUTE stream now (the block's last readers, the tier calls of the
        layer before, are queued there); ``_take_ahead`` makes the compute stream wait for the job."""
        import numpy as np
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC
        from flliper.srt.layers.moe import formhp_swap_engine as SE

        pinned = getattr(self.store, "pinned_now", None)
        keys = [(int(layer), int(e)) for e in exps]
        if not callable(pinned) or not keys or not plan or not self._lane_device_ok(plan):
            return None
        try:
            if not all(pinned(keys)):
                self.stats["lane_unpinned"] = int(self.stats.get("lane_unpinned", 0)) + 1
                return None
        except Exception:  # noqa: BLE001 -- unknown: the old way
            return None
        st = self.stats
        _t = time.perf_counter()
        recs = self.store.get_many(keys)
        st["get"] += (time.perf_counter() - _t) * 1e3
        taken = False
        try:
            if any(r is None for r in recs):
                return None
            need = max(int(off) + int(nbf) for _db, off, nbf in plan)
            if any(r.is_cuda or r.dim() != 1 or r.element_size() != 1 or int(r.numel()) < need or not r.is_contiguous() for r in recs):
                return None
            if "gs13" in codec.fields:
                pairs = SC.exact_pairs(recs, int(codec.exact_off))
                if pairs is None:
                    return None
                if not bool(np.isfinite(pairs).all()):
                    raise LayerSwapRefused(f"{MARK}: a form record of layer {layer} carries no finite exact scale pair")
            n = len(recs)
            src = np.asarray([int(r.data_ptr()) for r in recs], dtype=np.uint64)
            slots = np.arange(n, dtype=np.uint64)
            ops = SE.copy_ops(n * len(plan))
            nb = 0
            for fi, (db, off, nbf) in enumerate(plan):
                sl = slice(fi * n, (fi + 1) * n)
                ops["dst"][sl] = np.uint64(int(db.data_ptr())) + slots * np.uint64(int(db[0].numel()))
                ops["src"][sl] = src + np.uint64(int(off))
                ops["width"][sl] = int(nbf)
                nb += int(nbf) * n
            _tl = time.perf_counter()
            compute = torch.cuda.current_stream(self.device)
            after = compute
            if dep is not None:
                # (130) the engine records its event on the stream it is given: a stream that carries nothing but the wait for the block's last reader
                after = self._dep_stream()
                after.wait_event(dep)
            job = SE.submit_async(self.device, recs[0], ops, "pf2b_ahead", stream=int(after.cuda_stream))
            if job is None:
                st["lane_refused"] = int(st.get("lane_refused", 0)) + 1
                return None
            taken = True
            # the exact side tensors: on the copies' stream, behind the slots' last readers
            if dep is not None:
                cs.wait_event(dep)
            else:
                cs.wait_stream(compute)
            with torch.cuda.stream(cs):
                SC.land_sides(blk, recs, list(range(n)), codec)
            st["land"] += (time.perf_counter() - _tl) * 1e3
            st["waves"] += 1
            st["bytes"] += int(nb)
            st["landed"] += n
            st["lane"] = int(st.get("lane", 0)) + 1
            return {int(e): i for i, e in enumerate(exps)}, int(job), keys
        finally:
            if not taken:
                for k, r in zip(keys, recs):
                    if r is not None:
                        self.store.release_now(*k)

    @staticmethod
    def _lane_device_ok(plan: Any) -> bool:
        """The swap engine's lane copies between host memory and ONE card: the block's rows must lie on a card."""
        return bool(plan[0][0].is_cuda)

    def _ahead_job_taken(self, a: Dict[str, Any]) -> bool:
        """(123) the compute stream waits for the lane's job on the GPU; the records are free behind an event on it. -> False = the job failed."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_engine as SE

        job, keys = int(a["job"]), list(a.get("keys") or ())
        a["job"] = None
        compute = torch.cuda.current_stream(self.device)
        ok = bool(SE.async_after(job, int(compute.cuda_stream), "pf2b_ahead"))
        ev = torch.cuda.Event()
        ev.record(compute)
        for k in keys:
            self.store.release_after(k[0], k[1], ev)
        SE.async_release(job)
        if not ok:
            self.stats["lane_failed"] = int(self.stats.get("lane_failed", 0)) + 1
        return ok

    def _ahead_settle(self, a: Optional[Dict[str, Any]]) -> None:
        """(123) a layer landed ahead that is NOT taken (another layer follows, the card lost an expert, the episode ends): its lane job is
        waited for, then its records go back. Never raises."""
        if not a or a.get("job") is None:
            return
        try:
            from flliper.srt.layers.moe import formhp_swap_engine as SE

            job = int(a["job"])
            a["job"] = None
            SE.async_wait(job)
            SE.async_release(job)
        except Exception:  # noqa: BLE001
            pass
        for k in list(a.get("keys") or ()):
            try:
                self.store.release_now(*k)
            except Exception:  # noqa: BLE001
                pass

    # -- (310) the experts that live in a CPU row: from that row, converted on the card ------------------------------------------------------
    def _raw_split(self, layer: int, exps: Sequence[int]) -> Tuple[List[int], List[int], List[Any], Any]:
        """-> (the experts the store serves, the experts streamed from their CPU rows, those rows, the recheck token). Never raises: a source
        that cannot answer leaves every expert to the store."""
        if self.raw_fn is None or self.raw_mover is None or not exps or not raw_rows_on():
            return [int(e) for e in exps], [], [], None
        try:
            got = self.raw_fn(int(layer), exps)
        except Exception as exc:  # noqa: BLE001 -- named once; the store serves the layer as before
            if not self._raw_said:
                self._raw_said = True
                logger.warning("%s the CPU rows of layer %d could not be asked (%s: %s) -- every missing expert comes from the form store "
                               "(formhp-pf2b-rawrows-1128)", MARK, int(layer), type(exc).__name__, str(exc)[:160])
            return [int(e) for e in exps], [], [], None
        if not got or not got[0]:
            return [int(e) for e in exps], [], [], None
        raw = [int(e) for e in got[0]]
        rs = set(raw)
        return [int(e) for e in exps if int(e) not in rs], raw, list(got[1]), (list(got[2]), got[3])

    def _raw_land(self, layer: int, raw: Sequence[int], rows: Sequence[Any], chk: Any, blk: Any, base: int) -> Dict[int, int]:
        """The experts ``raw`` of ``layer`` from their CPU rows into the slots ``base ..`` of ``blk`` on the CURRENT stream: the rows' bytes go to
        the card by DMA (the rows are page-locked), ONE conversion launch a batch re-lays them, ``block_write_rows`` lands them with the
        exact-scale rule -- the parts of the room's hand-back fill (formhp_kv_elastic._fill_issue_one). No wait for the card. -> {expert: slot};
        raises when a batch does not land (the caller lets the store serve these experts)."""
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        st = self.stats
        t0 = time.perf_counter()
        bsz = raw_batch()
        nb = 0
        with _outside_pass_pool():               # the batch's transient is the stream's (booked: host_raw_mib), never a pass pool's
            for i in range(0, len(raw), bsz):
                part = list(rows[i: i + bsz])
                fields, exact = self.raw_mover.cpu_to_marlin_stacked(part)
                if not SC.block_write_rows(blk, list(range(int(base) + i, int(base) + i + len(part))), fields, exact):
                    raise LayerSwapRefused(f"{MARK}: {len(part)} converted CPU row(s) of layer {int(layer)} do not fit the stream block's slots")
                nb += sum(int(t.numel()) * int(t.element_size()) for t in fields.values())
                st["raw_launches"] += 1
                del fields, exact
        if chk is not None and chk[1] is not None:
            self._raw_chk.append([0, list(chk[0]), list(chk[1])])
        st["raw"] += len(raw)
        st["raw_bytes"] += int(nb)
        st["bytes"] += int(nb)
        st["landed"] += len(raw)
        st["raw_ms"] += (time.perf_counter() - t0) * 1e3
        return {int(e): int(base) + i for i, e in enumerate(raw)}

    def _raw_check(self, final: bool = False) -> None:
        """(310) the rows the stream read were not written since (formhp-rowseq-1028: a row's write sequence, odd while a copy into it runs).
        A CPU-tier expert's row is rewritten only after the table moved the expert elsewhere -- no such change belongs to an episode; this
        names the case instead of computing with a torn expert. Host numbers only, no wait for the card: an entry is looked at at the next two
        layer starts and at the episode's end (``final``: the copies' stream is drained by then)."""
        if not self._raw_chk:
            return
        fn = self.raw_seq_fn
        keep: List[List[Any]] = []
        torn: List[str] = []
        for ent in self._raw_chk:
            age, keys, seqs = ent
            if callable(fn):
                for (l, r, e), q in zip(keys, seqs):
                    try:
                        now = int(fn(int(l), int(r)))
                    except Exception:  # noqa: BLE001 -- unreadable: not claimed
                        continue
                    if now != int(q) or (int(q) & 1):
                        torn.append(f"layer={int(l)} expert={int(e)} cpu_row={int(r)} seq {int(q)}->{now}")
            ent[0] = int(age) + 1
            if not final and ent[0] < 2:
                keep.append(ent)
        self._raw_chk = keep
        if torn:
            self.stats["raw_torn"] += len(torn)
            raise LayerSwapRefused(f"{MARK}: {len(torn)} CPU row(s) the 5090's stream read were written while they were read (torn) -- the pass "
                                   "ends by name instead of a wrong answer (formhp-pf2b-rawrows-1128): " + "; ".join(torn[:4]))

    def _land_layer(self, layer: int, exps: Sequence[int], codec: Any, blk: Any, plan: Any) -> Dict[int, int]:
        """The missing experts ``exps`` of ``layer`` into ``blk`` on the CURRENT stream; -> {expert: slot}. (310) the experts that live in a CPU
        row come from that row, behind the store's (:meth:`_raw_land`); a raw landing that fails is named once and the store serves them."""
        ring, raw, rows, chk = self._raw_split(int(layer), exps)
        slot_of = self._land_store(int(layer), ring, codec, blk, plan, 0)
        if raw:
            try:
                slot_of.update(self._raw_land(int(layer), raw, rows, chk, blk, len(ring)))
            except Exception as exc:  # noqa: BLE001 -- the store has every expert (the ring, else the form file)
                self.stats["raw_failed"] += len(raw)
                if not self._raw_said:
                    self._raw_said = True
                    logger.warning("%s layer %d: %d expert(s) could not be streamed from their CPU rows (%s: %s) -- the form store serves them "
                                   "(formhp-pf2b-rawrows-1128)", MARK, int(layer), len(raw), type(exc).__name__, str(exc)[:200])
                slot_of.update(self._land_store(int(layer), raw, codec, blk, plan, len(ring)))
        return slot_of

    def _land_store(self, layer: int, exps: Sequence[int], codec: Any, blk: Any, plan: Any, base: int = 0) -> Dict[int, int]:
        """The records of ``exps`` of ``layer`` into the slots ``base ..`` of ``blk`` on the CURRENT stream, in waves of ``wave``; -> {expert: slot}.

        (102) in waves, each released behind its copies' event: the store's file reader serves a record from a staging block of 128
        (formhp_pf2b_formdirect: "every one of the 128 staging records is held and no copy is pending" when one call asks for more -- Z1C21, the
        boot's first stage pass, the take-over's reads still in flight: the pass was aborted). (109) a wave's records in the order they lie in host
        memory: consecutive ring slots go to consecutive block slots, land_records copies such a run with one 2D copy per field."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        st = self.stats
        slot_of: Dict[int, int] = {}
        for a_ in range(0, len(exps), max(1, int(self.wave))):
            part = list(exps[a_: a_ + max(1, int(self.wave))])
            keys = [(int(layer), int(e)) for e in part]
            slots = list(range(int(base) + a_, int(base) + a_ + len(part)))
            _t = time.perf_counter()
            recs = self.store.get_many(keys)
            _tl = time.perf_counter()
            st["get"] += (_tl - _t) * 1e3
            try:
                if all(r is not None for r in recs):
                    order_ = sorted(range(len(recs)), key=lambda i_: int(recs[i_].data_ptr()))
                    part = [part[i_] for i_ in order_]
                    keys = [keys[i_] for i_ in order_]
                    recs = [recs[i_] for i_ in order_]
            except Exception:  # noqa: BLE001 -- a record without an address (a test's stand-in): the order of the list
                pass
            nb = 0
            try:
                if any(r is None for r in recs):
                    bad = [k for k, r in zip(keys, recs) if r is None][:3]
                    raise LayerSwapRefused(f"{MARK}: the form ring has no readable record of {bad} (layer {layer})")
                if "gs13" in codec.fields:
                    eo = int(codec.exact_off)     # the exact fp32 global-scale pair of each record (no precision change, rule 04.11.)
                    pairs = SC.exact_pairs(recs, eo) if callable(getattr(SC, "exact_pairs", None)) else None     # (112) one read a wave
                    if pairs is not None:
                        import numpy as _np

                        fin = bool(_np.isfinite(pairs).all())
                    else:
                        fin = all(bool(torch.isfinite(r[eo:eo + 8].view(torch.float32)).all()) for r in recs)
                    if not fin:
                        raise LayerSwapRefused(f"{MARK}: a form record of layer {layer} carries no finite exact scale pair")
                nb = SC.land_records(blk, plan, recs, slots, codec)
                st["land"] += (time.perf_counter() - _tl) * 1e3
            finally:
                _tr = time.perf_counter()
                ev = None
                if getattr(self.device, "type", str(self.device)) == "cuda":
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(self.device))
                for k, r in zip(keys, recs):
                    if r is None:
                        continue
                    if ev is not None:
                        self.store.release_after(k[0], k[1], ev)
                    else:
                        self.store.release_now(*k)
                st["rel"] += (time.perf_counter() - _tr) * 1e3
            for e_, sl_ in zip(part, slots):
                slot_of[int(e_)] = int(sl_)
            st["waves"] += 1
            st["bytes"] += int(nb)
            st["landed"] += len(part)
        return slot_of

    def __call__(self, layer: int, h: Any, ids: Any, w: Any, want: Any) -> Any:
        """fp32 [T, H]: the partial of the lanes ``want`` (bool [T, K]) of ``ids`` / ``w``; None when no lane is wanted.

        formhp-pf2b-pieces-1123 (54), plan step 3: the block holds
        ``cap`` experts (default every expert of a layer, 512) and remembers which experts of the CURRENT layer it carries. A call for the same layer
        (the next block of the piece: the 5090 runs a pass layer by layer over its blocks, formhp_pf2b_exec._PassRunner) lands only the experts it does
        not carry yet and computes all wanted lanes in ONE tier call; a call for another layer starts over. Z1B80: "streamed ... experts=287766
        (12512 per block) gib=741.0 ... ms=300669" of a 310.9 s episode -- the same ~465 experts of a layer landed again for every 2048-row block."""
        import torch

        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        if self.missing_fn is not None and not self.keep_over and self._whole_skip != int(layer) and layer_whole_on():
            y = self._whole(int(layer), h, ids, w, want)
            if y is not _NOT_WHOLE:
                return y
        if not bool(want.any()):
            return None
        self._free_ev = {}                     # (130) this path's tier calls record no event: the next copies wait for the compute stream
        t0 = time.perf_counter()
        tier_fn = self.tier_fn
        if tier_fn is None:
            from flliper.srt.layers.moe.formhp_cold_stream import _default_tier_fn as tier_fn
        codec = self.codec_fn(int(layer))
        blk = self._block(codec)
        st = self.stats
        _t = time.perf_counter()
        experts = torch.unique(ids[want]).to(torch.int64).cpu().tolist()
        _n = time.perf_counter()
        st["sync"] += (_n - _t) * 1e3
        # (79) what the room cache carries of this layer is neither landed again nor in the layer's block; what it can still take is landed into it first
        cat = self._cat.get(int(layer)) or {}
        if self.cache_on and self._cfull is None:
            took = self._cache_take(int(layer), [e for e in experts if e not in cat and (self._layer != int(layer) or e not in self._slot)], codec)
            if took:
                cat = self._cat.get(int(layer)) or {}
        in_cache = [e for e in experts if e in cat]
        if in_cache:
            st["cache_hits"] += len(in_cache)
            experts = [e for e in experts if e not in cat]
        base = 0                      # the first slot of the waves that are computed and overwritten
        if self.keep_over:
            # (86) the layer's stream may be larger than the block: ``cap - scratch`` experts stay landed for the layer, the rest of a call goes through
            # the ``scratch`` slots at the block's end in waves
            if self._layer != int(layer):
                self._layer, self._slot = int(layer), {}
                st["resets"] += 1
            n_all = int(self.layer_total(int(layer))) if callable(self.layer_total) else 0
            n_all = max(n_all, len(set(self._slot) | set(experts)))
            scratch = 0 if n_all <= self.cap else min(max(1, self.wave), max(1, self.cap // 2), max(8, n_all - self.cap))
            base = self.cap - scratch
            if len(self._slot) > base:
                # the layer's total was not known before (no ``layer_total``): what sits in the scratch slots is no kept expert any more
                self._slot = {e: sl_ for e, sl_ in self._slot.items() if sl_ < base}
            missing = [e for e in experts if e not in self._slot]
            n_keep = max(0, min(len(missing), base - len(self._slot)))
            jobs = [(missing[a_: min(a_ + self.wave, n_keep)], True) for a_ in range(0, n_keep, self.wave)]
            jobs += [(missing[a_: a_ + scratch], False) for a_ in range(n_keep, len(missing), max(1, scratch))]
        else:
            if self._layer != int(layer) or len(experts) > self.cap:
                self._layer, self._slot = int(layer), {}
                st["resets"] += 1
            missing = [e for e in experts if e not in self._slot]
            if len(self._slot) + len(missing) > self.cap:
                # the block is full of experts this call does not need all of (cap below a layer's experts): start over with this call's experts
                self._slot, missing = {}, list(experts)
                st["resets"] += 1
            # more experts than the block holds (cap < a layer's experts): wave by wave, each wave computed and overwritten
            jobs = [(missing[a_: a_ + self.wave], len(experts) <= self.cap) for a_ in range(0, len(missing), self.wave)]
        st["reused"] += len(experts) - len(missing)
        pre = getattr(self.store, "ready_or_prefetch", None)
        if callable(pre) and missing:
            try:   # the ring's background readers start on the layer's missing experts now (the waves below then find most records in host RAM)
                pre([(int(layer), int(e)) for e in missing])
            except Exception:  # noqa: BLE001 -- a hint
                pass
        st["pre"] += (time.perf_counter() - _n) * 1e3
        wf = torch.where(want, w.to(torch.float32), torch.zeros_like(w, dtype=torch.float32))
        safe = ids.clamp(min=0).long()
        out = None
        cuda = getattr(self.device, "type", str(self.device)) == "cuda"

        def tier(exps: Sequence[int], slots: Sequence[int], block: Any = None) -> Any:
            _tt = time.perf_counter()
            lut = torch.full((self.n_experts,), -1, dtype=torch.int32, device=ids.device)
            lut[torch.tensor(list(exps), dtype=torch.int64, device=ids.device)] = torch.tensor(list(slots), dtype=torch.int32, device=ids.device)
            sl = lut[safe]
            ok = want & (sl >= 0)
            y = tier_fn(blk if block is None else block, h, torch.where(ok, sl, torch.full_like(sl, -1)), torch.where(ok, wf, torch.zeros_like(wf)))
            st["tier"] += (time.perf_counter() - _tt) * 1e3
            return y

        if in_cache:
            # one tier call per cache block that carries experts of this layer (as a stage card's pool blocks: formhp_pf2b_lbpool.pool_parts)
            by_blk: Dict[int, List[Tuple[int, int]]] = {}
            for e in in_cache:
                bi, sl_ = cat[e]
                by_blk.setdefault(bi, []).append((int(e), int(sl_)))
            for bi in sorted(by_blk):
                y = tier([e for e, _s in by_blk[bi]], [s_ for _e, s_ in by_blk[bi]], self._cblocks[bi][0])
                out = y if out is None else out + y
                st["cache_tier"] += 1

        for part, stays in jobs:
            keys = [(int(layer), int(e)) for e in part]
            slots = list(range(len(self._slot), len(self._slot) + len(part))) if stays else list(range(base, base + len(part)))
            _t = time.perf_counter()
            recs = self.store.get_many(keys)
            _tl = time.perf_counter()
            st["get"] += (_tl - _t) * 1e3
            try:
                if any(r is None for r in recs):
                    bad = [k for k, r in zip(keys, recs) if r is None][:3]
                    raise LayerSwapRefused(f"{MARK}: the form ring has no readable record of {bad} (layer {layer})")
                if "gs13" in codec.fields:
                    eo = int(codec.exact_off)     # the exact fp32 global-scale pair of each record (formhp_cold_stream._form_grouped's check: no precision change, rule 04.11.)
                    if not all(bool(torch.isfinite(r[eo:eo + 8].view(torch.float32)).all()) for r in recs):
                        raise LayerSwapRefused(f"{MARK}: a form record of layer {layer} carries no finite exact scale pair")
                nb = SC.land_records(blk, self.plan, recs, slots, codec)
                st["land"] += (time.perf_counter() - _tl) * 1e3
            finally:
                _tr = time.perf_counter()
                ev = None
                if cuda:
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(self.device))
                for k, r in zip(keys, recs):
                    if r is None:
                        continue
                    if ev is not None:
                        self.store.release_after(k[0], k[1], ev)
                    else:
                        self.store.release_now(*k)
                st["rel"] += (time.perf_counter() - _tr) * 1e3
            if not stays:
                y = tier(part, slots)
                out = y if out is None else out + y
            else:
                for e, sl_ in zip(part, slots):
                    self._slot[int(e)] = int(sl_)
            self.stats["waves"] += 1
            self.stats["bytes"] += int(nb)
            st["landed"] += len(part)
        held = [e for e in experts if e in self._slot]
        if held:
            y = tier(held, [self._slot[int(e)] for e in held])             # ONE tier call over everything the block carries of this layer
            out = y if out is None else out + y
        ahead = getattr(self.store, "read_ahead", None)
        if callable(ahead) and self.next_fn is not None:
            # (59) the next layer's records are read into the host's staging slots from NOW on (this layer's copies are issued; its later blocks only
            # compute): every call asks again -- the slots this layer's copies still held at its first call are free by the next one. A hint: never raises.
            try:
                nxt, exps = self.next_fn(int(layer))
                st["ahead"] += int(ahead([(int(nxt), int(e)) for e in exps]) or 0)
            except Exception:  # noqa: BLE001
                pass
        self.stats["layers"] += 1
        self.stats["experts"] += len(experts)
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out


def tier_counts(T: Any, layers: Sequence[int]) -> Dict[str, int]:
    """formhp-pf2b-where-1123 (61): {tier name: experts} of ``layers`` in the host's tier table ``T`` ([layers, experts] of tier codes)."""
    from flliper.srt.formhp_placement import tier_name

    t = np.asarray(T)[list(int(l) for l in layers)].astype(np.int64).reshape(-1)
    codes, n = np.unique(t, return_counts=True)
    return {str(tier_name(int(c))): int(k) for c, k in zip(codes.tolist(), n.tolist())}


def where_line(T: Any, by_card: Mapping[int, Sequence[int]], tier_of_card: Mapping[int, int]) -> str:
    """Per stage card: of the experts of ITS layers how many lie on which tier now ("own" = the card itself)."""
    from flliper.srt.formhp_placement import tier_name

    parts = []
    for card in sorted(by_card):
        lays = [int(l) for l in by_card[card]]
        cnt = tier_counts(T, lays)
        own = str(tier_name(int(tier_of_card.get(int(card), -1))))
        mine = int(cnt.pop(own, 0))
        rest = " ".join(f"{k}={v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]))
        parts.append(f"card={card} layers={len(lays)} experts={mine + sum(cnt.values())}: own={mine} {rest}")
    return " | ".join(parts)


#: formhp-pf2b-hostresident-1125 (231), a TEST switch (default 1 = as before): 0 = the 5090 computes its stage layers WITHOUT the experts the tier map
#: calls resident on it -- every lane goes to its pool rows or the form stream. Read at every call (the runtime switch file: A against B in one boot).
#: Why: Z1D33 after its restart (88ed535901, D log ..._212309), episode 11: the answer '0.005 Sekunden' for '0.03 s' -- the ONE episode of
#: that boot whose room did not grow ("CHUNK-ROOM host expert slots stay at 8448 MiB ... (deadband)") and that ran from its READY to its end with
#: "HOST-CENSUS ... resident=221 (2 %)"; episodes 6, 8, 9, 10, 12 (answers right): the room grew at the READY, "FOREIGN-ROWS home: 4-12 row(s)",
#: "resident=26 (0 %)" at the end. Whether the resident lanes are the cause is NOT proven: this switch is how it is measured.
HOST_RESIDENT_ENV = "FLLIPER_FORMHP_PF2B_LB_HOST_RESIDENT"
_RESIDENT_OFF: Dict[str, int] = {"calls": 0}


def host_resident_on() -> bool:
    return str(os.environ.get(HOST_RESIDENT_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def host_census(rt: Any, host_tier: int, pool_fn: Optional[Callable[[], Optional[HostPool]]] = None) -> Callable[[int], Tuple[int, List[int], List[Tuple[int, int]]]]:
    """StageMoeLocal's census on the 5090: every expert of a layer is computable here -- resident, in a row of its pool ((128): taken card -> card for
    the episode, counted with the resident ones) or streamed from the form ring (the list)."""
    def fn(layer: int) -> Tuple[int, List[int], List[Tuple[int, int]]]:
        tier_of = rt.tier_map.host_tables()[0]
        row = tier_of[int(layer)]
        t = np.asarray(row.cpu() if hasattr(row, "cpu") else row).astype(np.int64).reshape(-1)
        own = t == int(host_tier)
        if not host_resident_on():
            own = np.zeros_like(own)             # (231) the test: nothing counts as resident, the stream lands the layer whole
        pool = pool_fn() if pool_fn is not None else None
        if pool is not None:
            own = own | pool.has(int(layer))[: t.shape[0]]
        return int(own.sum()), [int(e) for e in np.flatnonzero(~own).tolist()], []

    return fn


def host_parts(rt: Any, wave: FormWave, host_tier: int, pool_fn: Optional[Callable[[], Optional[HostPool]]] = None) -> Callable[..., Tuple[Any, Any]]:
    """StageMoeLocal's parts on the 5090: the host tier's call for the lanes the LIVE map calls resident at this call (a room lend may have moved an
    expert off the card since the placement), (128) the same tier call over every block of its pool that carries experts of the layer
    (formhp_pf2b_lbpool.pool_parts' loop: the stage cards compute their pool rows this way), the form stream for every other lane."""
    import torch

    from flliper.srt.formhp_worker_forward import tier_inputs

    def fn(layer: int, h: Any, ids: Any, w: Any, host_rows: Any = None):
        cls = rt.tier_map.classify(int(layer), ids, **_noread())     # (101) no range read: the thread does not wait for the card at every layer
        slots, weights = tier_inputs(cls, int(host_tier), w)
        if not host_resident_on():
            # (231) the test: no lane is taken from a resident row -- the tier call runs with every lane off (its zeros keep the shapes), the
            # lanes go to the pool rows / the form stream below
            slots = torch.full_like(slots, -1)
            weights = torch.zeros_like(weights)
            _RESIDENT_OFF["calls"] += 1
        own = rt.host_experts(int(layer), h, slots, weights)
        want = (slots < 0) & (ids >= 0)
        pooled = None
        pool = pool_fn() if pool_fn is not None else None
        if pool is not None and pool.live(int(layer)):
            safe = ids.clamp(min=0).long()
            pool.stats["calls"] += 1
            for p, lut in pool.luts(int(layer), ids.device):
                s_ = lut[safe]
                ok = (s_ >= 0) & want
                part = rt.host_experts(int(p), h, torch.where(ok, s_, torch.full_like(s_, -1)).to(torch.int32),
                                       torch.where(ok, w.to(weights.dtype), torch.zeros_like(weights)))
                pooled = part if pooled is None else pooled + part
                want = want & ~ok
                pool.stats["tier_calls"] += 1
        rest = wave(int(layer), h, ids, w, want)
        if pooled is not None:
            rest = pooled if rest is None else rest.to(torch.float32) + pooled.to(torch.float32)
        return own, rest

    return fn


def host_sender(rt: Any, layers: Sequence[int], *, store: Any, codec_fn: Any, device: Any, hidden: int, host_tier: int = 0, episode: int = 0,
                wave: int = 0, pool_fn: Optional[Callable[[], Optional[HostPool]]] = None) -> Any:
    """The 5090's stage sender of a layer-bound episode (formhp_pf2b_sender.StageMoeLocal at the seam of formhp_host_mlp). (128) ``pool_fn() ->`` the
    episode's :class:`HostPool` or None (read at every call: the placement makes it, the put-back takes it away)."""
    from flliper.srt import formhp_pf2b_sender as SD

    fw = FormWave(store, codec_fn, device, wave=wave)
    st = SD.StageMoeLocal(0, census=host_census(rt, host_tier, pool_fn), parts=host_parts(rt, fw, host_tier, pool_fn), hidden=int(hidden),
                          route_fn=lambda mlp, hs, fb: rt.route_fn(mlp, hs, fb), shared_fn=lambda mlp, hs: rt.shared_fn(mlp, hs),
                          layer_of=rt.layer_ordinal, layers=layers, card="5090", episode=int(episode))
    st.form_wave = fw
    census = host_census(rt, host_tier, pool_fn)

    def next_of(layer: int) -> Tuple[int, List[int]]:
        """(59) the layer the 5090 computes after ``layer`` -- the next of its stage layers (``fw.layers``, set by the executor), after the last one the first
        again (the next pass begins there); without the list: layer + 1 -- and the experts of it the card does not hold now."""
        lays = list(getattr(fw, "layers", None) or ())
        if int(layer) in lays:
            nxt = lays[(lays.index(int(layer)) + 1) % len(lays)]
        else:
            nxt = int(layer) + 1
        return int(nxt), census(int(nxt))[1]

    fw.next_fn = next_of
    fw.missing_fn = lambda layer: census(int(layer))[1]      # (97) the layer's experts the card does not hold now: landed whole at the layer's first call
    raw_fn, mover, seq_fn, why = host_raw_source(rt)
    fw.raw_fn, fw.raw_mover, fw.raw_seq_fn = raw_fn, mover, seq_fn
    logger.info("%s episode=%d 5090 stream: the experts that live in a CPU row are %s (formhp-pf2b-rawrows-1128; %s=0 = every missing expert "
                "from the form store)", MARK, int(episode),
                f"streamed from that row and re-laid on the card, {raw_batch()} a launch ({host_raw_mib():.0f} MiB booked with the stream)"
                if raw_fn is not None else f"asked of the form store as before ({why})", RAW_ROWS_ENV)
    return st


def host_raw_source(rt: Any, store: Any = None) -> Tuple[Any, Any, Any, str]:
    """(310) what the 5090's stream needs to take an expert from its CPU row: ``(raw_fn, the cascade's card mover, row_seq, '')`` or
    ``(None, None, None, why not)``. ``store`` = the cascade's ``HostSwapStore`` (default: the registered host cascade's). Never raises.

    ``raw_fn(layer, experts)``: the experts of the list the LIVE tier table places in the CPU tier whose row holds bytes (``_filled``) and is
    not being written (an even write sequence) -- with the row objects, the (layer, row, expert) keys and the sequences read BEFORE the rows
    are read (FormWave._raw_check compares them afterwards)."""
    if not raw_rows_on():
        return None, None, None, f"{RAW_ROWS_ENV}=0"
    try:
        from flliper.srt.formhp_placement import TIER_CPU

        if store is None:
            from flliper.srt import formhp_pf2b_boot as BT

            store = getattr(BT.host_cascade(), "store", None)
        cpu = getattr(store, "cpu", None)
        if store is None or cpu is None:
            return None, None, None, "no host cascade store with CPU rows"
        from flliper.srt import formhp_kv_elastic as KE

        mover = KE.fill_mover(store)
        if mover is None:
            return None, None, None, "the cascade's mover does not convert on the card"
        seq = getattr(store, "row_seq", None)
        seq_fn = seq if callable(seq) else None
    except Exception as exc:  # noqa: BLE001
        return None, None, None, f"{type(exc).__name__}: {str(exc)[:120]}"

    def raw_fn(layer: int, exps: Sequence[int]) -> Any:
        tabs = rt.tier_map.host_tables()
        t_row, c_row = tabs[0][int(layer)], tabs[2][int(layer)]
        tier = np.asarray(t_row.cpu() if hasattr(t_row, "cpu") else t_row).astype(np.int64).reshape(-1)
        crow = np.asarray(c_row.cpu() if hasattr(c_row, "cpu") else c_row).astype(np.int64).reshape(-1)
        try:
            rows_l = cpu[int(layer)]
        except (KeyError, IndexError):
            return None
        es: List[int] = []
        rows: List[Any] = []
        keys: List[Tuple[int, int, int]] = []
        seqs: List[int] = []
        for e in exps:
            e = int(e)
            if not 0 <= e < tier.shape[0] or int(tier[e]) != int(TIER_CPU):
                continue
            r = int(crow[e])
            if not 0 <= r < len(rows_l):
                continue
            row = rows_l[r]
            if not getattr(row, "_filled", False):
                continue
            q = int(seq_fn(int(layer), r)) if seq_fn is not None else 0
            if q & 1:
                continue                         # a copy into the row runs now: the store serves this expert
            es.append(e)
            rows.append(row)
            keys.append((int(layer), r, e))
            seqs.append(q)
        return (es, rows, keys, seqs if seq_fn is not None else None) if es else None

    return raw_fn, mover, seq_fn, ""
