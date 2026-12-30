# SPDX-License-Identifier: Apache-2.0
"""Where a change between the phases calls :mod:`flliper.srt.pdflip.direct_handover` and, on the way back, :mod:`flliper.srt.pdflip.direct_back`: the ranks' side of each step, bound to the
scheduler, the memory saver, the lanes of the weights and the card's credit. One line in the weight updater a step. What goes wrong costs the change its direct way and nothing else, on
every rank or on none: it is said where it happens, the lanes are carried to a clean end for the weights behind it, and the arena gives those rows. Only an
error that has killed the CUDA context is more than that (``note_poison``): the rank votes against the leg it is in and begins no other. The ranks
vote twice: that everything came (:func:`agreed`), and that all of it is in place (:func:`settle`). Before the first of them a rank writes into its own
places and nowhere else, each looked at before, and only the vote gives them out.

Nothing of the change waits for these pieces that does not have to. On a lane between two cards the weights come behind them (:func:`lane_over`, and the
turns of the receiver); the piece that stays on its card, the driver's work for the places and the looks at them run on threads beside the weights. What is
taken beside them stands in the card's book (:func:`flliper.srt.pdflip.wake_room.hold`), and where the room is short the weights' own staging waits for it
(:func:`given_all`).

    group P   flush of the change      :func:`want`, :func:`collect`   the rows of what was read, before the tree forgets them
              kv release               :func:`pack`                    the parcels, before the pool is unmapped (:func:`pool_gone` behind it)
              its answer               :func:`given`                   what they hold, what fits
              weights leg              :func:`give`                    onto the lanes, before its preparation; :func:`lane_over` a lane, :func:`given_all` the leg
    group D   kv release, its answer   :func:`given`                   how this rank owns its rows (P needs it at the next change)
              weights leg, first       :func:`count`, :func:`take`     the places planned and booked; mapped, looked at and filled beside the weights
              kv resume                :func:`missing`, :func:`arrived` every byte there, the rest of the pool mapped; :func:`agreed`: by every rank
              pools cleared            :func:`spare`, :func:`settle`   around the places

From D to P the same steps have the groups the other way round. P says at its own sleep what it needs at its next wake, D packs what it is told or what was used last (:func:`note`), and the front
counts the room, because the order of the weights' pieces belongs to it. P's stages have no vote among them: each takes what came to it.

On a lane the parcel has its place behind the first piece of the weights that its card has for another one (:meth:`flliper.srt.pdflip.direct_handover.Sheet.turn`), or in front of all of them: the
sheet says which, so both ends of a lane go by one word. On the giving side :func:`piece_over` tells it that its turn has come, and :func:`lane_over` holds the next piece until it is through.
"""
from __future__ import annotations

import dataclasses
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from flliper.srt.formhp_swallowed import note_poison
from flliper.srt.pdflip import direct_back as DB
from flliper.srt.pdflip import direct_handover as DH
from flliper.srt.pdflip import wake_room as WR
from flliper.srt.pdflip.host_pause import ended, until

logger = logging.getLogger(__name__)

MARK = DH.MARK
KV_TAG = "kv_cache"
#: how long one credit of these pieces is waited for; whoever waits longer hangs up, and both sides go on without them
BUDGET_S = 10.0
#: in these budgets, how long somebody waits at most for what another thread of this rank does: that a parcel's turn comes on its lane (the rank that takes it has hung up by then); that one step is
#: over, a parcel on one lane or the places mapped; that everything is, the word of the rank on this card among it (12 of them). Each is more than what it waits for may take, so the first to give up
#: is the one that knows why.
TURN, STEP, ALL = 2, 6, 18
#: the requests a flush of the change has named, None where it was no such flush: group D gives something also where it names nobody
_WANTED: Optional[List[str]] = None


def _group() -> str:
    """The group this process belongs to, where only the scheduler is at hand."""
    from flliper.srt.managers.pdflip_memory_saver import pdflip_group_name

    return str(pdflip_group_name() or "")


def _quiet(what: str, exc: BaseException) -> None:
    note_poison(f"{MARK} {what}", exc)
    logger.warning("%s %s: %s: %s -- the arena gives these rows", MARK, what, type(exc).__name__, exc, exc_info=not isinstance(exc, DH.Refused))


def _flip(recv_req) -> int:
    from flliper.srt.managers.scheduler_components.weight_updater import _pdflip_flip_index_of

    return int(_pdflip_flip_index_of(getattr(recv_req, "epoch", None)))


def _carried(recv_req) -> Dict[str, Any]:
    return getattr(recv_req, "direct", None) or {}


def _weights(wu) -> Dict[str, int]:
    """The bytes of each piece of the weights this rank holds."""
    from flliper.srt.managers import pdflip_memory_saver as ms

    _layers, chunks = ms.weight_chunk_geometry()
    return {} if int(chunks) <= 0 else {t: int(wu._pdflip_tag_bytes(t) or 0) for t in ms.weights_family_tags(int(chunks))}


def _stays(wu) -> Optional[Dict[str, int]]:
    """{piece of the weights: the bytes of it that stay on this card when this group falls asleep}, None as long as that is not planned."""
    from flliper.srt.pdflip.weight_exchange_shadow import HOOK_SOURCE

    rank = int(wu._pdflip_rank())
    return wu._pdflip_oncard_sizes(HOOK_SOURCE, wu._pdflip_group_name(), rank, rank)


_keep = WR.keep


def _line(wu) -> int:
    """What the pieces of the weights leave free on this card (:func:`flliper.srt.pdflip.wake_room.line`)."""
    line = WR.line(wu)
    return max(_keep(wu), int(wu._pdflip_corridor_floor_bytes() or 0)) if line is None else line


def _room(wu, need: int, wait_s: float) -> Optional[int]:
    """The bytes that may be taken on this card now, None where nobody can say; where they are fewer than ``need``, a moment for what is still being given back."""
    t0, keep = time.monotonic(), _keep(wu)
    while True:
        free = wu._pdflip_free_bytes()
        if free is None or int(free) - keep >= int(need) or time.monotonic() - t0 > wait_s:
            return None if free is None else int(free) - keep
        time.sleep(0.002)


def _beside() -> bool:
    """Whether the weights go on beside what goes from card to card. Asked once a leg, each side for itself: off, a side begins with them when all of it is over there."""
    return WR.on("FLLIPER_PDFLIP_DIRECT_BESIDE")


def _of(sched, name: str):
    """What this change has left on the scheduler, None without a scheduler and before the first one. (Not for the updater: its fields are fixed.)"""
    return None if sched is None else vars(sched).get(name)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the lanes
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def lanes_of(rank: int, role: str) -> Dict[int, str]:
    """{the other card: lane} of this rank's lanes between the cards in one direction."""
    from flliper.srt.pdflip import weight_exchange_region as xr

    mine, other = (0, 1) if role == "src" else (1, 0)
    return {int(p[other]): f"p{k}" for k, p in enumerate(xr.CROSS_PAIRS) if int(p[mine]) == int(rank)}


def _carry(wu, flip: int, role: str, no_write=None, over_ram=None, sheet: Optional[DH.Sheet] = None):
    """One lane, from the first piece to the last, through the weights' own code. The change can do without these pieces: whatever happens is told to
    ``failed``, and the lane is clean for the weights behind them (``on_fail`` of :func:`flliper.srt.pdflip.bar1_lanes.run_bar1_units`). ``no_write()``, asked
    when the lane begins: the names that are taken off it and written nowhere. ``sheet``: when a lane's turn is; without one, in front of the weights."""
    from flliper.srt.pdflip import bar1_lanes as b1
    from flliper.srt.pdflip import weight_exchange_bounce as bx

    lanes, dev, ops = wu._pdflip_bar1, int(torch.cuda.current_device()), wu._pdflip_xchg_device_ops()
    by_card, seq = lanes_of(wu._pdflip_rank(), role), f"{flip}-{DH.TAG}"

    def told(line: str) -> None:
        """The lane's own words, and of its last one the way: bytes over the time from the first free slot on."""
        logger.info("%s", line)
        got = re.search(r"lane-time lane=(\w+) .* bytes=(\d+) .* xfer_GBs=([\d.]+)", line)
        if got and role == "src":
            s, r = next((s, r) for (s, r) in ((int(wu._pdflip_rank()), c) for c, lk in by_card.items() if lk == got[1]))
            DH.said_way(s, r, int(got[2]), int(got[2]) / 1e9 / max(float(got[3]), 1e-3), f"barlink, lane {got[1]}")

    def turn_away(lane: str, why: str) -> None:
        """Nothing can be taken off this lane here: who is about to put something on it hears that now, not when its patience ends. Who has given it up already has made a new connection, and that one is the weights'."""
        try:
            if lanes.lane_mode(lane, "dst", seq=seq, liveness=wu._pdflip_cocard_peer_alive, timeout_s=BUDGET_S) == b1.MODE_BAR1:
                chan = lanes.channel(lane, "dst")
                if lanes.given_up(lane, seq) is None:
                    lanes.hang_up(lane, "dst", chan, why)
        except Exception as exc:  # noqa: BLE001 -- it hears it when it has waited
            note_poison(f"{MARK} lane {lane} turned away", exc)
            logger.error("%s ERROR lane %s cannot be turned away: %s: %s", MARK, lane, type(exc).__name__, exc)

    def carry(s: int, r: int, pieces, failed) -> None:
        lane, asked = by_card[r if role == "src" else s], False
        turn = (flip, DH.TURN if sheet is None else sheet.turn(s))
        try:
            torch.cuda.set_device(dev)
            ops.set_device(dev)
            descs = pieces()
            if not descs:
                return
            asked = True
            mode = lanes.lane_mode(lane, role, seq=seq, liveness=wu._pdflip_cocard_peer_alive, timeout_s=BUDGET_S)
            if mode != b1.MODE_BAR1:
                failed(f"stage {s} -> rank {r}: lane {lane} brings nothing ({mode})")
                return
            why = b1.run_bar1_units(descs, ops, lanes=lanes, lane_key=lane, role=role, seq=seq, phase=bx.PHASE_DEPOSIT if role == "src" else bx.PHASE_COLLECT,
                                    order_key=turn if role == "dst" else None, no_write=None if no_write is None else no_write(), liveness=wu._pdflip_cocard_peer_alive, budget_s=BUDGET_S,
                                    device=dev, log=told, over_ram=over_ram, on_fail=lambda text: failed(f"stage {s} -> rank {r}: {text}"))
            assert not why, why
        except Exception as exc:  # noqa: BLE001 -- told, and the other side is not left waiting
            note_poison(f"{MARK} stage {s} -> rank {r}", exc)
            failed(f"stage {s} -> rank {r}: {type(exc).__name__}: {exc}")
            if role == "src" and not asked:
                lanes.decline(lane, seq, f"{type(exc).__name__}: {exc}")
            elif role == "dst" and not asked:
                turn_away(lane, f"{type(exc).__name__}: {exc}")
        finally:
            if role == "dst":
                lanes.leave_turn(lane, turn)          # also where nothing came over it: the weights wait behind this turn
    return carry


def _copied(wu, flip: int) -> None:
    """The stage on this card hears that nobody here reads its parcel any more, whatever became of it. Without this word it waits for minutes, so it is tried more than once."""
    from flliper.srt.pdflip import bar1_lanes as b1

    for again_s in (0.02, 0.2, 2.0, None):
        try:
            b1.post_flag(_flag_dir(wu), "copied", flip, 0)
            return
        except Exception as exc:  # noqa: BLE001 -- said, and the leg goes on
            if again_s is None:
                note_poison(f"{MARK} rank {wu._pdflip_rank()}, the word that its parcel is free", exc)
                logger.error("%s ERROR rank %d: the stage on this card cannot be told that its parcel is free: %s: %s", MARK, int(wu._pdflip_rank()), type(exc).__name__, exc)
                return
            time.sleep(again_s)


def _flag_dir(wu) -> str:
    """The folder in which the two groups' processes on one card tell each other that a parcel is copied."""
    from flliper.srt.pdflip import bar1_lanes as b1

    return b1.flag_dir(wu._pdflip_bar1.boot_nonce, f"c{int(wu._pdflip_rank())}-{DH.TAG}", "D", wu._pdflip_bar1.root)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group P
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def want(sched, rids: Optional[Sequence[str]]) -> None:
    """The front's flush of a change names the conversations that go on in the group that wakes; every rank gets the same request."""
    global _WANTED
    rids = [str(r) for r in rids or ()]
    old = _of(sched, "_direct_giver")
    if old is not None and rids == (old.asked if isinstance(old, DB.Giver) else [it.rid for it in old.items] + [x[0] for x in old.left]):
        return                                    # the front asks again until the group is idle; this is noted already
    _WANTED = rids if rids or _group() == "D" else None
    _drop(sched)


def note(sched, rid: str, node) -> None:
    """Group D has looked up a request that may go on in group P: where it would go on from (pdflip/d_match_probe.py)."""
    if _wanted_here(DB.SWITCH) and node is not None and getattr(sched, "tree_cache", None) is not None:
        DB.note(sched.tree_cache, rid, node)


def looked_up(sched, rid: str, found: Sequence[Any]) -> None:
    """The front has asked group D how much of a request it has: ``found`` = the node the request would go on from with what lies on its cards. If it waits for group P at the next change, that goes along.
    The answer to the front does not hang on this."""
    try:
        from flliper.srt.pdflip.d_match_probe import PROBE_RID_SUFFIX

        note(sched, str(rid).removesuffix(PROBE_RID_SUFFIX), found[0] if found else None)
    except Exception as exc:  # noqa: BLE001 -- P reads it from the arena then
        _quiet("looked up", exc)


def _drop(sched) -> None:
    """What a change that was called off had packed."""
    old = _of(sched, "_direct_giver")
    if old is not None:
        del sched._direct_giver
        old.free()


def collect(sched) -> None:
    """``Scheduler.flush_cache``, right before the tree is emptied and the states are zeroed."""
    global _WANTED
    rids, _WANTED = _WANTED, None
    if rids is None:
        for noted in ("_direct_noted", "_direct_back_noted"):
            sched.tree_cache.__dict__.pop(noted, None)
        giver = _of(sched, "_direct_giver")
        if giver is not None and giver.items:        # the sleep's own flush behind the one of the change
            sched.req_to_token_pool.mamba_pool.spare_slots = list(giver.slots)
        return
    try:
        t0 = time.perf_counter()
        store = DH.Store.of(sched)
        if _group() == "D":
            _collect_back(sched, store, rids, t0)
            return
        items, rows, slots, left = DH.collect(sched.tree_cache, rids)
        stage = int(getattr(sched.ps, "pp_rank", 0) or 0)
        sched._direct_giver = DH.Giver(stage, items, rows, slots, left, store, ran=int(sched.forward_ct))
        if items:
            sched.req_to_token_pool.mamba_pool.spare_slots = list(slots)
        logger.info("%s stage %d: %d of %d conversations noted, %d tokens, in %.1f ms%s", MARK, stage, len(items), len(rids),
                    0 if rows is None else int(rows.numel()), (time.perf_counter() - t0) * 1000.0, f"; not on the card: {left}" if left else "")
    except Exception as exc:  # noqa: BLE001 -- the store has them
        _quiet("collect", exc)


def _collect_back(sched, store: DH.Store, rids: List[str], t0: float) -> None:
    from flliper.srt.environ import envs
    from flliper.srt.pdflip import change_switches

    more = change_switches.value(DB.TOKENS)
    rank = int(getattr(sched.ps, "tp_rank", 0) or 0)
    giver = sched._direct_giver = DB.collect(sched.tree_cache, rank, store, lambda: DH.RowOrder.of(_allocators(sched)[0]), sched.tree_cache.cache_controller._dcp_owned_device_rows, rids,
                                             int(envs.FLLIPER_PDFLIP_DIRECT_BACK_TOKENS.get() if more is None else more), ran=int(sched.forward_ct))
    if giver.items:
        sched.req_to_token_pool.mamba_pool.spare_slots = list(giver.slots)
    logger.info("%s rank %d: noted for group P: %d tokens with %d states, in %.1f ms (%s)%s", MARK, rank, 0 if giver.rows is None else int(giver.rows.numel()), len(giver.items),
                (time.perf_counter() - t0) * 1000.0, f"{len(rids)} requests wait for it" if rids else "nobody waits, what was used last", f"; not on the cards: {giver.left}" if giver.left else "")


def _unmap(tables: List[torch.Tensor]) -> None:
    """These tables are packed: one page of each stays, the rest is free. :func:`pool_gone` makes the plan whole again."""
    from flliper.srt.pdflip.d_seat_vram import granule_for, tms

    g = granule_for(tables[0].device)
    for t in tables:
        rc = tms().set_spans(int(t.data_ptr()), [(0, g)], now=True)
        if rc:
            raise DH.Refused(f"a packed table cannot be unmapped (rc {rc})")


def _graphs_first(wu) -> None:
    """The memory of the recorded graphs goes in this very call, behind the pool; where the parcels need its room it goes before. (What sleeps already is not
    put to sleep again.)"""
    if GPU_MEMORY_TYPE_CUDA_GRAPH in wu.offload_tags:
        wu.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)


#: {rank: why its packing could not be tried out, "" where it was}
_TRIED: Dict[int, str] = {}


def _try_out(wu) -> None:
    """Once a process, when its group goes to sleep for the first time, which is before the server is ready: some rows and a state are packed for ranks that nobody
    is, and thrown away. A card does everything slowly the first time (the driver loads the kernel then): the first change behind a start had its 10-54 MB
    packed after 830-850 ms, the ones behind it their 163-816 MB after 3-5."""
    group = wu._pdflip_group_name()
    if wu.scheduler is None or not _wanted_here(DB.SWITCH if group == "D" else DH.SWITCH) or wu._pdflip_rank() in _TRIED:
        return
    stage = int(wu._pdflip_rank())
    _TRIED[stage] = ""
    giver = None
    try:
        from flliper.srt.pdflip import d_token_placement as tpl

        t0, store, ops = time.perf_counter(), DH.Store.of(wu.scheduler), wu._pdflip_xchg_device_ops()
        rows = int(store.k[0].shape[0]) - 1
        n = min(64, rows)
        some, item = torch.arange(1, n + 1, device=store.device), DH.Item("nobody", n, "", [(0, n)])
        if group == "D":                         # one stage that has all of the layers
            giver = DB.Giver(stage, [item], some, [0], [], store, torch.full((n,), stage, dtype=torch.uint8), some, ops)
            all_of_it = {"layers": store.layers, "gdn": [0, len(store.extents())], "ext": store.extents(), "cell": store.cell, "granule": 0}
            takers = [dict(all_of_it, **({} if r == stage else {"layers": [], "gdn": [0, 0], "ext": []})) for r in range(stage + 1)]
        else:
            order = DH.RowOrder(32, (0, 11, 22, 32), rows, tpl.PlacementSpec(tpl.POLICY_BANDWIDTH, (3.0, 2.0, 2.0)).to_json())
            giver = DH.Giver(stage, [item], some, [0], [], store, ops)
            half = [[(off, size // 2) for off, size in layer] for layer in store.extents()]
            takers = [{"order": order.wire(), "cell": store.cell, "granule": 0, "ext": [[]] * giver._first_layer() + half}] * (len(lanes_of(stage, "src")) + 1)
        giver.pack(takers, lambda need: _room(wu, need, 0.0) or 0, _unmap)
        logger.info("%s %s %d: the packing was tried out, %d rows and a state in %.1f ms", MARK, "rank" if group == "D" else "stage", stage, n, (time.perf_counter() - t0) * 1000.0)
        if group != "D":
            DH.forget(order)
    except Exception as exc:  # noqa: BLE001 -- said before anyone needs it
        note_poison(f"{MARK} stage {stage}, the packing tried out", exc)
        _TRIED[stage] = f"{type(exc).__name__}: {exc}"
        logger.error("%s ERROR stage %d: the packing was tried out and fails: %s: %s", MARK, stage, type(exc).__name__, exc, exc_info=True)
    finally:
        if giver is not None:
            giver.free()


def pack(wu, recv_req) -> None:
    """The kv release of the group that falls asleep, before the pool goes. The front sends what the ranks of the other one said of themselves."""
    giver = _of(wu.scheduler, "_direct_giver")
    if giver is None:
        _try_out(wu)
        return
    try:
        if int(wu.scheduler.forward_ct) != giver.ran:
            raise DH.Refused("the group has computed since these rows were noted")
        takers = _carried(recv_req).get("takers")
        if not takers:
            raise DH.Refused("group P has not said what its stages need" if isinstance(giver, DB.Giver) else "group D has not said how it owns its rows")
        lanes = getattr(wu, "_pdflip_bar1", None)
        missing_ = [lk for lk in lanes_of(giver.stage, "src").values() if lanes is None or lanes.window_for(lk, "src") is None]
        if missing_:
            raise DH.Refused(f"no direct lane {missing_}")
        giver.ops = wu._pdflip_xchg_device_ops()
        giver.pack(takers, lambda need: _room(wu, need, 0.2) or 0, _unmap, lambda: _graphs_first(wu), lambda n: WR.hold(wu, getattr(recv_req, "epoch", None), DH.TAG, n))
    except DH.NoRoom as exc:
        giver.short = str(exc)
        _quiet(f"stage {giver.stage} pack", exc)
        giver.free()
    except Exception as exc:  # noqa: BLE001 -- the store has them
        giver.why = f"{type(exc).__name__}: {exc}"
        _quiet(f"stage {giver.stage} pack", exc)
        giver.free()


def pool_gone(wu) -> None:
    """Behind the pause of the pool: its next resume maps all of it again."""
    giver = _of(wu.scheduler, "_direct_giver")
    if giver is not None and giver.cut:
        from flliper.srt.pdflip.d_seat_vram import tms

        for t in giver.cut:
            tms().set_spans(int(t.data_ptr()), [], now=False)
        giver.cut = []


def given(wu, tags) -> Optional[Dict[str, Any]]:
    """What this rank's answer to the kv release carries. D what the next change to it needs, and its parcels as "gives"; P its parcels, and what the next change to it needs as "needs"."""
    if KV_TAG not in tags or wu.scheduler is None:
        return None
    group, giver = wu._pdflip_group_name(), _of(wu.scheduler, "_direct_giver")
    word = _said(wu, group)
    if group != "D":
        _ready(wu, "P")
    if giver is None:
        return word if group == "D" or word is None else {"needs": word}
    try:
        if group == "D":
            holds, more = {}, {"tags": sorted(_for_others(wu))}
        else:                                    # what P's cards hold at once: the front says of the conversations that are gone again whether that was why
            holds, more = {name: int(of.size) for name, of in zip(("pool", "slots"), _allocators(wu.scheduler))}, {}
        out = {**giver.answer(int(wu._pdflip_free_bytes() or 0), _line(wu), _weights(wu), _stays(wu), **more), **holds}
    except Exception as exc:  # noqa: BLE001 -- the store has them
        giver.why = f"{type(exc).__name__}: {exc}"
        _quiet(f"card {giver.stage} answer", exc)
        giver.free()
        out = giver.answer(0, 0, {})
    logger.info("%s %s %d: %d parcels, %.1f MB, packed in %.1f ms (%d rounds)%s, for %d conversations%s", MARK, "rank" if group == "D" else "stage", giver.stage,
                sum(map(len, giver.parcels.values())), giver.bytes / 1e6, giver.pack_ms, giver.rounds,
                "" if giver.least is None else f" with {giver.least >> 20} MiB free beside the {_keep(wu) >> 20} that stay so", len(out["items"]),
                f"; {giver.why or giver.short}" if giver.why or giver.short else "")
    if group == "D":
        return {**(word or {}), "gives": out}
    return out if word is None else {**out, "needs": word}


def _for_others(wu) -> set:
    """The pieces of the weights this rank has for another card (what is not known: none)."""
    return wu._pdflip_xchg_deposit_pair_lanes(0)[1]


@dataclasses.dataclass
class _Giving:
    """The parcels of a change on their way, beside the leg that gives the weights."""

    thread: threading.Thread
    bad: List[BaseException]
    over: Dict[int, threading.Event]                      # the other card -> its lane has carried the parcel, or never will
    turns: Dict[int, threading.Event] = dataclasses.field(default_factory=dict)    # the other card -> its lane is the parcel's
    behind: int = -1                                      # the piece of the weights behind which that is, by its place in this leg's order
    workers: Optional[Any] = None                         # of the lanes (pdflip/deposit_lookahead.py), None where the leg's thread does their work

    def end(self, wu) -> None:
        """The parcels have gone, or never will. Only now is this forgotten: up to here the lanes' workers tell the parcels through it whose turn it is, and ask it whether they may go on."""
        vars(wu.scheduler).pop("_direct_giving", None)
        if self.bad:
            raise self.bad[0]


def give(wu, recv_req, credit) -> None:
    """The weights leg of the group that falls asleep, as soon as it runs: every parcel on its lane, on a thread of its own. The parcels' room goes to the card's credit as that
    of a released piece does. The weights go on beside them (:func:`piece_over`, :func:`lane_over`, :func:`given_all`)."""
    giver = _of(wu.scheduler, "_direct_giver")
    if giver is None:
        return
    del wu.scheduler._direct_giver
    sheet = DH.sheet_from(_carried(recv_req).get("sheet"))
    if sheet is None:
        giver.free()
        return
    from flliper.srt.pdflip import bar1_lanes as b1

    flip, bad = _flip(recv_req), []
    carry, folder = _carry(wu, flip, "src", sheet=sheet), _flag_dir(wu)

    def own_done() -> bool:
        return b1.take_flag(folder, "copied", flip, 0, 12 * BUDGET_S, liveness=wu._pdflip_cocard_peer_alive) is not None      # (:func:`_copied`)

    def run() -> None:
        try:
            did = giver.send(sheet, carry, own_done, TURN * BUDGET_S)
            if credit is not None:
                credit.publish(DH.TAG, int(did["bytes"]))
            logger.info("%s card %d: %.1f MB %s in %.1f ms (%d conversations, %d tokens)", MARK, giver.stage, did["bytes"] / 1e6,
                        "not all given" if did["why"] else "given", did["ms"], sheet.n, sheet.rows)
        except BaseException as exc:  # noqa: BLE001 -- raised by given_all(), on the leg's thread
            bad.append(exc)
        finally:
            for over in giver.over.values():         # nobody waits for a lane that nobody runs
                over.set()

    giver.over, giver.turns = ({r: threading.Event() for r in lanes_of(giver.stage, "src")} for _ in range(2))
    giving = _Giving(threading.Thread(target=run, name="pdflip-direct-give", daemon=True), bad, giver.over, giver.turns, sheet.comes_behind(giver.stage))
    if giving.behind < 0:
        _turn_of(giving, giving.turns)
    wu.scheduler._direct_giving = giving
    giving.thread.start()


def _giving_of(wu) -> Optional[_Giving]:
    return _of(getattr(wu, "scheduler", None), "_direct_giving")


def _turn_of(giving: _Giving, cards) -> None:
    for r in cards:
        giving.turns[r].set()


def given_first(wu) -> None:
    """Before the first piece of the weights, where they do not go on beside the parcels (:func:`_beside`)."""
    giving = _giving_of(wu)
    if giving is not None and giving.behind < 0 and not _beside():
        given_all(wu)


def _place(wu, tag) -> int:
    """The place of a piece of the weights in this leg's order; what is not in it comes behind all of them."""
    order = getattr(wu, "_pdflip_sleep_tag_order", None) or []
    return order.index(str(tag)) if str(tag) in order else len(order)


def lanes_apart(wu, workers) -> None:
    """The lanes of this leg have workers of their own (:class:`flliper.srt.pdflip.deposit_lookahead.LaneLookahead`)."""
    giving = _giving_of(wu)
    if giving is not None:
        giving.workers = workers


def piece_over(wu, tag, lane=None) -> None:
    """This rank is through with piece ``tag`` of the weights on ``lane`` (its place in ``CROSS_PAIRS``; None: on all lanes between two cards), or had none of it for that lane: what comes behind it
    there has its turn. Nobody waits here."""
    giving = _giving_of(wu)
    if giving is not None and _place(wu, tag) >= giving.behind:
        _turn_of(giving, [r for r, name in lanes_of(wu._pdflip_rank(), "src").items() if r in giving.turns and (lane is None or name == f"p{int(lane)}")])


def lane_over(wu, lane: int, tag=None) -> None:
    """Before piece ``tag`` of the weights goes onto a lane between two cards (``lane``: its place in ``CROSS_PAIRS``): the parcel whose turn is before it has gone."""
    giving = _giving_of(wu)
    if giving is None or tag is not None and _place(wu, tag) <= giving.behind:
        return
    over = next((giving.over[r] for r, name in lanes_of(wu._pdflip_rank(), "src").items() if name == f"p{int(lane)}"), None)
    if over is None or over.is_set():
        return
    t0 = time.perf_counter()
    if not until(over.wait, STEP * BUDGET_S, f"{MARK} card {wu._pdflip_rank()}: the weights, for the parcel in front of them on lane p{int(lane)}"):
        raise RuntimeError(f"{MARK} card {wu._pdflip_rank()}: the parcel in front of the weights is still on lane p{int(lane)} after {time.perf_counter() - t0:.0f} s, and nothing can go past it")
    logger.info("%s lane p%d: the weights waited %.1f ms for it", MARK, int(lane), (time.perf_counter() - t0) * 1000.0)


def given_all(wu, tag=None) -> bool:
    """The parcels are over and their room is free, whatever became of them: asked where the lanes are not told apart, before piece ``tag`` of the weights, and in any case before the leg says that
    it gives nothing more. -> whether there was anything to wait for. Raised is what leaves a parcel standing: the rank on this card has never said that it has done with it, and the change cannot end so."""
    giving = _giving_of(wu)
    if giving is None or tag is not None and _place(wu, tag) <= giving.behind:
        return False
    _turn_of(giving, giving.turns)                         # (no piece of the weights is on a lane: every one before this is through, and none begins before this returns)
    t0 = time.perf_counter()
    if not until(ended(giving.thread), ALL * BUDGET_S, f"{MARK} card {wu._pdflip_rank()}: the end of this leg, for the parcels"):
        raise RuntimeError(f"{MARK} card {wu._pdflip_rank()}: after {time.perf_counter() - t0:.0f} s these lanes have not carried their parcel: "
                           f"{[name for r, name in lanes_of(wu._pdflip_rank(), 'src').items() if r in giving.over and not giving.over[r].is_set()] or 'none, the rank on this card has not taken its own'}")
    giving.end(wu)
    logger.info("%s the weights waited %.1f ms for all of it", MARK, (time.perf_counter() - t0) * 1000.0)
    return True


def given_for_room(wu, within_s: float) -> bool:
    """Whether the parcels' room is free within so many seconds, for a staging of the weights that has none beside them. Where their turn comes only when the caller's own piece is through, nobody waits:
    it would be for itself; nor behind a lane that has failed. Nothing is raised here: what went wrong is heard where the lane or the leg ends (:func:`given_all`)."""
    giving = _giving_of(wu)
    if giving is None or not (all(t.is_set() for t in giving.turns.values()) or giving.workers is not None and giving.workers.reaches(giving.behind)):
        return False

    def over(s: float) -> bool:
        giving.thread.join(s)
        return not giving.thread.is_alive() or giving.workers is not None and giving.workers.failed()

    if within_s > 0 and giving.thread.is_alive():
        until(over, within_s, f"{MARK} card {wu._pdflip_rank()}: the staging of a piece of the weights, for the room of the parcels")
    if giving.thread.is_alive() or giving.bad:
        return False
    giving.end(wu)
    return True


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# group D
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def _allocators(sched):
    rows = sched.token_to_kv_pool_allocator
    return getattr(rows, "full_attn_allocator", rows), sched.req_to_token_pool.mamba_allocator


def _pages(sched, store: DH.Store) -> DH.Pages:
    from flliper.srt.pdflip.d_seat_vram import granule_for, tms
    from flliper.srt.pdflip.l15_shadow import kv_buffers_of

    states = [store.state_table(part) for part in ("t", "c")]
    # the drafting worker's ``model_runner`` is the target's, and so is that one's pool (speculative/dflash_worker_v2.py)
    draft = getattr(getattr(getattr(sched, "draft_worker", None), "draft_model_runner", None), "token_to_kv_pool", None)
    others = {
        "the states' other tables": [t for field, v in vars(store.states).items() if field not in ("temporal", "conv") for t in (v if isinstance(v, (list, tuple)) else (v,))],
        "the convolution's windows": list(getattr(sched.req_to_token_pool.mamba_pool, "_intermediate_conv_window_phys", None) or ()),
        "the drafter's rows": [] if draft is None else kv_buffers_of(draft),
    }
    return DH.Pages(tms(), [*store.k, *store.v], states, {whose: [t for t in found if isinstance(t, torch.Tensor) and t.numel()] for whose, found in others.items()},
                    granule_for(store.k[0].device))


def count(wu, recv_req) -> None:
    """The weights leg of a group that wakes, before anything of it: what comes over RAM although it lay on a card is counted from here on (pdflip/direct_count.py)."""
    sched, got = wu.scheduler, _carried(recv_req)
    if sched is None or "went_on" not in got:
        return
    try:
        from flliper.srt.pdflip.direct_count import Count

        store, back = DH.Store.of(sched), wu._pdflip_group_name() == "P"
        sched._direct_count = sched.tree_cache._direct_count = (DB.Count if back else Count)(
            wu._pdflip_rank(), got["went_on"], got.get("no_room") or (), store.cell * len((*store.k, *store.v)),
            sum(int(n) for layer in store.extents() for _off, n in layer), (lambda rows: (None, rows)) if back else sched.tree_cache.cache_controller._dcp_owned_device_rows)
    except Exception as exc:  # noqa: BLE001 -- a count never ends a change
        _quiet("count", exc)


def over_ram(wu, what: str, nbytes: int) -> None:
    """A piece from a lane came through host memory."""
    counted = _of(wu.scheduler, "_direct_count")
    if counted is not None:
        counted.add(what, nbytes, int(wu._pdflip_free_bytes() or 0) - int(wu._pdflip_corridor_floor_bytes() or 0))


def weights_over(wu) -> None:
    """The last piece of the weights is there."""
    counted = _of(wu.scheduler, "_direct_count")
    if counted is not None:
        counted.weights_over()


def _said(wu, group: str) -> Optional[Dict[str, Any]]:
    """What this rank says of itself when it goes to sleep, for the change that wakes it; and what came of the last change's rows."""
    sched = wu.scheduler
    old = _of(sched, "_direct_taker")
    if old is not None:
        del sched._direct_taker
        sched.tree_cache._direct_taker = None
        logger.info("%s rank %d: the phase is over: %s", MARK, old.rank, old.over())
    counted = _of(sched, "_direct_count")
    if counted is not None:
        del sched._direct_count
        sched.tree_cache._direct_count = None
        counted.over()
    word = None
    if _wanted_here(DH.SWITCH if group == "D" else DB.SWITCH):
        try:
            store = DH.Store.of(sched)
            rows_of, states_of = _allocators(sched)
            word = (DH if group == "D" else DB).say(wu._pdflip_rank(), store, rows_of, _pages(sched, store), int(wu._pdflip_tag_bytes(KV_TAG) or 0), int(states_of.size), _weights(wu))
            if group == "D":
                DH.RowOrder.from_wire(word["order"]).owners(store.device)          # worked out once, here: at the wake the weights wait for this thread
        except Exception as exc:  # noqa: BLE001 -- the next change goes over the store
            _quiet("say", exc)
            word = None
    if group == "D":
        _ready(wu, "D")
    return word


_LOOKED: set = set()


def _ready(wu, group: str) -> None:
    """Once a process, when its group goes to sleep for the first time, which is before the server is ready: whether the direct way can go from here or come to
    here, looked at without moving a byte. One line, and every reason in it: a change stops at the first."""
    if not (_wanted_here() or _wanted_here(DB.SWITCH)) or (group, int(wu._pdflip_rank())) in _LOOKED:
        return
    rank, notes = int(wu._pdflip_rank()), []
    _LOOKED.add((group, rank))
    why = _lacks(wu, group, notes)
    if why:
        logger.error("%s ERROR rank %d of group %s is NOT READY for the direct way: %s -- what lies on the cards at the next change goes over the host's RAM", MARK, rank, group, "; ".join(why))
    elif _TRIED.get(rank):
        logger.error("%s ERROR rank %d of group %s is ready for the direct way and has not tried out its packing: %s -- the first conversation it packs shows whether it can", MARK, rank, group,
                     _TRIED[rank])
    else:
        logger.info("%s rank %d of group %s is ready for the direct way%s", MARK, rank, group, "".join(f"; {x}" for x in notes))


def _lacks(wu, group: str, notes: List[str]) -> List[str]:
    """Why not, and what is worth a word although it can (``notes``)."""
    sched, why = wu.scheduler, []

    def ask(what: str, look):
        try:
            return look()
        except Exception as exc:  # noqa: BLE001 -- said with the others
            note_poison(f"{MARK} {what}", exc)
            why.append(f"{what}: {exc}" if isinstance(exc, DH.Refused) else f"{what}: {type(exc).__name__}: {exc}")
            return None

    store = ask("the tables", lambda: DH.Store.of(sched))
    if store is None:
        return why
    ask("the rows", lambda: store.cell)
    ask("a whole state", store.extents)
    if _wanted_here(DH.SWITCH if group == "D" else DB.SWITCH):      # it takes (what it gives ends in the windows of a group that may not be up yet: pack() asks)
        lanes = getattr(wu, "_pdflip_bar1", None)
        none = [lk for lk in lanes_of(int(wu._pdflip_rank()), "dst").values() if lanes is None or lanes.window_for(lk, "dst") is None]
        if none:
            why.append(f"no direct lane {none}")
        if group == "D":
            ask("whose rows they are", lambda: DH.RowOrder.of(_allocators(sched)[0]).wire())
        pages = ask("the pool's memory", lambda: _pages(sched, store))
        if pages is not None:
            for what, look in (("what it holds asleep", pages.held), ("what is small", lambda: pages.small(int(wu._pdflip_tag_bytes(KV_TAG) or 0))),
                               ("the last states", lambda: pages.state_bytes(int(_allocators(sched)[1].size)))):
                ask(what, look)
            rows = sum(DH.reach(t) in pages.shared for t in (*store.k, *store.v))
            if rows:                             # a whole table of them is more than a card has room for beside the weights: every conversation would be one without room, and none a fault
                why.append(f"{rows} of its {len(store.k) + len(store.v)} K/V tables have no allocation of their own and can only be mapped whole")
            elif pages.shared:
                notes.append(f"{sum(end - at for at, end in pages.shared) >> 20} MiB of its tables lie in a block with others, which is mapped whole")
    return why


def _wanted_here(switch: str = DH.SWITCH) -> bool:
    """Whether it is worth saying, for a model that has this way (from D to P: ``DB.SWITCH``) or a file that asks for it. Whether a change uses it the front decides."""
    from flliper.srt.environ import envs
    from flliper.srt.pdflip import change_switches

    return bool(getattr(envs, switch).get()) or change_switches.on(switch, False)


class _Places:
    """The first step of one rank of the group that wakes: which pages of its pool (:meth:`plan`, on the leg's thread), then these pages (called, on the taker's)."""

    def __init__(self, wu, recv_req, taker: DH.Taker):
        self.wu, self.req, self.taker, self.dev = wu, recv_req, taker, int(torch.cuda.current_device())
        self.need, self.booked, self.t = 0, None, [time.perf_counter()]
        self.pages = taker.pages = _pages(wu.scheduler, taker.store)

    def plan(self) -> None:
        """The places, and beside them what this card can give now without the weights missing it: the states' tables whole, the stack reservation."""
        wu, taker, epoch = self.wu, self.taker, getattr(self.req, "epoch", None)
        me = taker.sheet.givers[taker.rank]                                    # the rank that falls asleep on this card: what the weights need here, and its parcels, which go
        spare = lambda first: WR.spare(wu, epoch, me["walk"], first, me["bytes"])  # noqa: E731
        small = self.pages.small(int(wu._pdflip_tag_bytes(KV_TAG) or 0))
        try:
            # one row more than it owns: its first is row 0 or 1, which find() sees
            self.pages.plan(1 + int(taker.owned.numel()), taker.sheet.n, lambda first: WR.on(WR.STATES_WHOLE) and spare(first + small))
            self.need = int(wu._pdflip_tag_bytes(KV_TAG) or 0)
            self.booked = WR.hold(wu, epoch, DH.TAG, self.need)
            WR.stack(wu, epoch, spare(self.need))
            WR.took(wu, epoch, self.need)
        except BaseException:
            self._back()
            raise
        self.t.append(time.perf_counter())

    def __call__(self) -> None:
        torch.cuda.set_device(self.dev)
        try:
            self._map()
        except BaseException:
            self._back()
            raise
        look, taker, (pieces, tables, cut) = self.t, self.taker, self.pages.pieces()
        logger.info("%s rank %d: %d rows from row %d and %d states: %.0f MiB of the pool are there %.1f ms after the leg asked for them (planned %.1f, begun %.1f, found %.1f, mapped %.1f, "
                    "looked at %.1f); %d tables lie in %d pieces%s", MARK, taker.rank, int(taker.owned.numel()), taker.first, taker.sheet.n, self.need / 2**20, (look[-1] - look[0]) * 1e3,
                    *((y - x) * 1e3 for x, y in zip(look, look[1:])), tables, pieces, f", {cut} of the states' among them, which had no room in one" if cut else "")

    def _map(self) -> None:
        from flliper.srt.pdflip.weight_exchange_transport import dst_pointer_probe

        wu, taker, sched = self.wu, self.taker, self.wu.scheduler
        self.t.append(time.perf_counter())
        taker.find(*_allocators(sched), sched.tree_cache.cache_controller._dcp_owned_device_rows)
        self.t.append(time.perf_counter())
        room = _room(wu, self.need, 2.0)         # (what fits was asked on every card, and the sleeper's pool is gone before this leg begins)
        if room is not None and room < self.need:
            raise DH.Refused(f"{self.need >> 20} MiB for the places, and {max(0, room) >> 20} MiB of the card may be taken")
        rc = wu.memory_saver_adapter.resume_rc(KV_TAG)
        if rc:                                   # 2 = the card is full. All of the pool sleeps again, and the process goes on (its plain resume would end it)
            raise DH.Refused(f"{self.need >> 20} MiB for the places are not mapped, the driver says {rc}")
        booked, self.booked = self.booked, None
        WR.until_over(wu, booked)
        self.t.append(time.perf_counter())
        taker.places(dst_pointer_probe(taker.ops))
        self.t.append(time.perf_counter())

    def _back(self) -> None:
        """Nothing is filled after all, and what was promised and not taken is nobody's."""
        self.pages.whole()
        if self.booked is not None:
            self.booked()
            self.booked = None


def called_off(wu) -> None:
    """A group that wakes has nothing to give any more. What it had packed for a change that ended before its weights moved goes, and its bytes leave the card's book."""
    giver = _of(getattr(wu, "scheduler", None), "_direct_giver")
    if giver is not None:
        logger.warning("%s card %d: %.1f MB were packed for a change that did not come about: they go", MARK, giver.stage, giver.bytes / 1e6)
        _drop(wu.scheduler)


def _in_turn(wu, flip: int, sheet: DH.Sheet) -> None:
    """The parcels are pending on the lanes, each at the place the sheet gives it."""
    lanes = wu._pdflip_bar1
    if all(sheet.comes_behind(int(g["stage"])) < 0 for g in sheet.givers):
        lanes.register_turns((flip, DH.TURN))
        return
    for s, lane in lanes_of(wu._pdflip_rank(), "dst").items():
        if sheet.comes_behind(s) >= 0:                    # the piece in front of it, which the weights' own loop puts down only when it gets there: until then the lane would be the parcel's
            lanes.register_turns((flip, sheet.comes_behind(s)), [lane])
        lanes.register_turns((flip, sheet.turn(s)), [lane])


def take(wu, recv_req) -> None:
    """The weights leg of a group that wakes, before its first piece. What the change brings to it comes in on threads of its own, and the weights begin at
    once. On the leg's thread is only what they must not overtake: which pages the places are, their bytes in the card's book, and whose turn it is on the
    lanes. Every rank has a taker or none, and each takes everything off its lanes, whatever goes wrong with it."""
    sched, got = wu.scheduler, _carried(recv_req)
    called_off(wu)
    sheet, beside = DH.sheet_from(got.get("sheet")), got.get("beside")
    if sched is None or (sheet is None and not beside):
        return
    rank = int(wu._pdflip_rank())
    if sheet is None:
        try:                                     # what the group that falls asleep holds on this card it gives up beside this leg
            epoch = getattr(recv_req, "epoch", None)
            WR.stack(wu, epoch, WR.spare(wu, epoch, DH.walk(beside[rank], _weights(wu))))
        except Exception as exc:  # noqa: BLE001 -- the reservation comes at the end, as it did before
            _quiet(f"rank {rank} stack", exc)
        return
    flip, places, in_order = _flip(recv_req), None, False
    taker = sched._direct_taker = (DB if isinstance(sheet, DB.Sheet) else DH).Taker(rank, sheet)       # first of all: whatever goes wrong from here on, this rank empties its lanes, says "copied" and votes
    try:
        _in_turn(wu, flip, sheet)
        in_order = True
        taker.have(DH.Store.of(sched), wu._pdflip_xchg_device_ops())
        places = _Places(wu, recv_req, taker)
        places.plan()
    except Exception as exc:  # noqa: BLE001 -- the arena has them, and counts what it gives (:func:`count`)
        note_poison(f"{MARK} rank {rank} take", exc)
        taker.failed(f"{type(exc).__name__}: {exc}", trace=not isinstance(exc, DH.Refused))
        if not in_order and any(sheet.comes_behind(int(g["stage"])) >= 0 for g in sheet.givers):
            raise                                 # between two pieces of the weights nobody else can keep the lanes in order: this leg ends here, by name, and nobody waits for it
    taker.start(_carry(wu, flip, "dst", no_write=lambda: taker.names() if taker.why else None, over_ram=lambda n: over_ram(wu, "kv", n), sheet=sheet), lambda: _copied(wu, flip), places)
    if not in_order:
        taker.join(ALL * BUDGET_S)                # the weights know of no turn before theirs: they begin when the lanes are empty
    elif not _beside():
        _placed(taker)


def _placed(taker) -> None:
    """The first pages of the pool are mapped, or will not be: nobody else touches it before that."""
    if not until(taker.placed.wait, STEP * BUDGET_S, f"{MARK} rank {taker.rank}: the pool, for the places of what comes from card to card"):
        raise RuntimeError(f"{MARK} rank {taker.rank}: the places of what comes are still being mapped after {STEP * BUDGET_S:.0f} s, and nobody else may touch the pool")


def submitted(wu) -> List[str]:
    """What is being taken off the lanes beside the weights: whoever waits for a card's credit names it, so that nobody takes a depositor of it for blocked
    (:func:`flliper.srt.pdflip.bar1_lanes.credit_cycle`) and puts it into host memory."""
    taker = _of(wu.scheduler, "_direct_taker")
    return [] if taker is None or taker.settled else [DH.TAG]


def missing(wu) -> Optional[int]:
    """The bytes of the pool that are not mapped yet, None where the change brought nothing. (Asked before the leg itself touches the pool: behind the first
    step, which is on a thread.)"""
    called_off(wu)
    taker = _of(wu.scheduler, "_direct_taker")
    if taker is None:
        return None
    _placed(taker)
    return None if taker.pages is None or not taker.pages.cut else taker.pages.missing()


def arrived(wu) -> str:
    """The kv resume of group D: every byte is there, then the rest of the pool. "" or why it is not mapped."""
    taker = _of(wu.scheduler, "_direct_taker")
    if taker is None or taker.settled:
        return ""
    try:
        waited = taker.join(ALL * BUDGET_S)
    except TimeoutError as exc:
        return str(exc)
    why = taker.pages.rest() if taker.pages is not None else ""
    logger.info("%s rank %d: %s, waited %.1f ms; %d tokens in %d conversations, %.1f ms since the leg began", MARK, taker.rank,
                f"not taken ({taker.why})" if taker.why else "arrived", waited, taker.sheet.rows, taker.sheet.n, (time.perf_counter() - taker.t0) * 1000.0)
    return why


def agreed(wu) -> None:
    """Behind the group's word that every rank has its pool: every rank has its rows too, or none takes any."""
    taker = _of(wu.scheduler, "_direct_taker")
    if taker is not None and not taker.settled and not wu._pdflip_kv_group_all(not taker.why, "direct rows"):
        taker.refuse("another rank has refused")


def spare(sched) -> None:
    """The pools are about to be cleared: the states that came stay."""
    taker = _of(sched, "_direct_taker")
    if taker is not None and not taker.settled and taker.state_slots:
        try:
            sched.req_to_token_pool.mamba_pool.spare_slots = list(taker.state_slots)
        except Exception as exc:  # noqa: BLE001 -- the states go with the clear, and settle() refuses with the others
            _quiet(f"rank {taker.rank} spare", exc)
            taker.state_slots = []


def unmapped(wu) -> None:
    """The pool was unmapped again, or cleared as a whole: what came is gone."""
    taker = _of(wu.scheduler, "_direct_taker")
    if taker is not None:
        taker.refuse("the pool was unmapped or cleared again")


_IN_PLACE = "direct rows in place"


def settle(wu) -> Tuple[int, set]:
    """The pools are cleared: the rows and states that came are given out last. -> (how many rows at the beginning of this rank's K/V tables must not be
    zeroed, the addresses of these tables). On every rank or on none: with its list in another order one rank alone would give a request other rows than the
    rest. What goes wrong costs this change its direct way and nothing else: the pools are as cleared, the arena has the conversations."""
    sched = wu.scheduler
    taker = _of(sched, "_direct_taker")
    if taker is None or taker.settled:
        return 0, set()
    taker.settled = True
    sched.tree_cache._direct_taker = taker           # one that was refused as well: it says of each conversation that it comes out of RAM
    if taker.why:                                    # every rank says so (:func:`agreed`)
        return 0, set()
    rows_of, states_of = _allocators(sched)
    was, keep = rows_of.free_pages, 0
    try:
        keep = taker.settle(rows_of, states_of)
    except Exception as exc:  # noqa: BLE001 -- the arena has them
        _quiet(f"rank {taker.rank} settle", exc)
        taker.refuse(f"{type(exc).__name__}: {exc}")
    if not wu._pdflip_kv_group_all(not taker.why, _IN_PLACE):
        taker.refuse("another rank could not put them in place")
        rows_of.free_pages, rows_of.drawn, states_of.drawn = was, None, None
        sched.req_to_token_pool.mamba_pool.reset_state()             # the slots the clear had spared
        return 0, set()
    return keep, {t.data_ptr() for t in (*taker.store.k, *taker.store.v)}


def left(wu) -> None:
    """This rank does not get as far as :func:`settle` in this change: the others hear it there instead of waiting."""
    taker = _of(wu.scheduler, "_direct_taker")
    if taker is not None and not taker.settled:
        taker.settled = True
        wu.scheduler.tree_cache._direct_taker = taker
        if not taker.why:
            wu._pdflip_kv_group_all(False, _IN_PLACE)
            taker.refuse("the pools could not be restored")
