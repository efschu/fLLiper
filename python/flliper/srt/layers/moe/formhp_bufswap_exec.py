# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S5b -- the HOST side of the buffer-swap executor (replaces the cascade's place jobs).

One :meth:`BufSwapHost.tick` per round boundary of the host (the cascade's IDLE advance), never blocking:

1. **collect**: every group in flight asks its loads -- a peer load its card's lane board (DONE / FAIL), a 5090 load its CUDA event. A group with a FAIL
   is dropped (its rows were never routed to; a booked shadow on a peer is a harmless copy in a free row); a group whose loads are all DONE is READY.
2. **switch**: while no cascade job is in flight, ALL ready groups go out as ONE flip (:meth:`CascadeSwapDriver.bufswap_flip` -- one COMMIT record,
   no copy at the round start); their old rows are free from then on: the cards' new buffers.
3. **plan**: the central distributor's Soll (``_central_inputs`` + ``_central_compute(soll_only)``: heat with decay, hysteresis, the 3080 stage rule,
   fixed / lent cells, a room = peers only) -> :func:`formhp_buffer_swap.plan_batch` over the experts and rows NOT in flight -> each group's loads go
   out at once: a 5090 destination the host lands itself (``host_land``: the form record from the Marlin ring into the row on the host's copy stream),
   a 3080 destination its lane (lease from the shared Marlin ring), a V100 destination its lane (lease from the shared 1Cat ring).

Everything the executor needs from the driver goes through the small adapter below (``drv``): tables, the Soll, the flip, the control's cell limit --
the module itself owns only its books (groups in flight, reserved rows, counters) and is testable with a fake driver.
"""

from __future__ import annotations

import collections
import itertools
import logging
import math
import os
import threading
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt import formhp_dstep as _dstep
from flliper.srt.formhp_round_train import TRAIN
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_move_first as MF
from flliper.srt.layers.moe import formhp_ahead_copies as AC
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_xchg_batch as XB
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_xchg_plan as XP
from flliper.srt.layers.moe.formhp_card_paths import pack_source
from flliper.srt.layers.moe.formhp_card_push import pack as pack_push

logger = logging.getLogger(__name__)

TIER_HOST = 0
TIER_CPU = 3

STATS: Dict[str, Any] = {"ticks": 0, "plans": 0, "groups": 0, "loads_host": 0, "loads_peer": 0, "lease_miss": 0, "board_full": 0, "ready": 0,
                         "switched_groups": 0, "switched_moves": 0, "switch_busy": 0, "switch_refused": 0, "failed_groups": 0, "cpu_dst_skipped": 0,
                         "blocked_layers": 0, "plan_ms_last": 0.0,
                         # nemochonk-1219 (e11): xchg_no_buffer = (layer, card) passes of the exchange scan that found NO unoccupied row to land in (a full
                         # card and no slower card with a spare row / the slower card of an exchange full); xchg_cpu_hot_full = passes of a full card whose
                         # hottest candidate is a CPU expert (no exchange with the CPU tier)
                         "xchg_no_buffer": 0, "xchg_cpu_hot_full": 0,
                         # nemochonk-1219 (e16): xchg_no_row_skips = boundaries at which the exchange did NOT scan because no card has an unoccupied row
                         # (nothing can land anywhere; no snapshot, no row list); xchg_slow_scans = scans above SLOW_SCAN_MS (each named, FORMHP-BUFSWAP SLOW-SCAN)
                         "xchg_no_row_skips": 0, "xchg_slow_scans": 0,
                         # ... and where the scans' time (xchg_scan_ms_sum) goes: the snapshot, the launches, the row lists asked of the spare rule
                         "xchg_inputs_ms_sum": 0.0, "xchg_launch_ms_sum": 0.0, "xchg_row_lists": 0,
                         # nemochonk-1219 (e19a): the launches' clock, split -- xchg_launch_calls = calls of _launch by the exchange (a group that went out AND
                         # one that came back empty: ring / board / seat / lease), xchg_ready_ms_sum = the form ring's "are the records here, else read them
                         # in the background" (ready_or_prefetch), xchg_post_ms_sum = the lane board's post + the ring slot's hold of a card's order; the
                         # 5090's own load and the lease have their sums since formhp-xchg-clock-1120 (host_land_ms_sum / peer_lease_ms_sum). Device
                         # 20.12.2026: xchg_launch_ms_sum=11285.4 for 8431 groups, of which host_land 2079.2 + peer_lease 112.3 -- four fifths
                         # of the launches' time on the scheduler thread had no name (ring_waits=8920 calls came back empty through the same clock)
                         "xchg_launch_calls": 0, "xchg_ready_ms_sum": 0.0, "xchg_post_ms_sum": 0.0,
                         # nemochonk-1220 (v12): xchg_dst_refused = exchange snapshots that left a card out as a DESTINATION
                         # (``dst_refused``: a V100 tier without a record ring -- its cells stay fixed); launch_dst_refused = groups ``_launch`` refused by name for
                         # the same reason (before: a LookupError per group and boundary, counted nowhere -- candidate ce6d617135: xchg_scans 11165,
                         # xchg_launch_ms_sum 21704.7, loads 0)
                         "xchg_dst_refused": 0, "launch_dst_refused": 0,
                         # nemochonk-1220 (v13): loads onto a V100 that lands from its own checkpoint (LN.RING_CKPT: no bytes, no lease)
                         "loads_ckpt": 0,
                         # nemochonk-1220 (r2a): a full card whose coldest expert no slower card can take goes to that expert's OWN standby CPU row
                         # (zero-copy: a flip, no byte) -- the card's buffer row is back and the exchange fills it; refused = it has no backed standby row
                         "xchg_demotes": 0, "xchg_demote_no_standby": 0, "ram_promotes": 0, "ram_demotes": 0, "ram_refills": 0, "ram_refill_ms_sum": 0.0,
                         # nemochonk-1220 (v14): the buffer row's book (``_bufrow_book``) -- a (layer, card) cell lost its LAST unoccupied row
                         # (taken, by cause: cpu = a CPU expert into it, exchange, plan, demote, other = no switch of this executor named it: the K/V, a room,
                         # the hand-back, the old cascade's first-aid) / got one back (restored, after N executor rounds); open = cells without one now
                         "bufrow_taken": 0, "bufrow_restored": 0, "bufrow_open": 0, "bufrow_rounds_max": 0,
                         "bufrow_taken_cpu": 0, "bufrow_taken_exchange": 0, "bufrow_taken_plan": 0, "bufrow_taken_demote": 0, "bufrow_taken_other": 0,
                         # nemochonk-1221 (k46): Basalt's rule for the 3080 -> 5090 direction -- promo_launched = its groups, promo_held = a full 5090 layer whose
                         # admitted candidate is not 2 looks above the victim, promo_unadmitted = no admitted candidate, promo_pingpong = a launch the cascade's
                         # reversal signature names (counted, not gated), promo_budget_stops = a layer left for the next scan by the budget, promo_budget = the
                         # launches a scan may make now; xchg_decide_ms_* = the scan without its launches (the target: < 0.5 ms a scan)
                         "promo_launched": 0, "promo_held": 0, "promo_unadmitted": 0, "promo_held_partner": 0, "promo_pingpong": 0, "promo_budget_stops": 0, "promo_budget": 0,
                         "xchg_decide_ms_sum": 0.0, "xchg_decide_ms_max": 0.0}
#: the 5090 in a pair of cards (who gets the expert, who has him); a partner card = its seat (formhp_card_paths.HOST)
ON_5090 = -1


#: ``CardPaths``' sets of pairs that are off: (reader, source) and (writer, target); by way of a V100's landing area (``CardPaths.station``): (who gets the expert, who has him)
READS, WRITES, AREAS = "off", "writes_off", "station"


@dataclass
class _Load:
    kind: str                 # "host" | "peer"
    seat: int = -1
    seq: int = -1
    event: Any = None         # host: the CUDA event of the copy (None = synchronous, done)
    ring_id: int = -1
    key: Tuple[int, int] = (-1, -1)
    src: int = -1             # the other card of the two: RING_P2P_IN the one it reads, RING_P2P_TAKE the one that writes, RING_P2P_OUT the one it writes


def _took(what: str, t0: float, c0: float) -> None:
    """``<what>_ms_sum`` and ``<what>_cpu_ms_sum``: how long this thread was at it since ``t0``, and how much of it on a processor (``c0``, time.thread_time). The rest it waited."""
    for k, v in ((what + "_ms_sum", time.perf_counter() - t0), (what + "_cpu_ms_sum", time.thread_time() - c0)):
        STATS[k] = round(float(STATS.get(k, 0.0)) + 1e3 * v, 3)


class OwnRows(dict):
    """A book of reserved rows (:meth:`BufSwapHost.reserved`) that a scan adds its own to: a set is copied when the first row is added to it (``setdefault``, the one way into it), the others stay the book's."""

    def __init__(self, book: Mapping[Tuple[int, int], Set[int]]):
        super().__init__(book)
        self.book, self._own = book, set()

    def setdefault(self, key: Tuple[int, int], default: Any = None) -> Set[int]:
        if key not in self._own:
            self._own.add(key)
            self[key] = set(self.get(key, ()))
        return self[key]


def _lend_gen() -> int:
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    return int(lr.cut_gen()) if lr is not None and hasattr(lr, "cut_gen") else 0


@dataclass
class _Flight:
    gid: int
    moves: List[Tuple[int, int, int, int, int, int]]          # (layer, expert, src_tier, src_row, dst_tier, dst_row) -- the flip's form
    loads: List[_Load] = field(default_factory=list)
    t0: float = 0.0
    rows: List[Tuple[int, int, int]] = field(default_factory=list)   # (dst_tier, layer, row) of every load ISSUED -- reserved until the group leaves
    xchg: bool = False        # a group of the continuous per-layer exchange (one per layer at a time)
    demote: bool = False      # nemochonk-1220 (r2a): a zero-copy demote onto the expert's own standby CPU row (no load; the card row is free after the flip)
    own: bool = False         # nemochonk-422b-1225: a V100's exchange with the RAM: the 5090 and the 3080s go on exchanging in its layer (no row, no expert in common)
    straight: bool = False    # formhp_heat_order.direct: a V100's expert against a 3080's; "own" as well, but it does fill the 3080's buffer row (formhp_heat_order.paired)
    rnd: int = 0              # ds41-1229: the round beside which somebody decided on it (:meth:`BufSwapHost.arrived`); 0 = not noted yet
    p2p_down: int = 0         # nemochonk-1221 (k46e): moves of this group whose bytes go 5090 -> 3080 card to card (BAR1, no ring)
    p2p_up: int = 0           # ... 3080 -> 5090
    #: k46e (device: the 3080's COMMIT found no book of the row the host wrote): (seat, layer, expert, row) of the 5090 -> 3080 moves still to be
    #: BOOKED by the 3080's loader (LN.RING_P2P_BOOK) -- posted once the moves job is done; the switch waits for their DONE
    p2p_book: List[Tuple[int, int, int, int]] = field(default_factory=list)
    #: formhp_heat_order: (layer, expert, CPU row) this group's cards read a copy from
    copies: List[Tuple[int, int, int]] = field(default_factory=list)
    #: nemochonk-1223: when the bytes were seen in place, when the 3080 had booked them (ready), when the switch went out (:meth:`BufSwapHost._fly_done`)
    t_copy: float = 0.0
    t_ready: float = 0.0
    t_switch: float = 0.0
    batch: Any = None         # nemochonk-1223: the exchanges of every layer as ONE group (formhp_xchg_batch.Batch)
    #: nemochonk-422b-1225: the last unmap of lent 5090 rows when this group was made -- what it copies into a row that is unmapped after that is lost, also when the row is mapped again by its switch
    lend_gen: int = field(default_factory=_lend_gen)
    late: bool = False        # it has been named as one that waits for a card for very long (:meth:`BufSwapHost._say_late`)
    broke: str = ""           # why its order broke off (:meth:`BufSwapHost._broke_off`): nobody is switched to it, it holds its rows until its copies are through


def rows_first_on() -> bool:
    """``FLLIPER_FORMHP_ROWS_FIRST`` (default ON, read at every scan, also in the switch file): :meth:`BufSwapHost.cpu_first_now` looks for a row before it lists a layer's experts in RAM. 0 = lists and sorts them first."""
    return str(os.environ.get("FLLIPER_FORMHP_ROWS_FIRST", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def round_end_on() -> bool:
    """``FLLIPER_FORMHP_XCHG_ROUND_END`` (default ON, read every round, also in the switch file), :meth:`BufSwapHost._round_over`. 0 = a scan beside a round goes on when the round is over."""
    return str(os.environ.get("FLLIPER_FORMHP_XCHG_ROUND_END", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def demote_on() -> bool:
    """``FLLIPER_FORMHP_BUFSWAP_DEMOTE`` (default ON; read once a scan, where one runs): :meth:`BufSwapHost._demote_target`."""
    return str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_DEMOTE", "1")).strip().lower() not in ("0", "false", "off", "no")


def round_rest_on() -> bool:
    """``FLLIPER_FORMHP_XCHG_ROUND_REST`` (default ON, read every round, also in the switch file), :meth:`BufSwapHost._over_soon`. 0 = a scan beside a round ends when the round is over and not before."""
    return str(os.environ.get("FLLIPER_FORMHP_XCHG_ROUND_REST", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def p2p_on() -> bool:
    """nemochonk-1221 (k46e) ``FLLIPER_FORMHP_XCHG_P2P`` (default ON, hart
    bar1_down / bar1_up > 0 für die Züge 5090 <-> 3080): the exchange's moves between the 5090 and a 3080 copy card to card over BAR1 (the
    direct lanes' moves job, copy engine, ONE job a seat and direction and scan) instead of landing from the host ring (host_land / a board
    post + lease)."""
    return str(os.environ.get("FLLIPER_FORMHP_XCHG_P2P", "1")).strip().lower() not in ("0", "false", "off", "no", "")


def prompt_first_on() -> bool:
    """``FLLIPER_FORMHP_PROMPT_FIRST`` (default ON), :meth:`BufSwapHost._prompt_first`."""
    return str(os.environ.get("FLLIPER_FORMHP_PROMPT_FIRST", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def direct_only_on() -> bool:
    """nemochonk-1223
    ``FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY`` (default ON): while every expert lives on a card, an exchange between the 5090 and a 3080 goes card to card or
    not at all (:meth:`BufSwapHost._direct_only`). 0 = it lands from the host ring when the direct way fails, as before."""
    return str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", "1")).strip().lower() not in ("0", "false", "off", "no", "")


class _P2PBatch:
    """nemochonk-1221 (k46e): the card <-> card copies of the exchange launched in ONE scan. :meth:`add` collects the items per (seat,
    direction); :meth:`flush` (at the end of the scan) hands ONE ``DirectLanes.cross_async`` job each to the swap engine's lane -- not
    waited; the flights' loads hold this object as their event: :meth:`query` asks the jobs (never waits), ``failed`` = a job was not taken
    or failed (the flights go, their rows are free again only after every job of the batch ended -- no later copy races a new owner)."""

    def __init__(self, lanes: Any, blocks: Any):
        self.lanes, self.blocks = lanes, blocks
        self.items: Dict[Tuple[int, bool], List[Tuple[int, int, int, int, int]]] = {}
        self.rows: Dict[Tuple[int, bool], List[np.ndarray]] = {}
        self.handles: Dict[Tuple[int, bool], int] = {}
        self.said: Dict[Tuple[int, bool], bool] = {}          # what the jobs have answered
        self.flushed = False
        self.cut = False                 # not all of it was handed over: it fails as soon as what was is through
        self.failed = False
        self.done = False
        self.bytes = 0
        self.dev: Any = None
        self.why = ""

    def add(self, seat: int, down: bool, item: Tuple[int, int, int, int, int]) -> None:
        self.items.setdefault((int(seat), bool(down)), []).append(tuple(int(x) for x in item))

    def put(self, seat: int, down: bool, rows: np.ndarray) -> None:
        """nemochonk-1223: every item of a seat and direction at once, ``[n, 5]`` (formhp_xchg_batch). A scan can have both: the plain exchanges in one step, a card's free places
        filled one by one behind them -- one job all the same (:meth:`flush`)."""
        self.rows.setdefault((int(seat), bool(down)), []).append(np.asarray(rows, np.int64).reshape(-1, 5))

    def flush(self) -> bool:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if self.flushed:
            return not self.cut
        self.flushed = self.cut = True                        # (until all of it is out: whoever waits for a copy that was never handed over must not hear that the others are through)
        for k_, a_ in self.rows.items():
            one = self.items.get(k_)
            self.items[k_] = np.concatenate(a_ + ([np.asarray(one, np.int64).reshape(-1, 5)] if one else [])) if one or len(a_) > 1 else a_[0]
        for (seat, down), its in sorted(self.items.items()):
            try:
                hd = self.lanes.cross_async(seat, its, self.blocks, down=down)
            except Exception as exc:  # noqa: BLE001 -- a refused plan: named, the batch fails as a whole
                hd, self.why = None, f"{type(exc).__name__}: {exc}"
            if hd is None:
                self.why = self.why or f"seat {seat} {'down' if down else 'up'}: the moves job was not taken"
                break
            self.handles[(seat, down)] = hd
            TRAIN.copies(seat, down, len(its))     # v100-1224 (FORMHP-ROUNDTRAIN): what moves beside the rounds
        else:
            self.cut = False
        self.failed = self.cut and not self.handles           # (nothing went out; else :meth:`query` says it, when what did is through)
        if not self.cut:
            try:
                blk = next(iter(self.blocks.values())) if hasattr(self.blocks, "values") else None
                f0 = getattr(blk, "w13_weight", None) if blk is not None else None
                self.dev = getattr(f0, "device", None)
            except Exception:  # noqa: BLE001
                self.dev = None
        return not self.cut

    def query(self) -> bool:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if self.done:
            return True
        if not self.flushed or self.failed:
            return False
        for k, hd in self.handles.items():                    # (each one until it has answered, no more: a job that failed counts as another failure whenever it is asked, and some of them end the engine for good)
            if k not in self.said:
                r = se.async_done(hd)
                if r is not None:
                    self.said[k] = bool(r)
        if len(self.said) < len(self.handles):                # (nor has it failed before all that went out is through: its rows are somebody else's from then on. Nobody waits for it here)
            return False
        if self.cut or not all(self.said.values()):
            for hd in self.handles.values():                  # (over by now, or the engine does not know it any more: then its end is waited for)
                se.async_wait(hd)
                se.async_release(hd)
            self.handles.clear()
            self.failed, self.why = True, self.why or "a moves job failed"
            return False
        for (seat, down), hd in self.handles.items():
            try:
                self.bytes += int(self.lanes.cross_note(seat, down, self.dev, se.async_info(hd)))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
            se.async_release(hd)
        self.handles.clear()
        self.done = True
        STATS["xchg_p2p_bytes"] = int(STATS.get("xchg_p2p_bytes", 0)) + int(self.bytes)
        return True

    def synchronize(self) -> None:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if not self.flushed:
            self.flush()
        for hd in list(self.handles.values()):
            se.async_wait(hd)
        self.query()


def _prefill_open() -> bool:
    """A prefill chain runs (the cascade's own predicate, the same the placer reads). Never raises; unknown = not open."""
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import _prefill_chain_open

        return bool(_prefill_chain_open())
    except Exception:  # noqa: BLE001
        return False


def _chain_of(drv: Any) -> Any:
    """nemochonk-1219 (e9): the stages the buffer swap plans over = the ONE distributor's (``CascadeSwapDriver.central_chain``, e2).
    The executor read the LEND chain, whose 3080 stage is empty by that chain's own rule on a boot without an external partner's room
    job (``lend_tiers_3080``: written for the room's victims) -- on three cards the exchange's tiers were then the 5090 alone and the
    CPU experts had no partner card to take a free home on: the same cause that made every distributor plan end at
    ``skip_unknown_tier`` before e2. With a V100 room job ``central_chain`` IS the lend chain (same sets, same order): the Qwen
    operation reads what it read. A stand-in driver without ``central_chain`` keeps its lend chain."""
    cls = type(drv)
    fn = getattr(cls, "central_chain", None)
    return fn(drv) if fn is not None else cls.lend_chain(drv)


CARDS_MARK = "FORMHP-XCHG-CARDS"


def takes_part(drv: Any) -> SimpleNamespace:
    """What becomes of every card in the exchange, by tier. ``cards``: exchange with each other; ``ram``: with the host's RAM; ``alone``: with that and nobody else; ``static``, ``refused`` (tier -> why: no ring), ``kept``: left
    out by a rule; ``gone``: hold experts and nobody names them. ``n`` = the experts on each."""
    import sys as _sys

    SC = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    ch = _chain_of(drv)
    seat_of = {int(t): int(s) for t, s in (getattr(drv, "seat_of_tier", None) or {}).items()}
    T = np.asarray(drv.executor.tables.tier_of)
    static = {int(t) for t in SC.static_partner_tiers(drv)} if SC is not None else set()
    chain = [int(t) for t in list(ch.t3080) + list(ch.v100)]
    bx = getattr(drv, "_bufswap", None)
    refused = {t: w for t, w in ((t, bx.dst_refused(t, [int(x) for x in ch.v100])) for t in chain if bx is not None and t not in static) if w}
    cards = [TIER_HOST] + [t for t in chain if t not in static and t not in refused]
    n = {int(t): int(np.count_nonzero(T == t)) for t in [TIER_HOST] + sorted(seat_of)}
    fn = getattr(bx, "_ram_only", None)
    ram, kept = fn(cards) if fn is not None else ([], [])
    alone = [t for t in ram if not HO.on()]        # deepseek-v41-1227: a card that exchanges with the RAM and with no other card keeps its hot experts for good: that is a defect, not "OK"
    gone = {t: n[t] for t in sorted(seat_of) if n[t] and t not in cards and t not in static and t not in refused and (t not in ram or t in alone) and t not in kept}
    return SimpleNamespace(cards=cards, ram=ram, alone=alone, static=static, refused=refused, kept=kept, gone=gone, n=n, seat_of=seat_of, tables=T)


def cards_line(drv: Any, left_out: Optional[Mapping[int, int]] = None) -> str:
    """nemochonk-1223: the cards of the exchange, fastest first, each with
    its experts and the free rows of its fewest / all layers; ``MISSING`` = a partner card with experts that neither the chain nor a rule (a static seat, a card without a ring) names."""
    w = takes_part(drv)
    cards, ram, alone, static, refused, kept, n, seat_of, T = w.cards, w.ram, w.alone, w.static, w.refused, w.kept, w.n, w.seat_of, w.tables

    def one(t: int) -> str:
        free = [int(drv._cap(l, t)) - int(np.count_nonzero(T[l] == t)) for l in range(T.shape[0])]
        return f"tier{t}[{'5090' if t == TIER_HOST else 'seat' + str(seat_of.get(t, '?'))} experts={n.get(t, 0)} free={sum(free)} fewest={min(free) if free else 0}]"

    gone = dict(left_out) if left_out is not None else w.gone
    out = "".join(f" tier{t}[seat{seat_of.get(t, '?')} {w}]" for w, ts in (("static", static), ("no ring", refused), (f"{RR.XCHG_V100_ENV}=0", kept)) for t in sorted(ts) if t in seat_of)
    head = (f"{CARDS_MARK} MISSING " + " ".join(f"tier{t}[seat{seat_of.get(t, '?')} experts={k}]" for t, k in sorted(gone.items())) + " -- experts on a card that takes NO part in the "
            "exchange and that no rule left out: they stay where they are, the card gets nobody; the chain (formhp_construct._wire_v100_room) does not name it"
            + (f" (with {HO.ENV}=0 a V100 exchanges with the host's RAM ALONE: what grows hot there never comes onto a faster card)" if alone else "") + " | ") if gone else f"{CARDS_MARK} OK "
    return head + f"{len(cards)} cards exchange: " + " > ".join(one(t) for t in cards) + ((" | with the host's RAM ALONE: " if alone else " | place against place with the cards before them, and with the host's RAM: ") + " > ".join(one(t) for t in ram) if ram else "") \
        + (f" | left out:{out}" if out else "")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


#: who holds the executor still for a peer room (``CascadeSwapDriver._peer_room_plan_now``): this hold ends with the room (``_peer_room_hold_end``)
PEER_ROOM_HOLD = "pf2b peer room"

#: formhp-xchg-lazy-1120: every this-many-th exchange scan runs without the estimate shortcut (the spare rule's quarantined / locked rows)
XCHG_EXACT_EVERY = 32


def _cards(u: Any) -> Tuple[int, ...]:
    """The card indexes of one index, several, or None."""
    return () if u is None else (int(u),) if isinstance(u, (int, np.integer)) else tuple(int(x) for x in u)


# --- nemochonk-1220 (v18): the GC clock (pdflip/gc_instrument) in the exchange's books ------------------------------------
def _gc_clock_on() -> None:
    try:
        from flliper.srt.pdflip import gc_instrument as _gci

        _gci.clock_on()
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _gc_clock_now() -> Dict[str, Any]:
    try:
        from flliper.srt.pdflip import gc_instrument as _gci

        return _gci.clock_now()
    except Exception:  # noqa: BLE001 -- an instrument
        return {}


def _gc_scan_books(ph: Dict[str, Any], g0: Mapping[str, Any]) -> None:
    """``ph["gc"]`` / ``ph["gc2"]`` = the collections' ms / gen-2 passes since ``g0`` (this scan), and the process's GC clock in STATS (the FORMHP-BUFSWAP
    line): gc_n / gc2_n passes, gc_ms_sum, gc_max_ms / gc2_max_ms / gc2_last_ms (the newest gen-2 pass: its length follows the heap's growth after the
    boot), gc_long (passes above gc_instrument.CLOCK_LONG_MS), gc_frozen (objects the freeze took, as freeze_after_boot counted them ONCE).
    nemochonk-1220 (v18d, K3' 33b6b8822f "v_tick Median 76,4 ms je Runde" against 0.14 ms in production, decode 24.5 tok/s): v18 read
    gc.get_freeze_count() here at every scan -- CPython counts the permanent generation by WALKING its list (gc_list_size), 1 227 167 objects on the
    5090's scheduler thread at every round's tick (build box: 13.7 ms for 1.2 M compact objects; the server's scattered heap more) -- and every 300 s
    permanent_generation_populated() + gc.get_objects(2) on top. Nothing here walks the heap now: O(1) reads of the clock. Never raises."""
    try:
        from flliper.srt.pdflip import gc_instrument as _gci

        g1 = _gci.clock_now()
        if not g1:
            return
        ph["gc"] = max(0.0, float(g1.get("ms", 0.0)) - float(g0.get("ms", 0.0) if g0 else 0.0))
        ph["gc2"] = max(0, int(g1.get("n2", 0)) - int(g0.get("n2", 0) if g0 else 0))
        STATS["xchg_gc_ms_sum"] = round(float(STATS.get("xchg_gc_ms_sum", 0.0)) + float(ph["gc"]), 1)
        STATS["gc_n"], STATS["gc2_n"], STATS["gc_long"] = int(g1.get("n", 0)), int(g1.get("n2", 0)), int(g1.get("long", 0))
        STATS["gc_ms_sum"] = round(float(g1.get("ms", 0.0)), 1)
        STATS["gc_max_ms"], STATS["gc2_max_ms"] = round(float(g1.get("max_ms", 0.0)), 1), round(float(g1.get("max2_ms", 0.0)), 1)
        STATS["gc2_last_ms"] = round(float(g1.get("last2_ms", 0.0)), 1)
        STATS["gc_frozen"] = int(g1.get("frozen", 0))
        STATS["gc_refreezes"] = int(g1.get("refreezes", 0))       # (v20) the refreezes after long gen-2 passes (gc_instrument.refreeze_if_due)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


#: nemochonk-1219 (e16): a scan of the continuous exchange above this many ms on the scheduler thread is NAMED with its phases (FORMHP-BUFSWAP SLOW-SCAN,
#: at most one line per SLOW_SCAN_LOG_S). Device 20.12.2026: xchg_scan_ms_max=504.1 -- half a second inside a decode round, and neither the
#: counters nor the stack sampler said which part of the scan it was (the Qwen operation's log 07.-18.12.: xchg_scan_ms_max=2538.9).
#: nemochonk-422b-1222: the looks an expert in RAM needs above the card's victim (Basalt mistral5 kAdmitMargin 2)
RAM_MARGIN_LOOKS = 2.0
#: s after the last decode round from which an idle server's ticks scan: longer than any round; the pause between two such scans (one costs 15-25 ms); how long
#: after the last move the ticks are woken for more
IDLE_SCAN_S = 0.4
IDLE_STEP_S = 0.06
IDLE_LINGER_S = 2.0
SLOW_SCAN_MS = 50.0
SLOW_SCAN_LOG_S = 10.0


def buffer_cells_without(driver: Any) -> Tuple[int, List[Tuple[int, int]]]:
    """nemochonk-1219 (e11 / e18a): ``(cells, [(layer, tier) ...])`` -- the (layer, swapping card) cells of the driver that have NO
    unoccupied row now: their arena rows (``_cap``: under the K/V ladder the 5090's MAPPED rows) do not exceed their occupancy by
    ``formhp_buffer_swap.BUFFER_ROWS``. ONE census: the boot line (``formhp_construct.buffer_row_census``) and the periodic
    FORMHP-BUFSWAP line read it. A row a load in flight targets is still unoccupied here (the tables say so until the switch)."""
    T = np.asarray(driver.executor.tables.tier_of)
    cells, bad = 0, []
    for tier in [TIER_HOST] + sorted(int(x) for x in driver.seat_of_tier):
        for l in range(int(T.shape[0])):
            cells += 1
            if int(driver._cap(l, tier)) - int(np.count_nonzero(T[l] == tier)) < int(BS.BUFFER_ROWS):
                bad.append((l, int(tier)))
    return cells, bad


def _cascade_fresh_decay() -> Any:
    """CascadeExecutor._fresh_decay (the form heat_fresh_native reproduces), None when the cascade is not loaded."""
    import sys as _sys

    SC = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    ce = getattr(SC, "CascadeExecutor", None) if SC is not None else None
    return getattr(ce, "_fresh_decay", None) if ce is not None else None


class BufSwapHost:
    """``drv`` = the cascade driver (or a fake): ``_central_inputs()``, ``_central_compute(inp)``, ``bufswap_flip(moves)``, ``job``, ``executor.tables``
    (``cpu_row``), ``seat_of_tier``; ``board`` the lane board; ``rings`` = {LN.RING_MARLIN: store, LN.RING_ONECAT: store or None} (``lease`` / ``hold`` /
    ``release_now``); ``v100_tiers`` the tiers that load the 1Cat form; ``host_land(layer, expert, row) -> event or None`` the 5090's own landing."""

    def __init__(self, drv: Any, board: LN.LaneBoard, rings: Mapping[int, Any], v100_tiers: Optional[Sequence[int]],
                 host_land: Callable[[int, int, int], Any], max_switch_moves: int = 480, v100_ckpt: bool = False, v100_ring: int = LN.RING_ONECAT):
        self.drv = drv
        self.board = board
        self.rings = dict(rings)
        #: nemochonk-1220 (v13): the V100 members land from their OWN checkpoint (a raw-format checkpoint, ``formhp_onecat_tier.member_ckpt_mode``): with no 1Cat
        #: record ring a load onto a V100 is a ``LN.RING_CKPT`` command (no bytes, no lease) -- the card's ``V100CkptLoader`` reads the checkpoint itself
        self.v100_ckpt = bool(v100_ckpt)
        #: formhp-exl3-1121: the ring a V100 lane loads from -- the 1Cat ring, or the host ring for a one-form format (EXL3: one record for every card)
        self.v100_ring = int(v100_ring)
        _gc_clock_on()   # nemochonk-1220 (v18): every collection timed -- a scan names the GC time inside it (SLOW-SCAN gc_ms / gc2)
        self.v100 = set(int(t) for t in v100_tiers) if v100_tiers is not None else None   # None = the driver's lend chain at the first launch
        self.host_land = host_land
        self.max_switch = int(max_switch_moves)
        self.flights: List[_Flight] = []
        #: formhp-buffer-swap-1119 (P2B70: both 3080s died -- the plan of the SAME tick re-planned the switched moves (seq 1 and seq 7: (43, 264) -> row 142)
        #: and gave their rows to other experts: the switch's COMMIT goes out at the NEXT boundary, the host tables change only then): the groups of the switch
        #: in flight stay booked (rows reserved, experts busy) until the cascade job that carries them is gone, and nothing is planned meanwhile
        self.switched: List[_Flight] = []
        #: FORMHP-RECORD-FIRST: the groups whose record went out in front of the executor's turn at this boundary (:meth:`record_out`). The next switch may open; the groups stay booked until the next boundary, as
        #: they did (:func:`formhp_buffer_swap.booked`)
        self.leaving: List[_Flight] = []
        self._left_now = False
        #: ``FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD`` (default ON): Soll + chains on the plan thread, never on the scheduler thread (rule 18.11.)
        self.plan_thread = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: the plan thread's share of the wall time. 7.2 step 9: ``FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY`` (default 0.5; before: the old distributor's ``FLLIPER_FORMHP_CENTRAL_DUTY`` 0.2 --
        #: P2B86: 53 plans in 4 min, plan 351 ms then 4x its time as pause: a fresh Soll every 4-5 s)
        self.plan_duty = float(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY", "") or os.environ.get("FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY_DEFAULT", "0.5") or 0.5)
        #: 7.2 step 9: groups with a 5090 leg planned while a prefill chain was open -- KEPT (before: skipped and lost, 17525 in 2.5 min of P2B86) and launched at the first
        #: boundary without a chain, each checked against that boundary's tables; at most ``_held_max`` (the newest plan's)
        self._held_host: List[Tuple[Any, List[int]]] = []
        self._held_max = int(os.environ.get("FLLIPER_FORMHP_BUFSWAP_HELD_MAX", "2048") or 2048)
        #: the scheduler thread's budget per boundary for cpu_first_now (ms; a table scan + one lease per load)
        self.cpu_first_budget_s = max(0.0, float(os.environ.get("FLLIPER_FORMHP_BUFSWAP_CPU_FIRST_MS", "8") or 0.0)) / 1e3
        #: ``FLLIPER_FORMHP_BUFSWAP_TAKE_MS`` (default 12, 0 = unbounded): the scheduler thread's budget to launch the groups of one plan per boundary (see ``_take``)
        self.take_budget_s = max(0.0, float(os.environ.get("FLLIPER_FORMHP_BUFSWAP_TAKE_MS", "12") or 0.0)) / 1e3
        #: ``FLLIPER_FORMHP_BUFSWAP_CPU_FALLBACK`` (default ON): a CPU expert whose Soll card has no unoccupied row goes to the fastest card with a free place now (``cpu_fallback_groups``)
        self.cpu_fallback = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_CPU_FALLBACK", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        self._plan_res: Optional[Dict[str, Any]] = None
        self._plan_busy = False
        self._plan_ms = 0.0
        self._plan_done_t = -1e18
        #: ``FLLIPER_FORMHP_BUFSWAP_PREFILL_HOST`` (default ON): groups with a 5090 leg load in the prefill too -- their rows are in kv_protect, a room / KV change that
        #: must take one calls yield_host first (P2B77: the 5090 held only 20.8 % of the lookups under agent load, up to 1900 rows empty after the lends)--
        #: OFF (P2B78 c3ae64109a: SIGSEGV in land_records of a 5090 load
        #: issued inside a prefill forward); the 5090 is filled after the prefill, before the decode starts (the hand-back gate, Variante A)
        self.host_loads_in_prefill = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PREFILL_HOST", "0")).strip().lower() not in ("0", "false", "off", "no", "")
        #: ``FLLIPER_FORMHP_BUFSWAP_PREFILL_LOADS`` (default ON): peer groups are planned and loaded while a prefill chain is open; nothing switches then
        self.peer_loads_in_prefill = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PREFILL_LOADS", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: ``FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH`` (default ON: a pure FILL may switch in the prefill, rule 12.11. is about the HEAT
        #: exchange): a group whose moves are ALL CPU -> a partner card's free row (no expert leaves a card, no 5090, no exchange) is switched at a boundary inside an open prefill chain too.
        #: P2B84 under 8 agent sessions: the chain was open in 79-94 % of the ticks, 0 switches in two minutes with 3220 groups ready and 249 experts on the CPU beside 2799 free partner rows.
        #: nemochonk-422b-1224: the exchange goes on at the boundaries between a prompt's chunks, partner cards and RAM only. Default OFF: hot experts change places in the decode; the 422B, whose experts
        #: lie in RAM for the greater part, has it on (formhp_model_switches)
        self.prefill_xchg = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PREFILL_XCHG", "0")).strip().lower() in ("1", "true", "on", "yes")
        self.prefill_fill_switch = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_PREFILL_FILL_SWITCH", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: ``FLLIPER_FORMHP_BUFSWAP_CPU_FIRST`` (default ON): every boundary sends every CPU expert that has a spare home on a partner card there at once (``cpu_first_now``)
        self.cpu_first = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_CPU_FIRST", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        self._cpu_waiting = 0
        #: (377) formhp-cpufirst-ringskip-1129 ``FLLIPER_FORMHP_BUFSWAP_CPU_FIRST_RING_SKIP`` (default ON): a CPU expert whose record is not in the ring yet (its read
        #: was started in the background by ``_launch``) does NOT end the card's scan -- the next expert is tried in the same pass, so ONE boundary starts the reads of
        #: every CPU expert that has a spare home. 0 = a record that is not in the ring is taken as "the lane is full", as before (A/B).
        self.cpu_first_ring_skip = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_CPU_FIRST_RING_SKIP", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: why the last ``_launch`` returned None: "seat" (no seat for a card), "board" (the lane has no free slot), "ring" (a record is being read in the
        #: background), "lease" (a record is not in its ring); "" = it launched
        self._launch_miss = ""
        #: ``FLLIPER_FORMHP_BUFSWAP_XCHG`` (default ON): the continuous per-layer exchange
        #: (``exchange_now``) replaces the plan chain (Soll over everything on the plan thread, duty pause, take slices); 0 = the plan chain as before
        self.xchg = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_XCHG", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: ``FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY`` (default ON): the exchange scan passes a full card with nothing to exchange without its row list (formhp-xchg-lazy-1120)
        self.xchg_lazy = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: nemochonk-1220 (v19): on a replay tick (the cascade's tick_deferred, the captured decode path) the scan half --
        #: cpu_first_now + exchange_now -- runs in :meth:`after_launch`, right after the replay launch, on the same thread beside the GPU round instead of
        #: in the pre-replay stretch the card and the peers wait through (11a2cb6806: 72 332 ms of scans in 34 222 ticks = 2.11 ms a round; DSTEP
        #: v_tick mean 3.675 / median 6.82 ms of a 25.26 ms round). Commit, collect and switch stay at the boundary. 0 = in the tick as before.
        self.after_launch_on = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        self._scan_due = False
        #: ``FLLIPER_FORMHP_BUFSWAP_RING_WAIT`` (default ON): a group whose records are not in the ring yet has them read in the background and goes out at the next
        #: boundary -- no file read on the scheduler thread (formhp-xchg-ringwait-1120); 0 = the lease / the landing read the file and wait, as before
        self.ring_wait = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_RING_WAIT", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        #: ``FLLIPER_FORMHP_BUFSWAP_FRESH_W`` (default 2.0; 0 = off, the usage alone): the weight of the fresh decode heat's share in the heat the exchange ranks
        #: with (formhp-xchg-fresh-1120). ``..._FRESH_MIN`` (default 512): fresh lookups a layer needs before its fresh shares count; ``..._FRESH_MIN_E`` (default
        #: 4): fresh lookups an expert needs for a fresh score
        self.fresh_w = _env_float("FLLIPER_FORMHP_BUFSWAP_FRESH_W", 2.0)
        self.fresh_min = _env_float("FLLIPER_FORMHP_BUFSWAP_FRESH_MIN", 512.0)
        self.fresh_min_e = _env_float("FLLIPER_FORMHP_BUFSWAP_FRESH_MIN_E", 4.0)
        self._xchg_sig: Any = None
        self._xchg_more = False
        #: nemochonk-1219 (e24) ``FLLIPER_FORMHP_BUFSWAP_GAIN_GATE`` (default ON): a move of the exchange from one CARD to another by heat goes out
        #: only when its measured gain repays its measured price (:meth:`_heat_gate`); CPU -> card and the buffer row's restore are not gated
        self.gain_gate = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_GAIN_GATE", "1")).strip().lower() not in ("0", "false", "off", "no", "")
        self._gate_cache: Dict[Tuple[int, int], Tuple[Optional[float], str]] = {}
        self._gate_said = ""
        #: nemochonk-1221 (k46) ``FLLIPER_FORMHP_PROMO`` (default ON): the exchange decides by Basalt's tier rule on the per-round counters
        #: (formhp_promo: admit after 2 uses off the 5090, promote 2 looks above the victim, halvings every 128 / 256 decode rows); the launches a scan may
        #: make = the measured round x FLLIPER_FORMHP_PROMO_SHARE / the measured launch. qwen-uebertrag-1223 (q4): for every card against all slower ones,
        #: not only 3080 -> 5090; the gain gate decides where the rule has no counters (:meth:`_ruled`)
        self.promo = PM.on()
        self._promo_budget = PM.Budget(PM.Settings.from_env().share)
        self._cap_memo: Dict[Tuple[int, ...], Tuple[Any, float, np.ndarray]] = {}
        #: seconds of the scheduler thread the exchange's LAUNCHES took since its last settled flip (a ring miss included -- a scan that launches
        #: nothing is no cost of a move): the pair cost it hands the tuner (``CascadeExecutor.settle_exchange_moves``); the tuner adds the
        #: measured slowdown of the rounds with a move in flight
        self._fg_s = 0.0
        self.next_gid = 1
        #: formhp-pf2b-layerbound-1121 (5), the SWITCH-OVER PROBE: ``FLLIPER_FORMHP_PF2B_SWITCH_PROBE`` = records per 3080 of ONE burst into its free buffer rows
        #: (default 480 = 1.2 GiB; 0 = no probe), once per boot at the first boundary ``..._AFTER_S`` (default 420) seconds after this executor was built with
        #: nothing in flight; ``..._WINDOW`` (default 256) = records asked of the ring and not yet answered (formhp_pf2b_pool.RawFill). It measures what a
        #: layer-bound PF2b episode pays to place and to put back: GiB/s of a BURST from the form
        #: ring onto a card -- the heat exchange only ever showed ~43 loads per second, paced by the decode's boundaries, not by the link.
        self.probe_rows = int(_env_float("FLLIPER_FORMHP_PF2B_SWITCH_PROBE", 480.0))
        self.probe_after_s = _env_float("FLLIPER_FORMHP_PF2B_SWITCH_PROBE_AFTER_S", 420.0)
        self.probe_window = max(1, int(_env_float("FLLIPER_FORMHP_PF2B_SWITCH_PROBE_WINDOW", 256.0)))
        self.probe_deadline_s = 30.0
        #: ``..._BLOCK_S`` (default 5.0; 0 = pumped at the boundaries only): the probe's bursts are pumped in a tight loop on THIS thread for at most that long --
        #: what an episode's placement does (the prefill cannot start before its experts lie there). Z1B34, pumped at the boundaries of a busy prefill
        #: phase: 31 pumps in 16.6 s, 480 records = 1.27 GiB per card in 16.5 s (0.07 GiB/s) -- that measured the boundaries, not the ring or the link.
        self.probe_block_s = _env_float("FLLIPER_FORMHP_PF2B_SWITCH_PROBE_BLOCK_S", 5.0)
        #: nemochonk-1222 (experten's hunt v2 on 9daa13d28b: one 290 ms decode round = this pump, ~105 ms on the scheduler thread, beside
        #: a prefill pass): the due probe starts only at a FULL idle of the scheduler (formhp_swap_cascade.note_full_idle: no running decode, no prefill,
        #: nothing in flight or waiting); ``..._IDLE_MAX_S`` (default 1800) after it was due without one it starts under load, named (a WARNING)
        self.probe_idle_max_s = _env_float("FLLIPER_FORMHP_PF2B_SWITCH_PROBE_IDLE_MAX_S", 1800.0)
        self._probe_due_t: Optional[float] = None
        self._probe: Optional[Dict[str, Any]] = None
        self._probe_done = False
        self._t_born = time.monotonic()
        # nemochonk-1220 (r1, the small ring sized from its need): the probe's burst and window take a quarter of the Marlin ring per card (two 3080s:
        # half) -- before: 480 records and 2 x 256 in flight against 3208 slots; a ring of ~130 slots would have hit its own handed-out slots. A launch
        # that finds the ring full gets formhp_formstore.RingFull (a LookupError: a miss, back at the next boundary).
        _ns = int(getattr(self.rings.get(LN.RING_MARLIN), "n_slots", 0) or 0)
        if _ns > 0:
            self.probe_window = min(self.probe_window, max(1, _ns // 4))
            self.probe_rows = min(self.probe_rows, max(0, _ns // 4))
        self.ring_slots = _ns

    # -- books ------------------------------------------------------------------------------------------------------------------
    def expert_bytes(self) -> int:
        """What one expert is to the link: a row of the RAM tier, else a record of the form ring; 0 = neither can be asked."""
        per = self.__dict__.get("_expert_bytes")
        if per is None:
            try:
                row = next(r for r in self.drv.store.cpu[0] if r is not None)
                per = int(row.gu.numel()) * int(row.gu.element_size()) + int(row.down.numel()) * int(row.down.element_size())
            except Exception:  # noqa: BLE001 -- no such rows (a boot with every expert on a card)
                per = int(getattr(self.rings.get(LN.RING_MARLIN), "rec_bytes", 0) or 0)
            self._expert_bytes = per
        return per

    def record_out(self) -> None:
        """The switch's record went out in front of the executor's turn at this boundary (``CascadeSwapDriver._record_first``): the tables carry its moves, the next switch may open."""
        self._fly_done()
        self.leaving, self.switched, self._left_now = self.switched, [], True       # (who stood there is a boundary old: free, as ever)

    def _old_rounds_over(self) -> bool:
        """Every round that was launched with the table before the last switch is over, however far ahead of the cards the host is: the event the driver records behind each edit of the table says so
        (``CascadeSwapDriver._commit_pending``; none waits = the host has waited for it, at the head of every boundary or in the edit itself). In a decode RUN of the C++ loop the switch ends, and the tables follow, only
        once that is so (``_nohalt_confirm``). Asked, never waited for."""
        fn = getattr(type(self.drv), "_fence_open", None)
        return fn is None or bool(fn(self.drv))

    def busy(self) -> Dict[int, Set[int]]:
        out: Dict[int, Set[int]] = {}
        for f in BS.booked(self) + list(AC.under_way(self)):
            for m in f.moves:
                out.setdefault(int(m[0]), set()).add(int(m[1]))
        return out

    def _lent_book(self, lr: Any) -> Tuple[Dict[Tuple[int, int], Set[int]], Optional[np.ndarray], Optional[np.ndarray]]:
        """The standbys of the 5090's lent rows as the scan needs them: ({(tier, layer): rows}, [L, E] whose standby is in RAM, [L, E] whose is a 3080's row; None = nobody has one). READ ONLY.
        Built once a switch: the book changes with a committed one alone, and the walk over 640 entries was a tenth of the scan, asked for in every one of them."""
        x = lr.installed() if hasattr(lr, "installed") else None
        sb, tb = getattr(x, "standby", None), getattr(getattr(self.drv, "executor", None), "tables", None)
        n, st = sum(map(len, sb.values())) if isinstance(sb, dict) else 0, getattr(x, "stats", None)
        if not n or not isinstance(st, dict) or getattr(tb, "gen", None) is None:
            return lr.standby_rows(), None, None
        # (a switch edits the table first and the book behind it: who came is counted there, who left is missing)
        key = (id(x), int(tb.gen), n, st.get("fills"), st.get("no_standby"), st.get("standby_overwritten"))
        kept = self.__dict__.get("_lent_kept")
        if kept is None or kept[0][0] != key[0] or kept[2].shape != np.shape(tb.tier_of):
            kept = [None, {}, np.zeros(np.shape(tb.tier_of), bool), np.zeros(np.shape(tb.tier_of), bool), {}]           # (the key, the rows, who, the others, each layer's book as it was)
        if kept[0] != key:
            _k, rows, who, others, was = kept
            for l in [l for l in was if l not in sb]:
                self._lent_layer(rows, who, others, was, l, {})
            for l, d in sb.items():
                if was.get(l) != d and 0 <= int(l) < who.shape[0]:                    # (a switch changes some layers' books)
                    self._lent_layer(rows, who, others, was, l, d)
            kept[0] = key
            self._lent_kept = kept
        return kept[1], kept[2], kept[3]

    @staticmethod
    def _lent_layer(rows: Dict[Tuple[int, int], Set[int]], who: np.ndarray, others: np.ndarray, was: Dict[int, Dict[int, Tuple[int, int]]], l: int, d: Mapping[int, Tuple[int, int]]) -> None:
        """One layer's part of :meth:`_lent_book`, anew."""
        for t in {int(t) for t, _r in was.get(l, {}).values()}:
            rows.pop((t, int(l)), None)
        who[int(l)] = others[int(l)] = False
        for e, (t, r) in d.items():
            rows.setdefault((int(t), int(l)), set()).add(int(r))
            if 0 <= int(e) < who.shape[1]:
                (who if int(t) == TIER_CPU else others)[int(l), int(e)] = True
        was[l] = dict(d)

    def reserved(self) -> Dict[Tuple[int, int], Set[int]]:
        """(tier, layer) -> rows a load in flight targets."""
        memo = self.__dict__.get("_res_memo")
        if memo is not None:
            return memo
        # nemochonk-1223: kept for as long as the same groups are under way (asked 6.5 times a round: by every spare rule of a switch's check). The groups themselves are
        # held in the key's list, so an identity cannot come back; a group's rows change in the list only where the KV takes the 5090's of them (yield_host, which forgets what
        # is kept here). READ ONLY for the caller: the scan, which adds the rows it hands out, takes a copy
        fl = BS.booked(self) + list(AC.under_way(self))
        kept = self.__dict__.get("_res_kept")
        if kept is None or len(kept[0]) != len(fl) or not all(a is b for a, b in zip(kept[0], fl)):
            out: Dict[Tuple[int, int], Set[int]] = {}
            for f in fl:
                for tr, l, r in f.rows:
                    out.setdefault((int(tr), int(l)), set()).add(int(r))
            kept = self._res_kept = (fl, out)
        # nemochonk-1221 (k48 S3): the 3080 row a lent 5090 expert came from keeps its bytes as the expert's STANDBY (the give-back switches onto it):
        # no other expert is placed there (formhp_lend_rows). Never kept with the groups' rows: a lend grows and goes back without a group beginning or ending
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        lent: Any = {}
        if lr is not None:
            try:
                lent = self._lent_book(lr)[0]
            except Exception as exc:  # noqa: BLE001 -- the kept book is a shortcut: the rows themselves are asked for then. Without them an expert would be put where a lent one goes back to
                STATS["lent_book_unread"] = STATS.get("lent_book_unread", 0) + 1
                if STATS["lent_book_unread"] == 1:
                    logger.error("FORMHP-BUFSWAP the kept book of the rows lent experts go back to is not readable (%s: %s): they are asked for anew every time (lent_book_unread counts it)", type(exc).__name__, exc)
                try:
                    lent = lr.standby_rows()
                except Exception:  # noqa: BLE001 -- the book is read only
                    lent = {}
        pl = sys.modules.get("flliper.srt.formhp_partner_lend")      # nemochonk-422b-1225: a partner card's lent rows are filled by nobody else, their experts' RAM rows written by nobody
        away = pl.reserved() if pl is not None else {}
        if not lent and not away:
            return kept[1]
        # ds41-1229: the two put together, kept for as long as neither has changed (some 700 rows with 17 lent levels, asked for seven times a round, half a ms). The lent rows' book is one object that is
        # edited where it stands: its key says when (:meth:`_lent_book`); an answer without one (nobody has kept a book) is put together every time
        book = self.__dict__.get("_lent_kept")
        key = (kept[0], book[0]) if not away and book is not None and lent is book[1] else None
        both = self.__dict__.get("_res_both")
        if key is not None and both is not None and both[0][0] is key[0] and both[0][1] is key[1]:
            return both[1]
        out = dict(kept[1])                                      # (a set that has nothing added to it is the book's own: nobody writes into any of them)
        for held in (lent, away):
            for k_, rows in held.items():
                k_ = (int(k_[0]), int(k_[1]))
                out[k_] = out[k_] | set(rows) if k_ in out else rows if isinstance(rows, set) else set(rows)
        self._res_both = None if key is None else (key, out)
        return out

    # -- 1. collect -------------------------------------------------------------------------------------------------------------
    def _state(self, f: _Flight) -> str:
        """``wait`` until every load of the group is over, then ``ready`` or ``fail``. A group that has lost one of its loads stays booked for the others: a card that is still at it writes into the row it was
        given (a V100 that has been told "clear" does, whatever became of the group's other half), and with the group the row would be anybody's. The next expert's bytes and the late ones then lie mixed under
        a right number, and an EXL3 row has nothing a check could find that by."""
        if f.batch is not None:
            return XB.state(self, f, STATS)
        bad: List[Tuple[_Load, int]] = []
        wait, lost = False, 0
        for ld in f.loads:
            if ld.kind == "host":
                ev = ld.event
                over = ev is None or ev.query()
                if getattr(ev, "lost", False):
                    lost += 1
                elif getattr(ev, "failed", False):          # (asked behind the query, which may be what finds it out; card <-> card jobs that failed have been waited for, all of the batch)
                    bad.append((ld, 0))
                elif not over:
                    wait = True
                continue
            st, aux = self.board.status(ld.seat, ld.seq)
            if st == LN.PENDING:
                wait = True
            elif st == LN.FAIL:
                bad.append((ld, int(aux)))
            elif st != LN.DONE:                             # (nobody has kept what the card said: it counts as not done, and says nothing about the way)
                lost += 1
        if wait:
            return "wait"
        if f.broke:
            self._look_at(f, "its last copy is through")
            f.broke = ""
        if lost:
            n = STATS["answers_lost"] = STATS.get("answers_lost", 0) + lost
            if n == lost or n // 1000 != (n - lost) // 1000:
                logger.warning("FORMHP-BUFSWAP what the cards said of %d load(s) nobody has asked for in time is not kept (%d since the start): the group is dropped, its experts stay where they are", lost, n)
        if bad:
            self._learn_failed(f, bad)
        return "fail" if bad or lost else "ready"

    def _learn_failed(self, f: _Flight, bad: Sequence[Tuple[_Load, int]]) -> None:
        """What failed loads say about the way they went. A group is asked for this once: it leaves with the answer."""
        cards = [(ld, aux) for ld, aux in bad if ld.kind != "host"]
        if len(cards) < len(bad):
            STATS["xchg_p2p_failed_groups"] = STATS.get("xchg_p2p_failed_groups", 0) + 1   # k46e: a card <-> card job not taken / failed
        pushed: Set[Tuple[int, int]] = set()
        for i, (ld, aux) in enumerate(cards):
            ring, seat, src = int(ld.ring_id), int(ld.seat), int(ld.src)
            if i == 0:
                k = f"fail_seat{seat}_aux{aux}"             # named once per group
                STATS[k] = STATS.get(k, 0) + 1
            if ring == LN.RING_RAM_IN:                      # this card did not take a CPU row itself: its loads go over the record ring for a while
                self._ram_in().bad.update(sorted({int(m[4]) for m in f.moves}))
            elif ring == LN.RING_P2P_IN:
                STATS["xchg_pull_failed"] = STATS.get("xchg_pull_failed", 0) + 1
                self._way_off(READS, (seat, src), "it could not read an expert there")
            elif ring in (LN.RING_P2P_TAKE, LN.RING_P2P_OUT) and ld.key not in pushed:     # (two commands, one expert: if one fails the other does)
                pushed.add(ld.key)
                STATS["xchg_push_failed"] = STATS.get("xchg_push_failed", 0) + 1
                self._way_bad(WRITES, (src, seat) if ring == LN.RING_P2P_TAKE else (seat, src))
            elif ring in (LN.RING_STATION_GIVE, LN.RING_STATION_TAKE) and ld.key not in pushed:
                if aux != LN.AUX_EXPERT and any(x.key == ld.key and a_ == LN.AUX_EXPERT for x, a_ in cards):
                    continue                                 # (the card that waited for him: it says only that he did not come)
                pushed.add(ld.key)
                self._area_bad((seat, src) if ring == LN.RING_STATION_TAKE else (src, seat), ld.key, aux)
        for t in [ld.event for ld, _aux in bad if isinstance(ld.event, ST.Trip) and ld.event.bad]:
            if not t.here or t.job.__dict__.setdefault("said", t) is t:                                  # (a job the 5090's engine did not take is ONE failure, however many experts were in it)
                self._area_bad((t.seat, ON_5090) if t.down else (ON_5090, t.seat), t.key, t.aux, t.why)

    def _area_bad(self, pair: Tuple[int, int], key: Tuple[int, int], aux: int, why: str = "") -> None:
        """An expert did not come by way of a landing area. Either it is him (``LN.AUX_EXPERT``): he goes over the rings to and from that V100's form from now on, everybody else as before. Or it counts against the way."""
        if aux != LN.AUX_EXPERT:
            STATS["station_failed"] = STATS.get("station_failed", 0) + 1
            return self._way_bad(AREAS, pair, why)
        own = self.__dict__.setdefault("_own_form", set())
        own.add((int(key[0]), int(key[1])))
        STATS["station_own_form"] = len(own)
        logger.warning("FORMHP-BUFSWAP layer %d expert %d has no one global scale for his gate and up rows: he goes over the host's RAM where the form changes (%d such experts so far), the way itself stands", key[0], key[1], len(own))

    def _way_bad(self, kind: str, pair: Tuple[int, int], why: str = "") -> None:
        n = self.__dict__.setdefault("_way_bads", {})
        n[(kind, pair)] = n.get((kind, pair), 0) + 1
        if n[(kind, pair)] >= self.PUSH_FAIL_MAX:
            self._way_off(kind, pair, f"{n[(kind, pair)]} experts in a row did not arrive" + (f" (the last one: {why})" if why else ""))

    #: so many failures in a row until a card that writes into another one's rows no longer does, or nobody goes through that landing area between the two (one may be a row that did not get clear in time)
    PUSH_FAIL_MAX = 3
    #: s a way between two cards rests that has failed; the next move that has it tries it. Each time that one fails, too, it rests twice as long, up to the most
    WAY_REST_S, WAY_REST_MOST_S = 60.0, 3600.0

    def _way_off(self, kind: str, pair: Tuple[int, int], why: str) -> None:
        """What changes places over this way goes over the host's RAM for a while. ``pair`` = (who copies, the other seat), as in ``CardPaths``' set of that name; (who gets him, who has him) for :data:`AREAS`."""
        ctx = self._p2p_ctx()
        off = getattr(getattr(ctx[0], "paths", None), kind, None) if ctx is not None else None
        off = getattr(off, "off", None) if kind == AREAS else off
        if off is None or pair in off:
            return
        rests = self.__dict__.setdefault("_way_rests", {})
        s = rests[(kind, pair)] = min(self.WAY_REST_MOST_S, 2.0 * rests[(kind, pair)]) if (kind, pair) in rests else self.WAY_REST_S
        off.add(pair)
        self._ways_now = None
        self.__dict__.setdefault("_ways_off", {})[(kind, pair)] = (time.monotonic() + s, off)
        STATS["xchg_ways_off"] = STATS.get("xchg_ways_off", 0) + 1
        logger.warning("FORMHP-BUFSWAP WAY OFF: %s, %s: over the host's RAM for %.0f s, then the straight way is tried again", self._way_name(kind, pair), why, s)

    @staticmethod
    def _way_name(kind: str, pair: Tuple[int, int]) -> str:
        a, b = ("the 5090" if x == ON_5090 else f"seat {x}" for x in pair)
        return f"{a} takes from {b} by way of a landing area" if kind == AREAS else f"{a} {'reads' if kind == READS else 'writes'} {b} straight"

    def _ways_again(self) -> None:
        """The ways that have rested long enough. Asked where a way is looked for."""
        ways = self.__dict__.get("_ways_off")
        if not ways:
            return
        now = time.monotonic()
        for kind, pair in [k for k, (at, _off) in ways.items() if now >= at]:
            ways.pop((kind, pair))[1].discard(pair)
            self._ways_now = None
            if kind != READS:
                self._way_bads[(kind, pair)] = self.PUSH_FAIL_MAX - 1            # (one more failure decides)
            logger.warning("FORMHP-BUFSWAP WAY TRIED AGAIN: %s", self._way_name(kind, pair))

    def _way_good(self, f: _Flight) -> None:
        """Every load of the group has arrived: the ways they went have nothing on their account any more."""
        if any(ld.kind == "peer" and int(ld.ring_id) == LN.RING_RAM_IN for ld in f.loads):
            for t in {int(m[4]) for m in f.moves}:
                self._ram_in().bad.good(t)
        rests, n = self.__dict__.get("_way_rests"), self.__dict__.get("_way_bads")
        if not rests and not n:
            return
        for ld in f.loads:
            ring, seat, src = int(ld.ring_id), int(ld.seat), int(ld.src)
            if isinstance(ld.event, ST.Trip):
                way = (AREAS, (ld.event.seat, ON_5090) if ld.event.down else (ON_5090, ld.event.seat))
            else:
                way = {LN.RING_P2P_TAKE: (WRITES, (src, seat)), LN.RING_P2P_IN: (READS, (seat, src)), LN.RING_STATION_TAKE: (AREAS, (seat, src))}.get(ring)
            if way is None:
                continue
            if n:
                n.pop(way, None)
            if rests and rests.pop(way, None) is not None:
                logger.warning("FORMHP-BUFSWAP WAY GOOD: %s again", self._way_name(*way))

    def collect(self) -> List[_Flight]:
        ready: List[_Flight] = []
        keep: List[_Flight] = []
        unbooked: List[_Flight] = []
        for f in self.flights:
            st = self._state(f)
            if st == "ready" and f.copies and not all(int((self.drv.holder or {}).get(l_, {}).get(r_, -1)) == e_ for l_, e_, r_ in f.copies):
                st = "fail"                         # the CPU row was given to somebody else while a card read it: what it holds is not known to be this expert
                STATS["order_copy_lost"] = STATS.get("order_copy_lost", 0) + 1
            if st == "ready" and f.p2p_book:
                # k46e: the card <-> card bytes are in the 3080's row (the moves job is done) -- its loader books the row as the expert's ready copy
                # (LN.RING_P2P_BOOK) before the switch may flip it; the group waits for that DONE like for a load (device: without the book
                # the 3080's COMMIT found "no DOWN slot carries its bytes" and the rank died)
                unbooked.append(f)
                f.t_copy = f.t_copy or time.monotonic()
                keep.append(f)
                continue
            if st == "ready":
                if not f.t_ready:
                    f.t_ready = time.monotonic()
                    self._way_good(f)
                ready.append(f)
            elif st == "fail":
                STATS["failed_groups"] += 1
                self._xchg_more = True      # k46e: the dropped group's exchange is due again -- the next scan does not wait for a heat / table change
            else:
                if f.t0 and not f.late and time.monotonic() - f.t0 > self.WAITS_S:
                    self._say_late(f)
                keep.append(f)
        self.post_books(unbooked)
        self.flights = keep + ready          # ready groups stay booked until they are switched
        STATS["ready"] = len(ready)
        return ready

    #: s until a group that still waits is named: a copy takes some ms, and whoever waits for another card gives up after some s
    WAITS_S = 30.0

    def _say_late(self, f: _Flight) -> None:
        """A group stays booked until every card has answered. One that never does would hold its rows without a word: one line a group, with who is asked for what."""
        f.late = True
        STATS["late_groups"] = STATS.get("late_groups", 0) + 1
        who = [f"seat {s} ({n} of its commands {q} to {q + k - 1})" for s, q, k in (f.batch.seqs if f.batch is not None else ()) for n in (self.board.answers(s, q, k)[0],) if n]
        for ld in f.loads:
            ev = ld.event
            if isinstance(ev, ST.Trip):
                who += [] if ev.over else [f"seat {ev.seat} (its landing area, command {ev.seq or 'not given yet'})"]
            elif ld.kind == "host":
                who += [] if ev is None or ev.query() else ["a copy of the 5090's"]
            elif self.board.status(ld.seat, ld.seq)[0] == LN.PENDING:
                who.append(f"seat {ld.seat} (command {ld.seq} of kind {ld.ring_id})")
        logger.error("FORMHP-BUFSWAP group %d of layers %s has waited %.0f s for %s: its rows %s stay taken until they have answered (%d such groups so far)", f.gid, sorted({int(l) for _t, l, _r in f.rows})[:8],
                     time.monotonic() - f.t0, ", ".join(dict.fromkeys(who)) or "nobody: all have answered just now", [tuple(map(int, r)) for r in f.rows[:8]], STATS["late_groups"])

    def post_books(self, flights: Sequence[_Flight]) -> None:
        """k46e: the 3080s hear which rows of theirs this card has written itself (``LN.RING_P2P_BOOK``): a load of the group like any other, no switch before its DONE. Asked by :meth:`collect` for the exchange's
        groups and by ``formhp_ahead_copies.settle`` for a copy (qwen-1224: start 15, 24.12., two copies on 3080s without it: both cards refused the switch)."""
        book: Dict[int, List[Tuple[_Flight, Tuple[int, int, int, int]]]] = {}
        for f in flights:
            for b_ in f.p2p_book:
                book.setdefault(int(b_[0]), []).append((f, b_))
        for seat_, its in book.items():
            if self.board.free_slots(seat_) < len(its):
                STATS["xchg_p2p_book_waits"] = STATS.get("xchg_p2p_book_waits", 0) + 1   # the lane is full: the next boundary
                continue
            seqs = self.board.post(seat_, [(int(l_), int(e_), int(r_), LN.RING_P2P_BOOK, 0, 0, f.gid) for f, (_s, l_, e_, r_) in its])
            for (f, (_s, l_, e_, r_)), sq in zip(its, seqs):
                f.loads.append(_Load("peer", seat=int(seat_), seq=int(sq), ring_id=LN.RING_P2P_BOOK, key=(int(l_), int(e_))))
            for f in {id(f_): f_ for f_, _b in its}.values():
                f.p2p_book = [b_ for b_ in f.p2p_book if int(b_[0]) != int(seat_)]
            STATS["xchg_p2p_books"] = STATS.get("xchg_p2p_books", 0) + len(its)

    # -- 2. switch --------------------------------------------------------------------------------------------------------------
    def switch(self, ready: List[_Flight], out: Optional[Callable[[], None]] = None) -> int:
        """``out``: called as soon as the switch's job is open and booked, in front of what this executor only counts (:meth:`late_switch`: its record goes out then)."""
        if not ready:
            return 0
        if getattr(self.drv, "job", None) is not None:
            STATS["switch_busy"] += 1
            return 0
        why_fn = getattr(self.drv, "bufswap_hold_why", None)
        if why_fn is not None:
            why = why_fn()
        else:
            may = getattr(self.drv, "bufswap_may_switch", None)
            why = "held" if (may is not None and not may()) else None
        if why is not None:
            STATS["switch_held"] = STATS.get("switch_held", 0) + 1   # the KV grow / the hand-back's claim goes first; the loads go on
            k = "switch_held_" + str(why)                            # 7.2: WHICH blocker (hold_<tag> / lendack_<wishes>) -- the line names it
            STATS[k] = STATS.get(k, 0) + 1
            return 0
        ready = self._drop_staged(self._drop_lost(ready))
        if not ready:
            return 0
        take: List[_Flight] = []
        n = 0
        stale: List[_Flight] = []
        # one look at every group at once where nothing is wrong (the everyday case), group by group where it is not certain (nemochonk-1223). Loaded one by one (nemochonk-422b-1225) a yes also spares the
        # driver its own look at the same moves
        ok_all = not XB.lean(self) and sum(len(f.moves) for f in ready) <= self.max_switch and self._all_free([m for f in ready for m in f.moves])
        all_ok = ok_all or self._all_valid(ready)
        for f in sorted(ready, key=lambda x: x.t0):
            if not all_ok and not self._still_valid(f):
                stale.append(f)   # another writer took a row / moved a source since the plan: THIS group goes, its copies sit in rows nobody routes to
                self._note_stale(f)
                continue
            if n + len(f.moves) > self.max_switch and take:
                break
            take.append(f)
            n += len(f.moves)
        if stale:
            ids_s = {id(f) for f in stale}
            self.flights = [f for f in self.flights if id(f) not in ids_s]
            STATS["stale_groups"] = STATS.get("stale_groups", 0) + len(stale)
        if not take:
            return 0
        moves = [m for f in take for m in f.moves]
        if all(f.batch is not None for f in take) and XB.lean(self):
            return self._switch_batches(take, moves)
        flip = getattr(self.drv, "bufswap_flip_checked", None) if ok_all else None
        if not (flip or self.drv.bufswap_flip)(moves):
            STATS["switch_refused"] += 1
            # a refused flip (sources moved meanwhile, a destination taken): the groups are dropped -- the next plan sees the tables as they are
            ids = {id(f) for f in take}
            self.flights = [f for f in self.flights if id(f) not in ids]
            STATS["failed_groups"] += len(take)
            return 0
        ids = {id(f) for f in take}
        self.switched = list(take)   # booked until the switch job is gone (tick); and no moment in no book
        self.flights = [f for f in self.flights if id(f) not in ids]
        t_sw = time.monotonic()
        for f in take:
            f.t_switch = t_sw
        STATS["switched_groups"] += len(take)
        STATS["switched_moves"] += len(moves)
        pd_, pu_ = sum(int(f.p2p_down) for f in take), sum(int(f.p2p_up) for f in take)
        if pd_ or pu_:
            # k46e (hart "bar1_down / bar1_up > 0 ... echte Bytes im Flip-Job"): the flip job carries its card <-> card moves; the
            # cascade's job line counts them into bar1_down / bar1_up (job.bdown / land_bar stay the old mailbox path's)
            j = getattr(self.drv, "job", None)
            if j is not None and getattr(j, "bufswap", False):
                j.p2p_down = int(getattr(j, "p2p_down", 0) or 0) + pd_
                j.p2p_up = int(getattr(j, "p2p_up", 0) or 0) + pu_
            STATS["xchg_p2p_flipped_down"] = STATS.get("xchg_p2p_flipped_down", 0) + pd_
            STATS["xchg_p2p_flipped_up"] = STATS.get("xchg_p2p_flipped_up", 0) + pu_
        if out is not None:
            out()
        self._settle(moves)
        return len(moves)

    def _switch_batches(self, take: List[_Flight], moves: List[Tuple[int, ...]]) -> int:
        """nemochonk-1223: ready batches out as ONE record, begun and booked in this call (formhp_swap_cascade.flip_batch): nothing of it is left for the next boundary. The rows
        they leave are handed out from the next boundary on (``self.switched`` until then): the round that reads them may still run."""
        m = np.concatenate([f.batch.moves[:f.batch.layers.size] for f in take] + [f.batch.moves[f.batch.layers.size:] for f in take])
        t0, gen = time.perf_counter(), int(self.drv.executor.tables.gen)
        got = self.drv.flip_batch(m, moves, max(time.monotonic() - f.t0 for f in take))
        if got is None:                                     # the record before is not acked yet: the batches stay ready, their rows booked
            STATS["switch_ack_waits"] = STATS.get("switch_ack_waits", 0) + 1
            return 0
        ids = {id(f) for f in take}
        self.flights = [f for f in self.flights if id(f) not in ids]
        if not got:
            STATS["switch_refused"] += 1
            STATS["failed_groups"] += len(take)
            return 0
        XB.moved(self, m, gen)
        self.arrived(int(getattr(getattr(self.drv, "host", None), "round_no", 0) or 0), take)
        self.switched, now = list(take), time.monotonic()
        n = m.shape[0] // 2
        for f in take:
            f.t_switch = now
        STATS["switched_groups"] += n
        STATS["switched_moves"] += len(moves)
        for k in ("xchg_p2p_flipped_down", "xchg_p2p_flipped_up"):
            STATS[k] = STATS.get(k, 0) + n
        try:
            fg, self._fg_s = float(self._fg_s), 0.0
            early = XB.books(self.drv.executor, m, fg + time.perf_counter() - t0)
            if early:
                STATS["xchg_reversed_early"] = STATS.get("xchg_reversed_early", 0) + early
        except Exception as exc:  # noqa: BLE001 -- the gate's instrument, never the switch
            STATS["xchg_settle_error"] = f"{type(exc).__name__}:_{exc}"[:100].replace(" ", "_")
        return len(moves)

    #: the loads that bring an expert straight out of another partner card, or by way of a V100's landing area
    BY_CARD = {LN.RING_P2P_IN, LN.RING_P2P_TAKE, LN.RING_STATION_TAKE}

    def _fly_done(self) -> None:
        """nemochonk-1223: where an exchange's time goes, as this thread sees it (a tick a round, so every stretch is whole rounds): the copy, the 3080's booking of the
        row it got, the wait until the switch before it is through, its own switch. c13: a layer exchanged once every six rounds with the link at 5 %. Sums in
        FORMHP-BUFSWAP ``fly_n / fly_copy_ms / fly_book_ms / fly_slot_ms / fly_switch_ms``."""
        now = time.monotonic()
        for f in self.switched:
            if not (f.xchg and f.t0 and f.t_ready and f.t_switch):
                continue
            c = f.t_copy or f.t_ready
            for k, v in (("fly_copy_ms", c - f.t0), ("fly_book_ms", f.t_ready - c), ("fly_slot_ms", f.t_switch - f.t_ready), ("fly_switch_ms", now - f.t_switch)):
                STATS[k] = float(STATS.get(k, 0.0)) + v * 1e3
            STATS["fly_n"] = int(STATS.get("fly_n", 0)) + 1
            # v100-direkt-qwen-1228: until both experts of an exchange with a V100 lie in their rows -- card to card, of these with the 5090 (``fly_card5090_n`` / ``_ms``), or a record out of the RAM's rings
            # (``fly_ring_n`` / ``fly_ring_ms``)
            trips = any(isinstance(ld.event, ST.Trip) for ld in f.loads)
            ways = {int(ld.ring_id) for ld in f.loads if ld.kind == "peer"}
            for kind in ("card", "card5090") if trips else ("card",) if ways & self.BY_CARD else ("ring",) if ways & {LN.RING_MARLIN, LN.RING_ONECAT} else ():
                STATS[f"fly_{kind}_n"] = STATS.get(f"fly_{kind}_n", 0) + 1
                STATS[f"fly_{kind}_ms"] = round(STATS.get(f"fly_{kind}_ms", 0.0) + (f.t_ready - f.t0) * 1e3, 1)

    def _drop_lost(self, ready: List[_Flight]) -> List[_Flight]:
        """The groups whose bytes went with an unmapped lent row leave (nemochonk-422b-1225): the row may be mapped again, "free" and inside the card's rows -- every check of the switch says yes, and the
        expert would compute with an empty page. Their experts stay where they are; the next scan plans them anew."""
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        if lr is None or not hasattr(lr, "lost_since"):
            return ready
        gen = lr.cut_gen()
        lost = {id(f) for f in ready if f.lend_gen != gen and any(int(m[4]) == TIER_HOST and lr.lost_since(f.lend_gen, int(m[0]), int(m[5])) for m in f.moves)}
        if not lost:
            return ready
        self.flights = [f for f in self.flights if id(f) not in lost]
        self._xchg_more = True
        n = STATS["lend_lost_groups"] = STATS.get("lend_lost_groups", 0) + len(lost)
        if n <= 8 or n % 64 == 0:
            logger.warning("FORMHP-BUFSWAP LEND-LOST %d group(s) dropped before their switch: the lent 5090 rows they were copied into were given back meanwhile (%d so far) -- their experts stay at home", len(lost), n)
        return [f for f in ready if id(f) not in lost]

    def _drop_staged(self, ready: List[_Flight]) -> List[_Flight]:
        """The same for a partner card's lent row: a prefill has staged there since the copy began, the row holds another window's experts. The card's own lock lets neither begin beside the other
        (formhp_lent_stage); this is the host's look at it, and it says so."""
        pl = sys.modules.get("flliper.srt.formhp_partner_lend")
        lost = {id(f) for f in ready if pl.staged_over(f, self.board)} if pl is not None else set()
        if not lost:
            return ready
        self.flights = [f for f in self.flights if id(f) not in lost]
        self._xchg_more = True
        n = STATS["partner_lost_groups"] = STATS.get("partner_lost_groups", 0) + len(lost)
        logger.error("FORMHP-PARTNER-LEND %d group(s) dropped before their switch: the partner card staged a prefill in their rows after the copies had begun (%d so far) -- its lock must not allow that", len(lost), n)
        return [f for f in ready if id(f) not in lost]

    def _settle(self, moves: Sequence[Tuple[int, int, int, int, int, int]]) -> None:
        """nemochonk-1219 (e24): the flipped moves into the executor's ping-pong books and the tuner's pair cost (the scans' seconds since the last
        flip) -- :meth:`CascadeExecutor.settle_exchange_moves`. A stand-in executor without it: nothing. Never raises (an instrument of the gate)."""
        ex_ = getattr(self.drv, "executor", None)
        fn = getattr(ex_, "settle_exchange_moves", None)
        if fn is None or not moves:
            return
        try:
            rev, _n = fn(list(moves), float(self._fg_s))
            self._fg_s = 0.0
            if rev:
                STATS["xchg_reversed_early"] = STATS.get("xchg_reversed_early", 0) + int(rev)
        except Exception as exc:  # noqa: BLE001
            STATS["xchg_settle_error"] = f"{type(exc).__name__}:_{exc}"[:100].replace(" ", "_")

    def _note_stale(self, f: _Flight) -> None:
        """nemochonk-1223: why a loaded group was thrown away -- the first three and every 1024th by name. One now and then is another writer's; a stream of them is a scan that plans what
        cannot be switched (212 165 in seven minutes on 23.12., and no line said so)."""
        n = self._stale_n = int(self.__dict__.get("_stale_n", 0)) + 1
        if n <= 3 or n % 1024 == 0:
            m = f.moves[0] if f.moves else ()
            logger.warning("FORMHP-BUFSWAP STALE group %d thrown away after its loads: layer %s expert %s tier %s -> tier %s row %s (%d move(s)): %s", n,
                           *([int(m[0]), int(m[1]), int(m[2]), int(m[4]), int(m[5])] if m else ["-"] * 5), len(f.moves), str(self.__dict__.get("_stale_why", "-"))[:240])

    def _all_valid(self, flights: Sequence[_Flight]) -> bool:
        """nemochonk-1223: :meth:`_still_valid` for every ready group at once (one pass over the tables). False = not all, or it cannot be said: each is asked alone."""
        if flights and all(f.batch is not None for f in flights) and XB.lean(self):
            return XB.valid(self, flights)
        none = getattr(self.drv, "flip_clean", None)
        caps = getattr(self.drv, "_cap", None)
        if none is None or caps is None:
            return False
        try:
            mv = [m for f in flights for m in f.moves]
            top: Dict[Tuple[int, int], int] = {}
            for m in mv:
                k = (int(m[0]), int(m[4]))
                top[k] = max(top.get(k, -1), int(m[5]))
            if any(k[1] != TIER_CPU and da >= int(caps(k[0], k[1])) for k, da in top.items()):
                return False
            return bool(none(mv))
        except Exception:  # noqa: BLE001 -- unreadable: one by one, as before
            return False

    def _all_free(self, moves: Sequence[Tuple[int, int, int, int, int, int]]) -> bool:
        """nemochonk-422b-1225: True = every expert still lives where its move starts, every destination is a row nobody lives in (LENT cells hold theirs), inside its card's rows, and none is named
        twice -- :meth:`_still_valid` and the driver's flip check say yes to all of it. False = not certain (a destination another group empties, a stand-in driver): they are asked."""
        drv = self.drv
        cap, lent = getattr(drv, "_cap", None), getattr(drv, "_lent_tier_code", None)
        if not moves or cap is None or lent is None or getattr(drv, "_check_flip", None) is None:
            return False
        try:
            tb = drv.executor.tables
            T, SL, CR = np.asarray(tb.tier_of), np.asarray(tb.slot_of), np.asarray(tb.cpu_row)
            l, e, st, sa, dt, da = np.asarray(moves, np.int64).T
            here = T[l, e]
            if (here != st).any() or (np.where(here == TIER_CPU, CR[l, e], SL[l, e]) != sa).any() or len({(a, b, c) for a, b, c in zip(l.tolist(), dt.tolist(), da.tolist())}) != l.size:
                return False
            row = np.where((dt == TIER_CPU)[:, None], CR[l], SL[l])
            home = (T[l] == dt[:, None]) | (T[l] == int(lent()))
            return not bool((home & (row == da[:, None])).any()) and all(c < int(cap(a, b)) for a, b, c in zip(l.tolist(), dt.tolist(), da.tolist()) if b != TIER_CPU)
        except Exception:  # noqa: BLE001 -- unreadable: group by group
            return False

    def _still_valid(self, f: _Flight) -> bool:
        """At the switch: every source still the expert's live home, every destination row still free and inside its card's CURRENT capacity (a lent tail /
        a shrunk arena / a KV fill since the plan) -- the flip check of the driver on this group alone, plus the capacity."""
        cap = getattr(self.drv, "_cap", None)
        if cap is not None:
            for l, _e, _st, _sa, dt, da in f.moves:
                if int(dt) != TIER_CPU and int(da) >= int(cap(int(l), int(dt))):
                    self._stale_why = f"row {int(da)} of tier {int(dt)} is no memory of layer {int(l)} now"
                    return False
        chk = getattr(self.drv, "_check_flip", None)
        if chk is None:
            return True
        try:
            chk(f.moves)
        except Exception as exc:  # noqa: BLE001 -- the conflict is the answer
            self._stale_why = f"{type(exc).__name__}: {exc}"
            return False
        return True

    # -- 3. plan + launch -------------------------------------------------------------------------------------------------------
    def yield_host(self, why: str = "") -> int:
        """formhp-buffer-swap-1119: a KV / room change takes 5090 rows WITHOUT the executor's protection (``CascadeSwapDriver.yield_to_kv(protect=False)``,
        the kv_protect conflict path): every group with a 5090 row in flight goes -- AFTER its host copies finished (the row is about to become the prefill's
        room or a KV row; a copy still writing it would race the new owner). So does a group that only takes an expert away from the 5090, card to card (``p2p_down``): its copy still reads such
        a row, and would bring what the new owner wrote there. Switched groups are the cascade job's (its own yield handles them). What a partner card of such a group is still at is not waited for: its row, on
        that card, stays booked until it has answered (:meth:`_state`), like that of a group which was never launched whole; nothing of it is switched. -> groups dropped."""
        AC.settle(self)                  # qwen-1223 FORMHP-AHEAD-COPY: the partner's rows of these groups are written, and no boundary will see the groups again
        AC.leave_rows(self)              # v100-direkt-qwen-1228: .. and a copy that is read out of a row of the 5090 is through before the row goes
        keep: List[_Flight] = []
        drop = 0
        for f in self.flights:
            if not f.p2p_down and not any(int(tr) == TIER_HOST for tr, _l, _r in f.rows):
                keep.append(f)
                continue
            if f.batch is not None:
                XB.as_loads(f, _Load)
            for ld in f.loads:
                if ld.kind == "host" and ld.event is not None:
                    try:
                        ld.event.synchronize()
                    except Exception as _gone:  # noqa: BLE001 -- a failed wait: the copy is over either way (the event cannot fire later)
                        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

                        note_poison("formhp_bufswap_exec.yield_host", _gone)
            drop += 1
            open_ = [ld for ld in f.loads if (not ld.event.ended() if isinstance(ld.event, ST.Trip) else ld.kind != "host" and self.board.status(ld.seat, ld.seq)[0] == LN.PENDING)]
            if open_:
                f.moves, f.p2p_book, f.loads, f.rows = [], [], open_, [r_ for r_ in f.rows if int(r_[0]) != TIER_HOST]
                self._res_kept = None                       # (the same group with fewer rows: :meth:`reserved` knows them by the group)
                keep.append(f)
        self.flights = keep
        if drop:
            STATS["host_yielded"] = STATS.get("host_yielded", 0) + drop
            STATS["host_yield_why"] = str(why or "-").replace(" ", "_")[:80]
        return drop

    # -- formhp-pf2b-bufswap-1121: standing clear of a PF2b place swap ---------------------------------------------------------------
    #: ticks a hold may stand with no place swap attached to the driver before it is released as a DEFECT (an episode that ended without its release)
    PF2B_HOLD_MAX_TICKS = 4096

    def hold_for_pf2b(self, on: bool, why: str = "") -> None:
        """A PF2b episode is about to build its place swap (``formhp_pf2b_swapbuild.build``) / its episode ended. While the hold stands the executor launches
        NOTHING (no plan, no exchange, no CPU-first load) and its open groups leave (:meth:`_pf2b_hold_tick`).

        WHY: the place swap plans its moves from the routing tables -- a 3080's free slots become the stage's dense tail, free 5090 rows take the displaced
        experts. A load of THIS executor in flight writes into exactly such a row (free in the tables until its group switches; ``reserved()`` is the only
        place that knows) and its later switch would route an expert to a row the swap overwrote. The PF2b modules predate the executor (16.11. / 19.11.) and
        never asked it. Once the swap is attached the cascade's ``_advance`` returns before this executor's tick anyway (``pf2b_owns``); the hold covers the
        time BEFORE that and keeps the executor still until the episode's end."""
        if self.__dict__.get("_settled") is not None:
            self._settled.forget()                           # (at both ends: a prompt that goes through all cards comes and goes without a boundary in between)
        if on:
            cur = self.__dict__.get("pf2b_hold")
            if cur is None:
                self.pf2b_hold = str(why or "pf2b")
                self._pf2b_hold_n = 0
                STATS["pf2b_holds"] = STATS.get("pf2b_holds", 0) + 1
            elif cur == PEER_ROOM_HOLD and str(why or "pf2b") != PEER_ROOM_HOLD:
                self.pf2b_hold = str(why or "pf2b")      # an episode that asks for itself takes a peer room's hold over: it ends with the episode, not with the room
        elif self.__dict__.get("pf2b_hold") is not None:
            self.pf2b_hold = None
            self._xchg_sig = None   # the exchange scans afresh: the groups it had launched are gone, its last signature describes a state that no longer holds
            STATS["pf2b_hold_released"] = STATS.get("pf2b_hold_released", 0) + 1

    def idle_for_pf2b(self) -> bool:
        """No group in flight and no published switch open: every row the tables call free IS free for the place swap."""
        if self.__dict__.get("leaving") and self._old_rounds_over():
            self.leaving, self._left_now = [], False                    # (behind the last round of an answer nobody gives the executor a turn to do it)
        return not BS.booked(self) and not AC.under_way(self)

    def _pf2b_hold_tick(self) -> None:
        """One boundary under the hold: a published switch finishes through its own cascade job (its rows / experts reach the tables at its commit); a group
        whose loads have ALL ended is dropped (its copies sit in rows nobody routes to -- the same end as a stale group); a group with a load still writing stays
        until that write is over (a row a card is still copying into is not free). Nothing is launched."""
        STATS["pf2b_hold_ticks"] = STATS.get("pf2b_hold_ticks", 0) + 1
        if self.switched:
            if getattr(self.drv, "job", None) is not None:
                self.collect()
                return
            self.switched = []
        ready = self.collect()
        if ready:
            gone = {id(f) for f in ready}
            self.flights = [f for f in self.flights if id(f) not in gone]
            self._xchg_sig = None
            STATS["pf2b_dropped_groups"] = STATS.get("pf2b_dropped_groups", 0) + len(ready)
        n = self._pf2b_hold_n = int(self.__dict__.get("_pf2b_hold_n", 0)) + 1
        if n > self.PF2B_HOLD_MAX_TICKS and getattr(self.drv, "_pf2b_swap", None) is None:
            # this tick only runs while NO place swap owns the channel: a hold this old belongs to an episode that ended without releasing it
            logger.warning("FORMHP-BUFSWAP PF2B-HOLD DEFECT: the hold '%s' stood %d executor ticks with no place swap attached -- released (the heat exchange "
                           "goes on); an episode end did not release it", str(self.pf2b_hold), n)
            STATS["pf2b_hold_defect"] = STATS.get("pf2b_hold_defect", 0) + 1
            self.hold_for_pf2b(False)

    def plan(self, peers_only: bool = False) -> int:
        """``peers_only`` (a prefill chain is open): only groups that neither leave nor enter the 5090 -- its rows are the prefill's lend.

        formhp-buffer-swap-1119 (P2B76 a1f05e94dd, every LOOP-ITER-SLOW-STACK of the hang in plan -> plan_batch -> build_groups, 40-600 ms each;
        the rule of 18.11.: the distributor NEVER computes on the scheduler thread -- formhp-central-1118 j): the scheduler thread takes the snapshot (tables,
        busy experts, reserved rows) and launches a finished batch after checking every group against TODAY's tables; Soll and chains run on the plan thread
        (``FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD``, default ON), at most ``FLLIPER_FORMHP_CENTRAL_DUTY`` of the wall time. -> groups launched now."""
        done = self._plan_res
        if done is not None:
            self._plan_res = None
            return self._take(done, peers_only)
        if self._plan_busy:
            return 0
        now = time.monotonic()
        rest = self._plan_ms / 1000.0 * (1.0 / max(1e-3, self.plan_duty) - 1.0)
        if self.plan_thread and now - self._plan_done_t < rest:   # the duty bounds the plan THREAD's share of the wall time (the GIL it holds)
            STATS["plan_skip_duty"] = STATS.get("plan_skip_duty", 0) + 1
            return 0
        inp = self.drv._central_inputs()
        if inp is None:
            return 0
        inp = dict(inp)
        inp["soll_only"] = True
        busy = self.busy()
        res_t = self.reserved()
        if not self.plan_thread:
            return self._take(self._compute(inp, busy, res_t), peers_only)
        self._plan_busy = True

        def _run() -> None:
            try:
                r = self._compute(inp, busy, res_t)
            except Exception as exc:  # noqa: BLE001 -- a plan error drops this plan, named in the line
                r = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            self._plan_res = r
            self._plan_busy = False
            try:   # 7.2 step 9: the finished plan is taken NOW (an event), not at whatever boundary comes next
                from flliper.srt.layers.moe import formhp_cascade_wake as _cw

                _cw.notify("bufswap-plan")
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_run, name="formhp-bufswap-plan", daemon=True).start()
        return 0

    def _compute(self, inp: Dict[str, Any], busy: Dict[int, Set[int]], res_t: Dict[Tuple[int, int], Set[int]]) -> Dict[str, Any]:
        """The plan thread (or inline): the Soll of the snapshot and its chains. Touches no live table."""
        t0 = time.perf_counter()
        res = self.drv._central_compute(inp)
        if "soll" not in res:
            return {"batch": None, "ms": (time.perf_counter() - t0) * 1e3}
        tiers: List[int] = [int(t) for t in res["tiers"]]
        ic, ir, sc = res["ist_card"], res["ist_row"], res["soll"]
        cap = np.asarray(res["cap_soll"], np.int64)
        L = int(ic.shape[0])
        reserved: Dict[Tuple[int, int], Set[int]] = {}
        for i, tr in enumerate(tiers):
            for l in range(L):
                rows = set(res_t.get((tr, l), set())) | set((res.get("unusable") or {}).get((l, i), set()))
                if rows:
                    reserved[(i, l)] = rows
        no_free = [tiers.index(TIER_HOST)] if TIER_HOST in tiers else []   # the 5090's rows are the KV's: the CPU-first rule never takes them
        batch = BS.plan_batch(ic, ir, sc, cap, heat=res.get("heat"), busy=busy, reserved=reserved, cpu_fallback=self.cpu_fallback, no_free_cards=no_free)
        try:   # 7.2 diagnosis (the executor's OWN view -- the display's K - ist hides it): CPU experts now, the Soll's CPU experts, those sitting in a layer where a partner card has a free place
            C_ = int(ic.max()) + 1 if ic.size else 0
            C_ = max(C_, len(tiers))
            occ_ = np.stack([np.count_nonzero(ic == c, axis=1) for c in range(len(tiers))]) if len(tiers) else np.zeros((0, L), np.int64)
            free_ = np.maximum(cap - occ_, 0)
            for i_ in no_free:
                free_[i_] = 0
            cpu_l = np.count_nonzero(ic < 0, axis=1)
            stuck = (cpu_l > 0) & (free_.sum(axis=0) > 0)
            STATS["cpu_now"] = int(cpu_l.sum())
            STATS["soll_cpu"] = int(np.count_nonzero(sc < 0))
            STATS["cpu_stuck_layers"] = int(np.count_nonzero(stuck))
            STATS["cpu_stuck_experts"] = int(cpu_l[stuck].sum())
            STATS["cpu_stuck_free_rows"] = int(free_[:, stuck].sum()) if stuck.any() else 0
            STATS["ahead_rows"] = int(inp.get("ahead", 0) or 0)
            STATS["unusable_rows"] = int(sum(len(v) for v in (res.get("unusable") or {}).values()))
        except Exception:  # noqa: BLE001 -- an instrument never breaks the plan
            pass
        return {"batch": batch, "tiers": tiers, "ms": (time.perf_counter() - t0) * 1e3}

    def _fresh(self, g: BS.Group, tiers: List[int], busy: Optional[Dict[int, Set[int]]] = None, res_t: Optional[Dict[Tuple[int, int], Set[int]]] = None) -> bool:
        """A planned group still fits TODAY's tables: every source is the expert's live home (or the CPU), no destination row is a live home or reserved,
        no expert is busy in another flight. ``busy`` / ``res_t``: the books of the caller (``_take`` builds them ONCE per take and adds each launched group) --
        without them they are rebuilt here from every flight (the old, O(groups x flights) form)."""
        tb = self.drv.executor.tables
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        if busy is None:
            busy = self.busy()
        if res_t is None:
            res_t = self.reserved()
        cap = getattr(self.drv, "_cap", None)
        for m in g.moves:
            l, e = int(m.layer), int(m.expert)
            if e in busy.get(l, ()):
                return False
            # formhp-buffer-swap-1119 7.2 (P2B82 262274757e: SIGSEGV in land_records, the first 5090 load of the boot, from the idle tick -- the same signature as P2B78): the
            # destination row must still be MAPPED. A plan waits between its computation (plan thread / the rest of a take stopped by its budget) and its launch, the KV machine takes
            # the tail rows in between (a lend / growth step); the row is then free in the tables (nobody lives there) but a copy into it writes unmapped memory. The switch has checked
            # this bound all along (``_still_valid``); the LAUNCH of a load must not be less careful than the switch.
            if cap is not None and int(m.dst_row) >= int(cap(l, int(tiers[m.dst_card]))):
                STATS["plan_unmapped_dst"] = STATS.get("plan_unmapped_dst", 0) + 1
                return False
            if m.src_card < 0:
                if int(T[l, e]) != TIER_CPU:
                    return False
            elif int(T[l, e]) != tiers[m.src_card] or int(SL[l, e]) != int(m.src_row):
                return False
            dt = tiers[m.dst_card]
            if int(m.dst_row) in res_t.get((dt, l), ()):
                return False
            occ = np.nonzero((T[l] == dt) & (SL[l] == int(m.dst_row)))[0]
            if len(occ) and not any(int(o) == int(mm.expert) and mm.src_card >= 0 and tiers[mm.src_card] == dt and int(mm.src_row) == int(m.dst_row)
                                    for o in occ for mm in g.moves):
                return False
        return True

    def _take(self, done: Dict[str, Any], peers_only: bool) -> int:
        """The scheduler thread: launch the finished batch's groups that still fit today's tables.

        formhp-buffer-swap-1119 7.2 (D-Log P2B79: 91 of 319 LOOP-ITER-SLOW stacks in bufswap_exec, ``_take`` p50 322 ms / p90 2080 ms -- one scheduler iteration held 727 ms
        in ``_take -> _fresh -> reserved``: the freshness check rebuilt the books of ALL flights for EVERY group, O(groups x flights) with ~1240 flights): (1) the books are built
        once per take and each launched group is added; (2) a take stops after ``FLLIPER_FORMHP_BUFSWAP_TAKE_MS`` (default 12 ms, 0 = unbounded) -- the rest of the plan goes on at the
        next boundary, every group checked against that day's tables (``take_budget_stops``). At least one group per take is launched."""
        start = int(done.get("start", 0) or 0)
        if start == 0:
            self._plan_ms = float(done.get("ms", 0.0) or 0.0)
            self._plan_done_t = time.monotonic()
            STATS["plans"] += 1
            STATS["plan_ms_last"] = self._plan_ms
        if done.get("error"):
            STATS["plan_errors"] = STATS.get("plan_errors", 0) + 1
            STATS["plan_error_last"] = str(done["error"]).replace(" ", "_")[:120]
            return 0
        batch = done.get("batch")
        if batch is None:
            return 0
        tiers: List[int] = done["tiers"]
        STATS["blocked_layers"] = len(batch.blocked)
        if batch.blocked:   # the first reason by name (the line carries it)
            STATS["blocked_why"] = str(next(iter(batch.blocked.values())))[:160].replace(" ", "_")
        cr = np.asarray(self.drv.executor.tables.cpu_row)
        launched = 0
        check = self.plan_thread or start > 0          # a plan that waited (the plan thread, or the rest of a stopped take) is checked against today's tables
        busy = self.busy() if check else None
        res_t = OwnRows(self.reserved()) if check else None
        t_end = (time.perf_counter() + self.take_budget_s) if self.take_budget_s > 0.0 else None
        groups = batch.groups
        n = len(groups)
        i = start
        while i < n:
            g = groups[i]
            i += 1
            if any(m.dst_card < 0 for m in g.moves):
                STATS["cpu_dst_skipped"] += 1      # decode: the Soll has no CPU; a room's victims are the KV machine's -- not this executor's
                continue
            if peers_only and not self.host_loads_in_prefill and any(tiers[m.dst_card] == TIER_HOST or (m.src_card >= 0 and tiers[m.src_card] == TIER_HOST)
                                                                     for m in g.moves):
                STATS["prefill_host_skipped"] = STATS.get("prefill_host_skipped", 0) + 1
                if start == 0 and i == 1:
                    self._held_host = []           # a new plan: its 5090 groups replace the last plan's
                if len(self._held_host) < self._held_max:
                    self._held_host.append((g, tiers))
                continue
            if getattr(g, "fallback", False):
                STATS["cpu_fallback_groups"] = STATS.get("cpu_fallback_groups", 0) + 1
            if check and not self._fresh(g, tiers, busy, res_t):
                STATS["plan_stale_groups"] = STATS.get("plan_stale_groups", 0) + 1
                continue
            f = self._launch(g, tiers, cr)
            if f is None:
                break                              # a lane is full / a lease missed: the rest waits for the next plan
            self.flights.append(f)
            launched += 1
            if check:                              # the books follow the launch (the next group of this take sees its experts / rows as taken)
                for m_ in f.moves:
                    busy.setdefault(int(m_[0]), set()).add(int(m_[1]))
                for tr_, l_, r_ in f.rows:
                    res_t.setdefault((int(tr_), int(l_)), set()).add(int(r_))
            if t_end is not None and i < n and time.perf_counter() > t_end:
                STATS["take_budget_stops"] = STATS.get("take_budget_stops", 0) + 1
                self._plan_res = dict(done, start=i)   # the rest of this plan goes on at the next boundary
                break
        STATS["groups"] += launched
        return launched

    #: nemochonk-1219 (e19): a record whose background read was reported pending longer than this is asked again (a read whose end never came)
    RING_PENDING_MAX_S = 2.0

    def _ring_wait_on(self, by_ring: Mapping[int, Sequence[Tuple[int, int]]]) -> None:
        """nemochonk-1219 (e19) EVENT INSTEAD OF A QUESTION: the records of a group that went back with "ring" (``ready_or_prefetch`` started
        their reads) are PENDING until their reads end (:meth:`FormStore.notify_when_read` -> :meth:`_ring_read_done` on the reader's thread);
        the exchange passes every candidate with a pending record (:meth:`_pending`) instead of launching it and asking the ring again at
        each boundary. Device 20.12.2026: ring_waits=24943 of 55695 launch calls, xchg_ready_ms_sum=22845 of 45023 launch ms."""
        lk = self.__dict__.setdefault("_pend_lock", threading.Lock())
        pend = self.__dict__.setdefault("_ring_pending", {})
        now = time.monotonic()
        for rid_, ks_ in by_ring.items():
            fn = getattr(self.rings.get(rid_), "notify_when_read", None)
            if fn is None:
                continue
            ks = [(int(l), int(e)) for l, e in ks_]
            with lk:
                for k in ks:
                    c, _t = pend.get(k, (0, now))
                    pend[k] = (c + 1, now)
            try:
                got = set(fn(ks, self._ring_read_done))
            except Exception:  # noqa: BLE001 -- no event: the question at the next boundary, as before
                got = set()
            for k in ks:
                if k not in got:
                    self._ring_read_done(k)       # no read in flight for it (ended meanwhile / none started): not pending

    def _ring_read_done(self, key: Tuple[int, int]) -> None:
        lk = self.__dict__.setdefault("_pend_lock", threading.Lock())
        with lk:
            pend = self.__dict__.setdefault("_ring_pending", {})
            c, t = pend.get(key, (0, 0.0))
            if c <= 1:
                pend.pop(key, None)
            else:
                pend[key] = (c - 1, t)
            self._ring_done_n = int(self.__dict__.get("_ring_done_n", 0)) + 1

    def _pending(self, keys: Sequence[Tuple[int, int]]) -> bool:
        """(e19) one of ``keys`` (layer, expert) waits for its ring read -- reported within RING_PENDING_MAX_S."""
        pend = self.__dict__.get("_ring_pending")
        if not pend:
            return False
        now = time.monotonic()
        for k in keys:
            v = pend.get((int(k[0]), int(k[1])))
            if v is not None and now - float(v[1]) < self.RING_PENDING_MAX_S:
                return True
        return False

    def dst_refused(self, tier: int, v100: Optional[Sequence[int]] = None) -> Optional[str]:
        """nemochonk-1220 (v12): why ``tier`` cannot be a DESTINATION of this executor, else None. A V100 tier whose records
        have no ring: the form store builds ``1cat-nvfp4`` records only (formhp_formstore_build refuses the grouped formats), so with the grouped MXFP4 / FP8
        form of nemochonk no ``RING_ONECAT`` opens and every load onto the V100 ends in a LookupError at the lease -- per group and boundary, silently
        (candidate ce6d617135 with the V100 headroom of v9: ``xchg_scans=11165 xchg_launch_ms_sum=21704.7``, ``loads_host=0 loads_peer=0``, ``SLOW-SCAN
        ms=460.9 ... launched 0``). The exchange leaves such a tier out and keeps its cells fixed (:meth:`_xchg_inputs`), ``_launch`` refuses it by name.
        ``v100`` = the V100 tiers (default: this executor's, the driver's lend chain)."""
        t = int(tier)
        if t == TIER_HOST:
            return None
        if v100 is not None:
            vs = set(int(x) for x in v100)
        else:
            if self.v100 is None:
                try:
                    self.v100 = set(int(x) for x in type(self.drv).lend_chain(self.drv).v100)
                except Exception:  # noqa: BLE001 -- a stand-in driver without a lend chain: no V100 tier known
                    return None
            vs = set(self.v100)
        if t in vs and self.rings.get(LN.RING_ONECAT) is None and not self.v100_ckpt and self.v100_ring != LN.RING_MARLIN:
            return (f"V100 tier {t} has no record ring in this boot (ring {LN.RING_ONECAT}: the form store builds 1cat-nvfp4 records only, the grouped "
                    "MXFP4 / FP8 form has none) and does not land from its checkpoint -- a load onto it would end at the lease; not a destination of the "
                    "exchange, its cells stay fixed")
        return None

    def ring_for(self, tier: int) -> int:
        """The ring a load onto ``tier`` reads: the Marlin ring (the 5090 / a 3080), the 1Cat ring (a V100 of the 1Cat form), else ``LN.RING_CKPT`` -- a V100 that
        lands from its own checkpoint (v13)."""
        t = int(tier)
        if t != TIER_HOST and self.v100 is not None and t in self.v100:
            if self.v100_ring == LN.RING_MARLIN:
                return LN.RING_MARLIN            # formhp-exl3-1121: a one-form format -- the host's record IS this card's row
            return LN.RING_ONECAT if (self.rings.get(LN.RING_ONECAT) is not None or not self.v100_ckpt) else LN.RING_CKPT
        return LN.RING_MARLIN

    def _note_dst_refused(self, refused: Mapping[int, str], key: str = "xchg_dst_refused") -> None:
        """One line per refused tier (the first time); ``key`` counted once per call (a snapshot / a launch)."""
        STATS[key] = int(STATS.get(key, 0)) + 1
        said = self.__dict__.setdefault("_dst_refused_said", set())
        for t, why in refused.items():
            if int(t) not in said:
                said.add(int(t))
                logger.warning("FORMHP-BUFSWAP DST-REFUSED %s (counted xchg_dst_refused / launch_dst_refused in the FORMHP-BUFSWAP line)", why)

    # -- formhp-422b-1222: RAM <-> card (the step r2b of the 95B's plan) ----------------------------------------------------------------------
    def _ram_refill(self) -> Any:
        r = self.__dict__.get("_ram_rf")
        if r is None:
            from flliper.srt.layers.moe.formhp_ram_refill import RamRefill

            r = self.__dict__["_ram_rf"] = RamRefill(self.drv)
        return r

    def _ram_on(self) -> bool:
        """This boot's exchange has the step between RAM and a card (the 422B, more than half of its experts in RAM). Its boundaries go by two rules of their own: the free homes of CPU
        experts are looked for with the round's one scan, not at every tick between two rounds (nacht15, py-spy: half the tick's time, 10-15 ms gaps), and an idle server goes on scanning
        (:meth:`_tick_scan_ok`). Every other boot keeps both as they were."""
        rf = self.__dict__.get("_ram_rf")
        return rf is not None and bool(rf.on)

    def _ram_in(self) -> Any:
        c = self.__dict__.get("_ram_in_way")
        if c is None:
            from flliper.srt.layers.moe.formhp_ram_refill import CardIn

            c = self.__dict__["_ram_in_way"] = CardIn(self.drv)
        return c

    def _ram_demote_ready(self, landed: Any = ()) -> int:
        """nemochonk-422b-1223: a finished copy card -> RAM flips at THIS boundary. Until now the boundary's scan (behind the launch) adopted it, the flight
        switched one round later -- one of the ~6 rounds a place took. The rules are the scan's; ``movable`` is the last scan's, less what flies now."""
        rf, mv = self.__dict__.get("_ram_rf"), self.__dict__.get("_ram_movable")
        if rf is None or not rf.on or mv is None or not (rf.run or rf.done):
            return 0
        tb = self.drv.executor.tables
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        rf.adopt(T)
        if not rf.done:
            return 0
        busy, res, n = self.busy(), OwnRows(self.reserved()), 0
        cells = {(int(m[0]), int(t_)) for f in self.flights for m in f.moves for t_ in (m[2], m[4])}      # (``landed``: cells whose only flight is an expert out of RAM whose bytes are there: late_switch)
        own = self.__dict__.get("_ram_own")
        # nemochonk-422b-1224: one book for the loop, as the two scans have it -- the spare rule asks ``reserved()`` for every (layer, card), and each answer built the whole book
        # anew (nacht35, a new topic, py-spy: 12 % of the exchange's time here alone; the exchange took 73 % of the scheduler thread's busy time)
        self._res_memo = res
        try:
            due = [((l, tr), e) for (l, tr), e in list(rf.done.items()) if tr < HO.UP
                   and ((l, tr) not in cells or (l, tr) in landed) and int(T[l, e]) == tr and bool(mv[l, e] or (own is not None and own[l, e])) and e not in busy.get(l, ()) and not self._pending([(l, e)])]
            sp, rows = self._spare_first_map([k for k, _e in due], T, SL), RF.FreeRows(self.drv)
            for (l, tr), e in due:
                if self._spare_rows_from(sp, l, tr, T, SL, res):
                    continue
                row = self._demote_target(l, e, tr, rows)
                if row is None or int(row) in res.get((TIER_CPU, l), ()):
                    continue
                fl = self._launch_demote(l, e, tr, int(SL[l, e]), row)
                self.flights.append(fl)
                for t_, l_, r_ in fl.rows:
                    res.setdefault((int(t_), int(l_)), set()).add(int(r_))
                res.setdefault((TIER_CPU, l), set()).add(int(row))
                rf.used(l, tr)
                self._ram_moved_t = time.monotonic()
                STATS["ram_demotes"] = STATS.get("ram_demotes", 0) + 1
                STATS["ram_demotes_at_once"] = STATS.get("ram_demotes_at_once", 0) + 1
                n += 1
        finally:
            self._res_memo = None
        return n

    def _ram_looks(self, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """The recent look counts of every expert (formhp_promo, Basalt's ``looks_``: +1 a routed row, cap 15, halved every 256 rows) as [L, E], or None
        (``FLLIPER_FORMHP_RAM_LOOKS=0`` / no counters: the long heat decides)."""
        if str(os.environ.get("FLLIPER_FORMHP_RAM_LOOKS", "1")).strip().lower() in ("0", "false", "off", "no"):
            return None
        try:
            from flliper.srt.layers.moe import formhp_promo as PM_

            c = PM_.counters_of(self.drv.executor)
            if c is not None:
                PM_._take_prompt(self.drv.executor, c)      # nemochonk-422b-1223: the first scan behind the last prompt chunk already ranks by the prompt
            lk = None if c is None else np.asarray(c.looks, np.float64)
            if lk is None or lk.shape[0] < shape[0] or lk.shape[1] < shape[1] or not bool(lk.any()):
                return None
            return lk[: shape[0], : shape[1]]
        except Exception:  # noqa: BLE001 -- unreadable counters: the heat, as before
            return None

    def _ram_cards(self, order: Sequence[int], tiers: Sequence[int]) -> Tuple[List[int], List[int]]:
        """-> (``tiers`` with the V100s behind them, the cards that exchange with the RAM as indices into it, in the order they choose): the scan's own cards, fastest first, then the V100 members
        whose arenas have their buffer row (nemochonk-422b-1225: ``CascadeSwapDriver.xchg_v100_tiers``). A V100 takes part when it loads the host's own records (a one-form format)."""
        tiers, one_form = [int(t) for t in tiers], self.v100_ring == LN.RING_MARLIN
        us = [int(u) for u in order if tiers[u] != TIER_CPU and (one_form or tiers[u] not in (self.v100 or ()))]
        fn = getattr(self.drv, "xchg_v100_tiers", None)
        for t in (fn() if fn is not None and one_form and RR.xchg_v100_on() else ()):
            if int(t) not in tiers:
                us.append(len(tiers))
                tiers.append(int(t))
        return tiers, us

    def _ram_only(self, tiers: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Of the V100s that ``tiers`` (the cards of the chain) does not name: (those that exchange with the host's RAM, and with it alone; those that could and are kept out by their switch).
        Their experts are nobody else's: the exchange between cards would take one for an expert in RAM."""
        have = {int(t) for t in tiers}
        ram = [t for t in self._ram_cards((), tiers)[0] if t not in have]
        fn = getattr(self.drv, "xchg_v100_tiers", None)
        return ram, [int(t) for t in (fn() if fn is not None else ()) if int(t) not in have and int(t) not in ram]

    def _ram_free(self, T: np.ndarray, SL: np.ndarray, res: Mapping[Tuple[int, int], Set[int]], codes: Sequence[int]) -> np.ndarray:
        """[L, cards] the unoccupied rows no flight targets: the cards' rows less their experts less the reserved ones, one numpy pass a card. The driver's spare rule knows more (a quarantined /
        locked row): it is asked for every cell in every XCHG_EXACT_EVERY-th scan and before every launch."""
        L = int(T.shape[0])
        now = self._rows_now(T, SL, codes)
        if now is not None:                                  # (ds41-1229: the rule itself, in every scan)
            return now[0][PM.RowsNow.FREE][:, now[1]].astype(np.int64)
        cap = self._caps_now(self.drv, L, codes) if int(self.__dict__.get("_xchg_scan_no", 0)) % XCHG_EXACT_EVERY else None
        if cap is None:
            sp = self._spare_first_map([(l, t) for l in range(L) for t in codes], T, SL)
            return np.array([[sp[(l, t)][1] if (l, t) in sp else len(self._spare_rows(l, t, T, SL, res, keep_buffer=False)) for t in codes] for l in range(L)], np.int64).reshape(L, len(codes))
        free = cap - np.stack([np.count_nonzero(T == t, axis=1) for t in codes], axis=1)
        at = {int(t): i for i, t in enumerate(codes)}
        for (t_, l_), rows_ in res.items():
            if int(t_) in at and 0 <= int(l_) < L:
                free[int(l_), at[int(t_)]] -= len(rows_)
        return free

    def _ram_exchange(self, T: np.ndarray, SL: np.ndarray, H: Optional[np.ndarray], movable: np.ndarray, res: Dict[Tuple[int, int], Set[int]],
                      order: Sequence[int], tiers: List[int], cr: Any, launch: Any, xl: Any, hyst: float, mg: float, z: float) -> int:
        """A CPU expert hotter than a full card's coldest one takes the card's buffer row (one load); the CPU row it leaves takes the bytes of that card's
        coldest expert, copied off the card in the background; then the coldest flips onto that row (r2a's zero-copy demote) and the card has its buffer row
        again. No limit of its own: every card of every layer may start one step a scan, the ring's free slots and the lane board
        bound the loads; a refused launch ends the scan and the next one begins at that layer. The 95B holds every expert on a card and exchanges between cards only ("the CPU is never a load target"); the 422B has more than half of its
        experts in RAM (boot13: xchg_cpu_hot_full=9860 in a minute).

        nemochonk-422b-1225: who changes places is decided for every layer and card at once (``formhp_ram_rule``: the rank, the verdict in one native call); only the cells that act are visited.
        Before: 108 cells a scan, each with its own numpy passes and the driver's list of free rows (3.3 ms a scan on the device, 1.15 ms more for every expert that changed places). -> launches."""
        rf = self._ram_refill()
        if not rf.on:
            return 0
        rf.adopt(T)
        self._ram_movable = movable                          # (the scan's own array: what it launches below leaves it)
        ex_ = self.drv.executor
        heat = H if H is not None and H.shape[1] else np.asarray(getattr(ex_, "heat", None), np.float64)
        if heat.ndim != 2 or not bool((T == TIER_CPU).any()):
            return 0
        n_own = len(tiers)                                   # the cards behind these are the V100s this step alone serves
        tiers, us = self._ram_cards(order, tiers)
        if not us:
            return 0
        codes = [tiers[u] for u in us]
        at = {t: i for i, t in enumerate(codes)}
        L, n, waits = int(T.shape[0]), 0, 0
        # what was used lately decides, the long heat only where nothing is counted yet. By the long heat a new topic moved 878 experts in 150 s and decoded at 11-16 tok/s -- the
        # experts of the old topic stayed "hot"
        looks = self._ram_looks(heat.shape)
        rk = RR.rank(ex_, looks, heat, RAM_MARGIN_LOOKS) if RR.recent_on() else None
        if rk is None:
            rk = RR.Rank(heat, heat, lambda h, c: h > c + np.maximum(np.maximum(hyst * c, mg), z * np.sqrt(2.0 * np.maximum(c, 0.0))), "heat")
        # one step at a time per CARD of a layer, not per layer: the cards of a layer have rows of their own, two moves never share an expert (``movable``)
        # nor a CPU row (``held``: both ends of every flight, switched or not -- a vacated row may still be read by the round before the switch)
        busy = np.zeros((L, len(codes)), bool)
        held: Dict[int, Set[int]] = {}
        for (t_, l_), rows_ in res.items():                 # the RAM rows of experts in lent rows (formhp_lend_rows): their way back
            if int(t_) == TIER_CPU:
                held.setdefault(int(l_), set()).update(rows_)
        for f in BS.booked(self):
            for m in f.moves:
                for t_, r_ in ((int(m[2]), int(m[3])), (int(m[4]), int(m[5]))):
                    if t_ == TIER_CPU:
                        held.setdefault(int(m[0]), set()).add(r_)
                    elif t_ in at:
                        busy[int(m[0]), at[t_]] = True
        for l_, t_ in rf.run:                               # its copy into RAM is under way (one that goes on to another card, formhp_heat_order.UP, keeps no place busy)
            if int(t_) in at:
                busy[int(l_), at[int(t_)]] = True
        lent = LH.free_rows(T, SL, res, self) if TIER_HOST in at and not callable(rk.margin) else None
        if lent is not None:
            # the 5090's own buffer row takes the hottest, for a prompt leaves it where it is; its lent rows the next ones, and only then the slower cards
            u5 = at[TIER_HOST]
            first_ = RR.verdict(rk.score, rk.test, T, movable, [TIER_HOST], ((lent[1] == BS.BUFFER_ROWS) & ~busy[:, u5])[:, None], rk.margin, TIER_CPU)[0][:, 0]
            l_ = np.flatnonzero(first_ >= 0)
            movable[l_, first_[l_]] = False
            n += LH.step(self, rk.score, float(rk.margin), T, SL, cr, movable, self.__dict__.get("_lent_here"), host=int(tiers.index(TIER_HOST)), tiers=tiers, res=res, launch=launch,
                         most=self.RAM_A_ROUND, STATS=STATS)
            movable[l_, first_[l_]] = True
        free = self._ram_free(T, SL, res, codes)
        if lent is not None:
            free[:, at[TIER_HOST]] = lent[1]                # (what is free of the lent rows is no buffer row)
        hot, cold = RR.verdict(rk.score, rk.test, T, movable, codes, (free == BS.BUFFER_ROWS) & ~busy, rk.margin, TIER_CPU)
        more = (free > BS.BUFFER_ROWS) & ~busy & np.array([u >= n_own for u in us]) & (getattr(self.drv, "cpu_first_from", None) is None)      # (a card that comes back takes those first whose RAM rows go again)
        for l_, i_ in zip(*(x.tolist() for x in np.nonzero(more))):
            # a card outside the chain with a free place besides its buffer row: a row that a switch left while the load beside it came to nothing. Nobody else fills it, and only cells with exactly one free row were looked at:
            # it stayed empty until the next start. Nobody has to leave for the hottest one in RAM, so nobody is compared with him
            es = np.setdiff1d(np.flatnonzero(movable[l_] & (T[l_] == TIER_CPU)), hot[l_])
            if es.size:
                hot[l_, i_] = es[np.argmax(rk.score[l_][es])]
        full = (free <= 0) & ~busy & (cold >= 0)
        STATS["ram_rule"] = rk.name
        layers = np.flatnonzero((full | (hot >= 0)).any(axis=1)).tolist()
        open_ = (free == BS.BUFFER_ROWS) & ~busy
        sp = self._spare_first_map([(int(l), codes[int(i)]) for l, i in zip(*np.nonzero(hot >= 0))], T, SL)
        first = int(self.__dict__.get("_ram_l0", 0)) % max(1, L)
        from flliper.srt import formhp_graph_window as _gw

        late, ups = _gw.tick_beside(), 0
        rows = RF.FreeRows(self.drv)
        for l in [x for x in layers if x >= first] + [x for x in layers if x < first]:
            cut = self._round_over(n, self.LEAST_RAM)
            if cut or late and ups >= self.RAM_A_ROUND:      # (the next scan begins here)
                STATS["ram_round_stops"] = STATS.get("ram_round_stops", 0) + 1
                self._ram_l0 = l
                self._ram_cuts = int(self.__dict__.get("_ram_cuts", 0)) + 1
                if cut and self._ram_cuts % self.CUT_TURN == 0:
                    break
                return n
            for i, u in enumerate(us):
                tr, h = codes[i], int(hot[l, i])
                if h < 0 and not full[l, i]:
                    continue
                own = u >= n_own
                spare = self._spare_rows_from(sp, l, tr, T, SL, res) if h >= 0 else []
                if lent is not None and tr == TIER_HOST:
                    spare = [r for r in spare if int(r) < int(lent[0][l])]
                if not spare:                               # full, by the count or by the spare rule: room is made for the next one
                    e = rf.ready(l, tr)
                    if e is not None and bool(movable[l, e]) and int(T[l, e]) == tr:
                        wait = self._pending([(l, e)])
                        row = None if wait else self._demote_target(l, e, tr, rows)
                        if row is None and not wait and rows.demote:
                            rf.forget(l, tr)
                        if row is not None:
                            self.flights.append(self._launch_demote(l, e, tr, int(SL[l, e]), row))
                            rf.used(l, tr)
                            STATS["ram_demotes"] = STATS.get("ram_demotes", 0) + 1
                            held.setdefault(l, set()).add(int(row))
                            movable[l, e] = False
                            if not own:
                                xl.add(l)
                            n += 1
                    elif int(cold[l, i]) >= 0:                 # (-1: the count said that there is a row, and it is a barred one)
                        rf.request(l, int(cold[l, i]), tr, T, taken=held.get(l, ()), rows=rows)
                    continue
                if len(spare) > BS.BUFFER_ROWS and not own or self._pending([(l, h)]):
                    continue
                f = launch(BS.Group(layer=l, moves=[BS.Move(l, h, -1, BS.NO_ROW, u, int(spare[0]))], heat=float(rk.score[l, h])), tiers, cr)
                if f is None:
                    if self._launch_miss in ("ring", "vacated"):
                        # nemochonk-422b-1222 (nacht3: ram_promotes=763 in xchg_scans=671, ring_waits=1934): the record's read has only been STARTED --
                        # the other layers start theirs in the same scan. One miss used to end the scan: one expert a scan, whatever the topic asked for
                        waits += 1
                        if waits < max(4, int(getattr(self.rings.get(LN.RING_MARLIN), "n_slots", 128) or 128) // 3):
                            continue                                           # (more reads than the ring holds would push each other out unused)
                    self._ram_l0 = l
                    return n
                f.xchg, f.own = True, own
                self.flights.append(f)
                STATS["ram_promotes"] = STATS.get("ram_promotes", 0) + 1
                if own:
                    STATS["ram_promotes_v100"] = STATS.get("ram_promotes_v100", 0) + 1
                self._ram_moved_t = time.monotonic()
                for tr_, l_, r_ in f.rows:
                    res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
                held.setdefault(l, set()).add(int(cr[l, h]))
                movable[l, h] = False
                ups += 1
                if late and int(cold[l, i]) >= 0 and len(spare) == BS.BUFFER_ROWS and bool(movable[l, int(cold[l, i])]):
                    # the expert that will have to go starts its way into RAM now, into another free row there: both switch late in this round (late_switch) and the card has its buffer
                    # row again. One behind the other the step took three rounds
                    if rf.request(l, int(cold[l, i]), tr, T, taken=held.get(l, ()), rows=rows):
                        STATS["ram_outs_beside"] = STATS.get("ram_outs_beside", 0) + 1
                if not own:
                    xl.add(l)
                n += 1
        if callable(rk.margin) or not n_own < len(tiers):
            return n
        return n + HO.step(self, rf, rk.score, float(rk.margin), T, SL, movable, codes=codes, us=us, n_own=n_own, tiers=tiers, open_=open_, wanted=hot >= 0, held=held, res=res, launch=launch,
                           cr=cr, xl=xl, STATS=STATS, quiet=2 * ups < self.RAM_A_ROUND)

    def _demote_target(self, layer: int, expert: int, src_tier: int, rows: Optional["RF.FreeRows"] = None) -> Optional[int]:
        """nemochonk-1220 (r2a): the CPU row a zero-copy demote of ``expert`` (layer ``layer``, on card tier ``src_tier``) flips onto -- its OWN standby row
        that holds its bytes (``CascadeSwapDriver._cpu_row_for``: the shared ``holder`` names the expert there and ``_row_backed`` says the row was written),
        else None (r2a moves no byte; a fill from the CPU store is r2b). Never raises: unknown = no demote."""
        if rows is not None and rows.demote is None:
            rows.demote = demote_on()
        if not (demote_on() if rows is None else rows.demote):
            return None
        try:
            drv = self.drv
            hold = (getattr(drv, "holder", None) or {}).get(int(layer), {})
            if rows is not None:                     # (his standby is one of the few rows of the layer nobody lives in, or he has none)
                r = next((r for r in rows[int(layer)] if int(hold.get(r, -1)) == int(expert)), None)
                if r is None or drv._row_backed(int(layer), r):
                    return r
            if int(expert) not in hold.values():
                return None
            fn = getattr(drv, "_cpu_row_for", None)
            if fn is None:
                return None
            r, zero_copy = fn(int(layer), int(expert), set())
            if r is None or not zero_copy or int(hold.get(int(r), -1)) != int(expert):
                return None
            return int(r)
        except Exception:  # noqa: BLE001 -- no demote: the full card counts as before (xchg_no_buffer)
            return None

    def _launch_demote(self, layer: int, expert: int, src_tier: int, src_row: int, cpu_row: int) -> _Flight:
        """nemochonk-1220 (r2a): the flight of a zero-copy demote -- no load (the bytes are on the CPU row), ready at once; its switch is the cascade's
        ``bufswap_flip`` with the CPU cell (layer, expert, CPU, no slot, row) and the expert in ``job.zero_copy``. The card row is free after the flip."""
        f = _Flight(gid=self.next_gid, moves=[(int(layer), int(expert), int(src_tier), int(src_row), int(TIER_CPU), int(cpu_row))],
                    t0=time.monotonic())
        f.xchg = True
        f.demote = True
        f.own = int(src_tier) in (getattr(self.drv, "v100_buffer_rows", None) or ())
        self.next_gid += 1
        return f

    def _leave(self, moves: List[Tuple[int, int, int, int, int, int]]) -> _Flight:
        """The group of experts that go back onto rows that hold their bytes (formhp_lent_heat): nothing is copied, it is ready at once."""
        f = _Flight(gid=self.next_gid, moves=list(moves), t0=time.monotonic())
        f.xchg = f.demote = f.own = True
        self.next_gid += 1
        return f

    # -- nemochonk-1221 (k46e): card <-> card ----------------------------------------------------------------------------------------------
    #: failed / untaken batches after which the exchange lands from the ring again (named; a defect to fix, not a setting)
    P2P_FAIL_MAX = 3
    #: nemochonk-1223: with the direct way alone (:func:`direct_only_on`) a way that failed is tried again after this many seconds
    P2P_RETRY_S = 60.0

    def _xchg_measure_hold(self) -> bool:
        """nemochonk-1222 (the evidence -- ONE long answer with the exchange running against held, in the same boot): the MEASURING
        switch ``FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD`` (default 0 = the exchange runs), read at every scan, so the
        runtime switch file sets it (formhp_pf2b_switches.NAMES). Held: this scan launches no exchange between the cards. Everything else goes on -- the
        groups in flight land and switch, an expert on the CPU tier takes its free home (:meth:`cpu_first_now`), the KV machine's fills run, the heat
        counts -- so the held arm decodes on a complete placement that stands still. Each edge is named once."""
        on = str(os.environ.get("FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD", "0") or "0").strip().lower() in ("1", "true", "on", "yes")
        if on != bool(self.__dict__.get("_measure_held", False)):
            self._measure_held = on
            self._xchg_sig = None               # the first scan behind a hold reads everything afresh
            logger.info("FORMHP-BUFSWAP XCHG-HOLD %s (a measuring switch: FLLIPER_FORMHP_BUFSWAP_XCHG_HOLD; in_flight=%d, held scans so far %d)",
                        "ON: no exchange between the cards is launched" if on else "OFF: the exchange runs", len(self.flights), int(STATS.get("xchg_measure_held", 0)))
        if on:
            STATS["xchg_measure_held"] = STATS.get("xchg_measure_held", 0) + 1
        return on

    def _p2p_ctx(self) -> Optional[Tuple[Any, Any]]:
        """(the direct BAR1 lanes, the 5090's block table) when the exchange copies card <-> card; None = the ring path (named once why)."""
        if self.__dict__.get("_p2p_off") and self.__dict__.get("_direct_missed") and time.monotonic() - float(self.__dict__.get("_p2p_off_t", 0.0)) >= self.P2P_RETRY_S:
            self._p2p_off, self._p2p_fail_n = False, self.P2P_FAIL_MAX - 1      # one more batch decides
            logger.warning("FORMHP-BUFSWAP DIRECT-ONLY: one more try of the direct way after %.0f s", self.P2P_RETRY_S)
        if not p2p_on() or self.__dict__.get("_p2p_off"):
            return None
        lanes = getattr(getattr(self.drv, "mailbox", None), "bar", None)
        blocks = getattr(getattr(getattr(self.drv, "store", None), "host", None), "blocks", None)
        if lanes is None or not callable(getattr(lanes, "cross_async", None)) or not callable(getattr(lanes, "has_seat", None)) or not blocks:
            if not self.__dict__.get("_p2p_said"):
                self._p2p_said = True
                why = ("no direct BAR1 lanes on the mailbox (FORMHP-SWAP p2p=off?)" if lanes is None else
                       "the lanes have no cross_async" if not callable(getattr(lanes, "cross_async", None)) else "no 5090 block table")
                logger.warning("FORMHP-BUFSWAP P2P off: %s -- the exchange's 5090 <-> 3080 moves land from the host ring", why)
            return None
        return lanes, blocks

    def _p2p_route(self, st: int, dt: int, seat_of: Mapping[int, int], lanes: Any) -> Optional[Tuple[int, bool]]:
        """(seat, down) when a move goes card <-> card: the 5090 and a 3080 that is a seat of the direct lanes (no V100, no CPU); else None."""
        v = self.v100 or set()
        st, dt = int(st), int(dt)
        paths = getattr(lanes, "paths", None)
        if paths is not None and (dt if st == TIER_HOST else st) in v and TIER_HOST in (st, dt) and TIER_CPU not in (st, dt):
            # nemochonk-422b-1223: a V100 -- the 5090 writes its slots (the V100's own link is the limit either way) and reads them where that link is not
            # far below the 5090's (out of the x2 card the record comes from RAM)
            s = seat_of.get(dt if st == TIER_HOST else st)
            if s is None or int(s) not in paths.layouts:
                return None
            if st == TIER_HOST:
                return (int(s), True) if paths.takes(ON_5090, int(s)) else None
            return (int(s), False) if paths.ok(-1, int(s)) else None
        if st == TIER_HOST and dt not in (TIER_HOST, TIER_CPU) and dt not in v:
            s = seat_of.get(dt)
            if s is not None and lanes.has_seat(int(s)):
                return int(s), True
        elif dt == TIER_HOST and st not in (TIER_HOST, TIER_CPU) and st not in v:
            s = seat_of.get(st)
            if s is not None and lanes.has_seat(int(s)):
                return int(s), False
        return None

    def _pull_route(self, st: int, dt: int, seat_of: Mapping[int, int], lanes: Any) -> Optional[int]:
        """nemochonk-422b-1223: the source SEAT when a partner card reads the expert straight out of another partner card's row; else None."""
        paths = getattr(lanes, "paths", None)
        if paths is None or TIER_HOST in (int(st), int(dt)) or TIER_CPU in (int(st), int(dt)):
            return None
        self._ways_again()
        a, b = seat_of.get(int(dt)), seat_of.get(int(st))
        return int(b) if a is not None and b is not None and paths.ok(int(a), int(b)) else None

    def _push_route(self, st: int, dt: int, seat_of: Mapping[int, int], lanes: Any) -> Optional[int]:
        """The SEAT that has the expert when it writes it into the other partner card's row itself (nobody can read that card: formhp_card_push); else None. With ``FLLIPER_FORMHP_HEAT_DIRECT`` = 0 no card
        writes another one's row, whoever asks: the switch has to stop it in a running server."""
        takes = getattr(getattr(lanes, "paths", None), "takes", None)
        if takes is None or not HO.direct_on() or TIER_HOST in (int(st), int(dt)) or TIER_CPU in (int(st), int(dt)):
            return None
        self._ways_again()
        a, b = seat_of.get(int(st)), seat_of.get(int(dt))
        return int(a) if a is not None and b is not None and takes(int(a), int(b)) else None

    def _station_route(self, st: int, dt: int, seat_of: Mapping[int, int], lanes: Any) -> Optional[Tuple[int, int]]:
        """(the card that gets the expert, the one that has him; seats, -1 = the 5090) when he goes by way of a V100's landing area (formhp_card_station); else None."""
        s = getattr(getattr(lanes, "paths", None), "station", None)
        if s is None or not HO.direct_on() or TIER_CPU in (int(st), int(dt)):      # (``FLLIPER_FORMHP_HEAT_DIRECT`` = 0 stops this way as well, whoever asks)
            return None
        self._ways_again()
        a, b = (ON_5090 if int(t) == TIER_HOST else seat_of.get(int(t)) for t in (dt, st))
        if a is None or b is None or ON_5090 in (a, b) and getattr(self.board, "own_seat", -1) < 0:      # (.. the V100 waits for the 5090's engine on the board: it takes a line there)
            return None
        return (int(a), int(b)) if s.ok(int(a), int(b)) else None

    def straight(self, st: int, dt: int, seat_of: Mapping[int, int], lanes: Any) -> bool:
        """An expert goes from the one card to the other without the host's RAM, whichever of them does the copying."""
        return any(way(st, dt, seat_of, lanes) is not None for way in (self._pull_route, self._push_route, self._p2p_route, self._station_route))

    def _over_ram(self, st: int, dt: int, seat_of: Mapping[int, int], n: int = 1, why: str = "") -> None:
        """Experts that leave one card for another by way of the host's RAM: counted by pair, and said with the reason the first time: card to card goes first."""
        if TIER_CPU in (int(st), int(dt)):
            return
        k = f"over_ram_{'host' if int(st) == TIER_HOST else 'seat%s' % seat_of.get(int(st))}>{'host' if int(dt) == TIER_HOST else 'seat%s' % seat_of.get(int(dt))}"
        STATS[k] = STATS.get(k, 0) + int(n)
        if STATS[k] == int(n):
            p = getattr(getattr(getattr(self.drv, "mailbox", None), "bar", None), "paths", None)
            a, b = (ON_5090 if int(t) == TIER_HOST else int(seat_of.get(int(t), 63)) for t in (dt, st))
            why = why or "FLLIPER_FORMHP_HEAT_DIRECT=0" if why or not HO.direct_on() else p.reason(a, b) if p is not None else "the cards have no paths to each other (FORMHP-CARD-PATHS)"
            logger.error("FORMHP-BUFSWAP %s: an expert goes over the host's RAM from one card to the other: %s (counted here from now on)", k, why)

    def _p2p_batch_now(self, ctx: Tuple[Any, Any]) -> "_P2PBatch":
        b = self.__dict__.get("_p2p_batch")
        if b is None or b.flushed:                 # (one that is out already takes nothing more: an item put into it would count as copied)
            b = self._p2p_batch = _P2PBatch(ctx[0], ctx[1])
        return b

    def _area_job(self, ctx: Tuple[Any, Any], seat: int, down: bool, beside: bool = False) -> "ST.Job":
        """What this scan copies between the 5090's rows and that V100's landing area, one way: a job of its own, so that one that fails concerns that pair alone (:meth:`_learn_failed`)."""
        jobs, k = self.__dict__.setdefault("_areas", {}), (int(seat), bool(down), bool(beside))
        if k not in jobs or jobs[k].sent:                    # (one that is out already takes nothing more)
            jobs[k] = ST.Job(ctx[0], ctx[1], self.board, *k)
        return jobs[k]

    def _long_at_home(self, layer: int, expert: int, row: int) -> bool:
        s = self.__dict__.get("_settled")
        return s is not None and s.long(self.drv.executor.tables, layer, expert, row)

    def _rows_look(self) -> None:
        """Every boundary, where V100s have landing areas: who has moved into a row of the 5090 (``formhp_card_station.Settled``)."""
        if getattr(getattr(getattr(getattr(self.drv, "mailbox", None), "bar", None), "paths", None), "station", None) is None:
            return
        s = self.__dict__.setdefault("_settled", ST.Settled())
        try:
            if self.__dict__.get("pf2b_hold") is not None:
                s.forget()
            else:
                s.look(self.drv.executor.tables, self._mark)
        except Exception as exc:  # noqa: BLE001 -- the copies stand behind the rounds, as they did
            s.forget()
            n = STATS["rows_look_errors"] = STATS.get("rows_look_errors", 0) + 1
            if n == 1:
                logger.warning("FORMHP-BUFSWAP who has been in the 5090's rows for how long is not known: %s: %s -- its copies to the V100s stand behind the rounds", type(exc).__name__, exc)

    def _mark(self) -> Any:
        import torch

        dev = getattr(self.drv, "device", None)
        if dev is None or torch.device(dev).type != "cuda":
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev))
        return ev

    def _p2p_flush(self) -> None:
        """The scan's card <-> card items out as ONE moves job a seat and direction (not waited). Called where a tick / an after-launch scan ends."""
        self._ways_now = None                                    # (the next scan looks for the ways again: :meth:`_way_of`)
        RF.send_all()                                            # .. and what it brings out of the RAM and sends there, one job each
        for j in self.__dict__.pop("_areas", {}).values():
            if j.send():
                TRAIN.copies(j.seat, j.down, len(j.items))
                if j.down:                                   # (experts of the 5090's: copied beside the rounds, or behind them)
                    k = "station_beside" if j.beside else "station_behind"
                    STATS[k] = STATS.get(k, 0) + len(j.items)
            else:
                logger.warning("FORMHP-BUFSWAP copies %s the landing area of seat %d not taken: %s", "to" if j.down else "from", j.seat, j.why or "?")
        b = self.__dict__.get("_p2p_batch")
        if b is None:
            return
        t0 = time.perf_counter()
        ok = b.flush()
        self._p2p_batch = None                                   # (not before it is out: one that broke off in front of that goes with the next scan's. Out of the book first it was nobody's, its groups waited for it for good)
        STATS["xchg_p2p_flush_ms_sum"] = round(float(STATS.get("xchg_p2p_flush_ms_sum", 0.0)) + (time.perf_counter() - t0) * 1e3, 3)
        STATS["xchg_p2p_jobs"] = STATS.get("xchg_p2p_jobs", 0) + len(b.handles if ok else ())
        if ok:
            return
        STATS["xchg_p2p_not_taken"] = STATS.get("xchg_p2p_not_taken", 0) + 1
        n = int(self.__dict__.get("_p2p_fail_n", 0)) + 1
        self._p2p_fail_n = n
        logger.warning("FORMHP-BUFSWAP P2P batch not taken (%d of %d before the ring path): %s -- its groups go, their rows are free again when what went out of it is through",
                       n, self.P2P_FAIL_MAX, b.why or "?")
        self._p2p_why = b.why or "?"
        if n >= self.P2P_FAIL_MAX:
            self._p2p_off, self._p2p_off_t = True, time.monotonic()
            logger.warning("FORMHP-BUFSWAP P2P OFF after %d batches the engine did not take (last: %s) -- a DEFECT: the exchange lands from the "
                           "host ring until the next boot", n, b.why or "?")

    def _direct_only(self, g: BS.Group, tiers: Sequence[int]) -> bool:
        """nemochonk-1223: True when this group may only go card to card: both ends of every move are the 5090 or a 3080, and no expert anywhere lives in host RAM. Asked only
        for a group the direct way did not take whole. qwen-uebertrag-1223 (q4): a V100 in the chain (Qwen) takes nothing from the pair 5090 <-> 3080 -- only a group with an
        end ON a V100 lands from the rings (its rows have a form of their own, there is no card to card way)."""
        if any(m.src_card < 0 for m in g.moves) or not direct_only_on():
            return False
        t = {TIER_CPU if m.src_card < 0 else int(tiers[m.src_card]) for m in g.moves} | {int(tiers[m.dst_card]) for m in g.moves}
        if TIER_CPU in t or t & {int(x) for x in (self.v100 or ())}:
            return False
        return not bool((np.asarray(self.drv.executor.tables.tier_of) == TIER_CPU).any())

    def _no_direct(self) -> None:
        """The direct way is not there: the exchange stands still, nothing goes over the host instead. Said aloud (1st, 2nd, 4th, 8th ... refusal), counted in
        FORMHP-BUFSWAP ``xchg_no_direct`` and in FORMHP-SWAP-SUMMARY ``no_direct``."""
        self._direct_missed = True
        n = STATS["xchg_no_direct"] = int(STATS.get("xchg_no_direct", 0)) + 1
        cs = getattr(self.drv, "commit_ev_stats", None)
        if cs is not None:
            cs["no_direct"] = cs.get("no_direct", 0) + 1
        if n & (n - 1) == 0:
            why = ("FLLIPER_FORMHP_XCHG_P2P=0" if not p2p_on() else f"the engine did not take {self.P2P_FAIL_MAX} batches, last: {self.__dict__.get('_p2p_why', '?')}; tried again "
                   f"after {self.P2P_RETRY_S:.0f} s" if self.__dict__.get("_p2p_off") else "no direct BAR1 lane between these cards")
            logger.error("FORMHP-BUFSWAP DIRECT-ONLY: exchange NOT launched (%d so far): %s -- the experts stay where they are, nothing goes over the host "
                         "(FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY=0 = the host ring, as before)", n, why)

    def _launch_up(self, g: BS.Group, tiers: Sequence[int], cr: np.ndarray) -> Any:
        """:meth:`_launch` for ONE expert out of RAM whom his new card takes straight out of his row: two of three orders of the exchange with the RAM, and all the ways between two cards are none of his.
        The same questions in the same order, the same words and counts. NotImplemented = not such a one (another way, a card that is refused): :meth:`_launch` goes through all of them."""
        m, drv = g.moves[0], self.drv
        l, e, tr, row = int(m.layer), int(m.expert), int(tiers[m.dst_card]), int(m.dst_row)
        r, ram = int(cr[l, e]), self._ram_in()
        seat = None if tr == TIER_HOST else (getattr(drv, "seat_of_tier", {}) or {}).get(tr)
        if r < 0 or not self._ram_refill().on or tr != TIER_HOST and (seat is None or self.dst_refused(tr) is not None):
            return NotImplemented
        if seat is not None:
            late = getattr(getattr(drv, "control", None), "late_expert_open", None)
            if callable(late) and late(int(seat), l, e):
                STATS["launch_late_card_waits"] = STATS.get("launch_late_card_waits", 0) + 1
                self._launch_miss = "vacated"
                return None
            fits = getattr(self.board, "can_post", None)
            if not (fits(int(seat), 1) if fits is not None else self.board.free_slots(int(seat)) >= 1):
                STATS["board_full"] += 1
                self._launch_miss = "board"
                return None
        if not ram.way(l, tr, r):
            return NotImplemented
        if seat is None:
            if ram.is_far(l, r) and ram.far_room() < 1:
                STATS["ram_far_waits"] = STATS.get("ram_far_waits", 0) + 1
                self._launch_miss = "ring"
                return None
        else:
            held = getattr(drv, "vacated_unsettled", None)
            if held is not None and held(tr, l, row):
                STATS["launch_vacated_waits"] = STATS.get("launch_vacated_waits", 0) + 1
                self._launch_miss = "vacated"
                return None
        f, at = _Flight(gid=self.next_gid, moves=[(l, e, TIER_CPU, r, tr, row)], t0=time.monotonic(), rows=[(tr, l, row)]), self._numbers()
        try:
            self.next_gid += 1
            f.loads.append(self._ram_load(ram.land(l, e, tr, r, row, f.gid), (l, e)))
            STATS["ram_in"] = STATS.get("ram_in", 0) + 1
            STATS["loads_" + f.loads[0].kind] += 1
            self._unbooked = f
        except BaseException as exc:
            self._broke_off(f, f.moves, at, exc)
            if not isinstance(exc, LookupError):
                raise
            self._launch_miss = "lease"
            return None
        return f

    #: whom :meth:`_launch` has sent out last, until he stands in the books of those under way (:meth:`_nobody_lost`)
    _unbooked: Optional[_Flight] = None

    def _numbers(self) -> Dict[int, int]:
        """In front of an order: the number every lane's next command gets."""
        fn = getattr(self.board, "numbers", None)
        return fn() if fn is not None else {}

    @staticmethod
    def _ram_load(got: Tuple[Any, ...], key: Tuple[int, int]) -> _Load:
        """What ``CardIn.land`` says of a copy out of a CPU row, as a load."""
        return _Load("host", event=got[1], key=key) if got[0] == "host" else _Load("peer", seat=got[1], seq=got[2], ring_id=LN.RING_RAM_IN, key=key)

    def _broke_off(self, f: _Flight, moves: Sequence[Sequence[int]], first: Mapping[int, int], exc: BaseException) -> None:
        """The order ``f`` ended in the middle, whatever the reason. Nobody is switched to it and its experts stay where they live; the rows all of its ``moves`` were to go into are nobody's before everything that has gone
        out for it is through. No round and no scan waits for that: they stay booked (:meth:`_state`), one whose card can never say so for good (``LN.Never``).

        What has gone out for the partner cards is told by their lanes' numbers (``first`` = the next ones in front of the order), not by what the order had written down by then; the 5090's own copies stand among its loads
        before they are asked for. The rows are booked twice, with the groups under way and in the book of the scan that runs (``_res_memo``). That one was made before the order and said they were free: the same scan gave
        such a row to the next expert, and a round later the first one's bytes lay there under the second one's number."""
        if self._unbooked is f:
            self._unbooked = None
        if isinstance(exc, LN.NotThrough):                     # (the 5090's own copies, and nobody can say when they end)
            f.loads.append(_Load("host", event=LN.Never(exc)))
        known = {(int(ld.seat), int(ld.seq)) for ld in f.loads if ld.kind != "host"}
        f.loads += [_Load("peer", seat=s, seq=q) for s, q1 in self._numbers().items() for q in range(int(first.get(s, q1)), q1) if (s, q) not in known]
        moves = [tuple(int(x) for x in m[:6]) for m in moves]
        f.moves, f.p2p_book, f.batch = [], [], None
        if not f.loads:
            return                                             # (nothing has gone out: every row is what it was)
        f.rows = sorted({(int(t), int(l), int(r)) for t, l, r in f.rows} | {(m[4], m[0], m[5]) for m in moves})
        if not any(x is f for x in self.flights):
            self.flights.append(f)
        self._res_kept = None                                  # (:meth:`reserved` knows a group's rows by the group)
        memo = self.__dict__.get("_res_memo")
        if memo is not None:
            for t, l, r in f.rows:
                memo.setdefault((t, l), set()).add(r)
        n = STATS["orders_broken"] = STATS.get("orders_broken", 0) + 1
        f.broke = f"{type(exc).__name__}: {str(exc)[:200]}"
        if n <= 8 or n % 64 == 0:
            logger.error("FORMHP-BUFSWAP BROKEN-ORDER #%d %s: %s | %d of its copies had gone out: nobody is switched to it, its experts stay where they live, the rows %s are nobody's until those copies are through", n,
                         "; ".join(f"layer {l} expert {e} tier {a} row {ra} -> tier {b} row {rb}" for l, e, a, ra, b, rb in moves[:4]) + (f" and {len(moves) - 4} more" if len(moves) > 4 else ""), f.broke, len(f.loads),
                         [(t, l, r) for t, l, r in f.rows[:8]])
        self._look_at(f, "an order broke off")

    def _look_at(self, f: _Flight, why: str) -> None:
        """Everybody who lives in the layers and on the cards of that order is held against the checkpoint next (FORMHP-LIVE-AUDIT), not when his turn comes."""
        try:
            from flliper.srt.layers.moe import formhp_live_audit as LA

            LA.ask(self.drv, sorted({(t, l) for t, l, _r in f.rows}), f"{why} ({f.broke})")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("FORMHP-BUFSWAP nobody looks at the layers of a broken order: %s: %s", type(exc).__name__, exc)

    def _nobody_lost(self, exc: Optional[BaseException] = None) -> None:
        """A scan is over, or a boundary begins or ends: no scan's own book is good any more (:meth:`reserved`), however it ended. And whom :meth:`_launch` has sent out stands in the books by now, or an exception came between
        the two: that is an order that broke off as well."""
        self._res_memo = None
        f, self._unbooked = self._unbooked, None
        if f is not None and not any(x is f for book in (reversed(self.flights), self.switched, AC.under_way(self)) for x in book):
            self._broke_off(f, f.moves, {}, exc if exc is not None else LookupError("sent out and not booked"))

    #: how an expert goes straight from one card's row into another's (:meth:`_way_of`): in this scan's one job between the 5090 and that card, read by the card that gets him, written by the one that has him
    CROSS, PULL, PUSH = 0, 1, 2

    def _way_of(self, st: int, dt: int) -> Optional[Tuple[int, int, int, bool]]:
        """(which of the three, the seat that gets him, -1 = the 5090, the other seat, from the 5090 down) for whoever goes from tier ``st`` to ``dt``, in the order :meth:`_launch` asks for them; None = none of them. Looked for once a
        scan and pair of cards: every expert asked for the switches of all ways and compared a card's rates. :meth:`_p2p_flush` ends it, and so does a way that is shut or opened (:meth:`_way_off`, :meth:`_ways_again`)."""
        ways = self.__dict__.get("_ways_now")
        if ways is None:
            self._ways_again()
            ways = self._ways_now = {"ctx": self._p2p_ctx()}
        if (st, dt) in ways:
            return ways[(st, dt)]
        ctx, seat_of, way = ways["ctx"], getattr(self.drv, "seat_of_tier", {}) or {}, None
        if ctx is not None and TIER_CPU not in (st, dt):
            to = -1 if dt == TIER_HOST else seat_of.get(dt)
            if (s := self._pull_route(st, dt, seat_of, ctx[0])) is not None:
                way = self.PULL, int(to), int(s), False
            elif (s := self._push_route(st, dt, seat_of, ctx[0])) is not None:
                way = self.PUSH, int(to), int(s), False
            elif (v := self._p2p_route(st, dt, seat_of, ctx[0])) is not None:
                way = self.CROSS, int(to), int(v[0]), bool(v[1])
        ways[(st, dt)] = way
        return way

    def _launch_cards(self, g: BS.Group, tiers: Sequence[int]) -> Any:
        """:meth:`_launch` for a group whose every expert goes straight from one card's row into another's (:meth:`_way_of`): the exchange's pairs. The same questions in the same order, the same orders and counts; what the form ring,
        the RAM and a landing area are asked is nothing to them. NotImplemented = not such a group: :meth:`_launch` goes through all of it."""
        go, need, CROSS, PUSH = [], {}, self.CROSS, self.PUSH
        for layer, expert, src_card, src_row, dst_card, dst_row in g.moves:
            if src_card < 0:
                return NotImplemented
            st, dt = int(tiers[src_card]), int(tiers[dst_card])
            way = self._way_of(st, dt)
            if way is None:
                return NotImplemented
            kind, to, other, down = way
            go.append((kind, to, other, down, int(layer), int(expert), st, int(src_row), dt, int(dst_row)))
            if kind != CROSS:
                need[to] = need.get(to, 0) + 1
                if kind == PUSH:                        # (two commands: to the card that gets it and to the one that writes it)
                    need[other] = need.get(other, 0) + 1
        drv, board = self.drv, self.board
        late = getattr(getattr(drv, "control", None), "late_expert_open", None)
        if callable(late):
            for _kind, to, _other, _down, l, e, *_rows in go:
                if to >= 0 and late(to, l, e):
                    STATS["launch_late_card_waits"] = STATS.get("launch_late_card_waits", 0) + 1
                    self._launch_miss = "vacated"
                    return None
        fits = getattr(board, "can_post", None) or (lambda s, k: board.free_slots(s) >= k)
        for s, k in need.items():
            if not fits(s, k):
                STATS["board_full"] += 1
                self._launch_miss = "board"
                return None
        held = getattr(drv, "vacated_unsettled", None) if need else None
        if held is not None:
            for kind, _to, _other, _down, l, _e, _st, _sr, dt, row in go:
                if kind != CROSS and held(dt, l, row):
                    STATS["launch_vacated_waits"] = STATS.get("launch_vacated_waits", 0) + 1
                    self._launch_miss = "vacated"
                    return None
        gid, at = self.next_gid, self._numbers()
        f = _Flight(gid=gid, moves=[], t0=time.monotonic())
        try:
            self.next_gid = gid + 1
            for kind, to, other, down, l, e, st, sr, dt, row in go:
                f.moves.append((l, e, st, sr, dt, row))
                if kind == CROSS:                       # (the load is done when the scan's job is, and the card that got him books the row then: collect)
                    b = self._p2p_batch_now((self._ways_now or {}).get("ctx") or self._p2p_ctx())
                    f.loads.append(_Load("host", event=b, key=(l, e)))      # (in front of the copy: :meth:`_broke_off`)
                    if down:
                        f.p2p_down += 1
                        f.p2p_book.append((other, l, e, row))
                    else:
                        f.p2p_up += 1
                    b.add(other, down, (l, e, sr, l, row))
                    STATS["xchg_p2p_moves"] = STATS.get("xchg_p2p_moves", 0) + 1
                elif kind != PUSH:
                    seq = board.post(to, [(l, e, row, LN.RING_P2P_IN, pack_source(other, sr), 0, gid)])[0]
                    f.loads.append(_Load("peer", seat=to, seq=seq, ring_id=LN.RING_P2P_IN, key=(l, e), src=other))
                    STATS["xchg_pull_moves"] = STATS.get("xchg_pull_moves", 0) + 1
                    STATS["loads_peer"] += 1
                else:
                    take, out = board.next_seq(to), board.next_seq(other)
                    board.post(to, [(l, e, row, LN.RING_P2P_TAKE, pack_push(other, sr, out), 0, gid)])
                    board.post(other, [(l, e, sr, LN.RING_P2P_OUT, pack_push(to, row, take), 0, gid)])
                    f.loads.append(_Load("peer", seat=to, seq=take, ring_id=LN.RING_P2P_TAKE, key=(l, e), src=other))
                    f.loads.append(_Load("peer", seat=other, seq=out, ring_id=LN.RING_P2P_OUT, key=(l, e), src=to))
                    STATS["xchg_push_moves"] = STATS.get("xchg_push_moves", 0) + 1
                    STATS["loads_peer"] += 1
                f.rows.append((dt, l, row))
            self._unbooked = f
        except BaseException as exc:
            self._broke_off(f, [(l, e, st, sr, dt, row) for _k, _t, _o, _d, l, e, st, sr, dt, row in go], at, exc)
            raise
        return f

    def _launch(self, g: BS.Group, tiers: List[int], cr: np.ndarray) -> Optional[_Flight]:
        if self.v100 is None:
            self.v100 = set(int(t) for t in type(self.drv).lend_chain(self.drv).v100)
        self._launch_miss = ""
        f = self._launch_up(g, tiers, cr) if len(g.moves) == 1 and g.moves[0].src_card < 0 else self._launch_cards(g, tiers)
        if f is not NotImplemented:
            return f
        f = _Flight(gid=self.next_gid, moves=[], t0=time.monotonic())
        self._launch_miss = ""
        seat_of = getattr(self.drv, "seat_of_tier", {}) or {}
        # nemochonk-1221 (k46e): which moves of the group go card <-> card (5090 <-> 3080 over BAR1, the scan's ONE moves job a seat and direction)
        # -- they need no ring, no lease, no board slot, no host landing
        ctx = self._p2p_ctx()
        p2p: Dict[int, Tuple[int, bool]] = {}
        pull: Dict[int, int] = {}
        push: Dict[int, int] = {}
        trip: Dict[int, Tuple[int, int]] = {}
        area: Dict[int, int] = {}                   # whose landing area: how many places
        if ctx is not None:
            for i_, m in enumerate(g.moves):
                src_ = self._pull_route(TIER_CPU if m.src_card < 0 else tiers[m.src_card], tiers[m.dst_card], seat_of, ctx[0])
                if src_ is not None:
                    pull[i_] = src_
                    continue
                src_ = self._push_route(TIER_CPU if m.src_card < 0 else tiers[m.src_card], tiers[m.dst_card], seat_of, ctx[0])
                if src_ is not None:
                    push[i_] = src_
                    continue
                via = self._p2p_route(TIER_CPU if m.src_card < 0 else tiers[m.src_card], tiers[m.dst_card], seat_of, ctx[0])
                if via is not None:
                    p2p[i_] = via
                    continue
                via = self._station_route(TIER_CPU if m.src_card < 0 else tiers[m.src_card], tiers[m.dst_card], seat_of, ctx[0])
                if via is not None and (int(m.layer), int(m.expert)) in (self.__dict__.get("_own_form") or ()) and not ctx[0].paths.v100 >= set(via):
                    via = None                      # (he does not change the form: _area_bad)
                if via is not None and area.get(self._area_of(via, ctx[0]), 0) < ctx[0].paths.station.geo.n:      # (more of one group than the area has places would wait for ever)
                    trip[i_] = via
                    area[self._area_of(via, ctx[0])] = area.get(self._area_of(via, ctx[0]), 0) + 1
        if len(p2p) + len(pull) + len(push) + len(trip) < len(g.moves) and self._direct_only(g, tiers):
            self._no_direct()
            self._launch_miss = "no_direct"
            return None
        # nemochonk-1220 (v12): a destination without a record ring is refused BY NAME before anything is posted (before: a silent LookupError per group)
        refused = {int(tiers[m.dst_card]): w for i_, m in enumerate(g.moves) if i_ not in p2p and i_ not in pull and i_ not in push and i_ not in trip for w in (self.dst_refused(tiers[m.dst_card]),) if w}
        if refused:
            self._note_dst_refused(refused, "launch_dst_refused")
            self._launch_miss = "dst_refused"
            return None
        late = getattr(getattr(self.drv, "control", None), "late_expert_open", None)
        if callable(late):
            for m in g.moves:
                s_ = None if int(tiers[m.dst_card]) == TIER_HOST else seat_of.get(tiers[m.dst_card])
                if s_ is not None and late(int(s_), int(m.layer), int(m.expert)):
                    # nemochonk-422b-1223: a V100 has not applied the record that moved this expert before -- its load would overtake it (HostControl.late_experts_open)
                    STATS["launch_late_card_waits"] = STATS.get("launch_late_card_waits", 0) + 1
                    self._launch_miss = "vacated"
                    return None
        # every peer lane must take its loads of this group (all or nothing)
        need: Dict[int, int] = {}
        for i_, m in enumerate(g.moves):
            tr = tiers[m.dst_card]
            if i_ in p2p:
                continue
            if i_ in trip:                          # (a command to each of the two cards: the one that lays him down, the one that takes him up; to the 5090's engine two for all of a scan)
                for s in trip[i_]:
                    if s != ON_5090:
                        need[s] = need.get(s, 0) + 1
                    else:
                        need[self.board.own_seat] = 2
                continue
            if tr != TIER_HOST:
                s = seat_of.get(tr)
                if s is None:
                    self._launch_miss = "seat"
                    return None
                need[int(s)] = need.get(int(s), 0) + 1
                if i_ in push:                      # (two commands: to the card that gets it and to the one that writes it)
                    need[push[i_]] = need.get(push[i_], 0) + 1
        fits = getattr(self.board, "can_post", None) or (lambda s, k: self.board.free_slots(s) >= k)
        for s, k in need.items():
            if not fits(s, k):
                STATS["board_full"] += 1
                self._launch_miss = "board"
                return None
        for s, k in area.items():
            if ctx[0].paths.station.pool.free(s) < k:
                STATS["station_waits"] = STATS.get("station_waits", 0) + 1
                self._launch_miss, self._place_full = "place", s
                return None
        copies = self.__dict__.get("_copy_rows") or {}      # formhp_heat_order: a card's expert whose copy lies in a CPU row -- read from there, its home stays the card until the switch
        direct: Dict[int, int] = {}
        for i_, m in enumerate(g.moves):
            r_ = int(cr[int(m.layer), int(m.expert)]) if m.src_card < 0 else copies.get((int(m.layer), int(m.expert)), -1)
            if i_ not in p2p and i_ not in pull and i_ not in push and i_ not in trip and r_ >= 0 and self._ram_refill().on and self._ram_in().way(int(m.layer), int(tiers[m.dst_card]), r_):
                direct[i_] = r_
        if any(tiers[g.moves[i_].dst_card] == TIER_HOST and self._ram_in().is_far(int(g.moves[i_].layer), r_) for i_, r_ in direct.items()) and self._ram_in().far_room() < 1:
            STATS["ram_far_waits"] = STATS.get("ram_far_waits", 0) + 1      # FORMHP-RAM-FAR: no place for it now, the next round's scan asks again
            self._launch_miss = "ring"
            return None
        held = getattr(self.drv, "vacated_unsettled", None) if need else None
        if held is not None and any(i_ not in p2p and tiers[m.dst_card] != TIER_HOST and held(tiers[m.dst_card], int(m.layer), int(m.dst_row))
                                    for i_, m in enumerate(g.moves)):
            # nemochonk-1222: the partner would load this row itself while its round before the last switch may still read it -- nothing is posted, the
            # next scan asks again (CascadeSwapDriver._note_vacated; the 5090's own copies order themselves behind that round)
            STATS["launch_vacated_waits"] = STATS.get("launch_vacated_waits", 0) + 1
            self._launch_miss = "vacated"
            return None
        if self.ring_wait:
            # formhp-xchg-ringwait-1120: every record of the group is in its ring BEFORE anything is posted -- a record that is not is read in the background
            # (FormStore.ready_or_prefetch) and the group goes out at the next boundary; the lease / the 5090's landing below then read no file on this thread
            # (P2B97: 0.86 ms per card order and 1.02 ms per 5090 load, two thirds of the exchange scans' time)
            by_ring: Dict[int, List[Tuple[int, int]]] = {}
            for i_, m in enumerate(g.moves):
                if i_ in p2p or i_ in direct or i_ in pull or i_ in push or i_ in trip:
                    continue                    # k46e: card <-> card -- no ring record is read; nor for a CPU row's way straight up
                dt_ = tiers[m.dst_card]
                rid_ = self.ring_for(dt_)
                if rid_ == LN.RING_CKPT:
                    continue                    # v13: the card reads its own checkpoint -- nothing to have in a ring
                by_ring.setdefault(rid_, []).append((int(m.layer), int(m.expert)))
            ok_ = True
            _t_rd = time.perf_counter()
            for rid_, ks_ in by_ring.items():
                rdy = getattr(self.rings.get(rid_), "ready_or_prefetch", None)
                if rdy is not None and not rdy(ks_):
                    ok_ = False                 # (no early return: the other ring's reads start in the same pass)
            STATS["xchg_ready_ms_sum"] = round(float(STATS.get("xchg_ready_ms_sum", 0.0)) + (time.perf_counter() - _t_rd) * 1e3, 3)   # (e19a)
            if not ok_:
                STATS["ring_waits"] = STATS.get("ring_waits", 0) + 1
                self._launch_miss = "ring"
                self._ring_wait_on(by_ring)     # (e19) the reads' ends are EVENTS: the exchange does not ask again before them
                return None
        leased: List[Tuple[int, Tuple[int, int]]] = []
        at = self._numbers()
        try:
            self.next_gid += 1
            for i_, m in enumerate(g.moves):
                l, e = int(m.layer), int(m.expert)
                st_tier = TIER_CPU if m.src_card < 0 else tiers[m.src_card]
                sa = int(cr[l, e]) if m.src_card < 0 else int(m.src_row)
                dt_tier = tiers[m.dst_card]
                f.moves.append((l, e, st_tier, sa, dt_tier, int(m.dst_row)))
                via = p2p.get(i_)
                if via is not None:
                    # k46e: card <-> card -- the item into this scan's batch (one moves job a seat and direction at the scan's end), the row reserved,
                    # the load done when the batch's jobs are (asked at the boundary, never waited)
                    seat_, down_ = via
                    b = self._p2p_batch_now(ctx)
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    f.loads.append(_Load("host", event=b, key=(l, e)))      # (in front of the copy: :meth:`_broke_off`)
                    if down_:
                        f.p2p_down += 1
                        f.p2p_book.append((int(seat_), l, e, int(m.dst_row)))   # the 3080 books the row once the bytes are there (collect)
                    else:
                        f.p2p_up += 1
                    b.add(seat_, down_, (l, e, sa, l, int(m.dst_row)))
                    STATS["xchg_p2p_moves"] = STATS.get("xchg_p2p_moves", 0) + 1
                    continue
                if i_ in pull:
                    seat = int(seat_of[dt_tier])
                    seq = self.board.post(seat, [(l, e, int(m.dst_row), LN.RING_P2P_IN, pack_source(pull[i_], sa), 0, f.gid)])[0]
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    f.loads.append(_Load("peer", seat=seat, seq=seq, ring_id=LN.RING_P2P_IN, key=(l, e), src=pull[i_]))
                    STATS["xchg_pull_moves"] = STATS.get("xchg_pull_moves", 0) + 1
                    STATS["loads_peer"] += 1
                    continue
                if i_ in push:
                    seat, here = int(seat_of[dt_tier]), int(push[i_])
                    take, out = self.board.next_seq(seat), self.board.next_seq(here)
                    self.board.post(seat, [(l, e, int(m.dst_row), LN.RING_P2P_TAKE, pack_push(here, sa, out), 0, f.gid)])
                    self.board.post(here, [(l, e, sa, LN.RING_P2P_OUT, pack_push(seat, int(m.dst_row), take), 0, f.gid)])
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    f.loads.append(_Load("peer", seat=seat, seq=take, ring_id=LN.RING_P2P_TAKE, key=(l, e), src=here))
                    f.loads.append(_Load("peer", seat=here, seq=out, ring_id=LN.RING_P2P_OUT, key=(l, e), src=seat))
                    STATS["xchg_push_moves"] = STATS.get("xchg_push_moves", 0) + 1
                    STATS["loads_peer"] += 1
                    continue
                if i_ in trip:
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    self._trip(f, ctx, trip[i_], l, e, sa, int(m.dst_row))
                    continue
                self._over_ram(st_tier, dt_tier, seat_of, why="an expert with two global scales for his gate and up rows does not change the form" if (l, e) in (self.__dict__.get("_own_form") or ()) else "")
                if i_ in direct:
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    if m.src_card >= 0:                     # nobody writes the copy while it is read, and it is asked for once more before the switch (:meth:`collect`)
                        f.rows.append((TIER_CPU, l, direct[i_]))
                        f.copies.append((l, e, direct[i_]))
                    f.loads.append(self._ram_load(self._ram_in().land(l, e, dt_tier, direct[i_], int(m.dst_row), f.gid), (l, e)))
                    STATS["ram_in"] = STATS.get("ram_in", 0) + 1
                    STATS["loads_" + f.loads[-1].kind] += 1
                    continue
                if dt_tier == TIER_HOST:
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    _t_hl = time.perf_counter()
                    f.loads.append(_Load("host", event=self.host_land(l, e, int(m.dst_row)), key=(l, e)))
                    # formhp-xchg-clock-1120: where a launch's time on the scheduler thread goes (P2B96 407fbf4573: 4.25 launches per scan, 76 % of the scans
                    # at the 12 ms budget although the row lists are gone) -- the 5090's own load (ring read + the copies' issue) against the cards' orders
                    _d_hl = (time.perf_counter() - _t_hl) * 1e3
                    STATS["host_land_ms_sum"] = round(float(STATS.get("host_land_ms_sum", 0.0)) + _d_hl, 3)
                    STATS["host_land_ms_max"] = round(max(float(STATS.get("host_land_ms_max", 0.0)), _d_hl), 3)
                    STATS["loads_host"] += 1
                    continue
                rid = self.ring_for(dt_tier)
                if rid == LN.RING_CKPT:
                    # nemochonk-1220 (v13): a V100 member of a raw-format checkpoint lands the expert from its own checkpoint -- no lease, no hold, no bytes
                    seat = int(seat_of[dt_tier])
                    _t_po = time.perf_counter()
                    seq = self.board.post(seat, [(l, e, int(m.dst_row), LN.RING_CKPT, 0, 0, f.gid)])[0]
                    f.rows.append((dt_tier, l, int(m.dst_row)))
                    STATS["xchg_post_ms_sum"] = round(float(STATS.get("xchg_post_ms_sum", 0.0)) + (time.perf_counter() - _t_po) * 1e3, 3)
                    f.loads.append(_Load("peer", seat=seat, seq=seq, ring_id=LN.RING_CKPT, key=(l, e)))
                    STATS["loads_peer"] += 1
                    STATS["loads_ckpt"] = int(STATS.get("loads_ckpt", 0)) + 1
                    continue
                store = self.rings.get(rid)
                if store is None:
                    raise LookupError(f"no ring {rid}")
                _t_ls = time.perf_counter()
                got = store.lease([(l, e)])[0]
                _d_ls = (time.perf_counter() - _t_ls) * 1e3
                STATS["peer_lease_ms_sum"] = round(float(STATS.get("peer_lease_ms_sum", 0.0)) + _d_ls, 3)
                STATS["peer_lease_ms_max"] = round(max(float(STATS.get("peer_lease_ms_max", 0.0)), _d_ls), 3)
                if got is None:
                    STATS["lease_miss"] += 1
                    raise LookupError(f"record ({l}, {e}) not in ring {rid}")
                leased.append((rid, (l, e)))
                off, nb = got
                seat = int(seat_of[dt_tier])
                _t_po = time.perf_counter()
                seq = self.board.post(seat, [(l, e, int(m.dst_row), rid, int(off), int(nb), f.gid)])[0]
                f.rows.append((dt_tier, l, int(m.dst_row)))
                store.hold(l, e, LN.RemoteHold(self.board, seat, seq))
                STATS["xchg_post_ms_sum"] = round(float(STATS.get("xchg_post_ms_sum", 0.0)) + (time.perf_counter() - _t_po) * 1e3, 3)   # (e19a)
                f.loads.append(_Load("peer", seat=seat, seq=seq, ring_id=rid, key=(l, e)))
                STATS["loads_peer"] += 1
            self._unbooked = f
        except BaseException as exc:
            # posted loads stay posted: the card copies into a row nobody routes to, and each ring slot is held until its card answers
            self._broke_off(f, [(m.layer, m.expert, TIER_CPU if m.src_card < 0 else tiers[m.src_card], cr[int(m.layer), int(m.expert)] if m.src_card < 0 else m.src_row, tiers[m.dst_card], m.dst_row)
                                for m in g.moves], at, exc)
            if not isinstance(exc, LookupError):             # (anything but a missing record is the caller's to hear)
                raise
            self._launch_miss = "lease"
            return None
        return f

    @staticmethod
    def _area_of(way: Tuple[int, int], lanes: Any) -> int:
        """The V100 in whose landing area an expert changes hands; between two of them it is the one that has him."""
        to, source = way
        return source if source in lanes.paths.v100 else to

    def _trip(self, f: _Flight, ctx: Tuple[Any, Any], way: Tuple[int, int], l: int, e: int, src: int, dst: int) -> None:
        """One expert of ``f`` by way of a V100's landing area, both parts ordered at once: the 5090's copy and the V100's command as one event (``formhp_card_station.Trip``), or a command to each of two partner cards."""
        to, source = way
        area, st, first = self._area_of(way, ctx[0]), ctx[0].paths.station, self._numbers()

        def left() -> Any:
            """The place of an order that broke off is taken until the cards have answered what they were told of it."""
            return ST.Commands(self.board, [(s, q) for s, q1 in self._numbers().items() for q in range(first.get(s, q1), q1)])

        def cards(k: int) -> Any:
            raw = to in ctx[0].paths.v100 and source in ctx[0].paths.v100
            give = self.board.post(source, [(l, e, src, LN.RING_STATION_GIVE, ST.pack(area, k, raw=raw), 0, f.gid)])[0]
            take = self.board.post(to, [(l, e, dst, LN.RING_STATION_TAKE, ST.pack(area, k, source, give, raw), 0, f.gid)])[0]
            f.loads.append(_Load("peer", seat=source, seq=give, ring_id=LN.RING_STATION_GIVE, key=(l, e), src=to))
            f.loads.append(_Load("peer", seat=to, seq=take, ring_id=LN.RING_STATION_TAKE, key=(l, e), src=source))
            STATS["loads_peer"] += 1
            return ST.Commands(self.board, [(source, give), (to, take)])

        if ON_5090 in way:
            down = source == ON_5090
            f.p2p_down += int(down)                          # (a KV change that takes the 5090's rows lets such a group go: yield_host)
            f.p2p_up += int(to == ON_5090)
            try:
                f.loads.append(_Load("host", event=st.pool.hold(area, lambda k: ST.Trip(self, ctx, st.geo, area, k, down, l, e, src, dst, f.gid), left), key=(l, e)))
            except BaseException:                            # (he may stand in the 5090's part of the scan already: it is waited for, all of it)
                f.loads += [_Load("host", event=ST.Whole(j), key=(l, e)) for (s, d, _b), j in self.__dict__.get("_areas", {}).items() if (s, d) == (int(area), down)]
                raise
        else:
            st.pool.hold(area, cards, left)
        STATS["station_moves"] = STATS.get("station_moves", 0) + 1

    #: longer than the give-back waits for its rows by itself (formhp_lend_rows.before_prefill names it a defect then) the exchange does not stand aside
    PROMPT_FIRST_S = 2.0

    def _prompt_first(self) -> bool:
        """``FLLIPER_FORMHP_PROMPT_FIRST`` (default ON; also in the switch file): True while a prompt takes lent rows back -- a give-back stands in line for the driver (``in_line``) or its switch is out. Then nobody
        looks for the next moves. The driver is moved on by the thread the prompt waits on, and a scan in such a step was time to the first token: on DeepSeek-V4.1 in 12 of 39 give-backs, 17 to 107 ms. What is under
        way goes on: copies are collected, switches go out, the rows come free by them."""
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        x = lr.installed() if lr is not None else None
        if not self.drv.__dict__.get("in_line") and getattr(x, "back_job", None) is None or not prompt_first_on():
            self._aside_t = None
            return False
        now = time.monotonic()
        if self.__dict__.get("_aside_t") is None:
            self._aside_t = now
        if now - self._aside_t > self.PROMPT_FIRST_S:
            return False
        STATS["prompt_first"] = STATS.get("prompt_first", 0) + 1
        return True

    # -- CPU first: every expert on the CPU tier takes a free home NOW ---------------------------------------------------------------
    def _partner_tiers(self) -> List[int]:
        """The partner cards, fastest first (the driver's lend chain: 3080s, then V100s); a fake driver: its seats, non-V100 first."""
        drv = self.drv
        seat_of = getattr(drv, "seat_of_tier", {}) or {}
        try:
            ch = _chain_of(drv)   # nemochonk-1219 (e9): the distributor's stages (the 3080 stage also without a V100 room job)
            out = [int(t) for t in list(ch.t3080) + list(ch.v100)]
        except Exception:  # noqa: BLE001 -- no chain (a stand-in): the seats
            v = self.v100 or set()
            out = sorted((int(t) for t in seat_of), key=lambda t: (t in v, t))
        return [t for t in out if t in seat_of and t != TIER_HOST]

    def _spare_rows(self, l: int, tier: int, T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]], keep_buffer: bool = True) -> List[int]:
        """The rows of (layer, card) a CPU expert may take now: unoccupied, not targeted by a load in flight, usable (the driver's spare rule: no quarantined /
        NACKed / lent home) -- less ONE, the card's buffer row (the switch of an exchange needs it)."""
        drv = self.drv
        rows: Optional[List[int]] = None
        sp = getattr(drv, "_spares", None)
        if sp is not None:
            try:
                rows = [int(r) for r in sp(int(l), int(tier))]
            except Exception:  # noqa: BLE001 -- the stand-in / an unreadable rule: the plain rule below
                rows = None
        if rows is None:
            cap = getattr(drv, "_cap", None)
            if cap is None:
                return []
            used = set(int(x) for x in SL[l][T[l] == tier].tolist())
            rsv = res.get((int(tier), int(l)), ())
            rows = [r for r in range(int(cap(int(l), int(tier)))) if r not in used and r not in rsv]
        return rows[:max(0, len(rows) - BS.BUFFER_ROWS)] if keep_buffer else rows

    def _layers_with_room(self, partners: Sequence[int], L: int) -> Optional[np.ndarray]:
        """nemochonk-422b-1224: [L] bool, False = no partner card has more than its buffer row unoccupied in that layer, so no CPU expert finds a home there -- one numpy pass a card
        (the driver's ``_spare_counts``). It counts a row a load in flight targets as free: never fewer than :meth:`_spare_rows` finds, the row lists keep the last word. The 422B
        holds 10 400 experts in RAM beside full cards: every scan listed and sorted all of them to find that out (nacht35, py-spy: 8 % of the exchange's time). None = a driver
        without the count: every layer is looked at, as before."""
        fn = getattr(self.drv, "_spare_counts", None)
        if fn is None:
            return None
        try:
            out = np.zeros(int(L), bool)
            tb = self.drv.executor.tables
            now = self._rows_now(np.asarray(tb.tier_of), np.asarray(tb.slot_of), partners)
            if now is not None and now[0].shape[1] == out.shape[0]:
                # ds41-1229: without the rows a load is on its way to. Counted among them, a few layers of cards that are full had "room" in every round, and all that follows was gone through for nobody
                return (now[0][PM.RowsNow.FREE][:, now[1]] > BS.BUFFER_ROWS).any(axis=1)
            cap = self._caps_now(self.drv, int(L), partners)
            if cap is not None:
                # every round asks this, and where experts live in RAM for good the cards are full: a card's rows less those who live in them are never fewer than what is free (out of use, lent), and one more than
                # the buffer row nowhere is an answer
                tb = self.drv.executor.tables
                T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
                if T.shape[0] == out.shape[0] and not any(bool((cap[:, i] - np.count_nonzero((T == int(t)) & (SL < cap[:, i, None]), axis=1) > BS.BUFFER_ROWS).any()) for i, t in enumerate(partners)):
                    return out
            for t in partners:
                n = np.asarray(fn(int(t)))
                if n.shape != out.shape:
                    return None
                out |= n > BS.BUFFER_ROWS
            return out
        except Exception:  # noqa: BLE001 -- unreadable: every layer, as before
            return None

    def cpu_first_now(self) -> int:
        """formhp-buffer-swap-1119 7.2:
        EVERY expert on the CPU tier gets a load into a spare row of ITS layer on a partner card --
        now, at every boundary, in the decode, in the prefill and while a room is lent; fastest card first, hottest expert first; no Soll, no chain, no plan thread (a table scan).
        The 5090 is never a destination here (its rows are the KV's / the hand-back's). The load needs no channel; the switch (a pure fill) goes at the next boundary.
        -> loads launched now. ``_cpu_waiting`` = CPU experts that have a spare row but found their lane full (the next boundary)."""
        drv = self.drv
        if getattr(drv, "_cap", None) is None and getattr(drv, "_spares", None) is None or self._prompt_first():
            return 0
        tb = drv.executor.tables
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        on_cpu = T == TIER_CPU
        STATS["cpu_now"] = int(np.count_nonzero(on_cpu))
        self._cpu_waiting = 0
        if not STATS["cpu_now"]:
            return 0
        partners = self._partner_tiers()
        first = drv.__dict__.get("cpu_first_from") if hasattr(drv, "__dict__") else None
        n_chain, home, borrowed = len(partners), None, None
        cr = np.asarray(tb.cpu_row)
        if first is not None:                            # (FORMHP-CARD-EMPTY: the card that has come back may be a V100 the chain does not name. The RAM's own step fills one place a layer, where there is just one)
            partners = partners + self._ram_only(partners)[0]
            home, borrowed = int(first[0]), np.zeros(T.shape, np.bool_)
            for l, its in first[1].items():
                borrowed[int(l)] = on_cpu[int(l)] & np.isin(cr[int(l)], list(its))
        if not partners:
            return 0
        room = self._layers_with_room(partners, int(T.shape[0]))
        if room is not None and borrowed is not None:
            room = room | borrowed.any(axis=1)
        if room is not None and not bool((on_cpu.any(axis=1) & room).any()):
            return 0                                     # (nowhere a home: nobody is asked for)
        seat_of = getattr(drv, "seat_of_tier", {}) or {}
        heat = getattr(getattr(drv, "executor", None), "heat", None)
        H = np.asarray(heat) if heat is not None else None
        if H is not None and H.shape != T.shape:
            H = None
        busy = self.busy()
        res = OwnRows(self.reserved())
        tiers = [TIER_HOST] + partners                  # card index -> tier (the form of _launch)
        keep_back = self._victims_that_return(T, H)      # while a room is lent: the victims the hand-back copies back onto the 5090 stay where they are
        launched = 0
        waiting = 0
        ring_skips = 0
        full: Set[int] = set()
        self._res_memo = res                             # the driver's spare rule asks reserved() per (layer, card): one book for this scan, kept current below
        t_end = (time.perf_counter() + self.cpu_first_budget_s) if self.cpu_first_budget_s > 0.0 else None
        look = rows_first_on()
        try:
            for l in np.nonzero(on_cpu.any(axis=1) if room is None else on_cpu.any(axis=1) & room)[0].tolist():
                if t_end is not None and (launched or ring_skips) and time.perf_counter() > t_end:
                    waiting += 1                 # the budget of this boundary is used: the rest in 2 ms (the self wake)
                    STATS["cpu_first_budget_stops"] = STATS.get("cpu_first_budget_stops", 0) + 1
                    break
                if look and not any(self._spare_rows(l, t_, T, SL, res) for t_ in partners) and (borrowed is None or not borrowed[l].any()):
                    continue                     # (a row counts as free while a load is on its way into it: the layer's experts in RAM, 200 with DeepSeek-V4.1, were listed and sorted first, for nothing)
                kb = keep_back.get(int(l), ())
                es = [int(e) for e in np.nonzero(on_cpu[l])[0].tolist() if int(e) not in busy.get(int(l), ()) and int(e) not in kb]
                if not es:
                    continue
                if H is not None:
                    es.sort(key=lambda e: (-float(H[l, e]), e))
                if borrowed is not None:             # (a card has come back: those in the RAM's borrowed rows go first)
                    es.sort(key=lambda e: not borrowed[l, e])
                for ci, tier in enumerate(partners, start=1):
                    if not es:
                        break
                    rows = self._spare_rows(l, tier, T, SL, res)
                    if not rows and tier == home and borrowed[l, es[0]]:
                        # more of them than it has places: he takes the card's buffer row, and the RAM's own step brings its coldest into a row that stays
                        rows = self._spare_rows(l, tier, T, SL, res, keep_buffer=False)[:1]
                    if not rows:
                        continue
                    seat = seat_of.get(tier)
                    if seat is None or int(seat) in full:
                        waiting += min(len(rows), len(es))
                        continue
                    for row in rows:
                        if not es:
                            break
                        e = es[0]
                        g = BS.Group(layer=int(l), moves=[BS.Move(int(l), e, BS.CPU, BS.NO_ROW, ci, int(row))], heat=float(H[l, e]) if H is not None else 0.0)
                        f = self._launch(g, tiers, cr)
                        if f is None:
                            if (self.cpu_first_ring_skip and self._launch_miss == "ring") or self._launch_miss == "vacated":
                                # (377) formhp-cpufirst-ringskip-1129 -- THE METAL (Z1E19 1b794ae832, 29.11., the warm phases' eight seats):
                                # "FORMHP-ROOM-HANDBACK GATE ... closed ... lent_back=144/529", then "FORMHP-PLATZ ... 0:5090[... ist=4146 soll=4099] ... 4:p3[... ist=2862
                                # soll=3294] cpu[ist=385 ...]" -- 385 experts on the CPU tier beside 432 free V100 rows, and seven seconds later "cpu[ist=341": 44
                                # experts in 7 s, with a lane of 128 slots and "ring_waits" +3800..7200 per minute. The record of a CPU expert is seldom in the
                                # card's ring; ``_launch`` starts its read and says no -- and that no was taken as "the lane is full": the card was closed for the
                                # rest of the scan, so ONE read started per boundary. The record is on its way and the row stays this expert's (the next scan
                                # assigns the same rows in the same order): the NEXT expert takes the NEXT row now, its read starts in the same pass.
                                es.pop(0)
                                waiting += 1
                                ring_skips += 1
                                continue
                            full.add(int(seat))          # the lane is full (or a record could not be leased): the next boundary
                            waiting += 1
                            break
                        f.own = ci > n_chain         # (as in the RAM's own step: the cards of the chain go on exchanging in this layer)
                        self.flights.append(f)
                        res.setdefault((int(tier), int(l)), set()).add(int(row))
                        es.pop(0)
                        launched += 1
        finally:
            self._res_memo = None
        self._cpu_waiting = waiting
        if ring_skips:
            STATS["cpu_first_ring_skips"] = STATS.get("cpu_first_ring_skips", 0) + ring_skips
        if launched:
            STATS["cpu_first_loads"] = STATS.get("cpu_first_loads", 0) + launched
            STATS["groups"] += launched
        return launched

    def _victims_that_return(self, T: np.ndarray, H: Optional[np.ndarray]) -> Dict[int, Set[int]]:
        """While a room is lent: per layer the hottest lend victims (the KV ledger) that FIT on the 5090
        after the hand-back (``central_host_rows_after``: its rows at the coming KV stage, less the buffer row, less its residents now) stay on the CPU tier -- the hand-back copies
        them back in one batch; the surplus goes to the partner cards at once. No room / unreadable: nobody is kept."""
        drv = self.drv
        try:
            rn = getattr(drv, "room_now", None)
            if rn is None or not rn():
                return {}
            import sys as _sys

            ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
            ex = ke.installed() if ke is not None else None
            lent = getattr(ex, "lent", None) if ex is not None else None
            if not lent:
                return {}
            sc = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
            after = sc.central_host_rows_after(int(T.shape[0])) if sc is not None else None
            out: Dict[int, Set[int]] = {}
            for l, vic in lent.items():
                l = int(l)
                if not (0 <= l < T.shape[0]):
                    continue
                es = [int(e) for e in vic if 0 <= int(e) < T.shape[1] and int(T[l, int(e)]) == TIER_CPU]
                if not es:
                    continue
                fit = len(es) if after is None else max(0, int(after[l]) - BS.BUFFER_ROWS - int(np.count_nonzero(T[l] == TIER_HOST)))
                if H is not None:
                    es.sort(key=lambda e: (-float(H[l, e]), e))
                if fit > 0:
                    out[l] = set(es[:fit])
            STATS["victims_kept"] = int(sum(len(v) for v in out.values()))
            return out
        except Exception:  # noqa: BLE001 -- unreadable: nobody is kept (every CPU expert takes a free home)
            return {}

    def _xchg_inputs(self, heat: Optional[bool] = None) -> Optional[Dict[str, Any]]:
        """7.2 step 11 (P2B87 25b707ef5d: xchg_scans +53 in 4 min, every one ended at its share of the boundary, xchg_scan_ms_max 123 ms -- the exchange took the plan
        chain's whole snapshot ``_central_inputs``: table copies, 240 capacity reads, the fill gate of every layer, the V100 row re-distribution): the exchange's OWN snapshot --
        views of the live tables (this is the scheduler thread), the heat after the plan chain's decay prologue, the cards in rank order, the fixed cells. The gates are the plan
        chain's: a hold that waits for the channel -> None (the KV change goes first); a hand-back fill copying on its own lane / the hand-back's cascade hold / a lent room -> the 5090
        is left out and its experts are fixed, the partner cards go on.
        nemochonk-1223: a seat waiting for 5090 bytes left it out as well (taken over with the plan chain's gates, whose fill from below would have taken those bytes). An exchange takes
        none: one expert up, one down, the same rows. Device 23.12. (2639e5248a, "8 seats wanted, 6 granted"): six answers were written for 22 s without one exchange
        between the 5090 and the 3080s. ``host_full`` = the 5090 goes on one for one, and no free row of it is filled."""
        import sys as _sys

        drv = self.drv
        SC = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        ex_ = drv.executor
        tb = ex_.tables
        no_host = False
        fill_cells: Any = ()
        if getattr(drv, "hold", None):
            why = str(getattr(drv, "hold_why", "") or "")
            peers_ok = False
            try:
                peers_ok = bool(SC._hold_peers_ok(drv)) if SC is not None else False
            except Exception:  # noqa: BLE001
                peers_ok = False
            if not peers_ok and why != "_handback_cascade_hold":
                return None
            no_host = True
            try:
                ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
                fill_cells = ke.fill_busy_cells(ke.installed()) if ke is not None else ()
            except Exception:  # noqa: BLE001 -- unreadable: nothing beside the fill
                return None
        host_full = False
        try:
            rn = getattr(drv, "room_now", None)
            if rn is not None and rn():
                no_host = True
            elif (SC is not None and SC._host_seat_waiting()) or MF.standing(self) is not None:      # (rows are being cleared for somebody: none of them is filled again)
                host_full = True
            if self.prefill_xchg and self._in_prefill():
                no_host = True                         # nemochonk-422b-1224: between two chunks of a prompt the 5090's rows are the prefill's
        except Exception:  # noqa: BLE001
            no_host = True
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        L, E = T.shape
        H = U = None
        if heat is None:   # nemochonk-1221 (k46): exchange_now asks for the light snapshot through this flag (a stand-in without arguments still works)
            heat = not bool(self.__dict__.get("_xchg_light", False))
        if heat:
            got = self._xchg_heat(ex_, L, E)
            if got is None:
                return None
            H, U = got
        ch = _chain_of(drv)   # nemochonk-1219 (e9): the distributor's stages (the 3080 stage also without a V100 room job)
        t3080 = [int(x) for x in ch.t3080]
        static = set(int(x) for x in SC.static_partner_tiers(drv)) if SC is not None else set()
        # nemochonk-1220 (v12): a V100 tier without a record ring is no destination of the exchange -- out of its cards, its cells fixed (named, counted)
        v100_all = [int(x) for x in ch.v100]
        refused = {t: w for t in v100_all if t not in static for w in (self.dst_refused(t, v100_all),) if w}
        if refused:
            self._note_dst_refused(refused)
        tiers = [t for t in [TIER_HOST] + t3080 + v100_all if t not in static and t not in refused and not (no_host and t == TIER_HOST)]
        fix_t = set(static) | set(refused) | ({TIER_HOST} if no_host else set())
        try:
            fix_t.add(int(drv._lent_tier_code()))
        except Exception:  # noqa: BLE001
            pass
        # nemochonk-1223: the scan ranks what is on none of its cards with the CPU tier, so an expert of a card the chain does not name was "a CPU expert": loaded into a free row again and
        # again and dropped at every switch, its source being that card (device 23.12.: xchg_up_free=210086 stale_groups=212165). Only the CPU tier is the CPU tier
        own_t: Set[int] = set()
        if T.size:
            here = set(np.flatnonzero(np.bincount(T.reshape(-1).astype(np.int64, copy=False))).tolist()) if int(T.min()) >= 0 else set(np.unique(T).tolist())
            strange = here - set(tiers) - fix_t - {TIER_CPU}
            if strange:                                # a V100 the chain does not name may still exchange with the RAM (:meth:`_ram_exchange`), or its switch keeps it out: no alarm
                ram, kept = self._ram_only(tiers)
                own_t = strange & set(ram)
                fix_t |= strange & set(kept)
                strange -= set(ram) | set(kept)
            self._note_left_out(strange, T)
            fix_t |= strange
        fixed = PM.codes_in(T, fix_t)                  # k46g: one gather through a code table (np.isin sorted and searched every scan)
        for (l_f, e_f) in fill_cells:
            if 0 <= int(l_f) < L and 0 <= int(e_f) < E:
                fixed[int(l_f), int(e_f)] = True
        # nemochonk-1220 (v100 S1): a cell no sm70 card may hold (the plan's BootInputs.sm70_refused) never moves -- the exchange cannot carry it onto a V100
        for (l_f, e_f) in (SC._sm70_fixed_cells() if SC is not None and hasattr(SC, "_sm70_fixed_cells") else ()):
            if 0 <= int(l_f) < L and 0 <= int(e_f) < E:
                fixed[int(l_f), int(e_f)] = True
        ram_only = PM.codes_in(T, own_t) & ~fixed if own_t else None      # the experts of those V100s: fixed for the exchange between cards, the RAM's own step moves them
        if ram_only is not None:
            fixed = fixed | ram_only
        st = getattr(drv, "settings", None)
        return {"T": T, "SL": SL, "heat": H, "usage": U, "tiers": tiers, "c3": [i for i, t in enumerate(tiers) if t in set(t3080)], "fixed": fixed, "ram_only": ram_only, "host_full": host_full,
                "hyst": float(getattr(st, "hysteresis", 0.25)), "min_gain": float(getattr(st, "min_gain", 4.0)), "z": float(getattr(st, "z", 3.0))}

    def _note_left_out(self, strange: Set[int], T: np.ndarray) -> None:
        """nemochonk-1223: experts on a card that takes no part in the exchange and that no rule left out (static, refused, lent) -- a card lost on the way from the plan to the chain. Named at
        the first scan that meets it, counted in the FORMHP-BUFSWAP line (``xchg_left_out`` = their number now)."""
        if not strange:
            if STATS.get("xchg_left_out"):
                STATS["xchg_left_out"] = 0
            return
        n = {int(t): int(np.count_nonzero(T == t)) for t in sorted(strange)}
        STATS["xchg_left_out"] = sum(n.values())
        said = self.__dict__.setdefault("_left_out_said", set())
        if not set(n) <= said:
            said.update(n)
            try:
                logger.warning("%s", cards_line(self.drv, left_out=n))
            except Exception as exc:  # noqa: BLE001 -- an instrument never costs a scan
                logger.warning("%s MISSING tiers %s (experts) -- line failed: %s: %s", CARDS_MARK, n, type(exc).__name__, exc)

    def _heat_prologue(self, ex_: Any) -> None:
        """The plan chain's decay prologue (the usage decays only here): the closed block into the tuner, the per-round decay for the rounds seen since.
        nemochonk-1221 (k46f): EVERY scan runs it (:meth:`_scan_heat`) -- the heat's blend (one C call) only
        where a visited layer needs it; HEAT_REFRESH_S (k46: at least every 0.25 s) is gone."""
        import sys as _sys

        SC = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        try:   # the plan chain's decay prologue (the usage decays only here): the closed block into the tuner, the per-round decay for the rounds seen since
            if SC is None or SC.central_decay_on():
                rounds_ = int((ex_.win - ex_._block_win).max()) if ex_.L else 0
                if rounds_ > 0:
                    ex_.tuner.on_block(ex_.block, rounds_)
                    ex_.block[:] = 0.0
                    ex_._block_win = ex_.win.copy()
                    ex_.decay_usage()
        except Exception:  # noqa: BLE001 -- a stand-in executor / no tuner: the heat as it is
            pass

    def _xchg_heat(self, ex_: Any, L: int, E: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The heat of the exchange: the plan chain's decay prologue (the closed block into the tuner, the per-round decay for the rounds seen since), then
        (H = the usage blended with the fresh decode heat, U = the LONG usage). None = the executor's heat has another shape. nemochonk-1221 (k46): split out
        of :meth:`_xchg_inputs` -- a scan asks for it only when a card other than the 5090 under Basalt's rule may act in a layer it visits (k46f; the
        prologue alone runs every other scan, no time cadence)."""
        self._heat_prologue(ex_)
        H = np.asarray(ex_.heat, np.float64)
        if H.shape != (L, E):
            return None
        U = H                                      # nemochonk-1219 (e24): the LONG usage -- the gain gate decides by it (the fresh heat only ranks)
        H = self._heat_with_fresh(ex_, H)          # formhp-xchg-fresh-1120: hot = hot in the last seconds OR in the long memory
        return H, U

    def _heat_with_fresh(self, ex_: Any, H: np.ndarray) -> np.ndarray:
        """formhp-xchg-fresh-1120: the heat the exchange ranks with =
        per expert max(the decayed usage, ``fresh_w`` x its SHARE of the fresh decode lookups scaled to the layer's usage total).

        Measured P2B97 (6ad6be0be5), one foreign session after the boot run: 47 -> 50 -> 64 % of its lookups on the 5090 over three minutes,
        ~80 % possible (FORMHP-RESIDENCY ober_own_win). The usage is a sum of absolute lookups that decays per ROUND (660-2600 rounds): the run
        before it counted 640 lookups per layer and round (bs8), the new session 80 (bs1) at 7-15 rounds/s -- the old load outweighed the new one for
        minutes, and the exchange (which follows the usage exactly: cover_live 99 %) kept the old load's experts on the fast cards.
        The executor has kept the answer since formhp-cascadegrow-1027: ``heat_fresh_dec``, the DECODE lookups with a half-life of
        FLLIPER_FORMHP_SWAP_FRESH_HALF_S (3 s) in wall time, and the rule "an expert is cold only if BOTH say so" (``victim_heat`` / ``plan_heat``:
        max of the shares, scaled back to lookups so the gates keep their unit) -- used for the KV grow's victims and inside the 8 s repair window,
        never by the exchange. Shares, because a light new load must not need the old load's lookups to outrank it; ``fresh_w`` (default 2) because
        what is decoded NOW is what the next rounds will route.
        A layer with fewer than ``fresh_min`` fresh lookups ranks by the usage alone; an expert with fewer than ``fresh_min_e`` fresh lookups gets no
        fresh score (a single lookup scaled by a large usage total is noise). An executor without the fresh heat (a stand-in): the usage. Never raises."""
        w = float(self.fresh_w)
        if w <= 0.0:
            return H
        try:
            fd = getattr(ex_, "heat_fresh_dec", None)
            if fd is None or np.shape(fd) != H.shape:
                return H
            dec = getattr(ex_, "_fresh_decay", None)
            nat = None
            if dec is not None and getattr(type(ex_), "_fresh_decay", None) is _cascade_fresh_decay():
                # nemochonk-1221 (k46f): the decay to
                # NOW and the blend in ONE C call, bit for bit the forms below (the executor's own _fresh_decay only -- a stand-in's decides itself)
                nat = PM.heat_fresh_native(H, getattr(ex_, "heat_fresh", None), fd, getattr(ex_, "_fresh_t", None), float(ex_.clock()),
                                           float(getattr(ex_, "fresh_half_s", 0.0) or 0.0), float(self.fresh_min), float(self.fresh_min_e), w)
            if nat is not None:
                out_, n_ok_, led_ = nat
                STATS["xchg_fresh_layers"] = int(n_ok_)
                STATS["xchg_heat_native"] = STATS.get("xchg_heat_native", 0) + 1
                if out_ is None:
                    return H
                STATS["xchg_fresh_led"] = int(led_)
                return out_
            if dec is not None:
                dec(np.arange(H.shape[0]), float(ex_.clock()))      # the fresh heat as of NOW (in place; this is the scheduler thread, as victim_heat)
            F = np.asarray(fd, np.float64)
            tf = F.sum(axis=1, keepdims=True)
            ok = tf[:, 0] >= float(self.fresh_min)
            STATS["xchg_fresh_layers"] = int(ok.sum())
            if not ok.any():
                return H
            tu = H.sum(axis=1, keepdims=True)
            blend = np.where(F >= float(self.fresh_min_e), F, 0.0) / np.where(tf > 0.0, tf, 1.0) * (np.maximum(tu, tf) * w)
            blend[~ok] = 0.0
            out = np.maximum(H, blend)
            STATS["xchg_fresh_led"] = int((blend > H).sum())           # experts whose rank the fresh heat sets now (an instrument)
            return out
        except Exception as exc:  # noqa: BLE001 -- the usage as it is, named
            STATS["xchg_fresh_error"] = f"{type(exc).__name__}:_{exc}"[:100].replace(" ", "_")
            return H

    @staticmethod
    def _cost_key(rec: Any, tier: int) -> str:
        """The FORMHP-TIER-COST fit key of a card tier: the 5090 = 'host', a partner of the reference class (every partner on a one-class boot) =
        'peer', a partner of another class = 'peer:<class>'."""
        if int(tier) == TIER_HOST:
            return "host"
        cls = (getattr(rec, "peer_classes", None) or {}).get(int(tier))
        order = list(getattr(rec, "class_order", None) or [])
        if getattr(rec, "multi_class", False) and cls is not None and order and str(cls) != str(order[0]):
            return f"peer:{cls}"
        return "peer"

    def _heat_gate(self, ex_: Any, fast_tier: int, slow_tier: int) -> Tuple[Optional[float], str]:
        """nemochonk-1219 (e24) THE GAIN GATE of a heat move between two CARDS. -> (gap, state): the
        LONG usage (lookups over the usage's memory, the unit of the tuner's gaps) the expert that goes to ``fast_tier`` must have above the one
        that leaves it (above 0 for a move into a free row); None = no heat move between these two cards.

        Device 20.12.2026 (Mistral Large 5, three cards, buffer row + exchange, 0 CPU experts): 33 234 exchanges in ~6 min,
        ``period_ms`` 16.82 -> 29.19, ``sched_ms`` 0.94 -> 10.68, DSTEP ``v_tick`` 0.15 -> 9.56 ms, decode 126.6 -> 59.5 tok/s -- for 0.8 ms
        less ``peer_wait`` a round: the exchange's thresholds were access counts (hysteresis / min_gain / z), no price. The gate is the swap
        tuner's own model (formhp_swap_tune: ``gap = swap_cost / dc``, damped by ``waste_boost``):
          * ``dc`` = the per-expert cost of the slower card's tier minus the faster's, from the FORMHP-TIER-COST fits -- each a MEASUREMENT by
            the plan's rule (:meth:`TierCostRecorder.measured_slope`), their difference outside the two-sided 95 % band of the two standard
            errors. Without a measured slope (Mistral today: ``host 161.8+0/expert``) or a resolved difference: no card <-> card move by heat.
          * the price = the tuner's pair cost, now fed by the exchange itself (:meth:`_settle`): the scans' seconds per pair + the measured
            slowdown of the rounds with a move in flight; until the first pair is measured the tuner's NAMED seed gap.
        CPU -> card and the restore of a buffer row are no heat moves between cards: never asked here. Cached per scan."""
        key = (int(fast_tier), int(slow_tier))
        hit = self._gate_cache.get(key)
        if hit is not None:
            return hit
        out: Tuple[Optional[float], str]
        try:
            import math as _m

            from flliper.srt import formhp_tier_cost as tc
            from flliper.srt.layers.moe.formhp_swap_tune import t_quantile

            rec = tc.active()
            if rec is None:
                out = (None, "closed: no FORMHP-TIER-COST recorder on this boot (no store, no slope can be measured)")
            else:
                kf, ks = self._cost_key(rec, fast_tier), self._cost_key(rec, slow_tier)
                bf, sef, dff, whyf = rec.measured_slope(kf)
                bs, ses, dfs, whys = rec.measured_slope(ks)
                if bf is None:
                    out = (None, f"closed: {kf} has no measured slope ({whyf})")
                elif bs is None:
                    out = (None, f"closed: {ks} has no measured slope ({whys})")
                elif not bs - bf > 0.0:
                    out = (None, f"closed: {ks} {bs:.4g} us/expert is not above {kf} {bf:.4g}")
                else:
                    # the difference judged against the two standard errors as the tuner judges a class's price (SwapTuner._resolved_gap):
                    # outside the 95 % band = resolved (gap = pair cost / dc); inside = FLOOR (the band's edge stands in for dc -- the gap is
                    # then a lower bound of the true one and grows with sqrt(lines) while the difference stays unresolved)
                    dc = bs - bf
                    lim = 0.0
                    if sef is not None and ses is not None:
                        dfm = min([d for d in (dff, dfs) if d is not None], default=None)
                        lim = float(t_quantile(dfm)) * _m.hypot(float(sef), float(ses))
                    eff, how_dc = (dc, "resolved") if dc >= lim else (lim, f"floor: {dc:.4g} inside the 95 % band {lim:.4g}")
                    tn = getattr(ex_, "tuner", None)
                    sc = tn.swap_cost() if tn is not None else None
                    wb = max(1.0, float(tn.waste_boost().value) if tn is not None else 1.0)
                    if sc is not None and sc.source == "measured" and _m.isfinite(float(sc.value)) and float(sc.value) > 0.0:
                        gap = float(sc.value) / (eff * 1e-6)
                        how = f"pair cost {float(sc.value) * 1e3:.3g} ms / saving {eff:.4g} us ({how_dc})"
                    else:
                        st = getattr(self.drv, "settings", None)
                        gap = float(getattr(st, "seed_gap_peer_peer" if kf != "host" else "seed_gap_host_peer", 11.5) or 11.5)
                        how = f"the tuner's seed gap until the exchange's pair cost is measured; saving {eff:.4g} us ({how_dc})"
                    out = (gap * wb, f"open: {kf}<-{ks} gap {gap * wb:.4g} lookups ({how}; waste x{wb:.3g})")
        except Exception as exc:  # noqa: BLE001 -- no price: no heat move between cards (the gate errs on the side of the decode), named
            out = (None, f"closed: the gate could not be priced ({type(exc).__name__}: {exc})"[:200])
        self._gate_cache[key] = out
        return out

    #: nemochonk-1221 (k46): the gain gate's prices are kept this long (they move with measured fits over minutes); before: priced again at every scan
    GATE_MEMO_S = 1.0

    def _gate_memo_reset(self) -> None:
        """The gain gate's prices are kept while the cost recorder (``formhp_tier_cost.active``), the tuner's pair cost and its waste boost stay the same,
        at most GATE_MEMO_S; anything else prices them again (the gate never answers from a recorder or a price that is gone)."""
        now = time.monotonic()
        try:
            from flliper.srt import formhp_tier_cost as _tc

            rec = _tc.active()
        except Exception:  # noqa: BLE001
            rec = None
        tn = getattr(getattr(self.drv, "executor", None), "tuner", None)
        try:
            sc = tn.swap_cost() if tn is not None else None
            wb = tn.waste_boost() if tn is not None else None
            tk = (None if sc is None else (float(sc.value), str(sc.source)), None if wb is None else float(wb.value))
        except Exception:  # noqa: BLE001
            tk = None
        key = (id(rec), tk)
        if key != self.__dict__.get("_gate_memo_key") or now - float(self.__dict__.get("_gate_memo_t", -1e18)) >= self.GATE_MEMO_S:
            self._gate_cache = {}
            self._gate_memo_t = now
            self._gate_memo_key = key

    def _ruled(self, ex_: Any, T0: Any) -> bool:
        """qwen-uebertrag-1223 (q4): True when the rule (formhp_promo, one estimate for all cards) decides this scan's card pairs -- the gain gate has nothing to
        price then. It asks a move for a lead that repays what the move costs a round, and on the Qwen that is nothing measurable: 1962 windows of 7.-19.12.2026
        with 50 rounds of either kind, a round with a move in flight 0.02 ms longer in the median (p10 -1.05, p90 +2.00) -- its rounds run in C++, the loads
        beside them. The gate (47293078f9) held the pairs with a V100 back all the same, a tenth of those days' moves (626 000 upward from a V100); replayed
        with the measured slopes and price it leaves one point more of the lookups there, on a boot without slopes it closes them for good."""
        if not self.promo:
            return False
        c, sh = PM.counters_of(ex_), np.shape(T0)
        return c is not None and len(sh) == 2 and c.looks.shape[0] >= sh[0] and c.looks.shape[1] >= sh[1]

    def _gate_idle(self, ex_: Any, T0: Any) -> bool:
        """nemochonk-1219 (e24): True when the exchange has nothing it may do at all -- no expert lies on the CPU tier, the gain gate is CLOSED
        for every pair of the distributor's cards (the 5090, the 3080 stage, the V100s, by rank), and no card lacks its buffer row
        (:meth:`_restore_due`). Read BEFORE the scan's snapshot; the gate's states are said here as in the scan. False whenever unreadable."""
        try:
            T = np.asarray(T0)
            if bool((T == TIER_CPU).any()):
                return False
            ch = _chain_of(self.drv)
            t3 = [int(x) for x in ch.t3080]
            tiers = [TIER_HOST] + t3 + [int(x) for x in ch.v100]
            by_link = HO.v100_ranks(ex_, [int(x) for x in ch.v100])
            rank = [0 if t == TIER_HOST else (1 if t in t3 else 2 + by_link[t]) for t in tiers]
            self._gate_memo_reset()
            gates = [self._heat_gate(ex_, tiers[u], tiers[s_]) for u in range(len(tiers)) for s_ in range(len(tiers)) if rank[u] < rank[s_]]
            if not gates:
                return False
            self._gate_say([g[1] for g in gates])
            return all(g[0] is None for g in gates) and not self._restore_due(T, tiers)
        except Exception:  # noqa: BLE001 -- unreadable: the scan decides
            return False

    def _rev_fn(self, ex_: Any, layer: int) -> Callable[[int, int], bool]:
        """nemochonk-1219 (e24): the cascade's ping-pong signature of ``layer`` (``CascadeExecutor.reversing_fn`` with the executor's route
        gaps), once per layer and scan."""
        cache = self.__dict__.setdefault("_rev_cache", {})
        fn = cache.get(int(layer))
        if fn is None:
            gaps = cache.get("_gaps")
            if gaps is None:
                gaps = cache["_gaps"] = ex_.gaps()
            fn = cache[int(layer)] = ex_.reversing_fn(int(layer), gaps)
        return fn

    def _gate_say(self, states: Sequence[str]) -> None:
        """One FORMHP-BUFSWAP GAIN-GATE line per change of the gate's states (boot: the first scan)."""
        import re as _re

        txt = "; ".join(sorted(set(states)))
        n_open = sum(1 for s in states if s.startswith("open"))
        STATS["xchg_gate"] = "open" if n_open == len(states) else ("closed" if n_open == 0 else "mixed")
        # (e24d) a line when the gate's KIND changes (open / closed, a pair, a reason), else at most once a minute: the gap's number moved with
        # every measured pair and every fit line -- device 20.12.2026, 60 lines in 2.5 min
        kind = _re.sub(r"[0-9][0-9.]*", "#", txt)
        now = time.monotonic()
        if txt and (kind != self.__dict__.get("_gate_kind") or now - float(self.__dict__.get("_gate_said_t", -1e18)) >= 60.0) \
                and txt != self._gate_said:
            self._gate_said, self._gate_kind, self._gate_said_t = txt, kind, now
            logger.warning("FORMHP-BUFSWAP GAIN-GATE %s (nemochonk-1219 e24: a card <-> card move by heat only when the measured gain over the "
                           "LONG usage repays the measured pair cost; CPU -> card and the buffer row's restore are not gated; "
                           "FLLIPER_FORMHP_BUFSWAP_GAIN_GATE=0 = the thresholds of before)", txt)

    def exchange_now(self) -> int:
        """:meth:`_scan_now`. However it ends, its book is over with it, and whoever was sent out stands in the books of those under way."""
        try:
            n = self._scan_now()
        except BaseException as exc:
            self._nobody_lost(exc)
            raise
        self._nobody_lost()
        return n

    def _scan_now(self) -> int:
        """formhp-buffer-swap-1119 7.2 step 10 -- the CONTINUOUS PER-LAYER EXCHANGE.
        P2B86 19aebcbb10: 5664 experts due upward, 5633 of them an exchange with a full card, ZERO loads onto the 5090 in five minutes -- an exchange was a chain of five
        stages (re-plan everything ~350 ms + duty pause = a plan every 4-5 s; every 5090 group of a plan that arrived inside a prefill thrown away, 44248; launch in 12 ms slices; one
        switch job at a time; nothing planned while it is out), all of which had to fall into ONE decode piece of 0.5-2 s.
        Now, per layer, at every boundary where something changed (heat, tables, a flight left): for each card, fastest first, the hottest movable expert on a SLOWER rank
        (3080a / 3080b are one rank; the CPU is the slowest) against this card --
          * the card has a free place: the expert comes up into a spare row (one load);
          * the card is full: if the expert is hotter than the card's coldest by the cascade's margin (hysteresis / min_gain / z, unchanged) the two EXCHANGE -- the hot one into this
            card's buffer row, the cold one into the buffer row of the card the hot one leaves; both loads go out at once, the flip is ONE record at the next boundary, the two old
            rows are the new buffers.
        One exchange per layer at a time (one buffer row per card and layer); no Soll over all layers, no plan thread, no duty, no cadence. The 5090 takes
        part only outside a prefill chain / a lent room (the snapshot leaves it out then).
        -> exchanges launched now."""
        if self._xchg_measure_hold() or self._prompt_first():
            return 0
        drv = self.drv
        ex_ = drv.executor
        tb = ex_.tables
        T0, SL0 = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        rf_ = self.__dict__.get("_ram_rf")
        ram_ = rf_ is not None and rf_.on and bool(rf_.run or rf_.done or self.__dict__.get("_order_plans"))      # formhp-422b-1222: a refill under way / a row to demote onto is an event too; so is a pair that waits (formhp_heat_order)
        sig = None                                     # (ds41-1229: an event is there already, nobody asks whether anything changed: the next scan finds no signature and looks)
        if not ram_:
            h0 = getattr(ex_, "heat", None)
            try:
                rn = getattr(drv, "room_now", None)
                gates = (bool(getattr(drv, "hold", None)), str(getattr(drv, "hold_why", "") or ""), bool(rn()) if rn is not None else False)
            except Exception:  # noqa: BLE001
                gates = (None,)
            # what a scan depends on: the heat, the tables, the flights, the gates that take the 5090 out of the snapshot (hold / room) -- and a 50 ms liveness floor (a gate this
            # signature does not see must never park the exchange)
            sig = (float(np.asarray(h0).sum()) if h0 is not None else 0.0, int(T0.sum()), int(SL0.sum()), len(self.flights), len(self.switched) + len(self.__dict__.get("leaving") or ()), gates, int(time.monotonic() * 20.0),
                   int(self.__dict__.get("_ring_done_n", 0)))   # (e19) a ring read that ended is an event of its own
            if sig == self._xchg_sig and not self._xchg_more:
                return 0                               # nothing changed since the last scan: nothing to do (an event, not a period)
        if not BS.booked(self) and not ram_ and self._no_row_anywhere(T0):
            # nemochonk-1219 (e16): NO card has an unoccupied row -- nothing can come up, nothing can be exchanged, no buffer row can be restored (every
            # one of them lands in an unoccupied row). The scan took its snapshot and asked the spare rule of every card of every layer to find that out,
            # at every boundary: device 20.12.2026 (a plan without buffer rows) xchg_scans=1491 xchg_scan_ms_sum=6784.5 with
            # xchg_no_buffer=125109 and not one launch. Heat cannot free a row; the rows are read again at the next boundary (one numpy pass a card).
            # As with the lazy estimate below, the spare rule keeps the last word: every XCHG_EXACT_EVERY-th such boundary scans anyway.
            self._no_row_n = int(self.__dict__.get("_no_row_n", 0)) + 1
            if self._no_row_n % XCHG_EXACT_EVERY:
                STATS["xchg_no_row_skips"] = STATS.get("xchg_no_row_skips", 0) + 1
                self._xchg_sig, self._xchg_more = sig, False
                return 0
        else:
            self._no_row_n = 0
        if self.gain_gate and not BS.booked(self) and not self._ruled(ex_, T0) and self._gate_idle(ex_, T0):
            # nemochonk-1219 (e24): every card pair closed, no expert on the CPU, every card with its buffer row: nothing can move -- no
            # snapshot (its heat blend, fixed cells, chain), no row list, no launch. As with the no-row skip above, every XCHG_EXACT_EVERY-th
            # such boundary scans anyway: the snapshot's decay prologue catches the usage up (the usage decays only there) and the spare
            # rule keeps the last word.
            self._gate_idle_n = int(self.__dict__.get("_gate_idle_n", 0)) + 1
            if self._gate_idle_n % XCHG_EXACT_EVERY:
                STATS["xchg_gate_idle_skips"] = STATS.get("xchg_gate_idle_skips", 0) + 1
                self._xchg_sig, self._xchg_more = sig, False
                return 0
        else:
            self._gate_idle_n = 0
        got_b = XB.launch(self, STATS, _Flight, _Load, self.__dict__.get("_left_s"))      # nemochonk-1223: every layer in one step, where the boot allows it
        if got_b is not None:
            self._xchg_sig = sig
            self._xchg_more = bool(self.__dict__.get("_batch_deferred", False))
            return got_b
        in_run = bool(getattr(drv, "_run_tick", False)) and XB.on()
        if in_run and XB.put_off(self, STATS):
            return 0                 # nemochonk-1223: this round of the RUN has had its share of the thread; the next one scans
        t0 = time.perf_counter()
        c0 = time.thread_time()
        ph = {"inputs": 0.0, "est": 0.0, "launch": 0.0, "launch_cpu": 0.0, "launches": 0, "lists": 0}
        g0 = _gc_clock_now()
        try:
            self._xchg_light = True                    # the exchange's own light snapshot; the heat only when a card may need it (k46, below)
            try:
                inp = self._xchg_inputs()
            finally:
                self._xchg_light = False
        except Exception as exc:  # noqa: BLE001 -- named in the line; no exchange at this boundary
            STATS["xchg_input_error"] = f"{type(exc).__name__}:_{exc}"[:100].replace(" ", "_")
            inp = None
        if inp is None:
            STATS["xchg_no_inputs"] = STATS.get("xchg_no_inputs", 0) + 1
            self._xchg_sig = None
            return 0
        ph["inputs"] = (time.perf_counter() - t0) * 1e3
        T, SL = np.asarray(inp["T"]), np.asarray(inp["SL"])
        H = np.asarray(inp["heat"], np.float64) if inp.get("heat") is not None else None
        tiers = [int(t) for t in inp["tiers"]]
        self._host_full = bool(inp.get("host_full", False))      # nemochonk-1223: a seat waits for 5090 bytes -- one for one, no free row filled
        STATS["xchg_host_full"] = STATS.get("xchg_host_full", 0) + int(self._host_full)
        L, E = T.shape
        fixed = np.asarray(inp.get("fixed") if inp.get("fixed") is not None else np.zeros((L, E), bool), bool)
        c3 = set(int(i) for i in (inp.get("c3") or ()))
        hyst, mg, z = float(inp.get("hyst", 0.25)), float(inp.get("min_gain", 4.0)), float(inp.get("z", 3.0))
        rank: List[int] = []
        by_link = HO.v100_ranks(ex_, [int(t_) for i_, t_ in enumerate(tiers) if int(t_) != TIER_HOST and i_ not in c3])      # (two on equal links: one rank)
        for i, tr in enumerate(tiers):
            if tr == TIER_HOST:
                rank.append(0)
            elif i in c3:
                rank.append(1)
            else:
                rank.append(2 + by_link[int(tr)])
        nxt = 2 + len(by_link)                      # (behind every card, two of one rank or not)
        # nemochonk-1221 (k46): the rank and the card index of every cell by one gather each (a table over the tier codes) -- before: a boolean
        # assignment a card over [L, E]
        _K = len(tiers)
        if T.dtype == np.uint8:                        # (every code has a place in the table: nobody asks for the smallest and the largest one)
            _lut_r = np.full(256, nxt + 1, np.int64)       # the CPU tier (and anything unknown): the slowest rank
            _lut_r[tiers] = rank
            er = _lut_r[T]
        else:
            er = np.full((L, E), nxt + 1, np.int64)
            for i, tr in enumerate(tiers):
                er[T == tr] = rank[i]
        card_of = {tr: i for i, tr in enumerate(tiers)}
        # nemochonk-1219 (e24): the gain gate of card <-> card heat moves, priced once per scan; the LONG usage decides (the fresh heat ranks)
        U = np.asarray(inp.get("usage") if inp.get("usage") is not None else H, np.float64) if H is not None else None
        self._gate_memo_reset()
        self._rev_cache = {}
        gate_on = bool(self.gain_gate) and not self._ruled(ex_, T)
        if self.gain_gate:
            pairs_ = [(u_, s_) for u_ in range(len(tiers)) for s_ in range(len(tiers)) if rank[u_] < rank[s_]]
            gates_ = [self._heat_gate(ex_, tiers[u_], tiers[s_]) for u_, s_ in pairs_] if gate_on else []
            if gate_on:
                self._gate_say([g_[1] for g_ in gates_])
            if (gate_on or not pairs_) and all(g_[0] is None for g_ in gates_) and not bool((T == TIER_CPU).any()) and not BS.booked(self) \
                    and not self._restore_due(T, tiers):
                # every card pair is closed, no expert lies on the CPU and every card keeps its buffer row: nothing can move -- no row list,
                # no launch (device 20.12.2026: 8.0 ms a scan at every decode boundary)
                STATS["xchg_gate_idle_skips"] = STATS.get("xchg_gate_idle_skips", 0) + 1
                self._xchg_sig, self._xchg_more = sig, False
                return 0
        movable = ~fixed
        own = inp.get("ram_only")                   # [L, E] the experts of the V100s that exchange with the RAM alone (:meth:`_ram_only`), None = no such card
        if own is not None:
            movable |= own
        for l_b, es_b in self.busy().items():
            if 0 <= int(l_b) < L:
                movable[int(l_b), [e for e in es_b if 0 <= int(e) < E]] = False
        _lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        _lend = _lr.installed() if _lr is not None else None
        self._lent_here = None
        if _lend is not None and _lend.lent_levels() > 0:   # nemochonk-1221 (k48 S3): a lent expert is no victim -- it goes back onto its standby only
            _rows, lent_, others_ = self._lent_book(_lr) if LH.on() and self._ram_on() else ({}, None, None)
            if lent_ is not None and lent_.shape == (L, E):
                self._lent_here = lent_ & movable           # (formhp_lent_heat: with a standby in RAM they change places with the RAM)
                movable &= ~(lent_ | others_)
            else:
                for l_s, d_s in _lend.standby.items():
                    if 0 <= int(l_s) < L and d_s:
                        movable[int(l_s), [int(e) for e in d_s if 0 <= int(e) < E]] = False
        _pl = sys.modules.get("flliper.srt.formhp_partner_lend")
        if _pl is not None:
            _pl.fix(movable)                        # nemochonk-422b-1225: who lives in a partner card's lent row goes home by its flip only
        if own is not None:                         # (what of them flies or is lent stays put; the rest is out of the scan's sight but for the RAM's step below)
            own = own & movable
            movable ^= own
        xl = XB.full_layers(self)                   # the layers that have as many exchanges on their way as they may (one a buffer row)
        cr = np.asarray(tb.cpu_row)
        res = OwnRows(self.reserved())              # (its own: the rows this scan hands out are added)
        order = sorted(range(len(tiers)), key=lambda i: rank[i])
        t_end = (t0 + self.take_budget_s) if self.take_budget_s > 0.0 else None
        if in_run:
            t_end = min(t_end if t_end is not None else math.inf, t0 + XB.run_ms() / 1e3)
        launched = 0
        more = False
        self._res_memo = res
        # formhp-xchg-rotate-1120: the scan starts where the last one stopped. It began at layer 0 every time and ended at its share of the boundary in
        # 42-60 % of the scans (P2B94 fca23c0411: 506 of 847 and 588 of 1412 scans; a layer without a worthwhile exchange still costs its
        # table reads) -- the layers behind the stop were reached only when the ones before them were all in flight.
        l0 = int(getattr(self, "_xchg_l0", 0) or 0) % max(1, L)
        l_stop = None
        _launch_raw = self._launch

        def _launch_timed(group, tiers_, cr_):            # e16: the launches' share of a slow scan (the ring lease / the lane post), named in SLOW-SCAN
            _t, _c = time.perf_counter(), time.thread_time()
            try:
                return _launch_raw(group, tiers_, cr_)
            finally:
                ph["launch"] += (time.perf_counter() - _t) * 1e3
                ph["launch_cpu"] += (time.thread_time() - _c) * 1e3
                ph["launches"] += 1

        n_fly = len(self.flights)
        # ds41-1229: the whole scan in one call where every step goes by the one rank (formhp_xchg_plan); ``only`` = the layers it leaves to the steps below
        only: Optional[np.ndarray] = None
        n_plan, more_plan = 0, False
        if own is not None:
            movable |= own
        try:
            got_ = XP.not_used(self, STATS, "a round of the C++ decode RUN has its own share of the thread") if in_run else \
                XP.scan(self, STATS, _Flight, _Load, T=T, SL=SL, cr=cr, movable=movable, tiers=tiers, order=order, rank=rank, res=res, xl=xl, gated=gate_on, launch=_launch_timed)
        except Exception as exc:  # noqa: BLE001 -- named: this scan gives nobody a row any more, the next one begins with new books
            XP.broke(self, STATS, exc)
            return self._cut_off(exc, ph, t0, c0, g0, n_fly, in_run)
        if own is not None:
            own &= movable
            movable ^= own
        if got_ is not None:
            launched, n_plan, more_plan, only = got_
            self._ram_own = own
            if only is None:
                self._res_memo = None
                return self._xchg_over(ph, t0, c0, g0, sig, launched, n_plan, more_plan, in_run)
        # formhp-xchg-lazy-1120: a FULL card with nothing to exchange is passed without its row list. The scan asked ``_spare_rows`` (the driver's spare rule:
        # Python sets and a list over every row of the card) for every card of every layer first -- 240 lists per scan, most of them for a card whose
        # hottest candidate does not beat its coldest resident (P2B94: 1.9-3.3 launches per scan, 42-60 % of the scans ended at the 12 ms
        # budget). ``est`` = rows of the card minus the experts on it minus the rows a flight targets, one numpy pass for all layers: est says "full, only
        # the buffer row" and the exchange criterion fails -> next card; everything else runs the exact body below unchanged. The spare rule knows more
        # than the estimate (a quarantined / locked row): every XCHG_EXACT_EVERY-th scan skips the shortcut, so a card that lost its buffer row that way
        # still gets its restore.
        self._xchg_scan_no = int(getattr(self, "_xchg_scan_no", 0)) + 1
        est = None
        used_m = None
        rows_ = self._rows_now(T, SL, tiers) if self.xchg_lazy else None
        if rows_ is not None:
            # ds41-1229: no estimate but the spare rule itself, a quarantined and a locked row left out: no scan has to visit every cell for the row an estimate did not know of
            est, used_m = (rows_[0][k_][:, rows_[1]] for k_ in (PM.RowsNow.FREE, PM.RowsNow.HERE))
        elif self.xchg_lazy and self._xchg_scan_no % XCHG_EXACT_EVERY:
            try:
                # nemochonk-1221 (k46): one numpy pass a card for the
                # occupancy, the reserved rows from ONE walk over the reservations, the capacities memoized (:meth:`_caps_now`) -- before: a Python
                # double loop of L x cards ``_cap`` calls and ``res`` reads every scan
                capm = self._caps_now(drv, L, tiers)
                if capm is not None:
                    ci = np.full((L, E), _K, np.int64)
                    for i, tr in enumerate(tiers):
                        ci[T == tr] = i
                    used_m = np.bincount((np.arange(L, dtype=np.int64)[:, None] * (_K + 1) + ci).reshape(-1),
                                         minlength=L * (_K + 1)).reshape(L, _K + 1)[:, :_K]
                    resn = np.zeros((L, len(tiers)), np.int64)
                    idx_t = {int(tr_): i_ for i_, tr_ in enumerate(tiers)}
                    for (tr_, l_), rows_ in res.items():
                        i_ = idx_t.get(int(tr_))
                        if i_ is not None and 0 <= int(l_) < L:
                            resn[int(l_), i_] = len(rows_)
                    est = capm - used_m - resn
            except Exception:  # noqa: BLE001 -- no estimate: the exact body for every card
                est = None
        if est is not None and self._host_full and TIER_HOST in tiers:
            est[:, tiers.index(TIER_HOST)] = np.minimum(est[:, tiers.index(TIER_HOST)], BS.BUFFER_ROWS)
        if est is None and BS.BUFFER_ROWS > 1:
            xl = XB.full_layers(self, 1)
        # nemochonk-1221 (k46): Basalt's rule, every layer at once (formhp_promo.pick); its launches a scan from the measured round and the measured
        # launch (formhp_promo.Budget). qwen-uebertrag-1223 (q4): the rule decides for EVERY card against all slower ones -- ``pks`` {card: its verdict} --
        # not only for the 5090 against the 3080s: the order is 5090 > 3080 > V100a > V100b. ``pk`` = the 5090's
        pks: Dict[int, Any] = {}
        promo_c = None
        n_promo_max = 0
        host_u = next((i_ for i_, t_ in enumerate(tiers) if int(t_) == TIER_HOST), None)
        below_ = {u_: [int(tiers[s_]) for s_ in range(_K) if rank[s_] > rank[u_]] for u_ in range(_K)}
        if self.promo and any(below_.values()):
            promo_c = PM.counters_of(ex_)
            if promo_c is not None:
                PM._take_prompt(ex_, promo_c)      # nemochonk-1223: the first scan behind a prompt's last chunk already ranks by its routing
                promo_c = PM.rule_of(ex_, promo_c)
            if promo_c is not None and promo_c.looks.shape[0] >= L and promo_c.looks.shape[1] >= E:
                pks = {u_: PM.pick(promo_c, T, movable, int(tiers[u_]), b_, margin=None if u_ == host_u else getattr(promo_c, "LOW_MARGIN", None)) for u_, b_ in below_.items() if b_}
                n_even = PM.evenly(promo_c, pks, T, tiers, rank)      # nemochonk-1223: cards of one speed share a layer's exchanges by what they have to do
                if n_even:
                    STATS["promo_even"] = STATS.get("promo_even", 0) + n_even
                # k46i: Basalt's admission lives for its window -- spent by this scan's pick, promoted or not (expert_tier_lookup.cpp:836)
                n_adm = promo_c.consume_admitted() if promo_c.s.faithful else 0
                if n_adm:
                    STATS["promo_admissions"] = STATS.get("promo_admissions", 0) + n_adm
                # k46e: every layer whose rule
                # says promote may launch one exchange this scan (one exchange per layer at a time stays the executor's)
                n_promo_max = self._promo_budget.per_scan(L)
                STATS["promo_budget"] = int(n_promo_max)
            else:
                STATS["promo_no_counters"] = STATS.get("promo_no_counters", 0) + 1
        pk = pks.get(host_u) if host_u is not None else None
        n_promo = 0
        # nemochonk-1221 (k46): the lazy shortcut's test for every (layer, card) at once -- the same conditions the per-(layer, card) block below
        # tested with ~10 numpy calls each; the 5090 is left to the rule when it decides
        skip_cat = None
        # nemochonk-1221 (k46): the heat is read only when some card may act by it -- a card other than the 5090 under the rule with a cell the estimate
        # does not call "full, only the buffer row", or with a candidate below it in such a cell, in a layer the scan VISITS (k46f); the 5090 without the
        # rule; an exact scan. k46f: the decay prologue runs every scan either way (no time cadence)
        rams = self._rams(T, tiers, rank, est, pks)
        if H is None:
            H_, U_, how_ = self._scan_heat(ex_, L, E, est, pks or None, used_m, er, rank, len(tiers), (*pks, *rams), xl)
            if how_ == "fail":
                STATS["xchg_no_inputs"] = STATS.get("xchg_no_inputs", 0) + 1
                self._xchg_sig = None
                return 0
            if how_ == "read":
                H, U = H_, U_
            else:
                if est is not None:
                    # no card without the rule has anything to do in a layer the scan visits (_heat_needed_by_cards); q4: before, only its FULL layers were
                    # passed -- the slowest card with free rows and nothing below it cost a row list a layer and scan (the Qwen's V100b: 48)
                    skip_cat = np.ones((L, len(tiers)), np.int8)
                    for u_ in pks:
                        skip_cat[:, u_] = 0
        if est is not None and H is not None:
            try:
                skip_cat = self._lazy_prefilter(est, T, H, U, movable, er, rank, tiers, card_of, hyst, mg, z, gate_on, ex_, skip_u=(*pks, *rams))
                for u_ in rams:
                    skip_cat[:, u_] = 1
            except Exception as exc:  # noqa: BLE001 -- the per-(layer, card) block decides as before, named once
                skip_cat = None
                if not self.__dict__.get("_prefilter_said"):
                    self._prefilter_said = True
                    logger.warning("FORMHP-BUFSWAP lazy prefilter failed (%s: %s) -- the per-(layer, card) test decides", type(exc).__name__, exc)
        ph["est"] = (time.perf_counter() - t0) * 1e3 - ph["inputs"]
        self._host_wants = None if pk is None else np.where(np.asarray(pk.ok, bool)[:L], T[np.arange(L), np.maximum(0, np.asarray(pk.hot)[:L])].astype(np.int64), -1)      # (formhp_heat_order.direct)
        # formhp-422b-1222: RAM <-> card, before the exchange between cards (the layers it used are left out of this scan)
        if only is None:
            if own is not None:
                movable |= own
            rest = self.__dict__.get("_ram_breaks")
            try:
                launched += self._ram_exchange(T, SL, H, movable, res, order, tiers, cr, _launch_timed, xl, hyst, mg, z) if rest is None or not rest.rests() else 0
                if rest is not None and not rest.rests():
                    rest.well()
            except Exception as exc:  # noqa: BLE001 -- named: this scan gives nobody a row any more; while the step rests the exchange between the cards goes on
                rest = self.__dict__.setdefault("_ram_breaks", RF.Breaks())
                STATS["ram_exchange_errors"] = STATS.get("ram_exchange_errors", 0) + 1
                logger.error("FORMHP-RAM-EXCHANGE broke off, this scan ends here; %s: %s: %s", rest.broke(), type(exc).__name__, exc, exc_info=True)
                return self._cut_off(exc, ph, t0, c0, g0, n_fly, in_run)
            RF.send_all()                                            # (the copies go beside the rest of the scan)
            if own is not None:
                own &= movable
                movable ^= own
            self._ram_own = own
        if pk is not None and self._ram_on():
            LH.own_rows_only(pk, T, SL, res, self)
        # k46e: the layers where something can happen, from the arrays
        # at once -- under the rule the 5090's promotions (pk.ok) and its restore / free places (the estimate), every other card by the lazy test
        # (skip_cat 0 = the body decides); the loop below visits only those. Without an estimate (the exact scan) every layer, as before.
        act_l: Optional[np.ndarray] = None
        wait_, short_ = XB.rows_ahead(self, est, tiers, rank, order) if est is not None else (np.zeros((L, _K), bool),) * 2      # nemochonk-1223: more than one buffer row
        paired_ = HO.paired(self, L, tiers)         # (a pair with a V100 fills that card's buffer row and leaves it another one: nobody is sent away to make one)
        if paired_ is not None:
            wait_ = wait_ | paired_
        if skip_cat is not None:
            act = np.zeros(L, bool)
            for u_ in order:
                if u_ in pks:
                    act |= np.asarray(pks[u_].ok, bool)[:L]
                    if est is None:
                        act[:] = True
                    elif u_ == host_u:
                        act |= (est[:, u_] <= 0) | (est[:, u_] > BS.BUFFER_ROWS) | short_[:, u_]
                    else:
                        # q4: a partner card -- its restore (no unoccupied row while it holds experts) and its free places while something lies below it; a
                        # card that holds nothing in a layer has no row there at all and does nothing (k46d)
                        held_ = used_m[:, u_] > 0 if used_m is not None else np.ones(L, bool)
                        low_ = np.asarray(pks[u_].has_c, bool)[:L] | (T == TIER_CPU).any(axis=1)
                        act |= ((est[:, u_] <= 0) & held_ & ~wait_[:, u_]) | ((est[:, u_] > BS.BUFFER_ROWS) & low_) | (short_[:, u_] & held_)
                else:
                    act |= np.asarray(skip_cat[:, u_]) == 0
            if xl:
                act[np.fromiter((int(x) for x in xl if 0 <= int(x) < L), dtype=np.int64)] = False
            if only is not None:
                act &= only                            # (the others are decided)
            # the instruments of the cells the loop leaves out, counted at once as the loop counts them cell by cell: the lazy categories of the
            # other cards (2 = the hottest candidate below a full card is a CPU expert, 3 = the gain gate closed, 4 = below it) and the rule's held /
            # unadmitted full 5090 layers
            skipped_ = ~act
            if xl:
                skipped_[np.fromiter((int(x) for x in xl if 0 <= int(x) < L), dtype=np.int64)] = False
            if skipped_.any():
                n_lazy = 0
                for u_ in order:
                    if u_ in pks:
                        continue
                    col_ = np.asarray(skip_cat[:, u_])[skipped_]
                    n_lazy += int(np.count_nonzero(col_))
                    for k_, key_ in ((2, "xchg_cpu_hot_full"), (3, "xchg_gate_closed"), (4, "xchg_gate_below")):
                        c_ = int(np.count_nonzero(col_ == k_))
                        if c_:
                            STATS[key_] = STATS.get(key_, 0) + c_
                if pk is not None and est is not None and host_u is not None:
                    idle_ = skipped_ & (est[:, host_u] > 0) & (est[:, host_u] <= BS.BUFFER_ROWS) & ~np.asarray(pk.ok, bool)[:L]
                    hc_ = np.asarray(pk.has_c, bool)[:L]
                    STATS["promo_held"] = STATS.get("promo_held", 0) + int((idle_ & hc_).sum())
                    STATS["promo_unadmitted"] = STATS.get("promo_unadmitted", 0) + int((idle_ & ~hc_).sum())
                    n_lazy += int(idle_.sum())
                STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + n_lazy
            act_l = act
            STATS["xchg_layers_visited"] = STATS.get("xchg_layers_visited", 0) + int(act.sum())
        # k46g: the spare rows the rule's layers ask for -- the 5090's and the candidate's 3080's of
        # every visited layer -- in ONE native call (exactly the driver's spare rule); _promo_host asked _spare_rows twice per promotion
        sp_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
        if pks:
            prs: List[Tuple[int, int]] = []
            for l_ in (range(L) if act_l is None else np.flatnonzero(act_l).tolist()):
                if l_ in xl:
                    continue
                want: Set[int] = set()                    # (a card may be asked for as the one above and as the one below)
                for u_, pk_ in pks.items():
                    want.add(int(tiers[u_]))
                    if bool(pk_.has_c[l_]):
                        s_ = card_of.get(int(T[l_, int(pk_.hot[l_])]), -1)
                        if s_ >= 0 and int(tiers[s_]) != TIER_CPU:
                            want.add(int(tiers[s_]))
                prs.extend((int(l_), t_) for t_ in sorted(want))
            sp_map = self._spare_first_map(prs, T, SL)
            if sp_map:
                STATS["xchg_spare_native"] = STATS.get("xchg_spare_native", 0) + len(sp_map)
        n_many = 0
        done_l: Optional[np.ndarray] = None
        if XB.on() and pks and act_l is not None and est is not None and used_m is not None and n_promo_max >= L:
            _t_mn = time.perf_counter()
            try:                     # nemochonk-1223: every layer's plain exchange in one step; the loop keeps the layers with anything else to do
                done_l, n_many, more = XB.many(self, STATS, _Flight, _Load, T=T, SL=SL, tiers=tiers, order=order, pks=pks, sp=sp_map, est=est, used=used_m, wait=wait_, short=short_, act=act_l,
                                               movable=movable, card_of=card_of, skip_cat=skip_cat, res=res, t_end=t_end)
            except Exception as exc:  # noqa: BLE001 -- named, counted: this scan goes no further (what it posted stands in the flights), the next one asks again
                n_ = STATS["many_errors"] = STATS.get("many_errors", 0) + 1
                done_l, more = act_l, True
                if n_ <= 3 or n_ % 1024 == 0:
                    logger.warning("FORMHP-BUFSWAP every layer in one step failed (%d): %s: %s", n_, type(exc).__name__, exc)
            ph["launch"] += (time.perf_counter() - _t_mn) * 1e3
            ph["launches"] += n_many
        try:
            for l in ((l0 + i) % L for i in range(L)):
                if l in xl:
                    continue
                if act_l is not None and not bool(act_l[l]) or done_l is not None and bool(done_l[l]):
                    continue
                for u in order:
                    up_t = tiers[u]
                    cold_override = None
                    if wait_[l, u]:
                        continue
                    pk_u = pks.get(u)
                    if pk_u is not None:
                        got = None if short_[l, u] else self._promo_card(l, u, up_t, pk_u, promo_c, T, SL, res, movable, er, rank, tiers, card_of, cr, est, H, _launch_timed,
                                                                         ex_, n_promo < n_promo_max, sp=sp_map)
                        if got is not None:
                            n_l, more_l, stop_l = got
                            launched += n_l
                            n_promo += n_l
                            if more_l:
                                more = True
                            if n_l or stop_l:
                                break
                            continue
                        cold_override = int(pk_u.cold[l]) if bool(pk_u.has_h[l]) else None   # no unoccupied row: the restore below, with the rule's victim
                    elif skip_cat is not None:
                        k_ = int(skip_cat[l, u])
                        if k_:
                            if k_ == 2:
                                STATS["xchg_cpu_hot_full"] = STATS.get("xchg_cpu_hot_full", 0) + 1
                            elif k_ == 3:
                                STATS["xchg_gate_closed"] = STATS.get("xchg_gate_closed", 0) + 1
                            elif k_ == 4:
                                STATS["xchg_gate_below"] = STATS.get("xchg_gate_below", 0) + 1
                            STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
                            continue
                    if skip_cat is None and est is not None and 0 < int(est[l, u]) <= BS.BUFFER_ROWS:
                        low_ = movable[l] & (er[l] > rank[u])
                        on_ = movable[l] & (T[l] == up_t)
                        if not low_.any() or not on_.any():
                            STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
                            continue
                        h_h_ = float(H[l][low_].max())
                        h_c_ = float(H[l][on_].min())
                        if not h_h_ > h_c_ + max(hyst * h_c_, mg, z * (2.0 * max(h_c_, 0.0)) ** 0.5):
                            STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
                            continue                                   # the exact body would end at the same test (its ``continue``), a row list later
                        hot_ = int(np.where(low_, H[l], -np.inf).argmax())
                        s_ = card_of.get(int(T[l, hot_]), -1)
                        if s_ < 0:
                            # nemochonk-1219 (e16): the hottest candidate below this full card is a CPU expert -- the exact body ends at ``s < 0``
                            # (no exchange with the CPU tier), after the card's row list. Device 20.12.2026: xchg_cpu_hot_full=134739 in
                            # 3720 scans, 36 row lists a scan for nothing (both 3080s of every layer: below them lies only the CPU tier).
                            STATS["xchg_cpu_hot_full"] = STATS.get("xchg_cpu_hot_full", 0) + 1
                            STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
                            continue
                        if gate_on:
                            # nemochonk-1219 (e24): the exact body ends at the gain gate (a card <-> card exchange) -- without the card's row list
                            g_, _w = self._heat_gate(ex_, up_t, tiers[s_])
                            cold_ = int(np.where(on_, H[l], np.inf).argmin())
                            if g_ is None or float(U[l, hot_]) - float(U[l, cold_]) < g_:
                                STATS["xchg_gate_closed" if g_ is None else "xchg_gate_below"] = \
                                    STATS.get("xchg_gate_closed" if g_ is None else "xchg_gate_below", 0) + 1
                                STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
                                continue
                    ph["lists"] += 1
                    spare_u = self._spare_rows(l, up_t, T, SL, res, keep_buffer=False)
                    if up_t == TIER_HOST and self._host_full:
                        spare_u = spare_u[:BS.BUFFER_ROWS]
                    if spare_u and pk_u is not None and not short_[l, u]:
                        # qwen-uebertrag-1223: the estimate said "no unoccupied row", the tables have one: the rule decides after all, without the estimate -- the rest of this
                        # body ranks by the heat, which a scan under the rule did not read (device 23.12.: "TypeError: 'NoneType' object is not subscriptable", the scan lost)
                        STATS["promo_est_low"] = STATS.get("promo_est_low", 0) + 1
                        got = self._promo_card(l, u, up_t, pk_u, promo_c, T, SL, res, movable, er, rank, tiers, card_of, cr, None, H, _launch_timed,
                                               ex_, n_promo < n_promo_max)
                        n_l, more_l, stop_l = got if got is not None else (0, False, False)
                        launched += n_l
                        n_promo += n_l
                        more = more or more_l
                        if n_l or stop_l:
                            break
                        continue
                    if not spare_u or bool(short_[l, u]):
                        # the card has NO unoccupied row (the KV machine packs the 5090 full: a growth step, the hand-back's fill): nothing can come up and nothing can be
                        # exchanged until it has its buffer row again -- its coldest expert goes DOWN to the fastest slower card with a spare row (a free place first)
                        on_u = movable[l] & (T[l] == up_t)
                        if not on_u.any():
                            continue
                        cold = int(cold_override) if cold_override is not None and bool(on_u[int(cold_override)]) \
                            else int(np.where(on_u, H[l] if H is not None else promo_c.looks[l].astype(np.float64), np.inf).argmin())   # (no heat read: the rule's looks)
                        tgt: Optional[Tuple[int, int]] = None
                        for v in order:
                            if rank[v] <= rank[u]:
                                continue
                            sp_v = self._spare_rows(l, tiers[v], T, SL, res, keep_buffer=False)
                            if len(sp_v) > BS.BUFFER_ROWS:
                                tgt = (v, int(sp_v[0]))
                                break
                            if sp_v and tgt is None:
                                tgt = (v, int(sp_v[0]))
                        if tgt is None:
                            # nemochonk-1220 (r2a): no slower card has a row -- the coldest expert goes DOWN to its OWN standby CPU row when that row holds
                            # its bytes (zero-copy: the flip at the next boundary moves no byte); the card has its buffer row again, the exchange fills it
                            # (the move without a buffer row, PLAN nemochonk-flash-1220 §6). Device 20.12.2026 (1-Mio. operation c20bfdd17a):
                            # "xchg_no_buffer=18984 ... cells_no_row=140/140" -- not one move in 40 minutes.
                            dem = self._demote_target(l, cold, tiers[u])
                            if dem is not None:
                                if self._pending([(l, cold)]):
                                    STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1
                                    continue
                                f = self._launch_demote(l, cold, tiers[u], int(SL[l, cold]), dem)
                                self.flights.append(f)
                                launched += 1
                                STATS["xchg_demotes"] = STATS.get("xchg_demotes", 0) + 1
                                break
                            STATS["xchg_demote_no_standby"] = STATS.get("xchg_demote_no_standby", 0) + 1
                            # nemochonk-1219 (e11): the card is full and no slower card has a spare row -- nothing can land here.
                            # Counted, so the case is in the FORMHP-BUFSWAP line (device 19.12.2026: 1855 scans without a launch,
                            # no field said why)
                            STATS["xchg_no_buffer"] = STATS.get("xchg_no_buffer", 0) + 1
                            self._no_buffer_at(l, up_t)                # (e18a) this card: full, and no slower card has a row
                            continue
                        moves = [BS.Move(l, cold, u, int(SL[l, cold]), tgt[0], tgt[1])]
                        if self._pending([(l, cold)]):
                            STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1   # (e19) its read ends as an event
                            continue
                        f = _launch_timed(BS.Group(layer=l, moves=moves, heat=float(H[l, cold]) if H is not None else float(promo_c.looks[l, cold]) if promo_c is not None else 0.0), tiers, cr)
                        if f is None:
                            more = True
                            break
                        f.xchg = True
                        self.flights.append(f)
                        launched += 1
                        STATS["xchg_buffer_restores"] = STATS.get("xchg_buffer_restores", 0) + 1
                        for tr_, l_, r_ in f.rows:
                            res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
                        break
                    low = movable[l] & (er[l] > rank[u])
                    if not low.any():
                        continue
                    if H is None:
                        # nemochonk-1221 (k48; 20c16fc6a9, 9f22f5027f, a8a55e3a10: "TypeError: 'NoneType' object is not
                        # subscriptable" HERE at every lend GROW, traceback exchange_now <- after_launch): the scan skipped the heat read (the rule's
                        # estimate said no card acts by it) and the body runs anyway -- a GROW gave the 5090 free places the estimate had not seen. The body
                        # reads the heat now, once a scan; without it the cell is passed by name
                        got_h = self._xchg_heat(ex_, L, E)
                        if got_h is None:
                            STATS["xchg_heat_late_fail"] = STATS.get("xchg_heat_late_fail", 0) + 1
                            continue
                        H, U = got_h
                        STATS["xchg_heat_late_reads"] = STATS.get("xchg_heat_late_reads", 0) + 1
                    hl = np.where(low, H[l], -np.inf)
                    hot = int(hl.argmax())
                    s = card_of.get(int(T[l, hot]), -1)
                    if len(spare_u) > BS.BUFFER_ROWS:
                        # free places on the faster card (after a hand-back the 5090 has tens of them per layer): the hottest experts of the slower ranks come up, ALL the
                        # places at once -- one load each, no buffer row, no partner move (7.2 step 13: one per layer and scan left the returned 5090 rows empty for rounds)
                        n_up = 0
                        stop = False
                        for row_u in spare_u[:len(spare_u) - BS.BUFFER_ROWS]:
                            hot = int(hl.argmax())
                            while np.isfinite(hl[hot]):
                                if self._pending([(l, hot)]):
                                    # (e19) its record is being read: the read's end is an event, no launch / no ring question now
                                    STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1
                                elif gate_on and card_of.get(int(T[l, hot]), -1) >= 0:
                                    # nemochonk-1219 (e24): a CARD expert comes up into a free row only when its long usage repays the pair
                                    # cost (the gate's gap; a free row has no victim); a CPU expert always (CPU -> card is not gated)
                                    g_, _w = self._heat_gate(ex_, up_t, tiers[card_of[int(T[l, hot])]])
                                    if g_ is not None and float(U[l, hot]) >= g_:
                                        break
                                    STATS["xchg_gate_closed" if g_ is None else "xchg_gate_below"] = \
                                        STATS.get("xchg_gate_closed" if g_ is None else "xchg_gate_below", 0) + 1
                                else:
                                    break
                                hl[hot] = -np.inf
                                hot = int(hl.argmax())
                            if not np.isfinite(hl[hot]):
                                break
                            s = card_of.get(int(T[l, hot]), -1)
                            f = _launch_timed(BS.Group(layer=l, moves=[BS.Move(l, hot, s, int(SL[l, hot]) if s >= 0 else BS.NO_ROW, u, int(row_u))], heat=float(hl[hot])), tiers, cr)
                            if f is None:
                                more = True
                                stop = True
                                break
                            self.flights.append(f)
                            launched += 1
                            n_up += 1
                            hl[hot] = -np.inf
                            movable[l, hot] = False
                            for tr_, l_, r_ in f.rows:
                                res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
                            if t_end is not None and time.perf_counter() > t_end:
                                more = True
                                stop = True
                                break
                        if n_up:
                            STATS["xchg_up_free"] = STATS.get("xchg_up_free", 0) + n_up
                        if n_up or stop:
                            break
                        continue
                    else:                                              # the card is full: an exchange with its coldest
                        on_u = movable[l] & (T[l] == up_t)
                        if s < 0 or not on_u.any():
                            if s < 0 and on_u.any():
                                # nemochonk-1219 (e11), an instrument: the hottest expert below this FULL card is a CPU expert -- no exchange (the CPU
                                # is never a load target), the card is passed for this layer and scan
                                STATS["xchg_cpu_hot_full"] = STATS.get("xchg_cpu_hot_full", 0) + 1
                            continue
                        hc = np.where(on_u, H[l], np.inf)
                        cold = int(hc.argmin())
                        h_c, h_h = float(hc[cold]), float(hl[hot])
                        if not h_h > h_c + max(hyst * h_c, mg, z * (2.0 * max(h_c, 0.0)) ** 0.5):
                            continue
                        if gate_on:
                            # nemochonk-1219 (e24): the gain gate -- the LONG usage difference must repay the pair cost (the tuner's gap) ...
                            g_, _w = self._heat_gate(ex_, up_t, tiers[s])
                            if g_ is None or float(U[l, hot]) - float(U[l, cold]) < g_:
                                STATS["xchg_gate_closed" if g_ is None else "xchg_gate_below"] = \
                                    STATS.get("xchg_gate_closed" if g_ is None else "xchg_gate_below", 0) + 1
                                continue
                            # ... and the cold one leaves only when its own last promotion has paid (the cascade's ping-pong signature,
                            # ``CascadeExecutor.reversing_fn``: lookups since that move below half its route's gap)
                            try:
                                if self._rev_fn(ex_, l)(cold, -1):
                                    STATS["xchg_gate_pingpong"] = STATS.get("xchg_gate_pingpong", 0) + 1
                                    continue
                            except Exception:  # noqa: BLE001 -- a stand-in executor without the books: the gap decided
                                pass
                            STATS["xchg_gate_passed"] = STATS.get("xchg_gate_passed", 0) + 1
                        spare_s = self._spare_rows(l, tiers[s], T, SL, res, keep_buffer=False)
                        if not spare_s:
                            STATS["xchg_no_buffer"] = STATS.get("xchg_no_buffer", 0) + 1   # nemochonk-1219 (e11): the card the hot expert leaves has no unoccupied row for the cold one
                            self._no_buffer_at(l, tiers[s])            # (e18a) the SLOWER card is the one without a row
                            continue
                        moves = [BS.Move(l, hot, s, int(SL[l, hot]), u, int(spare_u[0])), BS.Move(l, cold, u, int(SL[l, cold]), s, int(spare_s[0]))]
                        if self._pending([(l, hot), (l, cold)]):
                            STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1   # (e19) its reads end as events
                            continue
                    f = _launch_timed(BS.Group(layer=l, moves=moves, heat=float(hl[hot])), tiers, cr)
                    if f is None:
                        more = True                                   # a lane is full / a record is not in the ring yet: this layer at the next boundary
                        break
                    f.xchg = True
                    self.flights.append(f)
                    launched += 1
                    for tr_, l_, r_ in f.rows:
                        res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
                    break                                              # one exchange per layer at a time
                if (t_end is not None and time.perf_counter() > t_end or self._round_over(launched)) and (l + 1) % L != l0:
                    more = True                                        # this boundary's share of the scheduler thread is used: the rest in 2 ms (the self wake)
                    STATS["xchg_budget_stops"] = STATS.get("xchg_budget_stops", 0) + 1
                    l_stop = l
                    break
        finally:
            self._res_memo = None
            if l_stop is not None:
                self._xchg_l0 = (int(l_stop) + 1) % max(1, L)          # the next scan goes on behind the layer this one ended at
        return self._xchg_over(ph, t0, c0, g0, sig, launched, n_many + n_plan, more or more_plan, in_run)

    def _cut_off(self, exc: BaseException, ph: Dict[str, Any], t0: float, c0: float, g0: Any, had: int, in_run: bool) -> int:
        """A scan that ``exc`` has ended: what it has sent out by then goes on, everything else is decided anew by the next one (no signature: it does not wait for a heat or a table that has changed). -> how many set out."""
        self._nobody_lost(exc)
        return self._xchg_over(ph, t0, c0, g0, None, max(0, len(self.flights) - had), 0, True, in_run)

    def _xchg_over(self, ph: Dict[str, Any], t0: float, c0: float, g0: Any, sig: Any, launched: int, n_many: int, more: bool, in_run: bool) -> int:
        """The books of a scan that is over. -> what it launched."""
        self._xchg_sig, self._xchg_more = sig, more
        # nemochonk-1220 (v18d): the GC books INSIDE the scan's clock, with their own phase time -- v18 called them after ``ms`` was taken,
        # so their 76-84 ms a tick on K3' 33b6b8822f stood in no scan time and no SLOW-SCAN line
        _t_bk = time.perf_counter()
        _gc_scan_books(ph, g0)                         # nemochonk-1220 (v18): the GC time inside this scan + the process's GC clock in the FORMHP-BUFSWAP line
        ph["books"] = (time.perf_counter() - _t_bk) * 1e3
        ms = (time.perf_counter() - t0) * 1e3
        self._fg_s += float(ph["launch"]) / 1e3        # (e24) the moves' own cost on this thread (their launches, a ring miss included) -> the tuner's pair cost
        self._promo_budget.note(float(ph["launch"]), int(ph["launches"]))   # nemochonk-1221 (k46): the measured launch of the promotion budget
        STATS["xchg_decide_ms_sum"] = round(float(STATS.get("xchg_decide_ms_sum", 0.0)) + max(0.0, ms - float(ph["launch"])), 1)   # the scan without its launches
        STATS["xchg_decide_ms_max"] = max(float(STATS.get("xchg_decide_ms_max", 0.0) or 0.0), max(0.0, ms - float(ph["launch"])))
        STATS["xchg_scans"] = STATS.get("xchg_scans", 0) + 1
        STATS["xchg_scan_ms_max"] = max(float(STATS.get("xchg_scan_ms_max", 0.0) or 0.0), ms)
        STATS["xchg_scan_ms_sum"] = round(float(STATS.get("xchg_scan_ms_sum", 0.0)) + ms, 1)       # formhp-xchg-clock-1120: the scans' whole time on the scheduler thread
        STATS["xchg_inputs_ms_sum"] = round(float(STATS.get("xchg_inputs_ms_sum", 0.0)) + float(ph["inputs"]), 1)
        STATS["xchg_launch_ms_sum"] = round(float(STATS.get("xchg_launch_ms_sum", 0.0)) + float(ph["launch"]), 1)
        STATS["xchg_row_lists"] = STATS.get("xchg_row_lists", 0) + int(ph["lists"])
        STATS["xchg_launch_calls"] = STATS.get("xchg_launch_calls", 0) + int(ph["launches"])   # (e19a)
        for k_, v_ in (("xchg_scan_cpu_ms_sum", (time.thread_time() - c0) * 1e3), ("xchg_launch_cpu_ms_sum", float(ph["launch_cpu"]))):       # (what is missing to the sums above it waited)
            STATS[k_] = round(float(STATS.get(k_, 0.0)) + v_, 3)
        STATS["xchg_books_ms_sum"] = round(float(STATS.get("xchg_books_ms_sum", 0.0)) + float(ph["books"]), 1)   # (v18d) the books' share of the scans
        if ms >= SLOW_SCAN_MS:
            self._slow_scan(ms, (time.thread_time() - c0) * 1e3, ph, launched, more)
        if launched:
            STATS["xchg_launched"] = STATS.get("xchg_launched", 0) + launched
            STATS["groups"] += launched
        if in_run:
            self._run_scan_s = 0.8 * float(self.__dict__.get("_run_scan_s", ms / 1e3)) + 0.2 * ms / 1e3
        return launched + n_many

    #: nemochonk-1221 (k46): the scan's capacities [L, cards] are read again after this many seconds or when the driver's capacity table (its size and sum),
    #: its peer bounds, the 5090's mapped prefix, the spare generation or the capacity function itself change; a stale value only steers the lazy shortcut
    #: -- the exact spare rule decides every launch, and every XCHG_EXACT_EVERY-th scan runs without the shortcut
    CAP_MEMO_S = 0.25

    def _caps_now(self, drv: Any, L: int, tiers: Sequence[int]) -> Optional[np.ndarray]:
        """nemochonk-1221 (k46): ``drv._cap(l, tier)`` for every layer and card, memoized for :data:`CAP_MEMO_S` (None: the driver has no ``_cap``)."""
        cap_fn = getattr(drv, "_cap", None)
        if cap_fn is None:
            return None
        caps_d = drv.__dict__.get("_caps") if hasattr(drv, "__dict__") else None
        try:
            fp = (len(caps_d), int(sum(caps_d.values()))) if isinstance(caps_d, dict) else None
        except Exception:  # noqa: BLE001
            fp = None
        sb = getattr(drv, "slot_bound", None)
        try:
            sb0 = int(sb(0)) if callable(sb) else None
        except Exception:  # noqa: BLE001
            sb0 = None
        key = (tuple(int(t) for t in tiers), int(L), int(getattr(drv, "_spare_gen", 0) or 0), id(getattr(cap_fn, "__func__", cap_fn)), fp,
               id(drv.__dict__.get("_peer_bound")) if hasattr(drv, "__dict__") else None, sb0)
        now = time.monotonic()
        m = self._cap_memo.get(key[0])                   # one a list of cards: the exchange between them and the one with the RAM (its V100s) ask in turn
        if m is not None and m[0] == key and now - m[1] < self.CAP_MEMO_S:
            return m[2]
        capm = np.array([[int(cap_fn(l_, tr_)) for tr_ in tiers] for l_ in range(int(L))], np.int64).reshape(int(L), len(tiers))
        self._cap_memo[key[0]] = (key, now, capm)
        return capm

    @staticmethod
    def _pair_cost(ex_: Any) -> Tuple[Optional[float], str]:
        """nemochonk-1221 (k46): the tuner's pair cost (value s, source) -- (None, '') without a tuner."""
        try:
            tv = ex_.tuner.swap_cost()
            return float(tv.value), str(tv.source)
        except Exception:  # noqa: BLE001
            return None, ""

    @staticmethod
    def _t_round(ex_: Any) -> Tuple[Optional[float], str]:
        """The tuner's round time (value, source) -- (None, '') without a tuner."""
        try:
            tv = ex_.tuner.t_round()
            return float(tv.value), str(tv.source)
        except Exception:  # noqa: BLE001
            return None, ""

    def _rams(self, T: np.ndarray, tiers: Sequence[int], rank: Sequence[int], est: Optional[np.ndarray], pks: Mapping[int, Any]) -> Tuple[int, ...]:
        """The cards of the scan that have nothing to do in it but with the host's RAM, and that is done (:meth:`_ram_exchange`): no slower card in the chain, no free place beyond the buffer row in any layer. By the
        long heat they were asked all the same, layer by layer -- for a CPU expert, whom that step brings by its own rank, and for a home of the coldest one, which it finds. On a model whose experts live in RAM that was
        every full 3080 in every scan."""
        if est is None or not self._ram_on() or not bool((T == TIER_CPU).any()):
            return ()
        return tuple(u for u in range(len(tiers)) if u not in pks and int(tiers[u]) != TIER_HOST and not any(rank[s] > rank[u] for s in range(len(tiers))) and not bool((est[:, u] > BS.BUFFER_ROWS).any()))

    def _lazy_prefilter(self, est: np.ndarray, T: np.ndarray, H: np.ndarray, U: np.ndarray, movable: np.ndarray, er: np.ndarray, rank: Sequence[int],
                        tiers: Sequence[int], card_of: Mapping[int, int], hyst: float, mg: float, z: float, gate_on: bool, ex_: Any,
                        skip_u: Any = None) -> np.ndarray:
        """nemochonk-1221 (k46): the lazy shortcut of :meth:`exchange_now` for every (layer, card) at once -> int8 [L, cards]: 0 = the body decides,
        1 = nothing to exchange (no candidate / no resident / below the thresholds), 2 = the hottest candidate is a CPU expert, 3 = the gain gate is
        closed, 4 = the gain is below the gate's gap -- the categories the per-(layer, card) block counted. Only cells whose estimate says "full, only
        the buffer row" (0 < est <= BUFFER_ROWS) are judged; ``skip_u`` (the cards under Basalt's rule: one index or several) are left to the body."""
        L = int(T.shape[0])
        out = np.zeros((L, len(tiers)), np.int8)
        code_to_idx = {int(t): i for t, i in card_of.items()}
        ruled = _cards(skip_u)
        for u in range(len(tiers)):
            if u in ruled:
                continue
            lazy = (est[:, u] > 0) & (est[:, u] <= BS.BUFFER_ROWS)
            if not lazy.any():
                continue
            ls = np.flatnonzero(lazy)                     # only the layers the shortcut judges, and of those only the ones with a candidate below
            low = movable[ls] & (er[ls] > rank[u])
            any_low = low.any(axis=1)
            out[ls[~any_low], u] = 1
            if not any_low.any():
                continue
            ls, low = ls[any_low], low[any_low]
            on = movable[ls] & (T[ls] == tiers[u])
            Hs = H[ls]
            ar = np.arange(ls.size)
            hl = np.where(low, Hs, -np.inf)
            hot = hl.argmax(axis=1)
            hc = np.where(on, Hs, np.inf)
            cold = hc.argmin(axis=1)
            h_h, h_c = hl[ar, hot], hc[ar, cold]
            with np.errstate(invalid="ignore", over="ignore"):
                fin = np.isfinite(h_c)
                need = np.maximum(np.maximum(hyst * np.where(fin, h_c, 0.0), mg), z * np.sqrt(2.0 * np.where(fin, np.maximum(h_c, 0.0), 0.0)))
                crit = on.any(axis=1) & (h_h > h_c + need)
            out[ls[~crit], u] = 1
            if not crit.any():
                continue
            ls, hot, cold = ls[crit], hot[crit], cold[crit]
            src = np.array([code_to_idx.get(int(t), -1) for t in T[ls, hot]], np.int64)
            out[ls[src < 0], u] = 2
            if gate_on:
                for s_ in sorted(set(int(x) for x in src[src >= 0])):
                    g_, _w = self._heat_gate(ex_, tiers[u], tiers[s_])
                    sel = src == s_
                    if g_ is None:
                        out[ls[sel], u] = 3
                    else:
                        below = sel & ((U[ls, hot] - U[ls, cold]) < g_)
                        out[ls[below], u] = 4
        return out

    def _scan_heat(self, ex_: Any, L: int, E: int, est: Optional[np.ndarray], pk: Any, used_m: Optional[np.ndarray], er: np.ndarray, rank: Sequence[int],
                   n_cards: int, host_u: Any, xl: Set[int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        """The scan's heat -> (H, U, "read") when some card may act by it in a layer the scan visits (:meth:`_heat_needed_by_cards`; always without the
        estimate or the rule), (None, None, "skip") else, (None, None, "fail") when the executor's heat cannot be read. nemochonk-1221 (k46f):
        the decay prologue runs in BOTH cases -- the usage memory decays and the tuner takes its block every scan;
        k46 ran it only with a read and at least every HEAT_REFRESH_S (0.25 s). ``host_u``: the card(s) under the rule, ``pk``: its verdicts (None: none)."""
        need = est is None or pk is None
        if not need:
            need = self._heat_needed_by_cards(est, used_m, er, rank, n_cards, host_u, L, xl)
        if need:
            got = self._xchg_heat(ex_, L, E)
            if got is None:
                return None, None, "fail"
            STATS["xchg_heat_reads"] = STATS.get("xchg_heat_reads", 0) + 1
            return got[0], got[1], "read"
        STATS["xchg_heat_skips"] = STATS.get("xchg_heat_skips", 0) + 1
        try:
            self._heat_prologue(ex_)
        except Exception:  # noqa: BLE001 -- a stand-in executor: no prologue
            pass
        return None, None, "skip"

    def _rows_now(self, T: np.ndarray, SL: np.ndarray, codes: Sequence[int]) -> Optional[Tuple[np.ndarray, List[int]]]:
        """ds41-1229: (formhp_promo.RowsNow.look's [5, L, cards], the columns of ``codes`` in it): the free rows of every layer and card in ONE native look, by the driver's spare rule
        (CascadeSwapDriver._spares, ``taken`` empty): inside the card's rows, nobody lives there, nobody is on his way to it (:meth:`reserved`, the scan's own book while one runs), nobody has locked it.
        Before, a scan counted homes and reservations in four forms and made a list of rows for every pair of layer and card it asked about.

        Looked once and kept until somebody sets out (the scan's book has a row more, or is another one), the tables change or the next boundary begins (:meth:`_forget_rows`).
        HOW MANY rows a card has is :meth:`_caps_now`'s memory, a quarter of a second old at the most: enough to see where something can happen. Whoever sends an expert into a row asks that layer's
        now (:meth:`_spare_first_map`, formhp_lent_heat.step): a row the K/V has taken since is no memory any more.
        None = another driver's rule, a tier of the RAM, no library: asked cell by cell, as before."""
        drv, SC = self.drv, sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        if SC is None or getattr(type(drv), "_spares", None) is not getattr(getattr(SC, "CascadeSwapDriver", None), "_spares", None):
            return None
        try:
            res = self.reserved()
            key = (getattr(res, "book", res), T, SL)
            n = (int(getattr(drv.executor.tables, "gen", 0) or 0), sum(map(len, res.values())))
            kept = self.__dict__.get("_rows_kept")
            if kept is None or kept[1] != n or not all(a is b for a, b in zip(kept[0], key)):
                kept = self._rows_kept = (key, n, *self._look_at_rows(drv, T, SL, res))
            return None if kept[3] is None else (kept[3], [kept[2][int(t)] for t in codes])
        except Exception:  # noqa: BLE001 -- the spare rule is asked cell by cell, as before
            return None

    def _forget_rows(self) -> None:
        self._rows_kept = None

    def _look_at_rows(self, drv: Any, T: np.ndarray, SL: np.ndarray, res: Mapping[Tuple[int, int], Set[int]]) -> Tuple[Dict[int, int], Optional[np.ndarray], Optional[np.ndarray]]:
        """({a card's tier: its column}, the look at all of the driver's cards, how many rows it took them to have [L, cards])."""
        seats, lent, x = getattr(drv, "seat_of_tier", None) or {}, int(drv._lent_tier_code()), self.__dict__.get("_rows_x")
        if x is None or x.lent != lent or len(x.at) != 1 + len(seats) - (TIER_HOST in seats) or any(t not in x.at for t in seats):
            x = self._rows_x = PM.RowsNow([TIER_HOST] + sorted(int(t) for t in seats if int(t) != TIER_HOST), lent)
        at, U, L = x.at, x.U, int(T.shape[0])
        cap = self._caps_now(drv, L, x.codes)
        if cap is None:
            return at, None, None
        cell, row = self._rows_left_out(at, U, L, res)
        lend = LH.lend_now()
        return at, x.look(T, SL, cap, None if lend is None else LH.rows_of(lend, L)[0], cell, row), cap

    def _rows_left_out(self, at: Mapping[int, int], U: int, L: int, res: Mapping[Tuple[int, int], Set[int]]) -> Tuple[List[int], List[int]]:
        """The rows of the cards ``at`` {tier: column} that are nobody's home and not free all the same, each with its cell (layer * ``U`` + column): reserved, quarantined, refused, locked."""
        drv, SC = self.drv, sys.modules["flliper.srt.layers.moe.formhp_swap_cascade"]
        cell: List[int] = []
        row: List[int] = []
        books = [res]
        nack, quar = getattr(drv, "_nackq", None), getattr(drv, "_slotq", None)
        if nack:
            books.append({(t_, l_): r_ for (l_, t_), r_ in nack.items()})
        if quar and SC.slot_quarantine_on():
            books.append({(t_, l_): r_ for (l_, t_), r_ in quar.items()})
        fx = getattr(sys.modules.get("flliper.srt.formhp_kv_elastic"), "host_places_barred", None)
        if fx is not None:
            books.append({(TIER_HOST, l_): r_ for l_ in range(L) for r_ in (fx(l_),) if r_})
        for book in books:
            for (t_, l_), rows_ in book.items():
                i = at.get(t_)
                if i is not None and 0 <= l_ < L:
                    for r_ in rows_:
                        cell.append(l_ * U + i)
                        row.append(r_)
        return cell, row

    def _spare_first_map(self, pairs: Sequence[Tuple[int, int]], T: np.ndarray, SL: np.ndarray) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """k46g: {(layer, tier): (first spare row, spare rows)} -- CascadeSwapDriver._spares' card branch with ``taken`` empty (what _spare_rows asks)
        for ``pairs`` in ONE native call: the homes of the card's cells (LENT cells on the 5090 too), the quarantined / NACKed slots, the rows a flight
        reserved (the scan's book), the fill gate's locked 5090 slots, the card's rows. {} = not this driver's rule (a stand-in / an override), a CPU
        tier, no native library -- _spare_rows decides as before."""
        import sys as _sys

        drv = self.drv
        SC = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        if not pairs or SC is None or getattr(type(drv), "_spares", None) is not getattr(getattr(SC, "CascadeSwapDriver", None), "_spares", None):
            return {}
        codes = sorted({int(t) for _l, t in pairs})
        now = self._rows_now(T, SL, codes)
        if now is not None:                                  # (ds41-1229: every layer and card at once costs less than a list of what one pair of them leaves out)
            at = dict(zip(codes, now[1]))
            l_a, u_a = [int(l_) for l_, _t in pairs], [at[int(t_)] for _l, t_ in pairs]
            if self._rows_kept[4][l_a, u_a].tolist() != [int(drv._cap(int(l_), int(t_))) for l_, t_ in pairs]:
                self._cap_memo.clear()                       # (a layer has other rows than when they were counted: counted anew)
                self._forget_rows()
                now = self._rows_now(T, SL, codes)
        if now is not None:
            return dict(zip(((int(l_), int(t_)) for l_, t_ in pairs), zip(now[0][PM.RowsNow.FIRST][l_a, u_a].tolist(), now[0][PM.RowsNow.FREE][l_a, u_a].tolist())))
        try:
            lent_c = int(drv._lent_tier_code())
            KE = _sys.modules.get("flliper.srt.formhp_kv_elastic")
            fx = getattr(KE, "host_places_barred", None) if KE is not None else None
            q_on = bool(SC.slot_quarantine_on())
            slotq = getattr(drv, "_slotq", None) or {}
            nackq = getattr(drv, "_nackq", None) or {}
            bx = drv.__dict__.get("_bufswap")
            rsv = bx.reserved() if bx is not None else {}
            layers: List[int] = []
            codes: List[int] = []
            lents: List[int] = []
            caps: List[int] = []
            excl: List[List[int]] = []
            for l_, tr_ in pairs:
                l_, tr_ = int(l_), int(tr_)
                if tr_ == TIER_CPU:
                    return {}
                ex = [int(x) for x in nackq.get((l_, tr_), ())]
                if slotq and q_on:
                    ex.extend(int(x) for x in slotq.get((l_, tr_), ()))
                ex.extend(int(x) for x in rsv.get((tr_, l_), ()))
                if tr_ == TIER_HOST and fx is not None:
                    ex.extend(int(x) for x in fx(l_))
                layers.append(l_)
                codes.append(tr_)
                lents.append(lent_c if tr_ in (TIER_HOST, TIER_CPU) else PM.NO_LENT)
                caps.append(int(drv._cap(l_, tr_)))
                excl.append(ex)
            got = PM.spare_first_native(T, SL, layers, codes, lents, caps, excl)
        except Exception:  # noqa: BLE001 -- the spare rule decides per call as before
            return {}
        if got is None:
            return {}
        first, count = got
        return {(layers[i], codes[i]): (int(first[i]), int(count[i])) for i in range(len(layers))}

    def _spare_rows_from(self, sp: Optional[Mapping[Tuple[int, int], Tuple[int, int]]], l: int, tier: int, T: np.ndarray, SL: np.ndarray,
                         res: Dict[Tuple[int, int], Set[int]], first_only: bool = False) -> List[int]:
        """``_spare_rows(l, tier, keep_buffer=False)`` from the scan's native map where it holds the answer: no row, the one row, or (``first_only``)
        the first of several; else the rule itself (several rows: the free places need the whole list)."""
        got = sp.get((int(l), int(tier))) if sp else None
        if got is not None:
            f_, n_ = got
            if n_ <= 0:
                return []
            if n_ == 1 or first_only:
                return [int(f_)]
        return self._spare_rows(l, tier, T, SL, res, keep_buffer=False)

    @staticmethod
    def _heat_needed_by_cards(est: np.ndarray, used_m: Optional[np.ndarray], er: np.ndarray, rank: Sequence[int], n_cards: int, host_u: Any,
                              L: int, xl: Set[int]) -> bool:
        """nemochonk-1221 (k46): True when a card other than those under Basalt's rule (``host_u``: one index or several) may act by the heat in a layer the scan VISITS -- full with a
        candidate below, free places with a candidate below, or no unoccupied row while it holds experts (the restore); an empty card without a row
        does nothing (k46d, device 21.12.: xchg_heat_reads = xchg_scans from the empty V100 cards' estimate 0).
        k46f (device 4f62aa210a 21.12.: xchg_heat_reads=1204 of xchg_scans=1319): a layer with an exchange in flight (``xl``) is never visited
        -- the 3080 row its victim goes to is reserved there, so the estimate said "no unoccupied row" in nearly every scan and read the heat (the decay
        prologue, the fresh blend, the lazy prefilter) for a restore the loop skips."""
        ruled = _cards(host_u)
        if all(u_ in ruled for u_ in range(int(n_cards))):
            return False
        nr = int(er.max()) + 2 if er.size else 2
        rc = np.bincount((np.arange(L, dtype=np.int64)[:, None] * nr + er).reshape(-1), minlength=L * nr).reshape(L, nr)
        below = np.cumsum(rc[:, ::-1], axis=1)[:, ::-1]           # below[l, r] = experts of rank >= r in layer l
        vis = np.ones(L, bool)
        if xl:
            vis[[int(x) for x in xl if 0 <= int(x) < L]] = False
        for u_ in range(int(n_cards)):
            if u_ in ruled:
                continue
            lz_ = (est[:, u_] > 0) & (est[:, u_] <= BS.BUFFER_ROWS)
            r1 = min(int(rank[u_]) + 1, nr - 1)
            held_ = used_m[:, u_] > 0 if used_m is not None else np.ones(L, bool)
            free_ = est[:, u_] > BS.BUFFER_ROWS
            norow_ = (est[:, u_] <= 0) & held_
            if bool(((lz_ | free_) & (below[:, r1] > 0) & vis).any()) or bool((norow_ & vis).any()):
                return True
        return False

    def _promo_card(self, l: int, u: int, up_t: int, pk: Any, c: Any, T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]],
                    movable: np.ndarray, er: np.ndarray, rank: Sequence[int], tiers: Sequence[int], card_of: Mapping[int, int], cr: np.ndarray,
                    est: Optional[np.ndarray], H: Optional[np.ndarray], launch: Callable[..., Optional[_Flight]], ex_: Any,
                    budget_left: bool, sp: Optional[Mapping[Tuple[int, int], Tuple[int, int]]] = None) -> Optional[Tuple[int, bool, bool]]:
        """nemochonk-1221 (k46): layer ``l`` of card ``u`` under Basalt's rule (formhp_promo) -> (launched, more, stop), or None when the card has NO
        unoccupied row in the layer (the body's restore runs then, with the rule's victim). A full card exchanges the rule's candidate with the rule's
        victim (the victim goes into the row the candidate leaves on its slower card); free places take admitted experts by their looks (a CPU expert
        always, CPU -> card is not gated). Pingpong (the cascade's reversal signature) is COUNTED, not gated -- Basalt's margin and halvings are the
        rule's guard. qwen-uebertrag-1223 (q4): any card, not only the 5090; ``promo_held`` / ``promo_unadmitted`` keep counting the 5090's layers."""
        host_ = int(up_t) == TIER_HOST
        held_key = ("promo_held" if bool(pk.has_c[l]) else "promo_unadmitted") if host_ else "promo_held_partner"
        if est is not None and 0 < int(est[l, u]) <= BS.BUFFER_ROWS and not bool(pk.ok[l]):
            STATS[held_key] = STATS.get(held_key, 0) + 1
            STATS["xchg_lazy_skips"] = STATS.get("xchg_lazy_skips", 0) + 1
            return 0, False, False
        if est is not None and int(est[l, u]) <= 0:
            if not host_ and not bool((T[l] == up_t).any()):
                return 0, False, False                     # q4: a partner card that holds nothing in this layer has no row there: nothing to restore
            return None                                    # k46d: no unoccupied row by the estimate: the body's restore (no promotion, no budget)
        if not budget_left:
            # k46d (device 21.12.: promo_budget_stops=13 949 after 2 416 scans, each AFTER its row list): the budget is spent -- no row list
            STATS["promo_budget_stops"] = STATS.get("promo_budget_stops", 0) + 1
            return 0, True, True
        spare_u = self._spare_rows_from(sp, l, up_t, T, SL, res)
        if not spare_u:
            return None
        if host_ and self.__dict__.get("_host_full", False):
            spare_u = spare_u[:BS.BUFFER_ROWS]
        lk = c.looks[l]
        _lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        _b = _lr.lent_mask_rows(l) if (_lr is not None and int(up_t) == TIER_HOST) else None
        if _b is not None:
            # nemochonk-1221 (k48 S3): the lent rows (at / above the layer's boot rows) are the free places -- every one of them takes an expert (no buffer
            # row among them: the boot rows keep theirs); without a free lent row the rule's exchange below runs on the boot rows as before
            _lent_free = [r for r in spare_u if int(r) >= int(_b)]
            if _lent_free:
                spare_u = [r for r in spare_u if int(r) < int(_b)][:BS.BUFFER_ROWS] + _lent_free
                spare_u = sorted(spare_u, key=lambda r: (int(r) < int(_b), int(r)))   # the lent rows first, the boot buffer row kept last
            else:
                spare_u = [r for r in spare_u if int(r) < int(_b)]
                if not spare_u:
                    return None
        if len(spare_u) > BS.BUFFER_ROWS:
            # free places on the card: admitted experts of slower cards (and CPU experts) by their looks, the long heat breaking ties
            elig = movable[l] & (er[l] > rank[u]) & ((pk.admitted[l] & (er[l] <= max(rank))) | (T[l] == TIER_CPU))   # (a card this scan does not know -- a V100 -- is no source: its row, its bytes)
            if H is not None and H.shape[1]:
                key = np.where(elig, lk.astype(np.float64) + getattr(c, "TIE", 0.5) * H[l] / (float(np.max(H[l])) + 1.0), -np.inf)
            else:
                key = np.where(elig, lk.astype(np.float64), -np.inf)
            n_up, waiting = 0, False
            # nemochonk-1221 (k48): a LENT row takes a 3080's expert only -- its 3080 home stays its standby (the card's shadow book
            # keeps it, PeerSwapData._shadow_keep_left) and the give-back switches onto it without a byte; a CPU expert has no such home on a card: the
            # boot rows take it as before
            # nemochonk-422b-1222: with experts in RAM the lent rows are THEIRS (standby = their CPU row); 3080 experts only where the layer has none there
            _on_cpu = np.asarray(T[l]) == TIER_CPU
            key_lent = None if _b is None else np.where(_on_cpu, key, -np.inf) if bool((_on_cpu & np.isfinite(key)).any()) else np.where(_on_cpu, -np.inf, key)
            for row_u in spare_u[:len(spare_u) - BS.BUFFER_ROWS]:
                kk = key_lent if (key_lent is not None and int(row_u) >= int(_b)) else key
                hot = int(kk.argmax())
                while np.isfinite(kk[hot]) and self._pending([(l, hot)]):
                    STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1
                    key[hot] = -np.inf
                    if key_lent is not None:
                        key_lent[hot] = -np.inf
                    hot = int(kk.argmax())
                if not np.isfinite(kk[hot]):
                    if kk is key_lent:
                        STATS["lend_no_3080_candidate"] = STATS.get("lend_no_3080_candidate", 0) + 1
                        continue                           # no 3080 expert for this lent row: the boot rows below may still take a CPU expert
                    break
                s = card_of.get(int(T[l, hot]), -1)
                f = launch(BS.Group(layer=l, moves=[BS.Move(l, hot, s, int(SL[l, hot]) if s >= 0 else BS.NO_ROW, u, int(row_u))], heat=float(lk[hot])),
                           tiers, cr)
                if f is None and _on_cpu[hot] and self._launch_miss == "ring":
                    key[hot] = -np.inf                     # (as in _ram_exchange: its read runs now, the next place takes the next expert)
                    if key_lent is not None:
                        key_lent[hot] = -np.inf
                    waiting = True
                    continue
                if f is None:
                    if n_up:
                        STATS["promo_launched"] = STATS.get("promo_launched", 0) + n_up
                    return n_up, True, True
                self.flights.append(f)
                n_up += 1
                key[hot] = -np.inf
                if key_lent is not None:
                    key_lent[hot] = -np.inf
                movable[l, hot] = False
                for tr_, l_, r_ in f.rows:
                    res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
            if n_up:
                STATS["xchg_up_free"] = STATS.get("xchg_up_free", 0) + n_up
                STATS["promo_launched"] = STATS.get("promo_launched", 0) + n_up
            return n_up, waiting, bool(n_up)
        if not bool(pk.ok[l]):
            STATS[held_key] = STATS.get(held_key, 0) + 1
            return 0, False, False
        hot, cold = int(pk.hot[l]), int(pk.cold[l])
        s = card_of.get(int(T[l, hot]), -1)
        if s < 0 or not bool(movable[l, hot]) or not bool(movable[l, cold]):
            return 0, False, False
        spare_s = self._spare_rows_from(sp, l, tiers[s], T, SL, res, first_only=True)
        if not spare_s:
            STATS["xchg_no_buffer"] = STATS.get("xchg_no_buffer", 0) + 1
            self._no_buffer_at(l, tiers[s])
            return 0, False, False
        if self._pending([(l, hot), (l, cold)]):
            STATS["xchg_ring_pending_skips"] = STATS.get("xchg_ring_pending_skips", 0) + 1
            return 0, False, False
        moves = [BS.Move(l, hot, s, int(SL[l, hot]), u, int(spare_u[0])), BS.Move(l, cold, u, int(SL[l, cold]), s, int(spare_s[0]))]
        f = launch(BS.Group(layer=l, moves=moves, heat=float(lk[hot])), tiers, cr)
        if f is None:
            return 0, True, True
        f.xchg = True
        self.flights.append(f)
        for tr_, l_, r_ in f.rows:
            res.setdefault((int(tr_), int(l_)), set()).add(int(r_))
        STATS["promo_launched"] = STATS.get("promo_launched", 0) + 1
        try:   # k46d: the cascade's reversal signature of the LAUNCHED exchange's victim (an instrument; before: every decision of every scan)
            if self._rev_fn(ex_, l)(cold, -1):
                STATS["promo_pingpong"] = STATS.get("promo_pingpong", 0) + 1
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return 1, False, True

    def _restore_due(self, T0: Any, tiers: Sequence[int]) -> bool:
        """nemochonk-1219 (e24): True when one of ``tiers`` (the scan's cards) has NO unoccupied row on some layer -- its buffer row must be
        restored (the exchange's only move that is neither heat between cards nor CPU -> card). Rows a load in flight targets count as taken.
        True whenever it cannot be read (a stand-in driver): the scan decides."""
        cap = getattr(self.drv, "_cap", None)
        if cap is None:
            return True
        try:
            T = np.asarray(T0)
            res = self.reserved()
            for tr in tiers:
                used = (T == int(tr)).sum(axis=1)
                for l in range(int(T.shape[0])):
                    if int(cap(l, int(tr))) - int(used[l]) - len(res.get((int(tr), l), ())) < int(BS.BUFFER_ROWS):
                        return True
            return False
        except Exception:  # noqa: BLE001 -- unreadable: the scan decides
            return True

    def _no_row_anywhere(self, T0: Any) -> bool:
        """nemochonk-1219 (e16): True when NO card of the driver (the 5090 and every partner seat, whatever the gates leave out of a scan) has an unoccupied
        row in any layer: rows that are memory (``_cap``: the 5090's mapped prefix, a partner's rows) minus the experts on the card. The spare rule knows
        only FEWER rows than this (a quarantined / locked / reserved row is no spare), so "none here" is "none there". One numpy pass a card; False
        whenever it cannot be read (a stand-in driver): the scan as before."""
        drv = self.drv
        cap = getattr(drv, "_cap", None)
        seats = getattr(drv, "seat_of_tier", None)
        if cap is None or seats is None:
            return False
        try:
            T = np.asarray(T0)
            L = int(T.shape[0])
            for tr in [TIER_HOST] + sorted(int(t) for t in seats):
                used = (T == tr).sum(axis=1)
                for l in range(L):
                    if int(cap(l, tr)) > int(used[l]):
                        return False
            return True
        except Exception:  # noqa: BLE001 -- unreadable: the scan decides
            return False

    def _slow_scan(self, ms: float, cpu_ms: float, ph: Mapping[str, Any], launched: int, more: bool) -> None:
        """nemochonk-1219 (e16): ONE named line for a scan above :data:`SLOW_SCAN_MS` -- where its time went: the snapshot, the row estimate, the launches,
        the rest of the loop, and the thread's own CPU time (far below the wall time = the thread waited: the GIL / a lock, not this code)."""
        STATS["xchg_slow_scans"] = STATS.get("xchg_slow_scans", 0) + 1
        now = time.monotonic()
        if now - float(self.__dict__.get("_slow_scan_t", -1e18)) < SLOW_SCAN_LOG_S:
            return
        self._slow_scan_t = now
        loop = max(0.0, float(ms) - float(ph.get("inputs", 0.0)) - float(ph.get("est", 0.0)) - float(ph.get("launch", 0.0)) - float(ph.get("books", 0.0)))
        # nemochonk-1220 (v18): gc_ms / gc2 = the interpreter's collections INSIDE this scan (their time is in whichever phase allocated) -- device 11a2cb6806
        # "launch_ms=433.0 (launch calls 4, launched 0)" in launches whose timed steps took 2 ms, cpu_ms = ms: a pause no phase could name
        logger.warning("FORMHP-BUFSWAP SLOW-SCAN ms=%.1f cpu_ms=%.1f inputs_ms=%.1f est_ms=%.1f launch_ms=%.1f (launch calls %d, launched %d) loop_ms=%.1f "
                       "books_ms=%.1f gc_ms=%.1f gc2=%d row_lists=%d more=%d slow_scans=%d (a scan of the continuous exchange above %.0f ms on the scheduler "
                       "thread; cpu_ms far below ms = the thread waited; gc_ms = a collection of the interpreter inside it; books_ms = the scan's own books; "
                       "at most one line per %.0f s)",
                       float(ms), float(cpu_ms), float(ph.get("inputs", 0.0)), float(ph.get("est", 0.0)), float(ph.get("launch", 0.0)),
                       int(ph.get("launches", 0)), int(launched), loop, float(ph.get("books", 0.0)), float(ph.get("gc", 0.0)), int(ph.get("gc2", 0)),
                       int(ph.get("lists", 0)), int(bool(more)), int(STATS.get("xchg_slow_scans", 0)), SLOW_SCAN_MS, SLOW_SCAN_LOG_S)

    def launch_held(self) -> int:
        """7.2 step 9: the 5090 groups a prefill-time plan could not launch go out at the first boundary without a chain -- the decode piece starts loading at once instead of
        waiting for a new Soll. Each group is checked against THIS boundary's tables (sources live, rows free and mapped, nobody busy); the budget of a take applies."""
        held = self._held_host
        if not held:
            return 0
        self._held_host = []
        cr = np.asarray(self.drv.executor.tables.cpu_row)
        busy, res_t = self.busy(), OwnRows(self.reserved())
        t_end = (time.perf_counter() + self.take_budget_s) if self.take_budget_s > 0.0 else None
        n = 0
        for idx, (g, tiers) in enumerate(held):
            if not self._fresh(g, tiers, busy, res_t):
                STATS["held_stale"] = STATS.get("held_stale", 0) + 1
                continue
            f = self._launch(g, tiers, cr)
            if f is None:
                self._held_host = held[idx:]       # a lane is full: the rest at the next boundary
                break
            self.flights.append(f)
            n += 1
            for m_ in f.moves:
                busy.setdefault(int(m_[0]), set()).add(int(m_[1]))
            for tr_, l_, r_ in f.rows:
                res_t.setdefault((int(tr_), int(l_)), set()).add(int(r_))
            if t_end is not None and time.perf_counter() > t_end:
                self._held_host = held[idx + 1:]
                break
        if n:
            STATS["held_launched"] = STATS.get("held_launched", 0) + n
            STATS["groups"] += n
        return n

    def fills_pending(self) -> int:
        """CPU experts on their way to a card: loads in flight or ready, the switch not committed yet -- plus those waiting for a lane."""
        n = 0
        for f in list(self.flights) + list(self.switched):
            if f.moves and all(int(m[2]) == TIER_CPU and int(m[4]) != TIER_CPU for m in f.moves):
                n += len(f.moves)
        return n + int(self.__dict__.get("_cpu_waiting", 0) or 0)

    def _wake_soon(self, delay_s: float = 0.002) -> None:
        """While CPU experts are on their way (or wait for a lane) the executor asks for its next boundary itself: ONE one-shot wake in 2 ms (the cascade's wake
        machinery; never a period, an armed earlier deadline stays). Until now it ran only when something else woke the cascade (2-3 boundaries per second under load).

        nemochonk-1224 (FORMHP-IDLE-QUIET): an exchange that is due but belongs to the next round's scan (:meth:`_tick_scan_ok`: this round's scan ran, no tick scans until the next replay tick) is no reason: the boundary
        it asked for did nothing and asked again. The last round before a rest that put its launch off (``round_defers``, 7 % of the rounds) left the 95B in that circle until the next request: state 39eccbfdaf, 24.12.2026,
        205 timers and 410 wakes a second at rest, 30 MB of log a minute. The next round's scan takes the exchange, as before."""
        more = self._xchg_more and not (self.__dict__.get("after_launch_on", False) and self.__dict__.get("_round_scanned", False))
        if self._xchg_more and not more:
            STATS["xchg_rest_waits"] = STATS.get("xchg_rest_waits", 0) + 1
        if not (self.flights or self.__dict__.get("_cpu_waiting") or more or self._plan_res is not None or (self._held_host and not _prefill_open())
                or self.__dict__.get("_probe") is not None or AC.wants(self)):
            # nemochonk-422b-1223: no load is out, but the RAM exchange is not through (nacht12: 7 idle scans in a minute -- between two scans
            # nothing woke the ticks): one wake for the next idle scan while the last scans still moved something -- or, nemochonk-1224, while a rest of an exchange is due that an idle scan may take (_tick_scan_ok)
            rf = self.__dict__.get("_ram_rf")
            if rf is None or not rf.on or not (self.switched or self.__dict__.get("leaving") or rf.run or self._xchg_more or time.monotonic() - float(self.__dict__.get("_ram_moved_t", -1e9)) < IDLE_LINGER_S):
                return
            try:
                from flliper.srt.layers.moe import formhp_cascade_wake as _cw

                _cw.arm_deadline(IDLE_STEP_S, "bufswap")
            except Exception:  # noqa: BLE001 -- no wake machinery (a stand-in)
                pass
            return
        try:
            from flliper.srt.layers.moe import formhp_cascade_wake as _cw

            if _cw.arm_deadline(delay_s, "bufswap"):
                STATS["self_wakes"] = STATS.get("self_wakes", 0) + 1
        except Exception:  # noqa: BLE001 -- no wake machinery (a stand-in): the next boundary comes as before
            pass

    def _in_prefill(self) -> bool:
        """7.2 step 13 (P2B89 45d16a7da1: the executor's boundary ran at every decode round -- ticks +460 for 424 rounds -- but prefill_skips +381, 82.8 %: only 69
        exchange scans). The prefill-chain flag is refreshed by the scheduler's pass between two RUNs (``note_prefill_chain``), never inside a decode RUN -- a chain opened by the
        prefill before the RUN reads "open" through the whole RUN. A CONSUMED ROUND OF THE DECODE RUN IS DECODE (``CascadeSwapDriver.tick_run`` sets ``_run_tick``), whatever the
        flag says; outside a RUN the flag decides as before.

        ds41-1229: and so is a RECORDED ROUND, the tick right before or behind its launch, the scan and the look beside it -- also one that reads a prompt (deepseek_v41_read). For the scheduler that is a prompt's
        pass, the flag is up in all of its rounds: the tick waited for the round it had just launched (:meth:`_settle_pass`), scanned and switched behind it while the cards stood, and the scan beside the round
        found a prompt being read and left (start 90, 1 005 ticks a minute with short prompts one after the other, not one scan beside a round)."""
        from flliper.srt import formhp_graph_window as _gw

        if getattr(self.drv, "_run_tick", False) or (getattr(self.drv, "_replay_tick", False) or _gw.BESIDE["round"]) and _gw.prompts_beside_on():
            return False
        return _prefill_open()

    # -- the boundary -----------------------------------------------------------------------------------------------------------
    def tick(self) -> None:
        t0, c0 = time.perf_counter(), time.thread_time()
        self._rows_look()
        self._nobody_lost()
        try:
            self._tick()
        finally:
            self._nobody_lost()
            self._p2p_flush()     # k46e: the tick's card <-> card items out as one job a seat and direction
            AC.settle(self)       # qwen-1223 FORMHP-AHEAD-COPY: what this boundary launched is seen before anybody can throw it away
            _took("tick", t0, c0)
            self._wake_soon(0.05 if self.__dict__.get("_switch_due", False) else 0.002)      # (after_launch comes by itself, right behind this round's launch)

    # -- formhp-pf2b-layerbound-1121 (5): the switch-over probe ------------------------------------------------------------------------------------
    def _probe_may_start(self) -> Optional[str]:
        """nemochonk-1222: may the DUE probe start at this boundary? Its pump holds the scheduler thread (~105 ms on the device: two
        bursts and the card -> card one), so it starts only at a FULL idle of the scheduler -- ``_sched_fully_idle`` on the driver, written each scheduler
        iteration by formhp_swap_cascade.note_full_idle while the probe is still to come (no running decode, no prefill, nothing in flight or waiting) --
        or, named, when no full idle came ``probe_idle_max_s`` after it was due. -> how it may start (the line's words), None = not now (counted, the
        wait named once). No reading at all (a rig without the scheduler hook): as before, at the first quiet boundary."""
        from flliper.srt import formhp_pf2b_pool as PO

        now = time.monotonic()
        if self._probe_due_t is None:
            self._probe_due_t = now
        waited = now - self._probe_due_t
        idle = getattr(self.drv, "_sched_fully_idle", None)
        if idle is None:
            return "(no idle reading of the scheduler: at the first quiet boundary, as before)"
        if idle:
            return f"at a full idle of the scheduler (no decode, no prefill, nothing waiting), {waited:.0f} s after it was due"
        if waited >= self.probe_idle_max_s:
            return (f"UNDER LOAD: no full idle of the scheduler in {waited:.0f} s after it was due (FLLIPER_FORMHP_PF2B_SWITCH_PROBE_IDLE_MAX_S="
                    f"{self.probe_idle_max_s:.0f}) -- its pump of up to {self.probe_block_s:.1f} s on the scheduler thread lands in a running round")
        STATS["pf2b_probe_deferred"] = STATS.get("pf2b_probe_deferred", 0) + 1
        if not self.__dict__.get("_probe_wait_said"):
            self._probe_wait_said = True
            logger.info("%s SWITCH-PROBE due (%.0f s after the executor was built): it waits for a full idle of the scheduler (no decode, no prefill, "
                        "nothing waiting), at most %.0f s, then it runs under load, named", PO.MARK, self.probe_after_s, self.probe_idle_max_s)
        return None

    def _probe_started(self, how: str) -> None:
        from flliper.srt import formhp_pf2b_pool as PO

        STATS["pf2b_probe_under_load"] = STATS.get("pf2b_probe_under_load", 0) + (1 if how.startswith("UNDER LOAD") else 0)
        (logger.warning if how.startswith("UNDER LOAD") else logger.info)("%s SWITCH-PROBE started %s", PO.MARK, how)

    def _probe_settle(self) -> None:
        """No probe to come (ran, or switched off): the scheduler hook stops reading the full idle (one attribute on the driver)."""
        if not self.__dict__.get("_probe_settled_set"):
            self._probe_settled_set = True
            try:
                self.drv._probe_settled = True
            except Exception:  # noqa: BLE001 -- a driver without attributes (a stand-in): the hook reads on, harmless
                pass

    def switch_probe_start(self) -> int:
        """One burst of RAW landings per 3080 into its FREE buffer rows (rows nobody routes to: the heat exchange's own landing place -- a record there
        changes no table and no decode round reads it). Records of the row's own layer that are not on that card, round after round over the free rows
        until ``probe_rows`` are queued. Started only with nothing in flight; while it runs the executor launches nothing (the hold of a PF2b place swap)
        and the rows are its own. -> cards probed (0 = not now / nothing to probe)."""
        if self._probe is not None or BS.booked(self) or AC.under_way(self) or getattr(self.drv, "job", None) is not None or self._in_prefill():
            return 0
        AC.settle(self, hold=True)       # qwen-1223 FORMHP-AHEAD-COPY: the burst writes the 3080s' free rows, copies among them, and tells no book
        from flliper.srt import formhp_pf2b_pool as PO

        drv = self.drv
        tb = drv.executor.tables
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        if self.v100 is None:
            self.v100 = set(int(t) for t in type(drv).lend_chain(drv).v100)
        store = self.rings.get(LN.RING_MARLIN)
        seat_of = getattr(drv, "seat_of_tier", {}) or {}
        if store is None or not seat_of:
            return 0
        res = self.reserved()
        L, E = int(T.shape[0]), int(T.shape[1])
        fills: Dict[int, Any] = {}
        for tier, seat in sorted((int(t), int(s)) for t, s in seat_of.items()):
            if tier in (TIER_HOST, TIER_CPU) or tier in self.v100:
                continue                       # the 5090 lands through host_land, a V100 loads the 1Cat form: their bursts are not this probe
            free = [(l, int(r)) for l in range(L) for r in self._spare_rows(l, tier, T, SL, res, keep_buffer=False)]
            other = {l: np.flatnonzero(T[l] != tier).tolist() for l in sorted({l for l, _r in free})}
            free = [(l, r) for l, r in free if other[l]]
            if not free:
                continue
            items, k = [], 0
            while len(items) < self.probe_rows:
                for l, r in free:
                    items.append((l, int(other[l][k % len(other[l])]), l, r))
                    if len(items) >= self.probe_rows:
                        break
                k += 1
            f = PO.RawFill(self.board, seat, store, window=self.probe_window, gid=0)
            f.submit(items)
            fills[tier] = f
        if not fills:
            return 0
        # two bursts of the SAME records: "cold" (as the ring finds them -- mostly a read from the form file first) and "warm" (the ring holds them now):
        # the first prices a placement whose experts are nowhere in host RAM, the second the lane + the card's link alone
        self._probe = {"fills": fills, "t0": time.monotonic(), "phase": "cold", "items": {t: [(i.src_layer, i.src_expert, i.dst_layer, i.dst_row) for i in f.items]
                                                                                           for t, f in fills.items()}}
        self.hold_for_pf2b(True, "switch probe")
        STATS["pf2b_probe_cards"] = len(fills)
        self._probe_block()
        self._probe_tick()
        return len(fills)

    def _probe_block(self) -> None:
        """The tight loop of the probe on the calling thread, at most ``probe_block_s`` (0 = none): pump every card's burst, 0.5 ms apart (the reader threads
        of the ring and nothing else need this thread's GIL meanwhile)."""
        pr = self._probe
        if pr is None or self.probe_block_s <= 0:
            return
        t_end = time.monotonic() + float(self.probe_block_s)
        step = self.__dict__.get("_probe_step")      # tests: the stand-in cards' side of a boundary (on the device the cards' load threads answer by themselves)
        while time.monotonic() < t_end:
            if all([f.pump() for f in pr["fills"].values()]):
                return
            if step is not None:
                step()
            else:
                time.sleep(0.0005)

    def _probe_tick(self) -> None:
        """A boundary while the probe runs: every card's burst is pumped (non-blocking); when all are answered -- or the deadline passed -- one line per
        card and the executor goes on."""
        pr = self._probe
        if pr is None:
            return
        done = all([f.pump() for f in pr["fills"].values()])
        late = time.monotonic() - pr["t0"] > self.probe_deadline_s
        if not (done or late):
            return
        from flliper.srt import formhp_pf2b_pool as PO

        for tier, f in sorted(pr["fills"].items()):
            logger.info("%s%s", f.line(f"SWITCH-PROBE {pr['phase']}", f"tier{tier}"),
                        "" if done else f" DEADLINE {self.probe_deadline_s:.0f} s: the open commands are answered on the lane, their rows stay buffer rows")
        if done and pr["phase"] == "cold":
            fills = {}
            for tier, f in pr["fills"].items():
                g = PO.RawFill(self.board, f.seat, f.store, window=self.probe_window, gid=0)
                g.submit(pr["items"][tier])
                fills[tier] = g
            pr.update(fills=fills, phase="warm", t0=time.monotonic())
            self._probe_block()
            if not all([g.pump() for g in fills.values()]):
                return                      # the warm burst goes on at the next boundaries
            for tier, g in sorted(fills.items()):
                logger.info("%s", g.line("SWITCH-PROBE warm", f"tier{tier}"))
        if done:
            try:
                self._probe_p2p()
            except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the boundary
                logger.warning("%s SWITCH-PROBE p2p not measured: %s: %s", PO.MARK, type(exc).__name__, exc)
        logger.info("%s SWITCH-PROBE ON (Soll): two bursts of the same %d records per 3080 into its free buffer rows, once per boot %.0f s after the executor "
                    "was built, pumped on the scheduler thread for at most %.1f s each -- gib_s 'cold' is what a layer-bound episode's placement gets when "
                    "its experts are not in host RAM (ring_waits = asks answered 'still being read from the form file'), 'warm' the lane + the card's own "
                    "link alone; FLLIPER_FORMHP_PF2B_SWITCH_PROBE=0 = no probe", PO.MARK, self.probe_rows, self.probe_after_s, self.probe_block_s)
        self._probe, self._probe_done = None, True
        STATS["pf2b_probe_done"] = STATS.get("pf2b_probe_done", 0) + 1
        self.hold_for_pf2b(False, "switch probe")

    def _probe_p2p(self) -> None:
        """formhp-pf2b-layerbound-1121 (8), the probe's third burst: CARD -> CARD. The 5090 writes its own experts straight into the 3080's free
        buffer rows over BAR1 (``DirectLanes.write_cross``: experts of the NEXT layer into each free row -- the cross write a layer-bound episode's
        placement makes), ``probe_rows`` experts per card in jobs of one free row per layer. One line per card: wall and device GiB/s. The single-
        expert rate is known (boot probe FORMHP-SWAP-D2D-PROBE, 28 GB/s); a burst was never measured. No direct lanes (FORMHP-SWAP p2p=off) or no
        5090 block table: named, nothing written."""
        from flliper.srt import formhp_pf2b_pool as PO
        from flliper.srt import formhp_pf2b_swapbuild as SB

        lanes, hb = SB._ING.get("lanes"), SB._ING.get("host_blocks")
        if lanes is None or not hb or not callable(getattr(lanes, "write_cross", None)):
            logger.info("%s SWITCH-PROBE p2p not measured: no direct BAR1 lanes / no 5090 block table on this boot (FORMHP-SWAP p2p=off?)", PO.MARK)
            return
        drv = self.drv
        tb = drv.executor.tables
        T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
        L = int(T.shape[0])
        res = self.reserved()
        host_at = {l: sorted((int(SL[l, e]), int(e)) for e in np.flatnonzero(T[l] == TIER_HOST).tolist()) for l in range(L)}
        seat_of = getattr(drv, "seat_of_tier", {}) or {}
        for tier, seat in sorted((int(t), int(s)) for t, s in seat_of.items()):
            if tier in (TIER_HOST, TIER_CPU) or tier in (self.v100 or ()):
                continue
            free = [(l, int(r)) for l in range(L) for r in self._spare_rows(l, tier, T, SL, res, keep_buffer=False)]
            free = [(l, r) for l, r in free if host_at[(l + 1) % L]]
            if not free:
                continue
            got = {"bytes": 0, "dev_s": 0.0, "jobs": 0, "rows": 0}

            def rec(b: int, dev_s: float, _info: Any, _g=got) -> None:
                _g["dev_s"] += float(dev_s)

            t0 = time.perf_counter()
            k = 0
            while got["rows"] < self.probe_rows:
                items = []
                for l, r in free:
                    src = host_at[(l + 1) % L]
                    slot, e = src[k % len(src)]
                    items.append(((l + 1) % L, e, slot, l, r))
                    if got["rows"] + len(items) >= self.probe_rows:
                        break
                moved = lanes.write_cross(seat, 0, items, hb, rec=rec)
                if moved is None:
                    logger.info("%s SWITCH-PROBE p2p card=tier%d seat=%d not taken by the moves path after %d row(s): nothing more written", PO.MARK, tier,
                                seat, got["rows"])
                    break
                got["bytes"] += int(moved)
                got["jobs"] += 1
                got["rows"] += len(items)
                k += 1
            wall = time.perf_counter() - t0
            gib = got["bytes"] / float(1 << 30)
            logger.info("%s SWITCH-PROBE p2p card=tier%d seat=%d rows=%d jobs=%d mib=%.1f wall_ms=%.1f gib_s=%.2f dev_gib_s=%.2f (the 5090's own experts "
                        "of the next layer into the 3080's free buffer rows over BAR1, DirectLanes.write_cross; dev = the copy jobs' device time)", PO.MARK,
                        tier, seat, got["rows"], got["jobs"], got["bytes"] / float(1 << 20), wall * 1e3, gib / wall if wall > 0 else 0.0,
                        gib / got["dev_s"] if got["dev_s"] > 0 else 0.0)
            STATS["pf2b_probe_p2p_rows"] = STATS.get("pf2b_probe_p2p_rows", 0) + got["rows"]

    #: nemochonk-1220 (v14): the buffer row's book looks at the tables at most this often (a census of every (layer, card) cell: ~1 ms)
    BUFROW_EVERY_S = 0.25
    #: a cell without one for so many rounds is told with all there is to know of its layer (:meth:`_bufrow_stands`)
    BUFROW_STANDS = 400
    #: the book's lines: the first this many of a kind, then every BUFROW_LINE_EVERY-th
    BUFROW_LINES_FIRST = 8
    BUFROW_LINE_EVERY = 256

    @staticmethod
    def _bufrow_kind(f: Any, m: Sequence[int]) -> str:
        if getattr(f, "demote", False):
            return "demote"
        if int(m[2]) == TIER_CPU:
            return "cpu"
        return "exchange" if getattr(f, "xchg", False) else "plan"

    def _bufrow_note(self, flights: Sequence[_Flight]) -> None:
        """v14: the switched groups' cells -- which (layer, card) a move came INTO / went OUT of, with the group's kind and the round -- the causes the book
        names when a cell loses / regains its last unoccupied row (the tables change at the switch's COMMIT, a round or two later). Never raises."""
        try:
            tick = int(STATS["ticks"])
            into = self.__dict__.setdefault("_bufrow_into", {})
            outof = self.__dict__.setdefault("_bufrow_outof", {})
            for f in flights:
                for m in (f.moves or ()):
                    k = self._bufrow_kind(f, m)
                    if int(m[4]) != TIER_CPU:
                        into[(int(m[0]), int(m[4]))] = (tick, k)
                    if int(m[2]) != TIER_CPU:
                        outof[(int(m[0]), int(m[2]))] = (tick, k)
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _bufrow_say(self, kind: str, text: str) -> None:
        n = self.__dict__.setdefault("_bufrow_said", {})
        c = n[kind] = n.get(kind, 0) + 1
        if c <= self.BUFROW_LINES_FIRST or c % self.BUFROW_LINE_EVERY == 0:
            logger.info("BUFFER-ROW %s (#%d of this kind; FORMHP-BUFSWAP bufrow_* carries the counts)", text, c)

    def _bufrow_book(self) -> None:
        """nemochonk-1220 (v14, the buffer row may be taken in an emergency -- a planning target, soft at run time -- and must come back at the next
        chance, named and counted): STATE-based, so every way counts -- a CPU expert into a card's last free row (cpu_first / the fallback of plan_batch), the
        exchange, the plan, a demote (r2), and what no switch of this executor did (the K/V, a room, the hand-back, the old cascade's first-aid: ``other``;
        under this executor ``_central_compute(soll_only)`` returns before first-aid). A cell (layer, card) without an unoccupied row (``buffer_cells_without``,
        the census of the boot line) that had one at the last look: ``BUFFER-ROW taken by <cause> layer=L tier=T``; one that has one again: ``BUFFER-ROW
        layer=L tier=T taken by <cause> restored after N rounds by <how>`` (N = this executor's rounds). The cells without one at the first look are open
        from then on (cause ``boot``). At most every :data:`BUFROW_EVERY_S`; never raises."""
        now = time.monotonic()
        if now - float(self.__dict__.get("_bufrow_t", -1e18)) < float(self.BUFROW_EVERY_S):
            return
        self._bufrow_t = now
        try:
            _cells, bad = buffer_cells_without(self.drv)
        except Exception:  # noqa: BLE001 -- a stand-in driver without the census: no book
            return
        cur = set((int(l), int(t)) for l, t in bad)
        tick = int(STATS["ticks"])
        open_ = self.__dict__.setdefault("_bufrow_open", {})
        prev = self.__dict__.get("_bufrow_prev")
        if prev is None:
            for k in cur:
                open_[k] = (tick, "boot")
        else:
            into = self.__dict__.get("_bufrow_into", {})
            outof = self.__dict__.get("_bufrow_outof", {})
            for k in sorted(cur - prev):
                cause = into.get(k, (tick, "other"))[1]
                open_[k] = (tick, cause)
                STATS["bufrow_taken"] += 1
                key = f"bufrow_taken_{cause}"
                STATS[key] = int(STATS.get(key, 0)) + 1
                self._bufrow_say("taken", f"taken by {cause} layer={k[0]} tier={k[1]} (the card's last unoccupied row of the layer; open={len(open_)})")
            for k in sorted(prev - cur):
                t0, cause = open_.pop(k, (tick, "?"))
                n = max(0, tick - int(t0))
                how = outof.get(k, (tick, "other"))[1]
                STATS["bufrow_restored"] += 1
                STATS["bufrow_rounds_max"] = max(int(STATS.get("bufrow_rounds_max", 0)), n)
                self._bufrow_say("restored", f"layer={k[0]} tier={k[1]} taken by {cause} restored after {n} rounds by {how} (open={len(open_)})")
        self._bufrow_prev = cur
        STATS["bufrow_open"] = len(open_)
        for k in [k for k, v in open_.items() if tick - int(v[0]) >= self.BUFROW_STANDS and v not in self.__dict__.setdefault("_bufrow_stood", {}).get(k, ()) and int(self.drv._cap(*k)) > 0]:      # (no row at all: a card that is out)
            self._bufrow_stood[k] = (open_[k],)
            self._bufrow_stands(*k, tick - int(open_[k][0]))

    def _bufrow_stands(self, l: int, t: int, rounds: int) -> None:
        """This card has changed places with nobody in this layer for so long: it can let nobody go."""
        n = STATS["bufrow_stands"] = STATS.get("bufrow_stands", 0) + 1
        if n <= self.BUFROW_LINES_FIRST or n % 16 == 0:
            logger.warning("FORMHP-BUFSWAP BUFFER-ROW STANDS layer=%d tier=%d for %d rounds: %s", l, t, rounds, self.layer_says(l))

    def layer_says(self, l: int) -> str:
        """Where the free rows of a layer are, and what keeps them, for the log. Never raises."""
        try:
            rf, res, hold = self.__dict__.get("_ram_rf"), self.reserved(), (getattr(self.drv, "holder", None) or {}).get(l, {})
            T = np.asarray(self.drv.executor.tables.tier_of)[l]
            cards = " ".join(f"{q}:{int(self.drv._cap(l, q)) - int(np.count_nonzero(T == q))}({len(res.get((q, l), ()))})" for q in [TIER_HOST] + sorted(int(x) for x in self.drv.seat_of_tier))
            ram = [(int(r), hold.get(r), r in res.get((TIER_CPU, l), ())) for r in self.drv._spares(l, TIER_CPU, set())]
            done = {q[1]: e for q, e in rf.done.items() if q[0] == l} if rf is not None else "-"
            run = {q[1]: (j[0], j[1], round(time.monotonic() - j[3], 1)) for q, j in rf.run.items() if q[0] == l} if rf is not None else "-"
            return (f"free rows a card (of them somebody is on his way to or has his standby in) {cards}, in RAM {ram[:6]} (row, whose bytes, kept) | copies in RAM {done}, under way {run}, "
                    f"flights {sum(1 for f in BS.booked(self) for m in f.moves if int(m[0]) == l)}")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            return f"not known ({type(exc).__name__}: {exc})"

    def _settle_pass(self) -> None:
        """The 5090 is through with the pass before: its copies out of RAM hang on the compute stream, and a RAM row an expert left may be written from here on. In the decode a row is
        free only a round later; between two chunks the host may be back while the last window's work still runs. Some ms a chunk, counted; nothing without a card."""
        try:
            import torch

            if not torch.cuda.is_available():
                return
            t0 = time.perf_counter()
            torch.cuda.current_stream().synchronize()
            STATS["prefill_settle_ms_sum"] = round(float(STATS.get("prefill_settle_ms_sum", 0.0)) + (time.perf_counter() - t0) * 1e3, 1)
        except Exception as exc:  # noqa: BLE001 -- the pass's own error is raised where the pass is read, not here
            STATS["prefill_settle_error"] = f"{type(exc).__name__}:_{exc}"[:80].replace(" ", "_")

    def _prefill_exchange(self, ready: List[_Flight]) -> None:
        """nemochonk-422b-1224: the boundary between two chunks of a prompt. nacht35, 294 000 tokens behind 20 other topics: the 5090 streamed 2 571 experts out of RAM for every chunk
        (nacht30, the topic's own experts on the cards: 1 348), 73 chunks long, and not one expert moved -- prefill_skips +61, loads +0.

        What a decode boundary does, without the 5090 (its rows are the prefill's own room, the snapshot leaves it out while a chain is open): finished copies card -> RAM flip,
        landed experts switch, the next ones are launched by the looks the prompt's own routing has seeded (formhp_promo._take_prompt). A switch stands between two passes like the
        fills of free places have since 7.2 step 12; a row that is given up is not written before its card has said that it applied the record (``vacated_unsettled``), a RAM row not
        before the flight that left it is gone (``held``). The partners' word covers their own reads of the RAM rows; the 5090 says nothing, so the pass before is waited for."""
        from flliper.srt import formhp_graph_window as _gw

        if getattr(self.drv, "_dev_busy", False) and self.starts_take and _gw.prompts_beside_on():
            # ds41-1229: the next prompt waits and the last one still computes. Nobody is waited for here: what this boundary would do is done in front of that prompt, and beside its first round
            STATS["prefill_busy_looks"] = STATS.get("prefill_busy_looks", 0) + 1
            return
        self._settle_pass()
        if getattr(self.drv, "job", None) is None and self._ram_demote_ready():
            ready = self.collect()
        go = [f for f in ready if f.moves and all(TIER_HOST not in (int(m[2]), int(m[4])) for m in f.moves)]
        behind, self._front_switched = self._front_switched, False       # (in front of a prompt: one switch, its record, and then the scan, whoever has landed since)
        if go and not behind and self.switch(go):
            self._bufrow_note(go)
            STATS["prefill_xchg_switches"] = STATS.get("prefill_xchg_switches", 0) + 1
            self._front_switched = self.front_due and bool(getattr(self.drv, "_s2", False))
        self.flights = [f for f in self.flights if f.moves or self._state(f) == "wait"]
        if not self._leaves_scan():
            self._prefill_scan()

    def _prefill_scan(self) -> None:
        """The scan of a boundary in front of a prompt's pass: every free place of the partner cards gets a load, they land while the pass runs."""
        if self.cpu_first:
            self.cpu_first_now()
        n = self.exchange_now()
        if n:
            STATS["prefill_xchg_launches"] = STATS.get("prefill_xchg_launches", 0) + int(n)

    def _leaves_scan(self) -> bool:
        """ds41-1229: a prompt waits, nothing runs. One look of the scheduler scans, behind the switch of who has landed (:attr:`front_due`): what that orders lands while the prompt is prepared. All others leave their scan to
        what is launched for the prompt: beside the first of its recorded rounds, or behind the switches in front of its pass (:meth:`pass_scan`).

        Start 90: the scheduler's look in front of a short prompt switched what had landed, scanned, found the scan's first loads landed, switched again, up to 16 steps of some 5 ms: 67 ms for a prompt of 45 tokens (90 %:
        99 ms), while no card computed. Nothing is left out: whoever starts a round or a pass takes the scan. Where nobody does (the prompt is not admitted; the pieces of a long prompt that go through the pipeline have no such
        start) one of the next looks finds it still there, scans, and leaves none any more until something starts again."""
        from flliper.srt import formhp_graph_window as _gw

        drv = self.drv
        if getattr(drv, "_pass_start", False):
            return True                          # (:meth:`pass_scan` comes behind the switches)
        if not getattr(drv, "_s2", False) or not self.starts_take or not _gw.prompts_beside_on():
            return False
        if self.front_due:
            if getattr(drv, "job", None) is not None:
                return True                      # (behind the record of the switch that is open: its rows are free then)
            self.front_due = False
            STATS["front_scans"] = STATS.get("front_scans", 0) + 1
            drv._answered_soon()
            return False
        if self._scan_left >= self.LOOKS_LEFT:
            self.starts_take, self._scan_left = False, 0
            STATS["prefill_scans_taken_back"] = STATS.get("prefill_scans_taken_back", 0) + 1
            return False
        self._scan_left += 1
        STATS["prefill_scans_left"] = STATS.get("prefill_scans_left", 0) + 1
        return True

    #: a round or a pass has started since the last scan was left to one, and how many looks at a card at rest have left theirs since; so many may
    starts_take = False
    _scan_left = 0
    LOOKS_LEFT = 8
    #: .. and one of them scans: what it orders lands while the scheduler prepares the prompt, and switches in front of its first round (:meth:`CascadeSwapDriver.reading_begins`) or its pass
    front_due = _front_switched = False

    def landed(self) -> bool:
        """Has anybody arrived who waits for his switch?"""
        return any(f.moves for f in self.collect())

    def pass_scan(self) -> None:
        """Behind the switches in front of a prompt's pass (``CascadeSwapDriver._advance_pass``)."""
        self.starts_take, self._scan_left, self.front_due = True, 0, True
        if self.__dict__.get("_probe") is not None or self.__dict__.get("pf2b_hold") is not None or not self._in_prefill():
            return
        self._settle_pass()                      # (the steps in front of it may have ended before one of them asked)
        try:
            self._prefill_scan()
        finally:
            self._p2p_flush()
            AC.settle(self)
            self._wake_soon(0.05)                # (the next boundary comes by itself behind the pass: for the case that none does)

    def _tick(self) -> None:
        STATS["ticks"] += 1
        self._forget_rows()
        if self.__dict__.get("_left_now"):
            self._left_now = False                # (their record went out a moment ago, at this boundary)
        elif self.__dict__.get("leaving") and self._old_rounds_over():
            self.leaving = []                     # a boundary later, and nobody reads the rows they left any more (the driver has waited for that in front of this turn; whoever turns the executor by hand has not)
        if getattr(self.drv, "_run_tick", False) or getattr(self.drv, "_replay_tick", False):
            self._round_t = time.monotonic()      # a decode round's own tick, whichever way its scan goes: not idle (_tick_scan_ok)
            self.starts_take, self._scan_left, self.front_due = True, 0, True
        self._bufrow_book()              # nemochonk-1220 (v14): the buffer row's book (state-based, throttled, never raises)
        if self.__dict__.get("_probe") is not None:
            self._probe_tick()               # formhp-pf2b-layerbound-1121 (5): the probe's bursts own this boundary (nothing else is launched)
            return
        if self.probe_rows <= 0 or self._probe_done:
            self._probe_settle()
        elif self.__dict__.get("pf2b_hold") is None and time.monotonic() - self._t_born >= self.probe_after_s:
            how = self._probe_may_start()
            if how is not None and self.switch_probe_start():
                self._probe_started(how)
                return
        if self.__dict__.get("pf2b_hold") is not None:
            AC.settle(self, hold=True)
            self._pf2b_hold_tick()   # formhp-pf2b-bufswap-1121: a PF2b place swap asked the executor to stand clear -- nothing new, the open groups leave
            return
        AC.settle(self)                  # qwen-1223 FORMHP-AHEAD-COPY: which copies are there still ..
        AC.use(self)                     # .. and who on the CPU tier has one: his switch goes out below, without a byte
        if self.switched:
            if getattr(self.drv, "job", None) is not None:
                STATS["switch_inflight_ticks"] = STATS.get("switch_inflight_ticks", 0) + 1
                self.collect()     # the boards are read on, nothing new is planned while the switch is out (its rows / experts are not in the tables yet)
                if getattr(self.drv, "_pass_start", False) or self.xchg and self._defer_scan():
                    return            # v19: cpu_first_now + exchange_now right after the replay launch (after_launch)
                pre_ = self._in_prefill()
                if pre_ and self.prefill_xchg and self._leaves_scan():
                    return
                ok_ = pre_ or self._tick_scan_ok()
                if self.cpu_first and (ok_ or not self._ram_on()):
                    self.cpu_first_now()  # 7.2 step 12: CPU experts keep taking free homes while the switch waits for its boundary
                if not pre_:
                    MF.step(self)         # nemochonk-1223 FORMHP-MOVE-FIRST
                AC.step(self)             # qwen-1223 FORMHP-AHEAD-COPY: the next victims' copies
                if self.xchg and (not pre_ or self.prefill_xchg) and ok_:
                    self.exchange_now()   # 7.2 step 10: the other layers go on (the switched groups' experts and rows stay booked: busy / reserved / one exchange per layer)
                return
            self._fly_done()
            self.switched = []    # the switch job is gone: committed (the tables carry the moves) or dropped (the tables do not) -- either way the plan sees the truth
        if self._in_prefill():
            # the rule 12.11.: while a prefill chain is open
            # NOTHING is switched -- the placement changes only in the decode. P2B75 (agent replay 16 sessions): a prefill chain was open in 191953
            # of 198446 ticks, the executor stood still 97 % of the time and 885 experts sat off-card beside 2500+ free V100 x4 places. So the LOADS go on in the
            # background (a 3080 / V100 computes nothing in the prefill, its buffer row is nobody's): groups without the 5090 (its rows are the prefill's lend)
            # are planned and loaded; they switch at the first boundary without an open chain.
            STATS["prefill_skips"] = STATS.get("prefill_skips", 0) + 1
            ready_p = self.collect()
            if self.prefill_xchg and self.xchg:
                self._prefill_exchange(ready_p)
                return
            if self.prefill_fill_switch:
                fills = [f for f in ready_p if f.moves and all(int(m[2]) == TIER_CPU and int(m[4]) not in (TIER_HOST, TIER_CPU) for m in f.moves)]
                if fills and self.switch(fills):
                    self._bufrow_note(fills)     # v14: the causes of the buffer row's book
                    STATS["prefill_fill_switches"] = STATS.get("prefill_fill_switches", 0) + 1
                    return
            if self.cpu_first:
                self.cpu_first_now()               # 7.2: CPU experts go to free partner homes in the prefill too (and while a room is lent)
            AC.step(self)
            if self.peer_loads_in_prefill and not self.xchg:
                self.plan(peers_only=True)
            return
        if getattr(self.drv, "job", None) is None:
            self._ram_demote_ready()
        front = bool(getattr(self.drv, "_pass_start", False))       # (:meth:`CascadeSwapDriver.reading_begins`: who has landed switches now, and the scan is the one behind the launch)
        if self.xchg and not front and self._behind_launch():
            return                 # nemochonk-1223: the switch AND the scan right behind this round's launch (after_launch)
        ready = self.collect()
        from flliper.srt import formhp_graph_window as _gw

        _sw = [] if _gw.LATE["tick"] else [f for f in ready if f.moves]      # (the look late in this round takes them, with what this round's scan loads: late_switch)
        if self.switch(_sw):
            self._bufrow_note(_sw)              # v14: the causes of the buffer row's book
        self.flights = [f for f in self.flights if f.moves or self._state(f) == "wait"]   # an aborted group leaves once its cards answered
        if self.switched and not self.xchg or front:
            return                 # the switch went out: plan after it landed
        if self.xchg and self._defer_scan():
            return                 # v19: cpu_first_now + exchange_now right after the replay launch (after_launch)
        ok_ = not self.xchg or self._tick_scan_ok()
        if self.cpu_first and (ok_ or not self._ram_on()):
            self.cpu_first_now()                   # 7.2: before any Soll -- an expert on the CPU beside a free home is never left waiting for a plan
        MF.step(self)                              # nemochonk-1223 FORMHP-MOVE-FIRST: the 5090's experts whose rows somebody asked for (a decode boundary: the prefill returned above)
        AC.step(self)                              # qwen-1223 FORMHP-AHEAD-COPY: the next victims' copies
        if self.xchg:
            if ok_:
                self.exchange_now()                # 7.2 step 10: the continuous per-layer exchange (replaces the plan chain)
            return
        if self._held_host:
            self.launch_held()                     # 7.2 step 9: the 5090 groups the prefill held back
        self.plan()

    def _behind_launch(self) -> bool:
        """nemochonk-1223: True = this boundary leaves its switch and its scan to :meth:`after_launch`. Only the tick right before a replay, only where the exchange runs in
        batches, only while nothing but batches is under way. What stays here is one look at the copies: bytes that are there are booked by their 3080 while this round is
        prepared, so its answer is known behind the launch. A switch or scan nobody took is caught up at the next tick (:meth:`_defer_scan`)."""
        if not (self.__dict__.get("after_launch_on", False) and bool(getattr(self.drv, "_replay_tick", False))) or XB.plain(self, 4 * XB.PLAIN_S) is None:
            self._switch_due = False
            return False
        if any(f.batch is None for f in self.flights) or not self._defer_scan():
            self._switch_due = False
            return False
        if self.flights:
            self.collect()
        self._switch_due = True
        return True

    def _tick_scan_ok(self) -> bool:
        """nemochonk-1221 (k46e): a tick that is not the round's
        replay tick scans only when this round's after-launch scan has not run (device: exchange_now from after_launch AND from the
        idle / switched ticks, DSTEP v_scan 6-8 ms + v_tick 3.5-5.7 ms a round). The round = from one replay tick (``_defer_scan`` resets it) to
        the next; without replays (idle, a prefill, a stand-in) every tick scans as before.
        qwen-uebertrag-1223 (q1): a consumed round of the C++ decode RUN (``CascadeSwapDriver.tick_run`` sets ``_run_tick``) is a round of its OWN -- it
        never passes a replay tick, so the mark of the Python round in front of the RUN stood for the whole RUN (hundreds of rounds, Qwen's decode) and the
        exchange never scanned. The RUN's tick takes the mark back and scans: one tick a round, one scan a round."""
        if getattr(self.__dict__.get("drv"), "_run_tick", False):
            self._round_scanned = False
            return True
        if self.__dict__.get("after_launch_on", False) and self.__dict__.get("_round_scanned", False):
            # nemochonk-422b-1223: ... and a round ENDS. After the last round of an answer nothing reset the flag: nacht11, server idle:
            # 2 scans a minute, 30-40 experts a minute for 40 minutes. IDLE_SCAN_S after the last replay tick the ticks scan again, IDLE_STEP_S apart.
            now = time.monotonic()
            if BufSwapHost._gap_scan(self):
                return True
            if not self._ram_on() or (now - float(self.__dict__.get("_round_t", 0.0)) < IDLE_SCAN_S or now - float(self.__dict__.get("_idle_scan_t", 0.0)) < IDLE_STEP_S):
                STATS["tick_scans_skipped"] = STATS.get("tick_scans_skipped", 0) + 1
                return False
            self._idle_scan_t = now
            STATS["idle_scans"] = STATS.get("idle_scans", 0) + 1
        return True

    def _gap_scan(self) -> bool:
        """ds41-1229: behind the last round of an answer, before anybody asks for the next one, no card computes and this thread has nothing to do: one scan for every switch that has freed rows since the last one, as soon as
        all cards have answered its record. What it orders lands while the next request is on its way, and the scan beside that one's first round finds the rows free again. (The scheduler's own step alone, and not with
        somebody at its door: ``CascadeSwapDriver._somebody_waits`` ends the chain.)"""
        drv = self.__dict__.get("drv")
        if not getattr(drv, "_s2", False) or getattr(drv, "_dev_busy", False) or self.switched or not self._ram_on():
            return False
        from flliper.srt import formhp_graph_window as _gw

        if not _gw.prompts_beside_on() or drv._somebody_waits():
            return False
        n, ctl = int(STATS.get("switched_groups", 0)), getattr(drv, "control", None)
        ask = getattr(ctl, "acked_nowait", None) or getattr(ctl, "acked", None)
        if n == self.__dict__.get("_gap_n") or ask is not None and not bool(ask()):
            return False
        self._gap_n, self.front_due = n, False
        STATS["gap_scans"] = STATS.get("gap_scans", 0) + 1
        return True

    def _defer_scan(self) -> bool:
        """v19: True = this tick leaves its scan half (cpu_first_now + exchange_now) to :meth:`after_launch` -- only on a replay tick (the driver's
        ``_replay_tick``: the cascade's ``tick_deferred`` before the verify replay) with the switch on. A scan a replay tick left that no after_launch took
        is CAUGHT UP here, in front, at the next tick of any kind (``scan_catchups``): no boundary loses its scan. Everything before it in the tick --
        the book, collect, switch (the commit is the cascade's, at the boundary) -- is unchanged."""
        due = bool(self.__dict__.get("_scan_due", False))
        self._scan_due = False
        if not (self.__dict__.get("after_launch_on", False) and bool(getattr(self.drv, "_replay_tick", False))):
            if due:
                STATS["scan_catchups"] = STATS.get("scan_catchups", 0) + 1
            return False
        if due:
            STATS["scan_catchups"] = STATS.get("scan_catchups", 0) + 1
            return False
        self._scan_due = True
        self._round_t = time.monotonic()
        self._round_scanned = False      # k46e: a new round -- its after-launch scan is the one scan (_tick_scan_ok)
        STATS["scans_deferred"] = STATS.get("scans_deferred", 0) + 1
        return True

    def after_launch(self) -> int:
        """v19: the scan half of this round's replay tick, right after the replay launch (formhp_graph_window.after_replay, after the lagged
        round's heat, via CascadeSwapDriver.after_launch), on the scheduler thread beside the GPU round. It reads the host mirror of the tables the boundary
        committed, reserves rows no table points to (the running graph reads no buffer row), lands 5090 records on the host's COPY stream (``host_land``)
        and posts the peers' commands on the board -- nothing on the replay stream, no commit: what it launches switches at a later boundary, as a
        launch in the tick did. Without a due scan: nothing. -> groups launched."""
        if not self.__dict__.get("_scan_due", False):
            return 0
        self._scan_due = False
        self._forget_rows()
        self._round_t = time.monotonic()
        t0, c0 = time.perf_counter(), time.thread_time()
        n = 0
        sw, self._switch_due = bool(self.__dict__.get("_switch_due", False)), False
        self._nobody_lost()
        try:
            STATS["after_launch_scans"] = STATS.get("after_launch_scans", 0) + 1
            self._round_end = getattr(getattr(self.drv, "host", None), "replay_done_event", None) if round_end_on() else None
            if self._round_end is not None and self._round_end.query():
                STATS["round_end_before"] = STATS.get("round_end_before", 0) + 1      # (over before the search began)
            self._seen = self._sees_the_card() if self._round_end is not None and round_rest_on() else None
            if sw and not self._in_prefill():
                # nemochonk-1223: round R is on its way -- the switch goes behind it, stamped for the round after it; then the scan, if the round's budget still carries it
                if self.flights:
                    ready = [f for f in self.collect() if f.moves]
                    if ready:
                        rt, self.drv._replay_tick = bool(getattr(self.drv, "_replay_tick", False)), True      # on the stream of the rounds, the next one's number known
                        try:
                            self.switch(ready)
                        finally:
                            self.drv._replay_tick = rt
                    self.flights = [f for f in self.flights if f.moves or self._state(f) == "wait"]
                    if self.switched:
                        self._left_s = XB.round_ms() / 1e3 - (time.perf_counter() - t0)
                    _dstep.mark("v_switch")             # FORMHP-DSTEP: the switch by itself, the scan with its copies stays v_scan
            elif self.cpu_first and not self.__dict__.pop("_no_room", False):      # (ds41-1229: a scan ago the one call saw that no 3080 has a row besides its buffer row: a look at all rows less)
                n += int(self.cpu_first_now() or 0)
            if not self._in_prefill():
                n += MF.step(self)           # nemochonk-1223 FORMHP-MOVE-FIRST
            AC.step(self)                    # qwen-1223 FORMHP-AHEAD-COPY: the next victims' copies
            if self.xchg and not self._in_prefill():
                n += int(self.exchange_now() or 0)
                self._round_scanned = True   # k46e: the round's one scan ran -- the ticks of this round do not scan again
        finally:
            self._left_s = self._round_end = None
            self._scan_over = time.thread_time() if n else None       # (what this thread does from here on: :meth:`waits`)
            self._nobody_lost()
            self._p2p_flush()     # k46e: this round's card <-> card items out as one job a seat and direction, behind the replay just launched
            AC.settle(self)       # qwen-1223 FORMHP-AHEAD-COPY: .. as in the tick
            if sw:
                ms = (time.perf_counter() - t0) * 1e3
                STATS["round_n"] = int(STATS.get("round_n", 0)) + 1
                STATS["round_ms_sum"] = float(STATS.get("round_ms_sum", 0.0)) + ms
                STATS["round_ms_max"] = max(float(STATS.get("round_ms_max", 0.0)), ms)
                STATS["round_over"] = int(STATS.get("round_over", 0)) + int(ms > XB.round_ms())
            self._note_decided()
            _took("after_launch", t0, c0)
            self._wake_soon(0.05)     # nemochonk-1223: a round is running, its tick comes by itself -- the wake is for the case that no more rounds do (2 ms = a new timer thread a round)
        return n

    #: groups of experts that set out beside a round in any case: the exchange with the RAM / any other part of a scan
    LEAST_RAM, LEAST = 8, 2
    #: .. and in every so many scans cut short in a row the pairs behind the exchange with the RAM have their turn as well
    CUT_TURN = 4

    def _round_over(self, sent: int, least: int = LEAST) -> bool:
        """The round this scan runs beside is over, and the part of the scan that asks has sent ``sent`` groups, no fewer than it may in any case: every further one the card would wait for. The rest goes on beside the next
        round, from the layer this scan ends at.

        Behind a start and behind a new topic hundreds of experts change places in every round, and this thread is at it longer than the round lasts: DeepSeek-V4.1 with two experts of five in host RAM, the first 256 rounds
        behind two starts: 54 and 47 of 100 and 98 ms, the card stood 52 and 49. As many change places in a second when the exchange ends with the round, for the card does not wait in between. Outside of
        :meth:`after_launch` (no round, a round of the C++ engine) nobody is waited for: False."""
        end = self.__dict__.get("_round_end")
        if end is None or sent < least:
            return False
        if end is not True:
            soon = BufSwapHost._over_soon(self)
            if not soon and not end.query():
                return False
            self._round_end = True
            STATS["round_end_cuts"] = STATS.get("round_end_cuts", 0) + 1
            STATS["round_end_soon"] = STATS.get("round_end_soon", 0) + soon
        return True

    #: of so many rounds this thread knows how long it was busy behind the scan (:meth:`waits`)
    BEHIND_ROUNDS = 3

    def _sees_the_card(self) -> Optional[Tuple[float, int, int, Any, float]]:
        """In front of a scan: when, how many layers the card has begun by now, how many a round has, whom to ask again, and for how long this thread will be busy behind the scan. The card counts its layers
        itself: it asks the processor in every layer of every round, whether there is anybody in RAM or not, and numbers what it asks (formhp_door.door_seq). None = nobody counts, or no round has been over yet."""
        behind, tier = self.__dict__.get("_behind_s"), getattr(getattr(self.drv, "host", None), "cpu_tier", None)
        req = getattr(getattr(tier, "door", None), "req", None)
        if not behind or req is None:
            return None
        rest = max(behind) + float(getattr(self.drv, "late_gap", float)())            # (.. and the record of the switch has to be out a moment before the round is over)
        STATS["round_rest_ms"] = round(1e3 * rest, 2)
        return time.perf_counter(), int(req()), int(tier.layers_per_round), req, rest

    def _counts(self) -> Optional[Tuple[float, int, int, Any, float]]:
        """The same from now on, for a round nobody has counted from its scan on; None = nobody counts."""
        tier = getattr(getattr(self.drv, "host", None), "cpu_tier", None)
        req = getattr(getattr(tier, "door", None), "req", None)
        return None if req is None else (time.perf_counter(), int(req()), int(tier.layers_per_round), req, 0.0)

    def _over_soon(self) -> bool:
        """The card will be through with the round before this thread is through with what it has to do behind the scan: the card goes on as it has since the scan began.

        Behind the scan the thread hands on the tokens of the round before, and what has arrived is switched: with a scan that ended with the round the card stood that long. DeepSeek-V4.1 (UD-IQ1_S) in 5 120 rounds: the host
        came late to 71 of 256, had 4.0 and 3.5 ms to do behind the scan of those, and the card stood 9.1 ms behind each: 1.5 of the 26.8 ms of a round with one conversation, 4.0 of 35.8 with four. The switch was late as
        well: its record has to be with the partners before the round ends, in 97 of 100 it was not, and waited for the next launch.

        What the card does behind its last layer is not counted, it is the margin. A scan has the first half of the layers in any case: this thread may have been busy with something else once."""
        seen = self.__dict__.get("_seen")
        if seen is None:
            return False
        t, first, L, req, behind = seen
        at = int(req())
        left = first // L * L + L - at
        return 0 <= left <= L // 2 and left * (time.perf_counter() - t) <= behind * (at - first)

    def round_left(self) -> Optional[float]:
        """s until the card begins the last layer of the round this one's scan ran beside, as it has gone on since the scan began (:meth:`_over_soon`'s count); None = nobody counts, or it is over. (It is
        somewhere in the layer it has begun: in its middle, for all that is known.)"""
        seen = self.__dict__.get("_seen")
        if seen is None:
            return None
        t, first, L, req, _rest = seen
        at = int(req())
        left = first // L * L + L - at
        return max(0.0, left - 0.5) * (time.perf_counter() - t) / (at - first) if 0 <= left <= L // 2 and at > first else None

    def waits(self) -> None:
        """This thread has nothing to do any more but wait for the round (CascadeSwapDriver.late_switch): for how long it has computed since the scan's end. Only behind a scan that has sent somebody out, for only then there
        is something to switch; what it waited for the last loads is not counted, behind a scan cut short there is no time for that."""
        since, self._scan_over, missed = self.__dict__.get("_scan_over"), None, float(self.drv.__dict__.pop("_late_missed", 0.0))
        self._seen = None                      # (the count was this round's; one without a scan has none)
        if since is not None:
            # with the record that did not go out for want of time: without it the scans took its place for good, and every switch waited for the launch behind the next
            self.__dict__.setdefault("_behind_s", collections.deque(maxlen=self.BEHIND_ROUNDS)).append(time.thread_time() - since + missed)

    #: rounds an expert is on his way to a card, at the most (or more) in the count of :meth:`arrived`
    ARRIVE_MOST = 64

    def _note_decided(self) -> None:
        """Who sets out beside this round: the number of the next one goes with him."""
        rnd = int(getattr(getattr(self.drv, "host", None), "round_no", 0) or 0)
        for f in self.flights:
            f.rnd = f.rnd or rnd

    def arrived(self, rnd: int, flights: Optional[Sequence[_Flight]] = None) -> None:
        """The record of a switch is out, it holds from round ``rnd`` on: for how many rounds its experts were on their way, from the round beside which they set out (1 = the very next one finds them there).
        Only those who come to a card."""
        n = self.__dict__.setdefault("_arrive", [0] * (self.ARRIVE_MOST + 1))
        for f in self.switched if flights is None else flights:
            if f.rnd and not f.demote:
                n[min(self.ARRIVE_MOST, max(1, int(rnd) - f.rnd + 1))] += len(f.moves)

    def arrive_text(self) -> str:
        """The median and nine tenths of them since somebody asked last."""
        n, self._arrive = self.__dict__.get("_arrive") or [0], [0] * (self.ARRIVE_MOST + 1)
        total, up = sum(n), list(itertools.accumulate(n))
        if not total:
            return ""
        at = lambda q: next(i for i, u in enumerate(up) if u >= q * total)      # noqa: E731
        return f" | an expert is on his way for {at(0.5)} rounds, nine of ten for {at(0.9)} at the most ({total})"

    #: experts out of host RAM a scan of :meth:`late_switch`'s rounds brings up at the most: each reads 11 MB of the host's memory and writes as much for the one that goes down (DeepSeek-V4.1);
    #: 72 of them keep two channels of DDR4-3200 busy for some 35 ms, a round, and the processor computes out of the same memory
    RAM_A_USUAL_ROUND = 72

    @property
    def RAM_A_ROUND(self) -> int:
        """.. and beside what takes longer, accordingly more (``formhp_graph_window.times``)."""
        from flliper.srt import formhp_graph_window as _gw

        return _gw.times(self.RAM_A_USUAL_ROUND)

    def _landed(self, ready: Sequence[_Flight]) -> Set[Tuple[int, int]]:
        """(layer, card) where nothing is under way but ONE expert out of host RAM, and that one has arrived."""
        n: Dict[Tuple[int, int], int] = {}
        for f in self.flights:
            for m in f.moves:
                for t_ in {int(m[2]), int(m[4])} - {int(TIER_CPU)}:
                    n[(int(m[0]), t_)] = n.get((int(m[0]), t_), 0) + 1
        return {k for f in ready if len(f.moves) == 1 and int(f.moves[0][2]) == TIER_CPU for k in ((int(f.moves[0][0]), int(f.moves[0][4])),) if n.get(k) == 1}

    #: seconds :meth:`late_switch` waits for loads at the most, and the part of a round: the switch record has to be with the partners before the round ends
    LATE_S, LATE_PART = 0.02, 0.4
    #: a switch and its record cost by themselves what so many experts in it cost (1.2 ms, and 0.012 an expert: start 90), s an expert before one has been timed, and how many looks back the dearest one counts
    LATE_SET, LATE_EACH_S, LATE_LAST = 100, 2e-5, 8
    #: s between two looks at the loads beside a round that reads a prompt
    LATE_NAP_S = 0.002

    def _late_need(self, out: Any) -> float:
        """s from the end of :meth:`late_switch`'s waiting until the record is out and its books are done, if all who are on their way are switched by then, those the cards give to the RAM (``out``) among them."""
        each = max(self.__dict__.get("_late_each") or (self.LATE_EACH_S,))
        return each * (self.LATE_SET + sum(len(f.moves) for f in self.flights) + (len(out.run) + len(out.done) if out is not None else 0))

    def late_switch(self, launched: float, round_s: float, out_: Optional[Callable[[], None]] = None, over_at: Optional[float] = None) -> int:
        """The groups this round's scan loaded, switched while the round runs (stamped for the next one, as a switch behind the launch is): waits until all of them are there, at the most
        :data:`LATE_PART` of a round behind its launch. Nothing while a switch is out: one at a time, as ever. ``out_``: :meth:`switch`'s. -> groups switched.

        ``over_at`` (monotonic s): a round that reads a prompt, over by then. It is waited for as long as the record can still go out in time: what is not switched beside this round costs the next prompt a record, a switch and
        its record in front of its first round. That is what such rounds usually take, half of them are shorter: the card's own count of its layers says sooner when this one ends (:meth:`round_left`), and behind its end
        nobody waits and nothing is switched, for the prompt's token is there. (Beside an answer's rounds the last moment costs more than it brings: the card stood 0.4 ms longer a round for 0.05 ms less waiting for
        experts in RAM.)"""
        rf = self.__dict__.get("_ram_rf")
        out = rf if rf is not None and rf.on else None
        if not self.flights and not (out is not None and (out.run or out.done)) or self.switched or getattr(self.drv, "job", None) is not None or self._in_prefill() \
                or self.__dict__.get("pf2b_hold") is not None or self.__dict__.get("_probe") is not None:
            return 0
        self._forget_rows()
        end, t0 = launched + min(self.LATE_S, self.LATE_PART * max(0.0, round_s)), time.monotonic()
        over, need = None, 0.0
        if over_at is not None:
            from flliper.srt.layers.moe.formhp_swap_cascade import LATE_RECORD_GAP_S, LATE_RECORD_HAND_S

            over, need = getattr(getattr(self.drv, "host", None), "replay_done_event", None), self._late_need(out)
            end = float(over_at) - LATE_RECORD_GAP_S - need
            self._scan_over = None                 # (what this thread did behind the scan of a round that reads a prompt says nothing about an answer's: :meth:`waits`)
            seen, at = self.__dict__.get("_seen"), self._counts()
            if at is not None and (seen is None or seen[1] // seen[2] != at[1] // at[2]):
                self._seen = at                    # (no scan has counted this round from its beginning on)
        while True:
            if over is not None and over.query() or over_at is not None and time.monotonic() - end > self.LATE_NAP_S:
                STATS["late_reading_over"] = STATS.get("late_reading_over", 0) + 1      # (over, or no time for a record any more: the next step of the scheduler switches them)
                return 0
            ready = [f for f in self.collect() if f.moves]
            if out is not None and (out.run or out.done):
                k = len(self.flights)
                if self._ram_demote_ready(self._landed(ready)):
                    for f in self.flights[k:]:         # (no load, their bytes lie where they go: they are ready as they set out)
                        f.t_ready = f.t0
                        ready.append(f)
            now, left = time.monotonic(), None if over_at is None else self.round_left()
            if left is not None:
                end = min(end, now + left - LATE_RECORD_HAND_S - need)
            if len(ready) == sum(1 for f in self.flights if f.moves) and not (out is not None and out.run) or now >= end:      # (an order that broke off is nobody to wait for)
                break
            time.sleep(0.0005 if over_at is None else min(self.LATE_NAP_S, max(0.0005, end - now)))       # (a round that reads a prompt is long: the copies' own threads want the interpreter meanwhile)
        STATS["late_looks"] = STATS.get("late_looks", 0) + 1
        t1 = time.monotonic()
        STATS["late_wait_ms_sum"] = round(float(STATS.get("late_wait_ms_sum", 0.0)) + (t1 - t0) * 1e3, 1)
        if not ready:
            return 0
        rt, self.drv._replay_tick = bool(getattr(self.drv, "_replay_tick", False)), True          # on the stream of the rounds, the next one's number known (as in after_launch)
        try:
            n = len(ready) if self.switch(ready, out_) else 0
        finally:
            self.drv._replay_tick = rt
        self._late_line(len(self.flights), len(ready), sum(len(f.moves) for f in ready) if n else 0)
        if n:
            self._bufrow_note(ready)
            STATS["late_switches"] = STATS.get("late_switches", 0) + n
            STATS["late_reading"] = STATS.get("late_reading", 0) + int(over_at is not None)
        self.flights = [f for f in self.flights if f.moves or self._state(f) == "wait"]
        if n:
            self.__dict__.setdefault("_late_each", collections.deque(maxlen=self.LATE_LAST)).append((time.monotonic() - t1) / (self.LATE_SET + sum(len(f.moves) for f in ready)))
        return n

    #: what :meth:`_late_line` names of a second: loads, places filled, and every reason a load was not made
    LATE_KEYS = ("loads_host", "loads_peer", "ram_in", "ram_promotes", "ram_outs_beside", "ram_demotes", "ram_demotes_at_once", "ram_round_stops", "ram_copies_given_up", "ram_copies_lost", "xchg_up_free", "xchg_launched", "xchg_scans", "xchg_one_call", "xchg_no_buffer", "xchg_cpu_hot_full", "xchg_demote_no_standby", "promo_launched",
                 "promo_unadmitted", "promo_held", "xchg_budget_stops", "promo_budget_stops", "xchg_ring_pending_skips", "launch_vacated_waits", "lease_miss", "board_full", "order_pairs", "order_copies", "order_dropped",
                 "order_waits_for_ram", "order_no_ram_row", "order_launch_waits", "lent_fills", "lent_outs", "lent_no_standby", "lent_launch_waits", "prompt_first", "order_copy_lost", "order_lent_row", "order_straight", "order_due", "order_no_row", "xchg_push_moves", "xchg_push_failed", "station_moves", "station_waits", "card_groups", "ring_groups", "station_failed", "xchg_ways_off",
                 "late_looks", "late_switches")

    def _late_line(self, flights: int, ready: int, moves: int) -> None:
        """Once a second of rounds: how fast the experts follow, and what holds them (empty rows of the 5090, experts on the processor)."""
        d = self.__dict__.setdefault("_late_sec", {"t": time.monotonic(), "was": {}, "rounds": 0, "flights": 0, "ready": 0, "moves": 0})
        for k, v in (("rounds", 1), ("flights", flights), ("ready", ready), ("moves", moves)):
            d[k] += v
        now = time.monotonic()
        if now - d["t"] < 1.0:
            return
        try:
            T, SL = np.asarray(self.drv.executor.tables.tier_of), np.asarray(self.drv.executor.tables.slot_of)
            free = sum(len(self._spare_rows(l, TIER_HOST, T, SL, {}, keep_buffer=False)) for l in range(T.shape[0]))
            some = {k: STATS.get(k, 0) - d["was"].get(k, 0) for k in self.LATE_KEYS if STATS.get(k, 0) != d["was"].get(k, 0)}
            logger.info("FORMHP-BUFSWAP SECOND rounds=%d loaded=%d there=%d switched_moves=%d | 5090 rows free=%d experts on the processor=%d | %s", d["rounds"], d["flights"], d["ready"], d["moves"], free,
                        int((T == TIER_CPU).sum()), " ".join(f"{k}={int(v)}" for k, v in some.items()))
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.debug("FORMHP-BUFSWAP SECOND: %s", exc)
        self._late_sec = {"t": now, "was": {k: STATS.get(k, 0) for k in self.LATE_KEYS}, "rounds": 0, "flights": 0, "ready": 0, "moves": 0}

    def _no_buffer_at(self, l: int, tier: int) -> None:
        """(e18a) ``xchg_no_buffer`` by cell: WHICH (layer, card) had no unoccupied row when the scan counted (totals since the boot)."""
        d = self.__dict__.setdefault("_no_buffer_cells", {})
        k = (int(l), int(tier))
        d[k] = d.get(k, 0) + 1

    def no_buffer_text(self) -> str:
        """nemochonk-1219 (e18a), an instrument: WHERE the buffer row is missing -- (1) the cells without an unoccupied row NOW (the
        boot's census, read again: ``cells_no_row=n/cells by_tier=tier:n,... first=L<layer>/t<tier>,...``; tier 0 = the 5090), (2)
        the cells the scans counted ``xchg_no_buffer`` on since the boot (``no_buffer_by_tier=...`` ``no_buffer_top=L/t:count``).
        Device 20.12.2026 (the K/V ladder, launcher_boot_ncl11): the boot line said "every one of the 84 cells has an
        unoccupied row", a minute later xchg_no_buffer=5947 with xchg_buffer_restores=7 -- no line said on which card: a full 5090
        sends its coldest expert DOWN into a slower card's row, its ONLY one on a three-card rig, and that card counts every scan
        from then on (read from the code; this line is the evidence). One numpy count a cell, once a line (a minute). Never raises."""
        out = ""
        try:
            cells, bad = buffer_cells_without(self.drv)
            out += f" cells_no_row={len(bad)}/{cells}"
            if bad:
                by: Dict[int, int] = {}
                for _l, t in bad:
                    by[t] = by.get(t, 0) + 1
                out += " by_tier=" + ",".join(f"{t}:{n}" for t, n in sorted(by.items())) + " first=" + ",".join(f"L{l}/t{t}" for l, t in bad[:4])
        except Exception as exc:  # noqa: BLE001 -- a stand-in driver without tables: named, the counters still print
            out += f" cells_no_row=?({type(exc).__name__})"
        seen = self.__dict__.get("_no_buffer_cells") or {}
        if seen:
            by2: Dict[int, int] = {}
            for (_l, t), n in seen.items():
                by2[t] = by2.get(t, 0) + n
            top = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            out += (" no_buffer_by_tier=" + ",".join(f"{t}:{n}" for t, n in sorted(by2.items())) + f" no_buffer_cells={len(seen)}"
                    + " no_buffer_top=" + ",".join(f"L{l}/t{t}:{n}" for (l, t), n in top))
        return out

    def line(self) -> str:
        return ("FORMHP-BUFSWAP " + " ".join(f"{k}={(round(v, 1) if isinstance(v, float) else v)}" for k, v in STATS.items())
                + f" in_flight={len(self.flights)}" + self.no_buffer_text() + self.rates_text())

    def rates_text(self) -> str:
        """How fast the 5090's copies to and from every other card were since the last line (``DirectLanes.pairs_told``)."""
        told = getattr(getattr(getattr(getattr(self, "drv", None), "mailbox", None), "bar", None), "pairs_told", None)
        return f" xchg_rates={told()}" if callable(told) else ""
