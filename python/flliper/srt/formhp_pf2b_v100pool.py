# SPDX-License-Identifier: Apache-2.0
"""formhp_pf2b_v100pool -- formhp-pf2b-v100pool-1124 (144): the POOL of a V100 stage card in the layer-bound PF2b -- which views of its arena carry
the experts of its stage layers during an episode, what leaves and lands for it, and what comes back.

The V100's counterpart of formhp_pf2b_lbpool.plan_card (the 3080's pool rows), with the card's own means
(way rule of 21.11.: card -> card only inside ONE expert format, else H2D from the form
copy in the stage card's format):

  * a 1Cat expert call covers ONE arena view = at most 128 experts (formhp_v100_experts.MAX_EXPERTS_PER_LAYER; 96..101 rows a layer on the boots
    of 24.11.), so a stage layer (512 experts) is computed as the SUM of the library's call over its own view and the views of other layers --
    its POOL VIEWS -- whose residents left for the episode;
  * the record of (stage layer, expert e) lands under the SAME expert number e in a pool view: ``lib._prefill(pool layer, h, ids, w)`` then
    computes with the stage layer's weights. A pool view serves ONE stage layer (an expert number stands once in a view);
  * everything moves through the arena's own calls: ``V100Ingest.release_many``, ``FormStore.get_many`` (the ring in host RAM, behind it the 1Cat
    form file), ``ingest_form``, ``publish``. Only rows that carry an expert at the plan are used: what leaves a row gives its memory back, what
    lands takes it again -- the card needs no VRAM of its own for the pool;
  * the residents come back the same way into the same rows (:func:`back`), and :func:`proof` says whether the arena is the one of before.

Pure planning (:func:`plan`: lists and numbers, CPU tests) + three short executors over handed-in objects. No table of the host is touched here:
WHO tells the host's tables that a V100's rows carry other experts during the episode is the stage build's business (the episode's hold, like
the 3080's ROWS LEND mark)."""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

MARK = "FORMHP-PF2B-V100POOL"
FREE, LANDED, LIVE, LENT = 0, 1, 2, 3          # formhp_arena_1cat's slot states
#: records asked of the store in one ``get_many`` (its ring holds them until the copies ran: well below the smallest ring, 193 records)
BATCH = 64


class PoolRefused(RuntimeError):
    """The pool cannot be planned / placed (named); nothing was changed, or :func:`back` restores."""


@dataclasses.dataclass(frozen=True)
class Place:
    """The record of (``rec_layer``, ``expert``) in row ``slot`` of layer ``view``'s arena view, under the expert's own number."""
    rec_layer: int
    expert: int
    view: int
    slot: int


@dataclasses.dataclass(frozen=True)
class PoolPlan:
    stage: Tuple[int, ...]                        # the card's stage layers
    views: Dict[int, Tuple[int, ...]]             # stage layer -> (its own view, its pool views ...): the sum of the calls over them is the layer
    release: Dict[int, Tuple[int, ...]]           # pool layer -> the residents that leave it (expert numbers)
    land: Tuple[Place, ...]                       # the stage layers' records that land
    home: Tuple[Place, ...]                       # what comes back at the end: every released resident into its row
    live: Dict[Tuple[int, int], bool]             # (layer, row) -> the resident was published (LIVE) at the plan
    owner: Dict[int, Tuple[int, ...]]             # the pool layers' slot lists at the plan (the proof's reference)
    spare: Tuple[Tuple[int, int], ...] = ()       # rows of the pool that stay empty (asked for by ``spare``)

    @property
    def pool_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(self.release))

    def line(self, record_bytes: int = 0) -> str:
        n = len(self.land)
        gib = f" = {n * int(record_bytes) / float(1 << 30):.2f} GiB" if record_bytes else ""
        return (f"{MARK} stage layers {list(self.stage)}: {n} expert(s){gib} land in the rows of {len(self.home)} resident(s) of "
                f"{len(self.release)} pool layer(s) " + ", ".join(f"{L}<-{list(self.views[L][1:])}" for L in self.stage)
                + f"; {len(self.home)} come back at the end")


def plan(owner: Mapping[int, Sequence[int]], state: Mapping[int, Sequence[int]], stage_layers: Sequence[int], *, n_experts: int = 512,
         has: Optional[Callable[[int, int], bool]] = None, spare: int = 0) -> PoolPlan:
    """The pool of ``stage_layers`` on a card whose arena is ``owner`` / ``state`` ({layer: per row the expert number or -1 / the slot state}).

    Every stage layer keeps its residents in its own view; its other experts land in the rows of the residents of POOL layers. Pool layers are
    the card's layers that are no stage layer, each for one stage layer, taken fullest first (fewest views a layer). ``spare`` rows of the last
    stage layer's pool stay empty (the probe's double). ``has(layer, expert)`` = the form store serves that record: asked for everything that
    lands and everything that must come back. Refusals by name; nothing is touched here."""
    stage = [int(x) for x in stage_layers]
    if len(set(stage)) != len(stage) or not stage:
        raise PoolRefused(f"{MARK}: stage layers {stage} (none, or one twice)")
    lay = sorted(int(L) for L in owner)
    for L in stage:
        if L not in owner:
            raise PoolRefused(f"{MARK}: layer {L} is not on this card (layers {lay[0]}..{lay[-1]})")
    own = {L: [int(e) for e in owner[L]] for L in lay}
    for L in lay:
        if any(int(s) not in (FREE, LIVE) for s in state[L]):
            raise PoolRefused(f"{MARK}: layer {L} is not at rest (a row landed but not published, or lent)")
    free = sorted((L for L in lay if L not in stage), key=lambda L: (-sum(1 for e in own[L] if e >= 0), L))
    views: Dict[int, Tuple[int, ...]] = {}
    release: Dict[int, Tuple[int, ...]] = {}
    land: List[Place] = []
    home: List[Place] = []
    live: Dict[Tuple[int, int], bool] = {}
    spare_rows: List[Tuple[int, int]] = []
    for si, L in enumerate(stage):
        held = {e for e in own[L] if e >= 0}
        missing = [e for e in range(int(n_experts)) if e not in held]
        if has is not None:
            bad = [e for e in missing if not has(L, e)]
            if bad:
                raise PoolRefused(f"{MARK}: layer {L}: the form store serves no record of {len(bad)} expert(s) (first {bad[:4]})")
        want = len(missing) + (int(spare) if si == len(stage) - 1 else 0)
        rows: List[Tuple[int, int]] = []
        mine: List[int] = []
        while len(rows) < want:
            if not free:
                raise PoolRefused(f"{MARK}: layer {L}: {want} row(s) wanted, {len(rows)} found -- the card's other layers are used up "
                                  f"({len(stage)} stage layer(s) on {len(lay)} layers)")
            P = free.pop(0)
            res = [(slot, e) for slot, e in enumerate(own[P]) if e >= 0]
            if not res:
                continue
            if has is not None:
                gone = [e for _s, e in res if not has(P, e)]
                if gone:
                    raise PoolRefused(f"{MARK}: pool layer {P}: the form store serves no record of {len(gone)} resident(s) -- they could not come back")
            mine.append(P)
            release[P] = tuple(e for _s, e in res)
            for slot, e in res:
                rows.append((P, slot))
                home.append(Place(P, e, P, slot))
                live[(P, slot)] = int(state[P][slot]) == LIVE
        land += [Place(L, int(e), P, slot) for e, (P, slot) in zip(missing, rows)]
        spare_rows += rows[len(missing):]
        views[L] = tuple([L] + [P for P in mine if any(pl.view == P for pl in land[-len(missing):])] if missing else [L])
    return PoolPlan(tuple(stage), views, release, tuple(land), tuple(home), live, {P: tuple(own[P]) for P in release}, tuple(spare_rows))


# ---------------------------------------------------------------------------------------------------------------------------- the executors
def _sync(dev: Any, stream: Any = None) -> None:
    """Wait for what THIS work queued: the stream it ran on (the caller's current one when none was named) -- never the whole device. On a
    serving member the round stream stands in its armed wait for the host's next request; a device-wide synchronize would stand behind it."""
    if getattr(torch.device(dev), "type", "cpu") != "cuda":
        return
    (stream if stream is not None else torch.cuda.current_stream(dev)).synchronize()


def _held(ing: Any, L: int) -> List[int]:
    return [int(e) for e in ing.owner[L] if int(e) >= 0]


def split_text(sp: Optional[Dict[str, float]]) -> str:
    """"records read 812 | rows written 301 | waited for the card 540 ms" -- where a landing's time went ((152): the file / the ring, the arena's own
    calls, the copies)."""
    if not sp:
        return "-"
    return (f"records read {sp.get('read_ms', 0.0):.0f} | rows written {sp.get('ingest_ms', 0.0):.0f} | waited for the card "
            f"{sp.get('sync_ms', 0.0):.0f} ms")


def land(ing: Any, form: Any, items: Sequence[Place], dev: Any, stream: Any = None,
         publish: Optional[Callable[[int, int], bool]] = None, split: Optional[Dict[str, float]] = None) -> int:
    """Every item's record into its row, published (``publish(view, slot)`` False = landed only). Batches of :data:`BATCH`, each waited for
    before its ring slots go back. -> bytes. ``split`` (the caller's dict) gets the wall of the three parts: ``read_ms`` (the form store's
    ``get_many``: ring or file), ``ingest_ms`` (the arena's calls), ``sync_ms`` (the wait for the copies)."""
    moved = 0
    rd = ig = sy = 0.0
    for i in range(0, len(items), BATCH):
        part = list(items[i: i + BATCH])
        t0 = time.perf_counter()
        recs = form.get_many([(int(p.rec_layer), int(p.expert)) for p in part])
        t1 = time.perf_counter()
        rd += t1 - t0
        try:
            for p, rec in zip(part, recs):
                if rec is None:
                    raise PoolRefused(f"{MARK}: the form store has no record of layer {p.rec_layer} expert {p.expert}")
                ing.ingest_form(int(p.view), int(p.expert), form.views(rec), slot=int(p.slot), stream=stream)
                if publish is None or publish(int(p.view), int(p.slot)):
                    ing.publish(int(p.view), int(p.expert), stream=stream)
                moved += int(rec.numel())
        finally:
            t2 = time.perf_counter()
            ig += t2 - t1
            _sync(dev, stream)      # the copies out of the ring slots ran: the slots go back
            sy += time.perf_counter() - t2
            for p, rec in zip(part, recs):
                if rec is not None:
                    form.release_now(int(p.rec_layer), int(p.expert))
            if split is not None:
                split["read_ms"], split["ingest_ms"], split["sync_ms"] = rd * 1e3, ig * 1e3, sy * 1e3
    return moved


def place(pl: PoolPlan, ing: Any, form: Any, dev: Any, stream: Any = None, touched: Optional[List[int]] = None) -> Dict[str, Any]:
    """The episode's begin on the card: the pool layers' residents leave, the stage layers' records land. ``touched`` (the caller's list) gets every
    pool layer BEFORE anything of it moves -- what :func:`back` must restore whatever happens here. -> {release_ms, released, land_ms, bytes}."""
    t = time.perf_counter()
    n = 0
    for P in pl.pool_layers:
        if touched is not None:
            touched.append(P)
        es = _held(ing, P)
        n += len(es)
        if es:
            ing.release_many(P, es, stream=stream)
    _sync(dev, stream)
    t1 = time.perf_counter()
    sp: Dict[str, float] = {}
    moved = land(ing, form, pl.land, dev, stream, split=sp)
    return {"release_ms": (t1 - t) * 1e3, "released": n, "land_ms": (time.perf_counter() - t1) * 1e3, "bytes": moved, "split": sp}


def back(pl: PoolPlan, ing: Any, form: Any, dev: Any, stream: Any = None, touched: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The episode's end on the card: whatever stands in the (touched) pool layers leaves, every resident of the plan comes back into its row,
    published where it was. -> {back_ms, restored}."""
    t = time.perf_counter()
    lay = list(pl.pool_layers if touched is None else dict.fromkeys(int(x) for x in touched))
    for P in lay:
        es = _held(ing, P)
        if es:
            ing.release_many(P, es, stream=stream)
    _sync(dev, stream)
    items = [p for p in pl.home if p.view in lay]
    t1 = time.perf_counter()
    sp: Dict[str, float] = {}
    land(ing, form, items, dev, stream, publish=lambda v, s: bool(pl.live.get((int(v), int(s)), True)), split=sp)
    _sync(dev, stream)
    return {"back_ms": (time.perf_counter() - t) * 1e3, "restored": len(items), "release_ms": (t1 - t) * 1e3, "split": sp}


def proof(pl: PoolPlan, ing: Any) -> Optional[str]:
    """None = every pool layer's slot list is the plan's; else what differs (by name)."""
    wrong = [P for P in pl.pool_layers if tuple(int(x) for x in ing.owner[P]) != pl.owner[P]]
    return f"the slot lists of layer(s) {wrong} differ from the plan's" if wrong else None


def whole(lib: Any, pl: PoolPlan, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The stage layer's expert pass on this card alone: the library's call over the layer's own view and its pool views, summed (fp32 [T, H])."""
    vs = pl.views[int(layer)]
    acc = lib._prefill(int(vs[0]), h, ids, w).clone()
    for v in vs[1:]:
        acc += lib._prefill(int(v), h, ids, w)
    return acc
