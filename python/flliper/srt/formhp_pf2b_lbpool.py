# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (10): the EPISODE POOL of a layer-bound stage card -- plan, wire format, and the stage card's own computation.

A stage card computes its block of layers ALONE -- dense and MoE --, its experts are
the experts of ITS layers, loaded to ITSELF. A 3080's arena of one layer has
128..145 rows, a layer has 512 experts: the ~374 experts of a stage layer the card does not hold are placed, for the episode, in rows of the layers
the card does NOT compute. The routing tables do not change -- only the CONTENT of rows does; the rows' own experts are put back at the episode's
end, before the first decode round (a hard condition: prefill and decode run one after the other).

Three parts, one file (the stage card and the host must agree on every word of it):
* :func:`plan_card` (host, pure arithmetic over the host copy of the tier tables): which foreign layers of a card become POOL layers (their live rows
  take the missing experts of the stage layers, the hottest first), which are LENT whole to the stage (dense views + the stage's working memory,
  formhp_peer_rows), where every expert comes from (card -> card from the 5090 while its row is intact, else the form record from the host-RAM ring)
  and what must be put back.
* the pool table on the wire: a section BEHIND the dense manifest of the card (formhp_pf2b_stagesvc.pack_manifest; its reader ignores what follows
  its entries), int16 quadruples (stage layer, expert, pool layer, row).
* :class:`PoolTable` + :func:`pool_census` / :func:`pool_parts` (stage card): the MoE of a stage layer = the card's own tier call over the layer's own
  block + the SAME tier call over each pool block (``rt.experts(pool layer, ...)``: ``marlin_masked_moe`` over ``arenas.blocks[pool layer]`` -- a row
  is a row, the kernel does not know which layer's expert it carries). They are the ``census`` / ``parts`` of formhp_pf2b_sender.StageMoeLocal.

Switch ``FLLIPER_FORMHP_PF2B_LAYERBOUND`` (default ON; 0 = the multi-sender form the tree had before -- that form is
wrong (21.11.), it is kept only as the named fallback of a boot without the pieces below).
"""

from __future__ import annotations

import dataclasses
import os
import struct
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

MARK = "FORMHP-PF2B-LAYERBOUND"
#: formhp-pf2b-nosync-1124 (101): the keyword of ExpertTierMap.classify for a PF2b stage pass (FLLIPER_FORMHP_PF2B_NOSYNC=0 = the range read of before)
_NOREAD = {"noread": True}


def _noread() -> Dict[str, bool]:
    """Read per call: the runtime switch file turns (101) off as a whole."""
    from flliper.srt import formhp_blocking_sync as _bs

    return _NOREAD if _bs.pf2b_nosync("noread") else {}
ON_ENV = "FLLIPER_FORMHP_PF2B_LAYERBOUND"
#: word 1 (the expert column) of a ROWS cell of a layer-bound lend: the lent rows carry LIVE experts of the tier map on purpose (their content is the
#: episode's, the tables are not touched) -- the peer's guard "the place swap did not empty the tail" does not apply (formhp_peer_rows.apply)
LB_ROWS_MARK = -2
POOL_MAGIC = 0x50324650      # "PF2P"
_PH = struct.Struct("<IIq")  # magic, n quadruples, episode
_MH = struct.Struct("<IIq")  # the dense manifest's header (formhp_pf2b_stagesvc._MH)
_ME = struct.Struct("<iqqH")  # ... and its entry head (formhp_pf2b_stagesvc._ME); the key and the padding to 8 follow


def on() -> bool:
    return str(os.environ.get(ON_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


#: the stage links' wait for a credit / an arrival (s) and a stage card's wait for its pass threads (s). The defaults are the tree's (30 / 120): a stage whose
#: neighbour streams its experts from the NVMe takes longer per micro-batch than the pipeline of 08.11. was timed for -- a SETTING, so a slow first run ends with
#: its numbers instead of a timeout that hides them.
LINK_TIMEOUT_ENV = "FLLIPER_FORMHP_PF2B_LINK_TIMEOUT_S"
PASS_TIMEOUT_ENV = "FLLIPER_FORMHP_PF2B_PASS_TIMEOUT_S"


def timeout_s(env: str, default: float) -> float:
    try:
        v = float(str(os.environ.get(env, "") or default))
    except ValueError:
        return float(default)
    return v if v > 0 else float(default)


class PoolRefused(ValueError):
    """The cut gives a card a block it cannot hold layer-bound (named: card, layers, the experts without a row)."""


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the wire
# ---------------------------------------------------------------------------------------------------------------------------------------------

def pack_pool(items: Sequence[Tuple[int, int, int, int]], episode: int) -> bytes:
    a = np.asarray(list(items), dtype=np.int64).reshape(-1, 4)
    if a.size and (int(a.min()) < 0 or int(a.max()) > 32767):
        raise PoolRefused(f"{MARK}: a pool word outside int16 ({int(a.min())}..{int(a.max())})")
    return _PH.pack(POOL_MAGIC, int(a.shape[0]), int(episode)) + a.astype("<i2").tobytes()


def dense_end(buf: bytes) -> int:
    """The byte behind the dense manifest's last entry (0 for a buffer that is no dense manifest)."""
    if len(buf) < _MH.size:
        return 0
    _magic, n, _ep = _MH.unpack_from(buf, 0)
    o = _MH.size
    for _ in range(int(n)):
        if o + _ME.size > len(buf):
            return 0
        _layer, _off, _nb, kl = _ME.unpack_from(buf, o)
        o += _ME.size + int(kl) + ((-int(kl) - _ME.size) % 8)
    return o if o <= len(buf) else 0


def unpack_pool(buf: bytes) -> Optional[Tuple[int, np.ndarray]]:
    """``(episode, int [n, 4] of (stage layer, expert, pool layer, row))`` of the section behind the dense manifest; None = no pool section (a
    manifest of the multi-sender form)."""
    o = dense_end(buf)
    if o <= 0 or o + _PH.size > len(buf):
        return None
    magic, n, ep = _PH.unpack_from(buf, o)
    if magic != POOL_MAGIC:
        return None
    o += _PH.size
    if o + 8 * int(n) > len(buf):
        raise ValueError(f"{MARK}: the pool section names {n} entries, {len(buf) - o} B follow")
    return int(ep), np.frombuffer(buf, dtype="<i2", count=4 * int(n), offset=o).astype(np.int64).reshape(-1, 4)


STAGE_GROUP_ENV = "FLLIPER_FORMHP_PF2B_LB_STAGE_GROUP"


def stage_group() -> int:
    """formhp-pf2b-stagegroup-1123 (87): the micro-batches a stage card that LANDS experts itself runs as one group, layer by layer (default 8 = a
    16k piece of 2048-row blocks; 1 = block by block, the order of before). Plan 0a item 9 -- block by
    block a layer's stream would be landed again for every 2048-row block (the 5090's Z1B80 finding, on the stage card). Read by the stage card (its
    pass) AND by the host (how far behind its hand-overs it collects): one setting for both."""
    try:
        return max(1, int(float(os.environ.get(STAGE_GROUP_ENV, "8") or 8)))
    except ValueError:
        return 8


STREAM_MAGIC = 0x53324650    # "PF2S"
_SH = struct.Struct("<IIqqq")  # magic, n triples, episode, record bytes, block experts


def pack_stream(items: Sequence[Tuple[int, int, int]], episode: int, rec_bytes: int, block: int) -> bytes:
    """formhp-pf2b-stagestream-1123 (86): the STREAM table of a stage card -- behind its pool section: int64 triples (stage layer, expert, byte offset of
    the expert's form record in the shared Marlin ring), the record's bytes and the experts the stage's stream block holds (what the host reserved for it
    in the lent rows). The offsets stay valid for the episode: the host holds these ring slots until the rows went back."""
    a = np.asarray(list(items), dtype=np.int64).reshape(-1, 3)
    if a.size and int(a.min()) < 0:
        raise PoolRefused(f"{MARK}: a stream word below 0 ({int(a.min())})")
    return _SH.pack(STREAM_MAGIC, int(a.shape[0]), int(episode), int(rec_bytes), int(block)) + a.astype("<i8").tobytes()


def unpack_stream(buf: bytes) -> Optional[Tuple[int, np.ndarray, int, int]]:
    """``(episode, int64 [n, 3] of (stage layer, expert, ring offset), record bytes, block experts)`` of the section behind the pool section; None =
    no stream section (every expert of the card's stage layers has a row: the form before (86))."""
    o = dense_end(buf)
    if o <= 0 or o + _PH.size > len(buf):
        return None
    magic, n, _ep = _PH.unpack_from(buf, o)
    if magic != POOL_MAGIC:
        return None
    o += _PH.size + 8 * int(n)
    if o + _SH.size > len(buf):
        return None
    magic, m, ep, rec, block = _SH.unpack_from(buf, o)
    if magic != STREAM_MAGIC:
        return None
    o += _SH.size
    if o + 24 * int(m) > len(buf):
        raise ValueError(f"{MARK}: the stream section names {m} entries, {len(buf) - o} B follow")
    return int(ep), np.frombuffer(buf, dtype="<i8", count=3 * int(m), offset=o).astype(np.int64).reshape(-1, 3), int(rec), int(block)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the host's plan of one card
# ---------------------------------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class CardPool:
    card: int                                           # rank
    tier: int
    stage_layers: Tuple[int, ...]
    pool_layers: Tuple[int, ...]
    lent: Dict[int, int]                                # layer -> rows KEPT for experts (0: the whole layer is the stage's -- dense views + pool memory)
    pool: List[Tuple[int, int, int, int]]               # (stage layer, expert, pool layer, row): the table the stage card computes with
    p2p: List[Tuple[int, int, int, int, int]]           # DirectLanes.write_cross items: (src layer, expert, 5090 slot, dst layer, 3080 slot)
    ring: List[Tuple[int, int, int, int]]               # RawFill items: (src layer, expert, dst layer, dst row)
    back: List[Tuple[int, int, int, int]]               # RawFill items of the END: (layer, expert, layer, row) -- every overwritten row's own expert
    resident: int = 0                                   # experts of the stage layers the card holds anyway
    lent_rows: int = 0
    #: formhp-pf2b-xput-1123: the experts of this card's stage layers that ANOTHER stage card holds and writes here itself, card -> card over BAR1
    #: (ROWS XPUT): (stage layer, expert, pool layer, row, source card, source row). They are in ``pool`` too and in neither ``p2p`` nor ``ring``.
    peer: List[Tuple[int, int, int, int, int, int]] = dataclasses.field(default_factory=list)
    #: formhp-pf2b-stagestream-1123 (86): the experts of this card's stage layers that found NO row (stage layer, expert), in ``need`` order -- the card
    #: lands them itself, once per layer and piece, in waves out of the system RAM ring.
    #: ``stream_block`` = the experts its stream block holds (reserved in the lent rows); ``stream_at`` / ``stream_rec`` = the ring offsets the host
    #: holds for the episode (set at the placement: formhp_pf2b_lbswap._stream_hold)
    stream: List[Tuple[int, int]] = dataclasses.field(default_factory=list)
    stream_block: int = 0
    stream_at: List[Tuple[int, int, int]] = dataclasses.field(default_factory=list)
    stream_rec: int = 0

    def line(self, name: str = "") -> str:
        per = {}
        for l, _e in self.stream:
            per[l] = per.get(l, 0) + 1
        return (f"{MARK} PLAN card={name or self.card} tier={self.tier} stage_layers={len(self.stage_layers)} "
                f"[{self.stage_layers[0] if self.stage_layers else '-'}..{self.stage_layers[-1] if self.stage_layers else '-'}] resident={self.resident} "
                f"pooled={len(self.pool)} (card->card {len(self.p2p)}, 3080->3080 {len(self.peer)}, ring {len(self.ring)}) pool_layers={len(self.pool_layers)} "
                f"lent_layers={len(self.lent)} lent_rows={self.lent_rows} put_back={len(self.back)} streamed={len(self.stream)}"
                + (f" (per layer {min(per.values())}..{max(per.values())}, block {self.stream_block} experts: the card lands them itself out of the "
                   "system RAM ring, once per layer and piece)" if self.stream else ""))


def plan_card(card: int, tier: int, slots_of_layer: Mapping[int, int], slot_of: Mapping[Tuple[int, int], int], stage_layers: Sequence[int],
              tier_of: Any, host_slot_of: Any, heat: Any = None, *, host_tier: int = 0, lend_min_rows: int = 0, p2p: bool = True,
              peer_src: Optional[Mapping[Tuple[int, int], Tuple[int, int]]] = None, peer_layers: Sequence[int] = (), stream: bool = True,
              stream_block: int = 0, stream_work_rows: int = 0) -> CardPool:
    """``slots_of_layer[l]`` = rows of the card's arena of layer l; ``slot_of[(l, e)]`` = the row of every expert the card holds (X.CardArena.slot_of);
    ``tier_of`` / ``host_slot_of`` = the host copy of the tier tables ([L, E]); ``heat`` [L, E] or None (expert id order). ``lend_min_rows`` = rows
    (over all lent layers) the stage needs for its dense views and its working memory.

    formhp-pf2b-stagestream-1123 (86), plan 0a (the experts of a stage card = those of its layers, as many as there is room
    for, the rest in waves onto THIS card; 23.11., cut 24/12/12: experts are fetched from the ring in system RAM as on the 5090, where not
    everything fits either): a block whose experts do not all find a row is NOT refused. As many are placed as the card has rows beside what the stage
    itself needs (``lend_min_rows`` + ``stream_block`` rows for the block the rest is landed into); the rest is the card's STREAM list
    (:attr:`CardPool.stream`). Which are placed: every stage layer gets the same share of the rows (a layer's rest is what the card lands per piece --
    the block holds the largest), within a layer first the experts another CARD holds (they come card -> card),
    then by heat. :class:`PoolRefused` only when the card's foreign layers cannot even hold what the stage itself needs,
    or with ``stream`` off (the form before: every expert a row).

    formhp-pf2b-xput-1123 (plan 0a item 5): ``peer_src[(l, e)] = (card, row)`` = an expert of this card's
    stage layers that ANOTHER stage card holds in that row and can write here itself; ``peer_layers`` = the stage layers of those other cards. Such an expert
    is placed ONLY into a row of a layer that is no peer layer -- a row whose own expert belongs to the 5090's block --, and the pool layers are taken from
    those layers first. Why: the rows of a peer layer here hold exactly the experts the OTHER card needs; it gets them from here (its ``peer``), so at the
    episode's end it writes them back into these rows -- which then must hold nothing that has to travel the other way first (no cycle: every write of the
    exchange, at the begin and at the end, goes into a row whose content is already elsewhere or is a copy)."""
    T = np.asarray(tier_of)
    HS = np.asarray(host_slot_of)
    E = int(T.shape[1])
    stage = tuple(sorted({int(l) for l in stage_layers}))
    foreign = [int(l) for l in sorted(slots_of_layer) if int(l) not in stage]
    live: Dict[int, List[Tuple[int, int]]] = {l: [] for l in foreign}          # layer -> [(row, expert)] of the card's live experts
    for (l, e), s in slot_of.items():
        if int(l) in live:
            live[int(l)].append((int(s), int(e)))
    for v in live.values():
        v.sort()
    need: List[Tuple[int, int]] = []
    resident = 0
    for l in stage:
        mine = T[l] == int(tier)
        resident += int(mine.sum())
        miss = np.flatnonzero(~mine)
        if heat is not None:
            h = np.asarray(heat)[l]
            miss = miss[np.argsort(-h[miss], kind="stable")]
        need += [(l, int(e)) for e in miss.tolist()]
    # pool layers: the foreign layers with the most live rows, as many as the missing experts need; every other foreign layer is lent whole
    peer_l = {int(l) for l in peer_layers}
    psrc = {(int(l), int(e)): (int(c), int(r)) for (l, e), (c, r) in (peer_src or {}).items()}
    order = sorted(foreign, key=lambda l: (l in peer_l, -len(live[l]), l))
    pool_layers: List[int] = []
    cap = 0
    for l in order:
        if cap >= len(need):
            break
        pool_layers.append(l)
        cap += len(live[l])
    lent_layers = [l for l in foreign if l not in pool_layers]
    lent_rows = sum(int(slots_of_layer[l]) for l in lent_layers)
    block = 0
    if cap < len(need) or lent_rows < int(lend_min_rows):
        if not stream:
            raise PoolRefused(f"{MARK}: card {card} (tier {tier}) cannot hold {len(stage)} stage layers layer-bound: {len(need)} experts to place, "
                              f"{cap} live rows in {len(pool_layers)} pool layers, {lent_rows} rows left to lend of {int(lend_min_rows)} needed "
                              f"(dense views + working memory) -- a smaller block for this card (the cut), or the rest streamed (switched off)")
        # (86) the rest is streamed: the lent layers keep what the stage itself needs (+ the stream block), every other foreign layer is a pool layer
        # ``stream_work_rows``: what a stage that lands experts itself needs MORE of working memory (it runs a group of micro-batches layer by layer
        # and holds the group's streams meanwhile: formhp_pf2b_stagesvc._RealStage._group)
        reserve = int(lend_min_rows) + max(0, int(stream_block)) + max(0, int(stream_work_rows))
        rows_all = sum(int(slots_of_layer[l]) for l in foreign)
        if rows_all < reserve:
            raise PoolRefused(f"{MARK}: card {card} (tier {tier}) cannot hold {len(stage)} stage layers layer-bound: its {len(foreign)} other layers have "
                              f"{rows_all} rows, the stage alone needs {reserve} ({int(lend_min_rows)} dense views + working memory, "
                              f"{max(0, int(stream_block))} the stream block, {max(0, int(stream_work_rows))} a group's streams) -- a smaller block for "
                              "this card (the cut)")
        pool_layers, cap, lent_rows = [], 0, rows_all
        for l in order:
            if cap >= len(need):
                break
            if lent_rows - int(slots_of_layer[l]) < reserve:
                continue                                   # this layer stays lent (a smaller one behind it may still go)
            pool_layers.append(l)
            cap += len(live[l])
            lent_rows -= int(slots_of_layer[l])
        lent_layers = [l for l in foreign if l not in pool_layers]
    placed = set(need)
    stream_list: List[Tuple[int, int]] = []
    if cap < len(need):
        # every stage layer the same share of the rows (the smallest needs first: what one does not take the others share); within a layer the experts
        # a CARD holds first (another stage card's row, the 5090's slot: they come card -> card), then the hottest
        by_l: Dict[int, List[Tuple[int, int]]] = {}
        for x in need:
            by_l.setdefault(x[0], []).append(x)
        left, placed = cap, set()
        todo = sorted(by_l, key=lambda l: (len(by_l[l]), l))
        for i, l in enumerate(todo):
            q = min(len(by_l[l]), left // (len(todo) - i))
            on_card = [x for x in by_l[l] if x in psrc or (p2p and int(T[x[0], x[1]]) == int(host_tier) and int(HS[x[0], x[1]]) >= 0)]
            first = set(on_card)
            pick = on_card + [x for x in by_l[l] if x not in first]
            placed.update(pick[:q])
            left -= q
        stream_list = [x for x in need if x not in placed]
        per: Dict[int, int] = {}
        for l, _e in stream_list:
            per[l] = per.get(l, 0) + 1
        block = max(per.values())
        if int(stream_block) > 0:
            block = min(block, int(stream_block))
    rows = [(l, r, e_own) for l in sorted(pool_layers) for r, e_own in live[l]]
    pool, p2p_items, ring, back, peer_items = [], [], [], [], []
    # the experts another stage card sends: into the rows of the 5090's layers only (see above); what finds no such row comes from the ring like before
    free_rows = [x for x in rows if x[0] not in peer_l]
    other_rows = [x for x in rows if x[0] in peer_l]
    todo_need = [x for x in need if x in placed]
    from_peer = [(l, e) for l, e in todo_need if (l, e) in psrc]
    took = set(from_peer[:len(free_rows)])
    pairs = list(zip(from_peer[:len(free_rows)], free_rows))
    rest_rows = other_rows + free_rows[len(pairs):]
    pairs += list(zip([x for x in todo_need if x not in took], rest_rows))
    for (l, e), (pl, r, e_own) in pairs:
        pool.append((l, e, pl, r))
        if (l, e) in took:
            peer_items.append((l, e, pl, r) + psrc[(l, e)])
        elif p2p and int(T[l, e]) == int(host_tier) and int(HS[l, e]) >= 0:
            p2p_items.append((l, e, int(HS[l, e]), pl, r))
        else:
            ring.append((l, e, pl, r))
        back.append((pl, e_own, pl, r))
    for l in lent_layers:
        back += [(l, e_own, l, r) for r, e_own in live[l]]
    if any(not (0 <= e < E) for _l, e, _p, _r in pool):
        raise PoolRefused(f"{MARK}: card {card}: an expert id outside 0..{E - 1}")
    return CardPool(card=int(card), tier=int(tier), stage_layers=stage, pool_layers=tuple(sorted(pool_layers)), lent={int(l): 0 for l in lent_layers},
                    pool=pool, p2p=p2p_items, ring=ring, back=back, resident=resident, lent_rows=lent_rows, peer=peer_items, stream=stream_list,
                    stream_block=int(block))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the stage card
# ---------------------------------------------------------------------------------------------------------------------------------------------

HOST_TAKE_MIN_ENV = "FLLIPER_FORMHP_PF2B_LB_HOST_TAKE_MIN"


def host_take_min() -> int:
    """The smallest group of experts ONE (5090 stage layer, pool layer) pair of the 5090's pool carries: every pair is one more tier call of that
    layer, a handful of experts does not pay it. Default 8."""
    try:
        return max(1, int(float(os.environ.get(HOST_TAKE_MIN_ENV, "") or 8)))
    except ValueError:
        return 8


@dataclasses.dataclass(frozen=True)
class HostTake:
    """formhp-pf2b-hosttake-1124 (128): ONE expert of the 5090's stage layers that a stage card holds at the plan and gives up for the episode,
    taken card -> card into a row of the 5090 that carries an expert the 5090 itself wrote to a stage card (so the row's own expert lies there too)."""
    layer: int           # the 5090's stage layer the expert belongs to
    expert: int
    card: int            # the stage card that holds it at the plan ...
    row: int             # ... in this row of ITS block of ``layer`` (a pool row the ring fill overwrites after the take)
    pool_layer: int      # the 5090's block the expert is read into (a stage layer of a stage card: the 5090 does not compute it in the episode)
    pool_row: int
    own_expert: int      # the expert of ``pool_layer`` the tables name for that 5090 row
    home_card: int       # where the 5090 wrote that expert card -> card: the stage card ...
    home_layer: int      # ... and its pool row there, (home_layer, home_row) -- the row it comes back from at the episode's end
    home_row: int


def plan_host_take(cards: Sequence[CardPool], host_layers: Sequence[int], *, written: Optional[Mapping[int, Sequence[Tuple[int, int, int, int, int]]]] = None,
                   min_group: Optional[int] = None) -> List[HostTake]:
    """formhp-pf2b-hosttake-1124 (128), plan 0a item 5 ("TAUSCH statt Ueberschreiben ... danach liegt auf jeder Stufenkarte, was von ihren Schichten
    draufpasst" -- the 5090 is a stage card too): what the 5090 TAKES in exchange for what it gives.

    Free on the 5090 for the episode: the rows whose expert it wrote card -> card to a stage card (``CardPool.p2p``, ``written[card]`` = the items
    that really were written; default all) -- the expert lies on that card now, the 5090 does not compute its layer in the episode.
    On offer: the experts of the 5090's stage layers that a stage card holds in a pool row the RING fills (``CardPool.ring``; ``back`` names the row's
    own expert) -- still intact when the card -> card writes are done, overwritten by the fill right after. The rows the card -> card and the
    3080 <-> 3080 writes fill are overwritten before the take and are no offer.

    Which goes where: a 16k piece asks a layer for nearly every expert, so any expert of the 5090's layers is as good as another -- what counts is the
    number of tier calls. The free rows of ONE pool layer take experts of as FEW of the 5090's layers as possible (the layer with the most on offer
    first), groups below ``min_group`` are left out. Deterministic. -> the takes, in the order they are read."""
    hosts = {int(l) for l in host_layers}
    g_min = host_take_min() if min_group is None else max(1, int(min_group))
    free: Dict[int, List[Tuple[int, int, int, int, int]]] = {}        # pool layer -> [(5090 row, own expert, home card, home layer, home row)]
    offer: Dict[int, List[Tuple[int, int, int]]] = {}                  # 5090 stage layer -> [(card, expert, row)]
    for c in sorted(cards, key=lambda c_: int(c_.card)):
        done = c.p2p if written is None else written.get(int(c.card), ())
        for l, e, hs, pl, r in done:
            if int(l) not in hosts:
                free.setdefault(int(l), []).append((int(hs), int(e), int(c.card), int(pl), int(r)))
        own_of = {(int(l), int(r)): int(e) for l, e, _dl, r in c.back}
        for _l, _e, pl, r in c.ring:
            e_own = own_of.get((int(pl), int(r)))
            if int(pl) in hosts and e_own is not None and e_own >= 0:
                offer.setdefault(int(pl), []).append((int(c.card), int(e_own), int(r)))
    for v in free.values():
        v.sort()
    for v in offer.values():
        v.sort()
    out: List[HostTake] = []
    for pl in sorted(free, key=lambda l: (-len(free[l]), l)):
        rows = free[pl]
        while len(rows) >= g_min:
            hl = max(offer, key=lambda l: (len(offer[l]), -l), default=None)
            if hl is None or len(offer[hl]) < g_min:
                break
            k = min(len(rows), len(offer[hl]))
            for (hs, e_s, hc, hpl, hr), (card, he, crow) in zip(rows[:k], offer[hl][:k]):
                out.append(HostTake(layer=hl, expert=he, card=card, row=crow, pool_layer=pl, pool_row=hs, own_expert=e_s, home_card=hc,
                                    home_layer=hpl, home_row=hr))
            del rows[:k]
            del offer[hl][:k]
    return out


class PoolTable:
    """(stage layer, expert) -> (pool layer, row) as the stage card computes with it: per stage layer a list of ``(pool layer, int32 [E])`` -- the
    row of each expert in that pool layer's block, -1 = not there."""

    def __init__(self, items: Any, n_experts: int):
        a = np.asarray(items, dtype=np.int64).reshape(-1, 4)
        self.n_experts = int(n_experts)
        self.by: Dict[int, Dict[int, np.ndarray]] = {}
        seen_e, seen_r = set(), set()
        for l, e, p, r in a.tolist():
            if not (0 <= e < self.n_experts):
                raise ValueError(f"{MARK}: pool entry (layer {l}, expert {e}): expert outside 0..{self.n_experts - 1}")
            if (l, e) in seen_e:
                raise ValueError(f"{MARK}: pool entry (layer {l}, expert {e}) named twice")
            if (p, r) in seen_r:
                raise ValueError(f"{MARK}: pool row (layer {p}, row {r}) named twice")
            if p == l:
                raise ValueError(f"{MARK}: pool entry (layer {l}, expert {e}): a stage layer's own block is no pool block")
            seen_e.add((l, e))
            seen_r.add((p, r))
            self.by.setdefault(int(l), {}).setdefault(int(p), np.full(self.n_experts, -1, np.int32))[int(e)] = int(r)
        self.n = int(a.shape[0])
        self._dev: Dict[Tuple[int, str], List[Tuple[int, Any]]] = {}

    def layers(self) -> List[int]:
        return sorted(self.by)

    def has(self, layer: int) -> np.ndarray:
        out = np.zeros(self.n_experts, bool)
        for lut in self.by.get(int(layer), {}).values():
            out |= lut >= 0
        return out

    def luts(self, layer: int, device: Any) -> List[Tuple[int, Any]]:
        import torch

        key = (int(layer), str(device))
        got = self._dev.get(key)
        if got is None:
            got = self._dev[key] = [(p, torch.from_numpy(lut).to(device)) for p, lut in sorted(self.by.get(int(layer), {}).items())]
        return got


class StreamTable:
    """formhp-pf2b-stagestream-1123 (86): (stage layer, expert) -> byte offset of the expert's form record in the shared Marlin ring, as the stage card
    reads it: the experts of its stage layers that found no row. ``rec`` = a record's bytes, ``block`` = the experts the stage's stream block holds."""

    def __init__(self, items: Any, n_experts: int, rec: int, block: int):
        a = np.asarray(items, dtype=np.int64).reshape(-1, 3)
        self.n_experts, self.rec, self.block = int(n_experts), int(rec), max(1, int(block))
        self.by: Dict[int, Dict[int, int]] = {}
        for l, e, off in a.tolist():
            if not (0 <= e < self.n_experts):
                raise ValueError(f"{MARK}: stream entry (layer {l}, expert {e}): expert outside 0..{self.n_experts - 1}")
            if e in self.by.get(int(l), {}):
                raise ValueError(f"{MARK}: stream entry (layer {l}, expert {e}) named twice")
            if off < 0:
                raise ValueError(f"{MARK}: stream entry (layer {l}, expert {e}): ring offset {off}")
            self.by.setdefault(int(l), {})[int(e)] = int(off)
        self.n = int(a.shape[0])
        if self.n and self.rec <= 0:
            raise ValueError(f"{MARK}: the stream table names {self.n} experts and a record of {self.rec} B")
        self._dev: Dict[Tuple[int, str], Any] = {}

    def layers(self) -> List[int]:
        return sorted(self.by)

    def has(self, layer: int) -> np.ndarray:
        out = np.zeros(self.n_experts, bool)
        d = self.by.get(int(layer))
        if d:
            out[list(d)] = True
        return out

    def off(self, layer: int, expert: int) -> Optional[int]:
        return self.by.get(int(layer), {}).get(int(expert))

    def lut(self, layer: int, device: Any) -> Any:
        """bool [E] on ``device``: the experts of ``layer`` the card lands itself."""
        import torch

        key = (int(layer), str(device))
        got = self._dev.get(key)
        if got is None:
            got = self._dev[key] = torch.from_numpy(self.has(int(layer))).to(device)
        return got


class RingRecords:
    """The store of a stage card's stream (formhp_pf2b_lbswap.FormWave: ``get_many`` / ``release_after`` / ``release_now``) over the shared Marlin ring
    as this process maps it (``ring``: uint8, formhp_bufswap_peer's attached ring -- pinned system RAM, the SAME bytes the host's FormStore holds). A
    record is a view of the ring at the offset the table names; the host holds the slot for the episode, so nothing is taken and nothing given back."""

    def __init__(self, ring: Any, table: StreamTable):
        self.ring, self.table = ring, table
        self.stats = {"records": 0, "bytes": 0, "missing": 0}

    def get_many(self, keys: Sequence[Tuple[int, int]]) -> List[Any]:
        out: List[Any] = []
        n = int(self.ring.shape[0]) if hasattr(self.ring, "shape") else len(self.ring)
        rec = int(self.table.rec)
        for l, e in keys:
            off = self.table.off(l, e)
            if off is None or off + rec > n:
                self.stats["missing"] += 1
                out.append(None)
                continue
            out.append(self.ring[off: off + rec])
            self.stats["records"] += 1
            self.stats["bytes"] += rec
        return out

    def release_after(self, layer: int, expert: int, event: Any) -> None:
        return None

    def release_now(self, layer: int, expert: int) -> None:
        return None


def stage_wave(ring: Any, table: StreamTable, codec_fn: Callable[[int], Any], device: Any, *, tier_fn: Any = None, side: Optional[bool] = None,
               pool_ctx: Optional[Callable[[], Any]] = None, wave: int = 0) -> Any:
    """The stream of a stage card: formhp_pf2b_lbswap.FormWave (the 5090's own, device-independent) over :class:`RingRecords` -- a block of
    ``table.block`` experts, the layer's missing experts landed into it in waves and computed by the tier's Marlin call. ``pool_ctx()`` = the context
    the block is allocated in NOW (the stage's pool in the lent rows: formhp_peer_rows.stage_pool -- the card has no other room); ``side`` = the block
    carries the exact fp32 scale sidecars (None: as the record layout says; a 3080's own arena blocks carry none -- the stream block is like them)."""
    from flliper.srt import formhp_pf2b_lbswap as LS

    # a wave never above the block: the block is exactly what the host reserved for it in the lent rows (FormWave's block holds at least one wave)
    w = max(1, min(int(wave) or int(LS._env_f(LS.WAVE_ENV, 64)), int(table.block)))
    fw = LS.FormWave(RingRecords(ring, table), codec_fn, device, wave=w, tier_fn=tier_fn, n_experts=int(table.n_experts), cache=int(table.block))
    fw.cache_on = False             # the room cache is the 5090's (its lent room); a stage card has rows, not a room
    fw.side = side
    fw.keep_over = True             # a layer with more to land than the block holds keeps what fits, only the overflow goes in waves per call
    fw.layer_total = lambda l: len(table.by.get(int(l), ()))
    lays = table.layers()
    if pool_ctx is not None and lays:
        with pool_ctx():
            fw.prepare(lays[0])
    return fw


def pool_census(rt: Any, table: PoolTable, stream: Optional[StreamTable] = None) -> Callable[[int], Tuple[int, List[int], List[Tuple[int, int]]]]:
    """StageMoeLocal's ``census``: (experts of the layer this card holds -- own or in a pool row --, the experts it lands itself per piece (the stream
    table, (86)), the experts it cannot compute as (expert, tier code)). An expert that is neither the card's own nor in the pool nor in the stream
    table leaves the layer UNBOUND (named by the caller)."""
    def fn(layer: int) -> Tuple[int, List[int], List[Tuple[int, int]]]:
        tier_of = rt.tier_map.host_tables()[0]
        t = np.asarray(tier_of[int(layer)].cpu() if hasattr(tier_of[int(layer)], "cpu") else tier_of[int(layer)]).astype(np.int64).reshape(-1)
        own = t == int(rt.my_tier)
        pooled = table.has(int(layer))[: t.shape[0]]
        streamed = stream.has(int(layer))[: t.shape[0]] & ~own & ~pooled if stream is not None else np.zeros(t.shape[0], bool)
        foreign = [(int(e), int(t[e])) for e in np.flatnonzero(~own & ~pooled & ~streamed).tolist()]
        return int(own.sum()) + int((pooled & ~own).sum()), [int(e) for e in np.flatnonzero(streamed).tolist()], foreign

    return fn


def pool_parts(rt: Any, table: PoolTable, wave: Any = None, stream: Optional[StreamTable] = None) -> Callable[..., Tuple[Any, Any]]:
    """StageMoeLocal's ``parts``: ``(own, pool)`` -- the card's tier call over the layer's own block (formhp_pf2b_sender.peer_tier_partial's calls) and
    the same tier call over every pool block that carries experts of the layer. Lanes that are not in a block carry slot -1 and weight +0.0.
    (86) ``wave`` + ``stream``: the lanes of the experts the stream table names are computed by the card's stream (:func:`stage_wave`) and added to the
    pool's share -- own + pool + streamed is the layer's full MoE."""
    import torch

    from flliper.srt.formhp_worker_forward import tier_inputs

    def fn(layer: int, h: Any, ids: Any, w: Any, host_rows: Any = None):
        dev = rt.device
        if h.device != dev:
            h, ids, w = h.to(dev), ids.to(dev), w.to(dev)
        cls = rt.tier_map.classify(int(layer), ids, **_noread())     # (101) no range read: the stage thread does not wait for the card at every layer
        slots, weights = tier_inputs(cls, rt.my_tier, w)
        mine = slots >= 0
        own = rt.experts(int(layer), h, slots, weights)
        pool = None
        safe = ids.clamp(min=0).long()
        wf = w.to(torch.float32)
        for p, lut in table.luts(int(layer), dev):
            s = lut[safe]
            ok = (s >= 0) & (ids >= 0) & ~mine
            s = torch.where(ok, s, torch.full_like(s, -1)).to(torch.int32)
            part = rt.experts(int(p), h, s, torch.where(ok, wf, torch.zeros_like(wf)))
            pool = part if pool is None else pool + part
        if wave is not None and stream is not None and int(layer) in stream.by:
            want = stream.lut(int(layer), dev)[safe] & (ids >= 0) & ~mine
            rest = wave(int(layer), h, ids, w, want)
            if rest is not None:
                rest = rest.to(torch.float32)
                pool = rest if pool is None else pool.to(torch.float32) + rest
        return own, pool

    return fn
