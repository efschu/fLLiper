# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S3 -- the 3080's buffer-swap loader: the card copies its new experts ITSELF from the shared Marlin form ring into its buffer row.

Over the card's own link, straight out of the host's shared ring -- no mailbox, no PREPARE / LAND record. The bytes go
through the SAME writer as the host's form landing (:func:`formhp_swap_cascade.land_records`: one H2D per field and expert, the exact scales by the
exact-scale rule), on the card's own copy stream, behind the last switch's event (a round launched before that switch may still read a row it vacated).

Driven at the card's round boundary (:meth:`PeerBufferLoader.at_round`: one head read when nothing is queued) -- no thread of its own, no polling period
(idle load is removed, not clocked). A load's answer goes to the lane board only after its copy completed AND the card's own scale gate
(``gs13`` / ``gs2`` of the row finite) passed; a failed load is answered FAIL for that one command.
"""

from __future__ import annotations

import contextlib as _contextlib
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_push as PUSH
from flliper.srt.layers.moe import formhp_card_station as ST
from flliper.srt.layers.moe import formhp_peer_ram as RAM
from flliper.srt.layers.moe import formhp_v100_bytes as VB
from flliper.srt.layers.moe import formhp_v100_copies as VC
from flliper.srt.layers.moe.formhp_copy_gate import Turns


def shadow_claim(data: Any, layer: int, expert: int, row: int) -> None:
    """formhp-buffer-swap-1119 S5, before the copy: a foreign shadow on ``row`` is stale once the row is overwritten (``PeerSwapData._shadow_invalidate``)."""
    fn = getattr(data, "_shadow_invalidate", None)
    if fn is not None:
        fn([(0, int(layer), int(expert), int(row))])


def shadow_drop_row(data: Any, layer: int, row: int) -> None:
    """formhp-pf2b-layerbound-1121 (3), before a RAW landing: the row is about to carry bytes that are NO expert of this layer's book -- a shadow copy
    sitting on it leaves the book, and no incoming expert is noted for the home (``_shadow_invalidate`` would note one). Never raises."""
    at = getattr(data, "_shadow_at", None)
    sh = getattr(data, "_shadow", None)
    if at is None or sh is None:
        return
    held = at.pop((int(layer), int(row)), None)
    if held is not None and sh.get((int(layer), int(held))) == int(row):
        del sh[(int(layer), int(held))]


#: formhp-buffer-swap-1119 (P2B68 / P2B69: both 3080s died at the first switch with a 3080 destination -- 'no DOWN slot carries its bytes'): the first commands a
#: card answers are logged with the thread, so the next boot shows whether the copy was booked where the COMMIT looks
_BOOK_LOG: Dict[int, int] = {}


def shadow_book(data: Any, cmd: Any) -> None:
    """formhp-buffer-swap-1119 S5, after the copy completed and passed the gate: the row carries a READY copy of the expert while the tables still name its old
    home -- the shadow book of ``PeerSwapData`` (formhp-shadow-card-1111), which lets the switch's COMMIT flip without a copy (``commit``: ``_shadow`` hit)."""
    sh = getattr(data, "_shadow", None)
    at = getattr(data, "_shadow_at", None)
    if sh is None or at is None:
        raise LN.LaneError("the card has no shadow book: a landed buffer row could not be switched without a copy")
    l, e, r = int(cmd.layer), int(cmd.expert), int(cmd.dst_row)
    old = sh.get((l, e))
    if old is not None and old != r and at.get((l, old)) == e:
        del at[(l, old)]
    sh[(l, e)] = r
    at[(l, r)] = e
    n = _BOOK_LOG[id(data)] = _BOOK_LOG.get(id(data), 0) + 1
    if n <= 12:
        import logging

        logging.getLogger(__name__).info("FORMHP-BUFSWAP booked seat=%s data=%x thread=%s seq=%d (layer %d, expert %d) -> row %d (shadow book %d entries)",
                                         getattr(data, "seat", "?"), id(data), _threading.current_thread().name, int(cmd.seq), l, e, r, len(sh))


def comes_along(block: Any, row: int) -> Dict[str, torch.Tensor]:
    """What an expert in row ``row`` of a 3080's arena takes with him to another card, by the fields every card has a place for (``formhp_swap_direct``). ``block`` can have more: the ggml types of a GGUF row are the
    layer's, they stand in every row since the arena was made."""
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    return {f: getattr(block, f)[int(row)] for f in sd._fields()}


def down_of(share: Any, layer: int, gu: Any) -> Any:
    """The down part of the CPU row whose gate / up part is ``gu`` (a view of the shared cold file)."""
    off = int(gu.data_ptr()) - int(share.base_ptr())
    r = np.nonzero(np.asarray(share.offs[int(layer), :, 0]) == off)[0]
    if r.size != 1:
        raise LN.LaneError(f"layer {layer}: no CPU row starts at byte {off} of the cold file")
    return share.flat[int(share.offs[int(layer), int(r[0]), 1]):]


def landing_ring(ld: Any, lanes_path: str) -> None:
    """formhp-pd-1227: this card can send a row of its arena into the host's landing memory (``LN.RING_LANDING``), attached when it is first asked to."""
    def open_(ring_id: int) -> Any:
        from flliper.srt.layers.moe.formhp_landing import landing_path
        from flliper.srt.layers.moe import formhp_formstore as FS

        if int(ring_id) == LN.RING_HELP:
            from flliper.srt.formhp_pd_here import open_part

            open_part(ld, lanes_path)
            return np.zeros(1, np.uint8)

        path = landing_path(lanes_path)
        if int(ring_id) != LN.RING_LANDING or not _os.path.exists(path):
            return None
        ld._landing = FS.PinnedBlock.attach(path, _os.path.getsize(path))
        return ld._landing.t

    ld.loader.open_ring = open_


def row_to_landing(share: Any, block: Any, row: int, layer: int, to: Any, stream: Any) -> Any:
    """Arena row ``row`` into the landing place ``to`` -> the event behind the copy. (As a row of the cold file: the down part behind the gate / up part.)"""
    from flliper.srt.layers.moe.formhp_ram_refill import row_to_ram

    ng = int(np.prod(share.geometry_of(int(layer))[0]))
    return row_to_ram(block, int(row), int(layer), to[:ng], to[ng:], stream)


#: commands that copy nothing when they are begun: the bytes lie there already, another card brings them, or this one sends them when that one says so. (They take their turn then: ``_write_out``. So does a TAKE that waits
#: for what another card lays into a landing area: ``_place``, ``_out_of_place``.)
NO_COPY = frozenset((LN.RING_P2P_BOOK, LN.RING_P2P_OUT, LN.RING_P2P_TAKE, LN.RING_HELP))


def stays(ld: Any, layer: int, src: Any, ring_id: int) -> bool:
    """Does this command go over the lane's own stream, whoever is under way? Copies change streams, nothing else does: torch keeps its memory by stream, so whatever is computed on the card would take it once more, and nobody
    has booked that. (The scales beside a record: ``land_sides``; another form: ``formhp_card_reform``; a slot that is no copy of the record; a layer's first expert, on whom the kernels are tried.) A row that the engine or a
    page-locked one carries (``formhp_peer_ram``) stands in the card's queue in pieces already, and may begin later than here; and the card computes no round while a pipeline fills and puts back (RAW)."""
    ring_id, ing, ram = int(ring_id), getattr(ld, "ing", None), getattr(ld, "ram", None)
    if ring_id in (LN.RING_MARLIN_RAW, LN.RING_CKPT) or ring_id in (LN.RING_RAM_IN, LN.RING_RAM_OUT) and ram is not None and ram.takes(src, ld.stream):
        return True
    if ing is None:                                       # a 3080
        return ring_id == LN.RING_MARLIN and any(getattr(ld.data.arenas.blocks[int(layer)], f, None) is not None for f in ("gs13_f32", "gs2_f32"))
    if int(layer) in (getattr(getattr(ing, "x", None), "_pending_numeric", None) or ()):
        return True
    if ring_id in (LN.RING_STATION_GIVE, LN.RING_STATION_TAKE):
        return not src[4] and card_paths(ld.data).station.ref is not None
    return ring_id in (LN.RING_MARLIN, LN.RING_RAM_IN) and not getattr(ing, "rows_are_records", False)


def in_turns(ld: Any) -> Callable[..., Any]:
    """``ld._land`` for its lane, the experts one behind the other in the card's copy engine (``formhp_copy_gate.Turns``)."""
    ld.turns = Turns()

    def land(layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        if int(ring_id) in NO_COPY or int(ring_id) == LN.RING_STATION_TAKE and src[3]:
            return ld._land(layer, expert, row, src, ring_id)
        with ld.turns.of(ld, stays(ld, layer, src, ring_id)):
            return ld._land(layer, expert, row, src, ring_id)

    return land


class PeerBufferLoader:
    """``data`` = the card's :class:`formhp_swap_cascade.PeerSwapData` (its Marlin arena blocks + codec), ``board`` / ``seat`` its lane, ``ring`` the mapped
    shared Marlin ring (uint8 tensor), ``stream`` the card's copy stream (None = a new one on the arena's device)."""

    def __init__(self, data: Any, board: LN.LaneBoard, seat: int, ring: torch.Tensor, stream: Optional[Any] = None):
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        self.SC = SC
        self.data = data
        self.stream = stream
        if self.stream is None and torch.cuda.is_available():
            dev = self._device()
            self.stream = torch.cuda.Stream(device=dev) if dev is not None and dev.type == "cuda" else None
        self._plans: Dict[int, Tuple[Any, Any]] = {}
        #: formhp-pf2b-layerbound-1121 (3): raw landings answered DONE (LN.RING_MARLIN_RAW: the row is written, nothing booked)
        self.raw_done = 0
        #: nemochonk-1221 (k46e): bookings of rows the host wrote card to card (LN.RING_P2P_BOOK: no bytes, the empty view)
        self.p2p_booked = 0
        rings = {LN.RING_MARLIN: ring, LN.RING_MARLIN_RAW: ring, LN.RING_P2P_BOOK: ring[:0]}
        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        self.share = SHARE["share"]                         # formhp-422b-1222: the way back into the host's RAM
        if self.share is not None and (getattr(self.share, "pinned", False) or staged_on()):
            rings[LN.RING_RAM_OUT] = rings[LN.RING_RAM_IN] = self.share.flat
        self.ram = data._ram = RAM.Ram(self.share)
        if card_paths(data) is not None:
            rings[LN.RING_P2P_IN], rings[LN.RING_P2P_TAKE] = card_sources(), PUSH.Others()
            rings[LN.RING_STATION_GIVE] = rings[LN.RING_STATION_TAKE] = ST.Words()
        self.takes = PUSH.Kept()
        self.ram_out = 0
        self.loader = LN.SeatLoader(board, seat, rings, in_turns(self),
                                    gate=self._gate, booked=self._booked)

    def _booked(self, cmd: Any) -> None:
        """A landed command before its DONE: a buffer-swap load books its row as a ready copy of ``(layer, expert)`` (the switch then flips without a
        copy); a RAW landing books NOTHING -- the row carries what the command put there, the tables and the shadow book do not name it."""
        if int(cmd.ring_id) == LN.RING_MARLIN_RAW:
            self.raw_done += 1
            return
        if int(cmd.ring_id) in (LN.RING_LANDING, LN.RING_HELP, LN.RING_STATION_GIVE):
            return
        if int(cmd.ring_id) in (LN.RING_RAM_OUT, LN.RING_RAM_IN):
            self.ram.settle(cmd.seq)                      # (raises where nothing came: FAIL)
        if int(cmd.ring_id) == LN.RING_RAM_OUT:
            self.ram_out += 1
            return
        if int(cmd.ring_id) in (LN.RING_P2P_TAKE, LN.RING_STATION_TAKE):
            self.takes.settle(cmd.seq)                    # (raises where nothing came: the lane answers FAIL, the row is nobody's)
        shadow_book(self.data, cmd)

    def _device(self) -> Optional[torch.device]:
        try:
            b = self.data.arenas.blocks[0]
            for f in self.SC.block_fields(b):
                return getattr(b, f).device
        except Exception:  # noqa: BLE001
            return None
        return None

    def _codec(self, layer: int) -> Any:
        c = self.data.mailbox.codec
        return c.for_layer(int(layer)) if hasattr(c, "for_layer") else c

    def _plan(self, layer: int) -> Tuple[Any, Any]:
        p = self._plans.get(int(layer))
        if p is None:
            pd = self.SC.record_land_plan(self.data.arenas.blocks[int(layer)], self._codec(layer))
            if pd is None:
                raise LN.LaneError(f"layer {layer}: the arena block does not match the Marlin record layout")
            p = self._plans[int(layer)] = pd
        return p

    def _land(self, layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        if int(ring_id) == LN.RING_P2P_BOOK:
            # k46e: the host wrote this row card to card (its moves job is done before it posts this): nothing to copy -- the row is claimed for
            # (layer, expert) here and booked as its ready copy after the scale gate (_booked), so the switch's COMMIT flips it without a DOWN slot
            shadow_claim(self.data, layer, expert, row)
            self.p2p_booked += 1
            return None
        if int(ring_id) == LN.RING_P2P_TAKE:              # the card that holds the expert writes it into this row, once this card's rounds are through with it (formhp_card_push)
            shadow_claim(self.data, layer, expert, row)
            seen, lo = getattr(self.data, "_flip_ev", None), self.loader
            return self.takes.add(lo.cmd.seq, PUSH.Take(lo.board, lo.seat, lo.cmd.seq, src, lambda: seen is None or bool(seen.query())))
        if int(ring_id) == LN.RING_RAM_OUT:
            from flliper.srt.layers.moe.formhp_ram_refill import row_to_ram

            block, down = self.data.arenas.blocks[int(layer)], down_of(self.share, layer, src)
            beside = self.ram.out_of(self.loader.cmd.seq, RAM.Row(block, row), layer, src, down, self.stream)
            return row_to_ram(block, int(row), int(layer), src, down, self.stream) if beside is None else beside
        if int(ring_id) == LN.RING_LANDING:
            return row_to_landing(self.share, self.data.arenas.blocks[int(layer)], row, layer, src, self.stream)
        if int(ring_id) == LN.RING_HELP:
            return None
        if int(ring_id) == LN.RING_STATION_GIVE:          # this card's row into a place of a V100's landing area
            block, (seat, k, _by, _seq, _raw) = self.data.arenas.blocks[int(layer)], src
            return self._issue(lambda: card_paths(self.data).station.put(seat, int(layer), k, comes_along(block, row)))
        if int(ring_id) == LN.RING_STATION_TAKE:          # .. and out of one, once the V100 has laid the expert there
            seat, k, by, seq, _raw = src
            return self.takes.add(self.loader.cmd.seq, ST.After(self.loader.board, by, seq, lambda: self._out_of_place(layer, expert, row, seat, k)))
        if int(ring_id) not in (LN.RING_MARLIN, LN.RING_MARLIN_RAW, LN.RING_RAM_IN, LN.RING_P2P_IN):
            raise LN.LaneError(f"a 3080 loads Marlin records only (ring {ring_id})")
        block, beside = self.data.arenas.blocks[int(layer)], None
        if int(ring_id) == LN.RING_RAM_IN:
            from flliper.srt.layers.moe.formhp_ram_refill import ram_to_row

            down, seq = down_of(self.share, layer, src), self.loader.cmd.seq

            def put() -> None:
                nonlocal beside
                beside = self.ram.into(seq, RAM.Row(block, row), layer, expert, src, down, self.stream)
                if beside is None:
                    ram_to_row(block, int(row), int(layer), src, down)
        elif int(ring_id) == LN.RING_P2P_IN:
            def put() -> None:
                card_paths(self.data).pull(src[0], int(layer), src[1], comes_along(block, row))
        else:
            plan, dev = self._plan(layer)

            def put() -> None:
                self.SC.land_records(block, plan, [src], [int(row)], self._codec(layer))
        if int(ring_id) == LN.RING_MARLIN_RAW:
            shadow_drop_row(self.data, layer, row)      # whatever shadow sat on this row is overwritten; the record is no expert of this layer's book
        else:
            shadow_claim(self.data, layer, expert, row)
        ev = self._issue(put, behind=getattr(self.data, "_flip_ev", None))   # the row a previous switch vacated: rounds launched before that switch may still read it
        return ev if beside is None else beside

    def _issue(self, put: Any, behind: Any = None) -> Any:
        """``put()`` on this card's copy stream, behind ``behind`` -> the event of its last byte."""
        with self.turns.of(self):
            return self._go(put, behind)

    def _go(self, put: Any, behind: Any) -> Any:
        st = self.stream
        if st is None:
            put()
            return None
        with torch.cuda.stream(st):
            if behind is not None:
                st.wait_event(behind)
            try:
                put()
            except Exception:
                LN.wait_through(st, "a card's copies")          # (answered FAIL: nobody may think the row, or the place in a landing area, free while bytes are on their way into it)
                raise
            ev = torch.cuda.Event()
            ev.record(st)
        return ev

    def _out_of_place(self, layer: int, expert: int, row: int, seat: int, k: int) -> Any:
        block = self.data.arenas.blocks[int(layer)]
        shadow_claim(self.data, layer, expert, row)
        return self._issue(lambda: card_paths(self.data).station.get(seat, int(layer), k, comes_along(block, row)),
                           behind=getattr(self.data, "_flip_ev", None))

    def _gate(self, layer: int, row: int) -> bool:
        block = self.data.arenas.blocks[int(layer)]
        rows = [(getattr(block, f, None), int(row), f"layer={layer} row={row} {f}") for f in ("gs13", "gs2")]
        rows = [r for r in rows if isinstance(r[0], torch.Tensor)]
        if not rows:
            return True
        try:
            self.SC.tensor_rows_scale_gate(rows, f"BUFSWAP peer seat{self.loader.seat} layer {layer} row {row}")
        except Exception:  # noqa: BLE001 -- ScaleNonfiniteError and any read failure: the row is not switched to
            return False
        return True

    def at_round(self) -> int:
        """The card's round boundary: answer finished loads, issue new ones. Never blocks (CUDA event queries only)."""
        return self.loader.poll()


class V100BufferLoader:
    """formhp-buffer-swap-1119 S4: the V100 member's side of a lane (a V100 cannot run Marlin -- sm70 -- it loads the 1Cat form). ``ing`` = the member's
    1Cat arena ingest (``formhp_arena_1cat.V100Ingest``: ``ingest_form(L, e, fields, slot=, stream=)`` -- the claim of the row's backing, the fence of a
    vacated row, the six H2D copies, the slot's owner / LANDED state), ``fields`` = the record layout of the 1Cat form file (its header's ``fields``), ``ring``
    the mapped shared 1Cat ring. The row is LANDED, not live: the switch (COMMIT) publishes it. No gate on the card: the 1Cat records were checked on a V100
    when the form file was built (``formhp_formstore_build``)."""

    def __init__(self, ing: Any, fields: Any, board: LN.LaneBoard, seat: int, ring: torch.Tensor, stream: Optional[Any] = None, data: Any = None):
        self.ing = ing
        self.data = data   # the member's PeerSwapData (its shadow book: the switch flips the landed row without a copy)
        self.orphans_dropped = 0
        self.fields = list(fields)
        self.stream = stream
        if self.stream is None and torch.cuda.is_available() and getattr(ing, "dev", None) is not None and torch.device(ing.dev).type == "cuda":
            self.stream = torch.cuda.Stream(device=torch.device(ing.dev))
        rings: Dict[int, Any] = {LN.RING_ONECAT: ring}
        if getattr(card_paths(data), "station", None) is not None:
            rings[LN.RING_STATION_GIVE] = rings[LN.RING_STATION_TAKE] = ST.Words()
        self.outs = PUSH.Kept()
        #: command -> the word of its landing: was it he? (page-locked once, here: a lane has at most half as many commands under way)
        self._words: Any = torch.zeros(2 * int(board.cap), dtype=torch.bool, pin_memory=self.stream is not None) if LN.RING_STATION_TAKE in rings else None
        self.loader = LN.SeatLoader(board, seat, rings, in_turns(self), gate=None, booked=self._whole if data is not None else None)

    def _whole(self, cmd: Any) -> None:
        if self._by_place(cmd):
            VC.booked(self, cmd, shadow_book)

    # -- v100-direkt-qwen-1228 (formhp_card_station): experts by way of this card's landing area ---------------------------------------------------------
    def _by_place(self, cmd: Any) -> bool:
        """What became of a command that went by way of a landing area. -> it is a landing, to be booked; raises where nothing came or somebody else."""
        if int(cmd.ring_id) == LN.RING_STATION_TAKE:
            self.outs.settle(cmd.seq)
            if self._words is not None and not bool(self._words[int(cmd.seq) % int(self._words.numel())]):
                raise LN.LaneError(f"layer {cmd.layer} expert {cmd.expert}: what lay in the landing area has other global scales than the checkpoint's for him")
        return int(cmd.ring_id) != LN.RING_STATION_GIVE

    def _row_fields(self, layer: int, row: int) -> Dict[str, torch.Tensor]:
        from flliper.srt.layers.moe.formhp_card_reform import NSH, ONECAT

        v = self.ing.x.view(int(layer))
        return {f: v[f][int(row) * NSH: (int(row) + 1) * NSH] for f in ONECAT}

    def _lay(self, st: Any, layer: int, row: int, k: int, raw: bool) -> None:
        """Arena row ``row`` into place ``k`` of this card's landing area: in the others' form, or as it is (for the other V100)."""
        rows = self._row_fields(layer, row)
        if raw:
            st.put(self.loader.seat, int(layer), k, rows)
        else:
            st.ref.to_marlin(rows, ST.typed(st.fields(layer, k)))

    def _pick_up(self, st: Any, layer: int, expert: int, row: int, seat: int, k: int, raw: bool, seq: int) -> Any:
        """``(layer, expert)`` out of place ``k`` into arena row ``row``, for command ``seq`` -> the event behind it."""
        ok = self._words[int(seq) % int(self._words.numel())]
        ok.fill_(raw)
        if raw:
            put = lambda to: st.get(seat, int(layer), k, to)  # noqa: E731
        else:
            pair, rec = self._pair_of(layer, expert), ST.typed(st.fields(layer, k))

            def put(to: Any) -> None:
                st.ref.to_onecat(rec, to, pair)
                ok.copy_(st.ref.same_expert(rec, pair), non_blocking=True)      # (read when the copy is booked: no word to the card before)

        return self._landed(layer, expert, row, put)

    def _pair_of(self, layer: int, expert: int) -> torch.Tensor:
        """The checkpoint's own global scales of the expert, on the card. Marlin has one for his gate and his up rows and holds it rounded: who has two there, or none that is known, cannot change the form, in neither
        direction; the host hears that it is him, not the way (``LN.AUX_EXPERT``)."""
        tab = self.ing._exact_layer(int(layer))
        if tab is None or not bool(torch.isfinite(tab[int(expert)]).all()):
            raise LN.LaneError(f"layer {layer} expert {expert}: the checkpoint has no one global scale for his gate and up rows (or cannot be read): he keeps this card's form and goes over the rings", aux=LN.AUX_EXPERT)
        return self.ing._exact_layer_dev(int(layer))[int(expert)]

    def _landed(self, layer: int, expert: int, row: int, put: Any) -> Any:
        self._claim(layer, expert, row, lambda: self.ing.land_from(int(layer), int(expert), put, slot=int(row), stream=self.stream))
        return self._mark()

    def _mark(self) -> Any:
        if self.stream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev

    def _place(self, layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        """GIVE and TAKE (``LN.RING_STATION_GIVE``)."""
        st, me, (seat, k, by, seq, raw) = card_paths(self.data).station, self.loader.cmd.seq, src
        if int(ring_id) == LN.RING_STATION_TAKE:
            def begin() -> Any:
                with self.turns.of(self, stays(self, layer, src, ring_id)):
                    return self._pick_up(st, layer, expert, row, seat, k, raw, me)

            if seq:
                return self.outs.add(me, ST.After(self.loader.board, by, seq, begin))
            ev = begin()                                       # (the 5090 wrote it: its copy was through before this was posted)
            self.outs.add(me, ST.There())
            return ev
        at = self.ing.local_of(int(layer), int(expert))
        if at is None or int(at) != int(row):
            raise LN.LaneError(f"layer {layer} expert {expert} lies in slot {at} of this card, not in {row}")
        if not raw and st.ref is not None:
            self._pair_of(layer, expert)
        try:
            with torch.cuda.stream(self.stream) if self.stream is not None else _contextlib.nullcontext():
                self._lay(st, layer, row, k, raw)
        except Exception:
            LN.wait_through(self.stream, f"layer {layer} expert {expert} into place {k} of a landing area")            # (nobody may think the place free while bytes are on their way into it)
            raise
        return self._reads(layer, row, self._mark())

    def _reads(self, layer: int, row: int, ev: Any) -> Any:
        """``ev`` = behind a copy out of that row, on this loader's stream. An arena whose memory goes with its experts waits for it with the row's: a record can send the expert away before the copy is through."""
        if ev is not None and hasattr(self.ing, "reading"):
            self.ing.reading(int(layer), int(row), ev)
        return ev

    def _claim(self, layer: int, expert: int, row: int, put: Any) -> None:
        """formhp-buffer-swap-1119 (P2B71: 45 V100 loads FAILed AUX_COPY): a group the host dropped (stale / failed / refused) left its copy in the arena; the next load into that row, or of that expert, met
        'slot not free' / 'already in local slot'. Such an orphan goes back first; a copy nobody of this loader's knows (another writer's) is left alone and the load fails by name. qwen-1224: the rules and
        their history in formhp_v100_copies."""
        VC.claim(self, layer, expert, row, put, shadow_claim)

    def _views(self, rec: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = {}
        for f in self.fields:
            dt = getattr(torch, f["dtype"])
            out[f["name"]] = rec[f["offset"]: f["offset"] + f["nbytes"]].view(dt).view(*f["shape"])
        return out

    def _land(self, layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        if int(ring_id) in (LN.RING_STATION_GIVE, LN.RING_STATION_TAKE):
            return self._place(layer, expert, row, src, ring_id)
        if int(ring_id) != LN.RING_ONECAT:
            raise LN.LaneError(f"a V100 loads 1Cat records only (ring {ring_id})")
        self._claim(layer, expert, row, lambda: self.ing.ingest_form(int(layer), int(expert), self._views(src), slot=int(row), stream=self.stream))
        if self.stream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev

    def at_round(self) -> int:
        n = self.loader.poll()
        if self.data is not None:
            VC.look(self)
        return n


class V100CkptLoader(V100BufferLoader):
    """nemochonk-1220 (v13): the lane of a V100 member of a raw-format checkpoint (mailbox mode 'ckpt' of v9: the grouped MXFP4 / FP8 form
    has no record ring). A load carries no bytes (``LN.RING_CKPT``): the card lands the expert from its OWN checkpoint into the buffer row --
    ``V100RawIngest.ingest_checkpoint`` (the boot load's reader and its check: a cell an sm70 card may not hold is refused there by name) -- LANDED, not live:
    the switch (COMMIT) publishes it, as the 1Cat loader's. The shadow book and the orphan rule are the 1Cat loader's. Before (candidate ce6d617135): the V100
    members attached as MARLIN loaders ("FORMHP-BUFSWAP seat=2 attached (Marlin) ... marlin ring ... (10238 MiB, pinned=1)") -- a V100 cannot land a Marlin
    record, and each mapped and pinned the 10 GiB ring."""

    _EMPTY = np.zeros(0, np.uint8)

    def __init__(self, ing: Any, board: LN.LaneBoard, seat: int, stream: Optional[Any] = None, data: Any = None):
        self.ing = ing
        self.data = data
        self.orphans_dropped = 0
        self.fields = []
        self.stream = stream
        if self.stream is None and torch.cuda.is_available() and getattr(ing, "dev", None) is not None and torch.device(ing.dev).type == "cuda":
            self.stream = torch.cuda.Stream(device=torch.device(ing.dev))
        self.ckpt_stats = {"landed": 0, "ms": 0.0}
        self.loader = LN.SeatLoader(board, seat, {LN.RING_CKPT: self._EMPTY}, in_turns(self), gate=None, booked=self._whole if data is not None else None)

    def _land(self, layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        if int(ring_id) != LN.RING_CKPT:
            raise LN.LaneError(f"a raw-format V100 member lands from its own checkpoint only (ring {ring_id})")
        import time as _t

        t0 = _t.perf_counter()
        self._claim(layer, expert, row, lambda: self.ing.ingest_checkpoint(int(layer), int(expert), slot=int(row), stream=self.stream))
        ms = (_t.perf_counter() - t0) * 1e3
        self.ckpt_stats["landed"] += 1
        self.ckpt_stats["ms"] += ms
        self._ckpt_say(ms)
        if self.stream is None:
            return None
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev


    #: nemochonk-1221 (k48): the landing times kept for the line (the last this many) and the line's period
    CKPT_KEEP = 512
    CKPT_SAY_S = 60.0

    def _ckpt_say(self, ms: float) -> None:
        """nemochonk-1221 (k48): one line a minute while the card lands
        experts -- the landing time of one expert (the checkpoint read + the ingest's H2D and TurboMind form, on the lane's thread). Never raises."""
        try:
            import time as _t

            keep = self.__dict__.setdefault("_ckpt_ms", [])
            keep.append(float(ms))
            if len(keep) > self.CKPT_KEEP:
                del keep[: len(keep) - self.CKPT_KEEP]
            now = _t.monotonic()
            if now - float(self.__dict__.get("_ckpt_said_t", -1e18)) < self.CKPT_SAY_S:
                return
            self._ckpt_said_t = now
            v = sorted(keep)
            p50, p90 = v[len(v) // 2], v[min(len(v) - 1, int(0.9 * len(v)))]
            import logging as _lg

            _lg.getLogger(__name__).info(
                "FORMHP-V100-CKPT-LOAD card=%s landed=%d p50_ms=%.2f p90_ms=%.2f max_ms=%.2f mean_ms=%.2f (one expert from the checkpoint into a buffer row: "
                "the read -- shard offsets cached, FLLIPER_FORMHP_V100_SHARD_OFFSETS -- + the ingest; the last %d landings)",
                str(getattr(self.ing, "dev", "?")), int(self.ckpt_stats["landed"]), p50, p90, v[-1],
                float(self.ckpt_stats["ms"]) / max(1, int(self.ckpt_stats["landed"])), len(v))
        except Exception:  # noqa: BLE001 -- an instrument
            pass


def staged_on() -> bool:
    """deepseek-v41-1227 ``FLLIPER_FORMHP_RAM_STAGED`` (default ON): a card that did not register the shared rows of the host's RAM (``FLLIPER_FORMHP_COLD_PIN_V100=0``: 1.27 GiB of the kernel's
    memory a process for 88 GiB of rows) still loads out of them and writes back into them. The driver copies through a staging buffer of its own: out of the card the call comes back when the bytes
    are there, into it when the row has been read (CUDA's rule for pageable memory), and the lane is served by a thread of its own. Before, such a card's outgoing experts were read from the
    checkpoint instead (starts 21 and 22: the NVMe). 0 = as before."""
    return _os.environ.get("FLLIPER_FORMHP_RAM_STAGED", "1").strip().lower() not in ("0", "false", "off", "no")


def card_paths(data: Any) -> Any:
    """This card's way into the other cards' arenas (``formhp_card_paths.CardPaths`` on the mailbox's direct lanes) or None."""
    return getattr(getattr(getattr(data, "mailbox", None), "bar", None), "paths", None)


def card_sources() -> Any:
    from flliper.srt.layers.moe.formhp_card_paths import Sources

    return Sources()


def _ckpt_member(io: Any) -> bool:
    """v13: this card's swap io lands from its own checkpoint (OneCatArenaIO in mailbox mode 'ckpt' over a ``V100RawIngest``)."""
    return io is not None and str(getattr(io, "mb_mode", "") or "") == "ckpt" and callable(getattr(getattr(io, "ing", None), "ingest_checkpoint", None))


class V100PayloadLoader(V100BufferLoader):
    """formhp-exl3-1121: the V100 member's side of a lane for a ONE-FORM expert format (EXL3: the host's record -- one swap payload -- IS this card's
    arena row form). ``ing`` = the member's raw ingest (``formhp_arena_1cat_raw.V100RawIngest``: ``ingest_payload(L, e, bytes, slot=, stream=)`` -- the
    claim of the row's backing, the fence of a vacated row, the byte copies, the slot's owner / LANDED state), ``ring`` the mapped shared HOST ring.
    The row is LANDED, not live: the switch (COMMIT) publishes it. Everything else (the shadow book, the orphans of a dropped group) is the 1Cat loader's."""

    RING = LN.RING_MARLIN
    #: a boundary of this card's rounds does not stand behind its loads (:func:`at_boundary`): so on a card whose rows are the checkpoint's bytes (GGUF, EXL3: to load is to copy, nothing else is written). Where the
    #: RAM is not registered a look at the lane is up to eight experts copied inside the call. DeepSeek-V4.1 with EXL3 experts, 4 789 rounds: a V100's rounds stood there 2 066 times, 4.1 ms a round and up to 55, and
    #: the 5090 behind them; with GGUF experts, where this began, 0.04
    gives_way = False

    def __init__(self, ing: Any, board: LN.LaneBoard, seat: int, ring: torch.Tensor, stream: Optional[Any] = None, data: Any = None):
        self.ing = ing
        self.data = data
        self.orphans_dropped = 0
        self.fields = []
        self.stream = stream
        if self.stream is None and torch.cuda.is_available() and getattr(ing, "dev", None) is not None and torch.device(ing.dev).type == "cuda":
            self.stream = torch.cuda.Stream(device=torch.device(ing.dev))
        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        self.share, rings = SHARE["share"], {LN.RING_MARLIN: ring}
        if card_paths(data) is not None:
            rings[LN.RING_P2P_IN], rings[LN.RING_P2P_BOOK], rings[LN.RING_P2P_OUT] = card_sources(), ring[:0], PUSH.Others()
            rings[LN.RING_STATION_GIVE] = rings[LN.RING_STATION_TAKE] = ST.Words()
        self.outs = PUSH.Kept()
        self._words = None                                     # (one form: nothing is taken from the checkpoint at a landing)
        if self.share is not None and (getattr(self.share, "pinned", False) or staged_on()):
            rings[LN.RING_RAM_OUT] = rings[LN.RING_RAM_IN] = self.share.flat            # formhp-422b-1222: this card's coldest expert back into the host's RAM
        self.ram = RAM.Ram(self.share)
        if data is not None:
            data._ram = self.ram
        self.ram_out = 0
        self.loader = LN.SeatLoader(board, seat, rings, in_turns(self), gate=None, booked=self._book if data is not None else None)
        self.gives_way = bool(getattr(ing, "rows_are_records", False))
        self.loader.gives_way = (lambda: bool(_AT_THE_LOCK)) if self.gives_way else None

    def _book(self, cmd: Any) -> None:
        if int(cmd.ring_id) == LN.RING_LANDING:
            return
        if int(cmd.ring_id) in (LN.RING_RAM_OUT, LN.RING_RAM_IN):
            try:
                self.ram.settle(cmd.seq)
            except LN.LaneError:
                if int(cmd.ring_id) == LN.RING_RAM_IN:
                    VC.broke(self, cmd)
                raise
        if int(cmd.ring_id) == LN.RING_RAM_OUT:
            self.ram_out += 1
            return
        if int(cmd.ring_id) == LN.RING_P2P_OUT:
            self.outs.settle(cmd.seq)
            return
        if self._by_place(cmd):
            VC.booked(self, cmd, shadow_book)

    def _lay(self, st: Any, layer: int, row: int, k: int, raw: bool) -> None:
        st.put(self.loader.seat, int(layer), k, dict(self.ing.x.read_slot(int(layer), int(row))))

    def _pick_up(self, st: Any, layer: int, expert: int, row: int, seat: int, k: int, raw: bool, seq: int) -> Any:
        return self._landed(layer, expert, row, lambda to: st.get(seat, int(layer), k, to))

    def _write_out(self, layer: int, row: int, seat: int, there: int) -> Any:
        """Row ``row`` of this arena into row ``there`` of ``seat``'s -> the event behind the last byte. What fails half way is waited for: nobody may think the row free while bytes are on their way."""
        with self.turns.of(self):
            return self._push(layer, row, seat, there)

    def _push(self, layer: int, row: int, seat: int, there: int) -> Any:
        rows, paths, st = dict(self.ing.x.read_slot(int(layer), int(row))), card_paths(self.data), self.stream
        if st is None:
            paths.push(seat, int(layer), there, rows)
            return None
        ev = torch.cuda.Event()
        with torch.cuda.stream(st):
            try:
                paths.push(seat, int(layer), there, rows)
            except Exception:
                LN.wait_through(st, f"layer {layer} row {row} into row {there} of seat {seat}")
                raise
            ev.record(st)
        return self._reads(layer, row, ev)

    def _land(self, layer: int, expert: int, row: int, src: Any, ring_id: int) -> Any:
        if int(ring_id) == LN.RING_P2P_OUT:                          # (formhp_card_push: as soon as the other card says that its row is clear)
            at, lo = self.ing.local_of(int(layer), int(expert)), self.loader
            if at is None or int(at) != int(row):
                raise LN.LaneError(f"layer {layer} expert {expert} lies in slot {at} of this card, not in {row}")

            def push(seat: int, there: int) -> Any:
                if self.ing.local_of(int(layer), int(expert)) != int(row):       # (the host can drop the group while this waits for the other card, and then he may go another way: his row's memory with him)
                    raise LN.LaneError(f"layer {layer} expert {expert} left slot {row} of this card before the other card's row was clear")
                return self._write_out(layer, row, seat, there)

            return self.outs.add(lo.cmd.seq, PUSH.Out(lo.board, src, push))
        if int(ring_id) in (LN.RING_STATION_GIVE, LN.RING_STATION_TAKE):
            return self._place(layer, expert, row, src, ring_id)
        if int(ring_id) in (LN.RING_RAM_OUT, LN.RING_LANDING):
            from flliper.srt.layers.moe.formhp_ram_refill import row_to_ram

            at = self.ing.local_of(int(layer), int(expert))
            if at is None or int(at) != int(row):
                raise LN.LaneError(f"layer {layer} expert {expert} lies in slot {at} of this card, not in {row}")
            if int(ring_id) == LN.RING_LANDING:
                return self._reads(layer, row, row_to_landing(self.share, dict(self.ing.x.read_slot(int(layer), int(row))), row, layer, src, self.stream))
            rows, down = dict(self.ing.x.read_slot(int(layer), int(row))), down_of(self.share, layer, src)
            beside = self.ram.out_of(self.loader.cmd.seq, rows, layer, src, down, self.stream, still=lambda: self.ing.local_of(int(layer), int(expert)) == int(row), reads=lambda ev: self._reads(layer, row, ev))
            return self._reads(layer, row, row_to_ram(rows, int(row), int(layer), src, down, self.stream)) if beside is None else beside
        if int(ring_id) not in (LN.RING_MARLIN, LN.RING_RAM_IN, LN.RING_P2P_IN, LN.RING_P2P_BOOK):
            raise LN.LaneError(f"a V100 of a one-form format loads the host ring's records only (ring {ring_id})")
        beside: Any = None
        if int(ring_id) == LN.RING_RAM_IN:
            from flliper.srt.layers.moe.formhp_ram_refill import fields_of_ram

            down, seq = down_of(self.share, layer, src), self.loader.cmd.seq

            def order(to: Any) -> None:
                nonlocal beside
                beside = self.ram.into(seq, to, layer, expert, src, down, self.stream)
                if beside is None:                                    # (the engine did not take it)
                    for f, t in fields_of_ram(to, int(layer), src, down).items():
                        to[f].copy_(t, non_blocking=True)

            #: (a row this process has registered with its driver the card fetches by itself, behind the call; ``write_slot`` waits for it, with the lane's lock in hand)
            behind = self.gives_way and self.stream is not None and not self.ram.far(src)
            if behind or self.ram.takes(src, self.stream):
                put = lambda: self.ing.land_from(int(layer), int(expert), order, slot=int(row), stream=self.stream)  # noqa: E731
            else:
                rec = fields_of_ram(dict(self.ing.x.read_slot(int(layer), int(row))), int(layer), src, down)
                put = lambda: self.ing._land(int(layer), int(expert), rec, slot=int(row), stream=self.stream)  # noqa: E731
        elif int(ring_id) == LN.RING_P2P_IN:
            put = lambda: self.ing.land_from(int(layer), int(expert), lambda f: card_paths(self.data).pull(src[0], int(layer), src[1], f), slot=int(row), stream=self.stream)  # noqa: E731
        elif int(ring_id) == LN.RING_P2P_BOOK:                  # the 5090 wrote the slot (its moves job is done): the slot table and the shadow book learn it
            put = lambda: self.ing.land_from(int(layer), int(expert), lambda f: None, slot=int(row), stream=self.stream)  # noqa: E731
        else:
            put = lambda: self.ing.ingest_payload(int(layer), int(expert), src, slot=int(row), stream=self.stream)  # noqa: E731
        self._claim(layer, expert, row, put)
        if beside is not None or self.stream is None:
            return beside
        ev = torch.cuda.Event()
        ev.record(self.stream)
        return ev


def _one_form_ingest(io: Any) -> bool:
    """True = this card's arena io is a V100 raw ingest whose payload is the host's record (a one-form format, today EXL3)."""
    ing = getattr(io, "ing", None)
    if ing is None or not callable(getattr(ing, "ingest_payload", None)):
        return False
    try:
        from flliper.srt.layers.moe import formhp_formstore as FS

        return FS.one_form(getattr(getattr(ing, "codec", None), "fmt", ""))
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------- S5c: the wiring on a card
import os as _os  # noqa: E402

#: formhp-buffer-swap-1119 S5c ``FLLIPER_FORMHP_BUFSWAP`` (default ON): the buffer-swap executor replaces the cascade's place jobs
ENV_ON = "FLLIPER_FORMHP_BUFSWAP"


def on() -> bool:
    return str(_os.environ.get(ENV_ON, "1") or "1").strip().lower() not in ("0", "false", "off", "no", "")


def paths_for(mailbox_path: str) -> Dict[str, str]:
    """The shared files of one boot, named after the swap mailbox's file (every rank knows that name -- the collective gathered it, a V100 member got it in its
    handshake): the lane board and the two shared form rings."""
    base = str(mailbox_path)
    return {"lanes": base + ".bufswap-lanes", "marlin": base + ".bufswap-marlin", "onecat": base + ".bufswap-1cat"}


_PEER: Dict[int, Any] = {}
#: formhp-pfrelief-1121 step 3b: {ring file: its PinnedBlock in this process}, filled by whoever maps a shared ring first
_RING_BLOCKS: Dict[str, Any] = {}
#: formhp-buffer-swap-1119: a 3080 runs TWO lane runtimes (rt_d / rt_p, formhp_lane.PeerLanes) that both reach apply_control -- one lock serialises the attach
#: and every poll (SeatLoader is not thread safe: two threads would issue / answer the same command)
import threading as _threading  # noqa: E402

_PEER_LOCK = _threading.Lock()
#: ``FLLIPER_FORMHP_V100_LANE_GIVES_WAY`` (default 1; read where a boundary finds the lock taken): a boundary of the rounds of a V100 does not stand behind the loads of its lane (one-form experts: GGUF, EXL3).
#: 0 = as on every other card: it waits until the lane has ordered all it has
GIVES_WAY_ENV = "FLLIPER_FORMHP_V100_LANE_GIVES_WAY"
#: the threads of the rounds that stand at the lock with something to take over
_AT_THE_LOCK: set = set()


def gives_way_on() -> bool:
    return str(_os.environ.get(GIVES_WAY_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def at_boundary(data: Any, due: Optional[Callable[[], bool]]) -> bool:
    """:data:`_PEER_LOCK` for the thread of a card's rounds at a boundary. True = it has it and gives it back; False = there was nothing to do here and the lane is in the middle of its loads: the round goes on.

    What the lock keeps apart is a record and the loads. A round without a record needs no lock: it reads the rows its tables name, and the lane writes only into rows that no table names (the arena refuses every
    other one) and whose last reader is through (the event behind the record that gave the row up). A record that arrives behind the question ``due`` arrives behind the boundary, as ever: the request of the
    round that counts on it comes behind it, over the same link, so the armed graph turns that request down and the look behind a request asks once more (``FormhpPeerRuntime.serve_round``). With something to
    take over the boundary waits for the load the lane is at, not for those behind it."""
    if _PEER_LOCK.acquire(blocking=False):
        return True
    if due is not None and getattr(_PEER.get(id(data)), "gives_way", False) and gives_way_on():
        if not due():
            return False
        me = _threading.get_ident()
        _AT_THE_LOCK.add(me)
        try:
            return _PEER_LOCK.acquire()
        finally:
            _AT_THE_LOCK.discard(me)
    return _PEER_LOCK.acquire()


def poll_thread_on() -> bool:
    """formhp-buffer-swap-1119 7.2 ``FLLIPER_FORMHP_BUFSWAP_PEER_THREAD`` (default ON): a card serves its lane on its OWN thread, all the time -- not only at its round boundary."""
    return _os.environ.get("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD", "1").strip().lower() not in ("0", "false", "off", "no", "")


def _start_poller(ld: Any) -> None:
    """formhp-buffer-swap-1119 7.2: until now a card answered and
    issued its loads ONLY at its own round boundary (at most 64 per boundary, no thread) -- no round, no load: while the host waited at the hand-back gate nothing was copied at all, and
    under agent load the executor moved 400-1200 experts per minute over links that carry thousands per second. The loader's thread polls the lane every 0.2 ms while it has work
    (2 ms idle), a few commands per poll (the lock is held for milliseconds); the card's control records and its loads are serialized by ``_PEER_LOCK`` (the round boundary takes it
    around ``apply_pending``) -- the order "loads and records never interleave" stays what it was. A load writes a row nobody routes to on the loader's own stream."""
    if getattr(ld, "_poller", None) is not None or not poll_thread_on():
        return
    import logging
    import time as _time

    from flliper.srt.layers.moe.formhp_card_out import parked

    lo = ld.loader
    lo.max_issue = max(1, int(_os.environ.get("FLLIPER_FORMHP_BUFSWAP_PEER_THREAD_ISSUE", "8") or 8))
    said: set = set()

    def run() -> None:
        while not getattr(ld, "_stop", False):
            work = False
            try:
                with _PEER_LOCK:
                    rests = parked()                         # (the card is out of the group: nobody touches its memory. Asked under the lock: it is laid down under it, :func:`lay_down`)
                    if not rests:
                        ld.at_round()
                        # (a command that waits for another card's part, and has done so for a while, is no reason to look all the time: the 5090's may stand behind a whole pass of a prompt)
                        work = lo.next_seq <= lo.board.head(lo.seat) or any(ev.soon() if isinstance(ev, ST.After) else True for _c, ev in lo.inflight)
                if rests:
                    _time.sleep(0.05)
                    continue
            except Exception as exc:  # noqa: BLE001 -- named once per kind; the thread goes on (a failed load is answered FAIL by the loader itself)
                k = type(exc).__name__
                if k not in said:
                    said.add(k)
                    logging.getLogger(__name__).warning("FORMHP-BUFSWAP load thread seat=%s: %s: %s", getattr(lo, "seat", "?"), k, exc)
            _time.sleep(0.0002 if work else 0.002)

    t = _threading.Thread(target=run, name="formhp-bufswap-load", daemon=True)
    ld._poller = t
    t.start()
    logging.getLogger(__name__).info("FORMHP-BUFSWAP seat=%s load thread ON: the lane is served all the time, %d commands per poll (FLLIPER_FORMHP_BUFSWAP_PEER_THREAD=0 = "
                                     "only at the round boundary)", getattr(lo, "seat", "?"), lo.max_issue)


def lay_down(data: Any, seconds: float = 5.0) -> int:
    """FORMHP-CARD-OUT: the card leaves the group, :func:`formhp_card_out.parked` says so already and the lane's thread rests. What it has begun to load gets through, then no copy has a word in the card's books any more: its memory goes,
    and an expert the books still named would be made a home later on without his bytes (a 3080 keeps such a word for every expert it has lent to the 5090). Raises where a load does not end, or an expert still lives here. -> copies"""
    import time as _time

    ld, end = _PEER.get(id(data)), _time.monotonic() + float(seconds)
    while True:
        with _PEER_LOCK:
            left = len(ld.loader.inflight) if ld is not None else 0
            if not left:
                copies = data.shadow_slots() if hasattr(data, "shadow_slots") else {}
                for l, e in copies:
                    if not data.discard(l, e):
                        raise LN.LaneError(f"layer {l} expert {e} lives on this card")
                for book in ("_shadow", "_shadow_at"):
                    getattr(data, book, {}).clear()
                return len(copies)
            ld.at_round()                                    # (its thread rests: whoever waits for the loads ends them)
        if _time.monotonic() > end:
            raise LN.LaneError(f"{left} loads into this card have not ended in {seconds:.0f} s")
        _time.sleep(0.001)


def marlin_loader() -> Optional["PeerBufferLoader"]:
    """formhp-pf2b-stagestream-1123 (86): this process's attached Marlin loader (a 3080 has ONE ``PeerSwapData``): its mapped shared ring
    (``_ring_block``: pinned system RAM, the bytes of the host's form ring), its record codec and its arena blocks -- what a layer-bound stage needs to
    land the experts of its stage layers that found no row. None = not attached (no lane was served yet on this card)."""
    with _PEER_LOCK:
        for ld in _PEER.values():
            if isinstance(ld, PeerBufferLoader) and getattr(ld, "_ring_block", None) is not None:
                return ld
    return None


def _served_by_thread(key: int) -> bool:
    ld = _PEER.get(key)
    return ld is not None and ld is not False and getattr(ld, "_poller", None) is not None


def peer_tick(data: Any) -> int:
    if data is not None and (data.__dict__.get("_to_mend") or data.__dict__.get("_to_rewrite")):
        with _PEER_LOCK:
            VC.at_boundary(data)       # qwen-1224: the last look at this V100 found an expert missing, or its tables wrong
    if _served_by_thread(id(data)):
        return 0          # the load thread serves the lane (no lock taken at the round boundary)
    with _PEER_LOCK:
        return _peer_tick_locked(data)


def _peer_tick_locked(data: Any) -> int:
    """formhp-buffer-swap-1119 S5c: a 3080's round boundary (``FormhpPeerRuntime.apply_control``, layer 0 next). The first boundary after the host created the
    lane board and the shared Marlin ring attaches this card's loader (one ``stat`` per boundary until then); after that one head read when nothing is queued."""
    if data is None or not on():
        return 0
    ld = _PEER.get(id(data))
    if ld is None:
        mb = getattr(data, "mailbox", None)
        p = paths_for(getattr(mb, "path", "") or "") if mb is not None and getattr(mb, "path", "") else None
        io = getattr(data, "io", None)
        # a V100 member runs the 3080's PeerControl too (einecode R3c, P2B67: TP3 / TP4 attached as Marlin loaders) -- its arena is the 1Cat
        # ingest: it loads the 1Cat form from the shared 1Cat ring
        v100 = getattr(io, "ing", None) is not None and getattr(getattr(io, "form", None), "fields", None)
        # formhp-exl3-1121: a V100 member of a one-form format (EXL3) loads the HOST ring's records straight into its arena rows
        v100_payload = (not v100) and _one_form_ingest(io)
        ring_key = "onecat" if v100 else "marlin"
        ckpt = _ckpt_member(io)      # v13: a raw-format V100 member needs the lane board only (it reads its own checkpoint)
        if p is None or not (_os.path.exists(p["lanes"]) and (ckpt or _os.path.exists(p[ring_key]))):
            return 0
        try:
            from flliper.srt.layers.moe import formhp_formstore as FS

            hdr = np.memmap(p["lanes"], dtype=np.int64, mode="r", shape=(LN.HDR_WORDS,))
            board = LN.attach_shared(p["lanes"], int(hdr[2]), int(hdr[3]))
            if ckpt:
                ld = _PEER[id(data)] = V100CkptLoader(io.ing, board, int(data.seat), stream=getattr(io, "stream", None), data=data)
                import logging

                logging.getLogger(__name__).info("FORMHP-BUFSWAP seat=%d attached (V100 checkpoint, v13): lanes %s, no ring -- a load lands the expert from this "
                                                 "card's own checkpoint (LN.RING_CKPT)", int(data.seat), p["lanes"])
                _start_poller(ld)
                return 0 if getattr(ld, "_poller", None) is not None else ld.at_round()
            # formhp-pfrelief-1121 step 3b: ONE pinned mapping per process and ring file -- a card whose prefill relief executor mapped the Marlin ring at its
            # boot (formhp_pf_relief.PfReliefPeer.attach_at_boot publishes the block here) takes that one instead of registering the file again
            ring = _RING_BLOCKS.get(p[ring_key]) or FS.PinnedBlock.attach(p[ring_key], _os.path.getsize(p[ring_key]))
            if v100:
                ld = _PEER[id(data)] = V100BufferLoader(io.ing, io.form.fields, board, int(data.seat), ring.t, stream=getattr(io, "stream", None), data=data)
            elif v100_payload:
                ld = _PEER[id(data)] = V100PayloadLoader(io.ing, board, int(data.seat), ring.t, stream=getattr(io, "stream", None), data=data)
            else:
                ld = _PEER[id(data)] = PeerBufferLoader(data, board, int(data.seat), ring.t)
            ld._ring_block = ring
            if not v100:
                landing_ring(ld, p["lanes"])
            if v100 and data.__dict__.get("_hooks") is not None:
                VC.prove(data._hooks)      # qwen-1224: this card can read a missing expert again -- shown once, before its lane serves
            if v100 or v100_payload:
                VB.start(ld, _PEER_LOCK)   # v100-1225: what lies in its rows is held against its experts' records, one home at a time
            import logging

            logging.getLogger(__name__).info("FORMHP-BUFSWAP seat=%d attached (%s): lanes %s, %s ring %s (%d MiB, pinned=%d)", int(data.seat),
                                             "V100 1Cat" if v100 else ("V100 host record" if v100_payload else "Marlin"), p["lanes"], ring_key, p[ring_key],
                                             ring.nbytes >> 20, int(ring.pinned))
        except Exception as exc:  # noqa: BLE001 -- named once; the card then takes no buffer-swap loads (the host's groups for it fail by board timeout)
            _PEER[id(data)] = False
            import logging

            logging.getLogger(__name__).warning("FORMHP-BUFSWAP seat=%s could not attach: %s: %s", getattr(data, "seat", "?"), type(exc).__name__, exc)
            return 0
    if ld is False:
        return 0
    _start_poller(ld)
    if getattr(ld, "_poller", None) is not None:
        return 0
    return ld.at_round()


def v100_tick(peer: Any) -> int:
    if _served_by_thread(id(peer)):
        return 0
    with _PEER_LOCK:
        return _v100_tick_locked(peer)


def _v100_tick_locked(peer: Any) -> int:
    """formhp-buffer-swap-1119 S5c: a V100 member's round boundary (``V100Peer._apply_control``). The first boundary after the host created the lane board and the
    shared 1Cat ring attaches the member's loader: its 1Cat ingest (``peer.ing``), the record layout of its 1Cat form file (``peer.arena_io.form.fields``), its
    lane seat (``peer.mb_seat``), its PeerSwapData (the shadow book). Then one head read per boundary when nothing is queued."""
    if peer is None or not on():
        return 0
    ld = _PEER.get(id(peer))
    if ld is None:
        mb = getattr(peer, "mb", None)
        p = paths_for(getattr(mb, "path", "") or "") if mb is not None and getattr(mb, "path", "") else None
        if p is None or not (_os.path.exists(p["lanes"]) and _os.path.exists(p["onecat"])):
            return 0
        form = getattr(getattr(peer, "arena_io", None), "form", None)
        try:
            from flliper.srt.layers.moe import formhp_formstore as FS

            if form is None or not getattr(form, "fields", None):
                raise LN.LaneError("the member has no 1Cat form layout (arena_io.form)")
            hdr = np.memmap(p["lanes"], dtype=np.int64, mode="r", shape=(LN.HDR_WORDS,))
            board = LN.attach_shared(p["lanes"], int(hdr[2]), int(hdr[3]))
            ring = FS.PinnedBlock.attach(p["onecat"], _os.path.getsize(p["onecat"]))
            ld = _PEER[id(peer)] = V100BufferLoader(peer.ing, form.fields, board, int(peer.mb_seat), ring.t, stream=getattr(peer, "swap_stream", None),
                                                    data=getattr(peer, "data", None))
            ld._ring_block = ring
            import logging

            logging.getLogger(__name__).info("FORMHP-BUFSWAP V100 seat=%d attached: lanes %s, 1Cat ring %s (%d MiB, pinned=%d)", int(peer.mb_seat), p["lanes"],
                                             p["onecat"], ring.nbytes >> 20, int(ring.pinned))
        except Exception as exc:  # noqa: BLE001 -- named once; this seat takes no buffer-swap loads
            _PEER[id(peer)] = False
            import logging

            logging.getLogger(__name__).warning("FORMHP-BUFSWAP V100 seat=%s could not attach: %s: %s", getattr(peer, "mb_seat", "?"), type(exc).__name__, exc)
            return 0
    if ld is False:
        return 0
    _start_poller(ld)
    if getattr(ld, "_poller", None) is not None:
        return 0
    return ld.at_round()
