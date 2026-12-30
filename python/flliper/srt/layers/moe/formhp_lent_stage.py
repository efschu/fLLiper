# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-PARTNER-LEND): a partner card's side of the lent rows (formhp_partner_lend says what for): the staging of its prefill windows lies in the last rows of a few layers of its own
expert arena while no expert lives there.

WHOSE THE ROWS ARE is this card's own knowledge, never the host's word:

  * the experts: every COMMIT the card applies goes through :meth:`LentStage.note_cells` behind its map -- as many live in the rows as its own map sends lookups to. A record that is under way, that the
    card has not applied (the x4 V100 answers late), leaves them occupied;
  * the readers: a round before the flip may still read a row. An event behind it on the compute stream (:attr:`gone`) stands in front of the first staged byte;
  * the writers: the card's own load thread writes a row the host sent it an expert for. The answer (:meth:`enter`) and the loads share one lock: with a load read, unread or landed but not switched the
    rows are not taken, and while a pass stages in them no such load is begun (:meth:`hold`).

One answer a round. No = the round stages in the free memory, in a ring as small as that allows; what the host may hand this card a window (ST_CAP) and what it has beside its free memory (ST_PV_POOL)
change on the board with the commit itself, before its ack goes out.

A staged expert is one run of bytes (the RAM row), the arena keeps a field of all experts in one piece. The run is 0.4 % longer than the field: m of them lie in m + 1 rows. The kernels of a 3080 take every
slot by its address; those of a V100 want each field in one piece, so the third buffer IS arena rows and the staged ones are copied there on the card, as before."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PARTNER-LEND"
#: this process's stage, once it stands (:func:`attach`): the wide pieces of the host's card ask for the same rows (``formhp_pd_here``)
HERE: Dict[str, Any] = {"stage": None}
#: s a round waits for the rows a wide piece still has. It has given them back before a round comes, unless this card stood until the round came (``formhp_pd_help``): then it takes the rest of a block, some 50 ms
GIVEN_S = 3.0


class Area(NamedTuple):
    """The lent rows of one layer."""

    layer: int
    first: int
    rows: int
    w13: torch.Tensor                    # uint8, the field's bytes of these rows in one piece
    w2: torch.Tensor
    fields: Dict[str, torch.Tensor]      # {field: [rows, ...]}


def areas_of(mods: Mapping[int, Any], tails: Mapping[int, Tuple[int, int]], params: Optional[Sequence[Tuple[str, str]]] = None) -> List[Area]:
    """``mods[layer]`` = the module (a V100: its library's stand-in) whose fields were born in one exportable allocation, ``tails[layer]`` = (first lent row, rows)."""
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    params = sd._field_params() if params is None else params
    out = []
    for l, (first, n) in sorted(tails.items()):
        a = getattr(mods[l], "_formhp_direct_arena", None)
        if a is None:
            raise ValueError(f"layer {l}: the arena was not born in one allocation")

        def run(f: str) -> torch.Tensor:
            off, per, have = a.layout.fields[f]
            if first + n > have:
                raise ValueError(f"layer {l} field {f}: rows {first} to {first + n - 1} of an arena of {have}")
            return a.buf[off + first * per: off + (first + n) * per]

        out.append(Area(int(l), int(first), int(n), run("w13"), run("w2"), {f: getattr(mods[l], name).data[first: first + n] for f, name in params}))
    return out


class LentStage:
    """``bufs`` = buffers of whole windows this card holds at a time (3 = the last one takes the fields of a V100's kernels). ``gu`` / ``down`` = the bytes of a staged expert's two runs. ``reads_on`` = bytes the card's kernels
    read behind the last one: they stay inside the lent rows. ``sm70``: is the card a V100 (None = the one with three buffers)."""

    def __init__(self, tier: int, areas: Sequence[Area], *, gu: int, down: int, bufs: int, device: Any = "cpu", lock: Any = None, reads_on: int = 0, sm70: Optional[bool] = None):
        if len(areas) < bufs:
            raise ValueError(f"{len(areas)} layers with lent rows, {bufs} staging buffers")
        self.tier, self.areas, self.bufs, self.reads_on = int(tier), list(areas), int(bufs), int(reads_on)
        self.sm70 = self.bufs > 2 if sm70 is None else bool(sm70)
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        raw = self.areas[:2]
        #: experts of a window the rows hold
        self.built = min([(int(t.numel()) - self.reads_on) // int(n) for a in raw for t, n in ((a.w13, gu), (a.w2, down))] + [a.rows for a in self.areas[2:bufs]])
        self.mib = sum(int(t.numel()) * int(t.element_size()) for a in self.areas for t in a.fields.values()) / float(1 << 20)
        self.rows = {a.layer: range(a.first, a.first + a.rows) for a in self.areas}
        if lock is None:
            from flliper.srt.layers.moe.formhp_bufswap_peer import _PEER_LOCK as lock
        self.lock = lock
        #: {(layer, row): expert} / {(layer, expert): row} by the card's own map
        self.occ: Dict[Tuple[int, int], int] = {}
        self.at: Dict[Tuple[int, int], int] = {}
        #: the card's lane (``formhp_bufswap_lanes.SeatLoader``, :meth:`_lane`) and its swap data (``PeerSwapData._shadow`` = the landed, not switched copies)
        self.loader: Any = None
        self.data: Any = None
        self.staging = False
        self.taken = False                        # a wide piece of the host's card has them (:meth:`take`): no round stages here meanwhile, no load begins
        self.round: Optional[bool] = None         # what this prefill round was told, None = nobody asked yet
        self.gone: Any = None                     # behind the rounds that read the rows' last experts
        self.left: Any = None                     # behind the pass that staged here last
        self.copies: Any = None                   # the stream its bytes came on, and () -> None: all of them have been handed to it
        self.handed: Any = None
        self.publish: Any = None                  # () -> None: the card's ring and pool on the board
        self._i = 1
        self._held: set = set()                   # the loads that asked for one of these rows while a pass had them
        #: prefill rounds in the lent rows / in the free memory, loads that waited for a pass, times one of the two had to give way to the other (a GUARD line each)
        self.n = {"rounds": 0, "small": 0, "held": 0, "guard": 0}
        self.why = ""

    @property
    def cap(self) -> int:
        """Experts a window may stage here: what the rows hold, less where the switch file says so."""
        from flliper.srt.formhp_partner_lend import ring_asked

        asked = ring_asked(self.sm70)
        return self.built if asked is None else max(1, min(self.built, asked))

    # -- by the card's own map -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def seed(self, tier_of: Any, slot_of: Any) -> None:
        """The map this card was built with."""
        T, S = np.asarray(tier_of), np.asarray(slot_of)
        self.occ, self.at = {}, {}
        for l, rows in self.rows.items():
            for e in np.flatnonzero((T[l] == self.tier) & (S[l] >= rows.start) & (S[l] < rows.stop)):
                self._take(l, int(e), int(S[l, e]))

    def _take(self, l: int, e: int, r: int) -> None:
        self.occ[(l, r)], self.at[(l, e)] = e, r

    def note_cells(self, cells: Any) -> None:
        """A COMMIT is in this card's map (``PeerControl._apply_one``: between two rounds, its ack not out yet). ``cells`` = (layer, expert, tier, slot, RAM row) each."""
        gone = came = False
        for l, e, t, s, _r in np.asarray(cells, np.int64).reshape(-1, 5).tolist():
            rows = self.rows.get(l)
            if rows is None:
                continue
            was = self.at.pop((l, e), None)
            if was is not None:
                gone = True
                if self.occ.get((l, was)) == e:
                    del self.occ[(l, was)]
            if t == self.tier and s in rows:
                self._take(l, e, s)
                came = True
        if gone:
            self.gone = self._event()
        if gone or came:
            if self.staging:                                    # (a record stands between two rounds; one that broke off never said that it was over)
                if self.handed is not None:
                    self.handed()
                self.left = self._cleared(self.copies)
            self.staging, self.round = False, None
            if self.publish is not None:
                self.publish()

    def vacant(self) -> bool:
        return not self.occ

    def mine_mib(self) -> float:
        """The MiB of the rows while they are this card's to stage in, 0 while an expert lives there."""
        return self.mib if self.vacant() else 0.0

    # -- a prefill round -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _event(self, behind: Any = None) -> Any:
        """An event on the compute stream, behind what ``behind`` (another stream) has been given so far; None off a card."""
        if not self.cuda:
            return None
        cur = torch.cuda.current_stream(self.device)
        if behind is not None:
            cur.wait_stream(behind)
        ev = torch.cuda.Event()
        ev.record(cur)
        return ev

    def _cleared(self, behind: Any = None) -> Any:
        """:meth:`_event` behind a pass that staged here. It leaves experts of other layers, in another length: a row of the arena may begin in the middle of one of their blocks, and a V100's kernels read on there from the expert in
        front of it (:attr:`reads_on`). Any two bytes are a block's factor to them, one pair in thirty is no number, and that stays one times nothing. So every row nobody lives in begins with zeros again, like the memory behind the
        arena's own. (Behind a pass that is all of them. A record that ends a broken one may have brought somebody.)"""
        if self.reads_on:
            if self.cuda and behind is not None:
                torch.cuda.current_stream(self.device).wait_stream(behind)
            for a in self.areas:
                empty = [r for r in range(a.rows) if (a.layer, a.first + r) not in self.occ]
                for t in (a.w13, a.w2):
                    begins = t.view(a.rows, -1)[:, : self.reads_on]
                    for some in [begins] if len(empty) == a.rows else [begins[r] for r in empty]:
                        some.zero_()
        return self._event(behind)

    def mine(self, layer: int, row: int) -> bool:
        rows = self.rows.get(int(layer))
        return rows is not None and int(row) in rows

    def _lane(self) -> Any:
        """The lane this card's loads come in, tied to the stage at the first round that asks once it stands: from then on it asks before it writes one of these rows. (Before that round nothing was staged here.)"""
        if self.loader is None and self.data is not None:
            from flliper.srt.layers.moe import formhp_bufswap_peer as bp

            lo = getattr(bp._PEER.get(id(self.data)) or None, "loader", None)
            if lo is not None:
                self.tie(lo)
        return self.loader

    def tie(self, lo: Any) -> None:
        """``lo`` asks before it writes a row, and says with every answer how many rounds had staged here when that copy began (``PartnerLend.staged_over``)."""
        self.loader, lo.hold, lo.word = lo, self.hold, lambda: self.n["rounds"]

    def _why_not(self) -> str:
        if self.taken:
            return "a wide piece of the host's card has them"
        if self.occ:
            return f"{len(self.occ)} experts live there"
        lo = self._lane()
        if lo is not None:
            if any(self.mine(c.layer, c.dst_row) for c, _ev in lo.inflight):
                return "a load into them is under way"
            for q in range(int(lo.next_seq), int(lo.board.head(lo.seat)) + 1):
                c = lo.board.read(lo.seat, q)
                if c is not None and self.mine(c.layer, c.dst_row):
                    return "a load into them is ordered"
        if any(self.mine(k[0], r) for k, r in (getattr(self.data, "_shadow", None) or {}).items()):
            return "a landed expert waits there for his switch"
        return ""

    def enter(self) -> bool:
        """Does this prefill round stage in the lent rows? Decided at its first staged window, the same answer to its end."""
        if self.round is None:
            t0 = time.perf_counter()
            while self.taken and time.perf_counter() - t0 < GIVEN_S:             # (the host gives this card as much a window as the rows hold: the free memory has no room for that)
                time.sleep(2e-4)
            with self.lock:                                     # no load begins in between, no record is applied in between
                self.why = self._why_not()
                self.round = self.staging = not self.why
                self.n["rounds" if self.round else "small"] += 1
                if self.round and self.publish is not None:
                    self.publish()                              # (counted on the board before a byte is written)
            if self.why and not self.occ:
                self._guard(f"this prefill round stages in the free memory: {self.why}")
            elif self.why and (self.n["small"] <= 4 or self.n["small"] % 64 == 0):
                logger.info("%s tier %d: this prefill round stages in the free memory, not in the lent rows: %s (#%d, %d rounds staged there)", MARK, self.tier, self.why, self.n["small"], self.n["rounds"])
        return bool(self.round)

    def take(self, stream: Any = None) -> str:
        """formhp-pd-1228: for a wide piece of the host's card (``formhp_pd_here``), beside this card's rounds. "" = the rows are its own until :meth:`give`, else why not. ``stream`` writes there: behind the
        rounds that read the last experts."""
        from flliper.srt.layers.moe.formhp_card_out import parked

        with self.lock:                                         # (.. under which a card that leaves asks whether somebody has them: ``formhp_card_leave.still_used``)
            why = "the card is out of the rounds" if parked() else "a round stages there" if self.staging else self._why_not()
            self.taken = not why
        if self.taken and stream is not None and self.gone is not None:
            stream.wait_event(self.gone)
        return why

    def give(self, stream: Any = None) -> None:
        """... and back."""
        self.left = self._cleared(stream)
        self.taken = False

    def _guard(self, what: str) -> None:
        """A load and a pass met at the same rows, one of them gave way: a line each, whoever proves the lock on the device counts them."""
        self.n["guard"] += 1
        logger.info("%s GUARD tier=%d #%d: %s (%d rounds staged in the lent rows, %d in the free memory)", MARK, self.tier, self.n["guard"], what, self.n["rounds"], self.n["small"])

    def raw(self, n: int, s13: Tuple[int, ...], s2: Tuple[int, ...]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The two runs of ``n`` staged experts, the buffers in turn (the one filled two stagings ago: its window's launches are on the compute stream, the copy waits for that stream); None = the free memory."""
        gu, dn = int(np.prod(s13)), int(np.prod(s2))
        if not self.enter():
            return None
        a = self.areas[1 - self._i]
        if n * gu + self.reads_on > int(a.w13.numel()) or n * dn + self.reads_on > int(a.w2.numel()):
            return None                                         # (more than the ring this card has on the board: its own buffer, as before)
        self._i = 1 - self._i
        return a.w13[: n * gu].view(n, *s13), a.w2[: n * dn].view(n, *s2)

    def out(self, n: int) -> Optional[Dict[str, torch.Tensor]]:
        """The third buffer: ``n`` rows of every field, None = none (two buffers) or not in this round."""
        if not self.staging or self.bufs < 3 or n > self.areas[2].rows:
            return None
        return {f: t[:n] for f, t in self.areas[2].fields.items()}

    def order(self, stream: Any) -> None:
        """In front of the first byte ``stream`` writes here: the rounds that read the last experts are through."""
        self.copies = stream
        if self.gone is not None and self.staging and stream is not None:
            stream.wait_event(self.gone)
            self.gone = None                                    # (what the stream is given after this stands behind it as well)

    def leave(self, copies: Any = None) -> bool:
        """The round is over: the rows wait for experts again. ``copies`` = the stream the staged bytes came on. -> did it stage here."""
        was, self.round = bool(self.round), None
        if self.staging:
            self.left = self._cleared(copies)
            self.staging = False
        if self._held:
            n, self._held = len(self._held), set()
            self._guard(f"{n} load(s) waited for the pass that had staged in their rows")
        return was

    # -- the card's lane -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def hold(self, cmd: Any) -> bool:
        """(Under the lock.) True = this load has to wait: a pass stages in its row, or its last launch has not come through."""
        if not self.mine(cmd.layer, cmd.dst_row):
            return False
        if not self.staging and not self.taken and (self.left is None or self.left.query()):
            self.left = None
            return False
        key = (cmd.layer, cmd.dst_row, getattr(cmd, "seq", None))
        if key not in self._held:
            self._held.add(key)
            self.n["held"] += 1
        return True


def attach(cold: Any, data: Any, control: Any, tier: int, mods: Mapping[int, Any], tails: Mapping[int, Tuple[int, int]], tier_map: Any = None) -> Optional[LentStage]:
    """CARD, once its cold share stands: the executor stages in the lent rows, the control tells them every commit, the lane asks before it writes one. None = as before, named. Never raises."""
    HERE.update(mods=dict(mods), map=tier_map, data=data, tier=int(tier))       # (the whole arena: formhp_pd_room)
    if not tails or cold is None or control is None:
        return None
    try:
        if not getattr(cold, "two_bufs", False):
            raise ValueError("this format's windows do not stage in two buffers in turn")
        geo = [cold.share.geometry_of(l) for l in range(int(cold.share.L))]
        gu, dn = max(int(np.prod(g[0])) for g in geo), max(int(np.prod(g[1])) for g in geo)
        st = LentStage(tier, areas_of(mods, tails), gu=gu, down=dn, bufs=int(cold.blobs), device=cold.device, reads_on=int(getattr(cold, "reads_on", 0)), sm70=getattr(cold, "sm70", None))
        if st.built < 1:
            raise ValueError("not one staged expert fits a buffer")
        if tier_map is not None:
            st.seed(tier_map.tier_of.detach().cpu().numpy(), tier_map.slot_of.detach().cpu().numpy())
        st.data = data
        from flliper.srt import formhp_peer_vram as pv

        st.publish, st.handed = cold.publish_room, getattr(cold, "_lane_join", None)
        cold.lent = HERE["stage"] = st
        control.commit_note = st.note_cells
        pv.set_lent_rows(st.mine_mib)
        cold.publish_room()
        logger.info("%s card=%d tier=%d ON: a prefill window stages up to %d experts in %d lent rows (%.0f MiB, layers %s) while no expert lives there; else a small ring in the free memory", MARK, cold.card, tier,
                    st.built, sum(a.rows for a in st.areas), st.mib, ", ".join(str(a.layer) for a in st.areas))
        return st
    except Exception as exc:  # noqa: BLE001 -- the card stages in its free memory as before; the host never hears that the rows are its own and leaves them empty
        logger.error("%s card=%s tier=%d OFF (%s: %s): it stages in the free memory", MARK, getattr(cold, "card", "?"), tier, type(exc).__name__, exc)
        cold.lent = HERE["stage"] = None
        control.commit_note = None
        return None
