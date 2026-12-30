# SPDX-License-Identifier: Apache-2.0
"""formhp-roomoom-1110 (Image C, arena3, entscheid vram 10.11.): the Hauptverteiler's ACCOUNT side of a partner arena.

The arena (a V100 / 3080 peer's expert arena, ``ChunkLedger``) only EXECUTES: LAND = ``claim_slot``, discard = ``release_many``, LEND / RETURN = a state flip. Its acks carry
``delta_bytes`` (signed: a claim > 0, a release < 0, LEND / RETURN 0), ``committed_mib`` (the arena's own figure AFTER the call) and a gapless ``seq`` per card (the boot line is seq 1).

TWO ways an ack reaches the account (review 7dfdf95a9f: only ONE ROWS ack per job crosses the wire today, the arena counts ALL its events):
  * STREAM (:meth:`ack`, every event in ``seq`` order): the account books the post ``arena_committed`` from the DELTA and uses ``committed_mib`` only to check it; a ``seq`` gap or a
    deviation over ``TOL_MIB`` (256, the FORMHP-VRAM-ABGLEICH tolerance) resyncs to the arena's figure (named; the difference is the signed post ``unbekannt``);
  * SNAPSHOT (:meth:`snapshot`, one ack per record): ``committed_mib`` IS the truth, the seq advances without a gap alarm (events between two snapshots are expected); the delta is not used.
EPOCH: a ``seq`` of 1 (or an explicit :meth:`boot`) from a card the account already follows is a RESTARTED peer (a new epoch): named resync, never a silent drop.

The post is also published into the card's household (``owners["arena_committed"]``), and :meth:`may_claim` is the check a LAND decision makes against the card's live free less the hard
floor (``Hauptverteiler.arena_may_claim``): a refusal there is the physical limit named, never a gate on the account's own bookkeeping. Pure bookkeeping, no device call, O(1).
"""
from __future__ import annotations

import collections
import threading
from typing import Any, Dict, Optional, Tuple

MIB = float(1 << 20)
TOL_MIB = 256.0
MARK = "FORMHP-VRAMHAUS"
POST = "arena_committed"
LINES_KEEP = 200


class ArenaAccount:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cards: Dict[int, Dict[str, float]] = {}
        self._epoch: Dict[int, int] = {}                                          # the last epoch seen per card (an int, kept OUT of the float state dict)
        self.lines: "collections.deque[str]" = collections.deque(maxlen=LINES_KEEP)   # tests read the lines here (bounded)

    def reset(self) -> None:
        with self._lock:
            self.cards.clear()
            self._epoch.clear()
            self.lines.clear()

    def _st(self, card: int) -> Dict[str, float]:
        # unknown_mib = the SIGNED post ``unbekannt`` (arena - booked at the last resync); unknown_abs_mib = the sum of |difference| over all resyncs (a counter)
        return self.cards.setdefault(int(card), {"committed_mib": 0.0, "seq": 0.0, "unknown_mib": 0.0, "unknown_abs_mib": 0.0, "acks": 0.0, "resyncs": 0.0, "gaps": 0.0,
                                                 "dups": 0.0, "epochs": 0.0, "snapshots": 0.0})

    def committed_mib(self, card: int) -> float:
        with self._lock:
            return float(self._st(card)["committed_mib"])

    def _resync(self, st: Dict[str, float], card: int, arena: float, booked: float, seq: int, ev: str, layer: int, slots: int, why: str, epoch: bool = False) -> str:
        diff = arena - booked
        st["resyncs"] += 1
        st["unknown_mib"] = diff
        st["unknown_abs_mib"] += abs(diff)
        if epoch:
            st["epochs"] += 1
        line = (f"{MARK} card={int(card)} ev=arena_resync post={POST} ev_src={ev} layer={int(layer)} slots={int(slots)} seq={int(seq)} arena={arena:.0f} MiB booked={booked:.0f} MiB "
                f"unknown={diff:+.0f} MiB (sum |unknown| {st['unknown_abs_mib']:.0f} MiB); {why}")
        self.lines.append(line)
        return line

    def boot(self, card: int, committed_mib: float = 0.0, seq: int = 1) -> Optional[str]:
        """The arena's boot line ``FORMHP-ARENA ... seq=1`` (committed 0). For a card the account already follows this is a RESTARTED peer: named resync (epoch), the arena's figure stands."""
        with self._lock:
            st = self._st(card)
            line = None
            if st["acks"] > 0 and (st["seq"] > 1 or st["committed_mib"] != float(committed_mib)):
                line = self._resync(st, card, float(committed_mib), st["committed_mib"], seq, "boot", -1, 0, "boot line of an already followed card: the peer restarted (new epoch)", epoch=True)
            st.update(committed_mib=float(committed_mib), seq=float(seq), acks=max(1.0, st["acks"]))
            return line

    def ack(self, card: int, delta_bytes: int, committed_mib: float, seq: int, ev: str = "land", layer: int = -1, slots: int = 0,
            epoch: Optional[int] = None, new_epoch: bool = False, lost: int = 0) -> Dict[str, Any]:
        """STREAM: book one ack in seq order. -> {booked_mib, diff_mib, resync, why, line}; ``line`` is the text to log when the account had to correct itself (else None).

        ``epoch`` is the ring's epoch stamp of this ack, ``new_epoch`` marks the first entry of a new epoch, ``lost`` how many events an overfull ring dropped."""
        with self._lock:
            st = self._st(card)
            seq = int(seq)
            arena = float(committed_mib)
            prev_epoch = self._epoch.get(int(card))
            if epoch is not None:
                self._epoch[int(card)] = int(epoch)                     # the epoch of the LAST ack is what the next comparison runs on
            if ev == "boot":
                # the ring's boot line (seq 1, committed = the arena's own start): the inline twin of boot(), the lock is held already
                line, why = None, ""
                booked = st["committed_mib"]
                if st["acks"] > 0 and (st["seq"] > 1 or booked != arena):
                    line = self._resync(st, card, arena, booked, seq, "boot", -1, 0, "boot of an already followed card: the peer restarted (new epoch)", epoch=True)
                    why = "epoch"
                st.update(committed_mib=arena, seq=float(seq), acks=max(1.0, st["acks"]))
                return {"booked_mib": arena, "diff_mib": arena - booked, "resync": bool(why), "why": why, "line": line}
            epoch_why, epoch_line = "", None
            if new_epoch or (epoch is not None and prev_epoch is not None and int(epoch) != prev_epoch):
                epoch_why = (f"epoch changed: {prev_epoch if prev_epoch is not None else '-'} -> "
                             f"{epoch if epoch is not None else 'flagged'}: the peer restarted (new epoch)")
                epoch_line = self._resync(st, card, arena, st["committed_mib"], seq, ev, layer, slots, epoch_why, epoch=True)
                st["seq"], st["acks"] = 0.0, 1.0                        # the new epoch counts from 0 again: its seq 1 / 2 is the next ack, not a gap
            if ev == "resync":
                # the ack ring was full: the arena's figure IS the truth; no gap alarm over the seq check (nothing of it was really lost on the book)
                prev = st["committed_mib"]
                why = f"the ack ring was full: {int(lost)} event(s) were lost"
                line = self._resync(st, card, arena, prev, seq, ev, layer, slots, why)
                st.update(committed_mib=arena, seq=float(seq), acks=st["acks"] + 1)
                return {"booked_mib": arena, "diff_mib": arena - prev, "resync": True, "why": why, "line": line}
            if st["acks"] == 0:
                st["seq"], st["acks"] = 1.0, 1.0   # an arena boots at committed 0 with seq 1 (the boot line, not carried by a record): the account starts there
            if seq == 1 and st["seq"] > 1:
                line = self._resync(st, card, arena, st["committed_mib"], seq, ev, layer, slots, "seq 1 again: the peer restarted (new epoch)", epoch=True)
                st["seq"], st["committed_mib"] = 1.0, arena
                return {"booked_mib": arena, "diff_mib": arena - st["committed_mib"], "resync": True, "why": "epoch", "line": line}
            if seq <= int(st["seq"]):
                st["dups"] += 1
                return {"booked_mib": st["committed_mib"], "diff_mib": 0.0, "resync": False, "why": "old or duplicate seq", "line": None}
            expected = int(st["seq"]) + 1
            st["seq"] = float(seq)
            st["acks"] += 1
            booked = st["committed_mib"] + float(delta_bytes) / MIB
            why = ""
            if seq != expected:
                st["gaps"] += 1
                why = f"seq gap: expected {expected}, got {seq} (an ack was lost)"
            elif abs(booked - arena) > TOL_MIB:
                why = f"booked {booked:.0f} MiB differs from the arena's {arena:.0f} MiB by more than {TOL_MIB:.0f} MiB"
            diff = booked - arena
            line = None
            if why:
                line = self._resync(st, card, arena, booked, seq, ev, layer, slots, why)
                booked = arena
            st["committed_mib"] = booked
            why = why or epoch_why                                      # an epoch resync that needed no further correction is still named
            line = line or epoch_line
            return {"booked_mib": booked, "diff_mib": diff, "resync": bool(why), "why": why, "line": line}

    def snapshot(self, card: int, committed_mib: float, seq: int, ev: str = "rows") -> Dict[str, Any]:
        """SNAPSHOT: one ack per record (the transport of today). The arena's ``committed_mib`` is the truth; the seq advances without a gap alarm. seq 1 / a lower seq than followed = epoch."""
        with self._lock:
            st = self._st(card)
            seq = int(seq)
            arena = float(committed_mib)
            st["snapshots"] += 1
            line = None
            if st["acks"] > 0 and seq <= int(st["seq"]):
                if seq == 1 or seq < int(st["seq"]):
                    line = self._resync(st, card, arena, st["committed_mib"], seq, ev, -1, 0, f"seq {seq} after {int(st['seq'])}: the peer restarted (new epoch)", epoch=True)
                else:
                    st["dups"] += 1
                    return {"booked_mib": st["committed_mib"], "resync": False, "why": "duplicate seq", "line": None}
            st.update(committed_mib=arena, seq=float(seq), acks=st["acks"] + 1)
            return {"booked_mib": arena, "resync": line is not None, "why": "epoch" if line else "", "line": line}

    def may_claim(self, card: int, mib: float, live_free_mib: Optional[float], floor_mib: float) -> Tuple[bool, str]:
        """The check of a LAND decision: may the arena of ``card`` back ``mib`` more -- the card's live free less the hard floor must carry it. Unreadable live free = not decided here
        (True, named): the account never invents a refusal from a missing figure."""
        if live_free_mib is None:
            return True, "no live free reading: not decided by the account"
        room = float(live_free_mib) - float(floor_mib)
        if float(mib) > room:
            return False, f"claim {float(mib):.0f} MiB > live free {float(live_free_mib):.0f} MiB - floor {float(floor_mib):.0f} MiB = {max(0.0, room):.0f} MiB"
        return True, "fits above the floor"

    def effect(self) -> Dict[str, float]:
        e: Dict[str, float] = {}
        with self._lock:
            for c, st in sorted(self.cards.items()):
                e[f"arena_committed_mib_c{c}"] = float(st["committed_mib"])
                e[f"arena_unknown_mib_c{c}"] = float(st["unknown_mib"])
                e[f"arena_unknown_abs_mib_c{c}"] = float(st["unknown_abs_mib"])
                e[f"arena_resyncs_c{c}"] = float(st["resyncs"])
                e[f"arena_gaps_c{c}"] = float(st["gaps"])
                e[f"arena_epochs_c{c}"] = float(st["epochs"])
        return e


ACCOUNT = ArenaAccount()

_WARNED: Dict[str, bool] = {}


#: ack dict keys of C's format (desk/formhp-arena3-1110 a1dc5f5833, ``VmmFields.event``): ev, layer, slots, delta_bytes (signed), committed_bytes, committed_mib, experts_mib, seq[, nack]
def book_ack_dict(boss: Any, card: int, ack: Any, stream: bool = True) -> Any:
    """The wire's last step: an arena ack DICT (``Result.arena`` / ``vm.last_ack``) -> the Hauptverteiler (``arena_ack`` for a STREAM, ``arena_snapshot`` for the one-ack-per-record
    transport). A malformed dict is named and skipped; never raises, never refuses."""
    try:
        d = dict(ack)
        mib = float(d.get("committed_mib", float(d.get("committed_bytes", 0)) / MIB))
        if not stream:
            return boss.arena_snapshot(int(card), mib, int(d["seq"]), str(d.get("ev", "rows")))
        return boss.arena_ack(int(card), int(d.get("delta_bytes", 0)), mib, int(d["seq"]), str(d.get("ev", "?")), int(d.get("layer", -1)), int(d.get("slots", 0)),
                              epoch=d.get("epoch"), new_epoch=bool(d.get("new_epoch", False)), lost=int(d.get("lost", 0)))
    except Exception:  # noqa: BLE001 -- a malformed ack: the next one finds the gap
        try:
            boss.instrument_error("formhp_vram_arena_acct.book_ack_dict", __import__("sys").exc_info()[1])
        except Exception:  # noqa: BLE001
            pass
        return None


def book_ack_stream(boss: Any, card: int, acks: Any) -> int:
    """A card's acks in ONE stream, booked in ``seq`` order whatever order they arrived in. -> how many were booked."""
    n = 0
    try:
        for a in sorted((dict(x) for x in acks), key=lambda x: int(x.get("seq", 0))):
            if book_ack_dict(boss, card, a, stream=True) is not None:
                n += 1
    except Exception:  # noqa: BLE001
        pass
    return n


#: one ``AckRingReader`` per card (the shm ring of that card's arena, ``formhp_arena_ackring``). The account of a peer is only as fresh as the last drain of THIS ring.
_RINGS: Dict[int, Any] = {}


def register_ring(card: int, path: str) -> None:
    """Arm the ring reader of ``card`` (the host's side of ``formhp_arena_ackring``, called once per card at its arm / board attach). Same path twice = no-op; another path
    replaces the reader (the old one is closed). A missing ackring module (a lean build without numpy / shm) is a silent no-op: the ROWS transport keeps working."""
    try:
        from flliper.srt import formhp_arena_ackring as _ar

        rd = _RINGS.get(int(card))
        if rd is not None and getattr(rd, "path", None) == path:
            return
        if rd is not None:
            try:
                rd.close()
            except Exception:  # noqa: BLE001
                pass
        _RINGS[int(card)] = _ar.AckRingReader(path)
    except Exception:  # noqa: BLE001 -- an instrument of the account
        return


def drain_arena_acks(boss: Any, card: int) -> int:
    """The READ POINT of one card's ack ring (the host at a control step / a planning event): ``pending()`` is the cheap O(1) look, only then the drain. -> how many acks were
    booked (0 = nothing to read, no ring, or a failure -- this never raises). ``book_ack_stream`` sorts by seq, so a ring-full ``resync`` (seq 0) is booked FIRST on purpose: the
    arena's stand is the base the following deltas ride on."""
    try:
        rd = _RINGS.get(int(card))
        if rd is None:
            return 0
        if not rd.pending():
            return 0
        return book_ack_stream(boss, int(card), rd.drain())
    except Exception:  # noqa: BLE001
        return 0


def reset_rings() -> None:
    """Close every ring reader and forget the cards (the test helper's twin of ``ACCOUNT.reset()``, deliberately a SEPARATE call: the accounts and the readers are two things)."""
    for c in list(_RINGS):
        try:
            _RINGS[c].close()
        except Exception:  # noqa: BLE001
            pass
    _RINGS.clear()
