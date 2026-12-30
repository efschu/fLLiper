# SPDX-License-Identifier: Apache-2.0
"""Form B (FormHP) lockstep tier-map publication (WP11b: connects WP12 swaps to the WP4 exchange).

WHY THIS EXISTS
---------------
Every rank classifies the router's ids itself (``FormhpPeerRuntime`` runs the
host's ``ExpertTierMap.classify`` on the shipped ids with its OWN copy of the
map; a peer that disagrees with the host about where expert ``e`` of layer
``l`` lives computes a lookup the host never asked for, or skips one the host
counts on -- a wrong answer with no error). The WP12 swap executor edits the
map between rounds. This module is the missing piece: the executor's edit is
published to the peers over the SAME link and the SAME put + monotone-flag
discipline as the MoE windows (no ``torch.distributed`` after boot), numbered,
verified by fingerprint, and ordered against the MoE windows so that no window
ever runs on two different maps.

PROTOCOL (one outstanding record, never a collective)
-----------------------------------------------------
The control region is a TAIL of each exchange window (``control_base``,
after the MoE slots; ``geometry_with_control`` sizes it, the exchange itself
never touches it):

    peer window (host -> peer inbox)         host window (peer -> host acks)
    base +   0  u32 flag = table_seq         base +  64*seat  u32 ack flag = applied table_seq
    base +  64  header: table_seq u32,       base + 128+16*seat  u8[8] fingerprint of the peer's map
                n_cells u32, 2 x u32 0,
                u8[8] fingerprint after
    base +  96  cells int32 [n, 5]  = (layer, expert, tier, slot, cpu_row)

* ``table_seq`` is a per-epoch counter (1, 2, 3 ...), carried in the flag and
  in the record header (a torn payload shows as header != flag), compared with
  the exchange's serial arithmetic. Cells are ABSOLUTE assignments (idempotent,
  independent of the planner's stale-plan check); applying the same record twice
  is harmless.
* The host publishes ONLY at a round boundary (between forwards, the same
  place the executor runs; a publish with a window in flight is
  :class:`FormhpPublishMidRound`) and only when the previous record has been
  acked by BOTH peers (one record outstanding: a second put would overwrite a
  record the peer has not read yet). The driver SKIPS the swap step instead
  (nothing planned, nothing moved) while a record is outstanding.
* Ordering rule that makes the lockstep without a blocking round trip: the
  record + flag are written BEFORE the next round's first MoE request, in the
  host's program order, to the same peer over the same ordered link. A peer
  that sees the layer-0 request therefore finds the control flag already
  set; ``FormhpPeerRuntime.serve_round`` checks the control flag BEFORE it
  serves layer 0 and once more right after the request is visible (the
  request can only be visible after the record). It applies the cells, then
  puts its fingerprint + the ack flag, then serves the layer.
* The host checks the acks when the first window of the next round has been
  collected (the peers cannot have produced layer 0's partial earlier): flag
  >= table_seq and fingerprint == host fingerprint. Any disagreement is
  :class:`FormhpTierMapDivergence` (the peer raises it too, after acking, so
  both sides name it), and the host poisons the epoch like any failed window.

The boot agreement (``formhp_declaration`` carries ``tier_map_fingerprint``)
stays: it proves the maps equal at epoch start; this proves each swap.
"""

from __future__ import annotations

import collections
from flliper.srt.formhp_boot_window import SERVING_DEADLINE_S  # nemochonk-422b-1225
import dataclasses
import hashlib
import os
import queue
import struct
import threading
import time

#: formhp-hotack-1107: a gap between two ack checks (one per round, at layer 0) longer than this = no round ran (idle): the ack
#: deadline clock restarts -- a peer acks only at a round start, so idle time never counts against it
ACK_IDLE_GAP_S = 1.0
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_round_tally as _round_tally
from flliper.srt.layers.moe.formhp_exchange import (
    SEQ_MODULUS,
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpPeerDeadline,
    seq_not_older,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

__all__ = [
    "FormhpControlError",
    "FormhpPublishMidRound",
    "FormhpPublishBusy",
    "FormhpCommitTorn",
    "FormhpStampRefused",
    "FormhpTierMapDivergence",
    "KIND_COMMIT",
    "KIND_PREPARE",
    "KIND_LAND",
    "KIND_ROWS",
    "KIND_STAGE",
    "KIND_SEATS",
    "ROWS_LEND",
    "ROWS_RETURN",
    "kind_holds_rounds",
    "ControlLayout",
    "geometry_with_control",
    "tier_map_digest",
    "post_open",
    "post_close",
    "posted_record",
    "cells_of_programs",
    "apply_cells",
    "HostControl",
    "PeerControl",
    "HostTablePublisher",
    "LockstepBackend",
    "LockstepSwapDriver",
]

CELL_WORDS = 5  # layer, expert, tier, slot, cpu_row (all int32)
# Record kinds (header word 2; formhp-swaps-1026). COMMIT = the classic table edit (cells are absolute assignments;
# with a swap data plane the peer first copies the incoming experts' bytes into their slots). PREPARE = the cascade's
# staging request: cells (layer, expert, tier, slot, up_index) name the experts a peer must copy OUT of its slots
# into the swap mailbox; the map does not change (the ack carries the unchanged fingerprint). Header word 3 = the
# cascade job id that tags the mailbox payloads of both records.
KIND_COMMIT = 0
#: pf5l3m3-1114 (PF5L3m2 boot 315482159e D log Z.18287-18343: the 3080 peers died in ``PeerSwapData.commit`` -- "AttributeError: 'DirectLanes' object has no attribute 'index'" at ``bar.index(self.seat, DOWN, job)``): a PF2b place
#: swap's cell records (moved-back / intra) name experts whose BYTES the host wrote into the 3080's slot itself (BAR1 write_runs); the peer must only FLIP its map, there is no DOWN slot to read. The record carries this job id
#: (op bits 3 = no PF2b stage build op); ``PeerSwapData.commit`` takes it as flip-only.
#: z1b22-1115 (boot Z1B21 d9f724d900, D log ..._1116_000633.D.log Z.61171: ``FORMHP-PF2B-RUN episode=4 refused: place swap step: RuntimeError: value cannot be converted to type int without overflow``): the record's job
#: travels in header word 3, an INT32 of ``HostControl.send`` (``header = torch.zeros(8, dtype=torch.int32); header[3] = int(job)``, read back by the peer as ``int(hdr[3])`` of a uint32 view) -- the
#: former value ``(1 << 40) | 3`` could not be written into it at all (the first PF2b episode that reached its first cell record, ``commit_moved``, died there; pf5l3m3's tests faked ``send`` and never met the header).
#: 30 bits up: no cascade job counter ever gets there, and the value reads the same signed and unsigned.
PF2B_COMMIT_JOB = (1 << 30) | 3
KIND_PREPARE = 1
# formhp-cpuswap-1026 (commit = flip): LAND = cells (layer, expert, tier, SPARE slot, down_index) name the incoming experts a
# peer copies from its DOWN slots (mailbox, or BAR1 at down_index >= BAR_K0) into slots NO expert of its map references --
# on its swap thread, beside the rounds; the map does not change (the ack carries the unchanged fingerprint). The later
# COMMIT names the same slots and is then a table flip only.
KIND_LAND = 2
# formhp-vramhaus-1108 S5b-P ROWS = cells (layer, -1, tier, rows, 0): the peer of ``tier`` keeps ``rows`` rows of its expert arena in ``layer`` for experts;
# the field tails above them (emptied by PF2b's place swap, still MAPPED and BAR1-exported -- no unmap: a re-mapped born allocation would leave the 5090's
# BAR1 binding on stale memory) become its stage pool (formhp_peer_rows: a MemPool over a pluggable allocator). Header word 3 = op | n << 2: ROWS_LEND
# registers the tails, ROWS_RETURN takes them back (acked only once the pool is empty). The map does not change (the ack carries the unchanged
# fingerprint); a peer that cannot (no born arena, a live expert in a lent row, the pool not empty) NACKs like a V100 seat (NACK_FP). Holds rounds.
KIND_ROWS = 3
ROWS_LEND = 1
ROWS_RETURN = 2
# formhp-pf2b-runner-1108 REAL_RUNNER STAGE = the PF2b stage pipeline's episode records (formhp_pf2b_order: ARM / GO / END; header word 3 = op | episode << 2,
# cells 5 x int32 as there). The map does not change (the ack carries the unchanged fingerprint); a peer whose stage service cannot arm NACKs (NACK_FP).
# Holds rounds (kind_holds_rounds): a GO must be applied BEFORE the round it announces -- that round is the stage pass on every peer.
KIND_STAGE = 4
# SEATS = a partner card leaves the group or comes back while the server runs (formhp_card_out): cells (seat, op, round low, round high, 0). The map does not change (the ack carries the unchanged fingerprint);
# the seat that is named may refuse (NACK_FP), every other one only answers.
KIND_SEATS = 5
#: records that change no map and that a card may refuse: a refusal is noted (``HostControl.take_nacks``), it is no divergence
KINDS_NEUTRAL = (KIND_PREPARE, KIND_LAND, KIND_ROWS, KIND_STAGE, KIND_SEATS)

#: formhp-pdconcfix-1030: the most one window read of lane D's ack-release poll (``PeerControl.ack_due_nowait``) may wait. A healthy
#: 4-byte read lands in tens of microseconds; the poll runs every ``liveness_every_s`` inside the armed round.
ACK_POLL_BUDGET_S = 0.002
#: .. and behind a result so long at the most until a read has come back (:meth:`HostControl.look_behind_a_result`)
RESULT_READ_S = 0.05
#: formhp-v100-room-1106 NACK: the 8 bytes an external V100 seat writes into its ack fingerprint word when it REFUSES a LAND / PREPARE
#: (no free local slot, a host spare that is not one, an expert not held -- formhp_v100_peer.NACK_FP, the same bytes); the 8 bytes behind
#: it carry (layer, expert, capacity, held) as 4 x u16. The map of that seat is unchanged (a LAND / PREPARE never edits a map), so the
#: host drops the job (formhp_swap_cascade ``_nack_drop``): the experts stay where they are. A real fingerprint equals it with 2^-64.
NACK_FP = b"V100NACK"
#: formhp-acknowait-1102: HostControl.acked reads that did not land within ACK_POLL_BUDGET_S (answered "not acked yet")
ACKED_STATS = {"busy": 0, "late": 0, "late_records": 0}

#: formhp-p1cascade-1107: the diagnostic line printed once, right before the ack deadline (rounds clock, formhp-hotack-1107) raises
ACK_LATE_MARK = "FORMHP-CONTROL-ACK-LATE"


def acked_nowait_on() -> bool:
    """formhp-acknowait-1102 ``FLLIPER_FORMHP_ACKED_NOWAIT`` (default ON; 0 = HostControl.acked reads blocking, as before)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_ACKED_NOWAIT", "1")).strip().lower() not in ("0", "false", "off", "no")


def kind_holds_rounds(kind: int) -> bool:
    """formhp-pdconc1b-fixlane-1030 (Q1 MUSS 1): does a PENDING record of ``kind`` hold back the start of a round on a peer?

    The ONE type rule shared by ``PeerControl.ack_due`` (the pre-armed round's early release, formhp-ackrel-1028) and
    ``formhp_lane.PeerLanes.begin`` (R-L3: a lane does not open a round while such a record waits for the other lane's boundary).
    True for COMMIT (the map flips) and LAND (the armed kernel declines on it, ``formhp_xchg_kernels.cu`` FORMHP_PEER_SOFT_CTRL,
    and acks it at the next boundary); False for a PREPARE: it changes no map and no slot a round reads -- the copy-out only READS
    expert slots into the swap mailbox / the BAR1 UP slots (``PeerSwapData._prepare_copy``), its ack carries the unchanged
    fingerprint, and the armed kernel itself runs on a pending PREPARE (``formhp_xchg_kernels.cu`` FORMHP_CTRL_KIND_PREPARE)."""
    return int(kind) != KIND_PREPARE


def peer_ack_now_on() -> bool:
    """formhp-relocev-1109 S1b ``FLLIPER_FORMHP_PEER_ACK_NOW`` (default ON; 0 = a finished asynchronous LAND / PREPARE / STAGE is acked at the next boundary only)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_PEER_ACK_NOW", "1")).strip().lower() not in ("0", "false", "off", "no")


#: formhp-relocev-1109 S1b FORMHP-PEER-ACKNOW: the waiter thread's early acks of this process (boot totals) -- ``now`` acked from the waiter, ``miss`` no cached digest,
#: ``stale`` the map moved since the cache (boundary acks), ``raced`` the boundary acked first, ``skip`` a job error / a non-map-neutral kind (boundary)
ACKNOW_STATS = {"now": 0, "miss": 0, "stale": 0, "raced": 0, "skip": 0, "diverged": 0, "busy": 0, "error": 0}
#: review-relocev-s0s3-1109 B5: how long the waiter thread's early-ack attempt waits for ``_ack_lock`` (``PeerLanes.cond``); a holder that keeps it longer acks the record itself
ACKNOW_LOCK_WAIT_S = 0.002
ACKNOW_MARK = "FORMHP-PEER-ACKNOW"
_ACKNOW_KINDS = ("LAND", "PREPARE", "STAGE", "ROWS")   # R3c: ROWS in flight only on a V100 seat (the 3080 answers ROWS at once)

#: formhp-round-stamp-1111: the round stamp in the record header (header bytes 24-31, uint64 little endian, CURSOR units --
#: the same round count the peers' cursors / door sequences carry; engine-round -> cursor translation is plan_base, step 3).
#: Stamp 0 = no stamp = apply immediately as today; stamp R > 0 = a COMMIT becomes due at every peer before layer 0 of round R
#: (while held: not applied, not acked, holds no round). Only KIND_COMMIT may carry one. The header stays 32 bytes -- cells
#: keep starting at base+96, the contiguous put (send) is unchanged.
ROUND_STAMP_MARK = "FORMHP-ROUND-STAMP"


def round_stamp_on() -> bool:
    """formhp-round-stamp-1111 ``FLLIPER_FORMHP_ROUND_STAMP`` (default ON; 0 = ``send`` ignores stamps -- the old immediate way)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_ROUND_STAMP", "1")).strip().lower() not in ("0", "false", "off", "no")


TABLE_ROUND_MARK = "FORMHP-TABLE-ROUND"
TABLE_ROUND_ENV = "FLLIPER_FORMHP_TABLE_ROUND"


def table_round_on() -> bool:
    """v100-1225 ``FLLIPER_FORMHP_TABLE_ROUND`` (default ON, read at every record; 0 = a record names a round only where its sender gives it one, and only those are compared)."""
    return str(os.environ.get(TABLE_ROUND_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def write_stamp(stamp: int) -> bytes:
    """The header tail (header bytes 24-31): round R as uint64 little endian; 0 = no stamp."""
    return struct.pack("<Q", int(stamp) & 0xFFFFFFFFFFFFFFFF)


def read_stamp(hdr: bytes) -> int:
    """The inverse of :func:`write_stamp`, read from a full 32-byte record header."""
    return int(struct.unpack("<Q", bytes(hdr[24:32]))[0])


def stamp_due(stamp: int, current_round: Optional[int]) -> Tuple[bool, bool]:
    """ONE rule for both peers: is a record with this stamp due at ``current_round`` -- ``(due, late)``?

    Stamp 0 is immediately due (today's behaviour). No round count (``None``): due immediately -- a peer without a counter
    must never hold a stamp (named once by the caller). A future stamp (``stamp > current_round``) holds. A passed stamp
    applies AND counts late: the host missed the round agreement; that case is named (``stamp_late``), never silent."""
    s = int(stamp)
    if s == 0:
        return True, False
    if current_round is None:
        return True, False
    cur = int(current_round)
    if s > cur:
        return False, False
    return True, s < cur


#: nemochonk-1222 (condition 1):
#: a stamped COMMIT whose ack must name the ROUND before which the
#: peer switched its map. A bit of header word 2 (the kind; the kernels compare it with PREPARE only). A peer's table changes at round boundaries only, so
#: "record n before round R" on every rank is the table version of every round: the fingerprint says WHICH map, this says SINCE WHEN.
KIND_F_ROUND_ACK = 0x100
KIND_MASK = 0xFF


def ack_word(digest: bytes, applied_round: int) -> bytes:
    """The 8 bytes a peer acks a ``KIND_F_ROUND_ACK`` record with: the map digest XOR the round (cursor units, u64 LE) before which it applied the record. The existing
    checksum word, no extra put or read; :func:`ack_round_of` reads the round back when the digest is the host's."""
    return (int.from_bytes(bytes(digest)[:8], "little") ^ (int(applied_round) & 0xFFFFFFFFFFFFFFFF)).to_bytes(8, "little")


def ack_round_of(word: bytes, digest: bytes) -> Optional[int]:
    """The round in an :func:`ack_word` over ``digest``; None = the word is over ANOTHER map (what is left of the XOR is no round count)."""
    r = int.from_bytes(bytes(word)[:8], "little") ^ int.from_bytes(bytes(digest)[:8], "little")
    return r if r < (1 << 40) else None


DEFAULT_MAX_CELLS = 1024  # 1024 cells = 512 swapped pairs = 20 KiB; a step's byte cap allows 96 pairs
_ALIGN = 64
_HDR_OFF = 64
_CELLS_OFF = 96


class FormhpControlError(RuntimeError):
    """The tier-table publication cannot proceed -- by name."""


class FormhpPublishMidRound(FormhpControlError):
    """A publish was attempted while an MoE window sequence is in flight."""


class FormhpPublishBusy(FormhpControlError):
    """A publish was attempted while the previous record is not acked yet."""


class FormhpCommitTorn(FormhpControlError):
    """formhp-flipguard-1103b (delta review of 7495a663e): a COMMIT failed AFTER bytes were written in place (landings into the
    vacated homes, the post-wait CPU-row copy) or after the host flipped its map, and BEFORE its record reached the peers -- the host
    either routes experts onto bytes of other experts or holds a map the peers do not. Not recoverable in place: raised past the
    cascade's ``_disable`` so the process stops by name instead of computing with wrong weights."""


class FormhpStampRefused(FormhpControlError):
    """formhp-round-stamp-1111 (review A3, Auflage 1 -- the FormhpCommitTorn pattern): a peer WITHOUT a round count refused a
    stamped COMMIT (``PeerControl._apply_one`` answers with the NACK word; detail ``(stamp & 0xFFFF, 0, 0, 0)``). The peers whose
    acks are in applied the record, the refusing peer did not -- the ranks now diverge, so continuing would compute with two
    different maps (same class of defect as ``FormhpCommitTorn``). Named ONCE: counted (``stamp_renack``), logged CRITICAL once,
    the SHADOW's evidence written, then the in-flight state is released (``expected_fp = None``) so the refusal does not repeat
    in every later round."""


#: why the cards' tables disagree, from the moment on they do: written where the host makes one of these errors (the two above, FormhpTierMapDivergence), emptied by the end of the process alone
TORN: List[str] = []


def torn_here(why: str) -> str:
    TORN.append(str(why)[:600])
    return why


def end_if_torn() -> None:
    """In front of every round (formhp_scheduler_hooks.round_tick) and of every result that is taken over (formhp_table_gate.accept). These errors end the server where nobody takes them for one of his own; there are many hands between the exchange and the scheduler (a tier that asks
    for room, an instrument, a hook that names what it catches), and one that goes on behind such an error computes with other experts than the ones he means. Whoever caught it, no round follows."""
    if TORN:
        raise FormhpCommitTorn(f"the cards' tables disagree, and the error that said so was caught on its way: {TORN[0]}")


class FormhpTierMapDivergence(FormhpControlError):
    """Two ranks hold different tier maps after a published swap."""


def _align(n: int, a: int = _ALIGN) -> int:
    return -(-n // a) * a


#: formhp-devdraft-ackfp-1028 (FORMHP-ACKFP-NOSYNC): the host reads a peer's ack fingerprint (8 bytes of its BAR1 window, a CUDA
#: tensor on the host card) with the same off-stream window read the ack FLAG already uses (FormhpExchangeV2._read_u32 ->
#: formhp_pfcpp.read_words), not with ``.cpu()``: that is a synchronous D2H on the compute stream, issued right after the verify
#: launch (FormhpGraphWindow.after_replay -> rt.after_layer0 -> verify(block=False)), so the host stood still until the verify
#: graph was done after every acked table record (py-spy formb165 bs1: 9.3 % of the TP0 scheduler thread in _host_np). The ack
#: protocol orders the fingerprint before the flag; the compute stream orders nothing here. Self-test on the first check: both reads
#: must give the same 8 bytes (FORMHP-ACKFP-NOSYNC self-test PASSED/FAILED), else the .cpu() read stays. Switch
#: FLLIPER_FORMHP_ACKFP_NOSYNC, default on.
ACKFP_ENV = "FLLIPER_FORMHP_ACKFP_NOSYNC"
ACKFP_TAG = "FORMHP-ACKFP-NOSYNC"


def ackfp_nosync_on() -> bool:
    import os

    return str(os.environ.get(ACKFP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _window_words_bytes(ex, off: int, n_words: int) -> Optional[bytes]:
    """``4 * n_words`` bytes of the exchange window at ``off`` through the off-stream read (None = not available: a CPU window,
    the native read off or refused)."""
    window = getattr(ex, "window", None)
    if window is None or not getattr(window, "is_cuda", False):
        return None
    pf_on = getattr(ex, "_pf_on", None)
    if pf_on is None or not pf_on():
        return None
    from flliper.srt.layers.moe import formhp_pfcpp

    got = formhp_pfcpp.read_words(window, int(off), int(n_words))
    if got is None:
        return None
    return np.asarray(got, dtype=np.uint32).astype("<u4").tobytes()


def _host_np(t: torch.Tensor, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """A window slice -> an OWNED numpy array. The ONE way this module reads exchange-window bytes into numpy: on a
    peer the window is the BAR1 landing zone in the 3080's VRAM (a CUDA tensor; ``.numpy()`` raises "can't convert
    cuda:0 device type tensor to numpy" -- formb14, first cascade job), on the host it is pinned host memory; ``.cpu()``
    is a D2H copy in the first case and a no-op in the second, ``.copy()`` makes the result independent of the live
    window either way. ``dtype`` reinterprets the (contiguous) bytes."""
    a = t.detach().cpu().contiguous().numpy().copy()
    return a if dtype is None else a.view(dtype)


def hdr_words(ex: Any, off: int) -> np.ndarray:
    """formhp-round-stamp-1111 (review e): the ENTIRE 32-byte record header in ONE window read -- uint32 words
    (word 2 = kind, 4-5 = fingerprint, 6-7 = the round stamp). Every pending check that needs several words shares this
    one read instead of paying a BAR1 D2H per word (on a 3080 peer the window is VRAM and every ``_read_u32`` is its own
    read). Stub exchanges without a tensor window keep word reads."""
    win = getattr(ex, "window", None)
    if win is None:
        r = getattr(ex, "_read_u32", None)
        return np.array([int(r(off + 4 * i)) for i in range(8)], np.uint32)
    return _host_np(win[off:off + 32]).view(np.uint32)


@dataclasses.dataclass(frozen=True)
class ControlLayout:
    """Offsets of the control tail (window-relative bytes). Pure."""

    base: int
    max_cells: int
    n_peers: int = 2
    #: v100-direkt-1228: where the inbox begins in a partner's window that ends behind it (``FormhpExchangeGeometry.short_windows``); -1 = at ``base``, as in every other one
    inbox_base: int = -1

    @property
    def _inbox(self) -> int:
        return self.base if self.inbox_base < 0 else self.inbox_base

    @property
    def inbox_flag(self) -> int:
        return self._inbox

    @property
    def inbox_header(self) -> int:
        return self._inbox + _HDR_OFF

    @property
    def inbox_cells(self) -> int:
        return self._inbox + _CELLS_OFF

    def ack_flag(self, seat: int) -> int:
        return self.base + 64 * seat

    def ack_fp(self, seat: int) -> int:
        return self.base + 64 * self.n_peers + 16 * seat

    @property
    def bytes(self) -> int:
        peer_side = _CELLS_OFF + self.max_cells * CELL_WORDS * 4
        host_side = 64 * self.n_peers + 16 * self.n_peers
        return max(peer_side, host_side)

    @property
    def end(self) -> int:
        return self.base + self.bytes

    @property
    def inbox_end(self) -> int:
        """Behind the last byte of a record in a partner's window."""
        return self.inbox_cells + self.max_cells * CELL_WORDS * 4

    @classmethod
    def of(cls, geometry: FormhpExchangeGeometry, max_cells: int = DEFAULT_MAX_CELLS, peer: Optional[int] = None) -> "ControlLayout":
        """``peer`` = whose window the inbox is asked of; the acks, in the host's, lie at the same place for all."""
        base = _align(max(geometry.required_host_window_bytes, geometry.required_peer_window_bytes))
        short = peer is not None and int(peer) in getattr(geometry, "short_windows", ())
        return cls(base=base, max_cells=int(max_cells), n_peers=len(geometry.peers), inbox_base=_align(geometry.required_peer_window_bytes) if short else -1)


def geometry_with_control(geometry: FormhpExchangeGeometry,
                          max_cells: int = DEFAULT_MAX_CELLS) -> FormhpExchangeGeometry:
    """The same geometry with ``window_bytes`` grown to hold the control tail
    (the MoE slots are untouched; the exchange never reads past them)."""
    lay = ControlLayout.of(geometry, max_cells)
    short = getattr(geometry, "short_windows", ())
    return dataclasses.replace(geometry, window_bytes=max(geometry.window_bytes, lay.end), **({"short_bytes": ControlLayout.of(geometry, max_cells, short[0]).inbox_end} if short else {}))


# ---------------------------------------------------------------------------
# Fingerprint + cell algebra
# ---------------------------------------------------------------------------
def digest_parts(parts: Iterable[Tuple[Sequence[int], bytes]]) -> bytes:
    """First 8 bytes of the sha256 over ``(str(tuple(shape)), raw bytes)`` of each part, in order: THE digest format of the tier map (einecode S2: the V100 peer
    hashes its own numpy tables through this function, no second copy of the format). ``tier_map_digest`` feeds it the three tier tensors."""
    h = hashlib.sha256()
    for shape, raw in parts:
        h.update(str(tuple(shape)).encode())
        h.update(raw)
    return h.digest()[:8]


def tier_map_digest(tier_map: ExpertTierMap, prefer_host: bool = False, extra: Optional[np.ndarray] = None) -> bytes:
    """First 8 bytes of ``formhp_worker_forward.tier_map_fingerprint`` (sha256
    over the three tier tensors): the value acks carry.

    ``prefer_host`` (formhp-hostrunde2-1027): the host's COMMIT on the captured decode path digests the map's HOST copy
    (same dtypes and shapes, kept by apply_cells -> note_cells) -- the same bytes without a device read, i.e. without
    waiting for the stream (the draft in flight, the landing copies). Every other digest -- the peers' acks above all --
    keeps reading the DEVICE tables: that is what names a map that diverged on the card (a peer compares its device
    digest with the host's announced one; the host's own copy is checked against its device by verify_host_tables).

    formhp-tiermap-1109 F1: the map the host has ANNOUNCED is the live map plus the cells of the ONE record whose host edit is still posted
    (:func:`post_open`; a fill land staged into the round-head post: the peers applied it at once, the host's tables take it only at the
    post's confirm). A digest of a tier map with an open post hashes copies of the tables with those cells written in (idempotent: a table that
    already holds them is unchanged), so every sender -- PREPARE, LAND, ROWS, STAGE, the COMMIT -- digests the map the peers hold. ``extra`` =
    cells to write in as well (``formhp_handback_nopause.digest_after``: the map AFTER a record's cells; one hash code for both)."""
    tabs = (tier_map.tier_of, tier_map.slot_of, tier_map.cpu_row)
    host = getattr(tier_map, "host_tables", None)
    from_host = False
    if prefer_host and callable(host) and _host_digest_on():
        tabs = host()
        from_host = True
    ov = _digest_overlay(tier_map, extra, from_host)
    if ov is not None:
        tabs = overlay_tables(tabs, ov)
    return digest_parts((t.shape, t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()) for t in tabs)


# ---------------------------------------------------------------------------
# formhp-tiermap-1109: the posted record (7xb4, tiermap-divergenz-1109.md)
# ---------------------------------------------------------------------------
#: ``FLLIPER_FORMHP_TIERMAP_POSTED_OVERLAY`` (default ON; 0/false/no/off = the digest of the live map only, as before: the emergency switch)
POSTED_SWITCH = "FLLIPER_FORMHP_TIERMAP_POSTED_OVERLAY"
POSTED_FE = "tiermap-posted"
POSTED_MARK = "FORMHP-CONTROL"
#: an unconfirmed post older than this stops refusing COMMITs (named once): a post that never confirms is a defect of the hand-back, not a reason to hold the
#: cascade for good
POSTED_STALE_S = 30.0
POSTED_STATS: Dict[str, int] = {"posts": 0, "neutral_while_open": 0, "commit_refused": 0, "closed": 0, "stale": 0, "lines": 0}


def posted_overlay_on() -> bool:
    import os

    return str(os.environ.get(POSTED_SWITCH, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


class PostedRecord:
    """The ONE record of a tier map whose host edit is posted (announced to the peers, not on the host's tables / card yet)."""

    __slots__ = ("seq", "cells", "t0", "confirmed", "landed", "stale_said")

    def __init__(self, seq: int, cells: np.ndarray):
        self.seq = int(seq)
        self.cells = cells
        self.t0 = time.monotonic()
        #: the books' confirm ran (``note_cells``: the host tables hold the cells). The post's EVENT may still be out (a flushed confirm = stream order)
        self.confirmed = False
        #: ``() -> bool`` the post's card event is complete (None = no event to wait for)
        self.landed: Optional[Callable[[], bool]] = None
        self.stale_said = False

    def prune(self, cells: np.ndarray) -> None:
        """A later edit rewrote some of the posted cells (``ExpertTierMap.note_cells``, after the confirm): the newer value stands, the overlay must not put the
        posted one back over it."""
        a = np.asarray(cells, np.int64).reshape(-1, CELL_WORDS)
        if not a.size or not self.cells.size:
            return
        key = self.cells[:, 0] * (1 << 20) + self.cells[:, 1]
        hit = np.isin(key, a[:, 0] * (1 << 20) + a[:, 1])
        if hit.any():
            self.cells = self.cells[~hit]


def reset_posted_for_tests() -> None:
    for k in POSTED_STATS:
        POSTED_STATS[k] = 0


def posted_record(tier_map) -> Optional[PostedRecord]:
    """The open post of ``tier_map`` (None = none). A post whose confirm ran and whose event is complete is closed here (the lazy end of a flushed confirm)."""
    rec = getattr(tier_map, "_posted", None)
    if rec is None:
        return None
    if rec.confirmed and (rec.landed is None or _safe_landed(rec.landed)):
        _posted_closed(tier_map, rec)
        return None
    return rec


def flag_in_host_memory(ex: Any, peer: int) -> bool:
    """True = the host's puts reach ``peer`` through a host-staged window: its request flag lies in host memory (``ExchangeLink`` route names)."""
    names = getattr(getattr(ex, "transport", None), "route_names", None)
    try:
        return names is not None and str(names().get(int(peer), "")) == "host_staged"
    except Exception:  # noqa: BLE001 -- unknown route: the wake as before
        return False


def _safe_landed(fn: Callable[[], bool]) -> bool:
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 -- an unreadable event stays open (idempotent, costs a later COMMIT only)
        return False


def _posted_closed(tier_map, rec: PostedRecord) -> None:
    tier_map._posted = None
    POSTED_STATS["closed"] += 1
    fe = _posted_fe()
    if fe is not None:
        fe.observe(POSTED_FE, (time.monotonic() - rec.t0) * 1e3, "open_ms")


def post_open(tier_map, seq: int, cells: np.ndarray) -> bool:
    """formhp-tiermap-1109 F3: the host announces record ``seq`` (``cells``) whose own edit it posts (digest_after): until :func:`post_close` the tier
    map's digests include the cells. Call BEFORE ``HostControl.send`` (the shadow sees it in ``on_send``). At most ONE post is open: a second is a named
    error. False = the switch is off (nothing opened)."""
    if not posted_overlay_on():
        return False
    cur = posted_record(tier_map)
    if cur is not None:
        raise FormhpControlError(
            f"formhp-tiermap-1109: record {int(seq)} is posted while record {cur.seq}'s host edit is still posted (open {time.monotonic() - cur.t0:.3f} s, "
            f"confirmed={cur.confirmed}): one post at a time -- the hand-back stages a land only after the post before it landed")
    a = dedupe_last(np.asarray(cells, np.int32).reshape(-1, CELL_WORDS)) if np.asarray(cells).size else np.zeros((0, CELL_WORDS), np.int32)
    tier_map._posted = PostedRecord(seq, np.array(a, np.int64, copy=True))
    POSTED_STATS["posts"] += 1
    fe = _posted_fe()
    if fe is not None:
        fe.count(POSTED_FE, "posts")
    return True


def post_close(tier_map, landed: Optional[Callable[[], bool]] = None) -> bool:
    """formhp-tiermap-1109 F3: the post's books ran (the confirm closure: the host tables hold the cells). ``landed`` = ``() -> bool``, the post's card
    event is complete: with it the overlay stays open until that is true (a flushed confirm is after stream order, not the event; idempotent, so
    open longer costs only a later COMMIT); without it it closes now. True = closed."""
    rec = getattr(tier_map, "_posted", None)
    if rec is None:
        return False
    rec.confirmed = True
    rec.landed = landed
    return posted_record(tier_map) is None


def posted_cells_for(tier_map, host_tables: bool) -> Optional[np.ndarray]:
    """The cells of the open post a table read must write in (None = none). ``host_tables``: the read is the host copy -- it holds the cells from the post's
    confirm on, so only an UNCONFIRMED post is written in; a device read also gets a confirmed post that the card's event has not completed (a flushed confirm:
    the cells that a later edit rewrote were pruned by ``note_cells``)."""
    if not posted_overlay_on():
        return None
    rec = posted_record(tier_map)
    if rec is None or not rec.cells.size or (rec.confirmed and host_tables):
        return None
    return rec.cells


def _digest_overlay(tier_map, extra: Optional[np.ndarray], host_tables: bool = False) -> Optional[np.ndarray]:
    """The cells to write into the tables a digest hashes: the open post's, then ``extra`` (last write of a cell wins). None = none."""
    parts: List[np.ndarray] = []
    pc = posted_cells_for(tier_map, host_tables)
    if pc is not None:
        parts.append(pc)
    if extra is not None:
        e = np.asarray(extra, np.int64).reshape(-1, CELL_WORDS)
        if e.size:
            parts.append(e)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def overlay_tables(tabs: Sequence, cells: np.ndarray) -> List[torch.Tensor]:
    """Copies of the three tables (tier_of, slot_of, cpu_row) with ``cells`` written in (the last write of a cell wins). No device write, no table touched."""
    a = dedupe_last(np.asarray(cells, np.int64).reshape(-1, CELL_WORDS))
    out = [t.detach().cpu().clone() for t in tabs]
    if a.size:
        li, ei = torch.from_numpy(a[:, 0].copy()), torch.from_numpy(a[:, 1].copy())
        for col, t in zip((2, 3, 4), out):
            t[li, ei] = torch.from_numpy(a[:, col].copy()).to(t.dtype)
    return out


def _posted_fe():
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001 -- no framework: no line
        return None
    if POSTED_FE not in fe._FEATURES:
        def verdict(f, win_s):
            c = f.counters
            om = f.samples.get("open_ms", [])
            extra = (f"posts={int(c.get('posts', 0))} neutral_while_open={int(c.get('neutral_while_open', 0))} "
                     f"commit_refused={int(c.get('commit_refused', 0))} stale={int(c.get('stale', 0))} "
                     f"open_ms_p50={fe.fmt(fe.pct(om, 0.5)) if om else '-'} open_ms_p90={fe.fmt(fe.pct(om, 0.9)) if om else '-'}")
            if int(c.get("stale", 0)):
                return "HARM", "a posted record never confirmed (its COMMIT hold was lifted after POSTED_STALE_S)", extra
            if int(c.get("neutral_while_open", 0)):
                return "OK", "PREPARE / LAND / ROWS / STAGE went while a record's host edit was posted: each digested the announced map (before: a divergence risk)", extra
            return "OK", "no record went while a host edit was posted", extra

        try:
            fe.register(POSTED_FE, "posted_open_ms", 50.0, 1.0, cost="one table copy + a few cells per digest while a post is open (only then)",
                        physics_src="the post is issued at the next round head and lands 1-3 rounds later (rounds_to_issue)", verdict_fn=verdict)
        except TypeError:  # an older framework
            fe.register(POSTED_FE, "posted_open_ms", 50.0, 1.0)
    return fe


def _host_digest_on() -> bool:
    """FLLIPER_FORMHP_TIERMAP_HOST_DIGEST (default on; 0/false/no/off = digest from the device tables as before)."""
    import os

    return str(os.environ.get("FLLIPER_FORMHP_TIERMAP_HOST_DIGEST", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def cells_of_programs(programs: Sequence) -> np.ndarray:
    """``PairProgram`` s (post-edit executor output) -> int32 [n, 5] absolute
    cells ``(layer, expert, tier, slot, cpu_row)``; the last write of a cell
    wins, cells unique per record."""
    seen = {}
    for prog in programs:
        for expert, (tier, slot, row) in ((prog.swap.promote, prog.new_promote),
                                           (prog.swap.demote, prog.new_demote)):
            seen[(int(prog.layer), int(expert))] = (int(tier), int(slot), int(row))
    out = np.zeros((len(seen), CELL_WORDS), np.int32)
    for i, ((layer, expert), (tier, slot, row)) in enumerate(seen.items()):
        out[i] = (layer, expert, tier, slot, row)
    return out


#: formhp-unmapfix-1030 MAP-BOUND: ``{id(tier_map): fn(layer) -> rows with pages}`` -- the host's live map, registered by
#: HostKvElastic (``ArenaRows.mapped_rows``); a map without an entry is not checked (peers, tests).
_ROW_BOUND: dict = {}


def register_row_bound(tier_map, fn, rows=None) -> None:
    """``rows``: the same numbers as an int32 array [layers] whoever registers keeps up to date -- a record is held against it in one compare then, not layer by layer."""
    if fn is None:
        _ROW_BOUND.pop(id(tier_map), None)
        return
    import weakref

    try:
        ref = weakref.ref(tier_map)
    except TypeError:  # not weak-referenceable: identity kept by a strong reference
        ref = (lambda tm=tier_map: tm)
    _ROW_BOUND[id(tier_map)] = (ref, fn, rows)


def _row_bound_entry(tier_map):
    ent = _ROW_BOUND.get(id(tier_map))
    if ent is None:
        return None, None
    ref, fn, rows = ent
    if ref() is not tier_map:  # a dead map's id reused by another object
        _ROW_BOUND.pop(id(tier_map), None)
        return None, None
    return fn, rows


def _row_bound_of(tier_map):
    return _row_bound_entry(tier_map)[0]


def _map_bound_on() -> bool:
    import os

    return os.environ.get("FLLIPER_FORMHP_MAP_BOUND", "1").strip().lower() not in ("0", "false", "off", "no")


def bound_violations(tier_map, cells) -> list:
    """formhp-unmapfix-1030: ``[(layer, expert, slot, bound), ...]`` of the host-tier cells of ``cells`` at an arena row without
    pages -- empty when none, when the map has no registered bound, or with ``FLLIPER_FORMHP_MAP_BOUND=0``. Never raises; the
    writers ask it BEFORE their own mirror edit and defer by name (the cascade's commit entry), ``apply_cells`` refuses on it."""
    fn, rows = _row_bound_entry(tier_map)
    cells = np.asarray(cells, np.int64).reshape(-1, CELL_WORDS) if np.asarray(cells).size else np.zeros((0, CELL_WORDS), np.int64)
    if fn is None or cells.size == 0 or not _map_bound_on():
        return []
    host = cells[cells[:, 2] == 0]  # TIER_HOST
    if rows is not None:
        top = rows[host[:, 0]]
        over = host[:, 3] >= top
        return [(int(c[0]), int(c[1]), int(c[3]), int(b)) for c, b in zip(host[over], top[over])] if over.any() else []
    bad = []
    for l in np.unique(host[:, 0]).tolist():
        bound = int(fn(int(l)))
        sel = host[(host[:, 0] == l) & (host[:, 3] >= bound)]
        bad.extend((int(c[0]), int(c[1]), int(c[3]), bound) for c in sel)
    return bad


def check_row_bound(tier_map, cells: np.ndarray) -> None:
    """formhp-unmapfix-1030 FORMHP-MAP-BOUND: a record that would point a 5090 (host-tier) expert at an arena row without
    pages is refused WHOLE before any byte of the map is written, named with the cells and the writer's stack. formb206
    and formb207: the Marlin MoE decode faulted reading rows 122 / 113 of a w13 arena (gpucore.715 / .935); the
    UNMAP-GUARD at the unmap saw a clean map in formb207, so the bad cell came from a writer after it -- this is the one door
    every writer (cascade commit, fill land, hand-back, kv-elastic edit) passes. ``FLLIPER_FORMHP_MAP_BOUND=0`` = Notaus."""
    bad = bound_violations(tier_map, cells)
    if bad:
        import logging
        import traceback

        shown = ", ".join(f"L{l}/e{e}->row{s}>={b}" for l, e, s, b in bad[:8])
        logging.getLogger(__name__).error("FORMHP-MAP-BOUND REFUSED: %d host cell(s) point at arena rows without pages (%s%s); writer stack:\n%s",
                     len(bad), shown, " ..." if len(bad) > 8 else "", "".join(traceback.format_stack(limit=14)))
        raise FormhpControlError(f"FORMHP-MAP-BOUND: {len(bad)} host cell(s) at arena rows without pages ({shown}) -- record "
                                 "refused before any map write")


#: formhp-gs0c-1110 CPU-ROW invariant: a cell that puts an expert on the CPU tier (tier 3) must name its CPU row (>= 0)
_CPU_TIER = 3
CPU_ROW_STATS = {"cells_without_row": 0, "records": 0, "refused": 0}
_CPU_ROW_SAID = [0]


def _cpu_row_guard_on() -> bool:
    import os

    return os.environ.get("FLLIPER_FORMHP_CPU_ROW_GUARD", "1").strip().lower() not in ("0", "false", "off", "no")


def cpu_cells_without_row(cells) -> list:
    """formhp-gs0c-1110: ``[(layer, expert, slot), ...]`` of the cells that set ``tier == CPU`` with ``cpu_row < 0`` (NO_ROW). Boot 7xc4d: such an
    expert (47, 200) was planned from row -1 -- ``store.cpu[l][-1]`` is the LAST reserve row, never written (scales 0) -- and its zeros reached the
    5090 slot and from there every card. A CPU expert without a row has no bytes to compute with."""
    a = np.asarray(cells, np.int64).reshape(-1, CELL_WORDS) if np.asarray(cells).size else np.zeros((0, CELL_WORDS), np.int64)
    bad = a[(a[:, 2] == _CPU_TIER) & (a[:, 4] < 0)]
    return [(int(c[0]), int(c[1]), int(c[3])) for c in bad]


def check_cpu_rows(cells) -> None:
    """The invariant at the one door every writer passes (``apply_cells``): COUNTED (``CPU_ROW_STATS``) and named with the writer's stack
    -- the first record and every 64th -- and the record is refused WHOLE before any map byte is written (a TIER_CPU cell without a row routes
    tokens to zero weights). ``FLLIPER_FORMHP_CPU_ROW_GUARD=0`` = count and name only."""
    bad = cpu_cells_without_row(cells)
    if not bad:
        return
    import logging
    import traceback

    CPU_ROW_STATS["records"] += 1
    CPU_ROW_STATS["cells_without_row"] += len(bad)
    refuse = _cpu_row_guard_on()
    if CPU_ROW_STATS["records"] == 1 or CPU_ROW_STATS["records"] % 64 == 0:
        shown = ", ".join(f"L{l}/e{e}" for l, e, _s in bad[:8])
        logging.getLogger(__name__).error(
            "FORMHP-CPU-ROW TIER_CPU without cpu_row: %d cell(s) (%s%s) in record #%d, total cells=%d%s; writer stack:\n%s", len(bad), shown,
            " ..." if len(bad) > 8 else "", CPU_ROW_STATS["records"], CPU_ROW_STATS["cells_without_row"],
            " -- record REFUSED" if refuse else " (FLLIPER_FORMHP_CPU_ROW_GUARD=0: applied)", "".join(traceback.format_stack(limit=14)))
    if refuse:
        CPU_ROW_STATS["refused"] += 1
        raise FormhpControlError(f"FORMHP-CPU-ROW: {len(bad)} cell(s) put an expert on the CPU tier without a CPU row "
                                 f"(first L{bad[0][0]}/e{bad[0][1]}) -- record refused before any map write")


def dedupe_last(cells: np.ndarray) -> np.ndarray:
    """formhp-hang1135-1030: one cell per (layer, expert), the LAST one of the record -- the order semantics of the numpy
    mirror (formhp_kv_elastic._apply_cells loops the list, the last write wins). The device edit below is three separate
    ``index_put`` (tier, slot, cpu_row); with a duplicate index torch leaves the winner UNDEFINED on CUDA, so a record naming
    one expert twice could leave the device map at another value than the mirror -- even tier from one cell and slot from
    the other -- and the planners, which read only the mirror, would then unmap a row the decode still reads (formb206:
    Marlin MoE decode fault on row 122 of a w13 arena right after a lend to k=122). Order of the kept cells is
    preserved; a record without duplicates comes back unchanged (same object)."""
    if cells.shape[0] < 2:
        return cells
    key = cells[:, 0].astype(np.int64) * (1 << 20) + cells[:, 1].astype(np.int64)
    rev_first = np.unique(key[::-1], return_index=True)[1]
    if rev_first.size == key.size:
        return cells
    keep = np.sort(key.size - 1 - rev_first)
    return cells[keep]


#: formhp-nanlong-1104 SLOT PROVENANCE: per (tier, layer, slot) the LAST map edit that placed an expert there -- monotonic time,
#: caller (two frames: e.g. ``_fill_land<-_fill_step``) and the expert. The NaN response / the DOWN source check / the fill gate name
#: it for a slot found with non-finite scale words (230bn: six layer-43 5090 slots, 230bl: (46, 6) at host:52 -- which writer placed
#: them was not in the log). Host-tier and 3080 cells only (a CPU cell names a row, not a slot). Price: one frame walk + three numpy
#: fancy assignments per ``apply_cells`` call (not per cell). ``FLLIPER_FORMHP_SLOT_PROVENANCE`` (default ON).
_PROV = {"t": None, "who": None, "exp": None, "names": [], "ids": {}}
_PROV_SLOTS = 1024


def _prov_on() -> bool:
    import os

    return str(os.environ.get("FLLIPER_FORMHP_SLOT_PROVENANCE", "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def _prov_caller() -> str:
    import sys

    try:
        f = sys._getframe(3)   # 0 this, 1 _prov_note, 2 apply_cells, 3 its caller
        a = f.f_code.co_name
        b = f.f_back.f_code.co_name if f.f_back is not None else "-"
        return f"{a}<-{b}"
    except Exception:  # noqa: BLE001
        return "?"


def _prov_note(cells: np.ndarray, num_layers: int) -> None:
    try:
        if not _prov_on():
            return
        c = np.asarray(cells, np.int64).reshape(-1, CELL_WORDS)
        sel = (c[:, 2] != 3) & (c[:, 3] >= 0) & (c[:, 3] < _PROV_SLOTS)   # 3 = TIER_CPU (a row, not a slot)
        if not sel.any():
            return
        c = c[sel]
        if _PROV["t"] is None or _PROV["t"].shape[1] < int(num_layers):
            L = max(int(num_layers), int(c[:, 0].max()) + 1)
            _PROV["t"] = np.full((3, L, _PROV_SLOTS), np.nan)
            _PROV["who"] = np.full((3, L, _PROV_SLOTS), -1, np.int32)
            _PROV["exp"] = np.full((3, L, _PROV_SLOTS), -1, np.int32)
        who = _prov_caller()
        wid = _PROV["ids"].get(who)
        if wid is None:
            wid = _PROV["ids"][who] = len(_PROV["names"])
            _PROV["names"].append(who)
        tier = np.clip(c[:, 2], 0, 2)
        _PROV["t"][tier, c[:, 0], c[:, 3]] = time.monotonic()
        _PROV["who"][tier, c[:, 0], c[:, 3]] = wid
        _PROV["exp"][tier, c[:, 0], c[:, 3]] = c[:, 1]
    except Exception:  # noqa: BLE001 -- an instrument never breaks a map edit
        pass


def slot_provenance(tier: int, layer: int, slot: int) -> Optional[Tuple[float, str, int]]:
    """(age in s, caller, expert) of the last recorded map edit that placed an expert in ``slot`` of ``layer`` on ``tier``
    (0 = 5090, 1/2 = 3080 seats); None = nothing recorded."""
    t = _PROV["t"]
    if t is None or not (0 <= int(tier) <= 2) or not (0 <= int(layer) < t.shape[1]) or not (0 <= int(slot) < t.shape[2]):
        return None
    v = float(t[int(tier), int(layer), int(slot)])
    if not np.isfinite(v):
        return None
    w = int(_PROV["who"][int(tier), int(layer), int(slot)])
    return (time.monotonic() - v, _PROV["names"][w] if 0 <= w < len(_PROV["names"]) else "?",
            int(_PROV["exp"][int(tier), int(layer), int(slot)]))


def apply_cells(tier_map: ExpertTierMap, cells: np.ndarray, non_blocking: bool = False) -> None:
    """Assign the cells into a map, in place (device tensors included). The
    one function the host AND every peer use, so the maps cannot differ by the
    way the edit is applied.

    ``non_blocking`` (formhp-bs1-1027, the host's COMMIT on the captured decode path only): the five pageable ``.to(dev)``
    of the classic edit are each a ``memcpy_and_sync`` -- five waits for the whole current stream, which at that tick also
    holds the next round's draft (formb94: commit_flip_send ~1.0 ms per COMMIT part, 44-53 ms per job of ~45 parts). Here
    the cells go to the card as ONE pinned int64 block with ``non_blocking=True`` (the caching host allocator keeps the
    pinned block until the copy ran) and the three index assignments read it from the device: same values, same
    stream order (every edit before every kernel launched after it on that stream), no host wait. The caller orders
    what reads the map behind it (the cascade records its commit event right after)."""
    if cells.size == 0:
        return
    cells = dedupe_last(np.asarray(cells, np.int32).reshape(-1, CELL_WORDS))
    check_row_bound(tier_map, cells)
    check_cpu_rows(cells)   # formhp-gs0c-1110: TIER_CPU without cpu_row is named (stack) and refused before any map write
    layer = torch.from_numpy(cells[:, 0].astype(np.int64))
    expert = torch.from_numpy(cells[:, 1].astype(np.int64))
    if int(layer.min()) < 0 or int(layer.max()) >= tier_map.num_layers or int(expert.min()) < 0 \
            or int(expert.max()) >= tier_map.num_experts:
        raise FormhpControlError(
            f"a published cell lies outside the {tier_map.num_layers} x {tier_map.num_experts} map"
        )
    dev = tier_map.tier_of.device
    if non_blocking:
        blk = torch.from_numpy(np.ascontiguousarray(cells[:, :CELL_WORDS].T.astype(np.int64)))  # [5, n]
        on_card = dev.type == "cuda"
        if on_card:
            from flliper.srt.formhp_pin_fallback import to_card

            d = to_card(blk, dev, "control.cells")
        else:
            d = blk.to(dev)
        tier_map.tier_of[d[0], d[1]] = d[2].to(tier_map.tier_of.dtype)
        tier_map.slot_of[d[0], d[1]] = d[3].to(tier_map.slot_of.dtype)
        tier_map.cpu_row[d[0], d[1]] = d[4].to(tier_map.cpu_row.dtype)
    else:
        layer, expert = layer.to(dev), expert.to(dev)
        tier_map.tier_of[layer, expert] = torch.from_numpy(cells[:, 2].astype(np.uint8)).to(dev)
        tier_map.slot_of[layer, expert] = torch.from_numpy(cells[:, 3].astype(np.int16)).to(dev)
        tier_map.cpu_row[layer, expert] = torch.from_numpy(cells[:, 4].astype(np.int32)).to(dev)
    note = getattr(tier_map, "note_cells", None)
    if note is not None:  # formhp-prefill3-1026: the host mirror of the live CPU rows follows every edit
        note(cells)
    pfv = getattr(tier_map, "_pf_view", None)
    if pfv is not None:
        # formhp-v100-1106 S5e: the host's prefill view follows every edit, except the cells of its prefill copies (an expert with a
        # copy is a static V100 expert; a cell moving one invalidates its copy -- the copy row keeps serving prefill, named once)
        copies = getattr(tier_map, "_pf_copies", {}) or {}
        keep = np.asarray([int(c[1]) not in copies.get(int(c[0]), {}) for c in cells], dtype=bool)
        if not keep.all() and not getattr(tier_map, "_pf_moved_said", False):
            tier_map._pf_moved_said = True
            import logging as _lg

            _lg.getLogger(__name__).warning("FORMHP-CONTROL a table record moves an expert that has a prefill copy: its prefill hits stay "
                                            "on the copy (the V100 seats are static; named once)")
        if keep.any():
            apply_cells(pfv, cells[keep], non_blocking=non_blocking)
    _prov_note(cells, int(tier_map.num_layers))  # formhp-nanlong-1104: who placed which expert in which slot, when


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------

#: formhp-flipguard-1103 (review 85 A2): the words :meth:`HostControl.preflight` names its refusals with -- one source for the
#: refusal text and its kind (:func:`preflight_kind`)
PREFLIGHT_GATE = "lane gate"
PREFLIGHT_CAPACITY = "exceed the control capacity"


def preflight_kind(why: str) -> str:
    """formhp-flipguard-1103: the kind of a :meth:`HostControl.preflight` refusal -- ``gate`` (a lane round open / lanes fatal: wait for
    a boundary of every lane), ``capacity`` (the record can never go out: waiting does not help) or ``ack`` (the record before is
    still outstanding)."""
    w = str(why)
    if w.startswith(PREFLIGHT_GATE):
        return "gate"
    if PREFLIGHT_CAPACITY in w:
        return "capacity"
    return "ack"


#: formhp-ackfrist-1107 FEATURE-EFFECT ``table-ack``: the ack latency FROM SENDING (the peer's own CLOCK_MONOTONIC ns of its ack minus the host's
#: send time -- measured at the ack, not at whenever the host looks) and the records that crossed an idle pause (no round for more than
#: ``ACK_IDLE_GAP_S`` between the send and the first check): ``acked_in_idle`` = the peers acked inside the pause (the event-driven release
#: worked), ``late_after_idle`` = acked only after the pause (the old way; the host's ack clock restart carried it). Target 0 late.
ACK_FE = "table-ack"
#: formhp-v100ack-1111: the per-seat ack latency line (HostControl._ack_lat_line): a COMMIT is logged only when a seat needed this many ms, or among the first ACK_LAT_FIRST records
ACK_LAT_SLOW_MS = 100.0
ACK_LAT_FIRST = 8
ACK_TS_MAX_S = 3600.0


def _ack_fe():
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001 -- no framework: no line
        return None
    if ACK_FE not in fe._FEATURES:
        def verdict(f, win_s):
            c = f.counters
            lat = f.samples.get("metric", [])
            land = f.samples.get("land_ack_ms", [])
            late = int(c.get("late_after_idle", 0))
            extra = (f"records={int(c.get('records', 0))} ack_ms_p50={fe.fmt(fe.pct(lat, 0.5)) if lat else '-'} "
                     f"ack_ms_p90={fe.fmt(fe.pct(lat, 0.9)) if lat else '-'} land_ack_ms_p50={fe.fmt(fe.pct(land, 0.5)) if land else '-'} "
                     f"land_ack_ms_p90={fe.fmt(fe.pct(land, 0.9)) if land else '-'} across_idle={int(c.get('across_idle', 0))} "
                     f"acked_in_idle={int(c.get('acked_in_idle', 0))} late_after_idle={late} "
                     f"clock_rearms={int(c.get('clock_rearms', 0))} ts_unusable={int(c.get('ts_unusable', 0))}")
            for key, name in (("seen", "seen_ms"), ("lag", "host_lag_ms")):      # qwen-1224: send -> the host knows of the last answer; the last answer -> the host knows (the bell's part)
                v = f.samples.get(name, [])
                extra += f" {name}_p50={fe.fmt(fe.pct(v, 0.5)) if v else '-'} {name}_p90={fe.fmt(fe.pct(v, 0.9)) if v else '-'} {key}_n={len(v)}"
            if late:
                return "HARM", "a record crossed an idle pause and was acked only after it (a peer applies at its next round)", extra
            if int(c.get("across_idle", 0)):
                return "OK", "every record that crossed an idle pause was acked inside it", extra
            return "OK", "no record crossed an idle pause in the window", extra

        try:
            fe.register(ACK_FE, "ack_latency_ms_from_send", 25.0, 2.0,
                        cost="two_u64_reads_per_acked_record_(off-stream_window_read)",
                        physics_src="the peer's idle wait ticks every liveness_every_s=2_ms, then applies the record at its boundary",
                        verdict_fn=verdict)
        except TypeError:  # an older framework
            fe.register(ACK_FE, "ack_latency_ms_from_send", 25.0, 2.0)
    return fe


#: formhp-pf2b-end2-1109 P9: the PF2b stage ops whose ack comes after a build (job word op = job & 3; formhp_pf2b_order.OP_LEND / OP_ARM -- a test pins both)
STAGE_BUILD_OPS = {0: "LEND", 1: "ARM"}



def _ring_ctrl(rec: Optional[int] = None) -> int:
    """formhp-idleloop-1112: tell the detached peers a control record was published (formhp_peerwake CTRL; ``rec`` = its flag value: the ring can be at a card before the record is). A no-op without a
    configured ringer; never raises, never blocks. Returns how many peers heard it."""
    try:
        from flliper.srt import formhp_peerwake as _pw

        return int((_pw.ring_ctrl() if rec is None else _pw.ring_ctrl(rec)) or 0)
    except Exception:  # noqa: BLE001 -- the peer's own idle checks still see the record at its next event
        return 0


RING_AGAIN_MARK = "FORMHP-CONTROL-RING-AGAIN"
#: qwen-1224: a record that a peer has not answered after this many seconds is rung for again, then after twice as long each time, up to every RING_AGAIN_MAX_S
RING_AGAIN_S, RING_AGAIN_MAX_S = 0.1, 3.2


def _announce_ctrl_edge() -> None:
    """A HostControl exists: this process publishes control records, so it announces the control edge of the wake (a peer blocks only when BOTH edges are announced).
    At construction, not at import (review A2): the announcement belongs to the publisher that exists, and a test's ``reset_for_tests`` must be able to start from none."""
    try:
        from flliper.srt import formhp_peerwake as _pw_cap

        _pw_cap.register_capability(_pw_cap.CAP_CTRL)
    except Exception:  # noqa: BLE001 -- a loader without the package (a by-path test): no capability, no blocking peer
        pass


def in_group(peers: Iterable[int], away: Any = ()) -> List[Tuple[int, int]]:
    """(seat, rank) of the partner cards ``peers`` that are not out of the group (``away`` = seats), in seat order."""
    return [(s, int(p)) for s, p in enumerate(sorted(peers)) if s not in away]


class HostControl:
    """The host's end of the control tail (lives next to a host exchange)."""

    def __init__(self, exchange: FormhpExchangeV2, max_cells: int = DEFAULT_MAX_CELLS):
        if not exchange.is_host:
            raise FormhpControlError(f"rank {exchange.rank} is not the host of this exchange")
        if exchange.exchange_mode == "collective":
            raise FormhpControlError(
                "the exchange is in the degraded collective shape: a table publish needs put + flags"
            )
        self.ex = exchange
        self.layout = ControlLayout.of(exchange.geometry, max_cells)
        if exchange.geometry.window_bytes < self.layout.end:
            raise FormhpControlError(
                f"the exchange window is {exchange.geometry.window_bytes} B but the control tail ends at "
                f"{self.layout.end} B: size the geometry with geometry_with_control()."
            )
        self.counter_base = exchange._counter_base
        base_word = torch.tensor([self.counter_base], dtype=torch.uint32).view(torch.uint8)
        for seat in range(self.layout.n_peers):
            off = self.layout.ack_flag(seat)
            exchange.window[off:off + 4] = base_word
        _announce_ctrl_edge()   # formhp-idleloop-1112 (A2): this host publishes control records -- the control edge of the wake exists from here
        self.n_sent = 0
        self.expected_fp: Optional[bytes] = None
        self.last_kind = KIND_COMMIT
        self.t_sent = 0.0  # formhp-acknoblock-1027: when the record in flight went out (the non-blocking check's deadline)
        #: formhp-pdconc1b-lane-1029 (formhp_lane R-L2): ``gate() -> None | reason`` -- a record may go out only while no lane has a
        #: round open (refused by name, BEFORE anything is put); ``after_send()`` orders the other lane's next round behind it
        self.gate: Optional[Callable[[], Optional[str]]] = None
        self.after_send: Optional[Callable[[], None]] = None
        #: formhp-r4div-1102 FORMHP-CONTROL SHADOW (``formhp_control_shadow``): the map as announced, beside the live one (None = off)
        self.shadow = None
        #: formhp-tiermap-1109 F2: the host's live map (``attach_map``): the posted record (:func:`post_open`) lives on it
        self.tier_map = None
        #: formhp-v100-1106: seats that may ack LATE -- partner cards that take no prefill rows (``PeerCard.prefill`` False, the x4
        #: V100): a prefill round never reaches them, so they apply a record at their next decode round's start (the peer-side
        #: ordering rule is unchanged). ``verify`` does not wait for them; their fingerprint is checked once their ack is in
        #: (``_check_late``), and ``acked`` (the one-outstanding-record gate of ``send``) still needs them. Empty = the v2 host.
        self.lazy_seats: frozenset = frozenset()
        #: nemochonk-422b-1224: of these, the V100s that are MEMBERS of the rank world (formhp_topology.member_ranks): they run the 3080s' own round loop with its round count, so
        #: they can say before which round they switched. A round-ack record waits for them as for a 3080; every other late seat keeps the old rule
        self.member_seats: frozenset = frozenset()
        self._late: Dict[int, Tuple[int, bytes]] = {}
        #: formhp-v100-room-1106 NACK: the job id of the record in flight and the refusals read so far -- dicts (seq, job, kind, seat,
        #: peer, layer, expert, capacity, held), taken by the cascade (``take_nacks``)
        self.last_job = 0
        self.nacks: List[Dict[str, int]] = []
        self._late_kind: Dict[int, Tuple[int, int]] = {}
        self._late_from: Dict[int, Optional[int]] = {}           # v100-1225: of a late seat's record the round it holds from (:attr:`_holds_from`)

    def attach_map(self, tier_map) -> None:
        """formhp-r4div-1102: keep the announced map of ``tier_map`` (the host's live map) from now on -- call before the first record
        (boot). Decision-free; FLLIPER_FORMHP_CONTROL_SHADOW=0 = off. Also keeps the map itself (formhp-tiermap-1109 F2: the posted record's
        COMMIT order guard asks it), shadow or not."""
        self.tier_map = tier_map
        try:
            from flliper.srt.layers.moe import formhp_control_shadow as _sh

            if _sh.shadow_on():
                self.shadow = _sh.AnnouncedMap(tier_map)
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the boot
            import logging

            logging.getLogger(__name__).warning("FORMHP-CONTROL shadow not attached: %s: %s", type(exc).__name__, exc)

    #: seats that are out of the group (formhp_card_out): nobody writes into their windows, no answer of theirs is read or waited for. Their seat numbers, and everybody else's, stay
    away: frozenset = frozenset()
    #: formhp_card_out: why no table change may begin now ("" = it may): a card on its way back reads the whole table. One that goes out all the same ends the card's way back (:attr:`sent_through`), never the server's
    held = ""
    #: called with the number of every record that goes out while :attr:`held` is set
    sent_through: Optional[Callable[[int], None]] = None

    def here(self) -> List[Tuple[int, int]]:
        """(seat, rank) of the partner cards that are in the group, in seat order."""
        return in_group(self.ex.geometry.peers, self.away)

    def seats_here(self) -> List[int]:
        """... their seats alone."""
        return [s for s in range(int(self.layout.n_peers)) if s not in self.away]

    def late_here(self) -> List[int]:
        """The late seats (:attr:`lazy_seats`) that are in the group."""
        return sorted(int(s) for s in (getattr(self, "lazy_seats", ()) or ()) if int(s) not in self.away)

    # -- state ------------------------------------------------------------------
    @property
    def want(self) -> int:
        """The flag value of the record in flight (counter_base + n_sent)."""
        return (self.counter_base + self.n_sent) % SEQ_MODULUS

    def acked(self) -> bool:
        """Has every peer acked the last record? The BLOCKING read (``_read_u32``): ``send`` gates every record on it, ``verify`` and the
        cascade's commit path rely on it -- a True here is the ordering proof of the control channel.

        formhp-acknowait-1102 v2 (230am, ``FORMHP-SWAP DISABLED (state staging_up, job 1): FormhpPublishBusy: table
        record 1 is not acked ... @ send <- _commit_flip``, then both peers ``FormhpTierMapDivergence`` after table record 2): the bounded
        read answered "not acked" for an ack whose copy only took longer than ACK_POLL_BUDGET_S -- inside ``send`` that is not a retry but
        a refusal AFTER the host had flipped its own map; the COMMIT never reached the peers and the next record's fingerprint diverged.
        A copy that did not land is UNKNOWN, never "not acked": only the idle poll (:meth:`acked_nowait`) may treat it as a skip."""
        if self.n_sent == 0:
            return True
        if self.__dict__.get("_acked_ok_n") == self.n_sent:
            # review-relocev-s0s3-1109 B3: a bounded poll (:meth:`acked_nowait`) already read EVERY ack word of THIS record as acked -- an ack word only moves forward until the
            # next ``send``, so the blocking re-read (a D2H behind whatever the copy engines hold: 230ai 6 s) would answer the same; ``send`` / ``preflight`` after a True poll block no more
            if getattr(self, "_late", None):
                self._check_late()
            return True
        t0 = time.perf_counter()
        ok = all(
            seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), self.want)
            for seat in self.seats_here()
        )
        self._note_ack_read(t0)
        if getattr(self, "_late", None):
            self._check_late()
        if ok:
            self._again = None
            self._ring_acked()
        else:
            self._ring_again()
        return ok

    def _ring_again(self) -> None:
        """qwen-1224 (start 16e, 24.12.: record 2768 stood 422 s, both 3080s asleep beside it): somebody waits for the last record's answers and one is missing. The peers are told once more, from here,
        because everybody who waits asks here (the K/V's growth, a seat pair, the room's hand-back, the next exchange). It never stands in for an answer: nothing goes on before every card has given
        its own. A host at work rings nobody (:meth:`formhp_peerwake.PeerRinger.ring`: the next round brings the record), then this counts nothing."""
        t0 = float(self.__dict__.get("t_sent") or 0.0)
        if not t0:
            return                # no record of this control has gone out
        now = time.monotonic()
        a = self.__dict__.get("_again")
        if a is None or a[0] != self.n_sent:
            a = self._again = [int(self.n_sent), t0 + RING_AGAIN_S, 0, now]
        if now < a[1]:
            return
        a[1] = now + min(RING_AGAIN_S * 2.0 ** a[2], RING_AGAIN_MAX_S)
        if not _ring_ctrl(self.want):
            return
        if not a[2]:
            a[3] = now
        a[2] += 1
        ACKED_STATS["rung_again"] = ACKED_STATS.get("rung_again", 0) + 1
        n = ACKED_STATS["rung_again"]
        if n <= 8 or n & (n - 1) == 0:
            import logging

            logging.getLogger(__name__).warning("%s record %d (%s, job %d) is not answered by every card %.0f ms after it went out, the host is idle: rung again (%d. time for this record, %d since the "
                                                "boot); whoever waits for it goes on only with every answer", RING_AGAIN_MARK, self.n_sent,
                                                {KIND_COMMIT: "COMMIT", KIND_PREPARE: "PREPARE", KIND_LAND: "LAND", KIND_ROWS: "ROWS", KIND_STAGE: "STAGE", KIND_SEATS: "SEATS"}.get(int(self.last_kind), "?"), int(self.last_job), (now - t0) * 1e3, a[2], n)

    def unanswered_s(self) -> float:
        """Since how many seconds the last record has been rung for AGAIN without every card's answer (0.0 = it is answered, or nobody had to ring twice). Asks no card: what :meth:`acked` found."""
        a = self.__dict__.get("_again")
        if a is None or a[0] != self.n_sent or not a[2] or self.__dict__.get("_acked_ok_n") == self.n_sent:
            return 0.0
        return time.monotonic() - float(a[3])

    def _note_ack_read(self, t0: float) -> None:
        """review-relocev-s0s3-1109 B3: the wall (ms) of one ack-word read round (blocking or bounded) -- ``ack_read_ms_p99`` of the ``safepoint=`` field, a limit of the acceptance."""
        rm = self.__dict__.get("ack_read_ms")
        if rm is None:
            from collections import deque as _dq

            rm = self.ack_read_ms = _dq(maxlen=512)
        rm.append((time.perf_counter() - t0) * 1e3)

    def ack_read_ms_p99(self) -> float:
        v = sorted(self.__dict__.get("ack_read_ms") or ())
        return float(v[min(len(v) - 1, int(0.99 * len(v)))]) if v else 0.0

    def _ring_acked(self) -> None:
        """formhp-vramhaus-1108 S2-B: the FIRST read that finds the record in flight acked rings a prefill held for it (formhp_vram_haus.ring("ack"); a module
        lookup, one int compare per read otherwise -- no extra read: the cascade's own acked() / acked_nowait() calls see it)."""
        n = int(self.n_sent)
        if getattr(self, "_rung_n", -1) == n:
            return
        self._rung_n = n
        self._seen_t = (n, time.monotonic())      # qwen-1224: when somebody at the host first found every answer (:meth:`_ack_book`: how long after the last one)
        try:
            import sys as _sys

            vh = _sys.modules.get("flliper.srt.formhp_vram_haus")
            if vh is not None:
                vh.ring("ack")
        except Exception:  # noqa: BLE001 -- the hold ends at its deadline
            pass

    def _acked_prompt(self) -> bool:
        """:meth:`acked` without the late seats (formhp-v100-1106: ``lazy_seats``); the v2 host: :meth:`acked` itself."""
        lazy = getattr(self, "lazy_seats", ())
        if not lazy or self._round_ack:       # (nemochonk-422b-1224: a round-ack record is read of EVERY seat -- left out here, the check behind layer 0 would stand in a wait for a V100)
            return self.acked()
        if getattr(self, "_late", None):
            self._check_late()
        return all(seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), self.want)
                   for seat in self.seats_here() if seat not in lazy)

    def _note_late_cells(self, cells: Any) -> None:
        """The experts of the COMMIT just numbered, kept until every late seat acked it (:meth:`late_experts_open`)."""
        if not (getattr(self, "lazy_seats", ()) or ()):
            return
        c = np.asarray(cells, np.int64).reshape(-1, CELL_WORDS)
        n, keys = int(self.n_sent), np.unique((c[:, 0] << 32) | c[:, 1])
        self.__dict__.setdefault("_late_cells", collections.deque()).append((n, keys))
        self.__dict__.setdefault("_late_last", {}).update(dict.fromkeys(keys.tolist(), n))

    def late_experts_open(self, seat: int, layers: Any, experts: Any) -> np.ndarray:
        """nemochonk-422b-1223 (found by the Qwen line, 24.12.): [n] bool, True while a table record that moves this expert is not applied by the late seat yet. A load posted
        then overtakes the record: the card takes the copy, applies the older record after it, gave the copy back ("this expert left for another tier"), kept the entry of its
        shadow book, and the switch that followed routed the expert to a row without its bytes -- it added nothing to the sum and nobody said so (the card's own rules since
        then: formhp_v100_copies). The lane board is host memory, the record goes behind the running round. The caller asks again at its next scan; only this expert waits, not
        the card. A seat that acks before the round's result is never open.

        qwen-1224: asked of the LAST record that moves the expert (``_late_last``) -- a seat acks in order, so it is open exactly as long as that one is. Every record was searched for every question
        before: 1.5 ms with twenty of them open, 4 to 6 with sixty (a V100 acks between two passes of a prompt only), once per move on the scheduler thread, up to 20 ms of the pause between two passes
        (start 15c, 24.12.)."""
        l, e = np.asarray(layers, np.int64).reshape(-1), np.asarray(experts, np.int64).reshape(-1)
        out = np.zeros(l.size, np.bool_)
        lazy = self.late_here()
        book = self.__dict__.get("_late_cells")
        if int(seat) not in lazy or not book or not l.size:
            return out
        last: Dict[int, int] = self.__dict__["_late_last"]
        if self.__dict__.get("_acked_ok_n") == self.n_sent:       # a poll already saw every ack of the last record
            book.clear()
            last.clear()
            return out
        n_of = [last.get(k) for k in ((l << 32) | e).tolist()]
        if all(n is None for n in n_of):
            return out
        poll = getattr(self.ex, "_try_read_u32", None)            # (bounded: a word that did not land in time counts as "not yet")
        flags = {int(s): self.ex._read_u32(self.layout.ack_flag(int(s))) if poll is None else poll(self.layout.ack_flag(int(s)), ACK_POLL_BUDGET_S) for s in lazy}
        acked = lambda s, n: flags[s] is not None and seq_not_older(flags[s], (self.counter_base + n) % SEQ_MODULUS)  # noqa: E731
        while book and all(acked(int(s), book[0][0]) for s in lazy):
            n, keys = book.popleft()
            for k in keys.tolist():
                if last.get(k) == n:
                    del last[k]
        for i, n in enumerate(n_of):
            out[i] = n is not None and not acked(int(seat), n)
        return out

    def late_expert_open(self, seat: int, layer: int, expert: int) -> bool:
        """:meth:`late_experts_open` for one."""
        return bool(self.late_experts_open(seat, [int(layer)], [int(expert)])[0])

    def lazy_answered(self, n: int, job: int = 0) -> bool:
        """formhp-pf2b-armlazy-1125 (208): has EVERY late seat (``lazy_seats``: the V100s) answered record ``n`` -- ack or NACK? :meth:`verify`
        never waits for them (formhp-v100-1106: their answer is checked "when its next round starts"), which is right for a table record and
        wrong for a PF2b ARM: the host streams a V100's weights the moment the ARM counts as acked, and a V100 that is still arming ZEROES
        its bulk lane afterwards (``open_windows``) -- the arrive words are gone, its landing times out, the episode is refused after 90 s.
        A refusal that is the seat's latest answer is booked here (``take_nacks`` reads it) when no late entry did. True without late
        seats. Reads the seats' ack words as :meth:`_acked_prompt` does; never waits."""
        lazy = [int(x) for x in (getattr(self, "lazy_seats", ()) or ()) if 0 <= int(x) < int(self.layout.n_peers) and int(x) not in getattr(self, "away", ())]
        if not lazy or int(n) <= 0:
            return True
        want = (self.counter_base + int(n)) % SEQ_MODULUS
        flags = {x: self.ex._read_u32(self.layout.ack_flag(x)) for x in lazy}
        if not all(seq_not_older(v, want) for v in flags.values()):
            return False
        if getattr(self, "_late", None):
            self._check_late()          # books the refusal of a late seat whose entry is this record's (or names its divergence)
        for x, v in flags.items():
            if int(v) != int(want) or self._ack_fp_bytes(self.layout.ack_fp(x)) != NACK_FP:
                continue
            if not any(int(k.get("seq", -1)) == int(n) and int(k.get("seat", -1)) == x for k in (getattr(self, "nacks", ()) or ())):
                self._note_nack(int(n), int(KIND_STAGE), int(job), x)
        return True

    def look_behind_a_result(self) -> None:
        """formhp_table_gate.landed: compare what is there, wait for no card. (Only by a read beside the compute stream, :meth:`_reads_beside`: the next round is on that one already.) A read that did not come back in its 2 ms
        says nothing about the card: it is asked for again, for RESULT_READ_S at the most, and an answer that is there is not taken for one that is missing."""
        end, beside = None, self._reads_beside()
        if beside is not self.__dict__.get("_beside_said"):
            self._beside_said = beside
            self._say_result_gate(beside)
        while True:
            if self.expected_fp is None or self.n_sent == 0:
                back = self._look_at_late()
            elif not beside:
                return
            elif self.acked_nowait():
                if self.expected_fp is not None:
                    self.verify(block=False)  # (somebody has found it acked before, and did not compare)
                return
            else:
                back = not self.__dict__.get("_ack_read_out", False)
            now = time.perf_counter()
            end = now + RESULT_READ_S if end is None else end
            if back or now >= end:
                if not back:
                    n = self.result_reads_out = int(self.__dict__.get("result_reads_out", 0)) + 1
                    if n <= 3 or n % 64 == 0:
                        import logging

                        logging.getLogger(__name__).warning("FORMHP-CONTROL a card's answer to table record %d could not be read in %.0f ms behind a result (n=%d): it is compared behind the next one",
                                                            self.n_sent, RESULT_READ_S * 1e3, n)
                return

    def _say_result_gate(self, beside: bool) -> None:
        """Once a start, behind the first result, and again when it changes: does the comparison behind a result work here, and why (not)?"""
        import logging

        if beside:
            why = "read beside the compute stream" if self.__dict__.get("_ackfp_nosync") else "the host's window lies in the host's memory, a card's answer is a plain load"
        elif not ackfp_nosync_on():
            why = f"{ACKFP_ENV}=0"
        elif self.__dict__.get("_ackfp_nosync") is False:
            why = "the read beside the compute stream has failed its self-test"
        else:
            why = "the read beside the compute stream has not been tested yet: it is with the first record a card answers"
        logging.getLogger(__name__).log(logging.INFO if beside else logging.WARNING, "FORMHP-RESULT-GATE %s: a result a card computed with another expert table is %s (%s)", "ON" if beside else "OFF",
                                        "not used" if beside else "found out behind the next launch only, its tokens may have gone out", why)

    def _reads_beside(self) -> bool:
        """Is a card's answer read without waiting for the compute stream? A window in the host's memory (V100 cards in the group): a plain load. One on the card: once the read beside that stream has passed its self-test."""
        if self.__dict__.get("_ackfp_nosync"):
            return True
        window = getattr(self.ex, "window", None)
        return window is not None and not getattr(window, "is_cuda", False)

    def _look_at_late(self) -> bool:
        """A late seat (a V100) answers when its next round starts, and its answer was read with the next record alone: does none follow (the exchange is off), a card that refused was never found out. Asked in every check
        of a round while an answer is out, with the bounded read: one that did not land is asked for again in the next round."""
        late = self.__dict__.get("_late")
        if not late:
            return True
        rd = getattr(self.ex, "_try_read_u32", None)
        if rd is None:
            return True
        here, back = [], True
        for seat, (n, _fp) in list(late.items()):
            v = rd(self.layout.ack_flag(seat), ACK_POLL_BUDGET_S)
            back = back and v is not None
            if v is not None and seq_not_older(v, (self.counter_base + int(n)) % SEQ_MODULUS):
                here.append(seat)
        if here:
            self._check_late(here)
        return back

    def _check_late(self, here: Optional[Sequence[int]] = None) -> None:
        """formhp-v100-1106: the fingerprint of every late seat whose ack of its record is in now (FormhpTierMapDivergence by name).

        formhp-round-stamp-1111 (review A3, Auflage 5): a seat's ``_late`` entry stays until its verdict is BOOKED and RAISED --
        the removal lives in a ``finally``, so a refusal raised from ``send`` -> ``acked()`` -> ``_check_late`` has completed its
        booking (counter + CRITICAL + shadow happen inside ``_stamp_nack_refused`` before its raise) when the entry goes, and the
        error reaches the caller instead of falling away silently. ``here`` = the seats whose word has been read already (:meth:`_look_at_late`): they alone, and it is not read again."""
        peers_sorted = sorted(self.ex.geometry.peers)
        for seat, (n, fp) in list(self._late.items()):
            want = (self.counter_base + n) % SEQ_MODULUS
            if seat not in here if here is not None else not seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), want):
                continue
            try:
                got = self._ack_fp_bytes(self.layout.ack_fp(seat))
                kind_job = getattr(self, "_late_kind", {}).pop(seat, None)
                peer = peers_sorted[seat]
                since = (getattr(self, "_late_from", None) or {}).pop(seat, None)
                if since is not None:
                    got = self._round_said(seat, int(peer), n, since, got, fp)
                if got != fp and got == NACK_FP and kind_job is not None and int(kind_job[0]) == int(KIND_COMMIT):
                    # formhp-round-stamp-1111 (review A3 follow-up): late NACK of a stamped COMMIT -- the same named refusal
                    # (the helper books BEFORE raising, so the finally that follows its raise removes a booked entry only).
                    # It RETURNS False when this is not the no-round-count shape (an unstamped COMMIT, or a V100 room NACK: it noted the
                    # NACK and left its hint) -- then the chain below runs as before this feature (review A3 re-check: a plain
                    # if/elif swallowed the old divergence here). SEPARATE ifs, not an elif chain.
                    self._stamp_nack_refused(peer, n)
                if got != fp and got == NACK_FP and kind_job is not None and kind_job[0] in KINDS_NEUTRAL:
                    self._note_nack(n, kind_job[0], kind_job[1], seat)  # formhp-v100-room-1106: a refusal, not a divergence
                elif got != fp:
                    hint = str(self.__dict__.pop("_stamped_nack_hint", "") or "")
                    raise FormhpTierMapDivergence(torn_here(
                        f"after table record {n} peer {peer} (seat {seat}, late ack: no prefill rows) holds map fingerprint {got.hex()}, "
                        f"the host held {fp.hex()}: the ranks classify lookups differently -- refusing to continue the epoch."
                        + (" " + hint if hint else "")))
            finally:
                self._late.pop(seat, None)  # booked (or the divergence named): the seat is checked by the plain acks now

    def acked_nowait(self) -> bool:
        """formhp-acknowait-1102: :meth:`acked` for a POLL that only skips on False (the cascade's idle ``_advance``: ``publish_busy``) --
        each ack word is read with the bounded read (``_try_read_u32``, ACK_POLL_BUDGET_S, as lane D's ``ack_due_nowait``); a copy that did
        not land answers False (skip this boundary, ask again at the next), counted in ``ACKED_STATS["busy"]``. R1 230ai py-spy
        stall_211127.txt: the blocking read held the scheduler thread 6 s in that poll. Never for a gate that commits state (``send``).
        Named: the copy stays in flight on this thread's read stream; the next blocking read of the thread lands it first.
        ``FLLIPER_FORMHP_ACKED_NOWAIT`` (default ON; 0 = the blocking :meth:`acked`)."""
        if self.n_sent == 0:
            return True
        rd = getattr(self.ex, "_try_read_u32", None) if acked_nowait_on() else None
        if rd is None:
            return self.acked()
        if self.__dict__.get("_acked_ok_n") == self.n_sent:
            return True
        t0 = time.perf_counter()
        for seat in self.seats_here():
            v = rd(self.layout.ack_flag(seat), ACK_POLL_BUDGET_S)
            self._ack_read_out = v is None
            if v is None:
                ACKED_STATS["busy"] += 1
                self._note_ack_read(t0)
                return False
            if not seq_not_older(v, self.want):
                self._note_ack_read(t0)
                self._ring_again()
                return False
        self._note_ack_read(t0)
        self._again = None
        self._acked_ok_n = int(self.n_sent)   # review-relocev-s0s3-1109 B3: ``acked()`` of this record answers True without a second read
        self._ring_acked()   # formhp-vramhaus-1108 S2-B: the first read that finds it acked rings a held prefill
        if self.__dict__.get("expected_fp") is not None and self._reads_beside():
            # every card has said which table it holds: compared now and not at the next record or check, which in a RUN may be many rounds away -- a card that refused (a V100) computed them with the old
            # table. The same words, read once: whoever comes later finds nothing to compare. (Only by the read beside the compute stream: this is a poll.)
            self.verify(block=False)
        return True

    def posted_refusal(self, kind: int = KIND_COMMIT, *, own: bool = False) -> Optional[str]:
        """formhp-tiermap-1109 F2: why a record of ``kind`` must not go out while a record's host edit is POSTED and its confirm has not run (None = go).
        Only a COMMIT is held: it writes map cells (device + host), and one that went out behind the post could write the same cell in the opposite
        order to the one announced; PREPARE / LAND / ROWS / STAGE change no map and go (their digest includes the post, F1). Once the post's books ran
        (``confirmed``: the host tables hold the cells; a flushed confirm = stream order, the event may still be out) nothing is held: the existing
        flush design orders the next edit behind it. ``own``: ``send`` of the record that opens the post (its number is ``n_sent + 1``) is not held by it.
        A post unconfirmed for POSTED_STALE_S stops holding (named once, counted ``stale``). Reads only."""
        if int(kind) != KIND_COMMIT:
            return None
        tm = self.__dict__.get("tier_map")
        if tm is None:
            return None
        rec = posted_record(tm)
        if rec is None or rec.confirmed:
            return None
        if own and rec.seq == self.n_sent + 1:
            return None
        age = time.monotonic() - rec.t0
        if age > POSTED_STALE_S:
            if not rec.stale_said:
                rec.stale_said = True
                POSTED_STATS["stale"] += 1
                fe = _posted_fe()
                if fe is not None:
                    fe.count(POSTED_FE, "stale")
                import logging

                logging.getLogger(__name__).error("%s POSTED STALE record=%d: its host edit was posted %.1f s ago and never confirmed -- COMMITs are no longer held for it "
                                                  "(defect of the hand-back; FLLIPER_FORMHP_TIERMAP_POSTED_OVERLAY)", POSTED_MARK, rec.seq, age)
            return None
        return f"table record {rec.seq}'s host edit is posted, not on the host card yet"

    def _note_commit_refused(self, why: str) -> None:
        POSTED_STATS["commit_refused"] += 1
        fe = _posted_fe()
        if fe is not None:
            fe.count(POSTED_FE, "commit_refused")
        n = POSTED_STATS["commit_refused"]
        if n <= 3 or n % 32 == 0:
            import logging

            logging.getLogger(__name__).warning("%s POSTED a COMMIT is held: %s (n=%d; a COMMIT behind the post could write a cell in the opposite order; "
                                                "the caller skips this boundary)", POSTED_MARK, why, n)

    def _note_neutral_while_open(self, kind: int) -> None:
        """A PREPARE / LAND / ROWS / STAGE goes out while a record's host edit is posted: its digest includes the post (F1). Counted, named (first 3, then every 32)."""
        tm = self.__dict__.get("tier_map")
        rec = posted_record(tm) if tm is not None else None
        if rec is None or rec.seq == self.n_sent:
            return
        POSTED_STATS["neutral_while_open"] += 1
        fe = _posted_fe()
        if fe is not None:
            fe.count(POSTED_FE, "neutral_while_open")
        n = POSTED_STATS["neutral_while_open"]
        if n <= 3 or n % 32 == 0:
            import logging

            logging.getLogger(__name__).info("%s POSTED record=%d kind=%s while record %d's host edit is posted (open %.1f ms, confirmed=%s): its fingerprint is the "
                                             "map the peers hold (live map + the posted cells; n=%d; FLLIPER_FORMHP_TIERMAP_POSTED_OVERLAY)", POSTED_MARK, self.n_sent,
                                             {1: "PREPARE", 2: "LAND", 3: "ROWS", 4: "STAGE", 5: "SEATS"}.get(int(kind), str(kind)), rec.seq,
                                             (time.monotonic() - rec.t0) * 1e3, rec.confirmed, n)

    def preflight(self, n_cells: int = 0, kind: int = KIND_COMMIT) -> Optional[str]:
        """formhp-flipguard-1102: why :meth:`send` would refuse a record RIGHT NOW (None = it would go out): the lane gate, the record
        still outstanding (the blocking :meth:`acked`), the capacity -- exactly the checks ``send`` raises on BEFORE anything is put.
        A caller that edits its own map before ``send`` asks this BEFORE the edit: the host map must never change for a record that does
        not go out (230am: ``_commit_flip`` flipped the host map, ``send`` refused, the COMMIT never reached the peers ->
        FormhpTierMapDivergence at the next record)."""
        gate = getattr(self, "gate", None)
        if gate is not None:
            why = gate()
            if why:
                return f"{PREFLIGHT_GATE}: {why}"
        if self.held:
            return self.held
        # formhp-tiermap-1109 F2: BEFORE ``acked()`` (its ``_acked_ok_n`` shortcut answers True without a read, so a held COMMIT must not depend on it)
        why = self.posted_refusal(kind)
        if why:
            self._note_commit_refused(why)
            return why
        if not self.acked():
            return f"table record {self.n_sent} is not acked by every peer yet"
        if int(n_cells) > int(self.layout.max_cells):
            return f"{int(n_cells)} cells {PREFLIGHT_CAPACITY} {self.layout.max_cells}"
        return None

    def preflight_neutral(self, n_cells: int = 0) -> Optional[str]:
        """:meth:`preflight` for a record that changes no map (ROWS; PREPARE / LAND / STAGE): the posted-COMMIT hold (F2) does not apply."""
        return self.preflight(n_cells, kind=KIND_ROWS)

    def forbid_stamp(self, why: str) -> None:
        """formhp-round-stamp-1111 ((b)Verklemmung): this control's records must NEVER carry a round stamp. Two shapes need it -- the
        Lockstep driver (``verify`` blocks in layer 0 of the NEXT round for this record's ack; a stamped ack would only come at round R,
        so the wait would hold the rounds that produce it: 10 s standstill, then the raise) and the hand-back's map-up commit (its gate
        waits before the decode for exactly this ack). A stamped ``send`` on a forbidden control raises by name; unstamped sends and every
        other path stay byte-identical. Set once at wiring time (formhp_construct / formhp_kv_elastic)."""
        self.stamp_forbidden = str(why)

    def note_peer_capability(self, ok: bool) -> None:
        """formhp-round-stamp-1111 (review A3): ALL peers behind this control can stamp (= they carry a round count and read the
        stamp). Every production peer of this boot does (the 3080's ``PeerControl.round_fn`` rides the cursor -- bound by
        ``formhp_worker_forward.bind_round_fn``, the V100 seat's loop counter follows the host through ``_skipped_rounds``), so the
        default is True without a round trip. A shape that connects a peer WITHOUT a round count calls this with False: stamped
        sends then raise by name and the planner falls back to the unstamped publish -- never the mixed reading a missing counter
        would cause (that peer applies at once while a stamped peer holds)."""
        self.peers_stamp_ok = bool(ok)

    def _stamp_nack_refused(self, peer: Any, seq: int) -> bool:
        """formhp-round-stamp-1111 (review A3 follow-up + Auflagen 1-4): a peer WITHOUT a round count answers a stamped COMMIT
        with the NACK word (``PeerControl._apply_one``); its detail words say which refusal this is. Only the no-round-count
        shape ``(stamp & 0xFFFF, 0, 0, 0)`` becomes the fatal ``FormhpStampRefused`` -- raised ONCE (the in-flight state is
        released BEFORE the raise, so later rounds do not repeat it; counted in ``stamp_renack`` once; FORMHP-ROUND-STAMP renack
        at CRITICAL once; the SHADOW's evidence written by ``on_divergence`` before the raise). A V100 ROOM refusal on the same
        record (detail = layer/expert/cap/held) keeps the PREVIOUS handling: it is noted (``_note_nack``), the caller's old
        branch names it with the hint "NACK of a stamped COMMIT, detail=..." Returns False when the NACK is not the no-round-
        count shape (also: no stamped slot for this record -- then nothing to name)."""
        slot = self.__dict__.get("_stamp_slot")
        if slot is None or int(slot["seq"]) != int(seq) or int(slot["stamp"]) == 0:
            return False
        peers_sorted = sorted(self.ex.geometry.peers)
        try:
            seat = peers_sorted.index(peer)
        except ValueError:
            seat = 0
        off = self.layout.ack_fp(seat)
        raw = self.__dict__.get("_ack_w2", {}).get(off)
        if raw is None:
            try:
                raw = _host_np(self.ex.window[off + 8:off + 16]).tobytes()
            except Exception:  # noqa: BLE001 -- no detail readable: fall through with -1 words, like _note_nack
                raw = b""
        try:
            detail = tuple(int(x) for x in np.frombuffer(bytes(raw)[:8], "<u2"))
        except Exception:  # noqa: BLE001
            detail = ()
        detail = (tuple(detail) + (-1, -1, -1, -1))[:4]
        if detail != (int(slot["stamp"]) & 0xFFFF, 0, 0, 0):
            # Auflage 3: the V100 refused for ROOM reasons -- today's handling stays, only the stamped hint is added
            self._note_nack(int(seq), int(KIND_COMMIT), int(getattr(self, "last_job", 0)), seat)
            self.__dict__["_stamped_nack_hint"] = (
                "NACK of a stamped COMMIT, detail=%d/%d/%d/%d" % detail)
            return False
        got = self._ack_fp_bytes(off)
        want_v = (self.counter_base + int(seq)) % SEQ_MODULUS   # Auflage 6: seq is in n_sent units -- the ack words hold counter_base + n_sent
        if not slot.get("done", False):
            # Auflage 1: count + CRITICAL ONCE for this slot (later calls for the same refusal stay quiet)
            slot["done"] = True
            self.stamp_renack = int(getattr(self, "stamp_renack", 0)) + 1
            import logging

            logging.getLogger(__name__).critical(
                "%s renack peer=%s seq=%d refused: no round count (stamp %d) -- the ranks diverge, fatal by name",
                ROUND_STAMP_MARK, peer, int(seq), int(slot["stamp"]))
        applied = [int(p) for i, p in self.here()
                   if int(p) != int(peer) and seq_not_older(self.ex._read_u32(self.layout.ack_flag(i)), want_v)]
        held = [int(p) for i, p in self.here() if int(p) == int(peer)
                or not seq_not_older(self.ex._read_u32(self.layout.ack_flag(i)), want_v)]
        sh = getattr(self, "shadow", None)
        if sh is not None:  # Auflage 4: FORMHP-CONTROL SHADOW writes its evidence BEFORE the raise
            sh.on_divergence(int(seq), peer, got, self.expected_fp)
        msg = (f"stamped COMMIT {int(seq)} refused by peer {peer} (capability gate missed it); the ranks now diverge: "
               f"peer(s) {','.join(str(p) for p in applied)} applied the stamped record, "
               f"peer(s) {','.join(str(p) for p in held)} did not (no round count)")
        self.expected_fp = None  # BEFORE the raise (the FormhpCommitTorn way): the refusal is named once, not every round
        raise FormhpStampRefused(torn_here(msg))

    def _round_from(self) -> int:
        """v100-1225 (FORMHP-TABLE-ROUND): the round from which a table change holds that goes out now: the one the host launches next (``round_fn``). 0 = it names none (at once, as before): nobody asked for it, no round
        source, a control or a card that must not read one, a card that cannot say its round."""
        fn = self.round_fn
        if (fn is None or not table_round_on() or not round_stamp_on() or getattr(self, "stamp_forbidden", None) or self.__dict__.get("peers_stamp_ok", True) is False
                or getattr(self, "gate", None) is not None or getattr(self, "round_trial_off", "") or self.roundless_seats()):
            return 0
        try:
            return max(0, int(fn()))
        except Exception:  # noqa: BLE001 -- no round to name: the record goes out as before
            return 0

    def send(self, cells: np.ndarray, fp_after: bytes, *, kind: int = KIND_COMMIT, job: int = 0, stamp: int = 0, round_ack: bool = False, trial: bool = False) -> int:
        """Put one record to every peer and raise its flag. Returns table_seq. ``kind`` / ``job``: see
        :data:`KIND_PREPARE` (default: the classic table edit). ``stamp`` (formhp-round-stamp-1111): the round R the record
        becomes due at ("cursor units", see :func:`stamp_due`); 0 = apply immediately. Only KIND_COMMIT may carry a stamp.
        ``round_ack`` (nemochonk-1222, stamped records only): every peer acks with the round before which it switched, and any round but ``stamp`` is a
        divergence by name (:meth:`verify`) -- before a result of round ``stamp`` or later is taken over (:meth:`require_round`).

        v100-1225 (FORMHP-TABLE-ROUND): EVERY table change names the round from which it holds -- the sender's, else the one the host launches next -- and every card's ack names the round before which it took the change
        over. The two are compared (:meth:`_round_said`), counted (``table_rounds``) and, where they differ, named: rounds were summed with two tables. A V100's window lies in the host's memory, a record gets there before a
        round that is launched already; with its round on it the card holds it until then. One that must not name a round says so by ``stamp_forbidden`` (a return beside a decode RUN: its host edit follows at a head only the
        engine knows, and no card has a part in it)."""
        t_send0 = time.perf_counter()   # formhp-relocev-1109 S2: send_ms (the blocking ``acked()`` read below is a named residual risk of the safe point)
        gate = getattr(self, "gate", None)
        if gate is not None:
            why = gate()
            if why:
                raise FormhpPublishMidRound(
                    f"table record {self.n_sent + 1} refused: {why} (formhp_lane R-L2: a peer would classify one round with two "
                    "maps); the caller retries at the next boundary of every lane")
        # formhp-tiermap-1109 F2: a COMMIT behind a posted record is refused BEFORE anything is put (and before the ack shortcut)
        why = self.posted_refusal(kind, own=True)
        if why:
            self._note_commit_refused(why)
            raise FormhpPublishBusy(f"{why}; the COMMIT goes out after the post's confirm")
        if not self.acked():
            raise FormhpPublishBusy(
                f"table record {self.n_sent} is not acked by every peer yet; one record may be outstanding"
            )
        n = int(cells.shape[0])
        if self.expected_fp is not None:
            # formhp-acknoblock-1027: the record before was acked (above) but its fingerprints not compared yet (the
            # non-blocking check after layer 0 found the acks still out) -- compared now, before the next record replaces it
            self.verify(block=False)
        if n > self.layout.max_cells:
            raise FormhpControlError(
                f"{n} cells exceed the control capacity {self.layout.max_cells}; lower max_bytes_per_step "
                "or raise max_cells (geometry_with_control)"
            )
        named = 0                                                # v100-1225: the round this table change holds from
        if int(kind) == KIND_COMMIT and int(job) != PF2B_COMMIT_JOB:
            named = int(stamp) or self._round_from()
        own_round = bool(named and not int(stamp)) or int(kind) == KIND_SEATS               # .. named here, not by the sender: the cards are woken as for a record without one
        stamp = int(stamp) or named
        if int(stamp):
            # refuse BEFORE any bookkeeping (flipguard rule: nothing counted on a refused record)
            forb = getattr(self, "stamp_forbidden", None)
            if forb:
                raise FormhpControlError(f"a round stamp is forbidden on this control ({forb})")
            if self.__dict__.get("peers_stamp_ok", True) is False:
                raise FormhpControlError(
                    "stamp without peer capability: a peer of this boot has no round count -- publish unstamped "
                    "(formhp-round-stamp-1111 A3)")
            if int(kind) not in (KIND_COMMIT, KIND_SEATS):
                raise FormhpControlError(
                    f"a round stamp needs kind=COMMIT (got kind {int(kind)}): only a map flip aligns to a round"
                )
        round_ack = bool(round_ack and int(stamp) and round_stamp_on())
        if round_ack and self.roundless_seats():
            raise FormhpControlError(f"a round-ack record needs the ack of every seat before the round's result: seats {sorted(self.roundless_seats())} ack late")
        ask = bool(named and not round_ack and table_round_on() and round_stamp_on() and not self.roundless_seats())      # v100-1225: compared and counted, never waited for
        # z1b22-1115: header word 3 is an int32 -- a wider id is a named error, not a torch overflow with no cause in it. (217) 25.11.: the WHOLE int32 range fits -- the first form
        # (``0 <= job``) refused the live-corrupt rescue's record (formhp_nan_response._rescue: ``NanJob.id = -1``, "no cascade job", since 03.11.): a4ec2c1f3c and Z1D20
        # "FLIPGUARD live_corrupt_rescue job=-1: send raised FormhpControlError: record job id -1 does not fit" -> "NAN-RESPONSE HALT ... nothing confirmed and rescued", the server stopped
        # itself instead of re-homing ONE expert. A peer reads the word as uint32 and compares it with its constants / its staged jobs: -1 is none of them, its CPU cells flip the map only.
        if not (-(1 << 31) <= int(job) < (1 << 31)):
            raise FormhpControlError(f"record job id {int(job)} does not fit the int32 header word 3 (kind {int(kind)})")
        self.n_sent += 1
        try:
            return self._put_out(cells, fp_after, n, kind=int(kind), job=int(job), stamp=int(stamp), named=named, own_round=own_round, round_ack=round_ack, ask=ask, trial=trial, t_send0=t_send0)
        except BaseException as exc:
            if int(kind) == KIND_COMMIT:
                # Counted, and broken off: one card may have it and another not, and the sender's own table is changed already. Marked here for every sender, whoever catches the error on its way.
                torn_here(f"table record {self.n_sent} (job {int(job)}) broke off while it was sent: {type(exc).__name__}: {exc}")
            raise

    def _put_out(self, cells: np.ndarray, fp_after: bytes, n: int, *, kind: int, job: int, stamp: int, named: int, own_round: bool, round_ack: bool, ask: bool, trial: bool, t_send0: float) -> int:
        """The counted record goes to every card (:meth:`send`)."""
        want = self.want
        if int(kind) == KIND_COMMIT:
            self._note_late_cells(cells)      # before the first put: a load of one of these experts waits for the late seats from here on
        header = torch.zeros(8, dtype=torch.int32)
        header[0] = torch.tensor([want], dtype=torch.uint32).view(torch.int32)[0]
        header[1] = n
        header[2] = int(kind) | (KIND_F_ROUND_ACK if (round_ack or ask) else 0)
        header[3] = int(job)
        header[4:6] = torch.from_numpy(np.frombuffer(fp_after, np.int32).copy())
        if int(stamp):
            if round_stamp_on():
                header[6:8] = torch.from_numpy(np.frombuffer(write_stamp(int(stamp)), np.int32).copy())
                # formhp-round-stamp-1111 (review A3 follow-up): ONE slot -- a peer without round count NACKs this record
                # (PeerControl._apply_one); verify/_check_late NAME that refusal from here (no republish: the other peers
                # still hold this record).
                # Auflage 6: the slot keeps n_sent (NOT counter_base + n_sent) -- verify/_check_late pass n_sent, so the helper
                # compares one unit; the ack words' want is derived from it (want_v) where flags are read.
                self.__dict__["_stamp_slot"] = {"seq": int(self.n_sent), "stamp": int(stamp), "round_ack": round_ack}
            elif not self.__dict__.get("_stamp_off_said", False):
                # the switch is off: the stamp is refused, the record applies immediately (today's way) -- named once
                self._stamp_off_said = True
                import logging

                logging.getLogger(__name__).info(
                    "%s off: stamp %d ignored on record %d (FLLIPER_FORMHP_ROUND_STAMP=0: immediate apply)",
                    ROUND_STAMP_MARK, int(stamp), self.n_sent)
        payload = torch.cat([
            header.view(torch.uint8),
            torch.from_numpy(np.ascontiguousarray(cells, dtype=np.int32)).view(torch.uint8).reshape(-1),
        ])
        if int(kind) != KIND_COMMIT and self.__dict__.get("tier_map") is not None:
            self._note_neutral_while_open(kind)   # formhp-tiermap-1109 F5
        sh = getattr(self, "shadow", None)
        if sh is not None:  # formhp-r4div-1102: the record joins the announced map; an unannounced live edit is named here
            sh.on_send(self.n_sent, int(kind), int(job), cells, fp_after)
        # header (32 B) sits at base+64, cells at base+96: one contiguous put
        for _seat, peer in self.here():
            lay = self._inbox_of(peer)
            self.ex._put_payload(peer, payload, lay.inbox_header)
            self.ex._write_flag(peer, lay.inbox_flag, want)
        _ring_ctrl(want)   # formhp-idleloop-1112: the record is in every inbox (or on its way there: it says its number) -- a peer BLOCKED in its idle wait wakes, applies it at its boundary, blocks again (one datagram byte per peer)
        if int(kind) != KIND_PREPARE and (own_round or not int(stamp)):  # a PREPARE is not an exit of the armed spin (formhp_peer_ctrl_due); every other kind is
            # formhp-nohalt-1120: a STAMPED record goes out beside rounds in flight -- the wake writes into the peers' request flags, which is only
            # sound at a boundary of every lane ("nothing in flight"); a stamped record needs no wake, it is applied at the boundary of round R
            self._wake_idle_peers()
        if int(kind) != KIND_PREPARE:
            _round_tally.look_at(int(stamp) or getattr(self, "round_fn", None) or 0)   # v100-1225 (FORMHP-ROUND-TALLY): the first round on the new table is looked at
        self.expected_fp = bytes(fp_after)
        self._round_ack = int(stamp) if round_ack else 0
        self._round_trial = bool(trial and round_ack)
        self._holds_from = named if ask else None
        self.last_kind = int(kind)
        self.last_job = int(job)
        self.t_sent = time.monotonic()
        self._ack_first_chk = None  # formhp-ackfrist-1107: the first check of THIS record (idle-pause bookkeeping of the table-ack line)
        self._ack_lat_ms = []
        after = getattr(self, "after_send", None)
        if after is not None:
            after()
        if self.held and self.sent_through is not None:
            self.sent_through(int(self.n_sent))
        sm = self.__dict__.get("send_ms")
        if sm is None:
            from collections import deque as _dq

            sm = self.send_ms = _dq(maxlen=512)
        sm.append((time.perf_counter() - t_send0) * 1e3)
        return self.n_sent

    def _inbox_of(self, peer: int) -> ControlLayout:
        """The layout of ``peer``'s window (``FormhpExchangeGeometry.short_windows``)."""
        return self.layout if int(peer) not in getattr(self.ex.geometry, "short_windows", ()) else ControlLayout.of(self.ex.geometry, self.layout.max_cells, int(peer))

    def restamp_now(self, next_round: Optional[int] = None) -> bool:
        """formhp-nohalt-1120: the outstanding STAMPED COMMIT becomes due at once -- its stamp is rewritten to 0 in every peer's inbox (the 8 bytes at
        header + 24; both peers read the stamp from the window at every look: ``PeerControl._pending_view``, the V100 seat's ``_ctl_record_due``).
        For the boundary case only: the RUN paused or ended BEFORE the stamped head, the host's coupled post goes out from Python now
        (``RunDriver.post_flush``), so the peers must flip before THEIR next round too -- the classic boundary publication. No round is in flight
        (a boundary), so no peer is between "stamp read" and "round R started". True = rewritten; False = nothing stamped is outstanding.
        ``next_round`` (v100-1225): the round that comes next, from which the host's own table holds now; None = the host's count."""
        slot = self.__dict__.get("_stamp_slot")
        if not slot or int(slot.get("seq", -1)) != int(self.n_sent) or not int(slot.get("stamp", 0)) or slot.get("round_ack") or int(self.__dict__.get("last_kind", KIND_COMMIT)) == KIND_SEATS:
            return False   # (nemochonk-1222: a round-ack record's round is launched by the very tick that sent it -- nobody moves it)
        z = torch.zeros(8, dtype=torch.uint8)
        for _seat, peer in self.here():
            self.ex._put_payload(peer, z, self._inbox_of(peer).inbox_header + 24)
        slot["restamped_from"], slot["stamp"] = int(slot["stamp"]), 0
        if self._holds_from is not None:
            fn = self.round_fn
            self._holds_from = int(next_round) if next_round is not None else (int(fn()) if fn is not None else None)
        _ring_ctrl(self.want)   # a peer blocked in its idle wait looks again
        self.restamps = int(self.__dict__.get("restamps", 0)) + 1
        _round_tally.look_at(getattr(self, "round_fn", None) or 0)
        return True

    #: formhp-spinwait-1110 (E2'): the host's current round (set by formhp_construct: ``lambda: rt.round_no``); None = no wake (named once)
    round_fn: Optional[Callable[[], int]] = None
    peer_wakes = 0
    _wake_named = False

    def _wake_idle_peers(self, ahead: int = 0) -> None:
        """A control record reached the peers: an armed peer's idle layer-0 wait is a stream memop on the parity bit of the request flag and does not look at
        the control inbox -- the SENDER lets it go, once per record (an event, not a tick): it writes into each peer's request flag, slot 0, an OLDER value
        with the parity of the next layer-0 window (``use(round, 0) - (M << 17)``: a multiple of 2M below keeps bit j, M << 17 older than any round the
        peer can be at, so no wait loop takes it for the request). The armed kernel behind the memop then runs its loop, sees the record (ctl_ev) and
        leaves softly. Nothing in flight: ``send`` passed the lane gate above (a boundary of every lane), so no request flag of this peer is live.
        Harmless to a peer without the memop (the flag is older than every use) and to an eager peer. ``ahead`` = 1: the parity of the window after that one
        (nemochonk-422b-1223, a repeated wake: a card parked on the other parity never saw the first)."""
        from flliper.srt.layers.moe.formhp_peer_memop import peerwait_memop_switch

        if not peerwait_memop_switch():
            return   # FLLIPER_FORMHP_PEERWAIT_MEMOP=0: the old behaviour entirely -- no foreign write into a peer's request flag (7xc5c4: an overwrite class)
        fn = self.round_fn
        g = self.ex.geometry
        if fn is None:
            if not self._wake_named:
                self._wake_named = True
                import logging

                logging.getLogger(__name__).info("FORMHP-PEERWAIT WAKE off: no round source on this control (an armed memop wait would see a control "
                                                 "record only with its next request or a mirror release)")
            return
        try:
            use0 = self.ex._use(int(fn()) + int(ahead), 0, 0)
        except Exception:  # noqa: BLE001 -- no wake for this record; the request / mirror releases still apply
            return
        v = (use0 - (int(g.max_uses_per_window) << 17)) % SEQ_MODULUS
        for _seat, peer in in_group(g.peers, getattr(self, "away", ())):
            if flag_in_host_memory(self.ex, peer):
                # nemochonk-422b-1222 (boot13, tausch3: "deadline_done raised by participant 4 / 5", both in layer 1): such a peer never parks
                # on a memop (peerwait: "loc=host" = MEMOP off), so the wake is of no use to it -- and its flag write goes through host memory behind the
                # route's stream: it can land after the next round's layer-1 request and take that request away. The peer reads the control inbox itself.
                self.peer_wakes_skipped = int(getattr(self, "peer_wakes_skipped", 0)) + 1
                continue
            self.ex._write_flag(peer, g.peer_req_arrive_flag(0), v)
        self.peer_wakes += 1

    peer_wakes_skipped = 0

    def stage_build_in_progress(self) -> bool:
        """formhp-pf2b-end2-1109 P9: is the record in flight a PF2b LEND or ARM (op 0 / 1 of the job word ``op | episode << 2``) -- the two a peer
        answers after a build (its answer is deferred)?"""
        return (int(getattr(self, "last_job", 0)) & 3) in STAGE_BUILD_OPS

    def send_ms_p99(self) -> float:
        """formhp-relocev-1109 S2: the p99 of the last records' ``send`` wall (ms) -- the residual risk of a safe-point send behind device work (230ai: 6 s)."""
        v = sorted(self.__dict__.get("send_ms") or ())
        return float(v[min(len(v) - 1, int(0.99 * len(v)))]) if v else 0.0

    def _note_late_ack(self, age: float, deadline_s: float) -> None:
        """formhp-p1cascade-1107: the diagnostic line printed ONCE per record, directly before the (single) ack deadline raises: the record number,
        kind, job, the seats whose ack is missing (and their ranks), the rounds-clock age, and why the host's own gate would refuse a record now
        (which lane has a round open). The evidence the 07.11. deaths lacked: which peer, which stage. Counted in ``ACKED_STATS``; never raises.
        It changes nothing about the deadline (formhp-hotack-1107's rounds clock is the one and only)."""
        ACKED_STATS["late"] += 1
        last = getattr(self, "_late_said", None)
        now = time.monotonic()
        if last is not None and last[0] == self.n_sent and now - last[1] < max(1.0, float(deadline_s)):
            return
        if last is None or last[0] != self.n_sent:
            ACKED_STATS["late_records"] += 1
        self._late_said = (self.n_sent, now)
        try:
            lacking = []
            lazy = getattr(self, "lazy_seats", ())
            for seat, peer in self.here():
                if seat in lazy:
                    continue
                if not seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), self.want):
                    lacking.append((seat, int(peer)))
        except Exception:  # noqa: BLE001 -- a probe
            lacking = [("?", "?")]
        why = "-"
        try:
            g = getattr(self, "gate", None)
            if g is not None:
                try:
                    why = g("ack_late_probe") or "-"   # formhp_lane.publish_block(count=..): its own counter, not publish_refused
                except TypeError:
                    why = g() or "-"
        except Exception:  # noqa: BLE001 -- a probe
            why = "?"
        import logging

        logging.getLogger(__name__).error(
            "%s record=%d kind=%s job=%s unacked %.1f s of rounds (deadline %.0f s) by seats/ranks %s; host gate now: %s -- raising next "
            "(a peer acks at a round start; late_records=%d)", ACK_LATE_MARK, self.n_sent,
            {KIND_COMMIT: "COMMIT", KIND_PREPARE: "PREPARE", KIND_LAND: "LAND", KIND_ROWS: "ROWS", KIND_STAGE: "STAGE", KIND_SEATS: "SEATS"}.get(self.last_kind, self.last_kind),
            getattr(self, "last_job", "-"), age, deadline_s, lacking, why, ACKED_STATS["late_records"])

    def _note_nack(self, n: int, kind: int, job: int, seat: int) -> None:
        """formhp-v100-room-1106: a NACK of record ``n`` by ``seat`` -- its detail (4 x u16 behind the NACK word) into ``nacks``."""
        try:
            raw = _host_np(self.ex.window[self.layout.ack_fp(seat) + 8:self.layout.ack_fp(seat) + 16]).tobytes()
            L, e, cap, held = (int(x) for x in np.frombuffer(raw, "<u2")[:4])
        except Exception:  # noqa: BLE001 -- no detail readable: the refusal still counts
            L = e = cap = held = -1
        if not hasattr(self, "nacks"):
            self.nacks = []
        self.nacks.append({"seq": int(n), "job": int(job), "kind": int(kind), "seat": int(seat),
                           "peer": int(sorted(self.ex.geometry.peers)[seat]), "layer": L, "expert": e, "capacity": cap, "held": held})

    def take_nacks(self, job: Optional[int] = None) -> List[Dict[str, int]]:
        """formhp-v100-room-1106: the refusals noted so far (of ``job`` only when given), removed from the list."""
        got = list(getattr(self, "nacks", ()) or ())
        if job is None:
            self.nacks = []
            return got
        mine = [x for x in got if int(x["job"]) == int(job)]
        self.nacks = [x for x in got if int(x["job"]) != int(job)]
        return mine

    def _ack_fp_bytes(self, off: int) -> bytes:
        """formhp-devdraft-ackfp-1028: the 8 fingerprint bytes at ``off``; the off-stream read once its self-test passed.
        formhp-ackfrist-1107: the read covers the 16-byte ack slot; the 8 bytes behind the fingerprint (the peer's ACK-TS stamp, or a NACK's
        detail) are kept for :meth:`_ack_ts_s` -- the same ONE window read per seat as before."""
        verdict = self.__dict__.get("_ackfp_nosync")
        if verdict is not False and ackfp_nosync_on():
            fast = _window_words_bytes(self.ex, off, 4)
            if fast is not None:
                if verdict:
                    self._stash_w2(off, fast)
                    return fast[:8]
                ref = _host_np(self.ex.window[off:off + 16]).tobytes()
                ok = fast[:8] == ref[:8]
                self._ackfp_nosync = bool(ok)
                import logging

                lg = logging.getLogger(__name__)
                (lg.info if ok else lg.error)(
                    "%s self-test %s: off-stream read %s vs .cpu() %s (%s=0 = off)", ACKFP_TAG,
                    "PASSED -> the ack fingerprint is read without a compute-stream sync" if ok else "FAILED -> .cpu() read",
                    fast[:8].hex(), ref[:8].hex(), ACKFP_ENV)
                self._stash_w2(off, ref)
                return ref[:8]
        raw = _host_np(self.ex.window[off:off + 16]).tobytes()
        self._stash_w2(off, raw)
        return raw[:8]

    def _stash_w2(self, off: int, raw: bytes) -> None:
        w2 = self.__dict__.setdefault("_ack_w2", {})
        w2[off] = bytes(raw[8:16])

    def _ack_clock_s(self) -> float:
        """formhp-hotack-1107: the seconds of ROUNDS since the record in flight went out (the non-blocking check's deadline clock).

        Why: a peer applies a record and acks at its next round start; with no request there is no round and no ack can come. The
        old clock was wall time since ``send`` -- a record sent before an idle pause (230v5m record 501, idle until the
        next request) raised FormhpControlError at the first round after the pause, before any peer could ack: the host
        died three times on 07.11. Now a gap of more than ``ACK_IDLE_GAP_S`` since the later of the send
        and the previous check (= no round ran: this check is called once per round at layer 0) restarts the clock at this check.
        A dead peer is still caught: under running rounds the clock accumulates, and the exchange's own arrival deadline fires too."""
        now = time.monotonic()
        last = max(float(self.__dict__.get("_ack_last_check", 0.0)), float(self.t_sent))
        clock = float(self.__dict__.get("_ack_clock_t0", 0.0))
        if clock < self.t_sent:
            clock = self.t_sent
        if now - last > ACK_IDLE_GAP_S:
            clock = now
            n = int(self.__dict__.get("_ack_idle_rearms", 0)) + 1
            self._ack_idle_rearms = n
            if n in (1, 2, 4, 8) or n % 256 == 0:
                import logging

                logging.getLogger(__name__).info(
                    "FORMHP-CONTROL ACK-CLOCK idle rearm #%d: table record %d waited %.1f s without a round (idle); its ack deadline "
                    "counts rounds only, from now (formhp-hotack-1107; before: wall time since send killed the host after idle)",
                    n, self.n_sent, now - last)
        self._ack_clock_t0 = clock
        self._ack_last_check = now
        return now - clock

    def _ack_ts_s(self, seat: int) -> Optional[float]:
        """formhp-ackfrist-1107 ACK-TS: the peer's CLOCK_MONOTONIC seconds of its ack of the record in flight (the 8 bytes behind the
        fingerprint, read in the SAME window read as the fingerprint -- no extra read), None = not usable (an old peer writes none; the
        bytes must lie between the send and now)."""
        raw = self.__dict__.get("_ack_w2", {}).pop(self.layout.ack_fp(seat), None)  # read together with the fingerprint (_ack_fp_bytes)
        if raw is None or len(raw) != 8:
            return None
        ts = struct.unpack("<Q", raw)[0] / 1e9
        if ts < float(self.t_sent) or ts - float(self.t_sent) > ACK_TS_MAX_S:
            return None
        return ts

    def _ack_note_first_check(self) -> None:
        """formhp-ackfrist-1107: stamp the first check of the record in flight (one comparison per check while a record is outstanding)."""
        if self.__dict__.get("_ack_first_chk") is None:
            self._ack_first_chk = time.monotonic()

    def _ack_lat_line(self, ts_by_seat: Dict[int, Optional[float]]) -> None:
        """formhp-v100ack-1111: the ack latency PER SEAT from the peers' ACK-TS (ms after the send) as a LOG line -- the number whose absence hid the 4.5 s
        PREPARE of a resting V100 (Image 4, record 490): one line per PREPARE and per LAND (they are the slow ones: a copy job), a COMMIT only when a seat
        needed >= ACK_LAT_SLOW_MS or among the first ``ACK_LAT_FIRST`` (hundreds per minute otherwise). Independent of the feature-effect side. Never raises."""
        try:
            t0 = float(self.t_sent)
            usable = {int(r): t for r, t in ts_by_seat.items() if t is not None}
            if not usable:
                return
            kind = int(self.last_kind)
            lat = {r: (t - t0) * 1e3 for r, t in usable.items()}
            n = self.__dict__["_ack_lat_n"] = int(self.__dict__.get("_ack_lat_n", 0)) + 1
            if kind == KIND_COMMIT and max(lat.values()) < ACK_LAT_SLOW_MS and n > ACK_LAT_FIRST:
                return
            name = {KIND_COMMIT: "COMMIT", KIND_PREPARE: "PREPARE", KIND_LAND: "LAND"}.get(kind, str(kind))
            import logging

            logging.getLogger(__name__).info(
                "FORMHP-CONTROL ACK-LAT record %d %s: ack latency ms per seat %s (CLOCK_MONOTONIC ACK-TS of each peer minus the send; unusable=%d; formhp-v100ack-1111)",
                int(self.n_sent), name, ", ".join(f"seat{r}={lat[r]:.1f}" for r in sorted(lat)), len(ts_by_seat) - len(usable))
        except Exception:  # noqa: BLE001 -- an instrument never breaks the check
            pass

    def _ack_book(self, ts_by_seat: Dict[int, Optional[float]]) -> None:
        """formhp-ackfrist-1107: the record in flight is fully acked and its fingerprints matched -- book the table-ack line. Never raises."""
        self._ack_lat_line(ts_by_seat)
        try:
            fe = _ack_fe()
            if fe is None:
                return
            t0 = float(self.t_sent)
            first = self.__dict__.get("_ack_first_chk")
            gap = (first - t0) if first is not None else 0.0
            usable = [t for t in ts_by_seat.values() if t is not None]
            if usable:   # formhp-relocev-1109 S0: the moment the LAST seat acked record n (the relocation job's wait book: ack a/b)
                ra = self.__dict__.setdefault("_rev_ack", {})
                ra[int(self.n_sent)] = max(usable)
                if len(ra) > 16:
                    for k_ in sorted(ra)[:-8]:
                        ra.pop(k_, None)
            bad = len(ts_by_seat) - len(usable)
            if bad:
                fe.count(ACK_FE, "ts_unusable", bad)
            kind = int(self.last_kind)
            for t in usable:
                if kind == KIND_COMMIT:
                    fe.observe(ACK_FE, (t - t0) * 1e3)
                else:
                    fe.observe(ACK_FE, (t - t0) * 1e3, "land_ack_ms")
            if kind == KIND_COMMIT:
                fe.count(ACK_FE, "records")
                seen = self.__dict__.get("_seen_t")
                if seen is not None and seen[0] == int(self.n_sent) and len(usable) == len(ts_by_seat) and usable:
                    fe.observe(ACK_FE, (seen[1] - t0) * 1e3, "seen_ms")
                    fe.observe(ACK_FE, max(0.0, seen[1] - max(usable)) * 1e3, "host_lag_ms")
            if gap > ACK_IDLE_GAP_S:
                fe.count(ACK_FE, "across_idle")
                if usable and max(usable) - t0 < gap:
                    fe.count(ACK_FE, "acked_in_idle")
                else:
                    fe.count(ACK_FE, "late_after_idle")
            rearms = int(self.__dict__.get("_ack_idle_rearms", 0))
            booked = int(self.__dict__.get("_ack_rearms_booked", 0))
            if rearms > booked:
                fe.count(ACK_FE, "clock_rearms", rearms - booked)
                self._ack_rearms_booked = rearms
        except Exception:  # noqa: BLE001 -- an instrument never breaks the check
            pass

    def _ack_clock_s(self) -> float:
        """formhp-hotack-1107: the seconds of ROUNDS since the record in flight went out (the non-blocking check's deadline clock).

        Why: a peer applies a record and acks at its next round start; with no request there is no round and no ack can come. The
        old clock was wall time since ``send`` -- a record sent before an idle pause (230v5m record 501, idle until the
        next request) raised FormhpControlError at the first round after the pause, before any peer could ack: the host
        died three times on 07.11. Now a gap of more than ``ACK_IDLE_GAP_S`` since the later of the send
        and the previous check (= no round ran: this check is called once per round at layer 0) restarts the clock at this check.
        A dead peer is still caught: under running rounds the clock accumulates, and the exchange's own arrival deadline fires too."""
        now = time.monotonic()
        last = max(float(self.__dict__.get("_ack_last_check", 0.0)), float(self.t_sent))
        clock = float(self.__dict__.get("_ack_clock_t0", 0.0))
        if clock < self.t_sent:
            clock = self.t_sent
        if now - last > ACK_IDLE_GAP_S:
            clock = now
            n = int(self.__dict__.get("_ack_idle_rearms", 0)) + 1
            self._ack_idle_rearms = n
            if n in (1, 2, 4, 8) or n % 256 == 0:
                import logging

                logging.getLogger(__name__).info(
                    "FORMHP-CONTROL ACK-CLOCK idle rearm #%d: table record %d waited %.1f s without a round (idle); its ack deadline "
                    "counts rounds only, from now (formhp-hotack-1107; before: wall time since send killed the host after idle)",
                    n, self.n_sent, now - last)
        self._ack_clock_t0 = clock
        self._ack_last_check = now
        return now - clock

    #: nemochonk-1222: the round the outstanding ``round_ack`` record is due at (0 = none, or a record without one)
    _round_ack = 0
    #: v100-1225 (FORMHP-TABLE-ROUND): the round from which the record in flight holds on the 5090, where its acks are compared with it (None = they are not: nobody asked, a strict one, no table change)
    _holds_from: Optional[int] = None
    #: results that had to wait for a peer's ack at :meth:`require_round`, and their longest wait (ms)
    round_gate_waits = 0
    round_gate_ms_max = 0.0
    #: acks compared with map AND round: how many agreed, how many did not (one that does not ends the server by name: that round ran with another expert table)
    round_acks_ok = 0
    round_acks_wrong = 0

    #: nemochonk-422b-1224: the record in flight is one of the trial (:meth:`send` ``trial``), the trial's records every seat dated right, and why it ended ("" = it did not)
    _round_trial = False
    round_trials_ok = 0
    round_trial_off = ""

    def roundless_seats(self) -> frozenset:
        """The late seats that cannot say before which round they switched: every one that is no member of the rank world."""
        return frozenset(self.late_here()) - frozenset(getattr(self, "member_seats", ()) or ())

    def require_round(self, end: int) -> None:
        """nemochonk-1222 (condition 1): called before the result of the rounds below ``end`` is taken over. When the
        record in flight is due at one of them, every peer must have said by now that it switched before exactly that round -- its ack is on the link before its
        first partial of that round, so nothing is waited for that the result itself did not wait for. Another round, another map or no ack: raised by name, the
        result is not used."""
        r = int(self._round_ack)
        if not r or self.expected_fp is None or r >= int(end):
            return
        t0 = time.perf_counter()
        if not self._acked_prompt():
            self.round_gate_waits = int(self.round_gate_waits) + 1
        self.verify(block=True)
        self.round_gate_ms_max = max(float(self.round_gate_ms_max), (time.perf_counter() - t0) * 1e3)

    #: v100-1225 (FORMHP-TABLE-ROUND): acks of table changes by what they said: the host's round, an earlier one, a later one, none (a card that names no round)
    table_rounds: Optional[Dict[str, int]] = None

    def _round_said(self, seat: int, peer: int, n: int, want: int, got: bytes, fp: bytes) -> bytes:
        """v100-1225: the ack of table change ``n``, which holds on the 5090 from round ``want``: before which round did this card take it over? -> the ack as one without a round reads (the map alone), for the checks that
        follow. A difference is counted and named -- the rounds between were summed with two tables, and the maps agree again."""
        r = None if got == NACK_FP else (0 if got == fp else ack_round_of(got, fp))
        if r is None:
            return got                                           # a refusal, or another map: named where it always was
        t = self.table_rounds
        if t is None:
            t = self.table_rounds = {"same": 0, "early": 0, "late": 0, "unsaid": 0}
        what = "unsaid" if (got == fp and want) else ("same" if r == want else ("early" if r < want else "late"))
        t[what] += 1
        k = t["early"] + t["late"]
        if what in ("early", "late") and (k <= 8 or k & (k - 1) == 0):
            import logging

            logging.getLogger(__name__).error("%s WRONG record %d: seat %d (rank %d) changed its expert table before round %d, the 5090 before round %d -- round(s) %d..%d were summed with the %s table on this card "
                                              "(%d such answers, %d right since the boot; %s=0 = not compared)", TABLE_ROUND_MARK, int(n), int(seat), int(peer), r, want, min(r, want), max(r, want) - 1,
                                              "new" if what == "early" else "old", k, t["same"], TABLE_ROUND_ENV)
        return fp

    def _round_ack_text(self, got: bytes, fp: bytes) -> str:
        """What a ``round_ack`` record's wrong ack says: the round a peer switched before (the maps agree, the rounds do not), or another map."""
        r = ack_round_of(got, fp)
        if r is None:
            return " (the record asked for the round of the switch; the ack is over another map)"
        w = int(self._round_ack)
        return (f" The maps agree, the ROUND does not: this peer switched before round {r}, the host before round {w} -- "
                + (f"round(s) {w}..{r - 1} ran with the old table on the peer" if r > w else f"round(s) {r}..{w - 1} ran with the new table on the peer")
                + ": their result is not taken over (nemochonk-1222)")

    def verify(self, *, deadline_s: float = SERVING_DEADLINE_S, block: bool = True) -> bool:
        """Check the acks of the record in flight against the host's
        fingerprint. ``block=False`` returns False if not all acks are in (a COMMIT whose acks are still out
        ``deadline_s`` after it was sent raises as the blocking wait did)."""
        if self.n_sent == 0 or self.expected_fp is None:
            self._look_at_late()
            return True
        self._ack_note_first_check()  # formhp-ackfrist-1107
        # formhp-chain-1026 (plan E5): a PREPARE changes no map -- the peers copy their outgoing experts out on their own
        # swap thread and ack when done; the host's layer 0 never waits for that (formb41: peer_rtt_layer_us up to 117940
        # while it did). Its fingerprint is checked once the ack is in; the driver waits for it only to stage up.
        if not block or self.last_kind in KINDS_NEUTRAL:  # formhp-cpuswap-1026: a LAND changes no map either (S5b: nor a ROWS)
            if not self._acked_prompt():
                clock_s = self._ack_clock_s() if self.last_kind != KIND_PREPARE else 0.0
                if self.last_kind == KIND_STAGE and clock_s > deadline_s and self.stage_build_in_progress():
                    # formhp-pf2b-end2-1109 P9: "LEND / ARM im Bau" -- a peer answers these records only AFTER its build (a first episode: a capture per
                    # shape, a JIT; a V100's quiet-window build), so the 10-s rounds clock is SUSPENDED for them and says so ONCE. A dead peer is
                    # still named by the PeerHealthMonitor / the heartbeat and by the exchange's own arrival deadline.
                    if not self.__dict__.get("_build_said") == self.n_sent:
                        self._build_said = self.n_sent
                        import logging

                        logging.getLogger(__name__).warning(
                            "FORMHP-CONTROL ACK-BUILD record %d (job %d, a PF2b stage %s) is still being built by a peer after %.1f s of rounds -- the "
                            "10-s ack deadline does not apply to a build in progress (a dead peer is named by the health monitor)",
                            self.n_sent, int(getattr(self, "last_job", 0)), STAGE_BUILD_OPS.get(int(getattr(self, "last_job", 0)) & 3, "?"), clock_s)
                    return False
                if self.last_kind != KIND_PREPARE and clock_s > deadline_s:
                    self._note_late_ack(clock_s, deadline_s)   # formhp-p1cascade-1107: the evidence, once, right before the (only) deadline raises
                    raise FormhpControlError(
                        f"table record {self.n_sent} not acked by every peer {deadline_s:.1f} s of rounds after it was sent; a "
                        "peer either never reached a round start or died")
                return False
        ts_by_seat: Dict[int, Optional[float]] = {}  # formhp-ackfrist-1107: the peers' own ack times (the table-ack line)
        proven = self.__dict__.get("_acked_ok_n") == self.n_sent   # review-relocev-s0s3-1109 B3: a True poll / read already saw EVERY ack flag of this record -- no flag is read again
        for seat, peer in self.here():
            if seat in getattr(self, "lazy_seats", ()) and not self._round_ack and not proven and not seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), self.want):
                self._late[seat] = (self.n_sent, self.expected_fp)  # formhp-v100-1106: checked when its next round starts
                self.__dict__.setdefault("_late_from", {})[seat] = self._holds_from
                if not hasattr(self, "_late_kind"):
                    self._late_kind = {}
                self._late_kind[seat] = (int(self.last_kind), int(getattr(self, "last_job", 0)))
                continue
            try:
                if not proven:
                    self.ex._spin(
                        lambda seat=seat: seq_not_older(self.ex._read_u32(self.layout.ack_flag(seat)), self.want),
                        counterparty=peer, kind="table-ack",
                        expectation=f"ack of table record {self.n_sent}", deadline_s=deadline_s,
                    )
            except FormhpPeerDeadline as exc:
                raise FormhpControlError(
                    f"peer {peer} never acked table record {self.n_sent} ({exc}); the peer either never "
                    "reached a round start or died"
                ) from exc
            off = self.layout.ack_fp(seat)
            got = self._ack_fp_bytes(off)
            if self._holds_from is not None:
                got = self._round_said(seat, int(peer), self.n_sent, self._holds_from, got, self.expected_fp)
            if self._round_ack and got == ack_word(self.expected_fp, self._round_ack):
                ts_by_seat[seat] = self._ack_ts_s(seat)   # nemochonk-1222: this map, switched before this round -- the version of every round so far
                self.round_acks_ok = int(self.round_acks_ok) + 1
                continue
            if self._round_trial and got != NACK_FP and ack_round_of(got, self.expected_fp) is not None:
                # the map agrees, the count does not. On trial the record stood on the compute stream behind round R and in front of R+1's request, so every card switched in
                # between whatever it calls the round: nothing is wrong, only the count is no proof -- the records keep the old way for good
                self.round_trial_off = (f"seat {seat} (rank {int(peer)}) says round {ack_round_of(got, self.expected_fp)}, the host round {int(self._round_ack)} (record {self.n_sent})")
                import logging

                logging.getLogger(__name__).warning("FORMHP-SWAP RECORD-STREAM: the trial ended: %s; the switch records stay on the compute stream", self.round_trial_off)
                ts_by_seat[seat] = self._ack_ts_s(seat)
                continue
            if self._round_ack and got != NACK_FP:
                self.round_acks_wrong = int(self.round_acks_wrong) + 1
                sh = getattr(self, "shadow", None)
                if sh is not None:
                    sh.on_divergence(self.n_sent, peer, got, self.expected_fp)
                raise FormhpTierMapDivergence(torn_here(
                    f"after table record {self.n_sent} (due at round {self._round_ack}) peer {peer} (seat {seat}) acked {got.hex()}, the host expects "
                    f"{ack_word(self.expected_fp, self._round_ack).hex()} (map {self.expected_fp.hex()})." + self._round_ack_text(got, self.expected_fp)))
            if got != self.expected_fp and got == NACK_FP and int(self.last_kind) == int(KIND_COMMIT):
                # formhp-round-stamp-1111 (review A3 follow-up): NAME the refusal of a peer that cannot date the stamp --
                # the helper raises FormhpStampRefused when this record carried one (capability gate missed it) and reads the
                # detail words: a V100 ROOM refusal only notes the hint (old handling below, hint appended to its message).
                # Without a stamp the old handling stands. Not a divergence either way.
                self._stamp_nack_refused(peer, self.n_sent)
            if got != self.expected_fp and got == NACK_FP and self.last_kind in KINDS_NEUTRAL:
                # formhp-v100-room-1106: the seat REFUSED this LAND / PREPARE (its map unchanged) -- noted for the cascade, no divergence
                self._note_nack(self.n_sent, self.last_kind, int(getattr(self, "last_job", 0)), seat)
                continue
            if got != self.expected_fp:
                sh = getattr(self, "shadow", None)
                if sh is not None:  # formhp-r4div-1102: the last records + live - announced, before the epoch ends
                    sh.on_divergence(self.n_sent, peer, got, self.expected_fp)
                raise FormhpTierMapDivergence(torn_here(
                    f"after table record {self.n_sent} peer {peer} (seat {seat}) holds map fingerprint "
                    f"{got.hex()}, the host holds {self.expected_fp.hex()}: the ranks classify lookups "
                    "differently -- refusing to continue the epoch."
                    + (" The seat REFUSED a COMMIT (NACK: an incoming expert it could not take; formhp-v100-room-1106 -- the host "
                       "plans V100 moves in flip form only, so this is a host defect)" if got == NACK_FP else "")
                    + (" " + str(self.__dict__.pop("_stamped_nack_hint", "") or "") if self.__dict__.get("_stamped_nack_hint") else "")
                ))
            ts_by_seat[seat] = self._ack_ts_s(seat)
        self._ack_book(ts_by_seat)
        if self._round_trial and not self.round_trial_off:
            self.round_trials_ok = int(self.round_trials_ok) + 1
        self.expected_fp = None
        self._round_ack, self._round_trial, self._holds_from = 0, False, None
        return True


# ---------------------------------------------------------------------------
# Peer side
# ---------------------------------------------------------------------------
class PeerControl:
    """A peer's end: applies published records to ITS copy of the map."""

    # formhp-relocev-1109 S1b: class-level defaults (a control built without ``__init__`` -- a test double -- still has them); ``__init__`` gives each instance its own
    _ack_lock: object = threading.RLock()
    _fp_cache: Optional[Tuple[int, bytes]] = None
    _ackq: Optional["queue.Queue"] = None
    _ackq_thread: Optional[threading.Thread] = None
    #: formhp-round-stamp-1111: round source in CURSOR units (FormhpPeerRuntime binds ``lambda: self._cursor.round`` through
    #: ``formhp_worker_forward.bind_round_fn``). None = no round count: a stamped record is NOT applied -- the boundary answers it
    #: with a named NACK (review A3). Class-level so a test double keeps the rule.
    round_fn: Optional[Callable[[], int]] = None
    #: nemochonk-1222: the round the serving runtime starts next, written by it right before :meth:`apply_pending` (``FormhpPeerRuntime.apply_control``); its cursor
    #: gives every request and partial its sequence number. None = nobody serves rounds here (a test double): the ack of a round-ack record names ``round_fn``'s
    serving_round: Optional[int] = None
    #: formhp-einecode R3b: the COMMIT's card-specific steps (``pre_commit(seq, cells, job) -> None | (why, detail)``, ``post_cells(seq, cells, job)``); None = the 3080's COMMIT as it
    #: always was (``data.commit`` then ``apply_cells``). Class-level so a test double keeps the default.
    commit_hooks: Optional[Any] = None
    #: nemochonk-422b-1225: ``commit_note(cells)`` runs behind a COMMIT that is in the map, before its ack (formhp_lent_stage.LentStage.note_cells); None = nobody asks
    commit_note: Optional[Callable[[Any], None]] = None
    #: formhp_card_out.PeerSeat.record: ``(cells) -> None | why not`` for a SEATS record that names this card; None = this card cannot leave the group, it refuses
    seat_record: Optional[Callable[[np.ndarray], Optional[str]]] = None
    #: formhp-einecode R3c: a card whose record handling differs from the 3080's BEFORE the generic branches (the V100: orphans of an older cascade job, the cells of other tiers acked
    #: unchanged, a LAND / PREPARE refused by name, ROWS / STAGE in flight) -- ``pre_record(kind, seq, cells, job)`` returns None (go on with the generic branch; for a COMMIT: the commit
    #: hooks) or an OUTCOME: ``("ack", what)`` | ``("nack", what, (layer, expert, capacity, held))`` | ``("inflight", handle, what)`` (counted applied, answered at the handle's completion
    #: like a LAND). None = the 3080's handling, unchanged.
    record_hooks: Optional[Any] = None
    #: ``settle_hook(handle)``: the card's own bookkeeping of a FINISHED asynchronous job, run EXACTLY ONCE right before its answer (ack or NACK) goes out -- from the boundary or from the waiter
    #: thread, under the ack lock. (The V100: swap counters, the landed-copy book, the lane / vis effect lines.)
    settle_hook: Optional[Callable[[Any], None]] = None
    #: ``ack_note(seq, kind_name, nack_detail | None, digest)``: called after every answer left (the V100: its record counter and its log lines).
    ack_note: Optional[Callable[..., None]] = None
    #: ``ctl_jumped() -> bool``: True (and cleared) when the seat skipped rounds in a catch-up since the last stamped record -- a stamp that passed INSIDE the jump counts ``stamp_skip``,
    #: never ``stamp_late`` (formhp-round-stamp-1111 review A4). None = no catch-up on this card.
    ctl_jumped: Optional[Callable[[], bool]] = None
    stamp_skip = 0
    #: records that applied LATE (stamp already passed when first seen) -- counted + named
    stamp_late = 0
    #: stamped records a peer without round count answered with a NACK (review A3) -- counted
    stamp_noround = 0
    _stamp_noround_said = False

    def __init__(self, exchange: FormhpExchangeV2, tier_map: ExpertTierMap,
                 max_cells: int = DEFAULT_MAX_CELLS, data: Optional[object] = None):
        if exchange.is_host:
            raise FormhpControlError("the host has no peer control inbox")
        self.ex = exchange
        self.tier_map = tier_map
        self.layout = ControlLayout.of(exchange.geometry, max_cells, exchange.rank)
        own = getattr(exchange.geometry, "window_bytes_of", lambda _r: exchange.geometry.window_bytes)(exchange.rank)
        if exchange.geometry.window_bytes < self.layout.end or own < self.layout.inbox_end:
            raise FormhpControlError(
                f"the exchange window is {exchange.geometry.window_bytes} B (this rank's {own}) but the control tail ends at "
                f"{self.layout.end} B (its inbox at {self.layout.inbox_end}): size the geometry with geometry_with_control()."
            )
        self.seat = exchange.geometry.seat_of(exchange.rank)
        self.counter_base = exchange._counter_base
        exchange.window[self.layout.inbox_flag:self.layout.inbox_flag + 4] = \
            torch.tensor([self.counter_base], dtype=torch.uint32).view(torch.uint8)
        self.n_applied = 0
        # formhp-swaps-1026: the peer end of the cascade's data plane (``formhp_swap_cascade.PeerSwapData``):
        # ``prepare(cells, job)`` stages outgoing experts into the mailbox, ``commit(cells, job)`` lands the incoming
        # experts in their slots BEFORE the cells flip the map. None = table edits only (no bytes move).
        self.data = data
        self.n_prepared = 0
        self.n_commits = 0  # formhp-bs6r3-1027: map-changing records applied (the pre-arm's pending-record share counts these)
        # formhp-chain-1026 (plan E5): a PREPARE whose copy-out runs on the peer's swap thread -- (seq, fingerprint, handle);
        # its ack goes out at the first boundary after the copies finished (the record counts as applied at once: the
        # host keeps one record outstanding until that ack, and the map does not change)
        self._inflight: Optional[tuple] = None
        self.async_prepare = True
        #: formhp-ackevent-1107 (review R1): callables run (on a waiter thread, blocked on the job's done event -- no poll) when an asynchronous
        #: PREPARE / LAND finished and its ack waits for the boundary: the peer graph releases its idle armed spin with them
        self.inflight_done_hooks: List[Callable[[], None]] = []
        #: formhp-relocev-1109 S1b: ONE lock for every ack of an asynchronous record (the waiter thread's early ack and the boundary's ack are serialised
        #: here, so a record is acked exactly once). ``PeerLanes`` binds its ``cond`` (an RLock) so the ack is serialised with the lanes' R-L3 apply too.
        self._ack_lock: object = threading.RLock()
        #: (map version, digest) of the last digest this control computed -- a LAND / PREPARE / STAGE changes no map, so its ack carries the digest of the last
        #: map application while the map's version stands (``ExpertTierMap.version``, raised by ``note_cells`` in ``apply_cells``). None = cold.
        self._fp_cache: Optional[Tuple[int, bytes]] = None
        self._ackq: Optional["queue.Queue"] = None
        self._ackq_thread: Optional[threading.Thread] = None
        #: formhp-round-stamp-1111 (per-instance, so counts are not shared between controls)
        self.round_fn: Optional[Callable[[], int]] = None
        self.stamp_late = 0
        self.stamp_noround = 0
        self._stamp_noround_said = False

    # -- formhp-relocev-1109 S1b: the digest cache + the early ack ---------------------------------------------------------------------------------
    def bind_ack_lock(self, lock: object) -> None:
        """``PeerLanes``: the lanes' condition (an RLock) serialises the early ack with the boundary's applies."""
        self._ack_lock = lock

    def _map_gen(self) -> Optional[int]:
        v = getattr(self.tier_map, "version", None)
        return int(v) if v is not None else None

    def _digest_now(self) -> bytes:
        """The map digest (a device read for the peers: ``tier_map_digest``), cached under the map's version."""
        gen = self._map_gen()
        mine = tier_map_digest(self.tier_map)
        self._fp_cache = (gen, mine) if gen is not None else None
        return mine

    def _prime_digest(self) -> None:
        """Cold cache at the application of an asynchronous record (a boundary, where the old code digested at the ack anyway): digest once, so the waiter thread's ack
        of this very record can carry it (the first LAND of a boot is early too). Only when the early ack is on."""
        if self._fp_cache is None and peer_ack_now_on():
            self._digest_now()

    def _cached_digest(self) -> Optional[bytes]:
        """The cached digest while the map's version stands, else None. No device read."""
        c = self._fp_cache
        if c is None:
            return None
        gen = self._map_gen()
        return c[1] if gen is not None and c[0] == gen else None

    @property
    def next_want(self) -> int:
        return (self.counter_base + self.n_applied + 1) % SEQ_MODULUS

    def _pending_view(self) -> Optional[Dict[str, Any]]:
        """ONE flag read + ONE full-header read for every pending question (formhp-round-stamp-1111, review e: the stamp
        rides bytes 24-31 of the SAME header as seq/n/kind/job/fp -- no per-word D2H on the BAR1 window). Returns
        ``{stamp, due, late, kind}`` when a record is flagged and its stamp does not hold, None otherwise (nothing flagged,
        or held). ``pending`` / ``pending_kind`` / ``ctl_off`` read through here."""
        if not seq_not_older(self.ex._read_u32(self.layout.inbox_flag), self.next_want):
            return None
        words = hdr_words(self.ex, self.layout.inbox_header)     # ONE read of all eight words
        stamp = int(words[6]) | (int(words[7]) << 32)
        fn = self.round_fn
        cur = fn() if fn is not None else None
        due, late = stamp_due(stamp, cur)
        if stamp and cur is None and not self._stamp_noround_said:
            self._stamp_noround_said = True
            import logging

            logging.getLogger(__name__).info(
                "%s peer %s: stamp %d on a control WITHOUT round count -- the boundary answers with a NACK (review A3)",
                ROUND_STAMP_MARK, getattr(self.ex, "rank", "?"), stamp)
        if not due:
            return None
        return {"stamp": stamp, "due": True, "late": late, "kind": int(words[2]) & KIND_MASK}

    def pending(self) -> bool:
        return self._pending_view() is not None

    def _stamp_state(self) -> Tuple[int, bool, bool]:
        """The pending record's stamp + ``(due, late)`` (see :meth:`_pending_view` -- one header read)."""
        v = self._pending_view()
        if v is None:
            return 0, False, False
        return int(v["stamp"]), True, bool(v["late"])

    def ctl_off(self) -> int:
        """formhp-round-stamp-1111 (review A1): the arm[0] word for the next armed round. The kernel reads ONLY flag + kind word
        (``formhp_xchg_kernels.cu``: the request path declines any non-PREPARE record flagged at the header, the idle spin exits on
        it too) -- it never sees the stamp. While a HELD record (stamp ahead of this peer's round) waits, arm with ``-1``
        (= "no control", the kernel's own convention for a control-less window): rounds below R run normally instead of declining
        into a dead loop; in round R the boundary applies the record BEFORE the next arming (``apply_control`` runs ahead of
        ``serve_round_prearmed`` / ``_serve_cpp`` -- see ``FormhpPeerRuntime.serve_round``), after which the flag arming stands
        again. Nothing pending: the plain flag (the ack-event watch stays armed)."""
        off = int(self.layout.inbox_flag)
        if not seq_not_older(self.ex._read_u32(off), self.next_want):
            return off                                   # nothing flagged: normal arming
        return off if self._pending_view() is not None else -1

    def pending_kind(self) -> Optional[int]:
        """The kind of the pending record (header word 2), None when nothing is pending. The host keeps ONE record outstanding
        and writes the header before the flag, so the header belongs to the flagged record. Read only."""
        v = self._pending_view()
        return None if v is None else int(v["kind"])

    def pending_holds_rounds(self) -> bool:
        """formhp-pdconc1b-fixlane-1030 (Q1 MUSS 1): a pending record of a kind that holds back a round start
        (:func:`kind_holds_rounds`: COMMIT / LAND, not PREPARE). Read only."""
        kind = self.pending_kind()
        return kind is not None and kind_holds_rounds(kind)

    def due(self) -> bool:
        """Has a round boundary anything to do here: a record to take over, an asynchronous one whose copies are through, the error of an early ack? Read only (one u32 flag, one header)."""
        inf = getattr(self, "_inflight", None)
        return "_ack_exc" in self.__dict__ or (inf is not None and inf[2].done.is_set()) or self.pending()

    def ack_due(self) -> bool:
        """formhp-ackrel-1028: is there a record this peer would ack at once if its round boundary ran now -- a pending record that
        is not a PREPARE (a COMMIT / LAND: the pre-armed round would decline on it anyway), or an asynchronous PREPARE / LAND whose
        copies finished and whose ack waits for the boundary? Read only (one u32 flag, one header word); never applies anything.
        The type rule is :func:`kind_holds_rounds`, the same one ``formhp_lane.PeerLanes.begin`` waits on."""
        inf = getattr(self, "_inflight", None)
        if inf is not None and inf[2].done.is_set():
            return True
        return self.pending_holds_rounds()

    def ack_due_nowait(self, budget_s: float = ACK_POLL_BUDGET_S) -> Optional[bool]:
        """formhp-pdconcfix-1030: :meth:`ack_due` for a caller that must not stall -- lane D's ack-release poll inside the armed
        round (formhp_peer_graph._ack_release_due). Each window read waits at most ``budget_s`` (``_try_read_u32``); None = no
        verdict (a read did not land in time: no release now, the poll asks again on its next tick). The type rule is the same
        :func:`kind_holds_rounds` as :meth:`pending_holds_rounds`.

        Why. The blocking read stalled that thread inside the armed round while its own layer-0 spin was the only unfinished work
        on the card (boot 2eab684f82 1030_071049, py-spy TP1): a stalled thread can neither write the mirror's idle /
        stop word nor check liveness -- the very things that release the spin a stalled copy may be queued behind."""
        inf = getattr(self, "_inflight", None)
        if inf is not None and inf[2].done.is_set():
            return True
        rd = getattr(self.ex, "_try_read_u32", None)
        if rd is None:  # a foreign / test exchange without the bounded read: the plain reads
            return self.pending_holds_rounds()
        flag = rd(self.layout.inbox_flag, budget_s)
        if flag is None:
            return None
        if not seq_not_older(flag, self.next_want):
            return False
        kind = rd(self.layout.inbox_header + 8, budget_s)
        if kind is None:
            return None
        # formhp-round-stamp-1111: a COMMIT with a future stamp is NOT due -- it must not release the armed idle wait early
        lo = rd(self.layout.inbox_header + 24, budget_s)
        if lo is None:
            return None
        hi = rd(self.layout.inbox_header + 28, budget_s)
        if hi is None:
            return None
        fn = self.round_fn
        cur = fn() if fn is not None else None
        due, _late = stamp_due(int(lo) | (int(hi) << 32), cur)
        if not due:
            return False
        return kind_holds_rounds(int(kind) & KIND_MASK)

    def apply_pending(self) -> int:
        """Apply every record that is flagged (in practice one: the host keeps
        one outstanding). Returns the number of records applied."""
        with self._ack_lock:  # type: ignore[attr-defined]  # formhp-relocev-1109 S1b: no record is applied while the waiter thread acks the one before
            exc = self.__dict__.pop("_ack_exc", None)
            if exc is not None:
                # review-relocev-s0s3-1109 B6: the waiter thread's early ack raised AFTER the record left ``_inflight`` -- it is neither acked nor named; named HERE, by this boundary
                raise FormhpControlError(f"the early ack of an asynchronous record failed on this peer's waiter thread: {type(exc).__name__}: {exc}") from exc
            applied = self._finish_inflight()
            while self.pending():
                applied += self._apply_one()
            return applied

    def _watch_inflight(self) -> None:
        """formhp-ackevent-1107 (review R1): an asynchronous job is in flight and not acked yet -- ONE waiter thread (formhp-relocev-1109 S1b: durable, fed by a queue;
        it was one thread per record) blocks on its done event (no timeout, no poll) and then (1) acks it NOW when ``FLLIPER_FORMHP_PEER_ACK_NOW`` (:meth:`ack_inflight_now`:
        the ack follows the copies' end, not the next round boundary) and (2) runs ``inflight_done_hooks`` (the peer graph's event release of the idle spin).
        Nothing when it already finished (the boundary acks it) or neither a hook nor the early ack is wanted."""
        inf = getattr(self, "_inflight", None)
        hooks = list(getattr(self, "inflight_done_hooks", ()) or ())
        if inf is None or inf[2].done.is_set() or not (hooks or peer_ack_now_on()):
            return
        if self._ackq is None:
            if peer_ack_now_on():
                import logging

                logging.getLogger(__name__).info("%s ON seat=%s: a finished asynchronous LAND / PREPARE / STAGE is acked from the waiter thread at the end of its copies with the digest "
                                                 "cached under the map's version (a COMMIT never early); every ack rings the host's bell (FLLIPER_FORMHP_ACK_BELL_ALL); "
                                                 "FLLIPER_FORMHP_PEER_ACK_NOW=0 = the boundary acks", ACKNOW_MARK, self.seat)
            self._ackq = queue.Queue()
            self._ackq_thread = threading.Thread(target=self._ack_waiter, name="formhp-ack-inflight", daemon=True)
            self._ackq_thread.start()
        self._ackq.put(inf[2])

    def _ack_waiter(self) -> None:
        q = self._ackq
        while True:
            h = q.get()
            if h is None:
                return
            h.done.wait()
            if peer_ack_now_on():
                try:
                    with self._ack_stream_ctx():
                        self.ack_inflight_now(h, lock_timeout_s=ACKNOW_LOCK_WAIT_S)
                except Exception as exc:  # noqa: BLE001 -- the boundary of the next round acks it; the error is NAMED here and re-raised there (review-relocev-s0s3-1109 B6)
                    self._ack_exc = exc
                    ACKNOW_STATS["error"] = ACKNOW_STATS.get("error", 0) + 1
                    import logging

                    logging.getLogger(__name__).warning("%s seat=%s: the early ack of an asynchronous record raised %s: %s -- the next boundary names it", ACKNOW_MARK, self.seat,
                                                        type(exc).__name__, exc)
            # review-relocev-s0s3-1109 B5: the hooks (the peer graph's release of the idle spin) run AFTER a BOUNDED ack attempt (``ACKNOW_LOCK_WAIT_S``), never behind an unbounded wait for the
            # lock a thread holds that waits on the device: the release no longer depends on the ack. After a successful early ack the hook finds no record in flight and releases nothing.
            for fn in list(getattr(self, "inflight_done_hooks", ()) or ()):
                try:
                    fn()
                except Exception:  # noqa: BLE001 -- the boundary of the next round acks it anyway
                    pass

    def _ack_stream_ctx(self):
        """The waiter thread acks on its OWN non-blocking stream (the copy of the ack and the bell's host function must not queue behind a round on the thread's default
        stream, nor wait for it); no CUDA: a null context."""
        import contextlib

        try:
            dev = self.tier_map.tier_of.device
            if getattr(dev, "type", "cpu") != "cuda" or not torch.cuda.is_available():
                return contextlib.nullcontext()
            st = self.__dict__.get("_ack_stream")
            if st is None:
                st = self._ack_stream = torch.cuda.Stream(device=dev)
            return torch.cuda.stream(st)
        except Exception:  # noqa: BLE001 -- the default stream then
            return contextlib.nullcontext()

    def ack_inflight_now(self, h: object = None, lock_timeout_s: Optional[float] = None) -> str:
        """formhp-relocev-1109 S1b: ack the in-flight asynchronous record NOW (the waiter thread, at the end of its copies) instead of at the next round boundary.

        Only a record that changes NO map (LAND / PREPARE / STAGE -- never a COMMIT, whose bytes-then-map order is the boundary's) and only with the digest the control
        computed at its last application while the map's version has not moved (a copy to the peer's own spare slots changes no digest; ``apply_cells`` raises the version).
        Serialised with the boundary's ack under ``_ack_lock`` (``PeerLanes.cond``): a record is acked exactly once, by whoever comes first. -> 'ok' | 'none' (nothing in
        flight / another record / not finished) | 'raced' | 'miss' (no cached digest) | 'stale' (the map moved) | 'skip' (a job error, another kind, a digest that
        differs: the boundary raises it by name). ``lock_timeout_s`` (review-relocev-s0s3-1109 B5, the waiter thread): the lock is taken with this bound; a holder that keeps it
        (a boundary applying a record, a thread waiting for the device under it) makes the attempt 'busy' -- the holder acks the record itself (``_finish_inflight``)."""
        lk0 = self._ack_lock
        if lock_timeout_s is not None:
            if not lk0.acquire(timeout=float(lock_timeout_s)):  # type: ignore[attr-defined]
                ACKNOW_STATS["busy"] = ACKNOW_STATS.get("busy", 0) + 1
                return "busy"
        else:
            lk0.acquire()  # type: ignore[attr-defined]
        try:
            return self._ack_inflight_now_locked(h)
        finally:
            lk0.release()  # type: ignore[attr-defined]

    def _ack_inflight_now_locked(self, h: object = None) -> str:
        with self._ack_lock:  # type: ignore[attr-defined]  # (re-entrant: the caller holds it)
            inf = getattr(self, "_inflight", None)
            if inf is None:
                ACKNOW_STATS["raced"] += 1
                return "raced"
            if h is not None and inf[2] is not h:
                ACKNOW_STATS["raced"] += 1
                return "raced"
            seq, fp_after, hh = inf
            if not hh.done.is_set():
                return "none"
            kind = str(getattr(hh, "kind", "PREPARE"))
            if kind not in _ACKNOW_KINDS:
                ACKNOW_STATS["skip"] += 1
                return "skip"
            if kind != "STAGE" and hh.error is not None:
                ACKNOW_STATS["skip"] += 1
                return "skip"
            t_done = float(getattr(hh, "done_t", 0.0) or 0.0)
            digest: Optional[bytes] = None
            # pf5f-1113: a LAND / PREPARE the swap thread REFUSED by name (``hh.nack``: its map is unchanged) is answered with a NACK, which carries no digest -- like a STAGE refusal it must not wait for
            # the digest cache (a missing / stale entry answered "miss" / "stale" and left the NACK to the next round boundary of a peer whose rounds can stall for tens of seconds: boot PF5D, the
            # host raised "table record 2 not acked by every peer 10.0 s of rounds" on a named refusal)
            nacked = kind != "STAGE" and getattr(hh, "nack", None) is not None
            if not nacked and (kind != "STAGE" or not (getattr(hh, "nack_reason", None) or hh.error is not None)):
                digest = self._cached_digest()
                if digest is None:
                    ACKNOW_STATS["stale" if self._fp_cache is not None else "miss"] += 1
                    self._acknow_line(kind, seq, -1.0, "miss" if self._fp_cache is None else "stale")
                    return "miss" if self._fp_cache is None else "stale"
                if digest != fp_after:
                    ACKNOW_STATS["diverged"] += 1
                    return "skip"   # the boundary acks it and raises the divergence by name
            n = self._finish_inflight(early_digest=digest)
            if n:
                ACKNOW_STATS["now"] += 1
                lk = self._ack_lock
                if hasattr(lk, "notify_all"):
                    lk.notify_all()   # type: ignore[attr-defined]
                self._acknow_line(kind, seq, (time.monotonic() - t_done) * 1e6 if t_done > 0.0 else -1.0, "hit")
                return "ok"
            return "none"

    def _acknow_line(self, kind: str, seq: int, us: float, cache: str) -> None:
        n = ACKNOW_STATS["now"] + ACKNOW_STATS["miss"] + ACKNOW_STATS["stale"]
        if n <= 4 or n % 256 == 0:
            import logging

            logging.getLogger(__name__).info("%s seat=%s kind=%s seq=%d done_to_ack_us=%.0f cache=%s (acked from the waiter thread at the copies' end, not at the "
                                             "next round boundary; totals now=%d miss=%d stale=%d raced=%d skip=%d)", ACKNOW_MARK, self.seat, kind, seq, us, cache,
                                             ACKNOW_STATS["now"], ACKNOW_STATS["miss"], ACKNOW_STATS["stale"], ACKNOW_STATS["raced"], ACKNOW_STATS["skip"])

    def _finish_inflight(self, early_digest: Optional[bytes] = None) -> int:
        """Ack an asynchronous PREPARE whose copies finished (raise its error by name). 0 while it still runs.
        ``early_digest`` (formhp-relocev-1109 S1b, the waiter thread): the cached digest -- the ack carries it and computes none."""
        with self._ack_lock:  # type: ignore[attr-defined]
            inf = getattr(self, "_inflight", None)
            if inf is None:
                return 0
            seq, fp_after, h = inf
            if not h.done.is_set():
                return 0
            self._inflight = None
            sh = getattr(self, "settle_hook", None)
            if sh is not None and not getattr(h, "_settled", False):
                h._settled = True   # R3c: exactly once, whoever answers (the boundary or the waiter thread), under the ack lock, right before the answer
                sh(h)
            if getattr(h, "kind", "") == "STAGE":
                # formhp-pf2b-runner-1108: a deferred STAGE answer -- its refusal (or error) is a NACK, never a dead peer loop
                why = getattr(h, "nack_reason", None) or (f"{type(h.error).__name__}: {h.error}" if h.error is not None else None)
                if why:
                    import logging

                    logging.getLogger(__name__).warning("FORMHP-PF2B-ORDER peer: STAGE record %d (job %d) REFUSED (NACK, deferred): %s", seq,
                                                        int(getattr(h, "job", 0)), why)
                    self._nack_ctx = (str(getattr(h, "kind", "NACK")), str(getattr(h, "nack", None) or getattr(h, "nack_reason", None) or ""))   # R3c: what ack_note names (read by _nack)
                    self._nack(seq, tuple(getattr(h, "nack_detail", (0, 0, 0, 0))))
                else:
                    self._ack(seq, fp_after, digest=early_digest, kind="STAGE")
                return 1
            if getattr(h, "nack", None) is not None:
                # formhp-einecode-s5a-1110: a LAND / PREPARE the card's arena hook refused by name (SwapRefused: no spare row at the slot the host named ...)
                # is a NACK -- map unchanged, the peer serves on, the host leaves the experts where they are (a Marlin arena never refuses)
                import logging

                logging.getLogger(__name__).warning("FORMHP-SWAP peer: %s record %d (job %d) REFUSED (NACK): %s", getattr(h, "kind", "PREPARE"), seq, int(h.job), h.nack)
                self._nack_ctx = (str(getattr(h, "kind", "NACK")), str(getattr(h, "nack", None) or getattr(h, "nack_reason", None) or ""))   # R3c: what ack_note names (read by _nack)
                self._nack(seq, tuple(getattr(h, "nack_detail", (0, 0, 0, 0))))
                return 1
            if h.error is not None:
                raise FormhpControlError(f"{getattr(h, 'kind', 'PREPARE')} job {h.job} (record {seq}) failed on this peer's swap thread: "
                                         f"{type(h.error).__name__}: {h.error}") from h.error
            self._ack(seq, fp_after, prepare=getattr(h, "kind", "PREPARE") not in ("LAND", "ROWS"), digest=early_digest, kind=str(getattr(h, "kind", "PREPARE")))
            return 1

    def _ack(self, seq: int, fp_after: bytes, prepare: bool = False, digest: Optional[bytes] = None, kind: str = "", what: str = "",
             applied_round: Optional[int] = None) -> None:
        if digest is None:
            mine = self._digest_now()   # formhp-relocev-1109 S1b: computed -> cached under the map's version
        else:
            mine = digest
        g = self.ex.geometry
        lay = self.layout
        # ack: fingerprint first, flag last (the host reads the fingerprint after the flag). formhp-ackfrist-1107 ACK-TS: the 8 bytes behind
        # the fingerprint carry this process's CLOCK_MONOTONIC ns (system-wide: the host subtracts its send time = the ack latency from
        # sending, measured at the ack itself and not at whenever the host happens to look); the V100 peer writes the same word
        word = mine if applied_round is None else ack_word(mine, applied_round)   # nemochonk-1222: the map AND since which round (KIND_F_ROUND_ACK)
        self.ex._put_payload(g.host_rank, torch.from_numpy(np.frombuffer(word + struct.pack("<Q", time.monotonic_ns()), np.uint8).copy()),
                             lay.ack_fp(self.seat))
        self.ex._write_flag(g.host_rank, lay.ack_flag(self.seat), seq)
        # formhp-taktfix-1108 ACK-BELL: the host's ack wait sleeps on the board's bell -- posted once this flag LANDED, on the route that carried it
        # (bar1: fence read + cudaLaunchHostFunc(sem_post); no wait here). FLLIPER_FORMHP_ACK_BELL=0 = no post (the host polls).
        # formhp-pf2b-end2-1109 A12.5 + formhp-relocev-1109 S1a: EVERY ack of a record posts the bell (ONE switch FLLIPER_FORMHP_ACK_BELL_ALL, default ON; 0 = PREPARE
        # acks only, review B2) -- the host's END resend rides the ack EVENT (A15 dispatcher -> cascade_wake "ack" -> the cascade's _advance); a LAND / COMMIT ack is a host event too
        from flliper.srt.layers.moe import formhp_ack_bell as _bell

        if prepare or _bell.bell_all_on():
            if getattr(type(self.ex), "ring_after_ack", None) is not None:   # R3c: an exchange CLASS that rings the host's bell its own way (the V100: the board's bell page)
                self.ex.ring_after_ack(kind)
            else:
                _bell.ring_after_flag(self.ex, g.host_rank, kind=kind)
        _an = getattr(self, "ack_note", None)
        if _an is not None:
            _an(seq, kind, None, mine, what)
        if mine != fp_after:
            raise FormhpTierMapDivergence(
                f"after table record {seq} this peer's map fingerprint is {mine.hex()}, the host announced "
                f"{fp_after.hex()}: the maps differ before the edit was applied"
            )

    def _nack(self, seq: int, detail: Tuple[int, int, int, int] = (0, 0, 0, 0), kind: str = "NACK", what: str = "") -> None:
        """formhp-vramhaus-1108 S5b: REFUSE record ``seq`` (its map unchanged) the way an external V100 seat does -- NACK_FP + 4 x u16 detail in the ack
        fingerprint word, then the flag; the host notes it (``HostControl._note_nack``) instead of reading a divergence."""
        g = self.ex.geometry
        lay = self.layout
        if kind == "NACK" and not what:
            kind, what = self.__dict__.pop("_nack_ctx", None) or (kind, what)
        det = struct.pack("<4H", *(max(0, min(0xFFFF, int(x))) for x in tuple(detail)[:4]))
        self.ex._put_payload(g.host_rank, torch.from_numpy(np.frombuffer(NACK_FP + det, np.uint8).copy()), lay.ack_fp(self.seat))
        self.ex._write_flag(g.host_rank, lay.ack_flag(self.seat), seq)
        from flliper.srt.layers.moe import formhp_ack_bell as _bell   # formhp-relocev-1109 S1a: a refusal is a host event too

        if _bell.bell_all_on():
            if getattr(type(self.ex), "ring_after_ack", None) is not None:
                self.ex.ring_after_ack("NACK")
            else:
                _bell.ring_after_flag(self.ex, g.host_rank, kind="NACK")
        _an = getattr(self, "ack_note", None)
        if _an is not None:
            _an(seq, kind, tuple(int(x) for x in tuple(detail)[:4]), None, what)

    def _finish_outcome(self, seq: int, fp_after: bytes, kind: int, out: tuple) -> int:
        """formhp-einecode R3c: the outcome of ``record_hooks.pre_record`` -- the record is counted APPLIED in every case (the host keeps one outstanding until the answer)."""
        name = {KIND_COMMIT: "COMMIT", KIND_PREPARE: "PREPARE", KIND_LAND: "LAND", KIND_ROWS: "ROWS", KIND_STAGE: "STAGE", KIND_SEATS: "SEATS"}.get(int(kind), str(kind))
        what = out[0]
        if what == "ack":
            self.n_applied += 1
            self._ack(seq, fp_after, prepare=kind == KIND_PREPARE, kind=name, what=out[1])
            return 1
        if what == "nack":
            self.n_applied += 1
            import logging

            logging.getLogger(__name__).warning("FORMHP-SWAP peer: %s record %d REFUSED (NACK): %s", name, seq, out[1])
            self._nack(seq, tuple(out[2]), kind=name, what=out[1])
            return 1
        if what == "inflight":
            h = out[1]
            self.n_applied += 1
            self._prime_digest()
            self._inflight = (seq, fp_after, h)
            if len(out) > 3 and out[3] is not None:
                out[3]()   # the work that may finish at once starts AFTER the handle is in flight: its completion finds its in-flight entry
            self._finish_inflight()
            self._watch_inflight()
            return 1
        raise FormhpControlError(f"record_hooks.pre_record answered {out!r} for record {seq}: not an outcome")

    def _apply_one(self) -> int:
        lay = self.layout
        flag = self.ex._read_u32(lay.inbox_flag)
        # ONE D2H read of the 32 B header (on a peer the window is VRAM: every int(hdr[i]) on the device tensor was its
        # own synchronising read); the fingerprint sits in header bytes 16..24
        hdr_b = _host_np(self.ex.window[lay.inbox_header:lay.inbox_header + 32])
        hdr = hdr_b.view(np.uint32)
        seq = int(hdr[0])
        n = int(hdr[1])
        kind = int(hdr[2]) & KIND_MASK
        round_ack = bool(int(hdr[2]) & KIND_F_ROUND_ACK)
        applied_round: Optional[int] = None
        job = int(hdr[3])
        if seq != flag:
            raise FormhpControlError(
                f"torn table record: header seq {seq} != flag {flag} (peer {self.ex.rank}): the flag said "
                "arrived, the bytes did not"
            )
        if seq != self.next_want:
            raise FormhpControlError(
                f"table record {seq} arrived, this peer expected {self.next_want}: a record was overwritten "
                "before it was read (the host must keep one outstanding)"
            )
        if not 0 <= n <= lay.max_cells:
            raise FormhpControlError(f"table record announces {n} cells, capacity {lay.max_cells}")
        fp_after = hdr_b[16:24].tobytes()
        stamp = int(hdr[6]) | (int(hdr[7]) << 32)
        if stamp:
            fn = self.round_fn
            cur = fn() if fn is not None else None
            if cur is None:
                # formhp-round-stamp-1111 (review A3): a peer WITHOUT a round count cannot date a stamped record -- applying it
                # at once would diverge against every stamped peer (the "two computers or none" direction). Answer by name over
                # the existing NACK way: the record stays unapplied, the host re-publishes unstamped.
                self.stamp_noround = int(getattr(self, "stamp_noround", 0)) + 1
                if not self._stamp_noround_said:
                    self._stamp_noround_said = True
                    import logging

                    logging.getLogger(__name__).info(
                        "%s noround: peer %s answers stamped record %d (stamp %d) with a NACK -- no round count here "
                        "(stamp_noround=%d)", ROUND_STAMP_MARK, getattr(self.ex, "rank", "?"), seq, stamp, self.stamp_noround)
                self.n_applied += 1   # the record is ANSWERED (same consumption rule as the ROWS / STAGE NACK paths): next_want
                # must advance, else pending() stays true and apply_pending's while-loop never ends (the hang pinned pytest
                # processes on the build machine at 100 % CPU)
                self._nack(seq, (int(stamp) & 0xFFFF, 0, 0, 0))
                return 1
            if round_ack:
                # nemochonk-1222: the ack names the round this boundary lies before -- by the counter that NUMBERS the rounds in the exchange (the serving runtime's
                # cursor), not by ``round_fn``, which decided that the record is due: a decision taken on a wrong count must not vouch for itself
                applied_round = int(self.serving_round if self.serving_round is not None else cur)
            # formhp-round-stamp-1111: a passed stamp means the host missed the round agreement -- apply AND name it
            _due, late = stamp_due(stamp, cur)
            _cj = getattr(self, "ctl_jumped", None)
            jumped = bool(_cj()) if _cj is not None else False   # R3c: read (and cleared) for EVERY stamped record, like the V100's own path did
            if late and jumped:
                self.stamp_skip = int(getattr(self, "stamp_skip", 0)) + 1   # review A4: the stamp lay inside the rounds this seat skipped (resync): coherent, not a missed agreement
                if self.stamp_skip <= 3 or self.stamp_skip % 32 == 0:
                    import logging

                    logging.getLogger(__name__).info("%s skip: record %d applies at round %s, its stamp %d lies in the rounds this seat skipped (peer %s; resync keeps the count coherent)",
                                                     ROUND_STAMP_MARK, seq, cur, stamp, getattr(self.ex, "rank", "?"))
            elif late:
                self.stamp_late += 1
                if self.stamp_late <= 3 or self.stamp_late % 32 == 0:
                    import logging

                    logging.getLogger(__name__).info(
                        "%s late: record %d applies at round %s although its stamp said %d (peer %s)",
                        ROUND_STAMP_MARK, seq, cur, stamp, getattr(self.ex, "rank", "?"))
        if round_ack and applied_round is None and self.serving_round is not None:
            applied_round = int(self.serving_round)      # v100-1225: a record without a stamp (or one the host made due at once) says its round, too
        cells = _host_np(self.ex.window[lay.inbox_cells:lay.inbox_cells + n * CELL_WORDS * 4], np.int32).reshape(
            n, CELL_WORDS)
        if kind == KIND_SEATS:
            mine = cells[cells[:, 0] == int(self.seat)]
            why = None
            if len(mine):
                try:
                    why = "this card has nobody who takes it out" if self.seat_record is None else self.seat_record(mine)
                except Exception as exc:  # noqa: BLE001 -- a card that cannot leave stays, and says why
                    why = f"{type(exc).__name__}: {exc}"
            self.n_applied += 1
            if why:
                import logging

                logging.getLogger(__name__).warning("FORMHP-CARD-OUT seat %s refuses record %d (NACK): %s", self.seat, seq, why)
                self._nack(seq, (int(mine[0, 1]), 0, 0, 0), kind="SEATS", what=str(why))
            else:
                self._ack(seq, fp_after, kind="SEATS")
            return 1
        rh = getattr(self, "record_hooks", None)
        if rh is not None:
            out = rh.pre_record(kind, seq, cells, job)
            if out is not None:
                return self._finish_outcome(seq, fp_after, kind, out)
        if kind == KIND_LAND:
            if self.data is None or not hasattr(self.data, "land"):
                raise FormhpControlError(
                    f"table record {seq} is a cascade LAND (job {job}) but this peer has no flip-capable swap data plane"
                )
            if getattr(self, "async_prepare", True) and hasattr(self.data, "land_async"):
                h = self.data.land_async(cells, job)
                self.n_applied += 1
                self._prime_digest()
                self._inflight = (seq, fp_after, h)
                self._finish_inflight()
                self._watch_inflight()
                return 1
            self.data.land(cells, job)
            self.n_applied += 1
            self._ack(seq, fp_after, kind="LAND")
            return 1
        if kind == KIND_PREPARE:
            if self.data is None:
                raise FormhpControlError(
                    f"table record {seq} is a cascade PREPARE (job {job}) but this peer has no swap data plane: the "
                    "host and this peer were built with different swap settings"
                )
            self.n_prepared += 1
            if getattr(self, "async_prepare", True) and hasattr(self.data, "prepare_async"):
                h = self.data.prepare_async(cells, job)
                self.n_applied += 1
                self._prime_digest()
                self._inflight = (seq, fp_after, h)
                self._finish_inflight()  # acked right away only if the copies already finished
                self._watch_inflight()
                return 1
            self.data.prepare(cells, job)
        elif kind == KIND_ROWS:
            # formhp-vramhaus-1108 S5b: this peer's rows of its expert arena (formhp_peer_rows) -- only the cells of its own tier; other peers ack unchanged
            from flliper.srt import formhp_peer_rows as _prows

            res = _prows.apply(cells, job, self.tier_map, getattr(self, "tier", None), data=getattr(self, "data", None))   # (71) XPUT: this card's arena blocks
            self.n_applied += 1
            if res.nack is not None:
                self._nack(seq, res.detail)
            else:
                self._ack(seq, fp_after, kind="ROWS")
            return 1
        elif kind == KIND_STAGE:
            # formhp-pf2b-runner-1108 REAL_RUNNER: the stage pipeline's ARM / GO / END (formhp_pf2b_order) -- the stage service registered in this
            # process answers; a refusal (no service, stage cannot arm) is a NACK, the map stays
            from flliper.srt import formhp_pf2b_order as _pfo

            why = _pfo.peer_apply(cells, int(job))
            self.n_applied += 1
            if why is not None and hasattr(why, "done"):
                # a deferred answer (the stage builds beside the rounds): in flight like an asynchronous LAND, acked / NACKed at the first
                # boundary after it finished (_finish_inflight)
                self._prime_digest()
                self._inflight = (seq, fp_after, why)
                self._finish_inflight()
                self._watch_inflight()
                return 1
            if why is not None:
                import logging

                logging.getLogger(__name__).warning("%s peer: STAGE record %d (job %d) REFUSED (NACK): %s", _pfo.MARK, seq, int(job), why)
                self._nack(seq, _pfo.nack_detail(cells, int(job)))
            else:
                self._ack(seq, fp_after, kind="STAGE")
            return 1
        elif kind == KIND_COMMIT:
            self.n_commits = getattr(self, "n_commits", 0) + 1  # formhp-bs6r3-1027: the pre-arm counts only map-changing records
            hooks = getattr(self, "commit_hooks", None)   # (getattr: a test stand-in of the control has no class attributes)
            if hooks is not None:
                # formhp-einecode R3b: a card whose COMMIT is more than "bytes, then the map" (the V100: a whole-record refusal with rollback, the g2l views, the release of the
                # outgoing slots) hangs its steps here. ``pre_commit`` TAKES THE PLACE of ``data.commit`` (bytes first, as below) and may refuse the record WHOLE: it returns
                # ``(why, (layer, expert, capacity, held))`` -> nothing of the record is applied, the answer is a NACK. ``post_cells`` runs right after ``apply_cells``.
                refusal = hooks.pre_commit(seq, cells, job)
                if refusal is not None:
                    import logging

                    logging.getLogger(__name__).warning("FORMHP-SWAP peer: COMMIT record %d (job %d) REFUSED (NACK): %s", seq, int(job), refusal[0])
                    self.n_applied += 1
                    self._nack(seq, tuple(refusal[1]), kind="COMMIT", what=str(refusal[0]))
                    return 1
            elif self.data is not None:
                # bytes first: a slot holds the incoming expert before the map routes anything to it
                self.data.commit(cells, job)
            apply_cells(self.tier_map, cells)
            if hooks is not None:
                hooks.post_cells(seq, cells, job)
            note = getattr(self, "commit_note", None)
            if note is not None:
                note(cells)      # nemochonk-422b-1225 (FORMHP-PARTNER-LEND): who lives in this card's lent rows now -- on the board before the ack goes out
        else:
            raise FormhpControlError(f"table record {seq} has unknown kind {kind}")
        self.n_applied += 1
        self._ack(seq, fp_after, prepare=kind == KIND_PREPARE, kind="PREPARE" if kind == KIND_PREPARE else "COMMIT", applied_round=applied_round)
        return 1


# ---------------------------------------------------------------------------
# Executor glue
# ---------------------------------------------------------------------------
class HostTablePublisher:
    """``SwapExecutor`` backend callback ``publish_tables``: applies the
    executor's edit to the host's LIVE map and publishes it to the peers."""

    def __init__(self, live_map: ExpertTierMap, control: HostControl,
                 at_boundary: Optional[Callable[[], bool]] = None):
        self.live_map = live_map
        self.control = control
        self.at_boundary = at_boundary
        self.records = 0
        self.last_cells: Optional[np.ndarray] = None

    def publish(self, programs: Sequence) -> int:
        if self.at_boundary is not None and not self.at_boundary():
            raise FormhpPublishMidRound(
                "a tier-table publish was attempted while a window sequence is in flight (the host is not at "
                "layer 0 of a round); the swap executor must run between forwards"
            )
        cells = cells_of_programs(programs)
        # formhp-flipguard-1102: send's refusals (lane gate, outstanding record, capacity) BEFORE the live map is edited
        pre = getattr(self.control, "preflight", None)
        why = pre(int(cells.shape[0])) if callable(pre) else (None if self.control.acked() else "not acked")
        if why:
            raise FormhpPublishBusy(
                f"table record {self.control.n_sent + 1} refused before the edit ({why}); the lockstep driver skips "
                "the swap step in this state, a direct publish is refused"
            )
        self.last_cells = cells
        apply_cells(self.live_map, cells)
        seq = self.control.send(cells, tier_map_digest(self.live_map))
        self.records += 1
        return seq


class LockstepBackend:
    """Wraps a data-plane ``CopyBackend`` (the byte moves) so that the table
    publication happens exactly where the executor flips its tables: after the
    fence."""

    def __init__(self, inner, publisher: HostTablePublisher):
        self.inner = inner
        self.publisher = publisher

    def run_pair(self, prog) -> None:
        self.inner.run_pair(prog)

    def fence(self):
        return self.inner.fence()

    def publish_tables(self, programs: Sequence) -> None:
        self.inner.publish_tables(programs)
        self.publisher.publish(programs)


class LockstepSwapDriver:
    """Between-forwards swap step that cannot desynchronise the ranks.

    ``step()`` runs the executor only at a round boundary of the host runtime
    and only when the previous published record is acked by every peer;
    otherwise it returns ``None`` and records ``last_skip`` (nothing is
    planned, nothing moves -- the heat window simply stays open, the same
    effect as a capture-flagged step). The executor's ``tables`` is the host
    mirror (``TierTables``); the live map is updated by the publisher in the
    same instant the executor flips its mirror.
    """

    def __init__(self, executor, host_runtime, control: HostControl, publisher: HostTablePublisher):
        self.executor = executor
        self.host = host_runtime
        self.control = control
        self.publisher = publisher
        self.last_skip: Optional[str] = None
        self.skips = {"mid_round": 0, "publish_busy": 0}

    def step(self):
        if self.host.next_layer != 0:
            self.skips["mid_round"] += 1
            self.last_skip = "mid_round"
            return None
        if not self.control.acked():
            self.skips["publish_busy"] += 1
            self.last_skip = "publish_busy"
            return None
        self.last_skip = None
        return self.executor.step()
