# SPDX-License-Identifier: Apache-2.0
"""formhp_arena_ackring -- ONE ack stream per card for the expert arena's account (arena3, Image C; roomoom's account side books ``arena_committed`` from it).

Why: the arena counts a gapless ``seq`` over ALL its events (LAND, discard, LEND, RETURN, every NACK), but the host used to see only the ack of a ROWS record. Every ack
after a LAND was a seq gap, the account resynced all the time, and after a peer restart ``seq`` started at 1 again and the account dropped every ack as "old". The
stream below carries EVERY ack in seq order, whatever the host reads and whenever, and an EPOCH makes a restart a named event instead of silence.

The channel: a small file in the shm directory (``<shm_dir>/formhp-arena-r<rank>.ring``, the place of the handshake and the DetachBoard), mmap'ed by both sides. A ring of
fixed 64-byte entries, one writer (the card's process, in ``VmmFields.event`` under the seq lock: ring order == seq order), one reader (the host, at every control step: a
memory load of ``head``, no syscall). Writer and reader live HERE, side by side: one source for the V100 peer, the 3080 workers and the host.

  header (64 B, aligned u64 words): magic | epoch | capacity | entry_size | head (entries written) | tail (entries read) | lost | ready
  entry  (64 B): epoch u64 | seq u64 | ev u8 | flags u8 | layer i16 | slots u32 | delta_bytes i64 | committed_bytes i64 | experts_bytes i64 | lost u64 | addr u64
  addr (formhp-xid31-1112, was ``pad``, 0 = none): the FIRST granule the event touched -- bits 0-31 its offset in the arena in MiB (``va_mib``), bits 32-47 its reference count
  BEFORE the call (``ref_before``), bits 48-63 AFTER (``ref_after``; 0xFFFF = would have fallen below zero, the call was refused). The Xid 31 of boot hf6z had no address on the
  card's side; with this the last events before a fault name the granule.

Rules:
  * EPOCH: a random nonce per writer start. ``seq`` begins at 1 in every epoch; the first entry of an epoch is ``ev=boot`` (seq 1, committed_bytes). A reader that finds another
    epoch than it knew reports it: the account does a NAMED resync to ``committed_bytes`` (the restart is not a stream of "old" acks).
  * FULL: the writer never blocks and never overwrites an unread entry. It counts ``lost`` (header + log line) and goes on counting seq; when there is room again the next entry is
    ``ev=resync`` (it takes the seq of the event that finds the room, ``committed_bytes`` AFTER that event, ``lost`` = the events dropped before) -- the account takes that stand and
    books the difference as ``unknown`` (named, never a refusal).
  * A restart re-initialises the SAME file in place (never truncates: a reader that has it mapped must not meet a shorter file), epoch changes, head = tail = 0.
Pure Python + numpy, no device call: it runs inside the lean V100 process as well as in the host.
"""
from __future__ import annotations

import mmap
import os
import struct
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np

MAGIC = 0x414B52494E473031          # "AKRING01"
HEADER_BYTES = 64
ENTRY_BYTES = 64
DEFAULT_CAPACITY = 4096
_ENTRY = struct.Struct("<QQBBhIqqqQQ")
assert _ENTRY.size == ENTRY_BYTES
#: header word indices
_H_MAGIC, _H_EPOCH, _H_CAP, _H_ESIZE, _H_HEAD, _H_TAIL, _H_LOST, _H_READY = range(8)

EV_CODES = {"boot": 1, "land": 2, "land_nack": 3, "release_many": 4, "release_nack": 5, "lend": 6, "return": 7, "lend_nack": 8, "return_nack": 9, "resync": 10}
EV_NAMES = {v: k for k, v in EV_CODES.items()}
EV_OTHER = 255


def pack_addr(va_off: int, ref_before: int, ref_after: int) -> int:
    """The ``addr`` word of an entry (see the module doc): va in MiB (32 bit), ref before / after (16 bit each, a negative after = 0xFFFF)."""
    ra = 0xFFFF if int(ref_after) < 0 else min(int(ref_after), 0xFFFE)
    return ((int(va_off) >> 20) & 0xFFFFFFFF) | (min(max(int(ref_before), 0), 0xFFFE) << 32) | (ra << 48)


def ring_path(shm_dir: str, rank: int) -> str:
    """The file of card/rank ``rank`` in the shm directory (generic: every card with an arena, V100 and 3080 alike)."""
    return os.path.join(shm_dir, f"formhp-arena-r{int(rank)}.ring")


def ring_size(capacity: int = DEFAULT_CAPACITY) -> int:
    return HEADER_BYTES + ENTRY_BYTES * int(capacity)


class AckRingWriter:
    """The card's side. ``push(ack)`` is called by ``VmmFields.event`` (already serialised by its seq lock; the writer has its own lock too). Never blocks, never raises."""

    def __init__(self, path: str, epoch: int, *, capacity: int = DEFAULT_CAPACITY, log: Optional[Callable[[str], None]] = None,
                 boot_ack: Optional[Dict[str, Any]] = None):
        self.path, self.epoch, self.cap = path, int(epoch) & 0xFFFFFFFFFFFFFFFF, int(capacity)
        self.log = log or (lambda s: None)
        self._lock = threading.Lock()
        self._lost_pending = 0
        self.lost_total = 0
        self.pushed = 0
        size = ring_size(self.cap)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            try:
                os.fchmod(fd, 0o666)              # the host runs in another uid / namespace than a V100 peer's nvv process
            except OSError:
                pass
            if os.fstat(fd).st_size < size:
                os.ftruncate(fd, size)            # GROW only (a reader may have the file mapped): never shorten
            self._mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._u = np.frombuffer(self._mm, dtype=np.uint64, count=HEADER_BYTES // 8)
        # re-initialise IN PLACE: not ready first, then the new life, ready last (a reader that looks in between sees ready == 0 and waits)
        self._u[_H_READY] = 0
        self._u[_H_MAGIC], self._u[_H_EPOCH], self._u[_H_CAP], self._u[_H_ESIZE] = MAGIC, self.epoch, self.cap, ENTRY_BYTES
        self._u[_H_HEAD] = self._u[_H_TAIL] = self._u[_H_LOST] = 0
        if boot_ack is not None:                       # the epoch's first entry (ev=boot, seq 1, committed_bytes) is in the ring BEFORE the reader may look
            self._write(dict(boot_ack, seq=1), EV_CODES["boot"], 0)
            self.pushed = 1
        self._u[_H_READY] = 1

    # -- the writer ----------------------------------------------------------------------------------------------------------------
    def _write(self, ack: Dict[str, Any], ev: int, lost: int) -> None:
        head = int(self._u[_H_HEAD])
        off = HEADER_BYTES + (head % self.cap) * ENTRY_BYTES
        _ENTRY.pack_into(self._mm, off, self.epoch, int(ack["seq"]), ev, 0, max(-32768, min(32767, int(ack.get("layer") if ack.get("layer") is not None else -1))),
                         max(0, int(ack.get("slots", 0))) & 0xFFFFFFFF, int(ack.get("delta_bytes", 0)), int(ack.get("committed_bytes", 0)), int(ack.get("experts_bytes", -1)),
                         int(lost), int(ack.get("addr", 0)) & 0xFFFFFFFFFFFFFFFF)
        self._u[_H_HEAD] = head + 1                  # publish LAST (aligned u64 store)

    def push(self, ack: Dict[str, Any]) -> bool:
        """-> True when the entry (or the resync that stands for it) is in the ring, False when the ring was full (the event is counted as lost)."""
        try:
            with self._lock:
                head, tail = int(self._u[_H_HEAD]), int(self._u[_H_TAIL])
                used = head - tail if head >= tail else 0
                if used >= self.cap:
                    self._lost_pending += 1
                    self.lost_total += 1
                    self._u[_H_LOST] = self._lost_pending
                    if self._lost_pending == 1:
                        self.log(f"FORMHP-ARENA-RING FULL epoch={self.epoch} cap={self.cap}: the host does not read -- events are COUNTED lost (seq goes on), the next free entry is a resync")
                    return False
                if self._lost_pending:
                    lost, self._lost_pending = self._lost_pending, 0
                    self._u[_H_LOST] = 0
                    self._write(ack, EV_CODES["resync"], lost)
                    self.log(f"FORMHP-ARENA-RING RESYNC epoch={self.epoch} seq={ack['seq']} lost={lost} committed_mib={int(ack.get('committed_bytes', 0)) / 2**20:.1f}")
                else:
                    self._write(ack, EV_CODES.get(str(ack.get("ev")), EV_OTHER), 0)
                self.pushed += 1
                return True
        except Exception as exc:  # noqa: BLE001 -- an instrument: a failing ring never costs the arena an event
            try:
                self.log(f"FORMHP-ARENA-RING push failed: {type(exc).__name__}: {str(exc)[:120]}")
            except Exception:  # noqa: BLE001
                pass
            return False

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:  # noqa: BLE001
            pass


class AckRingReader:
    """The host's side. ``drain()`` -> the acks since the last call, in seq order, as dicts (the keys of ``VmmFields.event`` plus ``epoch``; ``resync`` entries carry ``lost``).
    A different epoch than the last drain's is reported in ``new_epoch`` of the first returned ack (and ``self.epochs`` counts them): the account resyncs by name."""

    def __init__(self, path: str):
        self.path = path
        self._mm: Optional[mmap.mmap] = None
        self._u: Optional[np.ndarray] = None
        self.epoch: Optional[int] = None
        self._cursor = 0
        self.epochs = 0
        self._inode: Optional[int] = None

    def _open(self) -> bool:
        try:
            st = os.stat(self.path)
        except OSError:
            return False
        if self._mm is not None and self._inode == st.st_ino:
            return True
        self._close()
        try:
            fd = os.open(self.path, os.O_RDWR)
        except OSError:
            return False
        try:
            if os.fstat(fd).st_size < HEADER_BYTES:
                return False
            self._mm = mmap.mmap(fd, os.fstat(fd).st_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._u = np.frombuffer(self._mm, dtype=np.uint64, count=HEADER_BYTES // 8)
        self._inode = st.st_ino
        return True

    def _close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:  # noqa: BLE001
                pass
        self._mm, self._u, self._inode = None, None, None

    def pending(self) -> bool:
        """The cheap per-control-step check: anything to read (or a new epoch to announce)? O(1), no syscall once mapped."""
        if self._mm is None and not self._open():
            return False
        u = self._u
        if int(u[_H_READY]) != 1 or int(u[_H_MAGIC]) != MAGIC:
            return False
        return int(u[_H_EPOCH]) != self.epoch or int(u[_H_HEAD]) > self._cursor

    def drain(self) -> List[Dict[str, Any]]:
        if not self._open():
            return []
        u = self._u
        if int(u[_H_READY]) != 1 or int(u[_H_MAGIC]) != MAGIC:
            return []
        epoch, cap = int(u[_H_EPOCH]), int(u[_H_CAP])
        out: List[Dict[str, Any]] = []
        new_epoch = epoch != self.epoch
        if new_epoch:
            self.epoch, self._cursor = epoch, 0         # a restarted writer begins at head = 0
            self.epochs += 1
        head = int(u[_H_HEAD])
        if head - self._cursor > cap:                    # the writer cannot lap an unread entry (it never overwrites), so this is a corrupt header: start over at the head, named
            out.append({"ev": "resync", "epoch": epoch, "seq": 0, "lost": head - self._cursor - cap, "reader_overrun": True, "new_epoch": new_epoch})
            self._cursor = head - cap
        start_len = len(out)
        while self._cursor < head:
            off = HEADER_BYTES + (self._cursor % cap) * ENTRY_BYTES
            e, seq, evc, _fl, layer, slots, delta, committed, experts, lost, addr = _ENTRY.unpack_from(self._mm, off)
            if e != epoch:                               # the writer restarted under our feet: drop what we hold, the next drain meets the new epoch
                break
            ack = {"ev": EV_NAMES.get(evc, "other"), "epoch": e, "seq": seq, "layer": layer, "slots": slots, "delta_bytes": delta,
                   "committed_bytes": committed, "committed_mib": round(committed / 2**20, 3), "experts_mib": round(experts / 2**20, 3) if experts >= 0 else -1.0}
            if lost:
                ack["lost"] = lost
            if addr:
                ack["va_mib"], ack["ref_before"], ack["ref_after"] = addr & 0xFFFFFFFF, (addr >> 32) & 0xFFFF, (addr >> 48) & 0xFFFF
            out.append(ack)
            self._cursor += 1
        if new_epoch and len(out) > start_len:
            out[start_len]["new_epoch"] = True
        if self._cursor and int(u[_H_EPOCH]) == epoch:
            u[_H_TAIL] = self._cursor                    # the writer's room (it only compares head - tail)
        return out

    def close(self) -> None:
        self._close()


def register_card_ring(card: int, rank: int, shm_dir: str, *, register=None, log=None) -> bool:
    """Arm the host's ring reader for one card's arena ack stream -- the ONE caller-side function both join paths share (the V100 join in
    ``formhp_v100_host.register_v100_households`` and the 3080 boot arming in ``formhp_peer_vram.arm_households_at_boot``). The mapping is PF2b's card
    numbering (``formhp_pf2b_program.RANKS``: 5090=0, 3080a=1, 3080b=2, v100a=3, v100b=4): the card IS the rank; both arguments stay visible so every
    caller states the mapping it applies. ``register`` defaults to ``formhp_vram_arena_acct.register_ring`` (import-on-call: this module loads by path
    in the lean V100 process, no flliper import at module level); it is called ALWAYS -- the reader is tolerant against a still-missing ring file and
    opens it at the next look. -> True when the file already stood, False without it; never raises (the name of a failure goes into the line)."""
    try:
        path = ring_path(shm_dir, rank)
        if log is None:
            import logging

            log = logging.getLogger(__name__).info
        try:
            have = os.path.exists(path)
        except Exception:  # noqa: BLE001 -- an unreadable shm dir reads as "no file", the register still runs
            have = False
        if register is None:
            from flliper.srt import formhp_vram_arena_acct as _acct

            register = _acct.register_ring
        register(int(card), path)
        if have:
            log(f"FORMHP-ARENA-RING registered rank={rank} card={card} path={path}")
        else:
            log(f"FORMHP-ARENA-RING none rank={rank} card={card} path={path} (no ring file: this peer writes no ring (yet) -- the reader opens it when it appears; the ROWS records' acks stay the only transport until then)")
        return bool(have)
    except Exception as exc:  # noqa: BLE001 -- an instrument: the ring is never worth a raise at a join
        try:
            (log if callable(log) else (lambda s: None))(f"FORMHP-ARENA-RING register failed: {type(exc).__name__}: {str(exc)[:120]}")
        except Exception:  # noqa: BLE001
            pass
        return False
