# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_link -- pd-v100 B1 (21.12.2026): the hand-over of a chunk's residual streams between the pipeline stages of the V100
prefill group (one process per V100, v100a = stage 1, v100b = stage 2).

A ring of ``n`` slots in ONE shared host block (formhp_formstore.PinnedBlock in /dev/shm: the creator makes it, the other process attaches;
each pins it in its own CUDA context). A slot = a 64-byte header (state, the chunk's sequence number, its rows, its first position, the
request's id hash, a flag) + the streams [T_max, S, D] fp16. The producer (stage 1) waits for a FREE slot, copies its streams in (D2H from
its card), marks it FULL; the consumer (stage 2) waits for the next sequence number FULL, copies it onto its card, marks it FREE. The
header's state word is written LAST (after the payload) and read FIRST: one writer and one reader per slot.

No NVLink: the streams cross the host; v100b's x4 link sets the cost (a 32k chunk = 604 MB in about
0.18 s against ~7 s of the stage's compute, planner 21.12.).
"""
from __future__ import annotations

import os
import struct
import time
from typing import Optional, Tuple

import torch

MARK = "PDV100-LINK"
HEADER = 64
FREE, FULL = 0, 1
_STATE = struct.Struct("<q")             # offset 0: the state word (written LAST, read FIRST)
_BODY = struct.Struct("<qqqqq")          # offset 8: seq, rows, first_pos, rid hash, flags
FLAG_LAST = 1                             # the request's last chunk


class LinkTimeout(TimeoutError):
    pass


def _fs():
    from flliper.srt.layers.moe import formhp_formstore as FS

    return FS


class Link:
    """One direction of the stage hand-over. ``create`` = the producer's side makes the block; the consumer :meth:`attach`-es by path."""

    def __init__(self, block, n_slots: int, t_max: int, streams: int, dim: int, owner: bool):
        self.block, self.n, self.t_max, self.s, self.d = block, int(n_slots), int(t_max), int(streams), int(dim)
        self.payload = self.t_max * self.s * self.d * 2
        self.stride = (HEADER + self.payload + 4095) // 4096 * 4096
        self.owner = owner
        self.seq_out = 0
        self.seq_in = 0

    @staticmethod
    def nbytes(n_slots: int, t_max: int, streams: int, dim: int) -> int:
        payload = int(t_max) * int(streams) * int(dim) * 2
        return int(n_slots) * ((HEADER + payload + 4095) // 4096 * 4096)

    @classmethod
    def create(cls, path: str, n_slots: int, t_max: int, streams: int, dim: int) -> "Link":
        FS = _fs()
        blk = FS.PinnedBlock(cls.nbytes(n_slots, t_max, streams, dim), path)
        lk = cls(blk, n_slots, t_max, streams, dim, True)
        for i in range(lk.n):
            lk._put_header(i, FREE, -1, 0, 0, 0, 0)
        return lk

    @classmethod
    def attach(cls, path: str, n_slots: int, t_max: int, streams: int, dim: int) -> "Link":
        FS = _fs()
        return cls(FS.PinnedBlock.attach(path, cls.nbytes(n_slots, t_max, streams, dim)), n_slots, t_max, streams, dim, False)

    # -- the slots ------------------------------------------------------------------------------------------------------------------------
    def _hdr_view(self, i: int) -> memoryview:
        return self.block.view(i * self.stride, HEADER)

    def _header(self, i: int) -> Tuple[int, int, int, int, int, int]:
        mv = self._hdr_view(i)
        return (_STATE.unpack_from(mv, 0)[0],) + _BODY.unpack_from(mv, 8)

    def _put_header(self, i: int, state: int, seq: int, rows: int, first: int, rid: int, flags: int) -> None:
        mv = self._hdr_view(i)
        _BODY.pack_into(mv, 8, seq, rows, first, rid, flags)       # the body first
        _STATE.pack_into(mv, 0, state)                              # the state word last

    def _streams(self, i: int, rows: int) -> torch.Tensor:
        a = i * self.stride + HEADER
        return self.block.t[a:a + int(rows) * self.s * self.d * 2].view(torch.float16).view(int(rows), self.s, self.d)

    def _wait(self, i: int, state: int, timeout: float) -> None:
        t0 = time.monotonic()
        sleep = 0.0002
        while self._header(i)[0] != state:
            if time.monotonic() - t0 > timeout:
                raise LinkTimeout(f"{MARK}: slot {i} not {'FREE' if state == FREE else 'FULL'} within {timeout:.0f} s")
            time.sleep(sleep)
            sleep = min(0.005, sleep * 2)

    # -- the producer ---------------------------------------------------------------------------------------------------------------------
    def put(self, streams: torch.Tensor, first_pos: int, rid: int = 0, last: bool = False, timeout: float = 600.0) -> int:
        """Stage 1: the chunk's streams [T, S, D] (any device) into the next slot. -> its sequence number."""
        rows = int(streams.shape[0])
        if rows > self.t_max or tuple(streams.shape[1:]) != (self.s, self.d):
            raise ValueError(f"{MARK}: streams {tuple(streams.shape)} do not fit [<= {self.t_max}, {self.s}, {self.d}]")
        seq = self.seq_out
        i = seq % self.n
        self._wait(i, FREE, timeout)
        dst = self._streams(i, rows)
        dst.copy_(streams.to(torch.float16), non_blocking=False)
        self._put_header(i, FULL, seq, rows, int(first_pos), int(rid), FLAG_LAST if last else 0)
        self.seq_out += 1
        return seq

    def put_end(self, first_pos: int, rid: int = 0, timeout: float = 600.0) -> int:
        """Stage 1 stops early (user F1: rank 0 takes the rest from ``first_pos``): an END slot, rows 0 + the last flag."""
        seq = self.seq_out
        i = seq % self.n
        self._wait(i, FREE, timeout)
        self._put_header(i, FULL, seq, 0, int(first_pos), int(rid), FLAG_LAST)
        self.seq_out += 1
        return seq

    # -- the consumer ---------------------------------------------------------------------------------------------------------------------
    def peek(self, timeout: float = 0.0) -> Optional[Tuple[int, int, int, bool]]:
        """The next slot's header WITHOUT taking it: (rows, first position, request key, last) once it is FULL, None before ``timeout``."""
        i = self.seq_in % self.n
        t_end = time.time() + float(timeout)
        while True:
            state, s, rows, first, rid, flags = self._header(i)
            if state == FULL and s == self.seq_in:
                return int(rows), int(first), int(rid), bool(flags & FLAG_LAST)
            if time.time() >= t_end:
                return None
            time.sleep(0.002)

    def get(self, device=None, timeout: float = 600.0) -> Tuple[torch.Tensor, int, int, bool]:
        """Stage 2: the next chunk -> (streams on ``device`` [T, S, D] fp16, first position, request id hash, last chunk)."""
        seq = self.seq_in
        i = seq % self.n
        self._wait(i, FULL, timeout)
        state, s, rows, first, rid, flags = self._header(i)
        if s != seq:
            raise RuntimeError(f"{MARK}: slot {i} holds sequence {s}, {seq} was next (two producers?)")
        src = self._streams(i, rows)
        out = src.to(device, copy=True) if device is not None else src.clone()
        _STATE.pack_into(self._hdr_view(i), 0, FREE)
        self.seq_in += 1
        return out, int(first), int(rid), bool(flags & FLAG_LAST)

    def close(self) -> None:
        try:
            self.block.release()
        except Exception:  # noqa: BLE001
            pass
