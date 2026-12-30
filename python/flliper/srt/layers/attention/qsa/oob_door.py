# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 (b): the device counter and the FIRST-CASE words of the QSA slot range checks.

hf6s and hf6w died with Xid 13 on the same class: a KV slot far outside the pool (857 024 x 64, 301 059 x 64) sat in ``req_to_token``. APPEND-OOB stops the
WRITE of the row into the KV pool; this module belongs to everything that turns such a slot into a MEMORY INDEX afterwards -- the streamed layer's residency map
(``_qsa_topk_drop_unplaced_kernel``, the two pack kernels of ``sparse_attn``, ``verify_direct._lane_slots``), the pool itself on ranks without a KV stream
(``PAGE_SHIFT == 0``), and the QSA INDEXER (``graph_metadata``: ``write_loc`` of the compressed keys, the compressed page table; ``metadata.compressed_decode_view``). Each reader checks
``0 <= slot`` and ``slot >> SHIFT < limit`` BEFORE it loads / stores, treats a lane outside as UNPLACED (dropped, never indexed, a write goes to the inert slot 0) and COUNTS it here.

The word is one persistent int64 tensor per device (``WORDS`` int64), allocated at the POOL BUILD (``prepare``, called from ``QSATokenToKVPool.__init__`` and the monitor start) and
never re-allocated, so a captured CUDA graph keeps replaying against the same address; ``counter()`` REFUSES (RuntimeError) to create it while a capture is running
(a zero fill recorded into a graph would reset the count at every replay and the line would lie):

    [0] lanes the READERS refused        [1] writes / table entries the INDEXER refused (int64: no overflow in minutes of a garbage row)
    [2] first-case flag (winner of the first add)      [3] slot      [4] request pool index      [5] logical position (-1 = unknown)      [6] source id (SRC_*)

The first case names WHICH slot, WHICH request and WHICH reader saw it; the scheduler hook (``formhp_alloc_sentinel.scheduler_tick``) reads it (``first_case``: an async pinned copy,
no sync of the forward, no clock) and aborts that request BY NAME instead of letting it decode on without the KV of that position. The words after the flag are written one
step after it (a reader in between sees flag 1 with zeros -- an instrument, approximate by design); the counts are exact.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

WORDS = 8
#: the reader ids as plain ints (the host side: ``first_case`` names them) ...
SRC_ID_DROP, SRC_ID_PACK, SRC_ID_PACK_INT8, SRC_ID_VERIFY, SRC_ID_IDX_WRITE, SRC_ID_IDX_PAGE, SRC_ID_UNION = 1, 2, 3, 4, 5, 6, 7
SRC_NAMES = {SRC_ID_DROP: "topk_drop_unplaced", SRC_ID_PACK: "pack(_compact_kv)", SRC_ID_PACK_INT8: "pack(_compact_kv_int8)", SRC_ID_VERIFY: "verify(_lane_slots)",
             SRC_ID_IDX_WRITE: "indexer write_loc", SRC_ID_IDX_PAGE: "indexer page table", SRC_ID_UNION: "verify over the union (qsa_union.cuh)"}
#: ... and as ``tl.constexpr`` (Triton 3.x lets a jit function read only constexpr globals)
SRC_DROP, SRC_PACK, SRC_PACK_INT8, SRC_VERIFY, SRC_IDX_WRITE, SRC_IDX_PAGE = (tl.constexpr(i) for i in range(1, 7))

_LOCK = threading.Lock()
_COUNTERS: Dict[Tuple[str, int], torch.Tensor] = {}
_SIDE: Dict[Tuple[str, int], Tuple[object, torch.Tensor]] = {}
_STATE: dict = {"first_pending": None, "first_said": False}


def _key(device) -> Tuple[str, int]:
    d = torch.device(device)
    return (d.type, int(d.index if d.index is not None else (torch.cuda.current_device() if d.type == "cuda" else 0)))


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def counter(device) -> torch.Tensor:
    """The persistent int64 [WORDS] device tensor the readers add to. Made at the pool build (``prepare``); asked for the FIRST time inside a graph capture it REFUSES."""
    k = _key(device)
    c = _COUNTERS.get(k)
    if c is None:
        if _capturing():
            raise RuntimeError("qsa/oob_door: the counter word is first asked for INSIDE a CUDA graph capture -- it must be made at the pool build (oob_door.prepare), a zero fill "
                               "recorded into a graph would reset the count at every replay")
        with _LOCK:
            c = _COUNTERS.get(k)
            if c is None:
                c = _COUNTERS[k] = torch.zeros(WORDS, dtype=torch.int64, device=device)
    return c


def prepare(device) -> None:
    """Make the counter, the side stream and the pinned host copy on the calling thread (idempotent; outside every capture and every poll pass)."""
    d = torch.device(device)
    counter(d)
    if d.type != "cuda":
        return
    k = _key(d)
    if k not in _SIDE:
        _SIDE[k] = (torch.cuda.Stream(device=d), torch.zeros(WORDS, dtype=torch.int64).pin_memory())


def words(device) -> list:
    """The WORDS values now WITHOUT syncing the forward (a copy on the private side stream, waited for that stream only; values are monotonic). Zeros before any use."""
    k = _key(device)
    c = _COUNTERS.get(k)
    if c is None:
        return [0] * WORDS
    if c.device.type != "cuda":
        return [int(x) for x in c.tolist()]
    if k not in _SIDE:
        raise RuntimeError("qsa/oob_door.read before prepare(): the side stream must be made outside the poll pass")
    side, host = _SIDE[k]
    with torch.cuda.stream(side):
        host.copy_(c, non_blocking=True)
    side.synchronize()
    return [int(x) for x in host.tolist()]


def read(device) -> int:
    """Lanes refused so far: readers + indexer."""
    w = words(device)
    return int(w[0]) + int(w[1])


def total(devices=None) -> int:
    keys = list(_COUNTERS.keys()) if devices is None else [_key(d) for d in devices]
    return sum(read(torch.device(t, i) if t == "cuda" else torch.device(t)) for t, i in keys)


def first_case() -> Optional[dict]:
    """The FIRST case of the boot over every device: ``{slot, req, pos, src, src_name, device}`` or None. Reads the words (no sync of the forward)."""
    for t, i in list(_COUNTERS.keys()):
        w = words(torch.device(t, i) if t == "cuda" else torch.device(t))
        if int(w[2]) > 0:
            return {"slot": int(w[3]), "req": int(w[4]), "pos": int(w[5]), "src": int(w[6]), "src_name": src_name(int(w[6])), "device": f"{t}:{i}"}
    return None


def src_name(src: int) -> str:
    """The reader's name; ids >= 16 are the readers' PAGE_SHIFT 0 form (a rank WITHOUT a KV stream, where the slot is judged against the pool's own rows) and say so."""
    base = SRC_NAMES.get(int(src) & 15, "?")
    return base + (" [no KV stream: pool rows]" if int(src) >= 16 else "")


def note_first_for_hook(case: Optional[dict]) -> None:
    """The monitor's poll hands the first case to the scheduler hook ONCE (the hook consumes it and aborts the request)."""
    if case is not None and not _STATE["first_said"]:
        _STATE["first_said"] = True
        _STATE["first_pending"] = case


def guard_values(vals: torch.Tensor, limit: int, device, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The TORCH-level form of the range check (the non-graph metadata paths): ``vals`` outside ``[0, limit)`` become 0 (the inert slot / page) and are COUNTED into word [1] by a
    device add (no sync; legal inside a capture because the word exists from the pool build). ``valid`` masks the entries that are judged at all."""
    bad = (vals < 0) | (vals >= int(limit))
    if valid is not None:
        bad = bad & valid
    counter(device)[1] += bad.sum()
    return torch.where((vals < 0) | (vals >= int(limit)), torch.zeros_like(vals), vals)


def rearm() -> None:
    """After the hook took the first case: clear the device flag word [2] (an async device write, no sync) and allow the NEXT first case to name itself -- a later request that
    meets a bad slot is not hidden behind the first one. The counts are never cleared."""
    for (t, i), c in list(_COUNTERS.items()):
        try:
            c[2].zero_()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    _STATE["first_said"] = False


def reset_for_tests() -> None:
    with _LOCK:
        _COUNTERS.clear()
        _SIDE.clear()
    _STATE.update(first_pending=None, first_said=False)


@triton.jit
def note_bad(oob_ptr, bad, slot, req, pos, src, word: tl.constexpr, cnt_on):
    """The one place that counts a refused lane (formhp-xid-door-1111). ``bad`` [lanes] bool: the lanes refused; ``slot`` / ``pos`` [lanes] (int), ``req`` scalar or [lanes],
    ``src`` the reader id, ``word`` 0 (readers) or 1 (indexer); ``cnt_on`` a scalar bool (False = this program only judges, it does not count -- the non-first kv heads).
    A MASKED atomic per lane (no reduction, no barrier: the atomics run only in the error case); the lane that wins the first add on word 2 writes the first-case words."""
    hit = bad & cnt_on
    zero = tl.zeros_like(slot).to(tl.int64)
    tl.atomic_add(oob_ptr + word + zero, 1, mask=hit)
    old = tl.atomic_add(oob_ptr + 2 + zero, 1, mask=hit)
    first = hit & (old == 0)
    tl.store(oob_ptr + 3 + zero, slot.to(tl.int64), mask=first)
    tl.store(oob_ptr + 4 + zero, (zero + req).to(tl.int64), mask=first)
    tl.store(oob_ptr + 5 + zero, pos.to(tl.int64), mask=first)
    tl.store(oob_ptr + 6 + zero, zero + src, mask=first)
