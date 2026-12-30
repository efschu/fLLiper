from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import ctypes
import time
import types
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import torch

from flliper.srt.environ import envs
from flliper.srt.mem_cache.canonical_kv_page import CanonicalPageError
from flliper.srt import formhp_f2gil as _f2gil  # formhp-f2gil-1109: slice stamps for FORMHP-PFGAP other_l3wb_ms (measurement only)
from flliper.srt.mem_cache.canonical_page_store import (
    CanonicalAbstainWindow,
    kv_extents_for,
    open_to_read,
)
from flliper.srt.pdflip import moe_act_switch as _moe_act_switch
from flliper.srt.pdflip import prefix_trace as _prefix_trace
from flliper.srt.pdflip import read_room as _read_room
from flliper.srt.pdflip import kv_passthrough as _kv_dl  # S36 KV-DURCHLAUF
from flliper.srt.pdflip import room_wait_arbiter as _arbiter
from flliper.srt.pdflip import room_verdicts as _room_verdicts
from flliper.srt.mem_cache import l3_own_requests as _l3_own  # qwen-1224: our own measurements stay off the disk
from flliper.srt.mem_cache import l3_pass_first as _l3_pass_first  # qwen-1226: a prompt goes before the disk's work
from flliper.srt.mem_cache import l3_returns as _l3_returns  # qwen-1226: what a request got back from the disk, and was it checked
from flliper.srt.mem_cache import state_twice as _state_twice  # nemochonk-1224: another text's state is not written
from flliper.srt.mem_cache import l3_key_rule as _l3_rule  # FORMHP-END-ANCHOR: the marker behind the identity in every file name
from flliper.srt import formhp_l3d_pot as _l3_pot  # one limit for the stores of several models
from flliper.srt.mem_cache.pdflip_store_gates import (
    owner_write_covers_whole_file,
    writes_shared_keys,
)

if TYPE_CHECKING:
    from flliper.srt.mem_cache.canonical_page_store import (
        CanonicalExtentWindow,
        CanonicalPageWindow,
    )
    from flliper.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)


#: arena.c slot states (hicache_arena.STATE_*), named here to keep the copy
#: paths free of a storage.file import at module load
_ARENA_STATE_COMPLETE = 2
_ARENA_STATE_EVICTING = 3

#: L3-CSUM (N2, 01.10.): a BLOB (an arena slot class above 1 MiB -- the mamba
#: anchor, 78 MB on 27B) carries a CRC32 sidecar: computed from the slot at
#: its disk copy (pinned, generation-checked after the write), verified when
#: an L3 fill reads it back into the arena. A mismatch is a NAMED miss
#: (``L3-CSUM MISMATCH``): the claim is released, the request recomputes, and
#: the bad file is moved aside (``.csumbad706``, never deleted) so the
#: recomputed page can be written again. A blob without a sidecar (written
#: before N2) is read as before and counted. KV pages (32 KB, millions) carry
#: none: one sidecar inode per page would double the store's file count.
L3_CSUM_SUFFIX = ".crc706"
L3_CSUM_BAD_SUFFIX = ".csumbad706"
L3_CSUM_MIN_BYTES = 1 << 20
#: PAGE-SUM (qwen-1226): the pages below that size carry their checksum in an attribute of their file (storage/file/pageio.c, FLLIPER_HICACHE_L3_PAGE_SUM)
L3_PAGE_SUM_MARK, L3_PAGE_SUM_SAY_S = "FORMHP-PAGE-SUM", 1.0


def _page_sum_on() -> bool:
    from flliper.srt.mem_cache.storage.file.pageio import page_sum_on

    return page_sum_on()


def kv_format_tag(server_args=None) -> str:
    """formhp-kvint8-1102: the byte format of the stored KV pages beyond --kv-cache-dtype: '' for the fp8 cell (old L3 keys untouched), '+int8g64'
    for the Form B host's int8 cell (codes + fp16 scale per 64 values inside each K/V half). A persistent tier then misses cleanly instead of
    reading fp8 pages as int8."""
    from flliper.srt import formhp_kvint8

    return formhp_kvint8.kv_format_tag(server_args)


def kv_identity_dtype(server_args=None) -> str:
    """formhp-kvdtype-1105: the KV part of the store identity -- the BASE dtype of --kv-cache-dtype (int8_g64 -> fp8_e4m3) plus :func:`kv_format_tag`.
    Byte-identical to ``kv_cache_dtype.lower() + tag`` for every other dtype; for int8_g64 it is the identity the int8 stores had while the env switched
    the cell (fp8_e4m3+int8g64), so they keep their keys."""
    from flliper.srt import formhp_kvint8

    return formhp_kvint8.identity_kv_dtype(server_args)


def l3_csum_on() -> bool:
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_PDFLIP_L3_BLOB_CSUM.get())


def _crc32_of(view) -> int:
    import zlib

    return zlib.crc32(view) & 0xFFFFFFFF


#: formhp-l3finite-1102: a GDN/mamba state blob read back from L3 that is NOT finite is moved aside under this suffix (kept, never deleted)
L3_STATE_BAD_SUFFIX = ".nonfinite706"
#: total blob bytes -> per layer [(offset, length, itemsize, kind)] with kind 'f4' / 'f2' / 'bf16' -- registered by the mamba arena pool at
#: bind (ArenaMambaPoolHost.bind). Only a REGISTERED layout is content-checked; every other blob (KV pages, QSA index) is untouched.
_STATE_LAYOUTS: dict = {}
_STATE_SAID = {"write": 0, "load": 0, "digest": 0}


def register_state_layout(total_bytes: int, layers) -> None:
    """formhp-l3finite-1102: the per-layer extents of one state blob of ``total_bytes`` (see ``_STATE_LAYOUTS``)."""
    _STATE_LAYOUTS[int(total_bytes)] = [[(int(o), int(n), int(e), str(k)) for (o, n, e, k) in layer] for layer in layers]


def is_state_stem(stem) -> bool:
    """K2B-1102 review (review 35): a GDN/mamba state blob BY KIND -- its stem carries the mamba pool component
    (``{hash}.mamba{suffix}``, the ``stage_marker`` / ``canonical_marker`` of the mamba blob); a KV / QSA / draft page of
    the same byte size is never content-checked. Page hashes are hex (no '.'), so the marker cannot occur in a KV stem."""
    return f".{PoolName.MAMBA}" in str(stem or "")


def state_finite_on() -> bool:
    """FLLIPER_FORMHP_L3_STATE_FINITE (default on): the content check of state blobs on the L2 -> L3 write and the L3 -> L2 load."""
    return (os.environ.get("FLLIPER_FORMHP_L3_STATE_FINITE", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


#: qwen-1224 (FORMHP-L3-CHECK): threads that check a state read back from the disk (its CRC, every number finite); 1 = one thread, in two passes over the bytes, as before. Read at every read.
L3_CHECK_THREADS_ENV = "FLLIPER_HICACHE_L3_CHECK_THREADS"
L3_CHECK_THREADS_DEFAULT = 8
_check_pool: dict = {}
_crc_ops: dict = {}


def l3_check_threads() -> int:
    try:
        return max(1, min(32, int(os.environ.get(L3_CHECK_THREADS_ENV, "") or L3_CHECK_THREADS_DEFAULT)))
    except ValueError:
        return L3_CHECK_THREADS_DEFAULT


def _crc_zeros_op(n: int) -> tuple:
    """zlib's crc32_combine, the part that depends on the length alone: what ``n`` zero bytes behind a CRC-32 do to it, as a matrix over GF(2) (32 words). Kept per length."""
    got = _crc_ops.get(n)
    if got is None:
        square = lambda m: [_gf2_times(m, x) for x in m]                      # noqa: E731
        op = [0xEDB88320] + [1 << i for i in range(31)]                       # one zero bit
        for _ in range(3):
            op = square(op)                                                   # .. eight
        got, k = [1 << i for i in range(32)], int(n)
        while k:
            if k & 1:
                got = [_gf2_times(op, x) for x in got]
            op, k = square(op), k >> 1
        got = _crc_ops[n] = tuple(got)
    return got


def _gf2_times(m, v: int) -> int:
    r = i = 0
    while v:
        if v & 1:
            r ^= m[i]
        v, i = v >> 1, i + 1
    return r


def crc32_joined(parts) -> int:
    """The CRC-32 of pieces that lie one behind the other, from ``[(crc of the piece, its length)]``."""
    crc = 0
    for c, n in parts:
        crc = _gf2_times(_crc_zeros_op(int(n)), crc) ^ int(c)
    return crc & 0xFFFFFFFF


def state_check_mt(view, total: int, threads: int) -> Optional[dict]:
    """qwen-1224: :func:`state_check` with its layers shared out among ``threads`` threads (zlib and numpy work without the interpreter's lock), and beside it ``crc32``, the CRC of the whole blob, joined from the
    same pieces -- None where the layout leaves bytes out. One pass over 115 MB instead of the three a read made on one thread: start 16g2, 24.12.2026, the disk gives a state in 34 ms, the read took 98 to 361."""
    layout = _STATE_LAYOUTS.get(int(total))
    if layout is None:
        return None
    pool = _check_pool.get(int(threads))
    if pool is None:
        from concurrent.futures import ThreadPoolExecutor

        pool = _check_pool[int(threads)] = ThreadPoolExecutor(int(threads), thread_name_prefix="l3-check")
    done = list(pool.map(lambda exts: _check_layer(view, int(total), exts), layout))
    first = next((l for l, (_p, bad) in enumerate(done) if bad), None)
    ends, end = sorted((off, ln, crc) for parts, _bad in done for off, ln, crc in parts), 0
    whole = True
    for off, ln, _crc in ends:
        whole, end = whole and off == end, off + ln
    return {"finite": first is None, "first_bad_layer": first, "bad_layers": sum(1 for _p, bad in done if bad), "bad_values": sum(bad for _p, bad in done),
            "layer_crc": [crc32_joined((crc, ln) for _off, ln, crc in parts) for parts, _bad in done], "crc32": crc32_joined((crc, ln) for _off, ln, crc in ends) if whole and end == int(total) else None}


def state_checked(view, stem, total: int) -> dict:
    """qwen-1224 (FORMHP-L3-CHECK): :func:`state_check_mt` for a page that was just read -- a state's CRC and its numbers in one pass. {} = it is no state, or the checks on one thread stand for it."""
    nt = l3_check_threads() if int(total) in _STATE_LAYOUTS and is_state_stem(stem) and state_finite_on() else 1
    if nt < 2:
        return {}
    try:
        return state_check_mt(view, int(total), nt) or {}
    except Exception as exc:  # noqa: BLE001 -- the one-thread checks stand for it
        logger.warning("FORMHP-L3-CHECK %s: %s: %s -- checked on one thread", str(stem)[:48], type(exc).__name__, exc)
        return {}


def _check_layer(view, total: int, exts) -> tuple:
    """([(offset, length, CRC of the extent)], non-finite values) of one layer's extents."""
    import zlib

    import numpy as np

    buf, parts, bad = np.frombuffer(view, dtype=np.uint8, count=total), [], 0
    for off, ln, _isz, kind in exts:
        seg = buf[off: off + ln]
        parts.append((off, ln, zlib.crc32(seg) & 0xFFFFFFFF))
        if kind in ("f4", "f2"):
            a = seg.view(np.float32 if kind == "f4" else np.float16)
            bad += int(a.size - np.count_nonzero(np.isfinite(a)))
        elif kind == "bf16":
            bad += int(np.count_nonzero((seg.view(np.uint16) & 0x7F80) == 0x7F80))
    return parts, bad


def state_check(view, total: int) -> Optional[dict]:
    """formhp-l3finite-1102: ``{"finite", "first_bad_layer", "bad_layers", "bad_values", "layer_crc"}`` of a state blob whose layout is
    registered, else None. Per layer: the non-finite values of every extent (fp32 / fp16 by value, bf16 by its all-ones exponent) and one
    CRC32 over the layer's extents in order -- the digest that names the stage and the layer where a blob changed."""
    import zlib

    import numpy as np

    layout = _STATE_LAYOUTS.get(int(total))
    if layout is None:
        return None
    buf = np.frombuffer(view, dtype=np.uint8, count=int(total))
    first, bad_layers, bad_values, crcs = None, 0, 0, []
    for l, exts in enumerate(layout):
        crc, bad = 0, 0
        for off, ln, _isz, kind in exts:
            seg = buf[off: off + ln]
            crc = zlib.crc32(seg, crc)
            if kind == "f4":
                a = seg.view(np.float32)
                bad += int(a.size - int(np.isfinite(a).sum()))
            elif kind == "f2":
                a = seg.view(np.float16)
                bad += int(a.size - int(np.isfinite(a).sum()))
            elif kind == "bf16":
                bad += int(((seg.view(np.uint16) & 0x7F80) == 0x7F80).sum())
        crcs.append(crc & 0xFFFFFFFF)
        if bad:
            bad_layers += 1
            bad_values += bad
            if first is None:
                first = l
    return {"finite": first is None, "first_bad_layer": first, "bad_layers": bad_layers, "bad_values": bad_values, "layer_crc": crcs}


def l3_csum_write(final_path: str, crc: int, total: int, extra: Optional[dict] = None) -> bool:
    """The sidecar of a published blob, atomically (tmp + rename). ``extra`` (formhp-l3finite-1102): ``finite`` and ``layer_crc`` of a
    content-checked state blob."""
    side = final_path + L3_CSUM_SUFFIX
    tmp = f"{side}.w{os.getpid()}"
    try:
        rec = {"crc32": int(crc), "total": int(total)}
        if extra:
            rec.update(extra)
        with open(tmp, "w") as f:
            f.write(json.dumps(rec))
        os.replace(tmp, side)
        return True
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


def l3_csum_read_layers(final_path: str):
    """formhp-l3finite-1102: the per-layer CRC32 list of a content-checked state blob's sidecar, or None."""
    try:
        with open(final_path + L3_CSUM_SUFFIX) as f:
            d = json.loads(f.read())
        lc = d.get("layer_crc")
        return [int(x) for x in lc] if isinstance(lc, list) else None
    except (OSError, ValueError, TypeError):
        return None


def l3_csum_read(final_path: str):
    """(crc32, total) of a blob's sidecar, or None (no sidecar / unreadable)."""
    try:
        with open(final_path + L3_CSUM_SUFFIX) as f:
            d = json.loads(f.read())
        return int(d["crc32"]), int(d["total"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _enter(evictor, stem: str, status: int) -> None:
    """Enter a file by what the page writer said of it. 2 = it was there already, complete: this server wrote nothing into it, and
    FORMHP-POOL-REBUILD, which takes back what this server wrote, leaves it alone."""
    if int(status) == 2:
        evictor.commit(stem, written=False)
    else:
        evictor.commit(stem)


def _free_named(arena, slots, reason: str) -> None:
    """ARENA-FREE with a named reason (hicache_arena.free_named;
    imported here, the storage.file package imports this module)."""
    from flliper.srt.mem_cache.storage.file.hicache_arena import free_named

    free_named(arena, slots, reason)


def ref_at_land_on() -> bool:
    """REF-AT-LAND-1014 (env FLLIPER_PDFLIP_L3FILL_REF_AT_LAND, default on)."""
    return (os.environ.get("FLLIPER_PDFLIP_L3FILL_REF_AT_LAND", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off")


def _refs_one_call(arena, slots):
    """L3-ONE-CALL: +1 on every slot in one call -> a bool array, did the slot take the reference (one that is COMPLETE or CLAIMED does, as with ``ref_slots``). None = this arena has no such call, or it
    raised (what it may have taken unbooked is leaked, as RefLedger has it, never released twice): the caller goes slot by slot."""
    many = getattr(arena, "ref_slots_mask_np", None)
    if not callable(many):
        return None
    try:
        return many(slots) == 1
    except Exception:  # noqa: BLE001 - slot by slot, as before
        return None


class _RefOnLand(list):
    """REF-AT-LAND-1014: the fill's answer list -- a slot written into it is
    referenced at once (``ref_slots +1``; refused = no longer COMPLETE ->
    None), a referenced slot overwritten or set to None is released. The
    references left in the list belong to the caller."""

    def __init__(self, arena, n: int):
        super().__init__([None] * n)
        self._arena = arena
        self.refused = 0
        self.refused_at: list = []

    def __setitem__(self, i, v):
        old = list.__getitem__(self, i)
        if v is not None and v is old:
            return
        if v is _kv_dl.DURCHLAUF:
            # S36 KV-DURCHLAUF: a disk page is no slot -- no reference taken, an old slot's is given back
            if old is not None and old is not _kv_dl.DURCHLAUF:
                try:
                    self._arena.ref_slots([int(old)], -1)
                except Exception:  # noqa: BLE001
                    pass
            list.__setitem__(self, i, v)
            return
        if v is not None and v == old:
            return
        if old is _kv_dl.DURCHLAUF:
            old = None   # a disk page held no reference
        if v is not None:
            try:
                ok = int(self._arena.ref_slots([int(v)], +1)) == 1
            except Exception:  # noqa: BLE001 - no reference, no slot
                ok = False
            if not ok:
                self.refused += 1
                self.refused_at.append(int(i))
                v = None
        if old is not None:
            try:
                self._arena.ref_slots([int(old)], -1)
            except Exception:  # noqa: BLE001
                pass
        list.__setitem__(self, i, v)

    def adopt(self, i, v) -> None:
        """S24 (review 1018): install a slot whose reference the fill already took while it was CLAIMED (reference
        before complete) -- no second reference."""
        old = list.__getitem__(self, i)
        if old is not None:
            try:
                self._arena.ref_slots([int(old)], -1)
            except Exception:  # noqa: BLE001
                pass
        list.__setitem__(self, i, v)

    def release_all(self) -> None:
        for i in range(len(self)):
            if list.__getitem__(self, i) is not None:
                self[i] = None


_FILL_ORPHAN_N = [0, 0]  # fills that reaped, slots reaped
_FILL_JOIN_N = [0, 0]  # fills that met a live writer's claim, stems


def _reap_orphans_before_fill(arena, stems) -> int:
    """NF (y3w e033a931db, P PP0, pdflip-26-39): a page on disk whose
    L2 slot is a CLAIMED ORPHAN -- every writer gave it up, none can still
    come -- is unreadable twice over: the reader finds it not COMPLETE, and the
    L3 -> L2 fill's claim JOINS the orphan (status 1), which the fill used to
    skip as "another writer is filling it". The orphans come from the whole
    group giving up a claim together (D TP1: ``CLAIM-RELEASE
    ... kept=753`` and ``kept=512``, TP0/TP2 ``ARENA-CLAIM
    REFUSED statuses=[1, 2, 4]``): the slots stay CLAIMED with no open writer,
    and the KV arena never reaps (the reap ran for the mamba arena only).
    P's probe counted such a page from its L3 copy, the read stopped on it:
    612 of 1067 held pages, 38528 tokens re-prefilled although on disk.

    Here, before the fill claims, a stem that sits CLAIMED sends the arena
    through the reap (``arena_reap_partial``: no open writer, no reference,
    untouched for ``FLLIPER_PDFLIP_ARENA_PARTIAL_REAP_S``, default 30 s) -- a
    claim a live writer still holds is never touched. The fill then claims
    fresh and reads the page from disk. Returns the slots reaped."""
    if not stems or not hasattr(arena, "reap_partial") or not hasattr(arena, "find_states"):
        return 0
    try:
        if not any(int(s) == 1 for s in arena.find_states(list(stems))):
            return 0
        from flliper.srt.mem_cache.pool_host.arena_pool import _reap_orphan_claims

        freed = _reap_orphan_claims(arena)
    except Exception:  # noqa: BLE001 - the claim below decides, loudly
        logger.warning("L3-FILL ORPHAN-REAP failed", exc_info=True)
        return 0
    if freed:
        _FILL_ORPHAN_N[0] += 1
        _FILL_ORPHAN_N[1] += len(freed)
        k = _FILL_ORPHAN_N[0]
        if k <= 16 or (k & (k - 1)) == 0:
            logger.warning(
                "L3-FILL ORPHAN-REAP n=%d reaped=%d total=%d: CLAIMED slots no writer can still "
                "come to blocked pages that are on disk -- reaped before the fill claims, the "
                "page is read from L3 instead of recomputed", k, len(freed), _FILL_ORPHAN_N[1])
    return len(freed)


#: L3FILL-JOINED (30.09.): the JOINED line names at most this many holders
JOIN_OWNERS_K = 4


def _join_owner_text(arena, joined) -> str:
    """L3FILL-JOINED (30.09., NF y4a ep36): per joined stem the holder --
    slot/age since its last claim or merge/pid/role/generation/open writers --
    for the first ``JOIN_OWNERS_K``, plus the oldest age and the holder pids
    over all. y4a: 29 stems stayed JOINED for 5 read cycles on D and on P and
    the line could not say who held them."""
    info_fn = getattr(arena, "claim_info", None)
    if not callable(info_fn):
        return ""
    try:
        from flliper.srt.mem_cache.storage.file.hicache_arena import claim_owner_text

        rows = info_fn([int(s) for _, s, _ in joined])
    except Exception:  # noqa: BLE001 - an instrument never raises
        return ""
    if not rows:
        return ""
    ages = [int(r[2]) for r in rows]
    pids = sorted({int(r[3]) for r in rows})
    head = " ".join(claim_owner_text(r) for r in rows[:JOIN_OWNERS_K])
    return " holders=[%s%s] oldest_ms=%d pids=%s" % (
        head, " ..." if len(rows) > JOIN_OWNERS_K else "", max(ages), pids[:8])


def _unclaim_fill_joins(arena, joined) -> None:
    """A fill never keeps a JOINED claim (status 1): it writes nothing into
    another writer's slot, so its open-writer mark is given back at once --
    before, it stayed and made the slot un-reapable for good. The stem is a
    miss for this read (a live writer is filling it)."""
    unclaim = getattr(arena, "unclaim", None)
    if callable(unclaim):
        unclaim([int(s) for _, s, _ in joined], [int(g) for _, _, g in joined])
    owners = _join_owner_text(arena, joined)   # after our own open mark went: the others
    _FILL_JOIN_N[0] += 1
    _FILL_JOIN_N[1] += len(joined)
    k = _FILL_JOIN_N[0]
    if k <= 16 or (k & (k - 1)) == 0:
        logger.info("L3-FILL JOINED n=%d stems=%d total=%d: a live writer holds the claim -- "
                    "unclaimed, a miss for this read%s", k, len(joined), _FILL_JOIN_N[1], owners)


#: L3FILL-JOINED (30.09.): the name prefix of the prefetch io threads
#: (``HiCacheController._start_prefetch_io_workers``: ``hicache-prefetch-io-<k>``)
PREFETCH_IO_THREAD_PREFIX = "hicache-prefetch-io"
_JOIN_WAIT_N = [0, 0, 0]   # waits, stems waited for, stems that completed in the wait


_ROOM_WAIT_N = [0]

#: SELF-EVICT: the stems of the read this io thread is filling right now
_FILL_CTX = threading.local()


class fill_protect_scope:
    """SELF-EVICT (NF h16 a2cfc77f76, P PP1, pdflip-10-86): while a
    read's fill runs, its own stems (the whole operation, every batch) are
    kept out of the fill's room eviction -- evicting page X of a read to load
    page Y of the same read is circular. ``FLLIPER_PDFLIP_L3FILL_PROTECT_READ=0``:
    off. Never raises."""

    def __init__(self, backend, operation):
        self.backend, self.operation = backend, operation
        self.prev = None

    def __enter__(self):
        self.prev = getattr(_FILL_CTX, "protect", None)
        stems = None
        try:
            if envs.FLLIPER_PDFLIP_L3FILL_PROTECT_READ.get():
                op = self.operation
                stems = getattr(op, "_pdflip_protect_stems", None)
                if stems is None:
                    from flliper.srt.managers.cache_controller import pdflip_suffixed_stems

                    stems = list(pdflip_suffixed_stems(self.backend, list(op.hash_value)))
                    op._pdflip_protect_stems = stems
        except Exception:  # noqa: BLE001 - no protection, the old eviction
            stems = None
        _FILL_CTX.protect = stems
        if stems:
            with _FILL_ACTIVE_LOCK:
                _FILL_ACTIVE[id(self)] = stems
        return self

    def __exit__(self, *exc):
        _FILL_CTX.protect = self.prev
        with _FILL_ACTIVE_LOCK:
            _FILL_ACTIVE.pop(id(self), None)
        return False


#: S24 SIBLING-EVICT (h16v5 1af79968a7, D, pdflip-2-54 / pdflip-0-25): the WAKE-PARALLEL prefetch io threads fill
#: concurrently. ``_FILL_CTX`` is thread-local, so the room eviction of one read (pdflip-0-25, need=259) kept only ITS
#: stems off the list and took the tail of the sibling read's kept chain (``ORDERED-EVICT victims=[pdflip-2-54:...
#: pages=162,lowest_page=1538]``) in the window between that sibling's fill COMPLETE and its reference -- the sibling
#: landed 1538 of 1700 on all three ranks (fill_none / arena_chain_recheck, one event). The stems of EVERY fill that
#: runs in this process are off every fill's eviction list while it runs. id(scope) -> stems.
_FILL_ACTIVE: dict = {}
_FILL_ACTIVE_LOCK = threading.Lock()


def fill_protected_stems() -> list:
    own = list(getattr(_FILL_CTX, "protect", None) or ())
    with _FILL_ACTIVE_LOCK:
        others = [st for stems in _FILL_ACTIVE.values() for st in stems]
    if not others:
        return own
    return list(dict.fromkeys(own + others))


_SELF_JOIN_N = [0, 0]


#: S23 (h16v4b 1018_013102, D): the slots a LIVE fill of THIS process holds, slot -> (generation, thread
#: ident). With WAKE-PARALLEL prefetch io workers (4 threads per rank, the hold reads of a wake share the P chain's prefix
#: stems) a claim held by our own pid is usually ANOTHER live io thread's claim, not the leftover of a dead call.
_FILL_LIVE: dict = {}
_FILL_LIVE_LOCK = threading.RLock()
_FILL_TL = threading.local()
#: formhp-l3stale-1102: occurrences of index entries without an object file (HiCacheFile._stat_stems)
_L3_STALE_SAID = [0]


def _arena_key(arena):
    """The register's arena part: the KV, Mamba and Draft arenas have overlapping slot numbers and small generations."""
    return str(getattr(arena, "path", None) or id(arena))


def _fill_live_note(arena, slots_gens) -> None:
    if not getattr(_FILL_TL, "active", False):
        return
    ident = threading.get_ident()
    ak = _arena_key(arena)
    with _FILL_LIVE_LOCK:
        for slot, gen in slots_gens:
            _FILL_LIVE[(ak, int(slot))] = (int(gen), ident)


def _fill_live_drop_thread() -> None:
    ident = threading.get_ident()
    with _FILL_LIVE_LOCK:
        for k in [k for k, (_g, t) in _FILL_LIVE.items() if t == ident]:
            _FILL_LIVE.pop(k, None)


def _held_by_other_live_thread(arena, slot: int, gen: int) -> bool:
    ent = _FILL_LIVE.get((_arena_key(arena), int(slot)))
    return ent is not None and ent[0] == int(gen) and ent[1] != threading.get_ident()


def own_host_write_on() -> bool:
    try:
        return bool(envs.FLLIPER_PDFLIP_L3FILL_OWN_HOST_WRITE.get())
    except Exception:  # noqa: BLE001 - no switch: on (the env default)
        return True


def _own_live_host_writes(arena, rows) -> set:
    """formhp-cacheback3-1111: the slots of ``rows`` (index, slot, generation) that THIS process claimed with the role host-write AND that a pool of this process
    still has in flight (``pool._pending``: the ack / failure / release event pops them): its own pending write, whose ack the copier delivers -- never a stalled
    foreign writer. No clock: while the entry stands the claim is protected, the pop (ack, failure, release) ends it at once; a writer that is lost without a pop is to
    be fixed at the copier, not by an age. Empty when the switch is off or the arena cannot say. Never raises."""
    info = getattr(arena, "claim_info", None)
    if not rows or not callable(info) or not own_host_write_on():
        return set()
    try:
        import os as _os

        me = _os.getpid()
        from flliper.srt.mem_cache.pool_host.arena_pool import own_pending_slots

        cand = [int(slot) for slot, gen, age_ms, pid, role, _open, _st in info([int(s) for _, s, _ in rows if int(s) >= 0])
                if int(pid) == me and int(role) == 2]
        # the EVENT, not the clock: only a claim a pool of this process still has IN FLIGHT (claimed, no ack, no failure / release popped it). An ack completes the
        # slot; a failure or a release pops it from the pool -- then nothing waits for it any more and the takeover is allowed as before (also the H54 partial claim
        # whose own half is acked and whose foreign half is missing, and a claim left by a previous boot's pid: no pool holds it).
        return own_pending_slots(arena, cand)
    except Exception:  # noqa: BLE001
        return set()


def _take_over_self_joins(arena, stems, joined, total_bytes: int):
    """SELF-JOIN (NF h16, P PP1, pdflip-10-86): a JOINED stem whose
    holder is THIS process (``claim_info`` pid == own pid) has no other reader
    to wait for -- PP1 sat 5001 ms in a JOIN-WAIT on 190 of its own claims
    (``holders=[1904/1ms/pid778/l3fill ...]``, pid778 = PP1) and PP0 waited
    on the same claims. The claim is taken over at once (quarantined at age 0,
    generation-safe: a late completion of the old claim is refused) and the
    stem claimed fresh, so this fill reads it NOW. Returns ``(fresh todo
    entries, the joins that stay)``. ``FLLIPER_PDFLIP_L3FILL_SELF_JOIN_TAKEOVER=0``:
    off."""
    if not joined:
        return [], joined
    try:
        if not envs.FLLIPER_PDFLIP_L3FILL_SELF_JOIN_TAKEOVER.get():
            return [], joined
    except Exception:  # noqa: BLE001
        return [], joined
    info = getattr(arena, "claim_info", None)
    q = getattr(arena, "quarantine_stale", None)
    if not callable(info) or not callable(q):
        return [], joined
    import os as _os

    me = _os.getpid()
    # S23: info + filter run under the register's lock; ``_fill_claim`` claims and registers under the same lock, so a
    # sibling thread's claim is never seen between its C claim and its registration
    with _FILL_LIVE_LOCK:
        try:
            pids = {int(t[0]): int(t[3]) for t in info([int(s) for _, s, _ in joined if int(s) >= 0])}
        except Exception:  # noqa: BLE001
            return [], joined
        own = [j for j in joined if int(j[1]) >= 0 and pids.get(int(j[1])) == me
               and not _held_by_other_live_thread(arena, int(j[1]), int(j[2]))]
    _hw_own = _own_live_host_writes(arena, own)
    if _hw_own:
        own = [j for j in own if int(j[1]) not in _hw_own]   # its own pending host write: the ack is coming, no takeover
        _n = _OWN_HW_SKIP_N[0] = _OWN_HW_SKIP_N[0] + 1
        if _n <= 16 or (_n & (_n - 1)) == 0:
            logger.info("L3-FILL OWN-HOST-WRITE n=%d site=self_join slots=%d (this process's own pending host write is not taken over: its ack completes it)", _n, len(_hw_own))
    if not own:
        return [], joined
    st = q([int(s) for _, s, _ in own], [int(g) for _, _, g in own], 0)
    taken = [own[k] for k, v in enumerate(st) if int(v) == 1]
    taken_i = {int(j[0]) for j in taken}
    fresh = []
    for (i, _s, _g), (slot, status, gen) in zip(
            taken, _fill_claim(arena, [stems[int(i)] for i, _s, _g in taken], int(total_bytes))):
        if int(status) == 0:
            fresh.append((int(i), int(slot), int(gen), stems[int(i)]))
        elif int(status) == 1:
            _unclaim_fill_joins(arena, [(int(i), int(slot), int(gen))])
            taken_i.discard(int(i))   # someone else holds it now: an ordinary join
    rest = [j for j in joined if int(j[0]) not in {f[0] for f in fresh}]
    _SELF_JOIN_N[0] += 1
    _SELF_JOIN_N[1] += len(fresh)
    k = _SELF_JOIN_N[0]
    if k <= 16 or (k & (k - 1)) == 0:
        logger.warning(
            "L3-FILL SELF-JOIN n=%d own=%d taken=%d reclaimed=%d total=%d pid=%d (this process "
            "holds the claims it joined: no other reader to wait for -- taken over and read now)",
            k, len(own), len(taken), len(fresh), _SELF_JOIN_N[1], me)
    return fresh, rest


def fill_room_wait_ms() -> int:
    """ROOM-WAIT: how long a prefetch io thread's fill may wait for arena room
    (0 on every other thread, and with FLLIPER_PDFLIP_L3FILL_ROOM_WAIT_MS=0)."""
    if not threading.current_thread().name.startswith(PREFETCH_IO_THREAD_PREFIX):
        return 0
    try:
        return max(0, int(envs.FLLIPER_PDFLIP_L3FILL_ROOM_WAIT_MS.get()))
    except Exception:  # noqa: BLE001 - no switch, no wait
        return 0


def fill_join_wait_ms(joined_stems: int = 0) -> int:
    """L3FILL-JOINED (2): how long this thread's fill may wait for a JOINED stem.

    Only a prefetch io thread waits. The KV path that reaches the fill runs
    there: ``prefetch_io_aux_func`` (thread ``hicache-prefetch-io-<k>``) ->
    ``_page_transfer`` -> ``page_get_func`` = ``_generic_page_get`` ->
    ``_arena_page_get`` -> ``arena_fill_from_disk(prefix=True)``. Every other
    caller -- the scheduler's own thread (admission, load-back), the flip
    legs, the decode, the write-behind -- gets 0 and keeps the immediate miss."""
    if not threading.current_thread().name.startswith(PREFETCH_IO_THREAD_PREFIX):
        return 0
    try:
        base = max(0, int(envs.FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_MS.get()))
    except Exception:  # noqa: BLE001 - no switch, no wait
        return 0
    if base <= 0:
        return 0
    try:  # STORE-SHORT: priced on the joined stems (see environ.py)
        per_page = max(0.0, float(envs.FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_PER_PAGE_MS.get()))
        cap = max(base, int(envs.FLLIPER_PDFLIP_L3FILL_JOIN_WAIT_MAX_MS.get()))
    except Exception:  # noqa: BLE001 - no pricing switch: the flat bound
        return base
    return int(min(cap, max(base, int(joined_stems) * per_page)))


def join_liveness_on() -> bool:
    """JOIN-LIVENESS (14.10.): the JOIN / ROOM waits follow the holder's
    progress instead of a fixed bound. 0 = the fixed bound."""
    try:
        return bool(envs.FLLIPER_PDFLIP_L3FILL_JOIN_LIVENESS.get())
    except Exception:  # noqa: BLE001 - no switch: the fixed bound
        return False


def join_noprogress_cap_ms() -> int:
    """JOIN-LIVENESS: the emergency brake -- a wait ends after this long even
    while its stems keep moving (``FLLIPER_PDFLIP_L3FILL_JOIN_CAP_S``, 60)."""
    try:
        return max(0, int(float(envs.FLLIPER_PDFLIP_L3FILL_JOIN_CAP_S.get()) * 1000.0))
    except Exception:  # noqa: BLE001
        return 60000


def _join_signature(arena, slots) -> dict:
    """slot -> claim generation (``claim_info``); empty when the arena cannot say."""
    info = getattr(arena, "claim_info", None)
    if not callable(info) or not slots:
        return {}
    try:
        return {int(t[0]): int(t[1]) for t in info([int(s) for s in slots])}
    except Exception:  # noqa: BLE001 - an instrument, never a gate
        return {}


def _join_ages(arena, slots) -> dict:
    """S23: slot -> ms since the claim's progress clock last moved (``claim_info``); empty when it cannot say."""
    info = getattr(arena, "claim_info", None)
    if not callable(info) or not slots:
        return {}
    try:
        return {int(t[0]): int(t[2]) for t in info([int(s) for s in slots])}
    except Exception:  # noqa: BLE001 - an instrument, never a gate
        return {}


def join_idle_ms() -> int:
    """JOIN-IDLE-1014: how long a JOIN wait sits without any move of its
    holders before the caller breaks the claims and reads itself (env
    FLLIPER_PDFLIP_L3FILL_JOIN_IDLE_MS, default 1000; 0 = the old bound
    max(wait, stale age))."""
    try:
        return max(0, int(os.environ.get("FLLIPER_PDFLIP_L3FILL_JOIN_IDLE_MS", "1000") or "1000"))
    except (TypeError, ValueError):
        return 1000


def _await_fill_joins(arena, stems, joined, wait_ms: int, vanished=None) -> dict:
    """L3FILL-JOINED (2): poll the JOINED stems until another writer's claim
    turns COMPLETE (same answer as claim status 2: complete, usable) or the
    wait is spent. Returns {index: slot} of those that completed.

    JOIN-LIVENESS (NF h16 a2cfc77f76, P, pdflip-10-86): the wait was
    a fixed bound. PP0 waited 5005 ms for 190 stems PP1 held
    (``holders=[1904/1ms/pid778/l3fill ...]``, pid778 = PP1, which itself sat
    in a 5-s JOIN-WAIT on the same claims); at 5 s PP1 reaped them stale and
    read them itself (``#1433 190 of 190``), PP0 had just given up, its batch
    missed (``ARENA-GET MISS find=(slot=1904,state=1)``), its read ended at
    65536, the told cut to 65280 and 26624 tokens were re-prefilled. Now the
    wait follows the holders: any of its stems completing, or a claim taken
    over / re-claimed (slot or generation moved), is progress and restarts the
    idle clock; the wait ends when nothing moved for ``max(bound, stale age)``
    -- the caller's stale reap (``FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S``) then
    breaks a stalled or dead holder's claim and reads the page itself -- or at
    the emergency cap (``FLLIPER_PDFLIP_L3FILL_JOIN_CAP_S``) however much moves.
    Fetching back beats recomputing. ``FLLIPER_PDFLIP_L3FILL_JOIN_LIVENESS=0``:
    the fixed bound."""
    find = getattr(arena, "find_slots", None)
    if not joined or wait_ms <= 0 or not callable(find):
        return {}
    pend = {int(i): stems[int(i)] for i, _s, _g in joined}
    done = {}
    t0 = time.perf_counter()
    live = join_liveness_on()
    _idle_ms = join_idle_ms() if (live and vanished is not None) else 0   # IN-FLIGHT keeps its bound
    idle_s = (_idle_ms if _idle_ms > 0 else max(int(wait_ms), fill_stale_claim_ms())) / 1000.0
    cap_s = max(idle_s, join_noprogress_cap_ms() / 1000.0)
    # JOIN-IDLE-1014 (NF h18 fe799c4d6e P, pdflip-0-2): a JOINED stem
    # that is no longer in the arena at all (its holder filled it and it was
    # evicted again, or the claim was freed) can never turn COMPLETE -- PP0
    # and PP1 polled 322 such stems for 5 s (``completed=0 still_claimed=322
    # moves=0``) and cut the read at 297 of 1440 pages. Absent twice in a row:
    # handed back to the caller (``vanished``), which claims and reads it.
    absent: dict = {}
    deadline = t0 + (cap_s if live else wait_ms / 1000.0)
    last_move = t0
    seen: dict = {}
    prev_age: dict = {}
    polls = moves = 0
    while pend:
        keys = list(pend)
        now_slots = {}
        for i, (slot, state) in zip(keys, find([pend[i] for i in keys])):
            if int(slot) >= 0 and int(state) == 2:
                done[i] = int(slot)
                pend.pop(i)
            elif vanished is not None and int(slot) < 0:
                absent[i] = absent.get(i, 0) + 1
                if absent[i] >= 2:
                    pend.pop(i)
                    vanished.append(i)
            else:
                absent.pop(i, None)
                now_slots[i] = int(slot)
        now = time.perf_counter()
        if live:
            moved = len(keys) != len(now_slots) and len(pend) < len(keys)
            if not moved and polls % 8 == 0:
                gens = _join_signature(arena, [s for s in now_slots.values() if s >= 0])
                sig = {i: (s, gens.get(s)) for i, s in now_slots.items()}
                moved = bool(seen) and any(seen.get(i) not in (None, v) for i, v in sig.items())
                seen = sig
                # S23: a reader that touches its claims while it reads (``arena.touch_progress``) moves the claim's
                # progress age DOWN; ages only grow otherwise. That is progress, the idle clock restarts.
                ages = _join_ages(arena, [s for s in now_slots.values() if s >= 0])
                if ages:
                    moved = moved or any(a < prev_age.get(sl, 1 << 62) - 2 for sl, a in ages.items())
                    prev_age = ages
            if moved:
                last_move = now
                moves += 1
        polls += 1
        if not pend or now >= deadline:
            break
        if live and now - last_move >= idle_s:
            break
        time.sleep(0.005)
    _JOIN_WAIT_N[0] += 1
    _JOIN_WAIT_N[1] += len(joined)
    _JOIN_WAIT_N[2] += len(done)
    k = _JOIN_WAIT_N[0]
    _van = len(vanished) if vanished is not None else 0
    if k <= 16 or (k & (k - 1)) == 0 or pend or _van:
        # JOIN-IDLE-1014: a wait that ends with claims left names their holders
        # (slot/age/pid/role/generation/open writers) -- read at the metal
        _holders = ""
        if pend:
            try:
                _rows = [(i, s_, g_) for i, s_, g_ in joined if int(i) in pend]
                _holders = _join_owner_text(arena, _rows)
            except Exception:  # noqa: BLE001 - an instrument never raises
                _holders = ""
        logger.info("L3-FILL JOIN-WAIT n=%d stems=%d completed=%d still_claimed=%d vanished=%d "
                    "waited_ms=%.0f bound_ms=%d liveness=%d moves=%d idle_ms=%.0f idle_bound_ms=%.0f "
                    "(a JOINED stem another writer completed inside the wait is read from L2 instead "
                    "of ending the prefix; the wait follows the holder's progress, a stalled holder "
                    "is reaped by the caller, a vanished stem is claimed and read) totals=%d/%d%s",
                    k, len(joined), len(done), len(pend), _van, (time.perf_counter() - t0) * 1000.0,
                    int(wait_ms), int(live), moves, (time.perf_counter() - last_move) * 1000.0,
                    idle_s * 1000.0, _JOIN_WAIT_N[2], _JOIN_WAIT_N[1], _holders)
    return done


def _finish_fill_joins(arena, stems, cand, out, joined, wait_ms: int, prefix: bool) -> None:
    """L3FILL-JOIN (27B z30y14) on the NF form: the bounded wait for the
    JOINED stems, run after the fill read and completed its own claims, then
    the prefix answer. A stem whose holder completed inside the wait is read
    from L2; the first stem still missing ends the prefix. This fill's own
    pages past that stem are already COMPLETE and stay in the L2,
    unreferenced -- another follower may be waiting for exactly those (freeing
    them was the other half of the divergence); only the answer is None."""
    if prefix:
        # only the joins before the first miss that no wait can resolve matter
        _pend = {int(j[0]) for j in joined}
        _gap = next((i for i, _st in cand if out[i] is None and i not in _pend), len(out))
        joined = [j for j in joined if int(j[0]) < _gap]
    for i, s_ in _await_fill_joins(arena, stems, joined, wait_ms).items():
        out[i] = s_
    if prefix:
        _stop = next((i for i, _st in cand if out[i] is None), len(out))
        for i, _st in cand:
            if i > _stop:
                out[i] = None


_STALE_REAP_N = [0, 0]   # reaps, stems re-claimed
_OWN_HW_SKIP_N = [0]   # formhp-cacheback3-1111: takeovers skipped for an own pending host write
_LATE_COMPLETE_N = [0, 0]   # lines, slots whose late completion was refused
#: quarantined slots whose old writer never resolved are freed after this many
#: stale bounds (the writer is gone for good)
QUARANTINE_BACKSTOP_FACTOR = 12


def fill_stale_claim_ms() -> int:
    try:
        return max(0, int(float(envs.FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S.get()) * 1000.0))
    except Exception:  # noqa: BLE001 - no switch, no reap
        return 0


def _reap_stale_live_joins(arena, stems, joined, total_bytes: int, min_ms_override=None,
                           out=None, verdicts=None) -> list:
    """L3FILL-JOINED (3): the JOINED stems whose holder delivered no byte for
    ``FLLIPER_PDFLIP_L3FILL_STALE_CLAIM_S`` are taken from their keys (quarantine,
    generation-safe) and claimed fresh by this fill. Returns the new todo
    entries (index, slot, generation, stem) -- read from disk like any fresh
    claim. y4a ep36: 29 such stems ended a 1070-page prefix read at 146."""
    min_ms = fill_stale_claim_ms()
    if min_ms_override is not None and min_ms > 0:
        # JOIN-IDLE-1014: the join wait saw no move of these holders for its
        # idle bound -- that bound, not the stale age, breaks the claims
        min_ms = max(1, min(min_ms, int(min_ms_override)))
    q = getattr(arena, "quarantine_stale", None)
    if not joined or min_ms <= 0 or not callable(q):
        return []
    try:
        arena.quarantine_sweep(min_ms * QUARANTINE_BACKSTOP_FACTOR)
    except Exception:  # noqa: BLE001 - the sweep is housekeeping
        pass
    _hw_own = _own_live_host_writes(arena, joined)
    _all = joined
    if _hw_own:
        joined = [j for j in joined if int(j[1]) not in _hw_own]   # formhp-cacheback3-1111: its own pending host write is not a stalled writer
        _n = _OWN_HW_SKIP_N[0] = _OWN_HW_SKIP_N[0] + 1
        if _n <= 16 or (_n & (_n - 1)) == 0:
            logger.info("L3-FILL OWN-HOST-WRITE n=%d site=stale_reap slots=%d (this process's own pending host write is not reaped)", _n, len(_hw_own))
        if not joined:
            if verdicts is not None:
                verdicts.extend(_VERDICT_OWN_PENDING for _ in _all)   # A4: one verdict per input row, the JOIN-HELD line aligns them with the held rows
            return []
    owners = _join_owner_text(arena, joined)
    st = q([int(s) for _, s, _ in joined], [int(g) for _, _, g in joined], min_ms)
    if verdicts is not None:
        # H54: the JOIN-HELD line names them. A4 (review of P): ONE verdict per input row, in the input's order -- a row the own-write skip took out of the
        # query gets the own_pending verdict, so len(verdicts) == len(input) and the line keeps its verdicts.
        _it = iter(int(v) for v in st)
        verdicts.extend(_VERDICT_OWN_PENDING if int(j[1]) in _hw_own else next(_it) for j in _all)
    reaped = [joined[k] for k, v in enumerate(st) if int(v) == 1]
    if min_ms_override is not None:
        # JOIN-IDLE-1014: status 2 = the joined claim's generation moved or it
        # is no longer CLAIMED (filled and evicted, freed): nothing to break,
        # the stem is claimed again below (COMPLETE meanwhile -> read from L2)
        reaped += [joined[k] for k, v in enumerate(st) if int(v) == 2]
    if not reaped:
        return []
    fresh = []
    for (i, _s, _g), (slot, status, gen) in zip(
            reaped, _fill_claim(arena, [stems[int(i)] for i, _s, _g in reaped], int(total_bytes))):
        if int(status) == 0:
            fresh.append((int(i), int(slot), int(gen), stems[int(i)]))
        elif int(status) == 2 and out is not None:
            out[int(i)] = int(slot)
        elif int(status) == 1:
            _unclaim_fill_joins(arena, [(int(i), int(slot), int(gen))])
    _STALE_REAP_N[0] += 1
    _STALE_REAP_N[1] += len(fresh)
    k = _STALE_REAP_N[0]
    if k <= 16 or (k & (k - 1)) == 0:
        logger.warning(
            "L3-FILL STALE-CLAIM-REAP n=%d stems=%d reaped=%d reclaimed=%d total=%d bound_ms=%d%s "
            "(a claim with a live writer and no byte for the bound was quarantined from its key "
            "-- generation kept, a late completion of the old writer is refused by name; the "
            "stem is read from disk into a fresh slot)",
            k, len(joined), len(reaped), len(fresh), _STALE_REAP_N[1], min_ms, owners)
    return fresh


_JOIN_HELD_N = [0]
_HOST_WRITE_TAKEOVER_N = [0, 0, 0]   # lines, stems taken over, stems re-joined
#: H54: the quarantine_stale verdicts by name (arena.c)
_VERDICT_OWN_PENDING = 4   # not a quarantine answer: the row was left out of the query (this process's own pending host write)
_QUARANTINE_WHY = {0: "young", 1: "taken", 2: "moved", 3: "referenced", _VERDICT_OWN_PENDING: "own_pending"}
JOIN_HELD_K = 8


def _join_held_text(arena, rows, verdicts=None) -> str:
    """H54 PARK-JOIN 1015 (instrument): per held join slot
    ``slot/g<gen>/<role>/pid<pid>/tag=<owner>/refs=<n>/merged=<tags>/joined=<tags>/open<n>/cov=<covered>of<total>/<age>ms``
    for the first ``JOIN_HELD_K``, plus the counts over all held slots of
    references > 0, open writers > 0, role host-write and -- given the reap's
    ``quarantine_stale`` answers -- each verdict by name. The two readings of
    h54 (a writer's node references the partial claim / late extents keep it
    young) are told apart by ``refs`` and ``age``; the missing writer by
    ``merged`` against the group's tags (P r -> P<r>, D r -> D<r>). Never
    raises, decides nothing."""
    census = getattr(arena, "claim_census", None)
    refs_fn = getattr(arena, "slot_refs", None)
    if not callable(census) or not rows:
        return ""
    try:
        from flliper.srt.mem_cache.storage.file.hicache_arena import CLAIM_ROLES, writer_tags_text

        slots = [int(s) for _, s, _ in rows]
        cen = census(slots)
        refs = list(refs_fn(slots)) if callable(refs_fn) else [-1] * len(slots)
    except Exception:  # noqa: BLE001 - an instrument never raises
        return ""
    parts = []
    for c, r in list(zip(cen, refs))[:JOIN_HELD_K]:
        parts.append("%d/g%d/%s/pid%d/tag=%s/refs=%d/merged=%s/joined=%s/open%d/cov=%dof%d/%dms" % (
            c["slot"], c["gen"], CLAIM_ROLES.get(c["role"], str(c["role"])), c["pid"],
            writer_tags_text(1 << (c["owner_tag"] & 31)), int(r), writer_tags_text(c["merged"]),
            writer_tags_text(c["joined"]), c["open"], c["covered"], c["total"], c["age_ms"]))
    by_v = {}
    for v in (verdicts or ()):
        k = _QUARANTINE_WHY.get(int(v), str(int(v)))
        by_v[k] = by_v.get(k, 0) + 1
    return " held=%d referenced=%d open=%d host_write=%d verdicts=%s slots=[%s%s]" % (
        len(cen), sum(1 for r in refs if int(r) > 0), sum(1 for c in cen if c["open"] > 0),
        sum(1 for c in cen if c["role"] == 2),
        ",".join("%s:%d" % kv for kv in sorted(by_v.items())) or "-",
        " ".join(parts), " ..." if len(cen) > JOIN_HELD_K else "")


def _note_join_held(arena, rows, verdicts, phase: str) -> None:
    """H54: one ``L3-FILL JOIN-HELD`` line per join wait that ends with claims
    left (not rate limited -- the event is the h54 class). Switch
    ``FLLIPER_PDFLIP_L3FILL_JOIN_HELD_LOG`` (default on)."""
    try:
        if not rows or not envs.FLLIPER_PDFLIP_L3FILL_JOIN_HELD_LOG.get():
            return
    except Exception:  # noqa: BLE001
        return
    _JOIN_HELD_N[0] += 1
    logger.warning("L3-FILL JOIN-HELD n=%d phase=%s pid=%d stems=%d%s (H54: the claims a join wait left "
                   "behind -- refs > 0 = a writer's node references the partial claim, a young age = "
                   "extents still trickle in; merged names the writers that wrote)",
                   _JOIN_HELD_N[0], phase, os.getpid(), len(rows), _join_held_text(arena, rows, verdicts))


def host_write_takeover_on() -> bool:
    try:
        return bool(envs.FLLIPER_PDFLIP_L3FILL_HOST_WRITE_TAKEOVER.get())
    except Exception:  # noqa: BLE001 - no switch: on (the env default)
        return True


def _take_over_host_write_joins(arena, stems, joined, total_bytes: int, out, rejoined) -> list:
    """H54 PARK-JOIN 1015: the JOINED stems the join wait and the stale reap
    left -- every one is on disk (the fill only claims what L3 holds) -- whose
    holder is a HOST-WRITE claim are taken from their keys regardless of
    references and byte progress (``quarantine_host_write``) and claimed fresh
    by this fill, which reads the canonical page from L3. A host-write claim
    that did not complete inside the wait is either missing a writer for good
    (one rank refused / dropped its backup, a dormant group -- each merged
    writer references the partial slot, so ``quarantine_stale`` refuses it for
    ever) or slower than the disk; either way L3 has the bytes now.
    A stem a peer stage took over first (status 2 here, its fresh claim then
    JOINED) is appended to ``rejoined`` for one more bounded wait -- a peer's
    fresh L3 fill completes in milliseconds -- instead of ending this stage's
    prefix. Returns the fresh todo entries (index, slot, generation, stem).
    Arena integrity, not a rank decision: the read depth stays the group's
    told; the old slot is never freed while referenced or written."""
    if not joined or not host_write_takeover_on():
        return []
    q = getattr(arena, "quarantine_host_write", None)
    if not callable(q):
        return []
    _hw_own = _own_live_host_writes(arena, joined)
    if _hw_own:
        joined = [j for j in joined if int(j[1]) not in _hw_own]   # formhp-cacheback3-1111: its own pending host write: the ack completes it
        _n = _OWN_HW_SKIP_N[0] = _OWN_HW_SKIP_N[0] + 1
        if _n <= 16 or (_n & (_n - 1)) == 0:
            logger.info("L3-FILL OWN-HOST-WRITE n=%d site=host_write_takeover slots=%d (this process's own pending host write is not taken over)", _n, len(_hw_own))
        if not joined:
            return []
    try:
        st = q([int(s) for _, s, _ in joined], [int(g) for _, _, g in joined])
    except Exception:  # noqa: BLE001 - no take-over, the old cut
        return []
    taken = [joined[k] for k, v in enumerate(st) if int(v) in (1, 2)]
    if not taken:
        return []
    fresh = []
    n_rejoin = 0
    for (i, _s, _g), (slot, status, gen) in zip(
            taken, _fill_claim(arena, [stems[int(i)] for i, _s, _g in taken], int(total_bytes))):
        if int(status) == 0:
            fresh.append((int(i), int(slot), int(gen), stems[int(i)]))
        elif int(status) == 2:
            out[int(i)] = int(slot)
        elif int(status) == 1:
            _unclaim_fill_joins(arena, [(int(i), int(slot), int(gen))])
            rejoined.append((int(i), int(slot), int(gen)))
            n_rejoin += 1
    _HOST_WRITE_TAKEOVER_N[0] += 1
    _HOST_WRITE_TAKEOVER_N[1] += sum(1 for v in st if int(v) == 1)
    _HOST_WRITE_TAKEOVER_N[2] += n_rejoin
    logger.warning(
        "L3-FILL HOST-WRITE-TAKEOVER n=%d stems=%d taken=%d moved=%d not_host_write=%d reclaimed=%d "
        "rejoined=%d totals=%d/%d pid=%d (H54: a host-write claim that did not complete inside the join "
        "wait was taken from its key whatever its references and byte progress -- the old slot stays "
        "quarantined while referenced or written, a late completion of its writers answers 6; the "
        "page is read from L3 into a fresh slot)",
        _HOST_WRITE_TAKEOVER_N[0], len(joined), sum(1 for v in st if int(v) == 1),
        sum(1 for v in st if int(v) == 2), sum(1 for v in st if int(v) == 4), len(fresh), n_rejoin,
        _HOST_WRITE_TAKEOVER_N[1], _HOST_WRITE_TAKEOVER_N[2], os.getpid())
    return fresh


def _note_late_complete(slots, statuses) -> None:
    """L3FILL-JOINED (3): a fill's completion the arena refused because its
    slot was reaped (6) or recycled (3) under it -- named, never freed again
    (the slot may already be the stem's or another stem's new home)."""
    _LATE_COMPLETE_N[0] += 1
    _LATE_COMPLETE_N[1] += len(slots)
    k = _LATE_COMPLETE_N[0]
    if k <= 16 or (k & (k - 1)) == 0:
        logger.warning("L3-FILL LATE-COMPLETE REFUSED n=%d slots=%s statuses=%s total=%d (6 = the "
                       "claim was reaped as stale while this fill read it, 3 = recycled; the bytes "
                       "are discarded, the slot is not freed by this writer)",
                       k, list(slots)[:4], sorted(set(int(x) for x in statuses)), _LATE_COMPLETE_N[1])


def _read_depth_fill_reasons(stems, on_disk, out, joined, still_full, being_written, stats,
                             gap) -> None:
    """READ-DEPTH 1014 (C5): why the fill gave no slot for a stem -- recorded
    on this thread for ``_arena_page_get``'s ``PDFLIP-READ-DEPTH`` line (the
    ``L3-FILL`` lines themselves are rate limited per process). An instrument:
    never raises, decides nothing."""
    try:
        from flliper.srt.pdflip import read_depth as _rd

        _rd.fill_reasons_reset()
        # S24: a slot the fill landed but whose reference was refused (evicted between COMPLETE and REF) -- named,
        # not the nameless fill_none (first reason of an index wins)
        for i in getattr(out, "refused_at", ()) or ():
            if out[int(i)] is None:
                _rd.fill_reason(int(i), _rd.FILL_EVICTED_BEFORE_REF)
        for i, why in (stats.get("why") or {}).items():
            if out[int(i)] is None:
                _rd.fill_reason(int(i), why)
        for j in joined or ():
            if out[int(j[0])] is None:
                _rd.fill_reason(int(j[0]), _rd.JOIN_UNFINISHED)
        for f in still_full or ():
            if out[int(f[0])] is None:
                _rd.fill_reason(int(f[0]), _rd.ARENA_FULL)
        for i in being_written or ():
            if out[int(i)] is None:
                _rd.fill_reason(int(i), _rd.INFLIGHT_UNFINISHED)
        if gap is not None and int(gap) < len(stems) and out[int(gap)] is None:
            _rd.fill_reason(int(gap), _rd.NOT_ON_DISK)
        elif gap is None:
            for i, st in enumerate(stems):
                if out[i] is None and st not in on_disk:
                    _rd.fill_reason(i, _rd.NOT_ON_DISK)
    except Exception:  # noqa: BLE001 - an instrument never breaks a fill
        pass


def _fill_claim(arena, stems, total_bytes: int):
    """The fill's claims, stamped with the l3fill role (L3FILL-JOINED); a
    hermetic fake arena without the keyword claims as before."""
    from flliper.srt.mem_cache.storage.file.hicache_arena import ROLE_L3FILL

    with _FILL_LIVE_LOCK:      # S23: claim and registration are one step for the SELF-JOIN check
        try:
            res = arena.claim_slots(stems, [int(total_bytes)] * len(stems), role=ROLE_L3FILL)
        except TypeError:
            res = arena.claim_slots(stems, [int(total_bytes)] * len(stems))
        try:
            _fill_live_note(arena, [(r[0], r[2]) for r in res if int(r[1]) == 0])
        except Exception:  # noqa: BLE001 - the guard's register never breaks a claim
            pass
    return res


#: HICACHE-DRAFT-TIER (see environ.py): the one
#: rank-side reader of the switch. Measured reason (boot weg2xsn420, the P
#: side without a draft producer): the draft arena (720896 slots x 10240 B =
#: 7.76 GiB) was pre-pinned on P-PP2 (14.2 s) and every D rank (17.4 s) and
#: carried nothing -- 30 of 30 D requests draft_pages=0, 'draft L3 READ'
#: >= 276728 pages asked, 0 hits.
HICACHE_DRAFT_TIER_ENV = "FLLIPER_PDFLIP_HICACHE_DRAFT_TIER"


def hicache_draft_tier_off() -> bool:
    """True when this rank's draft gets no HiCache space (``off``); unset,
    ``auto`` and ``on`` keep the draft tier as before (a rank cannot resolve
    ``auto`` -- group D does not know P's form; the launcher does)."""
    from flliper.srt.environ import envs

    return str(envs.FLLIPER_PDFLIP_HICACHE_DRAFT_TIER.get() or "").strip().lower() == "off"


def hicache_draft_tier_off_line(*, where: str) -> str:
    """The one rank-side line naming the form (never silent)."""
    return (
        f"PDFLIP HICACHE-DRAFT-TIER off ({HICACHE_DRAFT_TIER_ENV}=off) at {where}: the "
        "draft gets no HiCache space -- no draft host pool, no draft arena, no draft "
        "write-back, no draft lookup/read at a restore or at admission; D builds its "
        "draft context cold (#993 zeros + 1 bootstrap round)"
    )


# Max pages per batched storage IO call.
# Task #3 (17.09.): the per-call overhead of `_page_transfer`'s batches
# (ctypes marshalling of the stems, one find_slots + ref_slots + resolve
# per call) was 2048 calls for a 262k-page re-admission on xsn246. The
# upstream default stays 128; the arena form raises it through the env
# (FLLIPER_HICACHE_STORAGE_BATCH). Termination still lands at a batch
# boundary -- a larger batch is a coarser stop, never a wrong one.
STORAGE_BATCH_SIZE = int(os.environ.get("FLLIPER_HICACHE_STORAGE_BATCH", "128") or 128)


#: H88-D: the W4A8 switch, as H88-E registers it (flag ``--moe-act-int8 on|off`` ->
#: ``server_args.moe_act_int8``; env ``FLLIPER_MOE_ACT_INT8``). Read DEFENSIVELY
#: (an attribute that does not exist yet is "off") and with the RUNTIME's own
#: spelling rules (``pdflip.moe_act_switch``, shared with the launcher identity).
MOE_ACT_INT8_ENV = _moe_act_switch.MOE_ACT_INT8_ENV


def moe_act_int8_active(server_args: Any) -> bool:
    return _moe_act_switch.flag_value_on(
        getattr(server_args, "moe_act_int8", None)
    ) or _moe_act_switch.env_value_on(os.environ.get(MOE_ACT_INT8_ENV))


def compute_model_identity_hash(
    server_args: Any, *, include_parallel_vectors: bool = True
) -> str:
    """Compute a short hash that uniquely identifies the model and KV layout.

    Storage page hashes cover token ids only, and the storage key suffix covers
    served_model_name plus parallel geometry. Neither includes the model
    identity (weights revision) or the KV byte format (dtype, quantization,
    kv_cache_dtype). Entries in a persistent storage tier outlive the server
    process, so a later run that shares the served_model_name and storage
    location but differs in e.g. --kv-cache-dtype would silently read pages
    written in another byte format. Incorporating this hash into the key
    suffix turns that silent wrong hit into a clean miss.

    Matches the recipe of upstream PR #24794 so keys converge with stock
    flliper once it lands; the two uneven-TP vectors below are fork-only and
    enter the string only when they are set, so an even-TP key is
    byte-identical to the upstream recipe.
    """
    # Every part is str()-coerced. ``dtype`` and ``kv_cache_dtype`` always
    # were; ``revision`` and ``quantization`` were not, which left the
    # function able to raise TypeError in "|".join for any server_args whose
    # fields are not already strings. That was latent while the only callers
    # ran late with a fully-resolved ServerArgs; added a call on the PD
    # REGISTRATION path, where it became reachable. Coercion is byte-identical
    # for real inputs -- str() of a str is itself, and None still becomes ""
    # through the `or` -- so no persisted HiCache key moves.
    identity_parts = [
        os.path.normpath(str(server_args.model_path)) if server_args.model_path else "",
        str(server_args.revision or ""),
        str(server_args.dtype or "auto").lower(),
        str(server_args.quantization or ""),
        kv_identity_dtype(server_args),  # formhp-kvdtype-1105: base dtype + format tag (int8_g64 -> fp8_e4m3+int8g64, as the env-era stores)
    ]
    # (audit, finding A3-2): under this fork's uneven TP,
    # tp_rank/tp_size in the key suffix do NOT determine a rank's kv-head
    # count -- `--rank-tp-ratio 13,6,6` and an even split are both
    # (tp_rank=0, tp_size=3) with different bytes per stored page, and page
    # hashes cover token ids only. The sibling fingerprint in
    # managers/kv_session_spill_destination.py already treats these vectors as
    # key-relevant for exactly this reason.
    #
    # APPENDED ONLY WHEN SET, so an even-TP deployment keeps the pages it has
    # already persisted: re-keying every rig to fix a case that cannot occur
    # there would be a cost with no benefit. Same convention
    # uneven_perf.measured_kv_budget_fingerprint_fields uses for pp_size.
    #
    # ``include_parallel_vectors=False`` drops this tail, and the distinction
    # is the whole reason the flag exists (guard 1). These vectors
    # belong in a STORAGE KEY, where a page's bytes depend on the writing
    # rank's kv-head count, so two differently-split servers must not read
    # each other's pages. They do NOT belong in a PD HANDSHAKE, which asks a
    # different question -- "are these two servers serving the same model?" --
    # and where differing parallelism between the arms is EXPECTED and
    # supported: TransportIdentity.COMPARED deliberately omits tp_size and
    # pp_size, and the token-axis difference is handled by ``owned_ordinals``
    # (disaggregation/base/conn.py). Comparing the vectors there would refuse
    # a Route A pair (PP prefill + TP decode) that the engine transfers
    # correctly. Same recipe, one function, two honest questions.
    if include_parallel_vectors:
        for name in ("rank_tp_ratio", "rank_kv_ratio"):
            value = getattr(server_args, name, None)
            if value:
                identity_parts.append(f"{name}={value}")
    # H88-D (D4): W4A8 experts (``--moe-act-int8 on`` / ``FLLIPER_MOE_ACT_INT8``).
    # Activations are rounded to int8 before the expert GEMM, so the KV bytes of
    # a page differ while its token-id key does not: another identity, ONLY while
    # the switch is on (off: nothing appended, key byte-identical). After the
    # vectors, outside the ``include_parallel_vectors`` gate: "same weights
    # math?" is asked by the PD handshake and the L3 rank identity too. The value
    # "int8;s16" (``moe_act_switch.IDENTITY_VALUE``, ONE constant with launcher field
    # ``moe_act``) names the scale encoding too; old "moe_act=int8" = other identity.
    if moe_act_int8_active(server_args):
        identity_parts.append(f"moe_act={_moe_act_switch.IDENTITY_VALUE}")
    identity_str = "|".join(identity_parts)
    return hashlib.sha256(identity_str.encode()).hexdigest()[:16]


def l3_rank_identity(server_args: Any) -> dict:
    """L3P N3/N4: a rank's identity of the persistent L3 store. The key's
    identity hash WITHOUT the uneven-TP vectors (those are in every key; a
    ratio change is a clean miss), the effective model override string
    (rope_scaling / YaRN changes page bytes, not keys) and a stat fingerprint
    of the weight files (a checkpoint swapped in place)."""
    model = str(getattr(server_args, "model_path", "") or "")
    real = os.path.realpath(model) if model else ""
    rows = []
    try:
        if real and os.path.isfile(real):
            st = os.stat(real)
            rows.append((os.path.basename(real), st.st_size, st.st_mtime_ns))
        elif real:
            with os.scandir(real) as it:
                for e in it:
                    if e.name.endswith((".safetensors", ".gguf", ".bin", ".pt", ".pth")) and e.is_file():
                        st = e.stat()
                        rows.append((e.name, st.st_size, st.st_mtime_ns))
    except OSError:
        rows = []
    if rows:
        from flliper.srt.layers.moe.gguf_layout import experts_files

        rows += experts_files(model)       # (as the launcher's ``l3_weights_fingerprint``: the two are the same words over the same files)
    rows.sort()
    ovr = str(getattr(server_args, "json_model_override_args", "") or "")
    return {
        "model_identity": compute_model_identity_hash(server_args, include_parallel_vectors=False),
        "override_sha": hashlib.sha1(ovr.encode()).hexdigest()[:16] if ovr and ovr != "{}" else "",
        "weights_fp": hashlib.sha1(repr(rows).encode()).hexdigest() if rows else "",
    }


#: L3-FORMAT (N2, 01.10.): the generation of the persisted BYTE LAYOUT -- the
#: canonical KV page (cells, K/V order, page size) and the mamba blob
#: (temporal-then-conv, layer-major, the conv sub-block cut of
#: hicache_migrate.conv_extents). Bump it in the commit that changes either
#: layout: the next boot then refuses the old store by name (W165 format)
#: instead of reading old bytes as new ones. Deliberately NOT an image rev --
#: an image that does not touch the layout keeps the store.
L3_FORMAT_GENERATION = 1


def _model_cfg_value(server_args: Any, name: str) -> str:
    """``name`` from the model's config.json (top level, then text_config);
    '' when absent or unreadable."""
    try:
        model = str(getattr(server_args, "model_path", "") or "")
        path = os.path.join(model, "config.json") if os.path.isdir(model) else ""
        if not path or not os.path.isfile(path):
            return ""
        with open(path) as f:
            cfg = json.load(f)
        for d in (cfg, cfg.get("text_config") or {}):
            if isinstance(d, dict) and d.get(name) is not None:
                return str(d[name])
    except (OSError, ValueError):
        return ""
    return ""


def l3_rank_format(server_args: Any) -> dict:
    """L3-FORMAT: what the persisted bytes MEAN, shared by every group of a
    store (P writes what D reads): the layout generation, the KV cell dtype
    and page size, the recurrent-state dtype (resolved from the model config
    when the flag is unset) and the model dtype (the conv state's). Group
    specifics that do not change the stored bytes (ReplaySSM, uneven ratios
    -- the ratios are in every key) are left out."""
    ssm = str(getattr(server_args, "mamba_ssm_dtype", "") or "") or _model_cfg_value(server_args, "mamba_ssm_dtype")
    return {
        "format_gen": int(L3_FORMAT_GENERATION),
        "kv_cache_dtype": kv_identity_dtype(server_args),  # formhp-kvdtype-1105: one source with the rank identity hash
        "page_size": int(getattr(server_args, "page_size", 1) or 1),
        "mamba_ssm_dtype": (ssm or "auto").lower(),
        "dtype": str(getattr(server_args, "dtype", "") or "auto").lower(),
    }


@dataclass
class HiCacheStorageConfig:
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    attn_cp_rank: int
    attn_cp_size: int
    is_mla_model: bool
    enable_storage_metrics: bool
    is_page_first_layout: bool
    model_name: Optional[str]
    # Hash over (model_path, revision, dtype, quantization, kv_cache_dtype),
    # see compute_model_identity_hash(). None keeps legacy key layout.
    model_identity_hash: Optional[str] = None
    # L3P N3/N4: what a PERSISTENT store is for, as this rank resolved it
    # (see l3_rank_identity). None outside the Weg-2 persistent store.
    l3_rank_identity: Optional[dict] = None
    tp_lcm_size: Optional[int] = None
    should_split_heads: bool = False
    extra_config: Optional[dict] = None
    # `--hicache-host-role`. Carried here rather than re-derived because
    # a backend has to know whether it is the RETENTION tier: under 'staging'
    # the pinned host tier in front of it is deliberately small, so an
    # unbounded backend is no longer a cache that merely grows -- it is the
    # only copy, growing without a bound. Defaulted, so every other
    # construction site and the whole retention path are unchanged.
    host_role: str = "retention"
    # Weighted uneven-DCP owner mode (task #60): KV pages are token-sharded
    # with FULL replicated kv-heads, so a KV page's bytes are complete on its
    # owner rank and rank-independent. KV page keys drop the _{tp_rank}_{tp_size}
    # suffix (one shared file per page, written only by its backup-time owner,
    # readable by every rank), while component pools (mamba/SWA: genuinely
    # per-rank shards) keep the rank suffix.
    dcp_owner_mode: bool = False
    # Whole-page protocol: this rank's slot window in the canonical page
    # (mem_cache/canonical_page_store.py). Set only when the geometry-neutral
    # format is active; None keeps every key and every byte exactly as before.
    #
    # When set, a KV page is full width (every attention layer of one token) and
    # each stage deposits its own slots at their GLOBAL offset, so the bytes stop
    # depending on the PP cut and the key drops the _{pp_size}_{pp_rank} suffix
    # as well -- the same argument dcp_owner_mode above already made on the token
    # axis. The key then carries content alone: model identity and token hash.
    canonical_kv_page: Optional[CanonicalPageWindow] = None
    # Slice 2: this rank's window in the canonical {hash}.mamba blob, on
    # the same protocol. Required whenever the model HAS GDN/mamba layers and
    # the canonical page is active, because a KV-only prefix is worth nothing:
    # batch_exists_v2 takes the MINIMUM across pools and the mamba pool is
    # registered TRAILING_PAGES, so a missing blob truncates the whole KV
    # prefix to zero (test_mamba_gates_the_hit_706.py), and the device-side
    # MambaRadixCache match advances only at nodes that carry mamba state.
    canonical_mamba_blob: Optional[CanonicalExtentWindow] = None
    #: draft KV across the flip: this rank's head window in the whole
    #: canonical draft page (``canonical_page_store.build_draft_window``).
    #: Installed late, from ``HiCacheController._maybe_register_draft_with_
    #: storage``, because the draft pool binds after the storage config is
    #: built; None keeps every draft key byte-identical to today.
    canonical_draft_page: Optional[CanonicalExtentWindow] = None
    #: 23.09. (fnFL2x54): this rank's layer window in the whole
    #: canonical QSA index page (``qsa_pool_host.build_qsa_index_window``).
    #: None keeps ``{hash}.qsa_indexer`` a per-rank key -- which under PP=3
    #: means three stages overwriting one another, so the window is REQUIRED
    #: wherever the sidecar pool is registered.
    canonical_qsa_page: Optional[CanonicalExtentWindow] = None
    #: S4b (F14): ``(page_size, S, lo, hi)`` of this rank's token-owner
    #: range when the owner mode runs on PAGED pools (the token cut, page 64):
    #: a page is then written by every owner, each its own token rows
    #: (``canonical_page_store.owner_row_window``). None keeps the page-1
    #: owner form (whole pages, one owner each) and every other path as is.
    canonical_kv_owner_rows: Optional[tuple] = None
    #: L3-FORMAT (N2): the byte-layout record of the persistent store, shared
    #: by all groups (see l3_rank_format). None checks nothing. Last field:
    #: no positional constructor moves.
    l3_rank_format: Optional[dict] = None


@dataclass
class HiCacheStorageExtraInfo:
    prefix_keys: Optional[List[str]] = None
    extra_info: Optional[dict] = None


@dataclass(frozen=True)
class PrefetchTimeoutConfig:
    """Knobs for the linear prefetch-timeout policy used by HiCache."""

    # re-pricing (2026-09-01). The old 0.1 s/KiToken with max 30 s
    # was priced for small prefixes; a 13-16k-token cutover re-admission under
    # page_size=1 measures ~0.32 s/KiToken best case from the live store
    # (12556 tok in ~4 s, trainA log:66678/66823) with 40-52k draft
    # miss-fetches competing. 1.0 s/KiToken carries ~3x headroom; max 60 s
    # keeps a 16k readmit (2 + 16 = 18 s linear) unclipped with margin.
    # Per-backend override: hicache_storage_backend_extra_config
    # (prefetch_timeout_base / _per_ki_token / _max).
    base: float = 2.0  # seconds, fixed overhead unrelated to token count
    per_ki_token: float = 1.0  # seconds per 1024 tokens
    max: float = 60.0  # seconds, upper bound for the linear timeout


class PrefetchOutcome(int):
    """the tokens a terminated prefetch LOADED (this int), annotated
    with what the store PROBE answered for that request.

    An ``int`` subclass on purpose: ``prefetch_loaded_tokens_by_reqid`` is the
    tree's ONE record of a finished prefetch (popped at admission, cleared on
    abort), and every existing reader treats its value as the loaded count
    (``> 0``, ``int(...)``). Annotating that same value keeps one record and
    one lifecycle -- the seam witness reads the record the admission loop
    already pops, not a second ledger (upstream-minimal law).

    ``probed``     the serial prefetch thread's store probe ran for this
                   operation (rank-uniform: the hit count is MIN-reduced across
                   the prefetch group before it is stamped, and the reap
                   annotation itself rides the tree's packed MIN all_reduce).
    ``hit_tokens`` the probe's answer in tokens (0 when it answered nothing,
                   or when the operation was reaped before the probe ran --
                   ``probed`` tells the two apart).
    ``matched``    the prefix that was ALREADY DEVICE-RESIDENT for this request
                   when the fetched tail was inserted (``insert_result.
                   prefix_len``, the "matched=" field of the emitter line). It
                   is the OTHER half of the presence, disjoint from this int:
                   `unified_radix_cache.py:4140-4145` computes
                   ``loaded = min_completed_tokens - prefix_len``, so
                   ``matched + loaded == completed_synced`` by construction --
                   including the ``host_span_unclaimed`` branch, where the
                   refused tail forces ``loaded = 0`` while the already-resident
                   prefix is untouched and stays counted here.

    ``materialized`` (read-only) is ``matched + loaded``: the post-prefetch
    device-resident prefix, which is what a reader asking "is the prefix
    THERE" must consult. the seam witness read ``loaded`` alone and
    called a reaped-but-fully-resident re-admission a contradiction (boot
    weg1b6, rid 1e95e023: matched=3456 loaded=0 against stamp 6008). Same
    class the comment names for ``loaded`` at :4136-4139 -- an instrument
    that measures the TRANSFER cannot answer a question about the PRESENCE.

    SERIALIZATION (review B1): the record rides
    ``req.storage_hit_length`` into ``cached_tokens_storage`` and from there
    into the pickled detokenizer output (``details['storage']``), and the
    tree state may be deep-copied. A keyword-only ``__new__`` survived
    ``pickle.dumps`` but not ``pickle.loads`` (int subclasses are rebuilt
    positionally by ``copyreg.__reduce_ex__``), which would have killed the
    detokenizer on the FIRST partial store hit. The constructor is therefore
    positional with defaults and ``__reduce__`` rebuilds the record with its
    annotation; the admission sites additionally store a bare ``int``.
    """

    def __new__(
        cls,
        loaded: int,
        hit_tokens=None,
        probed: bool = False,
        matched=None,
        deliverable=None,
        synced=None,
        cut_cause=None,
    ):
        self = super().__new__(cls, int(loaded))
        # S23 (18.10.): the READ-DEPTH cause of THIS rank's cut (pdflip/read_depth.py), None = none recorded. Rank-local
        # and an instrument: it only NAMES the shortfall (scheduler._pdflip_note_store_shortfall), it decides nothing.
        self.cut_cause = None if cut_cause is None else str(cut_cause)
        self.hit_tokens = int(hit_tokens if hit_tokens is not None else 0)
        self.probed = bool(probed)
        self.matched = int(matched if matched is not None else 0)
        self.deliverable = int(deliverable if deliverable is not None else 0)
        self.synced = int(synced if synced is not None else 0)
        return self

    @property
    def is_incomplete(self) -> bool:
        """Did this read land SHORT of the prefix it was asked for?

        THE THIRD STATE, and the reason it has to exist. Before this the
        record answered only "how much came back", and the X gate read every
        terminated read as landed -- so a read that delivered HALF the
        requested prefix was indistinguishable from one that delivered all of
        it, and the shortfall was priced as tokens D must prefill.

        MEASURED, boot weg2sn6s rid 00f5bc40 (2026-09-10): requested 109,132
        tokens, delivered 53,247, and the emitter said ``HiCache prefetch
        success completed_local=53247 completed_synced=53247 synced=yes``
        beside ``#1040 EXTENT STATE-ALIGN loss=0 class=aligned``. Nothing was
        reaped, rate-limited, truncated or dropped -- the store simply did not
        HOLD the rest yet, because P's write-through is asynchronous and was
        46 s behind. With no incompleteness on the record there was nothing
        for the X gate's defer to wait on (``X-DEFER`` 0 hits on that boot),
        so the remaining 55,885 priced as uncached: W31 -> W50 after the first
        stream byte -> 413.

        ``deliverable`` is the largest prefix this read COULD have returned --
        the requested prefix floored to whole pages, since the store hands
        back pages and never part of one. Floored rather than raw so page
        arithmetic can never manufacture a phantom shortfall of a few tokens;
        ``0`` means "not a terminated store read" and is never incomplete,
        which keeps every admission-site record (which stores a bare ``int``)
        and every pre-pickle byte-identical in behaviour.

        THE COMPARED QUANTITY IS ``synced``, THE GROUP-AGREED COMPLETION, and
        NOT ``materialized``. That is not cosmetic -- it is what makes this
        verdict a GROUP fact, which the deferral it feeds structurally
        requires. ``_prefetch_deferral_refusal_reason`` refuses a deferral on a
        phase running uneven DCP unless the mark is provably rank-uniform (its
        ``symmetric_vote`` arm), and group D IS such a phase: TP=3 on the
        uneven ``[17,7,8]`` vector. A mark built from a rank-local number would
        therefore be REFUSED and dropped at every retry, leaving this whole
        repair present but unwired -- the most expensive of the three delivery
        states.
        ``synced`` is ``min_completed_tokens``, which the packed MIN all_reduce
        agrees across the attention group whenever ``tp_world_size > 1``, and
        ``deliverable`` derives from ``prefetch_key``, the participation-voted
        span (makes registration rank-uniform). Both sides are group
        facts, so the verdict is one too.
        ``materialized`` would NOT have been: it is ``matched + loaded``, and on
        the ``host_span_unclaimed`` path (the tree declining the fetched
        tail) ``loaded`` is forced to 0 and ``materialized`` collapses to this
        rank's own device-resident ``prefix_len``. On every other path the two
        are equal by construction, so this choice costs nothing and closes the
        one path where the ranks could have disagreed.
        """
        # HFB-b: an END-vote read (Form A) carries the group's absolute ENDs;
        # the span-relative pair can disagree per rank when a span base is not
        # page-aligned, the ENDs cannot. Absent on every other read.
        _dend = getattr(self, "deliverable_end", None)
        _send = getattr(self, "synced_end", None)
        if _dend is not None and _send is not None:
            return int(_dend) > 0 and int(_send) < int(_dend)
        return int(self.deliverable) > 0 and int(self.synced) < int(self.deliverable)

    @property
    def materialized(self) -> int:
        """The post-prefetch device-resident prefix in tokens.

        ``matched + loaded``, which equals ``completed_synced`` on the emitter
        line (unified_radix_cache.py:4140-4145 computes loaded as
        ``min_completed_tokens - insert_result.prefix_len``). Read-only and
        derived: there is no second record to keep in step.
        """
        return int(self.matched) + int(self)

    def __reduce__(self):
        return (
            PrefetchOutcome,
            (int(self), self.hit_tokens, self.probed, self.matched, self.deliverable,
             self.synced, self.cut_cause),
        )

    def __repr__(self) -> str:
        return (
            f"PrefetchOutcome(loaded={int(self)}, hit_tokens={self.hit_tokens}, "
            f"probed={self.probed}, matched={self.matched}, "
            f"deliverable={self.deliverable}, synced={self.synced}, cut_cause={self.cut_cause})"
        )


class PoolName(str, Enum):
    """Well-known pool names used as PoolTransfer/PoolEntry identifiers."""

    KV = "kv"
    MAMBA = "mamba"
    SWA = "swa"
    INDEXER = "indexer"
    # 23.09. (fnFL2x54): the compressed QSA index keys of
    # Qwen3.8-Flash-Next, a KV-indexed sidecar (qsa_pool_host.py).
    QSA_INDEXER = "qsa_indexer"
    # TODO(hzh0425): Current DeepSeek V4 pool naming is verbose; will be normalized to
    # 'COMPRESSED_KV / COMPRESSED_INDEXER / COMPRESSED_STATE' in the next PR.
    DEEPSEEK_V4_C4 = "deepseek_v4_c4"
    DEEPSEEK_V4_C4_INDEXER = "deepseek_v4_c4_indexer"
    DEEPSEEK_V4_C128 = "deepseek_v4_c128"
    DEEPSEEK_V4_C4_STATE = "deepseek_v4_c4_state"
    DEEPSEEK_V4_C4_INDEXER_STATE = "deepseek_v4_c4_indexer_state"
    DEEPSEEK_V4_C128_STATE = "deepseek_v4_c128_state"

    # Draft KV pool
    DRAFT = "draft"

    def __str__(self) -> str:
        return self.value


#: what a component's key ends with, a draft key's middle: asked of every page's name, and an Enum member spells itself out anew each time (5 ms of a prefill pass's 181 of pause)
_DRAFT_MARK, _DRAFT_TAIL = f".{PoolName.DRAFT}-", f".{PoolName.DRAFT}"
_QSA_TAIL, _MAMBA_TAIL = f".{PoolName.QSA_INDEXER}", f".{PoolName.MAMBA}"


class PoolHitPolicy(str, Enum):
    """Hit policy for batch_exists_v2 per-pool prefix matching.

    ALL_PAGES      : every page in [0, kv_hit) must exist (e.g. DSA).
    TRAILING_PAGES : only the last N pages must exist (e.g. Mamba/SWA states).
    """

    ALL_PAGES = "all_pages"
    TRAILING_PAGES = "trailing_pages"


@dataclass
class PoolTransfer:
    """Unified per-pool transfer descriptor for batch v2 interface.

    device<->host path : host_indices + device_indices
    host<->storage path: host_indices + keys
    nodes_to_load      : evicted nodes this transfer covers
    """

    name: PoolName
    host_indices: Optional[torch.Tensor] = None
    device_indices: Optional[torch.Tensor] = None
    keys: Optional[List[str]] = None
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES
    nodes_to_load: Optional[List[Any]] = None
    indices_from_pool: Optional[PoolName] = None
    #: draft KV across the flip: a PRESENCE-ONLY pool. Its boundary is
    #: recorded in ``extra_pool_hit_pages`` like every other pool's, but it
    #: does not enter the ``min`` that decides the KV claim -- the consumer
    #: (``HybridCacheController._storage_hit_query``) decides between trim
    #: and cold-by-name from the two numbers. Default True = upstream.
    caps_claim: bool = True
    #: nemochonk-1224 (FORMHP-ACK-BY-WRITE): per host row the order its copy belongs to (``pool_host.copy_order.CopyOrder``; None = nothing
    #: is to be copied into that row). Given by the host pool when the write is ordered, compared by the copier and by the acknowledgement.
    orders: Optional[List[Any]] = None


@dataclass(frozen=True)
class SidecarPoolSpec:
    """Pool whose transfer indices are reused from one real source pool."""

    pool_name: PoolName
    indices_from_pool: PoolName
    hit_policy: PoolHitPolicy = PoolHitPolicy.ALL_PAGES


@dataclass
class PoolTransferResult:
    """Tracks how many pages were successfully processed per pool.

    THE ARITHMETIC OF EVERY FIELD, STATED. This paragraph is not decoration:
    two of the fields below carry a quantity their NAME does not describe, and
    both misreadings were made -- by readers of this file -- before it existed.

    * ``kv_hit_pages`` -- **NOT the KV prefix.** It is the CROSS-POOL MINIMUM,
      ``min(kv_prefix, boundary(pool) for every pool_transfer)``
      (``batch_exists_v2``: ``final_pages = min(final_pages, boundary)``), and
      it is what the caller SLICES with. A missing mamba page therefore pulls
      the KV pages down with it: measured, ``kv=276 claimed=0`` with 276 KV
      pages present on disk and no anchor in range.
    * ``extra_pool_hit_pages`` -- per pool, and **only NON-ZERO entries are
      recorded** (``if boundary: hit_count[name] = boundary``). So a pool whose
      boundary was exactly 0 is ABSENT from this dict, and absence therefore
      reads as "no constraint" while meaning "capped to nothing". Never infer
      "uncapped" from a missing key; use ``zero_capped_pools`` below.
    * ``keys_asked`` -- how many keys the probe was GIVEN. This is the term
      that used to die at the return, and it is the ONLY way to tell
      ``kv_hit_pages == 0`` because the store said no from ``== 0`` because the
      probe was never asked anything. ``keys_asked == 0`` is "never asked".
    * ``kv_uncapped`` -- the KV prefix BEFORE any component cap, i.e.
      ``final_pages`` with the ``min`` not yet applied. ``kv_uncapped > 0`` with
      ``kv_hit_pages == 0`` is the capped-to-zero case, and the pool that did it
      is named in ``zero_capped_pools``.
    * ``zero_capped_pools`` -- the pools whose boundary was exactly 0, which is
      precisely the set ``extra_pool_hit_pages`` cannot represent. Names, not a
      count, because "which pool" is the actionable half.

    The three new fields DEFAULT, so every existing construction site and every
    existing reader is unchanged; nothing here alters a decision.
    """

    kv_hit_pages: int
    extra_pool_hit_pages: dict[str, int]
    #: see the arithmetic block above -- these three are REPORTING ONLY.
    keys_asked: int = 0
    kv_uncapped: int = 0
    zero_capped_pools: tuple = ()
    #: QS: the leading pages EVERY claim-capping ALL_PAGES pool (the QSA
    #: index) holds together with KV -- ``min(kv_uncapped, boundary)`` over
    #: those pools; None = not computed (v1 probe). The P fork reads it.
    all_pages_uncapped: Optional[int] = None

    @classmethod
    def empty(cls) -> PoolTransferResult:
        return cls(0, {})

    def update_kv_hit_pages(self, kv_hit_pages: int) -> None:
        """Accumulate kv_hit_pages across batches (max = last successful batch)."""
        self.kv_hit_pages = max(self.kv_hit_pages, kv_hit_pages)

    def update_extra_pool_hit_pages(self, results: dict[str, List[bool]]) -> None:
        """Record actual load/write success counts per extra pool."""
        self.extra_pool_hit_pages.update(
            {name: sum(rs) for name, rs in results.items()}
        )


class HiCacheStorage(ABC):
    """
    HiCacheStorage is a class that provides a generic key-value interface for storing and retrieving KV cache.
    It abstracts the underlying storage mechanism, allowing different implementations to be used.
    """

    # todo, the page size of storage backend does not have to be the same as the same as host memory pool
    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self.mem_pool_host = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name):
        if not hasattr(self, "registered_pools"):
            self.registered_pools = {}
        self.registered_pools[host_pool_name] = host_pool

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        """Check which cache pages exist in storage, respecting per-pool hit policies.

        Longest-prefix semantics
        Extra-pool hit policies (``PoolTransfer.hit_policy``)
        ------------------------------------------------------
        Each ``PoolTransfer`` in ``pool_transfers`` describes a secondary
        cache pool (e.g. Mamba SSM states) that must be co-present with the
        KV pages.  The final ``final_pages`` is the minimum across all pools,
        so a missing auxiliary page shrinks the usable prefix.

        - ``"all_pages"`` (default):  every page in [0, kv_hit) must exist
          for this pool.  Used for pools that are required for every token
          in the prefix (e.g. DeepSeek DSA pool).

        - ``"trailing_pages"``:  only the *last* ``len(transfer.keys)`` pages
          of the KV prefix need to exist.  Used for pools whose data covers
          only the tail of a prefix (e.g. Mamba/SWA Pool).

        Returns
        -------
        PoolTransferResult
            ``kv_hit_pages`` = length of the usable KV prefix.
            ``extra_pool_hit_pages`` maps each pool name to the number of pages
            that were found.
        """
        raise NotImplementedError()

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Read data from storage into host memory for each PoolTransfer.

        Returns a dict mapping pool name to a per-entry success list.
        """
        raise NotImplementedError()

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """Write data from host memory to storage for each PoolTransfer.

        Returns a dict mapping pool name to a per-entry success list.
        """
        raise NotImplementedError()

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """
        Retrieve values for multiple keys.
        Returns a list of booleans indicating success for each key.
        """
        pass

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        """
        Store multiple key-value pairs.
        Returns a list of booleans indicating success for each key.
        """
        pass

    @abstractmethod
    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        """
        Retrieve the value associated with the given key.
        Returns None if the key does not exist.
        """
        pass

    # TODO: Deprecate
    @abstractmethod
    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None] | int:
        """
        Retrieve values for multiple keys.
        Returns a list of tensors or None for each key.
        """
        pass

    @abstractmethod
    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        """
        Store the value associated with the given key.
        Returns True if the operation was successful, False otherwise.
        """
        pass

    # TODO: Deprecate
    @abstractmethod
    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        """
        Store multiple key-value pairs.
        Returns True if all operations were successful, False otherwise.
        """
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """
        Check if the key exists in the storage.
        Returns True if the key exists, False otherwise.
        """
        pass

    # TODO: Use a finer-grained return type (e.g., List[bool])
    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        """
        Check if the keys exist in the storage.
        return the number of consecutive existing keys from the start.
        Can be overridden by subclasses for more efficient implementation.
        """
        for i in range(len(keys)):
            if not self.exists(keys[i]):
                return i
        return len(keys)

    def clear(self) -> None:
        pass

    def get_stats(self):
        return None

    def capacity_stats(self) -> Optional[dict]:
        """Current capacity limits and usage, or None if this backend has none.

        Only backends that do their own on-disk capacity accounting (today:
        ``file``) report here; backends whose capacity lives in an external
        service return None.
        """
        return None

    def check_disk_space(self, force: bool = False) -> bool:
        """Periodic capacity watchdog; False means the backend stopped writing.

        Backends that own local storage override this (today: ``file``).
        Backends without a local capacity of their own are always writable.
        """
        return True

    def resize(
        self,
        *,
        max_size_bytes: Optional[int] = None,
        min_free_bytes: Optional[int] = None,
    ) -> Optional[dict]:
        """Change the capacity limits at runtime; ``None`` leaves one unchanged.

        Returns post-resize ``capacity_stats`` (plus ``freed_bytes``) on
        success, or None if this backend cannot be resized in place.
        """
        return None


class MetadataCache:
    def __init__(self, ttl_seconds: float):
        self.ttl_seconds = ttl_seconds
        # key -> monotonic timestamp
        self.cache: dict[str, float] = {}
        self.lock = threading.Lock()

    def add(self, key: str):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = time.monotonic()

    def remove(self, key: str):
        with self.lock:
            self.cache.pop(key, None)

    def contains(self, key: str) -> bool:
        with self.lock:
            if key not in self.cache:
                return False
            if self.ttl_seconds == -1.0:
                return True
            if time.monotonic() - self.cache[key] > self.ttl_seconds:
                del self.cache[key]
                return False
            return True

    def clear(self):
        with self.lock:
            self.cache.clear()


# Shard directories the page files spread over: the first two hex characters
# of the key. Page keys are sha256 hex digests, so the first byte spreads
# uniformly over 256 subdirectories. Stems that do not start with two lowercase
# hex characters -- only ever synthetic keys -- share one shard.
_SHARDS = frozenset(a + b for a in "0123456789abcdef" for b in "0123456789abcdef")
_SHARD_FALLBACK = "zz"


def page_shard(stem: str) -> str:
    """Shard subdirectory a page file with this key stem belongs in.

    Everything that touches the on-disk store must agree on this rule: the
    backend, and the offline geometry migration in ``hicache_migrate``. Before
    sharding, every page landed directly in the storage directory -- the
    incident of task left 11.7 million entries in one flat directory,
    which cost ~114 s to scan at startup and turned every existence sweep into
    a full-directory walk.
    """
    prefix = stem[:2]
    return prefix if prefix in _SHARDS else _SHARD_FALLBACK


class MixedLayoutError(RuntimeError):
    """The same page stem exists in BOTH the flat and the sharded layout."""


class MixedGenerationError(MixedLayoutError):
    """One store holds component blobs written by TWO key GENERATIONS.

    Subclasses ``MixedLayoutError`` on purpose (same mechanic, extended one
    axis) rather than introducing a parallel refusal: both say the same thing
    -- one content-addressed key resolves to more than one candidate file, and
    the read path would silently prefer one of them. The FILE-LAYOUT
    axis (flat vs sharded, same key). This is the KEY-FORMAT axis (the retired
    per-stage suffix vs the geometry-neutral suffix, same pool).

    Anything already catching MixedLayoutError therefore keeps working.
    """


def audit_blob_generations(
    root_dir: str,
    *,
    stage_marker: str,
    canonical_marker: str,
    limit: int = 4,
    max_files: int = 200_000,
) -> tuple:
    """Sample the store for component blobs of BOTH key generations.

    THE HAZARD THIS NAMES (the retired second HiCache
    implementation): the per-stage component writer of that era keys a GDN blob
    ``{hash}.mamba{model}_{identity}_{tp_rank}_{tp_size}_{pp_size}_{pp_rank}``
    -- the ``_0_1_3_r`` tail -- while the canonical writer keys the SAME
    pool ``{hash}.mamba{model}_{identity}``, geometry-neutral. Both writers ran
    against the same directory for weeks. Measured 2026-08-29 in the specimen
    store ``/tmp/hicache_783``: 328 canonical ``.mamba`` blobs beside 1091
    per-stage ones (``_0_1_3_0`` / ``_0_1_3_1`` / ``_0_1_3_2``). Those bytes
    describe different cuts of the state under one content-addressed hash.

    DRAFT BLOBS ARE NOT A SECOND GENERATION and must never be counted here:
    ``_is_shared_kv_key``'s docstring states the rule -- draft KV is
    head-SHARDED and token-COMPLETE, so it keeps the geometry suffix BY
    DESIGN, in every generation. Only the pool whose key MOVED between
    generations can be ambiguous, and that is the one the caller names.

    Returns ``(stage_samples, canonical_samples, files_seen, exhausted)``.
    This is a bounded DETECTOR, not a proof of coherence: it stops at
    ``max_files`` and ``exhausted`` reports whether the whole store was seen,
    so a caller never reads a clean result as more than it is (indicator law).
    """
    stage: list = []
    canonical: list = []
    seen = 0
    exhausted = True

    def _consider(name: str) -> bool:
        """False when the budget is spent."""
        nonlocal seen
        if not name.endswith(".bin"):
            return True
        seen += 1
        stem = name[:-4]
        # The stage marker EXTENDS the canonical one (same pool + model +
        # identity, plus the geometry tail), so it is the more specific of the
        # two and is tested first. On today's suffixes the two cannot both
        # match one stem; the order costs nothing and holds if a future suffix
        # rule ever makes them overlap.
        if stem.endswith(stage_marker):
            if len(stage) < limit:
                stage.append(stem)
        elif stem.endswith(canonical_marker):
            if len(canonical) < limit:
                canonical.append(stem)
        if stage and canonical:
            # Both generations found: the refusal is already decided.
            return False
        return seen < max_files

    try:
        with os.scandir(root_dir) as it:
            top = list(it)
    except (FileNotFoundError, NotADirectoryError):
        return ((), (), 0, True)
    for entry in top:
        if entry.is_dir():
            try:
                with os.scandir(entry.path) as shard_it:
                    for sub in shard_it:
                        if not _consider(sub.name):
                            # Early exit: either decided, or out of budget.
                            # Either way the whole store was NOT examined.
                            return (tuple(stage), tuple(canonical), seen, False)
            except OSError:
                continue
        elif not _consider(entry.name):
            return (tuple(stage), tuple(canonical), seen, False)
    return (tuple(stage), tuple(canonical), seen, exhausted)


def audit_layout(root_dir: str, *, limit: int = 8) -> list:
    """Stems present in BOTH layouts. Empty list when the store is coherent.

    Sharding is a READ-THROUGH migration: new writes are sharded, old
    flat files keep serving hits, and nothing moves. That is safe exactly while
    a stem lives in one place or the other. If a stem exists in both,
    ``_existing_path`` silently prefers the sharded one -- and the two files can
    differ, because the flat one was written under whatever geometry and format
    the store had at the time. A silent preference between two candidate pages
    for one content-addressed key is the failure this refuses.

    Only the top-level ``.bin`` files are enumerated (the legacy layout), and
    each is checked against its shard. A store that never had a flat layout
    costs one scandir of a directory holding only shard directories.
    """
    duplicates = []
    try:
        with os.scandir(root_dir) as it:
            entries = list(it)
    except FileNotFoundError:
        return duplicates
    for entry in entries:
        if entry.is_dir() or not entry.name.endswith(".bin"):
            continue
        stem = entry.name[:-4]
        sharded = os.path.join(root_dir, page_shard(stem), entry.name)
        if os.path.exists(sharded):
            duplicates.append(stem)
            if len(duplicates) >= limit:
                break
    return duplicates



#: DP-NACHLAUF: the trace cap, read once (the env read moved off the hot path).
_969G_CAP: Optional[int] = None

#: DP-NACHLAUF 02.10. (N5m 5576ce0f16, D->P, pdflip-8-9 72786 tokens: PP0's
#: store probe queued 1270 ms before a 92-ms read; #969G counted 100k -> 200k
#: key derivations inside it): the per-pool L3 presence and readability of the
#: probe are answered per CHUNK of pages on first ask instead of for every
#: KV page up front -- the trailing-pages rule (mamba: one anchor per ~2k
#: tokens) asks a few dozen pages but paid ~61k key derivations per pool.
#: Same answers per page. Unset = on; 0/false/no/off = the whole-span bulk.
PROBE_CHUNKED_ENV = "FLLIPER_HICACHE_PROBE_CHUNKED"
PROBE_CHUNK_PAGES = 512


def probe_chunked_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(PROBE_CHUNKED_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _969g_trace(direction: str, tag: str, stem: str) -> None:
    """One key-trace for BOTH funnels, so the sets are comparable.

    `direction` is `io` (the page write/read, via `_log_key`) or `lookup` (the
    existence query, via `_get_component_key`). Boot 35's whole question is
    whether the stems the WRITER produced are the stems the LOOKUP asks for, and
    that comparison is only possible if both are printed with a direction label
    and share one denominator.

    The caller frame is printed too: it is what separates `_write_page` from
    `_read_page` inside `io`, and names which existence path asked inside
    `lookup`. Never raises, and past the cap it prints the suppressed count
    rather than going silent.
    """
    try:
        # DP-NACHLAUF 02.10.: past the cap the probe only counts -- one int
        # compare, no env read, no frame (N5m: 100k-200k derivations within the
        # first P store probe after a D->P flip, each paying the env read).
        global _969G_CAP
        _n = getattr(HiCacheFile, "_969g_n", 0) + 1
        HiCacheFile._969g_n = _n
        if _969G_CAP is not None and _n > _969G_CAP:
            _s = getattr(HiCacheFile, "_969g_suppressed", 0) + 1
            HiCacheFile._969g_suppressed = _s
            if _s == 1 or _s % 100000 == 0:
                logger.warning(
                    "#969G KEY TRACE CAPPED at %d lines; %d further key "
                    "derivations SUPPRESSED so far. A set difference read off "
                    "the printed lines is bounded by this number, not by the "
                    "population.",
                    _969G_CAP,
                    _s,
                )
            return
        # Point 2 (xsn123): 20000 lines per rank per boot landed in the
        # FIRST requests' seconds (PP1: 8151 lines in the second its second
        # chunk ran 3x slow, 1278 ms for 3616 tokens against 479 ms for
        # 4096), formatted under the GIL of the scheduler process while it
        # launches kernels. 64 lines keep the writer/lookup stem comparison
        # readable; FLLIPER_HICACHE_KEY_TRACE_CAP raises it for a key hunt.
        _cap = int(envs.FLLIPER_HICACHE_KEY_TRACE_CAP.get() or 0) or 64
        _969G_CAP = _cap
        if _n <= _cap:
            import sys as _sys

            logger.warning(
                "#969G KEY n=%d dir=%s caller=%s tag=%s stem=%s",
                _n,
                direction,
                _sys._getframe(2).f_code.co_name,
                tag,
                stem,
            )
        else:
            _s = getattr(HiCacheFile, "_969g_suppressed", 0) + 1
            HiCacheFile._969g_suppressed = _s
            if _s == 1 or _s % 100000 == 0:
                logger.warning(
                    "#969G KEY TRACE CAPPED at %d lines; %d further key "
                    "derivations SUPPRESSED so far. A set difference read off "
                    "the printed lines is bounded by this number, not by the "
                    "population.",
                    _cap,
                    _s,
                )
    except Exception:  # noqa: BLE001 - a probe may never break an IO path
        pass


def _probe_timed(fn):
    """FLIPTIME-1023: ``batch_exists_v2`` reports its keys, wall and thread CPU to the D-DECODE-GAP instrument
    (``d_decode_gap.note_probe``) -- the presence probes on the prefetch thread hold the GIL the scheduler waits for, and
    no scheduler span saw them (boot 1023_144422, ``rest`` 400-500 ms per round). Instrument only."""
    import functools

    @functools.wraps(fn)
    def _timed(self, keys, *a, **k):
        t0, c0 = time.perf_counter(), time.thread_time()
        try:
            return fn(self, keys, *a, **k)
        finally:
            try:
                from flliper.srt.pdflip import d_decode_gap as _dgap

                _dgap.note_probe(len(keys or ()), (time.perf_counter() - t0) * 1000.0,
                                 (time.thread_time() - c0) * 1000.0)
            except Exception:  # noqa: BLE001 -- an instrument never breaks a probe
                pass

    return _timed


def _nan_l3_blocked() -> bool:
    """formhp-e1fix-1103 v5b2: ``formhp_nan_response.kv_l3_blocked`` (False where the module is absent)."""
    try:
        from flliper.srt.layers.moe import formhp_nan_response as _nr

        return bool(_nr.kv_l3_blocked())
    except ImportError:
        return False


def _l3_waits() -> bool:
    """qwen-1224: the write-behind's own gate (``l3_write_behind.quiet_reason``), for the writer that goes past it."""
    from flliper.srt.mem_cache import l3_write_behind as _gate

    return _gate.quiet_reason() is not None


def l3_section_times_on() -> bool:
    """FORMHP-L3D POT: the files of a conversation's section share a time that says when it was last used (``HiCacheFile._l3_give_times``). Default on; 0 = every read touches the files it reads, as before."""
    return os.environ.get("FLLIPER_HICACHE_L3_SECTION_TIMES", "1").strip().lower() not in ("0", "false", "no", "off")


class _TheEnd(threading.Event):
    """The write-behind thread's stop. The evictor leaves off as well where it makes room in another model's store."""

    def __init__(self, evictor) -> None:
        super().__init__()
        self._evictor = evictor

    def set(self) -> None:
        super().set()
        self._evictor.leave_off(for_good=True)


class HiCacheFile(HiCacheStorage):

    def __init__(
        self, storage_config: HiCacheStorageConfig, file_path: str = "/tmp/hicache"
    ):
        self.file_path = envs.FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR.get() or file_path

        tp_rank, tp_size, pp_rank, pp_size, model_name, is_mla_model = (
            storage_config.tp_rank,
            storage_config.tp_size,
            storage_config.pp_rank,
            storage_config.pp_size,
            storage_config.model_name,
            storage_config.is_mla_model,
        )
        attn_cp_rank = storage_config.attn_cp_rank
        attn_cp_size = storage_config.attn_cp_size
        model_name = "-".join(model_name.split("/")) if model_name else ""
        enable_pp = pp_size > 1
        self.dcp_owner_mode = bool(getattr(storage_config, "dcp_owner_mode", False))
        # this rank's window in the canonical (full-width) page. None on
        # every default path, and the ONLY thing that moves a key.
        self.canonical_kv_page = getattr(storage_config, "canonical_kv_page", None)
        self.canonical_mamba_blob = getattr(
            storage_config, "canonical_mamba_blob", None
        )
        self.canonical_draft_page = getattr(storage_config, "canonical_draft_page", None)
        self.canonical_qsa_page = getattr(storage_config, "canonical_qsa_page", None)
        if self.canonical_qsa_page is not None and self.canonical_kv_page is None:
            raise CanonicalPageError(
                "a canonical QSA index page window needs the canonical KV page: "
                "the sidecar is addressed by the KV page's own key and indices."
            )
        if self.canonical_draft_page is not None and self.canonical_kv_page is None:
            raise NotImplementedError(
                "The #1233 canonical draft page was configured without the "
                "canonical KV page. The draft page rides the KV page's key "
                "rule; a neutral draft page beside geometry-suffixed KV pages "
                "is a prefix nobody can continue from."
            )
        # Precomputed once: the KV page's generic (one-extent) form, so the hot
        # path does not rebuild and revalidate it per page. S4b (F14):
        # under the paged token cut it is this rank's owner rows instead, or
        # the abstention of a rank that owns none.
        self._kv_owner_rows = getattr(storage_config, "canonical_kv_owner_rows", None)
        self._canonical_kv_extents = (
            kv_extents_for(self.canonical_kv_page, self._kv_owner_rows)
            if self.canonical_kv_page is not None
            else None
        )
        if self.canonical_mamba_blob is not None and self.canonical_kv_page is None:
            raise NotImplementedError(
                "The #706 canonical mamba blob was configured without the "
                "canonical KV page. The two travel together: a neutral GDN blob "
                "beside pp-suffixed KV pages still misses across the flip."
            )
        if self.canonical_kv_page is not None and attn_cp_size > 1:
            raise NotImplementedError(
                "The #706 canonical KV page and NSA context parallel both claim "
                "the page: each CP rank holds a disjoint slice of every page, "
                "which is a THIRD sharding axis the 16-slot layer format does "
                "not describe. Refusing rather than writing pages whose key no "
                "longer names their bytes."
            )
        # Model identity hash keeps runs that share a served_model_name but
        # differ in weights or KV byte format (dtype/quantization/
        # kv_cache_dtype) from hitting each other's persisted pages. Old-layout
        # keys (written without the hash) simply no longer match: clean miss
        # instead of a silent wrong-format hit.
        identity_hash = storage_config.model_identity_hash or ""
        # #969F: ONE DERIVATION MOMENT. These inputs are kept so the suffixes
        # can be RE-DERIVED when `install_canonical_windows` later changes the
        # one fact they depend on. See `_derive_key_suffixes`.
        self._key_geom = dict(
            model_name=model_name,
            identity_hash=identity_hash,
            is_mla_model=is_mla_model,
            tp_rank=tp_rank,
            tp_size=tp_size,
            enable_pp=enable_pp,
            pp_size=pp_size,
            pp_rank=pp_rank,
            attn_cp_rank=attn_cp_rank,
            attn_cp_size=attn_cp_size,
        )
        self._derive_key_suffixes()

        # Shard directories created so far (see page_shard): keeps the write path
        # to one makedirs per shard instead of one per page.
        self._known_shards: set[str] = set()

        # The pin ledger, loaded before anything can evict or sweep. It
        # is durable because a checkpoint outlives the process, so a pin that
        # only lived in memory would silently stop protecting anything at the
        # next restart.
        from flliper.srt.mem_cache.pin_ledger import PinLedger

        self.pins = PinLedger(
            self.file_path,
            budget_bytes=int(envs.FLLIPER_HICACHE_PIN_BUDGET_BYTES.get() or 0),
        )
        self.pins.load()

        # a stem in BOTH layouts means two candidate pages for one
        # content-addressed key, and the read path would silently prefer one.
        # Checked once, at attach, and refused loudly rather than resolved.
        duplicates = audit_layout(self.file_path)
        if duplicates:
            raise MixedLayoutError(
                f"HiCacheFile store {self.file_path!r} holds the same page in "
                f"both the flat and the sharded layout: {duplicates}. The read "
                "path prefers the sharded copy, but the two files can differ -- "
                "the flat one predates sharding and may predate the current key "
                "format entirely. Resolve it deliberately (delete the legacy "
                "copies, or run the offline migration) rather than letting a "
                "content-addressed key resolve to whichever file the lookup "
                "order happens to find first."
            )

        # THE RETIRED SECOND HiCACHE IMPLEMENTATION MUST NOT SHARE A STORE WITH
        # THE ONE THAT REPLACED IT. Same law as
        # directly above, one axis over: there the same key lived in two
        # LAYOUTS, here the same pool is keyed by two FORMATS. The per-stage
        # component writer of the retired era appends this rank's geometry
        # (`_{tp_rank}_{tp_size}_{pp_size}_{pp_rank}`, the `_0_1_3_r` tail);
        # the writer that replaced it keys the same pool geometry-neutral.
        # Bytes under those two keys are different CUTS of the same state, and
        # the store cannot tell a reader which cut it just handed over.
        #
        # Checked once, at attach, and only where it can actually be ambiguous:
        # the pool must have MOVED between generations, which is exactly the
        # condition `config_suffix != kv_config_suffix`. Draft blobs keep the
        # geometry suffix in BOTH generations by design (see
        # `_is_shared_kv_key`) and are therefore never a generation signal.
        if self.config_suffix != self.kv_config_suffix:
            stage_blobs, canonical_blobs, files_seen, exhausted = (
                audit_blob_generations(
                    self.file_path,
                    stage_marker=f".{PoolName.MAMBA}{self.config_suffix}",
                    canonical_marker=f".{PoolName.MAMBA}{self.kv_config_suffix}",
                )
            )
            if stage_blobs and canonical_blobs:
                raise MixedGenerationError(
                    f"HiCacheFile store {self.file_path!r} holds "
                    f"{PoolName.MAMBA} blobs written by TWO key generations: "
                    f"the retired second HiCache implementation's per-stage "
                    f"form (e.g. {stage_blobs[0]!r}) beside the #706 "
                    f"geometry-neutral form (e.g. {canonical_blobs[0]!r}). "
                    "The two name different cuts of the same state under one "
                    "content-addressed hash, so a hit can return bytes that do "
                    "not describe this rank's layers. The retired writer is "
                    "gone; its deposits are not. Migrate or drop them "
                    "deliberately -- see #975 for the offline cut "
                    "(hicache_migrate.MambaBlobSpec.for_layers / layer_extents) "
                    "-- rather than letting the read path pick whichever file "
                    "the lookup order happens to find first."
                )
            if stage_blobs:
                # Single-generation, but the RETIRED one, and this process
                # writes the new format. Not ambiguous yet, so not a refusal --
                # it becomes one the moment this boot deposits its first
                # canonical blob into the same directory.
                logger.warning(
                    "HiCacheFile store %s holds %d+ %s blob(s) in the retired "
                    "second HiCache implementation's per-stage key format "
                    "(e.g. %s). This process writes the #706 geometry-neutral "
                    "format, so the store becomes two-generation -- and this "
                    "attach a hard MixedGenerationError -- as soon as the "
                    "first canonical blob lands. Clear them or migrate them "
                    "now (#975).",
                    self.file_path,
                    len(stage_blobs),
                    PoolName.MAMBA,
                    stage_blobs[0],
                )
            elif not exhausted:
                logger.info(
                    "HiCacheFile generation audit stopped after %d files in "
                    "%s without seeing the whole store; a clean result here "
                    "bounds the check, it does not prove coherence.",
                    files_seen,
                    self.file_path,
                )

        # orphaned partials are invisible to readers AND untracked by the
        # LRU evictor (it walks .bin only), so nothing else would ever reap a
        # page whose remaining writers never arrived. One sweep at attach, by
        # age, on the same principle as the .tmp. staging files: never reap
        # something a live writer might still be filling.
        self._partial_ttl_s = float(
            envs.FLLIPER_HICACHE_CANONICAL_PARTIAL_TTL_S.get() or 3600.0
        )
        # the free-space floor the canonical protocol refuses below. The
        # LRU evictor's watermark does not cover this: it is disabled entirely
        # unless a cap or a min-free is configured, which is the default.
        self._space_floor_bytes = int(
            envs.FLLIPER_HICACHE_CANONICAL_MIN_FREE_BYTES.get() or 0
        )
        if self.canonical_kv_page is not None or self.canonical_mamba_blob is not None:
            from flliper.srt.mem_cache.canonical_page_store import sweep_partials

            # 2026-08-28 boot-3 store wipe: this sweep, keyed on age alone,
            # reaped ALL 16898 partial files the previous boot had deposited
            # into the store -- the restart gap (100 min) exceeded the TTL
            # (3600 s), and nothing had completed yet, so cross-boot retention
            # went to zero at attach. Age cannot tell abandonment from a
            # restart; the marker can. A pair whose marker decodes against the
            # geometry THIS attach writes is resumable deposited work and is
            # kept at any age (computed work is never thrown away); a genuine
            # format transition is reaped past the TTL but NAMED loudly, never
            # wiped silently.
            resumable_totals = []
            if self.canonical_kv_page is not None:
                resumable_totals.append(int(self.canonical_kv_page.spec.page_bytes))
            if self.canonical_mamba_blob is not None:
                resumable_totals.append(int(self.canonical_mamba_blob.total_bytes))
            if self.canonical_qsa_page is not None:
                resumable_totals.append(int(self.canonical_qsa_page.total_bytes))
            try:
                sweep_partials(
                    self.file_path,
                    older_than_s=self._partial_ttl_s,
                    is_pinned=self.pins.is_pinned,
                    resumable_totals=tuple(resumable_totals),
                )
            except OSError as e:
                # A store that cannot be swept is still usable; orphans only
                # cost disk, and the free-space watchdog still sees them.
                logger.warning("Could not sweep canonical partial files: %s", e)

        # THE "ONLY RANK 0 CREATES IT" GUARD DOES NOT COVER PIPELINE PARALLELISM.
        #
        # Measured 2026-08-18: the ARM I harvest boot died before health with
        #
        #     FileExistsError: [Errno 17] File exists: '/tmp/hicache'
        #
        # on a pp_size=3, tp_size=1 deployment. The condition below elects a single
        # creator by TP and attention-CP rank, which is exactly right when the fan-out
        # is TP -- but with pure PP every stage has tp_rank == 0 and attn_cp_rank == 0,
        # so all three ranks elect THEMSELVES, and the losers of the race raise. The
        # directory found afterwards was empty and stamped with the boot's own minute:
        # not a stale leftover, the boot's own first rank.
        #
        # exist_ok also closes the TOCTOU that was always here regardless of rank: the
        # exists() check and the makedirs() are two steps, so even a correctly elected
        # single creator races against anything else on the box using the same path.
        # Creating a directory that already exists is precisely the no-op we want, so
        # the election is not worth defending -- the idempotent call is.
        if not os.path.exists(self.file_path) and tp_rank == 0 and attn_cp_rank == 0:
            os.makedirs(self.file_path, exist_ok=True)
            logger.info(f"Created HiCacheFile storage directory at {self.file_path}")
        elif not os.path.exists(self.file_path):
            # A non-electing rank still needs the directory to exist before it writes
            # into it; under PP the elected rank may simply be a different process
            # that has not run yet.
            os.makedirs(self.file_path, exist_ok=True)

        # Metadata cache positive lookup toggle & TTL
        enable_cache_raw = None
        if storage_config.extra_config:
            enable_cache_raw = storage_config.extra_config.get("enable_metadata_cache")
        if enable_cache_raw is None:
            enable_cache_raw = (
                envs.FLLIPER_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE.get()
            )

        self.enable_metadata_cache = bool(enable_cache_raw)

        if self.enable_metadata_cache:
            ttl_raw = None
            if storage_config.extra_config:
                ttl_raw = storage_config.extra_config.get("metadata_ttl")
            if ttl_raw is None:
                ttl_raw = envs.FLLIPER_HICACHE_FILE_BACKEND_METADATA_TTL.get()

            self.metadata_ttl = float(ttl_raw) if ttl_raw is not None else 5.0
            self.metadata_cache = MetadataCache(self.metadata_ttl)
            self._scan_existing_files_to_metadata_cache()
        else:
            self.metadata_cache = None

        # All LRU / size accounting and disk eviction lives in the evictor so
        # this backend stays a thin raw-bytes store. Imported lazily: the storage
        # package __init__ pulls in the backend factory, which imports this
        # module, so a top-level import here would be circular.
        from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

        # F7: ONE definition of "do the ranks of this group write the same
        # physical files", used for BOTH the eviction owner and the cap split.
        # It was ``is_mla_model`` in two places, a proxy that stopped being
        # true once the canonical page let a GQA model's ranks deposit
        # into one page under one key. Left alone under Weg 2 it splits the
        # operator's single cap by tp_size -- 1 in the prefill group, 3 in the
        # decode group -- giving two different caps over one directory.
        shared_keys = writes_shared_keys(
            is_mla_model=is_mla_model,
            dcp_owner_mode=self.dcp_owner_mode,
            canonical_kv_page=self.canonical_kv_page,
        )
        # A rank that writes its own suffixed files spends the cap once per
        # rank, so the budget is split; ranks writing one shared set of files
        # spend it once between them.
        writer_count = 1 if shared_keys else max(1, tp_size)
        # the pin ledger, built BEFORE the evictor because the evictor
        # must never run a single pass without it -- a checkpoint's pages are
        # protected from the first eviction or the protection is a promise with
        # a hole in it. Durable, because a checkpoint outlives the process.
        from flliper.srt.mem_cache.pin_ledger import PinLedger

        self.pins = PinLedger(
            self.file_path,
            budget_bytes=int(envs.FLLIPER_HICACHE_PIN_BUDGET_BYTES.get() or 0),
        )
        self.pins.load()
        # L3P (N3/N4): refuse a persistent store whose recorded rank identity
        # differs, BEFORE the evictor adopts a single page of it.
        self._l3p_check_rank_identity(storage_config)
        self._l3p_check_rank_format(storage_config)
        #: FORMHP-END-ANCHOR (``l3_key_rule.GOOD_RULES``): pages whose file is of an earlier rule that is still right, by their name of today -> the file's own. The evictor's census fills it
        self._kept: Dict[str, str] = {}
        #: pages of an earlier shape of this group: nobody reads them, and they go first when the store needs room
        self._l3_former = self._former_suffixes(shared_keys)
        self._evictor = LRUFileEvictor(
            self.file_path,
            self.config_suffix,
            tp_rank=tp_rank,
            writes_shared_keys=shared_keys,
            # The eviction owner is elected over the group's FULL rank
            # identity. Group P is pp_size=3, tp_size=1: every stage has
            # tp_rank == 0, so a tp-keyed election would give one directory
            # three owners -- the same trap the directory-creation guard 90
            # lines above already names for pure PP.
            pp_rank=pp_rank,
            attn_cp_rank=attn_cp_rank,
            # F7 / W8b: the canonical KV pages and GDN blobs end with the KV
            # suffix, not this rank's config_suffix. Without it the eviction
            # index cannot see them at all and the byte cap bounds only the
            # draft files -- measured 83.7 % of the store of record invisible.
            kv_config_suffix=self.kv_config_suffix,
            # ONE OWNER MEANS ONE INDEX OVER THE WHOLE GROUP'S FILES. Injected
            # only where the election actually produces a sole owner: with
            # per-rank keys every rank is its own owner, and handing each of
            # them the group's set would give N indices over one directory,
            # each carrying a cap already divided by N.
            scan_suffixes=(self._group_scan_suffixes() if shared_keys else None),
            old_suffixes=((*self._old_scan_suffixes(), *self._l3_former) if shared_keys else
                          tuple(x for i in _l3_rule.older(identity_hash) for x in self._build_key_suffixes(dict(self._key_geom, identity_hash=i))[:2])),
            good_suffixes=self._good_scan_suffixes(shared_keys),
            kept=self._kept,
            extra_config=storage_config.extra_config,
            on_evict=(  # S109-A1: the L3 LRU unlink also voids the l3sec record of the page (l3_secured)
                self._l3sec_on_evict
            ),
            writer_count=writer_count,
            path_for_stem=self._existing_path,
            iter_existing=self._iter_existing_files,
            iter_staging=self._iter_staging_files,
            pins=self.pins,
            # Under `--hicache-host-role staging` this store IS the
            # retention tier, so it may not run unbounded. Decided from the
            # config the evictor itself resolved, one line below, rather than
            # from a second reading of the same knobs at parse time -- the two
            # readings would be free to drift, and the one that refuses would
            # not be the one that evicts.
            require_watermark=(
                getattr(storage_config, "host_role", "retention") == "staging"
            ),
        )
        self._evictor._on_policy_evict = self._l3sec_on_policy_evict
        self._evictor._anchor_alive_l2 = self._stems_complete_in_l2   # P0E: the L2 tier of the dead-anchor probe
        self._evictor._pair_l2_live = self._pair_l2_live_states        # EVICT-SPILL 1110 F0: the L2 tier of the pair rule
        self._evictor._relied_on = self._l3_relied_on                  # FORMHP-L2-ROOM: files whose page leaves host RAM right now
        self._evictor.dead_judge_now("seed")   # P0E: the first judgement of the seeded store, now that the L2 tier can be asked   # P0D Fix 2: a policy-evicted anchor is not written again
        # L3P (N1): record this group's scan suffixes for the NEXT boot's
        # launcher (orphan reap + the inherited set it publishes); (B1) open
        # the L3 index now and seed it off-thread -- never lazily inside a
        # prefetch collective.
        self._l3p_register_suffixes(shared_keys)
        self._l3p_open_index_eagerly()
        self._l3_page_sum_shown()
        # L3-REUSE 0928: armed at attach (persistent store, index owner); the
        # thread itself starts with the first arena this process opens.
        self._l3wb_armed = True
        #: FORMHP-L3D POT: as long as this server runs nobody else makes room in its store
        self._l3_held = self._l3_hold()
        #: the conversations of requests that have ended, whose files' times are due: (when, by the monotonic clock and by the wall's, its path), the oldest first (:meth:`l3_used`)
        self._l3_used: deque = deque()
        self._l3_ages, self._evictor.attach_ages = self._evictor.attach_ages, None
        self._l3_times_ways()
        self._evictor.pot_looks = self._l3_give_now
        self._evictor.join_pot()

    # ------------------------------------------------------------------ L3P
    @staticmethod
    def _l3p_on() -> bool:
        raw = (os.environ.get("FLLIPER_PDFLIP_L3_PERSIST", "") or "").strip().lower()
        return raw not in ("0", "false", "no", "off")

    def _l3p_persistent_dir(self) -> bool:
        """A persistent store the launcher proved (identity file present)."""
        return self._l3p_on() and os.path.isfile(
            os.path.join(self.file_path, "L3_IDENTITY.json"))

    @staticmethod
    def _l3p_group() -> str:
        return (os.environ.get("FLLIPER_PDFLIP_GROUP", "") or "").strip()

    def _l3p_check_rank_identity(self, storage_config) -> None:
        """L3P N3/N4: the rank's OWN identity of this store, per group:
        compute_model_identity_hash without the uneven-TP vectors (dtype,
        quantization, revision, kv dtype as the server resolved them -- a
        ratio change only moves the keys, a clean miss, never a refusal), the
        sha of the effective --json-model-override-args (rope_scaling/YaRN:
        the key hashes token ids only) and the weight-file stat fingerprint.
        First rank of a group to arrive writes ``L3_RANK_IDENTITY.<group>.json``
        (O_EXCL); every rank compares; a mismatch is W165 by name (W57 is the launcher's; W91 is seam_digest's)."""
        ident = getattr(storage_config, "l3_rank_identity", None)
        group = self._l3p_group()
        if not ident or not group or not self._l3p_persistent_dir():
            return
        path = os.path.join(self.file_path, f"L3_RANK_IDENTITY.{group}.json")
        body = json.dumps(ident, sort_keys=True)
        # Written COMPLETE before it becomes visible: tmp file, then link(2) --
        # create-if-absent and atomic, so a crash mid-write never leaves a torn
        # record that every later boot would read as a foreign identity.
        tmp = f"{path}.w{os.getpid()}"
        try:
            with open(tmp, "w") as f:
                f.write(body)
            try:
                os.link(tmp, path)
                logger.info("L3-PERSIST rank identity recorded group=%s %s", group, body)
                return
            except FileExistsError:
                pass
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        have = None
        for _ in range(50):  # the record appears whole (link); retries cover a slow filesystem only
            try:
                with open(path) as f:
                    txt = f.read()
                if txt:
                    have = json.loads(txt)
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        if have == ident:
            return
        from flliper.srt.mem_cache.pdflip_store_gates import PdFlipL3IdentityMismatch

        raise PdFlipL3IdentityMismatch(
            f"W165 PdFlipL3IdentityMismatch: persistent L3 store {self.file_path!r} was "
            f"written by group {group} under rank identity {have!r}; this rank resolves "
            f"{ident!r}. Two identities never share an L3 store. "
            f"The launcher's directory identity did not separate them -- move the "
            f"directory aside or set FLLIPER_PDFLIP_L3_PERSIST=0.")

    def _l3p_check_rank_format(self, storage_config) -> None:
        """L3-FORMAT (N2, 01.10.): ``L3_FORMAT.json`` -- ONE record per store,
        for every group, because P writes the bytes D reads. Same protocol as
        the rank identity (tmp file + link(2): the first rank records, every
        rank compares); a store written before this record existed gets it
        from the first rank that arrives -- its bytes ARE generation 1, the
        layout this record was introduced with. A mismatch is W165 by name:
        never read old bytes as a new layout."""
        fmt = getattr(storage_config, "l3_rank_format", None)
        if not fmt or not self._l3p_persistent_dir():
            return
        path = os.path.join(self.file_path, "L3_FORMAT.json")
        body = json.dumps(fmt, sort_keys=True)
        tmp = f"{path}.w{os.getpid()}"
        try:
            with open(tmp, "w") as f:
                f.write(body)
            try:
                os.link(tmp, path)
                logger.info("L3-FORMAT recorded %s", body)
                return
            except FileExistsError:
                pass
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        have = None
        for _ in range(50):
            try:
                with open(path) as f:
                    txt = f.read()
                if txt:
                    have = json.loads(txt)
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        if have == fmt:
            return
        from flliper.srt.mem_cache.pdflip_store_gates import PdFlipL3IdentityMismatch

        raise PdFlipL3IdentityMismatch(
            f"W165 PdFlipL3IdentityMismatch (format): persistent L3 store {self.file_path!r} holds "
            f"bytes of format {have!r}; this rank writes and reads {fmt!r}. A changed byte layout "
            f"(L3_FORMAT_GENERATION, KV dtype/page size, recurrent-state dtype) never reads the old "
            f"bytes -- move the directory aside or set FLLIPER_PDFLIP_L3_PERSIST=0.")

    def _l3p_register_suffixes(self, shared_keys: bool) -> None:
        """L3P N1: ``L3_SUFFIXES.<group>.json`` = the suffixes this group's
        eviction owner scans, and in ``were`` what earlier shapes of it wrote.
        Atomic replace; every rank of the group writes the same set."""
        group = self._l3p_group()
        if not group or not shared_keys or not self._l3p_persistent_dir():
            return
        try:
            old = self._old_scan_suffixes()
            sfx = [*self._group_scan_suffixes(), *old]   # (a start of a build before takes a file no record names for an orphan and removes it)
            # twice: a server from before the rule writes the group's record anew with its own names alone, and its launcher would take our files for orphans at its
            # next start. It reads every ``L3_SUFFIXES.*.json`` and writes only the one of its group: the second stays. (The second one of a server of a rule in between is
            # written anew as well: with the names of then alone it would tell the front that nobody stores under ours, ``front_store.shared_suffix``.)
            for name in (group, *(group + r for r in (_l3_rule.RULE, *_l3_rule.OLD_RULES) if r)) if old else (group,):
                path = os.path.join(self.file_path, f"L3_SUFFIXES.{name}.json")
                tmp = f"{path}.w{os.getpid()}"
                with open(tmp, "w") as f:
                    json.dump({"group": group, "suffixes": sfx, "were": list(_l3_rule.present(self._l3_former))}, f)
                os.replace(tmp, path)
        except Exception as exc:  # noqa: BLE001 -- a missing record only means orphans are counted, not reaped
            logger.warning("L3-PERSIST suffix record not written (%s: %s)", type(exc).__name__, exc)

    def _l3p_open_index_eagerly(self) -> None:
        """L3P B1: open the shared L3 index at backend init (outside every
        collective); the creator seeds it on a daemon thread."""
        if not self._l3p_on():
            return
        try:
            self._l3_index()
        except Exception as exc:  # noqa: BLE001 -- the index is an accelerator
            logger.warning("L3-PERSIST eager index open failed (%s: %s)", type(exc).__name__, exc)

    def _pin_path(self, stem: str) -> str:
        """Where ``stem`` lives in THIS lineage's flat layout.

        RE-PORTED for this lineage (reconciliation onto the 0817 train).
        The reconciliation wrote this as a flat join because the branch it came
        from had no sharding. THIS store shards, so a flat join names a
        path it never writes: `pin_checkpoint` would drop every stem as
        "missing" and pin nothing while reporting success, and a test that
        removes `_pin_path(stem)` gets FileNotFoundError.

        The property the reconciliation actually asked for is preserved, and it
        is the one that matters: the ledger must stat EXACTLY what the evictor
        unlinks. Both now resolve through ``_existing_path`` -- sharded, else
        legacy flat, else the path it would be written to -- so there is one
        join, whatever the layout.
        """
        return self._existing_path(stem)


    def pin_checkpoint(self, checkpoint_id: str, keys: List[str]):
        """Pin every store object a checkpoint references (slice 2).

        Translates CONTENT keys -- what a manifest holds -- into the suffixed
        stems the evictor indexes, so the manifest never has to know the
        store's key layout and the ledger never has to guess a size.

        Reports what it could NOT pin. ``stems_with_sizes`` drops a stem whose
        file is gone, which is right for the budget and invisible to the
        caller; recording it here, where the CONTENT key is still known, is
        what lets a create refuse by name instead of leaving the shortfall to
        surface at the branch.
        """
        import dataclasses

        from flliper.srt.mem_cache.pin_ledger import stems_with_sizes

        pairs = []
        missing: List[str] = []
        for key in keys:
            stem = self._get_suffixed_key(key)
            path = self._pin_path(stem)
            pairs.append((stem, path))
            if not os.path.exists(path):
                missing.append(key)
        result = self.pins.pin(checkpoint_id, stems_with_sizes(pairs))
        return dataclasses.replace(result, unpinned=tuple(missing))

    def unpin_checkpoint(self, checkpoint_id: str) -> int:
        """Release a checkpoint's pins, returning the bytes actually freed."""
        return self.pins.unpin(checkpoint_id)

    def pin_stats(self) -> dict:
        return self.pins.ledger()

    # Longest filename most Linux filesystems accept, in bytes.
    _NAME_MAX = 255

    def _tmp_path_for(self, tensor_path: str) -> str:
        """Staging name for the atomic write, sized to fit NAME_MAX.

        The final name is already long (page hash + served model name +
        identity hash + geometry suffix; the served model name is a full
        checkpoint PATH when the user does not pass --served-model-name). A
        staging suffix carrying pid + thread id + a full uuid4 hex added ~50
        more bytes, which pushed component pages of a deeply-nested checkpoint
        over the limit: the write failed with "[Errno 36] File name too long"
        and the store silently stayed empty -- the page was never persisted
        even though the FINAL name would have fit. Keep the staging suffix
        short, and shrink it further rather than fail when the final name is
        near the limit; uniqueness comes from uuid4 alone.
        """
        base = os.path.basename(tensor_path)
        room = self._NAME_MAX - len(base.encode("utf-8")) - len(".tmp.")
        if room < 4:
            raise OSError(
                f"cannot stage an atomic write for '{base}': the final name "
                f"already uses {len(base.encode('utf-8'))} of "
                f"{self._NAME_MAX} bytes. Pass a short --served-model-name; "
                "the default is the full checkpoint path."
            )
        return f"{tensor_path}.tmp.{uuid.uuid4().hex[:min(16, room)]}"

    def _is_draft_key(self, key: str) -> bool:
        """Draft page keys: ``{hash}.draft`` or ``{hash}.draft-{drafter}``.

        The live key carries the drafter identity
        (``HiCacheController._draft_component_name``), so the old
        ``endswith(".draft")`` test was False for every key the generic route
        writes -- a dead predicate that became load-bearing the moment a
        canonical draft window existed. Recognising the identity
        form is what routes a draft key to its own window and its own
        suffix; with no window installed both answers fall back to today's.
        """
        return _DRAFT_MARK in key or key.endswith(_DRAFT_TAIL)

    def _is_shared_kv_key(self, key: str) -> bool:
        """True for the keys whose bytes are geometry-independent.

        Plain KV page keys are bare page hashes (hex, no '.'); component and
        draft keys are '{hash}.{pool_name}'. Only the plain ones can lose a
        geometry suffix, under either rule that earns it:

        * ``dcp_owner_mode`` -- pages carry FULL replicated kv-heads and are
          token-sharded, so a page is complete on its owner rank (token axis).
        * ``canonical_kv_page`` -- pages carry every attention layer, so
          a page is complete across PP stages (layer axis).

        Draft pages are not plain KV keys and take their own branch in
        ``_suffix_for_key``: a canonical draft page is full-head and
        single-layer, so it loses the same terms the KV page does -- but only
        while the draft window is installed; without it the draft key keeps
        every term it carries today. Component pools (mamba/SWA) are
        genuinely per-rank shards and keep their suffix too; their
        cross-geometry form is the offline cut in ``hicache_migrate``
        (``MambaBlobSpec.for_layers`` / ``layer_extents`` for the layer
        axis), never a softened key.
        """
        return "." not in key

    def _is_qsa_key(self, key: str) -> bool:
        """True when the compressed QSA index page for this key is canonical
        (23.09.). Gated on the window, like the mamba blob: without
        it the key keeps every geometry term and stays per-rank."""
        return self.canonical_qsa_page is not None and key.endswith(_QSA_TAIL)

    def _is_shared_mamba_key(self, key: str) -> bool:
        """True when the GDN/mamba blob for this key is the canonical one.

        Gated on the window existing, because only then are the blob's bytes
        full-width in both axes (every layer, every head) instead of this
        rank's shard. Without it the blob stays per-rank and per-stage, exactly
        as it is today.
        """
        return self.canonical_mamba_blob is not None and key.endswith(_MAMBA_TAIL)

    def _derive_key_suffixes(self) -> None:
        """Build the two key suffixes from the geometry the BYTES still depend on.

        #969F: THIS USED TO RUN ONCE, IN `__init__`, AND THE FACT IT READS
        CHANGES AFTERWARDS. `install_canonical_windows` assigns
        `self.canonical_kv_page` (:1347 pre-fix) and re-derived nothing, so a
        store whose canonical page is installed AFTER construction -- which is
        the live path, `cache_controller.py:1278` -- kept keys carrying
        `_{tp_rank}_{tp_size}` and `_{pp_size}_{pp_rank}` even though the
        canonical format had made that geometry irrelevant to the bytes.

        The consequence is the whole read-side miss of this campaign: those
        terms CHANGE AT EVERY FLIP (PP phase tp_size=1/pp_size=3, TP phase
        tp_size=3/pp_size=1), so a page written in one phase is asked for under
        a key the other phase never wrote. Measured: 132 `#937 STALE PREFETCH
        INSERT REFUSED ... 0 token(s) fetched`, `#cached-token > 0` on 0 of 355
        prefill lines, 315 of 324 re-admissions matching an empty tree.

        The rule the exemption states is unchanged and is the reason this
        is a re-derivation and not a new rule: "the key carries exactly the
        geometry the bytes still depend on". Under the canonical page the bytes
        stop depending on the cut -- whenever that becomes true, including
        later than construction.

        The constructor already refuses a canonical mamba blob configured
        WITHOUT the canonical KV page (":679", "a neutral GDN blob beside
        pp-suffixed KV pages still misses across the flip") -- the author saw
        this interaction; the guard simply could not fire for windows installed
        after construction.
        """
        g = self._key_geom
        (
            self.config_suffix,
            self.kv_config_suffix,
            self.draft_config_suffix,
        ) = self._build_key_suffixes(g)
        # WHICH OF THESE PATHS DOES EVERY RANK OF THE GROUP NAME?
        # Asked by re-deriving the same two strings from the same builder with
        # the rank terms zeroed, and comparing. It is deliberately not a list
        # of axes: a list is a second bookkeeping of the derivation above and
        # drifts the day an axis is added -- which is exactly how the first
        # attempt at this answer (``is_mla_model`` alone) refused every write
        # from an MLA PP stage 1 and from attn_cp rank 1, whose suffixes carry
        # a rank term the tp-only exemption never touches.
        #
        # ``_evictor.reserve`` is the one consumer: a non-owner writing a path
        # only it names holds bytes nobody else writes, and refusing it is a
        # carrier that moves nothing (see
        # ``pdflip_store_gates.owner_write_covers_whole_file``).
        rank0 = dict(g, tp_rank=0, pp_rank=0, attn_cp_rank=0)
        (
            rank0_config_suffix,
            rank0_kv_config_suffix,
            rank0_draft_config_suffix,
        ) = self._build_key_suffixes(rank0)
        self._config_suffix_is_group_wide = self.config_suffix == rank0_config_suffix
        self._kv_config_suffix_is_group_wide = (
            self.kv_config_suffix == rank0_kv_config_suffix
        )
        self._draft_config_suffix_is_group_wide = (
            self.draft_config_suffix == rank0_draft_config_suffix
        )

    def _group_scan_suffixes(self) -> Tuple[str, ...]:
        """Every suffix ANY rank of this group can write into the directory.

        THE EVICTION POPULATION OF A SOLE OWNER IS THE GROUP'S, NOT ITS OWN.
        F7 elects exactly one evictor per shared-key group; that owner's scan
        filter was still its own ``(config_suffix, kv_config_suffix)`` pair, so
        every OTHER rank's suffixed bytes -- its draft/NEXTN pages, its
        component/SWA pages, and every key falling to the default branch of
        ``_suffix_for_key`` -- were admitted by ``reserve`` and then indexed by
        nobody. Measured at 69447a36 on group D (tp_size=3, canonical page on,
        40 own draft pages per rank): 120 files on disk, 40 in the owner's
        index. Only ``min_free_space`` still acted, and it stops the whole
        carrier rather than the drafts.

        DERIVED, NOT LISTED. The same pure ``_build_key_suffixes`` runs once
        per rank triple of the three axes the geometry already carries, so an
        axis added later is covered the day it is added -- the same reason
        ``_derive_key_suffixes`` answers the group-wide question by comparison
        rather than by a list of shapes. The product is the group's world size
        (3 under Weg 2's P and D shapes), walked once at construction.

        Stable for the life of the store: ``install_canonical_windows`` refuses
        to switch the canonical format on or off, and the geometry terms never
        move, so the re-derivation at the cutover cannot change these strings.
        """
        return self._scan_suffixes_of(self._key_geom)

    def _old_scan_suffixes(self) -> Tuple[str, ...]:
        """The same names under the rules before the present one (``l3_key_rule``): nobody reads such a file any more, the owner of the index still counts it and takes it first."""
        g = self._key_geom
        return tuple(dict.fromkeys(s for i in _l3_rule.older(str(g.get("identity_hash") or "")) for s in self._scan_suffixes_of(dict(g, identity_hash=i))))

    def _former_suffixes(self, shared_keys: bool) -> Tuple[str, ...]:
        """The suffixes this group's servers wrote this store under before and write no more: another split over the cards moves the identity in every name (``compute_model_identity_hash``). From the group's own records:
        what they named last, and what they had left behind by then (``were``). None that a group writes today is among them."""
        group = self._l3p_group()
        if not shared_keys or not group or not self._l3p_persistent_dir():
            return ()
        had: List[str] = []
        today = list(self._group_scan_suffixes())
        for name in sorted(os.listdir(self.file_path)):
            if not (name.startswith("L3_SUFFIXES.") and name.endswith(".json")):
                continue
            try:
                with open(os.path.join(self.file_path, name)) as f:
                    rec = json.load(f)
                if rec.get("group") == group:
                    had += [str(x) for k in ("suffixes", "were") for x in rec.get(k, ())]
                else:
                    today += [str(x) for x in rec.get("suffixes", ())]
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        now = set(_l3_rule.of_every_rule(today))
        return tuple(x for x in _l3_rule.of_every_rule(had) if x not in now)

    def _good_scan_suffixes(self, shared_keys: bool) -> Dict[str, str]:
        """The suffixes of the rules whose pages are still right -> what the present rule makes of each (the same geometry, the identity's marker apart)."""
        g, ident = self._key_geom, str(self._key_geom.get("identity_hash") or "")
        of = self._scan_suffixes_of if shared_keys else lambda x: tuple(self._build_key_suffixes(x)[:2])
        return {old: new for i in _l3_rule.still_good(ident) for old, new in zip(of(dict(g, identity_hash=i)), of(g)) if old != new}

    def _scan_suffixes_of(self, g: dict) -> Tuple[str, ...]:
        suffixes = []
        for tp_rank in range(max(1, int(g["tp_size"]))):
            for pp_rank in range(max(1, int(g["pp_size"]))):
                for cp_rank in range(max(1, int(g["attn_cp_size"]))):
                    cfg, kv, draft = self._build_key_suffixes(
                        dict(
                            g,
                            tp_rank=tp_rank,
                            pp_rank=pp_rank,
                            attn_cp_rank=cp_rank,
                        )
                    )
                    suffixes.append(cfg)
                    suffixes.append(kv)
                    suffixes.append(draft)
        return tuple(dict.fromkeys(s for s in suffixes if s))

    def _build_key_suffixes(self, g: dict) -> Tuple[str, str, str]:
        """(config_suffix, kv_config_suffix, draft_config_suffix) for ``g``.

        Pure in ``g``, so the caller above can run it a second time with the
        rank terms zeroed and learn, from the derivation itself, whether this
        rank's suffix is the group's or its own.

        The DRAFT suffix drops ``_{tp_rank}_{tp_size}`` and
        ``_{pp_size}_{pp_rank}`` exactly while the canonical draft window is
        installed -- the rule ("the key carries exactly the geometry the
        bytes still depend on") applied to a page that is then full-head and
        full-draft-layer. Without the window it is byte-identical to
        ``config_suffix``, which is what every draft key carried before.
        """
        config_suffix = f"_{g['model_name']}"
        kv_config_suffix = f"_{g['model_name']}"
        draft_config_suffix = f"_{g['model_name']}"
        draft_neutral = self.canonical_draft_page is not None
        if g["identity_hash"]:
            config_suffix += f"_{g['identity_hash']}"
            kv_config_suffix += f"_{g['identity_hash']}"
            draft_config_suffix += f"_{g['identity_hash']}"
        if not g["is_mla_model"]:
            config_suffix += f"_{g['tp_rank']}_{g['tp_size']}"
            if not self.dcp_owner_mode and self.canonical_kv_page is None:
                kv_config_suffix += f"_{g['tp_rank']}_{g['tp_size']}"
            if not draft_neutral:
                draft_config_suffix += f"_{g['tp_rank']}_{g['tp_size']}"
        if g["enable_pp"]:
            config_suffix += f"_{g['pp_size']}_{g['pp_rank']}"
            if self.canonical_kv_page is None:
                kv_config_suffix += f"_{g['pp_size']}_{g['pp_rank']}"
            if not draft_neutral:
                draft_config_suffix += f"_{g['pp_size']}_{g['pp_rank']}"
        if g["attn_cp_size"] > 1:
            config_suffix += f"_cp{g['attn_cp_rank']}_{g['attn_cp_size']}"
            kv_config_suffix += f"_cp{g['attn_cp_rank']}_{g['attn_cp_size']}"
            draft_config_suffix += f"_cp{g['attn_cp_rank']}_{g['attn_cp_size']}"
        return config_suffix, kv_config_suffix, draft_config_suffix

    def _suffix_for_key(self, key: str) -> Tuple[str, bool]:
        """The suffix this key carries, and whether every rank names that path.

        ONE branch, two answers, because the second question is only ever
        asked about a path the first one chose. Splitting them would leave a
        write admitted under the group-wide answer for the config suffix while
        the bytes landed on the kv-suffixed path, or the reverse.
        """
        if self._is_draft_key(key):
            return self.draft_config_suffix, self._draft_config_suffix_is_group_wide
        if (
            self.dcp_owner_mode or self.canonical_kv_page is not None
        ) and self._is_shared_kv_key(key):
            return self.kv_config_suffix, self._kv_config_suffix_is_group_wide
        if self._is_shared_mamba_key(key) or self._is_qsa_key(key):
            return self.kv_config_suffix, self._kv_config_suffix_is_group_wide
        return self.config_suffix, self._config_suffix_is_group_wide

    def _get_suffixed_key(self, key: str) -> str:
        return key + self._suffix_for_key(key)[0]

    def _get_component_key(self, key: str, component_name: Optional[str] = None) -> str:
        """The LOOKUP-side component key.

        #1062 CORRECTION -- THE COMMENT THAT STOOD HERE LIED, and it is the
        instrument-text-lies class, so it is replaced rather than amended. It
        claimed to be "The ONE funnel every store key goes through, READ AND
        WRITE ALIKE (6 call sites)", and the #969G probe that sat here was built
        on that claim to answer "does the re-admission ask for the SAME key the
        retention wrote".

        STATICALLY THERE ARE FIVE CALL SITES AND NOT ONE OF THEM WRITES:
        ``_get_component_path`` (:1244), ``_collect_existing_component_keys``
        (:1546, :1549), ``batch_exists_v2`` (:1686, :1694) -- all lookup or
        existence. Confirmed on metal: across boot 30 the only callers the probe
        ever observed were ``_collect_existing_component_keys``, ``has_component``
        and a ``<genexpr>``. So the probe could never see a write key, and its
        never-observed difference was a property of ITS PLACEMENT, not of the
        code -- the indicator law, exactly.

        The probe therefore moved DOWN to ``_log_key``, which IS symmetric
        (``_write_page`` and ``_read_page`` both call it). This function keeps
        its arithmetic unchanged.
        """
        if component_name is None or component_name in ("__default__", PoolName.KV):
            out = self._get_suffixed_key(key)
        else:
            out = self._get_suffixed_key(f"{key}.{component_name}")
        # TRACED AGAIN, BUT LABELLED HONESTLY THIS TIME. The set
        # comparison boot 35 exists for needs BOTH funnels: `_log_key` carries
        # the page IO (`_write_page`/`_read_page`), while the EXISTENCE query
        # that produces `storage_hit=0` -- `batch_exists` ->
        # `_collect_existing_component_keys` / `batch_exists_v2` -- comes
        # through HERE and never touches `_log_key`. Tracing only the first
        # would have compared writes against writes.
        # Same counter and same cap as `_log_key`, so the two directions share
        # one denominator and one suppressed count.
        _969g_trace("lookup", str(component_name), out)
        return out

    def _sharded_path(self, stem: str) -> str:
        """Path of the file that holds page ``stem``, or that a new one would have. A NEW file: :meth:`_new_path`."""
        kept = getattr(self, "_kept", None)
        name = kept.get(stem, stem) if kept else stem       # (a file of an earlier rule whose pages are still right keeps its name)
        return os.path.join(self.file_path, page_shard(name), f"{name}.bin")

    def _new_path(self, stem: str) -> str:
        """Path a writer of ``stem`` takes. A new file is always of the present rule. Where a file of an earlier one holds the page, and is there, it is that file's: the writer finds the page complete and
        leaves it, as it leaves every other (the write-behind asks the shared index, and right behind a start that one is not filled yet)."""
        if stem in (getattr(self, "_kept", None) or ()):
            path = self._sharded_path(stem)
            if os.path.exists(path):
                return path
            self._evictor.let_go(stem)
        return self._sharded_path(stem)

    def _flat_path(self, stem: str) -> str:
        """Pre-sharding path for ``stem`` (read-only compatibility)."""
        return os.path.join(self.file_path, f"{stem}.bin")

    def _flat_layout_present(self) -> bool:
        """Does this directory still hold pre-sharding flat ``.bin`` files?

        Decided ONCE per backend from one scandir of the top directory (256
        shard dirs at most): new writes are always sharded, so a False never
        turns True again, and a True that later turns False costs exactly one
        extra stat per probe. Before this, every presence probe and every
        read paid a second ``exists`` on the flat path of a file that has not
        existed in that layout since the migration.
        """
        present = getattr(self, "_legacy_flat", None)
        if present is None:
            present = False
            try:
                with os.scandir(self.file_path) as it:
                    for entry in it:
                        if entry.name.endswith(".bin") and not entry.is_dir():
                            present = True
                            break
            except OSError:
                present = False
            self._legacy_flat = present
        return present

    def _stat_stem(self, stem: str):
        """``(path, size)`` of the file serving ``stem``, or None: ONE stat.

        Profiled on boot xsn132 (2026-09-15, py-spy on D TP0): the prefetch
        issuer spent 691 of 710 samples in ``batch_exists_v2``, 533 of them
        in ``os.path.exists`` -- the probe of one stem cost exists(sharded) +
        exists(flat) + exists(sharded) again + getsize, four syscalls, and a
        prefix of 11k tokens probes 33k stems (KV, mamba, draft). Measured on
        the store: 11.5 us a stem as written, 2.7 us as one stat.
        """
        sharded = self._sharded_path(stem)
        try:
            return sharded, os.stat(sharded).st_size
        except OSError:
            pass
        if self._flat_layout_present():
            flat = self._flat_path(stem)
            try:
                return flat, os.stat(flat).st_size
            except OSError:
                pass
        return None

    def _existing_path(self, stem: str) -> str:
        """Where ``stem`` currently lives: sharded if present, else the legacy
        flat path if present, else the sharded path it would be written to.

        Read-through migration: a directory written before sharding keeps
        serving hits and its files stay evictable, while every new write is
        sharded. Nothing rewrites or moves the old files.
        """
        found = self._stat_stem(stem)
        return found[0] if found is not None else self._sharded_path(stem)

    def _stem_exists(self, stem: str) -> bool:
        """True when ``stem`` is on disk, sharded or in the legacy flat layout."""
        return self._stat_stem(stem) is not None

    def _ensure_shard_dir(self, path: str) -> None:
        """Create the shard directory of ``path`` once per shard."""
        shard = os.path.dirname(path)
        if shard in self._known_shards:
            return
        os.makedirs(shard, exist_ok=True)
        self._known_shards.add(shard)

    def _iter_existing_files(self):
        """(stem, stat) for every ``.bin`` under the storage directory.

        Walks the shard directories and the storage directory itself, so a
        directory that predates sharding is picked up unchanged.
        """
        try:
            with os.scandir(self.file_path) as it:
                top = list(it)
        except FileNotFoundError:
            return
        for entry in top:
            if entry.is_dir():
                try:
                    with os.scandir(entry.path) as shard_it:
                        shard_entries = list(shard_it)
                except OSError:
                    continue
                for sub in shard_entries:
                    if not sub.name.endswith(".bin"):
                        continue
                    try:
                        yield sub.name[:-4], sub.stat()
                    except OSError:
                        continue
            elif entry.name.endswith(".bin"):
                try:
                    yield entry.name[:-4], entry.stat()
                except OSError:
                    continue

    def _iter_staging_files(self):
        """``stat`` for every non-``.bin`` regular file under the store.

        SHOULD_FIX 8 -- THE COMPONENT THE CAP COULD NOT SEE AT ALL.
        ``_iter_existing_files`` yields ``.bin`` only, so the evictor's
        ``seen_bytes`` -- and therefore the operator's ``max_size`` -- excluded
        the ``<final>.tmp.<uuid>`` staging files every write passes through and
        the orphaned canonical partials, both of which sit on the same
        filesystem under the same cap. Those are reaped BY AGE AT ATTACH ONLY
        (``_partial_ttl_s`` / ``sweep_partials``), and under Weg 2 the process
        attaches once and runs for hours, so between attaches the component is
        unbounded.

        BY MEASUREMENT, NOT BY NAME: anything under this directory that is not
        a ``.bin`` occupies the cap's filesystem, whatever the writer called
        it. Naming ``.tmp.`` explicitly would bound only the class we happened
        to think of, which is the population bug this ticket IS.

        A SECOND ``scandir`` PASS, PRICED: the shard directories are read
        twice, but ``os.stat`` -- the expensive half -- runs only on the
        non-``.bin`` entries, which are few. Folding it into the ``.bin`` walk
        would change ``iter_existing``'s contract, which three other callers
        share.
        """
        try:
            with os.scandir(self.file_path) as it:
                top = list(it)
        except FileNotFoundError:
            return
        for entry in top:
            if entry.is_dir():
                try:
                    with os.scandir(entry.path) as shard_it:
                        shard_entries = list(shard_it)
                except OSError:
                    continue
                for sub in shard_entries:
                    if sub.name.endswith(".bin") or sub.is_dir():
                        continue
                    try:
                        yield sub.stat()
                    except OSError:
                        continue
            elif not entry.name.endswith(".bin"):
                try:
                    yield entry.stat()
                except OSError:
                    continue

    def _get_component_path(
        self, key: str, component_name: Optional[str] = None
    ) -> str:
        return self._existing_path(self._get_component_key(key, component_name))

    def _scan_existing_files_to_metadata_cache(self) -> None:
        for stem, _st in self._iter_existing_files():
            # Only files belonging to this rank/model. Shared KV files
            # (dcp_owner_mode on the token axis, on the layer axis) carry
            # the geometry-free kv_config_suffix instead.
            if stem.endswith(self.config_suffix) or (
                (
                    self.dcp_owner_mode
                    or self.canonical_kv_page is not None
                    or self.canonical_mamba_blob is not None
                )
                and stem.endswith(self.kv_config_suffix)
            ):
                self.metadata_cache.add(stem)




    def _canonical_space_check(self, need_bytes: int) -> None:
        """Refuse a canonical write that would take the store below the floor."""
        from flliper.srt.mem_cache.canonical_page_store import ensure_space

        ensure_space(self.file_path, need_bytes, self._space_floor_bytes)

    def _canonical_window(self, key: str):
        """The canonical window serving this key, or None for the normal path.

        One dispatch for three pools: the KV page's window in its generic
        one-extent form, the mamba blob's extent window, or the draft
        page's head window while one is installed. A draft key NEVER takes
        the KV window -- without a draft window it stays on the per-rank
        path -- and any other component pool keeps its per-rank key because
        no canonical form is defined for it.
        """
        if self._is_draft_key(key):
            return self.canonical_draft_page
        if self._canonical_kv_extents is not None and self._is_shared_kv_key(key):
            return self._canonical_kv_extents
        if self._is_shared_mamba_key(key):
            return self.canonical_mamba_blob
        if self._is_qsa_key(key):
            return self.canonical_qsa_page
        return None

    def _get_canonical_slice(
        self, key: str, window, target_location: torch.Tensor
    ) -> torch.Tensor | None:
        """Cut this rank's extents out of the canonical blob.

        Both phases arrive here with the SAME key and leave with different
        bytes: a PP stage takes the byte ranges of the layers it owns, a TP rank
        takes its head channels across every layer. That is the read-time cut
        the token axis already does for kv-heads, on the other two axes.
        """
        from flliper.srt.mem_cache.canonical_page_store import read_extents

        suffixed = self._get_suffixed_key(key)
        tensor_path = self._existing_path(suffixed)
        try:
            whole = _whole_page_io(window, target_location)
            if whole is not None:       # PAGE-SUM: a whole page is read by those who can check it
                total = int(window.total_bytes)
                status = whole.read_pages([tensor_path], [total], [((0, total),)], [int(target_location.data_ptr())], False)[0]
                served = status == 0 and self._l3_state_right(suffixed, tensor_path, target_location, window)
                if status == 5:
                    self._l3_page_wrong(suffixed, tensor_path, "get")
            else:
                served = read_extents(tensor_path, window, target_location)
        except CanonicalPageError as e:
            # A geometry that cannot cut this blob is a configuration error, not
            # a cache miss. Loud and per-page rather than raised, because this
            # runs on the prefetch worker and a dead worker is a wedge.
            logger.error("Canonical read refused for %s: %s", key, e)
            return None
        if not served:
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            return None
        self._evictor.touch(suffixed, tensor_path)
        if self.metadata_cache is not None:
            self.metadata_cache.add(suffixed)
        return target_location

    def _set_canonical_slice(self, key: str, window, value: torch.Tensor) -> bool:
        """Deposit this rank's extents into the canonical blob.

        The blob becomes visible only once every byte is present, so a writer
        acting alone leaves nothing readable behind -- see
        ``canonical_page_store`` for the marker and the rename.
        """
        from flliper.srt.mem_cache.canonical_page_store import write_extents

        suffixed = self._get_suffixed_key(key)
        # THE THIRD WRITE PATH, and the one that actually carries the KV
        # bytes. Neither traced funnel saw it: `_log_key` covers the v2 page IO
        # and `_get_component_key` covers lookups, while the canonical slice
        # writes through `_get_suffixed_key` DIRECTLY. Boot 35 measured
        # io_unique=1 / lookup_unique=19999 / intersection=0 -- a number that
        # looked like a finding and was an artefact of this blind spot.
        _969g_trace("write", "canonical", suffixed)
        if self.exists(key):
            # A complete blob is content-addressed: it already holds exactly
            # these bytes. Refresh recency, write nothing.
            self._touch_present([suffixed])
            return True

        tensor_path = self._new_path(suffixed)
        reserved = False
        try:
            # Charged per SLICE: the writers together account for one blob, and
            # the one that completes it has ``commit`` correct the estimate to
            # the file's real allocation.
            if not self._evictor.reserve(
                suffixed,
                window.payload_bytes,
                key=key,
                # An extent write is a PART by construction: this rank
                # deposits its layers (PP) or its head channels (TP) and the
                # blob becomes readable only when the last byte lands. The
                # storage owner's write never covers it, so the owner gate
                # must not apply -- refusing here is a blob that never
                # completes, which reads as a cold cache and never raises.
                owner_writes_whole_file=owner_write_covers_whole_file(
                    is_mla_model=self._key_geom["is_mla_model"],
                    canonical_extent_write=True,
                ),
            ):
                return False
            reserved = True
            self._ensure_shard_dir(tensor_path)
            result = write_extents(
                tensor_path, window, value, space_check=self._canonical_space_check
            )
            _enter(self._evictor, suffixed, 2 if result.already_complete else 0)
            if (
                result.completed or result.already_complete
            ) and self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
        except Exception as e:
            logger.error(f"Failed to save canonical slice for {key}: {e}")
            if reserved:
                self._evictor.abort(suffixed)
            return False

    def pause_background_eviction(self) -> None:
        """L3 evict off-path (NF review 2/3): the SLEEP hold -- park the background evictor before this group sleeps
        (the sibling owns the store from its wake on; two owners never evict at once, ``rescan``). Lifted only by
        the wake's ``rescan_eviction_index``. No-op without the evictor thread; a drain that does not complete is
        the named stop ``PdFlipL3EvictorPauseRefused`` (raised, never swallowed)."""
        _sleep = getattr(self._evictor, "pause_for_sleep", None)
        if _sleep is not None:
            _sleep()

    def rescan_eviction_index(self) -> dict:
        """Re-read the store directory into the LRU index (Weg 2 wake path).

        ONE CALLER ONLY (NF review 4 (2)): the wake path, ``SchedulerWeightUpdaterManager._pdflip_rescan_store_index``
        (weight_updater, resume_memory_occupation). With FLLIPER_HICACHE_FILE_BACKEND_EVICT_OFFPATH on, this call is
        also what lifts the background evictor's SLEEP hold; a second caller during dormancy would lift it too and
        let the sleeping owner evict on the store its sibling owns.

        Called when this group wakes. Two groups share one directory and only
        one of them is awake at a time, so the sibling's writes accumulated
        entirely outside this process's index while it slept; evicting against
        that index would evict against a snapshot of the past. A no-op for a
        non-owner or an unbounded store.

        MAY RAISE ``PdFlipStoreIndexBlind`` (W8b): the rebuilt index is graded
        against the directory it just read, and the wake is the moment that
        grading has a denominator -- at boot this store can be empty, where
        coverage is 1.0 over zero bytes. A caller on the wake path must let it
        propagate; a cap enforced over a fraction of the sole carrier is not a
        cap, and continuing would spend the group's awake phase evicting
        against numbers that do not describe the disk.

        AND MUST ESCALATE IT GROUP-FATALLY: the wake caller turns this raise
        into W4 ``PdFlipWakeRefused`` -- a group-fatal STOP with no retry (spec
        §5, which places the wake refusal at the launcher for exactly this
        reason). The raise is still the eviction owner's alone, but no longer
        for the reason recorded at fix 2 ("a non-owner grades a different
        population"): the scan filter is now the GROUP's suffix set, so the
        census is a property of the directory and the geometry and every rank
        would grade it identically -- which is why the ATTACH-time grading has
        moved above the owner-only early return in ``LRUFileEvictor.__init__``
        and the ranks refuse together there. What keeps the WAKE verdict
        single is that only the owner holds an index to rebuild; the others
        return without walking the directory, and giving them a walk on every
        wake would buy nothing but the walk. So a rank that dies HERE alone
        while its siblings wake on is still the disagreement §0 forbids
        ("STOP, never compensation"), and the escalation above is what closes
        it.

        WIRED (fix 2 round 2), and NOT as a ``raise`` on the caller's
        line -- that was fix 2's first cut and it performed exactly the
        rank-local death this paragraph forbids, under a docstring claiming
        otherwise. ``SchedulerWeightUpdaterManager._pdflip_rescan_store_index``
        RECORDS the refusal in ``pdflip_store_rescan_failure``, and
        ``resume_memory_occupation`` votes it through the C15 ok-bit of the
        group fence that already closes the resume leg: every rank joins,
        the verdict is all-gathered, any False raises ``PdFlipRankDisagree``
        on all of them. No new collective and no rank left running.
        """
        return self._evictor.rescan()

    def install_canonical_windows(
        self, kv_page, mamba_blob, draft_page=None, qsa_page=None
    ) -> None:
        """(0828): swap this backend's read/write-time cut.

        Called by ``HiCacheController.rebind_canonical_windows`` at the flip
        cutover, AFTER the pool rebind committed, with windows derived
        from the pools now bound. The store's bytes never move -- one
        canonical file per key, every phase cutting its own extents out of it
        -- only WHICH extents this rank reads and writes changes with the
        phase.

        Never a format transition: window presence decides the KEY shape
        (`_get_suffixed_key`), so flipping the format on or off here would
        silently re-key a live store and strand every page written under the
        other rule. Likewise the canonical TOTAL is a model constant: a
        different total is a different page format, not another phase's cut
        of the same one.

        The DRAFT slot has one more legal transition: its FIRST install
        (None -> window). The draft pool binds after the storage config is
        built (`HiCacheStorageConfig.canonical_draft_page` has no writer in
        the tree), so `HiCacheController._install_canonical_draft_window`
        installs the third slot from `set_draft_kv_pool`, at registration,
        before this process wrote a single page -- there is no live store to
        re-key yet (spec G1/Q8; boot weg2dk1 review). Switching the slot OFF
        over an installed window, and a `total_bytes` change, stay refusals.
        """
        if (
            (kv_page is None) != (self.canonical_kv_page is None)
            or ((mamba_blob is None) != (self.canonical_mamba_blob is None))
            or (draft_page is None and self.canonical_draft_page is not None)
        ):
            # qsa_page=None means UNCHANGED, not "switch off": the draft
            # install (`_install_canonical_draft_window`) passes only its own
            # slot, and fnFL2x55 died on every P stage at exactly that call.
            raise CanonicalPageError(
                "refusing to switch the canonical format on or off at a "
                "cutover: window presence decides the key shape, and "
                "re-keying a live store strands every page written under "
                "the other rule."
            )
        if (
            qsa_page is not None
            and self.canonical_qsa_page is not None
            and int(qsa_page.total_bytes) != int(self.canonical_qsa_page.total_bytes)
        ):
            raise CanonicalPageError(
                f"refusing to install a QSA index window of a "
                f"{qsa_page.total_bytes}-byte page over a store keyed for "
                f"{self.canonical_qsa_page.total_bytes}-byte index pages."
            )
        if kv_page is None:
            return
        if int(kv_page.spec.page_bytes) != int(
            self.canonical_kv_page.spec.page_bytes
        ):
            raise CanonicalPageError(
                f"refusing to install a KV window of a "
                f"{kv_page.spec.page_bytes}-byte page over a store keyed for "
                f"{self.canonical_kv_page.spec.page_bytes}-byte pages: that "
                "is a different page format, not another phase's cut."
            )
        if mamba_blob is not None and int(mamba_blob.total_bytes) != int(
            self.canonical_mamba_blob.total_bytes
        ):
            raise CanonicalPageError(
                f"refusing to install a mamba window of a "
                f"{mamba_blob.total_bytes}-byte blob over a store keyed for "
                f"{self.canonical_mamba_blob.total_bytes}-byte blobs."
            )
        if (
            draft_page is not None
            and self.canonical_draft_page is not None
            and int(draft_page.total_bytes) != int(self.canonical_draft_page.total_bytes)
        ):
            raise CanonicalPageError(
                f"refusing to install a draft window of a "
                f"{draft_page.total_bytes}-byte page over a store keyed for "
                f"{self.canonical_draft_page.total_bytes}-byte draft pages."
            )
        self.canonical_kv_page = kv_page
        self._canonical_kv_extents = kv_extents_for(kv_page, self._kv_owner_rows)
        self.canonical_mamba_blob = mamba_blob
        self.canonical_draft_page = draft_page
        if qsa_page is not None:
            self.canonical_qsa_page = qsa_page
        # #969F: THE FACT THE KEY SUFFIX DEPENDS ON JUST CHANGED. Re-derive it
        # here, at the one place that changes it, so there is a single
        # derivation function and no second moment. Without this the store
        # keeps the pre-canonical, geometry-bearing key and every page written
        # before a flip is unreachable after it.
        self._derive_key_suffixes()
        self._l3_times_ways()

    def get(
        self,
        key: str,
        target_location: torch.Tensor,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        window = self._canonical_window(key)
        if isinstance(window, CanonicalAbstainWindow):
            # S4b (F14): no token rows of this page live on this rank;
            # the owners read theirs, the group's MIN decides the hit.
            return target_location
        if window is not None:
            # The shared arena first (the extra-pool route batch_get_v2 ->
            # _read_page -> get reads one page at a time; boot-xsn142 class:
            # a mamba blob completed in the arena is invisible to a disk
            # read), then the disk. The C arena packs extents front to back,
            # so an identity-addressed window (owner rows) reads the disk.
            if (
                not window.identity
                and self._arena_dir()
                and target_location is not None
                and target_location.is_contiguous()
                and int(target_location.numel()) * int(target_location.element_size())
                == int(window.payload_bytes)
            ):
                arena = self._arena_for(int(window.total_bytes))
                if arena is not None:
                    suffixed = self._get_suffixed_key(key)
                    st = arena.read([suffixed], [int(window.total_bytes)],
                                    [tuple(window.extents)], [int(target_location.data_ptr())])[0]
                    if st == 0:
                        if self.metadata_cache is not None:
                            self.metadata_cache.add(suffixed)
                        return target_location
            return self._get_canonical_slice(key, window, target_location)
        suffixed = self._get_suffixed_key(key)
        tensor_path = self._existing_path(suffixed)
        try:
            expected = target_location.numel() * target_location.element_size()
            with open(tensor_path, "rb", buffering=0, opener=open_to_read) as f:
                buf = memoryview(target_location.view(torch.uint8).contiguous().numpy())
                # An unbuffered readinto is one syscall and may legitimately
                # return short on a large page -- loop until the page is whole
                # or the file really is truncated. KV pages (tens of KiB) never
                # hit this; component pages do (a Mamba/GDN state page is tens
                # of MiB), and a partial recurrent state is the worst possible
                # thing to hand back.
                got = 0
                while got < expected:
                    n = f.readinto(buf[got:])
                    if not n:
                        break
                    got += n
                if got != expected:
                    raise IOError(
                        f"Short read for {suffixed}: {got} of {expected} bytes"
                    )
            self._evictor.touch(suffixed, tensor_path)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return target_location
        except FileNotFoundError:
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            logger.warning(f"Failed to fetch {key} from HiCacheFile storage.")
            return None

    def batch_get(
        self,
        keys: List[str],
        target_locations: List[torch.Tensor],
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        """Canonical-window keys are read in ONE C call per batch.

        Per page the Python path is open/fstat/pread/close + the evictor's
        utime + a stat for the path, six GIL hand-offs; beside a busy main
        thread each costs up to the switch interval. The helper does the
        same syscalls for the whole batch under one release of the GIL, and
        the evictor's in-memory LRU is updated afterwards without a second
        utime. Keys without a canonical window, targets the window cannot
        fill, and the legacy flat layout take ``get`` exactly as before.
        """
        targets = list(target_locations or [None] * len(keys))
        results: List[torch.Tensor | None] = [None] * len(keys)
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        pio = _load_pageio()
        plan = []
        for i, (key, target) in enumerate(zip(keys, targets)):
            window = self._canonical_window(key) if pio is not None else None
            if isinstance(window, CanonicalAbstainWindow):
                results[i] = target  # S4b (F14): no rows here
                continue
            if (
                window is None
                or window.identity  # S4b: the C reader packs extents
                or target is None
                or not target.is_contiguous()
                or int(target.numel()) * int(target.element_size())
                != int(window.payload_bytes)
            ):
                results[i] = self.get(key, target)
                continue
            suffixed = self._get_suffixed_key(key)
            plan.append((i, key, suffixed, self._sharded_path(suffixed), window, target))
        if not plan:
            return results
        touch = bool(getattr(self._evictor, "_eviction_enabled", True))
        # The shared arena first: a page another rank completed there is
        # served from RAM, no file I/O and no per-process staging.
        if self._arena_dir():
            # one arena call per width for the whole batch (it was one
            # per page -- the extra pools' index pages pay it per page).
            still = []
            by_arena: dict = {}
            for entry in plan:
                arena = self._arena_for(int(entry[4].total_bytes))
                if arena is None:
                    still.append(entry)
                    continue
                by_arena.setdefault(id(arena), (arena, []))[1].append(entry)
            for arena, entries in by_arena.values():
                sts = arena.read(
                    [e[2] for e in entries], [int(e[4].total_bytes) for e in entries],
                    [tuple(e[4].extents) for e in entries], [int(e[5].data_ptr()) for e in entries],
                )
                for entry, st in zip(entries, sts):
                    i, key, suffixed, path, window, target = entry
                    if st == 0:
                        if self.metadata_cache is not None:
                            self.metadata_cache.add(suffixed)
                        results[i] = target
                    else:
                        still.append(entry)
            still.sort(key=lambda e: e[0])
            plan = still
            if not plan:
                return results
        statuses = _read_windows(
            pio,
            [p[3] for p in plan],
            [int(p[4].total_bytes) for p in plan],
            [tuple(p[4].extents) for p in plan],
            [int(p[5].data_ptr()) for p in plan],
            touch,
        )
        for k, (p, status) in enumerate(zip(plan, statuses)):
            if status == 5:             # PAGE-SUM: a miss
                self._l3_page_wrong(p[2], p[3], "get")
            elif status == 0 and p[4].total_bytes >= L3_CSUM_MIN_BYTES and not self._l3_state_right(p[2], p[3], p[5], p[4]):
                statuses[k] = 5
        if self._arena_dir():
            # a disk hit is promoted into the arena so the next rank reads RAM
            # (L3-ONE-CALL: a block of pages a call, not a page; pages the full arena refused get one more try behind the eviction)
            hits: dict = {}
            for (i, key, suffixed, path, window, target), status in zip(plan, statuses):
                if status == 0:
                    hits.setdefault(int(window.total_bytes), []).append((suffixed, window, target))
            for width, pages in hits.items():
                arena = self._arena_for(width)
                for a in range(0, len(pages) if arena is not None else 0, 256):
                    full = _promote(arena, width, pages[a:a + 256])
                    if full:
                        self._arena_evict_to_disk(arena, 256)
                        _promote(arena, width, full)
        read = [(p[2], p[3]) for p, status in zip(plan, statuses) if status == 0]
        _many = getattr(self._evictor, "touch_many", None)
        if callable(_many):
            _many(read, mtime=False)
        for (i, key, suffixed, path, window, target), status in zip(plan, statuses):
            if status == 0:
                if not callable(_many):
                    self._evictor.touch(suffixed, path, mtime=False)
                if self.metadata_cache is not None:
                    self.metadata_cache.add(suffixed)
                results[i] = target
            elif status == 1 and self._flat_layout_present():
                # Not in the sharded layout: the per-key path knows the flat one.
                results[i] = self.get(key, target)
            else:
                if status != 1:
                    self._1402_n = getattr(self, "_1402_n", 0) + 1
                    if self._1402_n <= 8 or self._1402_n % 256 == 0:
                        logger.warning(
                            "[#1402 pageio] canonical %s %s refused (status=%d: "
                            "2=width mismatch, 3=short read, 4=io error, 5=not the bytes that were written; n=%d)",
                            window.label,
                            os.path.basename(path),
                            int(status),
                            self._1402_n,
                        )
                if self.metadata_cache is not None:
                    self.metadata_cache.remove(suffixed)
                results[i] = None
        return results

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        window = self._canonical_window(key)
        if isinstance(window, CanonicalAbstainWindow):
            return True  # S4b (F14): the owners write this page's rows
        if window is not None:
            return self._set_canonical_slice(key, window, value)
        suffixed = self._get_suffixed_key(key)
        # The plain write path; `batch_set` funnels through here.
        _969g_trace("write", "plain", suffixed)

        # Fast path: same key already on disk. Refresh recency and skip rewrite.
        if self.exists(key):
            logger.debug(f"Key {key} already exists. Skipped.")
            self._touch_present([suffixed])
            return True

        # New pages are always sharded, whatever the directory looked like before.
        tensor_path = self._new_path(suffixed)

        tmp_path = None
        reserved = False
        try:
            value_bytes = value.numel() * value.element_size()
            # Ask the evictor to admit + reserve disk space (evicting if
            # needed). Whether a non-owner may write is a question about THIS
            # FILE, not about this rank: when every rank of the group names
            # this same path AND the model is rank-replicated, the owner's
            # write already puts every byte there; where the suffix carries a
            # rank term -- this rank's tp shard, its PP stage, its attn-cp
            # rank -- the owner never writes this path at all.
            if not self._evictor.reserve(
                suffixed,
                value_bytes,
                key=key,
                owner_writes_whole_file=owner_write_covers_whole_file(
                    is_mla_model=self._key_geom["is_mla_model"],
                    path_is_group_wide=self._suffix_for_key(key)[1],
                ),
            ):
                return False
            reserved = True

            self._ensure_shard_dir(tensor_path)
            tmp_path = self._tmp_path_for(tensor_path)
            value.contiguous().view(dtype=torch.uint8).numpy().tofile(tmp_path)
            os.replace(tmp_path, tensor_path)
            self._evictor.commit(suffixed)
            if self.metadata_cache is not None:
                self.metadata_cache.add(suffixed)
            return True
        except Exception as e:
            logger.error(f"Failed to save tensor {key}: {e}")
            # Roll back the reservation and clean up any half-written file.
            if reserved:
                self._evictor.abort(suffixed)
            if tmp_path is not None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if self.metadata_cache is not None:
                self.metadata_cache.remove(suffixed)
            return False

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        return all(self._batch_set_each(keys, values))

    def _batch_set_each(self, keys: List[str], values) -> List[bool]:
        """Canonical-window keys are written in ONE C call per batch.

        The same protocol as ``write_extents`` (part file + flock, marker
        sidecar, rename on completion), page by page under one release of
        the GIL -- py-spy on P PP0 (xsn134) had the backup thread in the
        per-page syscalls of the publish sweep for the whole in-flip window
        and the P->D drain at 10.5 s. The evictor's reserve/commit/abort
        bookkeeping and the metadata cache are unchanged per key; keys
        without a canonical window take ``set`` exactly as before.
        """
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        pio = _load_pageio()
        values = list(values or [])
        if pio is None:
            return [bool(self.set(key, value)) for key, value in zip(keys, values)]
        results: List[bool] = [True] * len(keys)
        plan = []
        for i, (key, value) in enumerate(zip(keys, values)):
            window = self._canonical_window(key)
            if isinstance(window, CanonicalAbstainWindow):
                continue  # S4b (F14): the owners write this page's rows
            if window is None or value is None or window.identity:
                # (S4b: the C writer packs extents; owner rows are
                # identity-addressed and take the per-key protocol.)
                results[i] = bool(self.set(key, value))
                continue
            flat = value.contiguous().view(torch.uint8)
            if int(flat.numel()) != int(window.payload_bytes):
                # shape refusals keep their per-key error line
                results[i] = bool(self._set_canonical_slice(key, window, value))
                continue
            suffixed = self._get_suffixed_key(key)
            _969g_trace("write", "canonical", suffixed)
            plan.append((i, key, suffixed, window, flat))
        if not plan:
            return results
        if self._arena_dir():
            # ONE HiCache: the extents land in the shared arena; the disk
            # store only sees what the arena evicts. Refused extents
            # (granule alignment, no arena for the width) take the disk path.
            rest = []
            by_arena: dict = {}
            for entry in plan:
                i, key, suffixed, window, flat = entry
                arena = self._arena_for(int(window.total_bytes))
                if arena is None or self._arena_home_is_disk(arena, suffixed):
                    rest.append(entry)
                    continue
                by_arena.setdefault(id(arena), (arena, []))[1].append(entry)
            for arena, entries in by_arena.values():
                for attempt in range(2):
                    sts = arena.write(
                        [e[2] for e in entries], [int(e[3].total_bytes) for e in entries],
                        [tuple(e[3].extents) for e in entries], [int(e[4].data_ptr()) for e in entries],
                    )
                    stems = getattr(arena, "_stems", None)
                    if stems is None:
                        stems = arena._stems = {}
                    from flliper.srt.mem_cache.storage.file.hicache_arena import key128
                    again = []
                    for entry, st in zip(entries, sts):
                        i, key, suffixed, window, flat = entry
                        if st in (0, 1, 2):
                            stems[key128(suffixed)] = suffixed
                            if st in (1, 2) and self.metadata_cache is not None:
                                self.metadata_cache.add(suffixed)
                        elif st == 4 and attempt == 0:
                            again.append(entry)
                        else:
                            self._arena_refused_n = getattr(self, "_arena_refused_n", 0) + 1
                            if self._arena_refused_n <= 8 or self._arena_refused_n % 512 == 0:
                                logger.warning(
                                    "[arena] write refused status=%d key=%s total=%d extents=%d "
                                    "first=%s (n=%d): this extent goes to the DISK store; a page "
                                    "split between tiers completes nowhere",
                                    int(st), suffixed[:24], int(window.total_bytes),
                                    len(window.extents), tuple(window.extents)[:2],
                                    self._arena_refused_n,
                                )
                            self._arena_note_disk_home(arena, suffixed)
                            rest.append(entry)
                    if not again:
                        break
                    self._arena_evict_to_disk(arena, max(256, len(again)))
                    entries = again
            plan = rest
            if not plan:
                return results
        if _nan_l3_blocked() or _l3_waits():
            # formhp-e1fix-1103 v5b3: the fourth L3 KV writer -- extents the arena refused (or every extent without an arena) go to the
            # DISK store here; after a nan / corruption incident none does (False = not stored, the caller's refusal path). qwen-1224: nor
            # while a decode RUN's first round has not been looked at -- these bytes come fresh from the card, not from an arena
            try:
                from flliper.srt.layers.moe import formhp_nan_response as _nr

                _nr.note_l3_blocked(len(plan))
            except ImportError:
                pass
            for p_ in plan:
                results[p_[0]] = False
            return results
        if _l3_own.past_the_arenas():
            for p_ in plan:                              # FORMHP-L3-OWN: as above, not stored
                results[p_[0]] = False
            return results
        # Presence for the whole batch in one call: a complete blob is
        # content-addressed and only gets its recency refreshed.
        _prev_pm = getattr(_FILL_TL, "paths", None)
        _FILL_TL.paths = {} if write_nostat_on() else None   # WAKEEXT-1023: the batched stat names the paths
        try:
            present = self._stat_stems([p[2] for p in plan])
            _pm = _FILL_TL.paths
        finally:
            _FILL_TL.paths = _prev_pm
        self._touch_present([p[2] for p in plan if p[2] in present], _pm)
        todo = []
        for i, key, suffixed, window, flat in plan:
            if suffixed in present:
                continue
            if not self._evictor.reserve(
                suffixed,
                window.payload_bytes,
                key=key,
                owner_writes_whole_file=owner_write_covers_whole_file(
                    is_mla_model=self._key_geom["is_mla_model"],
                    canonical_extent_write=True,
                ),
            ):
                results[i] = False
                continue
            path = self._new_path(suffixed)
            self._ensure_shard_dir(path)
            todo.append((i, key, suffixed, window, flat, path))
        if not todo:
            return results
        from flliper.srt.mem_cache.canonical_page_store import canonical_fsync_default

        statuses = pio.write_pages(
            [t[5] for t in todo],
            [int(t[3].total_bytes) for t in todo],
            [tuple(t[3].extents) for t in todo],
            [int(t[4].data_ptr()) for t in todo],
            canonical_fsync_default(),
        )
        for (i, key, suffixed, window, flat, path), status in zip(todo, statuses):
            if status in (0, 1, 2):
                _enter(self._evictor, suffixed, status)
                if status in (0, 2) and self.metadata_cache is not None:
                    self.metadata_cache.add(suffixed)
            else:
                logger.error(
                    "Failed to save canonical slice for %s: [#1402 pageio] "
                    "status=%d (3=shape refused, 4=io/lock error)",
                    key,
                    int(status),
                )
                self._evictor.abort(suffixed)
                results[i] = False
        return results

    def exists(self, key: str) -> bool:
        key = self._get_suffixed_key(key)
        if self.metadata_cache is not None and self.metadata_cache.contains(key):
            return True
        if self._stem_exists(key):
            if self.metadata_cache is not None:
                self.metadata_cache.add(key)
            return True
        return False

    def _collect_existing_component_keys(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
    ) -> Set[str]:
        target_files = {f"{self._get_component_key(key)}.bin" for key in keys}
        for transfer in pool_transfers or []:
            for key in keys:
                target_files.add(f"{self._get_component_key(key, transfer.name)}.bin")

        # One stat per candidate (this used to be a full-directory scandir,
        # which was cheaper only while the directory was flat and small; the
        # incident directory held 11.7M entries). All of them in ONE
        # C call when the helper is loaded -- the probe of an 11k prefix is
        # 33k stats, and each os.stat from Python is a GIL hand-off.
        existing_files = set()
        unknown = []
        for filename in target_files:
            stem = filename[:-4]
            if self.metadata_cache is not None and self.metadata_cache.contains(stem):
                existing_files.add(filename)
            else:
                unknown.append(stem)
        for stem in self._readable_stems(unknown):
            existing_files.add(f"{stem}.bin")
            if self.metadata_cache is not None:
                self.metadata_cache.add(stem)
        return existing_files

    # -- the shared-memory arena --------------------------------------------
    def _arena_dir(self) -> str:
        return os.environ.get("FLLIPER_HICACHE_ARENA_DIR", "").strip()

    def _draft_arena_refused(self, total_bytes: int) -> bool:
        """HICACHE-DRAFT-TIER off: the canonical DRAFT width gets no arena.

        Structural, beside the registration (kv_cache_builder never registers
        a draft host pool under the switch, so nothing asks): a width that is
        the draft page's and neither the KV page's nor the mamba blob's is
        refused here, the file is never created, nothing is pinned. Logged
        once per process."""
        if not hicache_draft_tier_off():
            return False
        dpage = getattr(self, "canonical_draft_page", None)
        if dpage is None or int(total_bytes) != int(dpage.total_bytes):
            return False
        kv = getattr(self, "_canonical_kv_extents", None)
        if kv is not None and int(total_bytes) == int(kv.total_bytes):
            return False
        blob = getattr(self, "canonical_mamba_blob", None)
        if blob is not None and int(total_bytes) == int(blob.total_bytes):
            return False
        if not getattr(self, "_draft_arena_refused_logged", False):
            self._draft_arena_refused_logged = True
            logger.info("[arena] draft width %d refused: %s", int(total_bytes),
                        hicache_draft_tier_off_line(where="HiCacheFile._arena_for"))
        return True

    def _arena_for(self, total_bytes: int):
        """The shared arena for pages of this canonical width, or None.

        One arena file per width under FLLIPER_HICACHE_ARENA_DIR, sized by
        FLLIPER_HICACHE_ARENA_GIB (KV pages; the draft arena gets the same
        slot COUNT, the mamba arena FLLIPER_HICACHE_ARENA_MAMBA_SLOTS). Opened
        lazily by every rank of both groups on the same path -- that is the
        ONE HiCache: whoever completes a page, every rank can read it.
        """
        d = self._arena_dir()
        if not d:
            return None
        arenas = getattr(self, "_arenas", None)
        if arenas is None:
            arenas = self._arenas = {}
        if total_bytes in arenas:
            return arenas[total_bytes]
        if self._draft_arena_refused(int(total_bytes)):
            arenas[total_bytes] = None
            return None
        try:
            from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena

            kv_total = (
                int(self._canonical_kv_extents.total_bytes)
                if self._canonical_kv_extents is not None else 32768
            )
            gib = float(os.environ.get("FLLIPER_HICACHE_ARENA_GIB", "8"))
            kv_slots = max(1024, int(gib * (1 << 30)) // max(1, kv_total))
            blob = self.canonical_mamba_blob
            slots_max = None
            if blob is not None and int(total_bytes) == int(blob.total_bytes):
                slots = int(os.environ.get("FLLIPER_HICACHE_ARENA_MAMBA_SLOTS", "48"))
                from flliper.srt.mem_cache import anchor_arena_grow as _aag

                slots_max = _aag.slots_max_for(slots)   # formhp-linec-1112: the mamba anchor arena's file is laid out for its ceiling (sparse), the active count starts at `slots` and grows by stage
            else:
                # the draft page AND the QSA index page (23.09., Task)
                # follow the KV page 1:1, so they get the KV slot COUNT
                slots = kv_slots
            os.makedirs(d, exist_ok=True)
            arena = ShmArena(os.path.join(d, f"arena-{int(total_bytes)}.bin"), int(total_bytes), slots, slots_max)
            try:  # formhp-hostram2-1102: the host RAM ledger books the arena's REAL size (the plan's ledger ran before the bind)
                from flliper.srt import formhp_plan as _fpl

                _ap = os.path.join(d, f"arena-{int(total_bytes)}.bin")
                try:  # the mapped FILE size (slot headers included: boot 225624 12.21 GiB for 16384 x 786432 = 12.00)
                    _nb = int(os.path.getsize(_ap))
                    if slots_max and int(slots_max) > int(slots):   # formhp-linec-1112: the file is laid out for the ceiling (sparse); the ledger books the ACTIVE size, the post moves with every growth stage
                        _nb -= (int(slots_max) - int(slots)) * int(total_bytes)
                except OSError:
                    _nb = int(total_bytes) * int(slots)
                _fpl.note_l2_arena(_ap, _nb)
            except Exception:  # noqa: BLE001 -- a ledger, never the arena
                pass
            logger.info(
                "[arena] %s: %d slots x %d bytes = %.2f GiB (%s)",
                arena.path, slots, int(total_bytes), arena.file_bytes / (1 << 30),
                "fresh" if arena.fresh else "attached",
            )
        except Exception as e:  # noqa: BLE001 - the arena is a hot tier, not a requirement
            logger.warning("[arena] unavailable for width %d (%s: %s); disk only",
                           int(total_bytes), type(e).__name__, str(e)[:160])
            arena = None
        arenas[total_bytes] = arena
        if arena is not None:
            # S109-A1/A2: the record is attached (or made) HERE, at the arena's open -- never on the scheduler path --
            # and the arena knows its backend, so every reader judges with the index too (record AND index)
            try:
                from flliper.srt.mem_cache import l3_secured as _l3s

                _l3s.register_backend(arena, self)
                _l3s.arrays(arena, create=True)
            except Exception:  # noqa: BLE001 -- no record: nothing reads as copied (fail closed)
                logger.warning("S109b l3sec record unavailable for %s", getattr(arena, "path", "?"), exc_info=True)
            self._l3_write_behind_start()
        return arena

    # -- L3-REUSE 0928: the persistent L3 holds what L2 holds -----------------
    def _l3_write_behind_start(self) -> bool:
        """Start this process's L3 write-behind thread (once per backend).

        Only on a PERSISTENT store (L3P: ``L3_IDENTITY.json``, the directory
        the next boot reattaches to) and only on the rank that owns the
        store's LRU index (one per group: P PP0, D TP0) -- the arenas are
        shared by every rank of both groups, so one reader sees every page.
        ``FLLIPER_PDFLIP_L3_WRITE_BEHIND_S`` = 0 keeps the pre-0928 form (L3 is
        written only when a page leaves L2)."""
        if getattr(self, "_l3wb_thread", None) is not None:
            return False
        if not getattr(self, "_l3wb_armed", False):
            # a backend that never ran __init__ (unit-test scaffolds) has no
            # attach to arm it; the pass itself stays callable
            return False
        try:
            every = float(envs.FLLIPER_PDFLIP_L3_WRITE_BEHIND_S.get() or 0.0)
            if every <= 0 or not self._l3p_persistent_dir():
                return False
            ev = getattr(self, "_evictor", None)
            if ev is not None and not getattr(ev, "_is_storage_owner", True):
                return False
        except Exception:  # noqa: BLE001 - a bare backend (unit tests) has no store
            return False
        stop = _TheEnd(self._evictor)
        self._l3wb_stop = stop

        def _run():
            fails = 0
            wait_s = every
            cont = False
            cycle_t0 = time.monotonic()
            # S109-A4: a spill's request (l3_secured.request) wakes the pass at once; the tick stays the floor
            from flliper.srt.mem_cache import l3_secured as _l3s_wake

            while not _l3s_wake.wait_or_stop(stop, wait_s):
                tot = None
                _l3_pass_first.turn("write", stop=stop.is_set)
                if not cont:
                    cycle_t0 = time.monotonic()
                try:
                    tot = self.l3_write_behind_pass(cont=cont, quiet=self._l3wb_quiet)
                except Exception as exc:  # noqa: BLE001 - never takes the process down
                    fails += 1
                    if fails <= 8 or fails % 256 == 0:
                        logger.warning("L3-REUSE WRITE-BEHIND pass failed (n=%d): %r", fails, exc)
                    _f2gil.l3wb_open_clear()  # formhp-f2gil-1109: a slice the exception cut short is not "open" any more
                _l3s_wake.note_cycle(tot)   # (457) a cycle that copied and ended caught up: the idle pump's event
                cont, wait_s = self._l3wb_next_wait(tot, every, cycle_t0, time.monotonic())
                try:
                    _l3_pass_first.say(self._l3wb_behind)
                    if not cont and _l3_pass_first.quiet_for() >= 1.0:
                        self._evictor.evict_ahead()
                    if not cont:
                        self._l3_give_due(stop, written=bool((tot or {}).get("written")))
                except Exception as exc:  # noqa: BLE001 -- a line and a head start
                    logger.warning("%s after a pass: %r", _l3_pass_first.MARK, exc)

        t = threading.Thread(target=_run, name="pdflip-l3-write-behind", daemon=True)
        self._l3wb_thread = t
        t.start()
        try:  # S104: the SIGTERM handler drains this backend before the process ends (l3_final_drain)
            from flliper.srt.mem_cache import l3_final_drain as _s104_fd

            _s104_fd.register(self)
        except Exception:  # noqa: BLE001 - never the write-behind start
            logger.warning("S104 L3-FINAL-DRAIN register raised", exc_info=True)
        logger.info(
            "L3-REUSE WRITE-BEHIND started (every %.1f s, %d MiB per arena and pass, store %s): "
            "every COMPLETE L2 arena page gets its L3 copy, so a restart resumes from L3",
            every, int(self._l3_write_behind_budget() >> 20), self.file_path,
        )
        return True

    # -- FORMHP-L3D POT: when a conversation was last used, in the times of its files --------------------------------------------------------
    def _l3_times_on(self) -> bool:
        """Do the files of a section get one time (formhp_l3d.when_of)? In a store that outlives the server and whose index is journaled, for a model with states: they are what its conversations go on from. (Draft pages have no
        part in it, so not with those.)"""
        return (l3_section_times_on() and self._l3p_persistent_dir() and getattr(self._evictor, "_journal", None) is not None and self.canonical_kv_page is not None
                and self.canonical_mamba_blob is not None and self.canonical_draft_page is None)

    def _l3_hold(self) -> Any:
        from flliper.srt import formhp_l3d as _l3d

        f, alone = _l3d.hold(self.file_path) if self._l3p_persistent_dir() else (None, False)
        if f is not None and alone:
            _l3d.share(f)
        return f

    def _l3_times_ways(self) -> None:
        """Then nothing else touches them: a read, or a page found when it was to be written, says nothing about a section."""
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        keep, pio = self._l3_times_on(), _load_pageio()
        self._evictor.keep_times = keep
        if pio is not None:
            pio.keep_times = keep

    def l3_used(self, path) -> None:
        """A request has ended (the scheduler's thread), and this is its conversation: [(tokens to the end of a node, the hashes of its pages)], the beginning first. Its files get their time on the write-behind thread, when what is new
        of it has had the time to get to the disk."""
        if path and getattr(self, "_l3wb_thread", None) is not None and self._evictor.keep_times:
            self._l3_used.append((time.monotonic(), int(time.time()), path))
            self._evictor.pot_use(path)
            while len(self._l3_used) > 1024:
                self._l3_used.popleft()

    def _l3_give_due(self, stop, written: bool) -> None:
        """Behind a pass of the write-behind thread. ``written``: it still had something to write."""
        ages, self._l3_ages = self._l3_ages, None
        if ages and self._l3_times_on():
            self._l3_age(ages, stop)
        while self._l3_used and not stop.is_set() and time.monotonic() - self._l3_used[0][0] >= (60.0 if written else 5.0):
            self._l3_give_times(*self._l3_used.popleft()[1:])

    def _l3_give_now(self) -> None:
        """Somebody looks for the oldest: the conversations that wait get their times as far as they are on the disk. (The rest follows when it is their turn.)"""
        for _t, now, path in list(self._l3_used):
            self._l3_give_times(now, path)

    def l3_last_times(self, deadline: float) -> None:
        """The server ends and everything is written (l3_final_drain): the conversations still waiting, the one used last first."""
        while self._l3_used and time.monotonic() < deadline:
            self._l3_give_times(*self._l3_used.pop()[1:])

    def _l3_age(self, entries, stop) -> None:
        """Once behind a start: what the journal knows about the files nobody has used since they are given such times. It was the index's alone until now, and whoever looks at the disk has to see it, too. In the order of the index: the end of a
        conversation host RAM gave up lies in front of its beginning there, at the same time."""
        from flliper.srt.mem_cache.storage.file import l3d_native as nat

        t0, n, was, k = time.monotonic(), 0, None, 0
        if nat.lib() is None:
            return
        for a in range(0, len(entries), 1024):
            if stop.is_set():
                return
            paths, whens = [], []
            for t, stem, _size in entries[a: a + 1024]:
                k = k + 1 if t == was else 0
                was = t
                paths.append(self._sharded_path(stem))
                whens.append(int(t * 1e9) + k)
            n += nat.age(paths, whens)
        logger.info("%s %d of %d files were used later than their time said: they have the journal's now (%.0f ms)", _l3_pot.MARK, n, len(entries), (time.monotonic() - t0) * 1e3)

    def _l3_give_times(self, now: int, path) -> int:
        """The files of a conversation's sections get their times where they have not got them yet (formhp_l3d.file_times: once an hour), the beginning first, in a section its pages in front of its state: so nothing in front of a state is
        ever older than it. A page has the time of the next state behind it. -> files. Never raises."""
        try:
            return self._l3_give_times_raw(now, path)
        except Exception as exc:  # noqa: BLE001 -- they go by the time they have
            self._l3_times_failed = getattr(self, "_l3_times_failed", 0) + 1
            if self._l3_times_failed <= 3 or self._l3_times_failed % 256 == 0:
                logger.warning("%s the files of a conversation have not got their times (n=%d): %r", _l3_pot.MARK, self._l3_times_failed, exc)
            return 0

    def _l3_give_times_raw(self, now: int, path) -> int:
        from flliper.srt import formhp_l3d as _l3d
        from flliper.srt.mem_cache.storage.file import l3d_native as nat

        ev, at = self._evictor, self._sharded_path
        page, state = self._suffix_for_key("k")[0], _MAMBA_TAIL + self._suffix_for_key("k" + _MAMBA_TAIL)[0]
        ends = [page] if self.canonical_qsa_page is None else [page, _QSA_TAIL + self._suffix_for_key("k" + _QSA_TAIL)[0]]
        found = []                                                       # (its place in the path, its depth, the state's name, its time)
        for i, (depth, hashes) in enumerate(path):
            stem = hashes[-1] + state if hashes else None
            if stem in ev._lru and stem not in ev._pending_writes:
                try:
                    found.append((i, int(depth), stem, _l3d.state_time(os.stat(at(stem)))))
                except OSError:
                    pass
        if not found:
            return 0
        times = _l3d.file_times([x[1] for x in found], [x[3] for x in found], now)
        sections, first, paths, whens = [], 0, [], []
        for (i, _depth, stem, have), t in zip(found, times):
            pages = [h + e for _d, hashes in path[first: i + 1] for h in hashes or () for e in ends]
            sections.append([stem, *pages])
            first = i + 1
            if t != have:
                files = [*map(at, pages), at(stem)]
                paths += files
                whens += [t] * len(files)
        n = nat.touch(paths, whens, fresh=True)                          # (what has been written since the last turn has the time of its writing, and the second of the section in front of it may be an earlier one)
        if times[0] != found[0][3]:                                      # (all of it, once an hour: the index's order and the journal hear of it as well, the end first)
            for s in reversed(sections):
                for a in range(0, len(s), 512):
                    ev.touch_many([(x, at(x)) for x in s[a: a + 512]], mtime=False)
        return n

    @staticmethod
    def _l3wb_slice_s() -> float:
        """L3WB-SLICE: the longest uninterrupted burst of one pass (s); 0 = no slicing."""
        try:
            v = float(envs.FLLIPER_PDFLIP_L3_WRITE_BEHIND_SLICE_MS.get())
        except Exception:  # noqa: BLE001
            v = 25.0
        return max(0.0, v) / 1000.0

    @staticmethod
    def _l3wb_yield_s() -> float:
        try:
            v = float(envs.FLLIPER_PDFLIP_L3_WRITE_BEHIND_YIELD_MS.get())
        except Exception:  # noqa: BLE001
            v = 25.0
        return max(0.001, v / 1000.0)

    @classmethod
    def _l3wb_next_wait(cls, tot, every: float, cycle_t0: float, now: float):
        """L3WB-SLICE: ``(cont, wait_s)`` after one pass. A pass the slice
        budget cut (``sliced``) is CONTINUED after the yield -- the rest of its
        work is stretched over short bursts, not left for the next tick and
        never dropped. Otherwise the cycle is over: the next one starts one
        tick after this cycle STARTED (at least one yield from now), so a cycle
        that took longer than the tick costs no extra idle time."""
        y = cls._l3wb_yield_s()
        if tot and tot.get("sliced"):
            return True, y
        if tot and tot.get("paused") == _l3_pass_first.WHY:      # (goes on where it stopped as soon as the prompt is through)
            return bool(tot.get("cont") or tot.get("slices")), y
        return False, max(y, float(every) - max(0.0, now - cycle_t0))

    @staticmethod
    def _l3wb_quiet():
        """The thread's own gate, asked before every slice: what everybody has to keep to, and FORMHP-L3-PASS-FIRST."""
        from flliper.srt.mem_cache import l3_write_behind as _gate

        return _gate.quiet_reason() or (_l3_pass_first.WHY if _l3_pass_first.hold() else None)

    #: FORMHP-L3-LAST: the server ends, and the pass sees no other places than these: id(arena) -> places
    _l3wb_only: Optional[dict] = None
    #: ... and until then room may still be made for what does not fit
    _l3_look_until: float = 0.0

    def l3_ends(self, seconds: float) -> None:
        self._l3_look_until = time.monotonic() + seconds

    def l3_last_in_order(self, cycle, out) -> bool:
        """The server ends (``l3_final_drain``, the write-behind thread is through): each conversation from its beginning on. ``cycle()``: a pass until it is over, ``out``: what they have written. -> False: not all of it fits"""
        from flliper.srt.mem_cache import l3_last_writes

        def one() -> str:
            refused = out["refused"]
            if not cycle():
                return "the seconds a server has for it when it ends were over" if out["stopped"] == "deadline" else f"nothing more is written ({out['stopped']})"
            return "the store has taken no more" if out["refused"] > refused else ""

        return l3_last_writes.in_order(self, one)

    def _l3wb_behind(self) -> tuple:
        """(pages, bytes) of host RAM without their copy on the disk now."""
        from flliper.srt.mem_cache import l3_secured as _l3s

        n = b = 0
        for a in list((getattr(self, "_arenas", None) or {}).values()):
            got = None if a is None else _l3s._unsecured_census(a, self)
            if got is not None:
                k = int(got[2].sum())
                n, b = n + k, b + k * int(getattr(a, "slot_bytes", 0) or 0)
        return n, b

    @staticmethod
    def _l3wb_anchor_min_bytes() -> int:
        """540 L3WB-ANCHOR-FIRST: slot size from which an arena is an anchor
        arena (visited every pass); 0 = off (the open order)."""
        try:
            return max(0, int(envs.FLLIPER_PDFLIP_L3_WRITE_BEHIND_ANCHOR_MIN_MIB.get())) << 20
        except Exception:  # noqa: BLE001
            return 1 << 20

    @staticmethod
    def _l3wb_chunk_pages() -> int:
        """S36 SOLL 2: pages per write chunk (one read-priority turn each); was a fixed 64."""
        try:
            return max(1, int(os.environ.get("FLLIPER_PDFLIP_L3_WRITE_BEHIND_CHUNK_PAGES", "") or 8))
        except ValueError:
            return 8

    @staticmethod
    def _l3wb_direct_on() -> bool:
        """S36 SOLL 2: the L2 -> L3 bytes O_DIRECT (XFS) -- new, default ON."""
        return os.environ.get("FLLIPER_PDFLIP_L3_WRITE_BEHIND_DIRECT", "1").strip() not in ("0", "false", "")

    @staticmethod
    def _l3wb_direct_min_bytes() -> int:
        """L3TOUCH-1021: O_DIRECT only for pages of at least this many bytes (``FLLIPER_PDFLIP_L3_WRITE_BEHIND_DIRECT_MIN_KIB``,
        default 256 KiB). An O_DIRECT write leaves (on XFS: drops) the page cache for its range; for one-token 32 KiB KV
        pages (27B, page_size=1) every later read went to the NVMe (27B INT8 rc29b: up to 8.7 ms per page). NF's KV pages
        (64 tokens, 768 KiB) and every mamba anchor stay O_DIRECT exactly as before (S36)."""
        try:
            return max(0, int(os.environ.get("FLLIPER_PDFLIP_L3_WRITE_BEHIND_DIRECT_MIN_KIB", "") or 256)) << 10
        except ValueError:
            return 256 << 10

    @staticmethod
    def _l3_write_behind_budget() -> int:
        try:
            return max(1, int(envs.FLLIPER_PDFLIP_L3_WRITE_BEHIND_MIB.get())) << 20
        except Exception:  # noqa: BLE001
            return 256 << 20

    def _l3_look(self, pio, stems, total: int) -> Optional[dict]:
        """FORMHP-L2-ROOM: can host RAM rely on these pages' files? Where a page gives its place up for its file, nobody has the bytes any more that could speak against it: the file has to be a whole page, and a read of it has to be able
        to tell that it is not what was written (PAGE-SUM). A file that cannot is written again while host RAM has the page (:meth:`_l3_make_way`). A sum for the old file would not do: the page in host RAM may have been computed anew
        since, two computations differ in their last bits, and a sum of its own bytes would call wrong ones right. -> {stem: what ``PageIO.sum_files`` says of its file}; None = it is not asked, the index's word counts as before (a
        recurrent state: it has its checksum in a file beside it, L3-CSUM)."""
        from flliper.srt.mem_cache.storage.file.pageio import SUM_BELOW

        stems = [s for s in stems if s]
        if (not stems or not 0 < total < SUM_BELOW or not _page_sum_on() or not callable(getattr(pio, "sum_files", None))
                or not callable(getattr(self._evictor, "drop_named", None))):
            return None
        find = self._existing_path if self._flat_layout_present() else self._sharded_path
        return dict(zip(stems, pio.sum_files([find(s) for s in stems], total)))

    def _l3_make_way(self, stems) -> bool:
        """The files of these pages leave the disk right before the page is written: a writer leaves a file alone that is there. False = they stay, and their pages keep their places in host RAM."""
        from flliper.srt.mem_cache import l2_room

        try:
            gone, stay = self._evictor.drop_named(list(stems))
            l2_room.STATS["rewritten"] += len(gone)
            return not stay
        except OSError as exc:
            logger.warning("%s: %d files without a checksum do not leave the disk (%s), first %s", L3_PAGE_SUM_MARK, len(stems), exc, next(iter(stems))[:48])
            return False

    def _l3wb_publish(self, arena, slots, gens, stems, base_gen) -> int:
        """S109b: publish secured (slot, generation) pairs into the shared record -- then S109-A5-N1 (re-review
        20.10., Q1): read the stems once more in the index (memory). The L3 LRU (its own thread) unlinks a file,
        removes its index entry and THEN calls on_evict (``invalidate_stems``); an unlink between this pass's stat
        (or commit) and its publish would be overwritten by the publish -- record and baseline say "copied", the file
        is gone, the page is never ``new`` again (R11 through a race). A stem the index does not list after the
        publish is voided in both. Linearizable: index removal precedes on_evict. Returns the slots voided."""
        import numpy as np

        from flliper.srt.mem_cache import l3_secured as _l3s

        _l3s.publish(arena, slots, gens)
        if len(stems):
            self._l3wb_heal_unpairable(arena, stems)
        if not len(stems):
            return 0
        idx = self._l3_index()
        if idx is None:
            return 0
        try:
            listed = idx.has(list(stems))
        except Exception:  # noqa: BLE001 -- cannot re-read: void (the next pass stats again)
            listed = [False] * len(stems)
        _slots_l = np.asarray(slots, dtype=np.int64).tolist()
        if not all(listed) and self._l3wb_publish_heal_on():
            listed = self._l3wb_publish_heal(idx, list(stems), list(listed))
        bad = [int(s_) for s_, ok in zip(_slots_l, listed) if not ok]
        if not bad:
            return 0
        _b = np.asarray(bad, dtype=np.int64)
        base_gen[_b] = -1
        sec = _l3s.arrays(arena, create=False)
        if sec is not None:
            sec[0][_b] = -1
        n = getattr(HiCacheFile, "_a5n1_voided", 0) + len(bad)
        HiCacheFile._a5n1_voided = n
        if self._l3wb_publish_log_ok("race"):
            logger.info("S109-A5-N1 L3WB-PUBLISH-RACE voided=%d (total %d): the L3 LRU took the file between the "
                        "pass's stat/commit and its publish -- not recorded as copied; the next pass copies it again",
                        len(bad), n)
        return len(bad)

    def _l3wb_heal_unpairable(self, arena, stems) -> int:
        """EVICT-SPILL 1110 A1: a QSA index page just reached L3 (``arena`` is the QSA arena): the KV pages it belongs to lose their final
        "unpairable" mark (``l3_secured.clear_unpairable``) and are ``new`` again -- the pair is complete now. One ``find_slots`` + one
        generation read per publish batch, only when the QSA arena is the one publishing AND the KV arena carries a mark (else free).
        Returns the marks cleared."""
        try:
            kv = getattr(self, "_canonical_kv_extents", None)
            qsa = getattr(self, "canonical_qsa_page", None)
            if kv is None or qsa is None or int(getattr(arena, "slot_bytes", -1)) != int(qsa.total_bytes):
                return 0
            kv_arena = self._arena_for(int(kv.total_bytes))
            if kv_arena is None or getattr(kv_arena, "_l3sec_unpairable", None) is None:
                return 0
            from flliper.srt.mem_cache import l3_secured as _l3s
            from flliper.srt.mem_cache.storage.file.lru_file_evictor import _sidecar_kv_twin

            twins = [t for t in (_sidecar_kv_twin(s) for s in stems if s) if t]
            if not twins:
                return 0
            found = [int(sl) for sl, _st in kv_arena.find_slots(twins) if int(sl) >= 0]
            if not found:
                return 0
            return _l3s.clear_unpairable(kv_arena, found, kv_arena.slot_gens_np(found))
        except Exception as exc:  # noqa: BLE001 -- the mark stays: the state before
            logger.warning("EVICT-SPILL unpairable heal skipped: %r", exc)
            return 0

    @staticmethod
    def _l3wb_publish_heal_on() -> bool:
        """WAKEEXT-1023 (A5-N1 false positive): ``FLLIPER_PDFLIP_L3WB_PUBLISH_HEAL`` -- default ON, "0" = the
        re-read voids every stem the index does not list (the 20.10. form)."""
        return os.environ.get("FLLIPER_PDFLIP_L3WB_PUBLISH_HEAL", "1").strip() not in ("0", "false", "")

    def _l3wb_publish_heal(self, idx, stems: list, listed: list) -> list:
        """WAKEEXT-1023: tell the index LAG from the LRU unlink before :meth:`_l3wb_publish` voids.

        Metal (27B AutoRound rc35i4ar, boot 1023_140032): P PP0 logged ``L3WB-PUBLISH-RACE`` 13867 times, D TP0
        4992 -- and the L3 LRU took NO file in that boot (no ``L3-EVICT-FILE`` line in P or D, every journal apply
        ``-0 files``, cap 150 GB against 35 GB on disk). The re-read missed for another reason: since S36 both groups'
        write-behind threads walk the SAME shared arena; the sibling's ``pageio.write_pages`` renames the final file
        in C, and its Python ``commit`` (the ``#1459`` add) follows only after its whole chunk returned. This pass's
        write in that window gets status 2 (file complete), adopts it (``adopt_foreign`` indexes nothing), publishes,
        re-reads -- and the stem is not listed YET. The void then wrote -1 into the SHARED record, possibly over the
        sibling's own publish of the same generation.

        Linearizable against the LRU (``os.remove`` -> ``idx.remove`` -> ``on_evict``): first ADD the missing stems,
        then stat them (``_stat_stems``, which asks the index and strikes a listed stem whose file is gone from the
        index and the evictor). A stem whose file is on disk after the add stays listed and published: an unlink
        after this stat removes it from the index and voids the record through ``on_evict`` after this publish. A
        stem whose file is gone is struck and voided exactly as before. Returns the new ``listed``."""
        miss = [st for st, ok in zip(stems, listed) if not ok]
        if not miss:
            return listed
        try:
            idx.add(miss)
            present = self._stat_stems(miss)
        except Exception:  # noqa: BLE001 -- cannot verify: void as before (the next pass stats again)
            return listed
        healed = 0
        out = []
        for st, ok in zip(stems, listed):
            if not ok and st in present:
                ok = True
                healed += 1
            out.append(ok)
        if healed:
            n = getattr(HiCacheFile, "_a5n1_healed", 0) + healed
            HiCacheFile._a5n1_healed = n
            if self._l3wb_publish_log_ok("heal"):
                logger.info("S109-A5-N1 L3WB-INDEX-LAG healed=%d (total %d, voided total %d): the file is on disk "
                            "(the sibling group's write-behind completed it and had not yet listed it in #1459) -- "
                            "listed now and kept as copied, no void (WAKEEXT-1023)",
                            healed, n, int(getattr(HiCacheFile, "_a5n1_voided", 0)))
        return out

    #: WAKEEXT-1023: per kind ("race" / "heal") at most this many lines per window; the window's first line after
    #: a suppression names how many were suppressed. The counters in the lines stay exact.
    _A5N1_LOG_WINDOW_S = 10.0
    _A5N1_LOG_PER_WINDOW = 8

    def _l3wb_publish_log_ok(self, kind: str) -> bool:
        st = HiCacheFile.__dict__.get("_a5n1_logwin")
        if st is None:
            st = {}
            HiCacheFile._a5n1_logwin = st
        now = time.monotonic()
        t0, n, sup = st.get(kind, (0.0, 0, 0))
        if now - t0 >= self._A5N1_LOG_WINDOW_S:
            if sup:
                logger.info("S109-A5-N1 L3WB-PUBLISH log window kind=%s suppressed=%d (counters in the lines are "
                            "totals)", kind, sup)
            t0, n, sup = now, 0, 0
        if n < self._A5N1_LOG_PER_WINDOW:
            st[kind] = (t0, n + 1, sup)
            return True
        st[kind] = (t0, n, sup + 1)
        return False

    def l3_write_behind_pass(self, budget_bytes: Optional[int] = None, quiet=None,
                             cont: bool = False, slice_s: Optional[float] = None) -> dict:
        """One pass: every COMPLETE page of every arena this process opened
        that has no L3 copy yet is copied to the disk store WITHOUT being
        freed, up to ``budget_bytes`` per arena and cycle.

        L3-REUSE 0928 (NF boot rc12z13, first request after the boot):
        ``#1472 READ-TRACE asked=512 readable=399 first_missing=eb5869b2...
        why=no-file``. The L2 arena lives in /dev/shm under the BOOT tag and
        dies with the boot; before this pass the disk store saw a page only
        when it LEFT L2 (claim room d, QSA arena full, park demote), so
        every page still in L2 at the end of a boot -- the hot tail of every
        live conversation, up to 5461 KV pages = 349k tokens -- was lost and
        re-prefilled after the restart. The persistent L3 is only persistent
        for what reaches it.

        Never against the flip, never against the scheduler:
        * quiet while a leg runs, while this group sleeps and while it is
          dormant (``l3_write_behind.quiet``: the existing leg bracket and
          W25 ``pdflip_dormant``, no clock) -- checked before every slice;
        * no per-slot Python: the census of COMPLETE slots is ONE C call
          (``arena_complete_census``), the pages already secured are filtered
          by numpy on (slot, generation, key), pinning is one C call
          (``arena_pin_complete``) and the bytes go arena mapping -> file in
          ONE ``pageio.write_pages`` call per batch (GIL released) --
          no host copy, the same buffered writer every L3 page uses;
        * each (slot, generation) is written at most once: a page the L3
          cap evicts later is not written again while it sits in the same
          slot (no write/evict ping-pong); a refused reservation (cap or
          min-free) ends this arena's pass instead of retrying page by page.

        L3WB-SLICE (port of 27B 82871045cd; metal 27B z30y10, dcdb9ab8f9,
        D TP0): the baseline of what is already secured (``arena._l3wb_sec``)
        is THIS process's -- a page the other group completed and wrote to L3
        is ``new`` here until this process has stat'ed it once, so the first
        pass after a flip's gate opens sees ``new == complete`` (4092 there)
        and verified them all in ONE uninterrupted burst: 17.6 s,
        cpu_ms=17574.6, for 8 pages written, with TP0 answering nothing (front
        W3 after 12 s). Now the new stems are processed in slices (stem read,
        stat, QS pair gate, write), the slice size adapts to the measured
        per-stem cost, and once ``slice_s``
        (FLLIPER_PDFLIP_L3_WRITE_BEHIND_SLICE_MS) is used up the pass stops at a
        slice edge with ``sliced=True``: every stem not reached is counted
        ``deferred``, the arena's cursor names where the continuation starts
        (each new page is visited at most once per cycle: a head that never
        secures cannot starve the tail, and the cycle ends), and the thread
        continues after the yield (``_l3wb_next_wait``). At least one slice
        runs per pass, so every pass makes progress. ``cont`` marks such a
        continuation: it shares the byte budget of the cycle it continues.
        NF: a new cycle resets the cycle state of EVERY arena before the
        first one is visited -- the QSA arena goes first, and a KV arena the
        cycle's first pass never reached must not carry the previous cycle's
        ``done`` into this one.
        """
        import numpy as np

        from flliper.srt.mem_cache import l3_last_writes as _l3_last
        from flliper.srt.mem_cache import l3_secured as _l3s_h
        from flliper.srt.mem_cache import l3_write_behind as _gate
        from flliper.srt.mem_cache.canonical_page_store import canonical_fsync_default
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        quiet = _gate.quiet_reason if quiet is None else quiet
        budget = int(budget_bytes) if budget_bytes else self._l3_write_behind_budget()
        slice_s = self._l3wb_slice_s() if slice_s is None else max(0.0, float(slice_s))
        tot = {"arenas": 0, "complete": 0, "new": 0, "on_disk": 0, "written": 0,
               "pending": 0, "refused": 0, "bytes": 0, "paused": None,
               "sliced": False, "deferred": 0, "slices": 0, "slice_max_ms": 0.0,
               "slice_max_stems": 0, "last_slice_at_ms": 0.0, "stat_ms": 0.0,
               "stat_cpu_ms": 0.0, "pair_ms": 0.0, "cont": bool(cont), "torn": 0}
        t0 = time.perf_counter()
        c0 = time.thread_time()
        _healed0 = _l3s_h.UNP_STATS["healed"]       # EVICT-SPILL 1110 A1: the pass's own heals are the delta
        deadline = (t0 + slice_s) if slice_s > 0 else None
        if _nan_l3_blocked():
            # formhp-e1fix-1103 v5b2 (review: BLOCKER): after a nan / corruption incident the WHOLE pass stands -- KV pages, their
            # QSA index and the anchor (mamba state) arenas: KV computed with the corrupt expert must not reach the persistent store
            tot["paused"] = quiet() or "nan-incident"             # qwen-1224: "wrong-cells" (formhp_pool_rebuild) says its own name
            return tot
        why = quiet()
        if why != _l3_pass_first.WHY and (why or "open") != getattr(self, "_l3wb_gate", "open"):
            # one line per gate change: the metal shows the pass stops at the
            # flip's first leg and resumes after the wake, never in between
            logger.info("L3-REUSE WRITE-BEHIND gate=%s (was %s)", why or "open",
                        getattr(self, "_l3wb_gate", "open"))
            self._l3wb_gate = why or "open"
        if why:
            tot["paused"] = why
            return tot
        pio = _load_pageio()
        if pio is None:
            return tot
        fsync = canonical_fsync_default()
        # S36 SOLL 2: small write chunks, each one after a read-priority turn (l3_write_behind.write_turn), the
        # bytes O_DIRECT on XFS (pageio.write_pages direct=True; unaligned / no O_DIRECT -> buffered per extent)
        chunk = self._l3wb_chunk_pages()
        direct = self._l3wb_direct_on()
        tot["direct_extents"] = 0
        tot["read_yield_ms"] = 0.0
        # QS: the QSA index arena goes first, so a KV page's index is on disk
        # before the KV page itself is asked (the pair gate below)
        _qsa = getattr(self, "canonical_qsa_page", None)
        _q_bytes = int(_qsa.total_bytes) if _qsa is not None else None
        _arenas = [a for a in list((getattr(self, "_arenas", None) or {}).values()) if a is not None]
        # 540 L3WB-ANCHOR-FIRST: the anchor arenas, then QSA, then the rest.
        # Anchors first, even before QSA: the pair rule orders QSA before KV
        # only, and on NF the QSA arena's backlog follows the KV one 1:1 (it
        # would starve the anchors exactly like KV did on the 27B).
        _anchor_min = self._l3wb_anchor_min_bytes()

        def _is_anchor(a) -> bool:
            sb = int(getattr(a, "slot_bytes", -1))
            return _anchor_min > 0 and sb >= _anchor_min and sb != _q_bytes

        _arenas.sort(key=lambda a: 0 if _is_anchor(a)
                     else (1 if int(getattr(a, "slot_bytes", -1)) == _q_bytes else 2))
        # P0B-F3 L3WB-URGENT-FIRST: an arena that holds slots a claim asked for (``l3_secured.request``) goes before an arena
        # that holds none -- boot A: the anchor arena (a new 115 MB anchor every pass) came first, spent the pass's one
        # slice budget and stopped the pass; the KV arena, whose uncopied pages every claim of the scheduler thread was
        # refused for, was never reached (17 min, on_disk 0). The QSA index arena rides with an urgent KV arena (the pair
        # rule: a KV page waits for its index on disk). The 540 order is kept inside each group.
        _urgent_first = envs.FLLIPER_PDFLIP_L3WB_URGENT_FIRST.get()
        _ug: set = set()
        _snap: dict = {}       # P0D Fix 1a: id(arena) -> the requested slots at the moment the order is decided
        tot["urgent_arenas"] = 0
        if _urgent_first and len(_arenas) > 1:
            from flliper.srt.mem_cache import l3_secured as _l3s_u

            _snap = {id(a): _l3s_u.peek_urgent(a) for a in _arenas}
            _ug = {id(a) for a in _arenas if _snap[id(a)].shape[0]}
            if any(id(a) in _ug and not _is_anchor(a) and int(getattr(a, "slot_bytes", -1)) != _q_bytes
                   for a in _arenas):
                _ug |= {id(a) for a in _arenas if int(getattr(a, "slot_bytes", -1)) == _q_bytes and not _is_anchor(a)}
            tot["urgent_arenas"] = len(_ug)
            if _ug:
                _arenas.sort(key=lambda a: 0 if id(a) in _ug else 1)   # stable: the 540 order stays inside each group
        tot["unpaired"] = 0
        tot["anchor_written"] = 0
        _l3_own.take_chains(_arenas, heard=_l3s_h.used_again)
        if not cont:
            # a new cycle: every arena from its first slot, its byte budget full
            for arena in _arenas:
                arena._l3wb_cycle_pages = 0
                arena._l3wb_cursor = 0
                arena._l3wb_done = False
        for arena in _arenas:
            if id(arena) in _ug and getattr(arena, "_l3wb_done", False):
                # P0D Fix 1b: a requested arena (and its QSA twin: the pair rule) is NOT done for this cycle -- its pages the L3 cap
                # took (S109-A5 re-declares them new) were never visited again while the cycle never ended (QSA stayed ``done``
                # for 40 min, every KV page waited on the pair gate: qsa_pending=256). The cursor stays.
                arena._l3wb_done = False
        for arena in _arenas:
            if _is_anchor(arena):
                # 540: an anchor arena does not wait for the KV arena's cycle
                # to end (it never did under load): every pass, from slot 0,
                # with its own fresh budget. Its census is ~100 slots and the
                # (slot, gen, key) baseline keeps a secured page off it.
                arena._l3wb_cycle_pages = 0
                arena._l3wb_cursor = 0
                arena._l3wb_done = False
        stop_all = False
        _ord_t0 = [None]       # P0D Fix 1c: when the first ordinary arena's budget starts (after the preferred arenas)
        _ord_slices = [0]
        for arena in _arenas:
            if stop_all:
                break
            if getattr(arena, "_l3wb_done", False):
                continue                    # this cycle has visited all of it already
            _anchor_arena = _is_anchor(arena)
            tot["arenas"] += 1
            from flliper.srt.mem_cache.storage.file.hicache_arena import capacity as _arena_capacity

            nslots = _arena_capacity(arena)   # hf7d/hf7d2: the per-process visit baseline was sized by the ACTIVE count (64) and indexed by slots of the grown arena (IndexError 'index 92/64 is out of bounds for axis 0 with size 64', every pass failed from the first growth on, L3 write-behind dead, no slot ever freed): the file's geometry count
            # P0B-F3: an anchor arena and an arena with requested slots (``_ug``) spend a slice budget of their own, so
            # neither ends the pass before the other is reached; the other arenas keep the pass's one budget (L3WB-SLICE)
            _exempt = _urgent_first and (_anchor_arena or id(arena) in _ug)
            _arena_t0 = time.perf_counter()
            _arena_slices = 0
            # S109b: the record is SHARED (``<arena>.l3sec``): every rank reads which pages have their L3 copy as
            # memory (l3_secured.secured) -- the spills give a page up only then, never by a write of their own
            from flliper.srt.mem_cache import l3_secured as _l3s
            from flliper.srt import formhp_wrong_sum as _sums

            sec = getattr(arena, "_l3wb_sec", None)
            if sec is None:
                sec = arena._l3wb_sec = (np.full(nslots, -1, dtype=np.int64),
                                         np.zeros(nslots, dtype=np.uint64))
            sec_gen, sec_lo = sec
            slots, gens, klo, khi = arena.complete_census()
            tot["complete"] += int(slots.shape[0])
            if _anchor_arena and slots.shape[0]:
                try:   # INSTRUMENT (hf7d3 -> hf7d5): the anchors that stay unsecured -- declined for good (the policy took their file) and the secured share of the COMPLETE anchors now, per pass (memory reads)
                    _dn = _l3s.declined_mask(arena, slots, gens)
                    tot["declined_now"] = int(tot.get("declined_now", 0)) + (int(_dn.sum()) if _dn is not None else 0)
                    tot["anchor_complete"] = int(tot.get("anchor_complete", 0)) + int(slots.shape[0])
                    tot["anchor_secured"] = int(tot.get("anchor_secured", 0)) + int(_l3s.secured(arena, slots, self).sum())
                except Exception:  # noqa: BLE001
                    pass
            # L3WB-SLICE: THE LINE THAT MAKES A PAGE `new` -- its (generation,
            # key) is not the one this process last secured in that slot.
            _stale = (sec_gen[slots] != gens) | (sec_lo[slots] != klo)
            # S109-A5 (re-review R11): ... or the SHARED record does not hold this generation any more -- the L3 LRU
            # unlinked the file (``_l3sec_on_evict`` -> ``invalidate_stems``), in this process or in the sister
            # group's (P and D share the arena, each writer has its own baseline). Without it a page still COMPLETE
            # in L2 whose L3 file the cap took was never copied again: on every keep list for the rest of the boot,
            # an arena slot lost toward the D-WALL (R7).
            _pub = _l3s.arrays(arena, create=True)
            if _pub is not None and _pub[0] is not sec_gen:
                _stale |= np.asarray(_pub[0][slots]) != gens
            new = _l3_last.only(arena, slots, np.nonzero(_stale)[0], self._l3wb_only)
            # EVICT-SPILL 1110 F1a (boot 7xc3c: 9144 KV stems whose QSA twin was in neither tier were visited over and over, the pass wrote
            # nothing): a (slot, generation) the pair gate marked UNPAIRABLE is a final state -- not `new`, not urgent, not
            # `deferred`, never asked again. A reused slot has another generation and is new again.
            if new.shape[0]:
                _unp = _l3s.unpairable_mask(arena, slots[new], gens[new])    # None = nothing marked in this arena: free
                if _unp is not None and _unp.any():
                    tot["unpairable_skipped"] = int(tot.get("unpairable_skipped", 0)) + int(_unp.sum())
                    new = new[~_unp]
            new = _l3_own.judge(arena, slots, gens, new, tot)     # FORMHP-L3-OWN: what only our own measurements made is not written
            if new.shape[0] and not _sums.judged():               # FORMHP-WRONG-SUM: these pages stood here complete; what is wrong of them has closed the disk behind this line (the pair gate asks)
                tot["paused"], stop_all = "not_added_up", True
                break
            _gone = _l3s.let_go_mask(arena, slots[new], gens[new]) if new.shape[0] else None      # FORMHP-L3-ROOM: nor what the cap has taken twice, asked for or not
            if _gone is not None:
                tot["let_go"] = int(tot.get("let_go", 0)) + int(_gone.sum())
                new = new[~_gone]
            # a continuation resumes at the cursor (the census walks slots in
            # ascending order): each new page is visited at most ONCE per cycle,
            # so a head that never secures cannot eat every continuation's
            # budget, and the cycle ends. What turns new behind the cursor
            # meanwhile is the next cycle's (one tick later).
            cur = int(getattr(arena, "_l3wb_cursor", 0) or 0)
            # S109b: the slots a spill asked for (l3_secured.request) are visited first, cursor or not
            if _urgent_first and _snap:
                _urg = _snap.get(id(arena))
                if _urg is None:
                    _urg = np.zeros(0, dtype=np.int64)
                _l3s.drop_urgent(arena, _urg)   # P0D Fix 1a: exactly the snapshot's slots leave the set; later requests stay queued
            else:
                _urg = _l3s.take_urgent(arena)
            if _anchor_arena and new.shape[0]:
                # P0D Fix 2: an anchor the L3 evictor took by POLICY is not written again (S109-A5 would, at once: the ping-pong) -- unless a
                # claim asked for its slot
                _dm = _l3s.declined_mask(arena, slots[new], gens[new])
                if _dm is not None and _dm.any():
                    _keep = ~_dm
                    if _urg.shape[0]:
                        _keep |= np.isin(slots[new], _urg)
                    tot["declined"] = int(tot.get("declined", 0)) + int((~_keep).sum())
                    new = new[_keep]
            _urg_new = np.zeros(0, dtype=new.dtype)
            if _urg.shape[0] and new.shape[0]:
                _um = np.isin(slots[new], _urg)
                _urg_new, new = new[_um], new[~_um]
                tot["urgent"] = int(tot.get("urgent", 0)) + int(_urg_new.shape[0])
            if cur and new.shape[0]:
                new = new[int(np.searchsorted(slots[new], cur)):]
            if _urg_new.shape[0]:
                new = np.concatenate([_urg_new, new])
            if not new.shape[0]:
                arena._l3wb_done = True
                continue
            tot["new"] += int(new.shape[0])
            total = int(arena.slot_bytes)
            cap = max(1, budget // max(1, total))
            # first slice small (16 stems): its cost sizes the next ones
            step = int(getattr(arena, "_l3wb_step", 0) or 16)
            pos = 0
            n_new = int(new.shape[0])
            refused = False
            while pos < n_new:
                if _urgent_first and not _exempt and slice_s > 0:
                    # P0D Fix 1c: an ordinary arena's budget starts when the preferred arenas (anchor, requested) are done -- the
                    # anchor slices (130-240 ms of 115 MB anchors against 25 ms) used up the pass's one deadline before the QSA / KV
                    # arena was reached (3002 of 3470 passes: slices=1 deferred=16428); each ordinary arena still gets >= 1 slice
                    if _ord_t0[0] is None:
                        _ord_t0[0] = time.perf_counter()
                    _dl, _ns = _ord_t0[0] + slice_s, _ord_slices[0]
                else:
                    _dl = ((_arena_t0 + slice_s) if (_exempt and slice_s > 0) else deadline)
                    _ns = _arena_slices if _exempt else tot["slices"]
                if _dl is not None and _ns and time.perf_counter() >= _dl:
                    # the budget is used up at a slice edge: stop, remember
                    if _urgent_first and _anchor_arena:
                        # P0D Fix 1c: the anchor arena's own cut is its normal mode (every pass from slot 0, fresh budget): it
                        # must not keep the CYCLE open -- ``sliced`` made ``cont`` True in 6997 of 7022 passes and the cycle never
                        # ended (QSA stayed ``done``)
                        tot["own_cut"] = int(tot.get("own_cut", 0)) + 1
                    else:
                        tot["sliced"] = True
                    if _urgent_first and pos < int(_urg_new.shape[0]):
                        # P0D Fix 1a: requested slots this cut did not reach are requested again (the snapshot took them)
                        _l3s.request(arena, slots[new[pos:int(_urg_new.shape[0])]])
                    tot["deferred"] += n_new - pos
                    # S109b: urgent slots lead the list out of slot order -- the cursor names the first ORDINARY
                    # page not reached, so the continuation keeps its ascending walk
                    _cpos = max(pos, int(_urg_new.shape[0]))
                    arena._l3wb_cursor = int(slots[new[_cpos if _cpos < n_new else pos]])
                    if not _exempt:
                        stop_all = True   # the pass's budget is used up here (unchanged for an ordinary arena)
                    # P0B-F3: an anchor arena and an arena with requested slots spend a budget of their own -- the
                    # pass goes on with the next arena
                    break
                why = quiet()
                if why:
                    if _urgent_first and pos < int(_urg_new.shape[0]):
                        _l3s.request(arena, slots[new[pos:int(_urg_new.shape[0])]])      # (as at the budget's edge: asked for, not reached, asked for again)
                    tot["paused"] = why
                    tot["pending"] += n_new - pos
                    stop_all = True
                    break
                part = new[pos:pos + step]
                pos += int(part.shape[0])
                ts = time.perf_counter()
                if _f2gil.on():
                    _f2gil.l3wb_slice_open(ts)  # formhp-f2gil-1109 MP-C: one store (the open slice counts up to the pass's end)
                tot["last_slice_at_ms"] = (ts - t0) * 1e3
                tc = time.thread_time()
                # the stem of a NEW page only -- once per page in its lifetime
                stems = [arena.slot_stem(int(s)) for s in slots[part].tolist()]
                on = self._stat_stems([s for s in stems if s])
                tot["stat_ms"] += (time.perf_counter() - ts) * 1e3
                tot["stat_cpu_ms"] += (time.thread_time() - tc) * 1e3
                have = np.fromiter((bool(s) and s in on for s in stems), dtype=bool, count=len(stems))
                look = self._l3_look(pio, stems, total)
                bare = {s for s, x in (look or {}).items() if x in (1, 4)}      # (whether the index knows the file or not)
                if look is not None:
                    have &= np.fromiter((look.get(s) in (0, 3) for s in stems), dtype=bool, count=len(stems))
                sec_gen[slots[part[have]]] = gens[part[have]]
                sec_lo[slots[part[have]]] = klo[part[have]]
                # S109b: every rank reads it; S109-A5-N1: re-read against the index after the publish
                self._l3wb_publish(arena, slots[part[have]], gens[part[have]],
                                   [stems[j] for j in np.nonzero(have)[0].tolist()], sec_gen)
                tot["on_disk"] += int(have.sum())
                todo = part[~have & np.fromiter((bool(s) for s in stems), dtype=bool,
                                                count=len(stems))]
                stem_of = dict(zip(part.tolist(), stems))
                if todo.shape[0]:
                    # QS: a KV page waits for its QSA index on disk (the QSA
                    # arena went first); one whose index is in neither tier is
                    # not written -- it is asked again next cycle
                    tp = time.perf_counter()
                    allowed, pair = self._l3_pair_gate(arena, [stem_of[i] for i in todo.tolist()],
                                                       "write_behind", copy_sidecars=False)
                    tot["pair_ms"] += (time.perf_counter() - tp) * 1e3
                    _us = pair.get("unpairable_stems")
                    if _us:
                        # EVICT-SPILL 1110 F1a: the twin is in neither tier -- the page can not be written (pair rule): final at the second sighting
                        _usset = set(_us)
                        _ui = [i for i in todo.tolist() if stem_of[i] in _usset]
                        if _ui:
                            # a first sighting is a STRIKE (``l3_secured.UNP_CONFIRM_S``): the page stays asked-again as before; the
                            # second one, that long after, makes it final
                            tot["unpairable_marked"] = int(tot.get("unpairable_marked", 0)) + int(
                                _l3s.mark_unpairable(arena, slots[_ui], gens[_ui]) or 0)
                    if pair["kv_unpaired"] or pair["kv_waiting"] or pair.get("nan_blocked"):
                        # formhp-e1fix-1103 v5b2: a nan-blocked gate (allowed empty) filters too -- before, only unpaired /
                        # waiting did, and a blocked gate let every page through
                        keep = np.fromiter((stem_of[i] in allowed for i in todo.tolist()),
                                           dtype=bool, count=int(todo.shape[0]))
                        tot["unpaired"] += pair["kv_unpaired"]
                        tot["pending"] += pair["kv_waiting"]
                        tot["nan_blocked"] = int(tot.get("nan_blocked", 0)) + int(pair.get("nan_blocked", 0))
                        todo = todo[keep]
                room = cap - int(getattr(arena, "_l3wb_cycle_pages", 0))
                if todo.shape[0] > max(0, room):
                    tot["pending"] += int(todo.shape[0]) - max(0, room)
                    todo = todo[:max(0, room)]
                for off in range(0, int(todo.shape[0]), chunk):
                    if off:
                        why = quiet()
                        if why:
                            tot["paused"] = why
                            tot["pending"] += int(todo.shape[0]) - off
                            stop_all = True
                            break
                    # S36: reads overtake -- bounded wait per chunk, then the chunk is written anyway
                    tot["read_yield_ms"] += _gate.write_turn() * 1e3
                    sub = todo[off:off + chunk]
                    # ARENA-COPY-GEN: the pin, the post-copy check and the
                    # unpin are bound to the census generation (an arena
                    # without them -- a hermetic double -- keeps the key pin)
                    gen_bound = callable(getattr(arena, "pin_complete_gen", None))
                    if gen_bound:
                        ok = arena.pin_complete_gen(slots[sub], gens[sub], klo[sub], khi[sub])
                    else:
                        ok = arena.pin_complete(slots[sub], klo[sub], khi[sub])
                    pinned = sub[ok]
                    batch = []
                    _nf_n = 0   # formhp-l3finite-1102: non-finite state blobs dropped from this batch (aborted, not pending)
                    _own_before: dict = {}
                    try:
                        for i in pinned.tolist():
                            stem = stem_of[i]
                            # S38 review: asked BEFORE the reserve -- a status 2 (the sibling group's write-behind
                            # completed the page first) is this owner's only when it already was
                            _owns = getattr(self._evictor, "owns", None)
                            _own_before[stem] = bool(_owns(stem)) if callable(_owns) else True
                            if stem in bare and not self._l3_make_way([stem]):
                                tot["pending"] += 1
                                continue
                            if not self._evictor.reserve(
                                stem, total, key=stem,
                                owner_writes_whole_file=owner_write_covers_whole_file(
                                    is_mla_model=self._key_geom["is_mla_model"],
                                    canonical_extent_write=True,
                                ),
                            ):
                                refused = True
                                break
                            path = self._new_path(stem)
                            self._ensure_shard_dir(path)
                            batch.append((i, stem, path))
                        # formhp-l3finite-1102: a state blob that is not finite is never persisted (checked BEFORE the CRC, which would
                        # bless whatever bytes the slot holds); its reservation is aborted, the rest of the batch is written as before
                        _nf_extras = [None] * len(batch)
                        if batch:
                            _nf_bad, _nf_extras = self._l3_state_gate(
                                arena, [(int(slots[b[0]]), total, b[1]) for b in batch], "write_behind")
                            if _nf_bad:
                                for _k in sorted(_nf_bad):
                                    self._evictor.abort(batch[_k][1])
                                _nf_n += len(_nf_bad)
                                tot["nonfinite"] = int(tot.get("nonfinite", 0)) + len(_nf_bad)
                                _nf_extras = [e for _k, e in enumerate(_nf_extras) if _k not in _nf_bad]
                                batch = [b for _k, b in enumerate(batch) if _k not in _nf_bad]
                        # L3-CSUM: a blob's CRC from the pinned slot,
                        # taken BEFORE the write; the generation check
                        # after it proves the bytes did not move between
                        crcs = None
                        if batch and total >= L3_CSUM_MIN_BYTES and l3_csum_on():
                            crcs = [_crc32_of(arena.slot_view(int(slots[b[0]]), total)) for b in batch]
                            # nemochonk-1224 (FORMHP-STATE-TWICE): another text's state under this key is left out like a non-finite one
                            _tw = self._l3_state_twice([(crcs[_k], total, b[1], int(slots[b[0]])) for _k, b in enumerate(batch)], "write_behind")
                            if _tw:
                                for _k in sorted(_tw):
                                    self._evictor.abort(batch[_k][1])
                                _nf_n += len(_tw)
                                tot["state_twice"] = int(tot.get("state_twice", 0)) + len(_tw)
                                crcs, _nf_extras, batch = ([x for _k, x in enumerate(xs) if _k not in _tw] for xs in (crcs, _nf_extras, batch))
                        if batch:
                            _dc: list = []
                            try:
                                statuses = pio.write_pages(
                                    [b[2] for b in batch], [total] * len(batch),
                                    [((0, total),)] * len(batch),
                                    [int(arena.slot_ptr(int(slots[b[0]]))) for b in batch], fsync,
                                    direct=(direct and int(total) >= self._l3wb_direct_min_bytes()),
                                    direct_counts=_dc,
                                )
                            except TypeError:   # a pageio double without the S36 keywords
                                statuses = pio.write_pages(
                                    [b[2] for b in batch], [total] * len(batch),
                                    [((0, total),)] * len(batch),
                                    [int(arena.slot_ptr(int(slots[b[0]]))) for b in batch], fsync,
                                )
                            tot["direct_extents"] += int(sum(_dc))
                            still = None
                            if gen_bound:
                                bi = np.asarray([b[0] for b in batch], dtype=np.int64)
                                still = arena.slots_still(slots[bi], klo[bi], khi[bi],
                                                          _ARENA_STATE_COMPLETE, gens=gens[bi])
                            for k_b, ((i, stem, _path), st) in enumerate(zip(batch, statuses)):
                                if still is not None and not bool(still[k_b]):
                                    # the slot moved under the copy (freed +
                                    # re-claimed): the file may hold another
                                    # page -- unpublish what THIS pass wrote,
                                    # never mark the page secured
                                    self._l3_unpublish_torn(stem, _path, st, "write_behind")
                                    tot["torn"] += 1
                                    continue
                                if st == 0 and crcs is not None:
                                    l3_csum_write(_path, crcs[k_b], total, extra=_nf_extras[k_b])
                                if st == 2 and not _own_before.get(stem, True):
                                    # S38 review (S36 risk 4): complete already, written by ANOTHER writer (the
                                    # sibling group's pass over the same shared arena) -- secured, but counted
                                    # as the sibling's and never unlinked here (MUST_FIX 4), not a second
                                    # owner of the file
                                    self._evictor.adopt_foreign(stem)
                                    sec_gen[slots[i]] = gens[i]
                                    sec_lo[slots[i]] = klo[i]
                                    self._l3wb_publish(arena, [slots[i]], [gens[i]], [stem], sec_gen)
                                    tot["on_disk"] += 1
                                    tot["foreign_done"] = int(tot.get("foreign_done", 0)) + 1
                                elif st in (0, 2):
                                    _enter(self._evictor, stem, st)
                                    sec_gen[slots[i]] = gens[i]
                                    sec_lo[slots[i]] = klo[i]
                                    self._l3wb_publish(arena, [slots[i]], [gens[i]], [stem], sec_gen)
                                    tot["written"] += 1
                                    tot["bytes"] += total
                                    if _anchor_arena:
                                        tot["anchor_written"] += 1
                                    arena._l3wb_cycle_pages = int(getattr(arena, "_l3wb_cycle_pages", 0)) + 1
                                else:
                                    self._evictor.abort(stem)
                                    tot["pending"] += 1
                    finally:
                        if gen_bound:
                            arena.unpin_gen(slots[pinned], gens[pinned])
                        else:
                            arena.unpin(slots[pinned])
                    if refused:
                        tot["refused"] += 1
                        tot["pending"] += int(todo.shape[0]) - off - len(batch) - _nf_n
                        break
                _te = time.perf_counter()
                sl_ms = (_te - ts) * 1e3
                if _f2gil.on():
                    _f2gil.l3wb_slice_done(ts, _te)  # formhp-f2gil-1109 MP-C: the paired stamps (start, end), one deque append
                tot["slices"] += 1
                _arena_slices += 1
                if _urgent_first and not _exempt:
                    _ord_slices[0] += 1
                if sl_ms > tot["slice_max_ms"]:
                    tot["slice_max_ms"] = sl_ms
                    tot["slice_max_stems"] = int(part.shape[0])
                if slice_s > 0:
                    # the next slice is sized to about half the budget at the
                    # per-stem cost just measured (4..256 stems)
                    per = max(1e-6, sl_ms / 1e3 / max(1, int(part.shape[0])))
                    step = max(4, min(256, int(0.5 * slice_s / per + 1e-6)))
                    arena._l3wb_step = step
                if refused:
                    tot["pending"] += n_new - pos
                    arena._l3wb_done = True     # a refusal ends this arena's cycle
                    break
                if stop_all:
                    tot["pending"] += n_new - pos
                    break
            else:
                arena._l3wb_done = True
        if tot["written"]:
            self._l3_page_sums_said(pio)
        n = getattr(self, "_l3wb_n", 0) + 1
        self._l3wb_n = n
        self._l3wb_written = getattr(self, "_l3wb_written", 0) + tot["written"]
        if tot["sliced"]:
            self._l3wb_sliced_n = getattr(self, "_l3wb_sliced_n", 0) + 1
        tot["ms"] = (time.perf_counter() - t0) * 1e3
        tot["cpu_ms"] = (time.thread_time() - c0) * 1e3
        tot["unpairable_healed"] = _l3s_h.UNP_STATS["healed"] - _healed0
        _l3_own.say()
        self._p0b_note(tot, _urgent_first)
        over = slice_s > 0 and tot["ms"] > 4.0 * slice_s * 1e3
        if tot["torn"]:
            self._l3wb_torn = getattr(self, "_l3wb_torn", 0) + tot["torn"]
        if tot["written"] or tot["refused"] or tot["sliced"] or over or tot["torn"]:
            k = getattr(self, "_l3wb_logged", 0) + 1
            self._l3wb_logged = k
            if tot["anchor_written"]:
                self._l3wb_anchor_written = (getattr(self, "_l3wb_anchor_written", 0)
                                             + tot["anchor_written"])
            if k <= 32 or k % 64 == 0 or tot["refused"] or over or tot["anchor_written"]:
                logger.info(
                    "L3-REUSE WRITE-BEHIND pass=%d pages=%d bytes=%d ms=%.1f cpu_ms=%.1f "
                    "arenas=%d complete=%d new=%d on_disk=%d pending=%d refused=%d "
                    "unpaired=%d paused=%s written_total=%d budget=%s slice_ms=%.0f slices=%d "
                    "slice_max_ms=%.1f slice_max_stems=%d stat_ms=%.1f stat_cpu_ms=%.1f "
                    "pair_ms=%.1f deferred=%d cont=%d sliced_total=%d torn=%d torn_total=%d "
                    "anchor_pages=%d anchor_total=%d direct_extents=%d read_yield_ms=%.1f foreign_done=%d "
                    "urgent=%d urgent_arenas=%d own_cut=%d declined=%d declined_now=%d anchor_secured=%d/%d unpairable_skipped=%d unpairable_marked=%d unpairable_healed=%d "
                    "(L2 pages copied to the persistent L3 without a free; budget=hit: the pass stopped at a "
                    "slice edge and continues after the yield, deferred stems are NOT dropped)",
                    n, tot["written"], tot["bytes"], tot["ms"], tot["cpu_ms"],
                    tot["arenas"], tot["complete"], tot["new"], tot["on_disk"],
                    tot["pending"], tot["refused"], tot["unpaired"], tot["paused"] or "-",
                    self._l3wb_written,
                    ("hit" if tot["sliced"] else ("OVER" if over else "ok")) if slice_s > 0 else "off",
                    slice_s * 1e3, tot["slices"], tot["slice_max_ms"], tot["slice_max_stems"],
                    tot["stat_ms"], tot["stat_cpu_ms"], tot["pair_ms"], tot["deferred"],
                    int(bool(cont)), getattr(self, "_l3wb_sliced_n", 0),
                    tot["torn"], getattr(self, "_l3wb_torn", 0),
                    tot["anchor_written"], getattr(self, "_l3wb_anchor_written", 0),
                    int(tot.get("direct_extents", 0)), float(tot.get("read_yield_ms", 0.0)),
                    int(tot.get("foreign_done", 0)), int(tot.get("urgent", 0)), int(tot.get("urgent_arenas", 0)), int(tot.get("own_cut", 0)),
                    int(tot.get("declined", 0)), int(tot.get("declined_now", 0)), int(tot.get("anchor_secured", 0)), int(tot.get("anchor_complete", 0)),
                    int(tot.get("unpairable_skipped", 0)), int(tot.get("unpairable_marked", 0)),
                    int(tot.get("unpairable_healed", 0)),
                )
        return tot

    _P0B_SAID: dict = {}
    #: F3 (l3-qsa-paar-1106): how many DISTINCT held-back KV stems the pair gate
    #: remembers per process. Bounded on purpose: the counter answers "how many
    #: different pages never reached L3", and past this size that answer is
    #: already "the whole tail", so further entries buy nothing.
    _L3_PAIR_DISTINCT_MAX = 200000

    def _p0b_note(self, tot: dict, switch: bool) -> None:
        """P0B-F3 live lines. ``ON`` once per state change with the pass's inputs; ``FEATURE-EFFECT name=p0b-l3wb``: metric = KV
        pages the write-behind wrote per pass in which an anchor was written too (the starved state of boot A is
        0: pages == anchor_pages; target 1 page, higher is better; ``kv_pages`` per window = per minute at the default window),
        ``urgent`` (requested slots served first), ``urgent_arenas``, ``anchor_pages``. Instruments only."""
        try:
            from flliper.srt import feature_effect as _fe

            if "p0b-l3wb" not in _fe._FEATURES:
                def _p0b_verdict(f, win_s):
                    c = f.counters
                    v, why = _fe.default_verdict(f, win_s)
                    return v, why, ("kv_pages=%d anchor_pages=%d urgent=%d urgent_arenas=%d" % (
                        int(c.get("kv_pages", 0)), int(c.get("anchor_pages", 0)), int(c.get("urgent", 0)),
                        int(c.get("urgent_arenas", 0))))

                _fe.register("p0b-l3wb", "kv_pages_per_pass_with_anchor", 1.0, None, cost="one_slice_per_anchor_and_requested_arena",
                             lower_is_better=False, physics_src="unknown(no_measured_floor_of_the_copy)", verdict_fn=_p0b_verdict)
            kv = int(tot.get("written", 0)) - int(tot.get("anchor_written", 0))
            _fe.count("p0b-l3wb", "kv_pages", max(0, kv))
            _fe.count("p0b-l3wb", "anchor_pages", int(tot.get("anchor_written", 0)))
            _fe.count("p0b-l3wb", "urgent", int(tot.get("urgent", 0)))
            _fe.count("p0b-l3wb", "urgent_arenas", int(tot.get("urgent_arenas", 0)))
            if tot.get("anchor_written"):
                _fe.observe("p0b-l3wb", float(max(0, kv)))
            # P0D Fix 1 FEATURE-EFFECT p0d-wb: does the cycle end? metric = the share of passes that ask for a continuation (``cont``);
            # boot A 230az: 6997 of 7022 passes (0.996). ``cycles_ended`` = passes that finished their cycle (target >= 1 per
            # window while there is work), ``own_cut`` = anchor-arena cuts that no longer hold the cycle open.
            if "p0d-wb" not in _fe._FEATURES:
                def _p0d_verdict(f, win_s):
                    c = f.counters
                    n = int(f.seen.get("metric", 0))
                    cont = sum(f.samples.get("metric", []) or [0.0])
                    extra = "passes=%d cont_share=%.3f cycles_ended=%d own_cut=%d kv_pages=%d" % (
                        n, cont / n if n else 0.0, int(c.get("cycles_ended", 0)), int(c.get("own_cut", 0)), int(c.get("kv_pages", 0)))
                    if n and not int(c.get("cycles_ended", 0)):
                        return "IMPL_GAP", "%d passes in the window and no cycle ended (cont_share %.3f)" % (n, cont / n), extra
                    return "OK", "%d cycle(s) ended in %d passes" % (int(c.get("cycles_ended", 0)), n), extra

                _fe.register("p0d-wb", "cont_share", 0.99, None, cost="none", lower_is_better=True,
                             physics_src="unknown(no_measured_floor)", verdict_fn=_p0d_verdict)
            _fe.observe("p0d-wb", 1.0 if tot.get("sliced") else 0.0)
            if not tot.get("sliced"):
                _fe.count("p0d-wb", "cycles_ended")
            _fe.count("p0d-wb", "own_cut", int(tot.get("own_cut", 0)))
            _fe.count("p0d-wb", "kv_pages", max(0, int(tot.get("written", 0)) - int(tot.get("anchor_written", 0))))
            # p0g-churn FEATURE-EFFECT: the anchor copies of this pass (the evictor counts the ones it takes again within 60 s as ``evicted_young``, the turn end counts
            # the anchors it did not claim as ``thinned``). Soll: evicted_young ~ 0.
            from flliper.srt.mem_cache import l3_anchor_policy as _ap_f

            _ap_f.churn_fe()
            _fe.count("p0g-churn", "written", int(tot.get("anchor_written", 0)))
            # EVICT-SPILL 1110 F1a FEATURE-EFFECT l3wb-unpairable: the terminal state "unpairable" ends the write-behind's livelock on KV pages whose
            # QSA twin is in neither tier (boot 7xc3c: pass rate 7 -> 37 per second, written_total flat, GIL taken from the scheduler).
            # metric = write-behind passes per second in the window (Soll <= 10, the acceptance of evict-spill-prep-1110.md; lower is better);
            # ``marked`` = pages made final, ``skipped`` = visits saved, ``ignored`` = requests refused, ``wake_saved`` = wake-ups not sent.
            if "l3wb-unpairable" not in _fe._FEATURES:
                def _unp_verdict(f, win_s):
                    c = f.counters
                    n = int(f.seen.get("metric", 0))
                    rate = n / max(1e-9, float(win_s))
                    extra = "passes=%d marked=%d healed=%d skipped=%d ignored=%d wake_saved=%d" % (
                        n, int(c.get("marked", 0)), int(c.get("healed", 0)), int(c.get("skipped", 0)), int(c.get("ignored", 0)),
                        int(c.get("wake_saved", 0)))
                    if rate > 10.0:
                        return "IMPL_GAP", "%.1f write-behind passes per second (Soll <= 10)" % rate, extra
                    return "OK", "%.1f write-behind passes per second" % rate, extra

                _fe.register("l3wb-unpairable", "passes_per_s", 10.0, None, cost="one_numpy_compare_per_pass_and_arena",
                             lower_is_better=True, physics_src="measured(04:14-04:18Z_boot_7xc3c_37_per_s_livelock)",
                             verdict_fn=_unp_verdict)
            _fe.observe("l3wb-unpairable", 1.0)
            _fe.count("l3wb-unpairable", "marked", int(tot.get("unpairable_marked", 0)))
            _fe.count("l3wb-unpairable", "skipped", int(tot.get("unpairable_skipped", 0)))
            _fe.count("l3wb-unpairable", "healed", int(tot.get("unpairable_healed", 0)))
            from flliper.srt.mem_cache import l3_secured as _l3s_fe

            _st = _l3s_fe.UNP_STATS
            _prev_i, _prev_w = self.__dict__.get("_unp_fe_booked", (0, 0))
            if _st["ignored"] != _prev_i or _st["wake_saved"] != _prev_w:
                _fe.count("l3wb-unpairable", "ignored", _st["ignored"] - _prev_i)
                _fe.count("l3wb-unpairable", "wake_saved", _st["wake_saved"] - _prev_w)
                self._unp_fe_booked = (_st["ignored"], _st["wake_saved"])
            state = ("on" if switch else "off", bool(tot.get("urgent_arenas")))
            if self._P0B_SAID.get("state") != state:
                self._P0B_SAID["state"] = state
                if switch:
                    logger.info("P0B-F3 ON fn=l3_write_behind_pass urgent-first inputs: urgent_arenas=%d urgent=%d anchor_pages=%d "
                                "kv_pages=%d slices=%d new=%d sliced=%d (an anchor arena and an arena with requested slots "
                                "spend a slice budget of their own)", int(tot.get("urgent_arenas", 0)), int(tot.get("urgent", 0)),
                                int(tot.get("anchor_written", 0)), max(0, kv), int(tot.get("slices", 0)), int(tot.get("new", 0)),
                                int(bool(tot.get("sliced"))))
                else:
                    logger.info("P0B-F3 BLOCKED fn=l3_write_behind_pass reason=switch_off (FLLIPER_PDFLIP_L3WB_URGENT_FIRST=0: "
                                "anchors first, one global slice budget)")
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _l3_state_twice(self, entries, site: str) -> set:
        """nemochonk-1224 (FORMHP-STATE-TWICE): ``entries`` = ``[(crc, total, stem, slot), ...]`` about to be written, their checksums just
        taken. The indexes of states whose very bytes were written under another TEXT's key (``mem_cache/state_twice``): named, left out."""
        out = set()
        for k, (crc, total, stem, slot) in enumerate(entries):
            if crc is None or not is_state_stem(stem):
                continue
            page = _state_twice.page_of(stem)
            old = _state_twice.BOOK.ask(crc, total, page, slot)
            if old is not None:
                _state_twice.BOOK.say(page, slot, site, old)
                out.add(k)
        return out

    def _l3_state_gate(self, arena, entries, site: str):
        """formhp-l3finite-1102, the WRITE side: ``entries`` = ``[(slot, total, stem), ...]`` about to be written L2 -> L3. Returns
        ``(bad, extras)``: the indexes of state blobs that are NOT finite (the caller drops them before the CRC) and, per entry, the
        sidecar fields of a checked finite blob (``finite`` + one CRC32 per layer) or None. Only registered state layouts are checked;
        KV / QSA pages pass untouched. Runs on the writer's own thread (the write-behind / the claim-room sink), never in a forward."""
        extras = [None] * len(entries)
        # FORMHP-STATE-TWICE: a state already refused as another text's is not read (and summed) again on every pass
        bad = {k for k in _state_twice.BOOK.bad_of([e[2] for e in entries]) if is_state_stem(entries[k][2])} if entries else set()
        if not entries or not _STATE_LAYOUTS or not state_finite_on():
            return bad, extras
        from flliper.srt.mem_cache import state_finite as _sf

        _pool = _sf._REG.get(id(arena))
        if _pool is not None:   # K2B-1102: the device load checks that completed -- named, struck (file ops: this thread)
            _sf.settle_loads(_pool, backend=self)
        for k, (slot, total, stem) in enumerate(entries):
            if k in bad or int(total) not in _STATE_LAYOUTS or not is_state_stem(stem):   # by size AND stem kind, never size alone
                continue
            # K2B-1102: the bit the device check left on the slot (on the copy stream, before the D2H) decides
            bit, first, badv = _sf.verdict(arena, int(slot))
            if bit == _sf.FINITE:
                extras[k] = {"finite": True, "finite_src": "device"}
                continue
            if bit == _sf.NONFINITE:
                bad.add(k)
                _STATE_SAID["write"] += 1
                _n = _STATE_SAID["write"]
                if _n <= 32 or _n % 256 == 0:
                    logger.error("L3-STATE-NONFINITE write n=%d site=%s stem=%s first_bad_layer=%d bad_values=%d src=device -- NOT "
                                 "persisted (the device check on the copy stream found it before the D2H)", _n, site,
                                 str(stem)[:48], first, badv)
                continue
            # UNKNOWN (no device check on record in this process): strand 1's host check, counted -- never unchecked
            if not callable(getattr(arena, "slot_view", None)):
                continue
            _STATE_SAID["unverified"] = _STATE_SAID.get("unverified", 0) + 1
            if _STATE_SAID["unverified"] <= 8 or _STATE_SAID["unverified"] % 256 == 0:
                logger.warning("L3-STATE-FINITE unverified n=%d site=%s stem=%s: no device check on record for this slot; "
                               "checked on the host", _STATE_SAID["unverified"], site, str(stem)[:48])
            rep = state_check(arena.slot_view(int(slot), int(total)), int(total))
            if rep is None:
                continue
            if rep["finite"]:
                extras[k] = {"finite": True, "layer_crc": rep["layer_crc"]}
                _STATE_SAID["digest"] += 1
                _d = _STATE_SAID["digest"]
                if _d <= 8 or _d % 512 == 0:
                    lc = rep["layer_crc"]
                    logger.info("L3-STATE-DIGEST write n=%d site=%s stem=%s layers=%d finite=yes crc[0]=%08x crc[%d]=%08x", _d, site,
                                str(stem)[:48], len(lc), lc[0], len(lc) - 1, lc[-1])
                continue
            bad.add(k)
            _STATE_SAID["write"] += 1
            _n = _STATE_SAID["write"]
            if _n <= 32 or _n % 256 == 0:
                logger.error("L3-STATE-NONFINITE write n=%d site=%s stem=%s first_bad_layer=%s bad_layers=%d bad_values=%d -- NOT "
                             "persisted (the CRC would bless the poisoned bytes; 02.11.: 83 such GDN states restored NaN in every "
                             "later boot); the L2 page leaves without an L3 copy", _n, site, str(stem)[:48],
                             rep["first_bad_layer"], rep["bad_layers"], rep["bad_values"])
        return bad, extras

    def _l3_state_load_ok(self, arena, slot: int, stem: str, path: str, total: int, rep: Optional[dict] = None) -> bool:
        """formhp-l3finite-1102, the LOAD side: the state blob just read from L3 into ``slot``. True = finite (or not a registered
        state layout). False = NOT finite: the file and its sidecar are moved aside (``.nonfinite706`` -- kept, never deleted), the
        stem struck from the index and the evictor, NAMED with the first bad layer -- a miss, the request recomputes from the last
        good anchor. ``rep`` = this read's check, where it was made already (:func:`state_check_mt`)."""
        if not _STATE_LAYOUTS or int(total) not in _STATE_LAYOUTS or not is_state_stem(stem) or not state_finite_on():
            return True
        rep = rep if rep is not None else state_check(arena.slot_view(int(slot), int(total)), int(total))
        if rep is None or rep["finite"]:
            return True
        _l3_returns.state("wrong")
        moved = False
        try:
            if path and os.path.exists(path):
                os.replace(path, path + L3_STATE_BAD_SUFFIX)
                if os.path.exists(path + L3_CSUM_SUFFIX):
                    os.replace(path + L3_CSUM_SUFFIX, path + L3_STATE_BAD_SUFFIX + L3_CSUM_SUFFIX)
                moved = True
            idx = getattr(self._evictor, "l3_index", None)
            if idx is not None:
                idx.remove([stem])
            _forget = getattr(self._evictor, "forget", None)
            if callable(_forget):
                _forget([stem])
        except Exception:  # noqa: BLE001 - the miss stands either way
            pass
        _STATE_SAID["load"] += 1
        logger.error("L3-STATE-NONFINITE load n=%d stem=%s first_bad_layer=%s bad_layers=%d bad_values=%d moved_aside=%s (a persisted "
                     "state that is not finite: a named MISS, never loaded -- the request recomputes)", _STATE_SAID["load"],
                     str(stem)[:48], rep["first_bad_layer"], rep["bad_layers"], rep["bad_values"], moved)
        return False

    def _l3_csum_verify(self, arena, slot: int, stem: str, path: str, total: int, crc: Optional[int] = None, way: str = "host-ram") -> bool:
        """L3-CSUM: the blob just read into ``slot`` against its sidecar.
        True = verified, or no sidecar (pre-N2 blob, counted). False = a
        MISMATCH: named, the file moved aside (``.csumbad706`` -- kept, never
        deleted) so the recomputed blob can be written again."""
        side = l3_csum_read(path) if path else None
        if side is None:
            self._l3_csum_legacy = getattr(self, "_l3_csum_legacy", 0) + 1
            _l3_returns.state("without_sum", way)
            return True
        want_crc, want_total = side
        got = (crc if crc is not None else _crc32_of(arena.slot_view(int(slot), int(total)))) if want_total == int(total) else None   # (``crc``: this read's check has it already)
        if got == want_crc:
            self._l3_csum_ok = getattr(self, "_l3_csum_ok", 0) + 1
            _l3_returns.state("right", way)
            return True
        _l3_returns.state("wrong", way)
        # formhp-l3finite-1102: a sidecar with per-layer digests names the first layer whose bytes differ (the stage + layer of a change)
        first_diff = "-"
        try:
            want_layers = l3_csum_read_layers(path)
            if want_layers and got is not None:
                rep = state_check(arena.slot_view(int(slot), int(total)), int(total))
                if rep is not None:
                    first_diff = next((str(l) for l, (a, b) in enumerate(zip(rep["layer_crc"], want_layers)) if int(a) != int(b)), "none")
        except Exception:  # noqa: BLE001 - diagnostic only
            first_diff = "?"
        n = getattr(type(self), "_l3_csum_bad_n", 0) + 1
        type(self)._l3_csum_bad_n = n
        moved = False
        try:
            os.replace(path, path + L3_CSUM_BAD_SUFFIX)
            os.replace(path + L3_CSUM_SUFFIX, path + L3_CSUM_BAD_SUFFIX + L3_CSUM_SUFFIX)
            moved = True
            idx = getattr(self._evictor, "l3_index", None)
            if idx is not None:
                idx.remove([stem])
        except Exception:  # noqa: BLE001 - the miss stands either way
            pass
        logger.warning("L3-CSUM MISMATCH n=%d stem=%s crc=%s want=%08x total=%d want_total=%d moved_aside=%s first_diff_layer=%s "
                       "(a persisted blob whose bytes are not the bytes written: a named MISS, the request "
                       "recomputes)", n, stem, ("%08x" % got) if got is not None else "-", want_crc,
                       int(total), want_total, moved, first_diff)
        return False

    def _l3_state_right(self, stem: str, path: str, page: torch.Tensor, window) -> bool:
        """A recurrent state that was read past host RAM, because its places there were all taken (ANCHOR-BYPASS), and lies in ``page``. It is too large for PAGE-SUM, and the checksum in the file beside it was looked at by the fill alone:
        a state that came this way was taken as it came. It is asked what the fill asks, by the same code (L3-CSUM; is every number finite). False = put aside by name: a miss, and the request computes it."""
        total = int(window.total_bytes)
        if total < L3_CSUM_MIN_BYTES or tuple(window.extents) != ((0, total),):
            return True                                         # (PAGE-SUM has looked at it; of a part nobody can say it)
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        view = memoryview(page.reshape(-1).view(torch.uint8).numpy())
        slot, rep = types.SimpleNamespace(slot_view=lambda _slot, n: view[:n]), state_checked(view, stem, total)
        right = ((not l3_csum_on() or self._l3_csum_verify(slot, 0, stem, path, total, crc=rep.get("crc32"), way="past"))
                 and self._l3_state_load_ok(slot, 0, stem, path, total, rep=rep or None))
        self._l3_page_sums_said(_load_pageio())
        return right

    def _l3_page_wrong(self, stem: str, path: Optional[str], site: str, status: int = 5) -> None:
        """PAGE-SUM (qwen-1226, storage/file/pageio.c): the file under ``stem`` does not give the bytes that were written for this page (``status`` as pageio says it: 5 after a second reading). Named, moved aside
        (``.csumbad706`` -- kept, never deleted), struck from the index and the evictor's books: a miss. The request computes its rows, and the page can be written again. A file that cannot be moved is remembered:
        no lookup of this process finds it (:meth:`_stat_stems`)."""
        n = type(self)._l3_page_wrong_n = getattr(type(self), "_l3_page_wrong_n", 0) + 1
        moved = False
        try:
            if path and os.path.exists(path):
                os.replace(path, path + L3_CSUM_BAD_SUFFIX)
                moved = True
            idx = getattr(self._evictor, "l3_index", None)
            if idx is not None:
                idx.remove([stem])
            _forget = getattr(self._evictor, "forget", None)
            if callable(_forget):
                _forget([stem])
            if self.metadata_cache is not None:
                self.metadata_cache.remove(stem)
        except Exception as exc:  # noqa: BLE001 - the miss stands either way
            logger.warning("%s stem=%s: could not be put aside (%s: %s)", L3_PAGE_SUM_MARK, str(stem)[:48], type(exc).__name__, exc)
        if not moved and path and os.path.exists(path):
            self._l3_wrong_left = getattr(self, "_l3_wrong_left", frozenset()) | {stem}
        if n <= 32 or n % 256 == 0:
            logger.error("%s WRONG n=%d site=%s stem=%s status=%d moved_aside=%s: %s -- the page counts as not there, its rows are computed again", L3_PAGE_SUM_MARK, n, site, str(stem)[:48], status, moved,
                         {5: "the disk store gave other bytes than were written for it, twice", 3: "its file ended early"}.get(int(status), "its file could not be read"))

    def _l3_page_sum_shown(self) -> None:
        """PAGE-SUM: a check nobody has seen strike looks like a disk without a fault. So every start shows it, on this store's own filesystem (``PageIO.prove_sums``)."""
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        pio = _load_pageio()
        why = "no C helper: pages are written without a checksum and read unchecked" if pio is None else pio.prove_sums(self.file_path)
        if not why:
            logger.info("%s ON, shown at this start: a page written to %s came back, and with one bit changed it was not taken", L3_PAGE_SUM_MARK, self.file_path)
        elif not _page_sum_on():
            logger.info("%s off (FLLIPER_HICACHE_L3_PAGE_SUM=0): pages are written without a checksum and read unchecked", L3_PAGE_SUM_MARK)
        elif "takes no attributes" in why:
            logger.warning("%s not here: %s, and are read unchecked (%s)", L3_PAGE_SUM_MARK, why, self.file_path)
        else:
            logger.error("%s BLIND: %s", L3_PAGE_SUM_MARK, why)

    def _l3_page_sums_said(self, pio) -> None:
        """One line now and then: what the sums of this process's pages said (at the first pages, then at every doubling), and at once, a line a second at most, when a page or a state came back that nobody could check, or a wrong one: a
        number that is not said again has not grown."""
        counts = getattr(pio, "sum_counts", None)
        if not callable(counts):
            return
        c, states = counts(), (getattr(self, "_l3_csum_ok", 0), getattr(self, "_l3_csum_legacy", 0), getattr(type(self), "_l3_csum_bad_n", 0))
        seen, doubt, now = c["right"] + c["bare"] + c["wrong"] + c["set"] + sum(states), c["bare"] + c["wrong"] + c["part"] + sum(states[1:]), time.monotonic()
        doubt_said, at = getattr(self, "_l3_page_sums_doubt", (0, now - L3_PAGE_SUM_SAY_S))
        if seen >= getattr(self, "_l3_page_sums_next", 1) or (doubt != doubt_said and now - at >= L3_PAGE_SUM_SAY_S):
            self._l3_page_sums_next, self._l3_page_sums_doubt = 2 * seen, (doubt, now)
            logger.info("%s %s: %d pages read and right, %d without a sum (written by an older server), %d wrong, %d wrong past the page cache and right the ordinary way, %d read in part and not checked; %d written with a sum, "
                        "%d the filesystem took none for; recurrent states: %d read and right, %d without a checksum, %d wrong", L3_PAGE_SUM_MARK, "on" if _page_sum_on() else "OFF",
                        c["right"], c["bare"], c["wrong"], c["again"], c["part"], c["set"], c["unset"], *states)

    def _l3_unpublish_torn(self, stem: str, path: str, status: int, site: str) -> None:
        """ARENA-COPY-GEN: a copy whose slot moved during the write. What THIS
        copy published (pageio status 0: renamed into place; 1: a partial with
        its marker) is removed -- a clean miss, recomputed by the next reader
        -- and its evictor reservation aborted; a file that already existed
        (status 2) was not written from this slot and stays. Named, counted."""
        try:
            if status in (0, 1):
                from flliper.srt.mem_cache.canonical_page_store import marker_path, part_path

                for p in (path, part_path(path), marker_path(path), path + L3_CSUM_SUFFIX):
                    try:
                        os.unlink(p)
                    except FileNotFoundError:
                        pass
                idx = getattr(self._evictor, "l3_index", None)
                if idx is not None:
                    try:
                        idx.remove([stem])
                    except Exception:  # noqa: BLE001 - the index heals on its next scan
                        pass
            self._evictor.abort(stem)
        except Exception as exc:  # noqa: BLE001 - loud: a torn file left behind is named
            logger.warning("L3-COPY-TORN unpublish failed site=%s stem=%s (%s: %s)",
                           site, stem, type(exc).__name__, exc)
        n = getattr(type(self), "_l3_torn_n", 0) + 1
        type(self)._l3_torn_n = n
        if n <= 16 or (n & (n - 1)) == 0:
            logger.warning("L3-COPY-TORN n=%d site=%s stem=%s status=%d (the arena slot was freed and "
                           "re-claimed during its disk copy: the file is unpublished, a clean miss -- "
                           "never another page's bytes under this stem)", n, site, stem, int(status))

    def _arena_note_disk_home(self, arena, suffixed: str) -> None:
        """This blob's home is the DISK tier from now on (this process)."""
        homes = getattr(arena, "_disk_home", None)
        if homes is None:
            homes = arena._disk_home = set()
        homes.add(suffixed)
        arena._had_refusal = True

    def _arena_home_is_disk(self, arena, suffixed: str) -> bool:
        """(boot xsn159): ONE home per blob, decided by its first writer.

        A blob is written by several ranks, one extent each. When the arena
        is full, one rank's extent went to disk (partial + marker) while a
        later rank found room (after an eviction) and put its extent into
        the arena: the arena slot stayed CLAIMED forever, the disk partial
        never completed, and NO rank could read the blob -- the mamba anchor
        of the 4k prefix on xsn159, behind which every follower answered
        'store_absent' to PP0's told=4095 and P stopped. The rule: once any
        extent of a blob is on disk, every later extent of it goes to disk.
        Process-local memory first (free); the marker stat only once this
        arena has refused a write at all, so a cold arena pays nothing.
        """
        homes = getattr(arena, "_disk_home", None)
        if homes and suffixed in homes:
            return True
        if not getattr(arena, "_had_refusal", False):
            return False
        try:
            final = self._sharded_path(suffixed)
            from flliper.srt.mem_cache.canonical_page_store import marker_path
            if os.path.exists(marker_path(final)) or os.path.exists(final):
                self._arena_note_disk_home(arena, suffixed)
                return True
        except Exception:  # noqa: BLE001 - a stat failure is not a routing fact
            return False
        return False

    def arena_fill_from_disk(self, arena, stems, total_bytes: int, prefix: bool = False,
                             room_wait: bool = True, take_ref: bool = False, passthrough: bool = False):
        """The L3 -> L2 fill (see ``_arena_fill_from_disk_impl``); S23: this thread's live claims are registered for the
        run of the fill, so a sibling io thread's SELF-JOIN never takes them over. S36 ``passthrough=True`` (the KV
        store read): a stem the FULL arena cannot take is answered ``kv_passthrough.DURCHLAUF`` instead of waiting."""
        _prev = getattr(_FILL_TL, "active", False)
        _FILL_TL.active = True
        # STOREREAD-1023: the batched C stat of this fill records WHERE each stem lives; the read takes the path
        # from there instead of one Python os.stat per page (``_existing_path``) -- see ``_fill_read_paths``
        _prev_paths = getattr(_FILL_TL, "paths", None)
        _FILL_TL.paths = {} if fill_read_nostat_on() else None
        try:
            return self._arena_fill_from_disk_impl(arena, stems, total_bytes, prefix=prefix, room_wait=room_wait,
                                                   take_ref=take_ref, passthrough=passthrough)
        finally:
            _FILL_TL.active = _prev
            _FILL_TL.paths = _prev_paths
            _fill_live_drop_thread()

    def _arena_fill_from_disk_impl(self, arena, stems, total_bytes: int, prefix: bool = False,
                                   room_wait: bool = True, take_ref: bool = False, passthrough: bool = False):
        """The L3 -> L2 return path. For every stem that is NOT in the
        arena but IS on disk: claim a slot, read the whole canonical page from
        the disk store straight into the slot, complete it. Returns one entry
        per stem: the slot (COMPLETE, no reference taken yet), or None when
        the page is not on disk / could not be read / is being filled by
        another writer right now (join later, it is a miss for this read).
        Before the arena was a write-only sink towards the disk: a
        page evicted to L3 was never read back, the prefix was recomputed.

        ``prefix=True`` (EG review of L3-FAST, (a)): the stems are a PREFIX
        walk -- nothing past the first page that can not be had (not on disk,
        or a claim that yields no slot) is claimed or read; claims already
        taken past it are freed unread. The answer for those stems is None.

        ``take_ref=True`` (REF-AT-LAND-1014): every slot is REFERENCED the moment
        it lands in the answer (own fill completed, a join completed, raced in
        COMPLETE) and the reference is the caller's; a slot that cannot be
        referenced any more is answered None. Before, the answer carried no
        reference until the caller's walk -- while this fill still waited on
        its joins (up to seconds), another rank's arena clock took the pages it
        had just completed (NF h18 fe799c4d6e P, pdflip-0-2: PP2 filled
        322 + joined 405, landed 297 of 1440; PP0/PP1 polled the vanished
        stems 5 s; 74212 tokens recomputed)."""
        n = len(stems)
        out = _RefOnLand(arena, n) if (take_ref and ref_at_land_on()) else [None] * n
        if n == 0:
            return out
        try:
            on_disk = self._stat_stems(list(stems))
        except Exception:  # noqa: BLE001 - no stat, no fill
            return out
        # L3-FAST (28.09., 27B boots: 1.4-3.2k tokens/s against 10-115k the
        # disk gives -- measured with this pageio on the same store): ONE claim,
        # ONE completion and parallel reads for the whole batch instead of a
        # claim/read/complete per page. The claim statuses and what a page
        # yields are exactly the per-page loop's; only the calls are batched.
        t0 = time.perf_counter()
        _being_written = []
        if prefix:
            _gap = next((i for i, st in enumerate(stems) if st not in on_disk), n)
            # IN-FLIGHT (NF h8, P PP0, pdflip-18-52, 632 pages in the
            # store index, 47 read): P's early read during the D->P flip met
            # pages D's flip-time publish sweep was writing into the arena at
            # that moment (ARENA-CLAIM-OPEN claimed_by=D2 joined=D0+D1+D2
            # role=host-write covered=0 age_ms=113) -- not on disk yet, so the
            # walk ended at the first of them (3008 tokens, 41080 re-prefilled;
            # D read the same span 21 s later). A page that is not on disk but
            # CLAIMED in the arena by a live writer is awaited like a JOINED
            # stem (bounded, prefetch io thread only) instead of ending the walk.
            if _gap < n and fill_join_wait_ms() > 0:
                _gap = self._fill_extend_past_inflight(arena, stems, on_disk, _gap, out,
                                                       _being_written)
            _bw = set(_being_written)
            cand = [(i, st) for i, st in enumerate(stems[:_gap])
                    if i not in _bw and out[i] is None]
        else:
            cand = [(i, st) for i, st in enumerate(stems) if st in on_disk]
        # SELF-JOIN root (NF h16 pdflip-10-86): the C claim (arena_claim) answers
        # JOIN for ANY key already CLAIMED -- its own included -- so a stem
        # that appears twice in one fill would be claimed fresh once and then
        # JOINED to itself and waited on. One claim per stem; a repeat takes
        # the first one's answer.
        _dups: dict = {}
        _first: dict = {}
        _uniq = []
        for i, st in cand:
            if st in _first:
                _dups[i] = _first[st]
            else:
                _first[st] = i
                _uniq.append((i, st))
        cand = _uniq
        todo = []
        joined = []
        still_full = []
        if cand:
            _reap_orphans_before_fill(arena, [st for _, st in cand])
            claims = _fill_claim(arena, [st for _, st in cand], int(total_bytes))
            full = []
            for (i, st), (slot, status, gen) in zip(cand, claims):
                if status == 2:
                    out[i] = slot          # raced in by someone else: complete, usable
                elif status == 0:
                    todo.append((i, slot, gen, st))
                elif status == 4:
                    full.append((i, st))
                elif status == 1:
                    joined.append((i, slot, gen))
            if full:
                try:
                    # kept pages (hand-off, park) only as many as this
                    # fill lacks -- the 256 floor is for unkept pages
                    self._arena_evict_to_disk(arena, max(256, len(full)), need=len(full))
                except Exception:  # noqa: BLE001
                    pass
                still_full = []
                for (i, st), (slot, status, gen) in zip(
                        full, _fill_claim(arena, [st for _, st in full], int(total_bytes))):
                    if status == 0:
                        todo.append((i, slot, gen, st))
                    elif status == 2:
                        out[i] = slot
                    elif status == 1:
                        joined.append((i, slot, gen))
                    elif status == 4:
                        still_full.append((i, st))
        # STORE-SHORT (NF h6 3393a6aa21, P, pdflip-4-17, 3168 pages in
        # the store, 1024 read): the JOIN wait used to run BEFORE this fill
        # read its OWN claims. Two ranks with cross claims (PP0 held 202 stems,
        # PP2 385) then each waited out the bound (303/305 ms, completed=0)
        # for the other's claims, which the other only filled AFTER its own
        # wait -- PP2 filled its 385 in 460 ms, PP0 had given up at 303 ms and
        # freed its 202 unread (l3fill_past_prefix): read ended at 1024 pages,
        # 137216 tokens re-prefilled. Now: own claims are filled FIRST (up to
        # the first stem nobody can deliver), then the joins are awaited, and
        # the prefix is cut on what actually landed.
        if joined:
            # NF (y3w): a join is a claim another writer is still filling; this
            # fill writes nothing into it, so its open-writer mark goes at once
            # -- left behind, the slot could never be reaped nor complete
            _unclaim_fill_joins(arena, joined)
            # SELF-JOIN: claims this process holds are taken over and read now
            _self_fresh, joined = _take_over_self_joins(arena, stems, joined, int(total_bytes))
            if _self_fresh:
                todo.extend(_self_fresh)
        if prefix and todo:
            # (a): the first stem that neither raced in complete, nor got a
            # claim, nor is being filled by another writer ends the prefix --
            # claims past it are freed unread
            todo.sort(key=lambda t: t[0])
            _mine = {t[0] for t in todo}
            _theirs = {int(j[0]) for j in joined} | {int(f[0]) for f in still_full} | set(_being_written)
            _hard = next((i for i, _st in cand
                          if out[i] is None and i not in _mine and i not in _theirs), n)
            _past_t = [t for t in todo if t[0] > _hard]
            if _past_t:
                # ARENA-CHAIN (NF 14.10.): freed by GENERATION, like l3fill_complete_refused below and
                # On D. ``free_slots`` frees a slot in ANY state -- a claim another rank joined and completed
                # meanwhile went with it, together with the page a reader had found COMPLETE; free_if_gen only
                # gives up a slot that is still this fill's CLAIMED claim under the generation it took.
                _fg_past = getattr(arena, "free_if_gen", None)
                if callable(_fg_past):
                    _fg_past([t[1] for t in _past_t], [t[2] for t in _past_t], reason="l3fill_past_prefix")
                else:
                    _free_named(arena, [t[1] for t in _past_t], "l3fill_past_prefix")
                todo = [t for t in todo if t[0] < _hard]
        stats = {"filled": 0, "todo": 0, "threads": 0, "direct": 0, "reads": 0, "read_ms": 0.0}
        self._arena_fill_read_todo(arena, todo, int(total_bytes), out, stats)
        if still_full and passthrough:
            # S36 KV-DURCHLAUF:
            # the arena is FULL for these stems after the immediate eviction -- they are NOT waited for, they are
            # delivered as disk pages (read through into the device at the load). One rule for every rank
            # (kv_passthrough.passthrough_stems); nothing below waits on them.
            from flliper.srt.pdflip import kv_passthrough as _kd

            _dl = set(_kd.passthrough_stems(still_full, on_disk))
            if _dl:
                for i, _st in still_full:
                    if int(i) in _dl:
                        if isinstance(out, _RefOnLand):
                            _RefOnLand.__setitem__(out, int(i), _kd.DURCHLAUF)
                        else:
                            out[int(i)] = _kd.DURCHLAUF
                still_full = [(i, st) for i, st in still_full if int(i) not in _dl]
                stats["passthrough"] = len(_dl)
        if still_full and room_wait:
            # ROOM-WAIT (NF h8 2b27c61d48, P PP0, pdflip-0-10, 1853
            # pages in the store, 884 read): ten boot-start reads filled the
            # 6485-slot arena (complete 0 -> 6484 in 27 s); the 140 stems of
            # this batch that found it FULL got no slot from the evictor
            # (every page referenced by a read or pinned by a running
            # load-back, ``ARENA-EVICT need=140``) and ended the prefix --
            # 62272 tokens re-prefilled although every file was on disk.
            # Those references go within seconds (complete 5981).
            # Bounded, prefetch io thread only: evict + claim again until a
            # slot comes or the wait is spent; what gets a slot is read now.
            # READ-ROOM 1015: the clock found nothing -- every slot carries a tree/hold reference. Ask the trees
            # (every PP rank's scheduler) for the deficit before and while this fill waits; the read is never cut
            # at a full arena that holds L3-backed copies (pdflip/read_room.py).
            # review A3: one read id per fill, carried by every re-post (a peer rank never spills twice for it)
            _rr_id = _read_room.new_read_id(stems)
            _rr_t = _arbiter.now_ms()   # F2: verdicts after the first post answer this wait
            _read_room.post(arena, len(still_full), site="fill", read_id=_rr_id)
            _room = self._await_fill_room(arena, still_full, int(total_bytes), out, joined,
                                          stats=stats, read_id=_rr_id, posted_ms=_rr_t)
            if _room:
                self._arena_fill_read_todo(arena, _room, int(total_bytes), out, stats)
        if joined:
            # L3FILL-JOINED (2): wait (bounded, prefetch io thread only) for the
            # other writer instead of ending the prefix at its page
            _vanished: list = []
            _join_wait = fill_join_wait_ms(len(joined))
            _waited = _await_fill_joins(arena, stems, joined, _join_wait,
                                        vanished=_vanished if join_idle_ms() > 0 else None)
            for i, s_ in _waited.items():
                out[i] = s_
            # JOIN-IDLE-1014: a stem gone from the arena is claimed and read
            # here (generation 'moved' -> the reap below claims it again)
            joined = [j for j in joined if int(j[0]) not in _waited]
            # L3FILL-JOINED (3): a holder with no byte for the stale bound loses
            # the stem; this fill claims it fresh and reads it from disk.
            # JOIN-IDLE-1014: after the join wait's idle bound (default 1 s
            # without a move) -- never cut on a claim nobody fills.
            _verdicts: list = []
            _fresh = _reap_stale_live_joins(
                arena, stems, joined, int(total_bytes),
                min_ms_override=(join_idle_ms() if (join_liveness_on() and join_idle_ms() > 0) else None),
                out=out, verdicts=_verdicts)
            if _fresh:
                self._arena_fill_read_todo(arena, _fresh, int(total_bytes), out, stats)
            # H54 PARK-JOIN 1015: what the wait and the reap left. Named first
            # (JOIN-HELD: refs, merged writers, verdict per slot), then a
            # host-write holder loses the stem whatever its references and
            # byte progress -- L3 holds the page -- and a stem a peer stage
            # took over first is awaited once instead of ending the prefix.
            _fresh_i = {int(f[0]) for f in _fresh}
            _held = [j for j in joined if out[int(j[0])] is None and int(j[0]) not in _fresh_i]
            if _held and _join_wait > 0:
                # only after a join wait that ran (prefetch io thread): every
                # other caller keeps the immediate miss and never takes over
                _note_join_held(arena, _held, [v for j, v in zip(joined, _verdicts)
                                               if out[int(j[0])] is None and int(j[0]) not in _fresh_i]
                                if len(_verdicts) == len(joined) else None, "after_reap")
                _rejoined: list = []
                _hw = _take_over_host_write_joins(arena, stems, _held, int(total_bytes), out, _rejoined)
                if _hw:
                    self._arena_fill_read_todo(arena, _hw, int(total_bytes), out, stats)
                if _rejoined:
                    for i, s_ in _await_fill_joins(arena, stems, _rejoined,
                                                   fill_join_wait_ms(len(_rejoined))).items():
                        out[i] = s_
                _hw_i = {int(f[0]) for f in _hw}
                joined = [j for j in joined if out[int(j[0])] is None and int(j[0]) not in _hw_i]
        if _being_written:
            # IN-FLIGHT: the other writer's pages, awaited after this fill's own
            _w = _await_fill_joins(arena, stems, [(i, -1, 0) for i in _being_written],
                                   fill_join_wait_ms(len(_being_written)))
            for i, s_ in _w.items():
                out[i] = s_
        for i, f in _dups.items():
            out[i] = out[f]
        _read_depth_fill_reasons(stems, on_disk, out, joined, still_full, _being_written,
                                 stats, _gap if prefix else None)
        if prefix:
            _stop = next((i for i in range(_gap) if out[i] is None), _gap)
            for i in range(_stop + 1, n):
                out[i] = None   # landed past a hole: COMPLETE in the arena, not this read's
        if not stats["todo"]:
            return out
        k = getattr(self, "_1433_n", 0) + 1
        self._1433_n = k
        if k <= 8 or k % 256 == 0 or stats["todo"] >= L3_PARALLEL_MIN_PAGES:
            ms = (time.perf_counter() - t0) * 1000.0
            logger.info("#1433 L3->L2 fill: %d of %d pages read from disk into the arena (n=%d) threads=%d "
                        "ms=%.0f pages_per_s=%.0f read_ms=%.0f GB/s=%.2f direct=%d/%d", stats["filled"], stats["todo"], k, stats["threads"], ms,
                        stats["filled"] / max(1e-6, ms / 1000.0), stats["read_ms"], stats["filled"] * int(total_bytes) / max(1e-6, stats["read_ms"]) / 1e6,
                        stats["direct"], stats["reads"])      # (read_ms: the reads alone, and what they gave; the rest of ms is claims, checks, waits)
        if stats["direct"] < stats["reads"] and l3_read_direct_on():
            _note_buffered(stats["reads"] - stats["direct"], stats["reads"], getattr(self, "file_path", "?"))
        return out

    def _fill_extend_past_inflight(self, arena, stems, on_disk, gap: int, out, being_written) -> int:
        """IN-FLIGHT: walk on past ``gap`` over the stems that are not on disk
        but CLAIMED in the arena by a live writer (state 1) -- their indices go
        to ``being_written``; one that turned COMPLETE meanwhile lands in
        ``out``. Returns the new gap: the first stem that is neither on disk,
        nor complete, nor being written."""
        n = len(stems)
        find = getattr(arena, "find_slots", None)
        if not callable(find):
            return gap
        missing = [i for i in range(gap, n) if stems[i] not in on_disk]
        try:
            states = find([stems[i] for i in missing])
        except Exception:  # noqa: BLE001 - no answer, the old gap
            return gap
        state_of = {i: (int(sl), int(stt)) for i, (sl, stt) in zip(missing, states)}
        for i in range(gap, n):
            if stems[i] in on_disk:
                continue
            slot, state = state_of.get(i, (-1, 0))
            if slot >= 0 and state == 2:
                out[i] = slot          # completed by its writer since the caller looked
            elif slot >= 0 and state == 1:
                being_written.append(i)
            else:
                return i
        return n

    def _await_fill_room(self, arena, still_full, total_bytes: int, out, joined, stats=None, read_id=None,
                         posted_ms=None) -> list:
        """ROOM-WAIT: re-evict and re-claim the stems that found the arena FULL
        until each gets a slot or ``fill_room_wait_ms()`` is spent. Returns the
        fresh claims (todo entries); a stem another writer claimed meanwhile
        is unclaimed at once and APPENDED to ``joined`` (the caller's JOIN wait
        runs next and awaits it); one that raced in COMPLETE lands in ``out``."""
        wait_ms = fill_room_wait_ms()
        if wait_ms <= 0 or not still_full:
            return []
        pend = list(still_full)
        got = []
        t0 = time.perf_counter()
        # JOIN-LIVENESS: while slots keep coming the wait goes on (idle bound
        # = the room bound, emergency cap FLLIPER_PDFLIP_L3FILL_JOIN_CAP_S), and
        # each round's fresh claims are READ AT ONCE -- a claim held unread
        # through the rest of the wait is exactly what a peer's JOIN-WAIT
        # sits on (P pdflip-10-86).
        live = join_liveness_on() and stats is not None
        # READ-ROOM 1015: with the room request armed (group P) the idle bound is the request's own wait -- one
        # scheduler round of a chunk forward on three stages is longer than 5 s of nothing
        idle_ms = _read_room.wait_idle_ms(wait_ms, arena)
        deadline = t0 + (max(idle_ms, join_noprogress_cap_ms()) if live else idle_ms) / 1000.0
        last_move = t0
        read_now = 0
        rounds = 0
        _served0 = _read_room._ST.served
        # review A1: an armed room wait is a lifesign of this read (PP0's told Frist does not age it as idleness)
        _rr_iv = _read_room.room_wait_begin(arena)
        # ROOM-ARBITER 1016 (F3): the request of this fill registers its wait (every rank's file entry is what PP0
        # decides the oldest from); only an armed wait (READ-ROOM serves this arena) with a named request
        _arb = None
        _arb_rid = _arbiter.current_rid()
        if _rr_iv is not None and _arb_rid is not None and _arbiter.enabled():
            _arb = [_arbiter.register(arena, _arb_rid), _arb_rid, False, _arbiter.now_ms(), False, 0]
        # ROOM-VERDICTS 1016 (F2): [since t_ms (the post, then each progress), evidence] -- armed waits only
        _rv = None
        if _rr_iv is not None and _room_verdicts.enabled():
            _rv = [int(posted_ms) if posted_ms is not None else _arbiter.now_ms(), None]
        # S35: the L3 write-behind does not yield to a load that waits here (l3_write_behind._load_gate)
        from flliper.srt.mem_cache import l3_write_behind as _l3wb

        _l3wb.room_wait_enter()
        try:
            pend, got, read_now, rounds = self._await_fill_room_loop(
                arena, pend, got, int(total_bytes), out, joined, stats, live, idle_ms, deadline, last_move,
                read_now, rounds, read_id, arb=_arb, rv=_rv)
        finally:
            _l3wb.room_wait_exit()
            _read_room.room_wait_end(_rr_iv)
            if _rv is not None and _rv[1]:
                _room_verdicts.note_futile(len(pend), (time.perf_counter() - t0) * 1000.0, _rv[1])
            if _arb is not None:
                if _arb[2]:
                    # review A2: the yielded fill's landed references come back at its reap -- room on its way;
                    # recorded BEFORE the registration (its held count) goes, so no instant shows neither
                    _room_verdicts.note_giveback(arena, _arb_rid, _arb[5])
                    _arbiter.note_ended_young(arena, _arb_rid, len(pend))
                _arbiter.unregister(arena, _arb[0], _arb_rid)
        _ROOM_WAIT_N[0] += 1
        k = _ROOM_WAIT_N[0]
        if pend:
            _read_room.note_short(arena, len(pend), rounds, (time.perf_counter() - t0) * 1000.0, _served0)
        if k <= 16 or (k & (k - 1)) == 0 or pend:
            logger.info("L3-FILL ROOM-WAIT n=%d stems=%d claimed=%d still_full=%d rounds=%d waited_ms=%.0f "
                        "bound_ms=%d (the arena was FULL for these stems: evict + claim again instead of "
                        "ending the prefix; prefetch io thread only)",
                        k, len(still_full), len(got) + read_now, len(pend), rounds,
                        (time.perf_counter() - t0) * 1000.0, int(wait_ms))
        return got

    def _await_fill_room_loop(self, arena, pend, got, total_bytes, out, joined, stats, live, idle_ms, deadline,
                              last_move, read_now, rounds, read_id, arb=None, rv=None):
        """The rounds of ``_await_fill_room`` (split out so the room-wait lifesign closes in a ``finally``).
        ``arb`` = ``[wait slot, rid, yielded, registered t_ms, terminated, held]`` of ROOM-ARBITER (F3,
        pdflip/room_wait_arbiter.py); ``rv`` = ``[since t_ms, evidence]`` of ROOM-VERDICTS (F2, pdflip/room_verdicts.py).
        Per round (review 1016 A1-A4): a terminated operation ends the wait (A4); then the claim round -- joins on
        stems another writer fills included; a round WITHOUT progress may end the wait in two ways only:
        (A3) PROVEN hold-and-wait -- this fill holds landed references, its claim round gained nothing, and PP0,
        having seen its registration, announced an older request whose fill still waits: it yields and records its
        give-back (A2: room on its way until the reap); (A1) futility -- every P rank answered after the last
        progress and BEFORE this claim round with nothing released, nothing in flight, no room seen. Progress moves
        ``since``. The idle bound stays as the lifesign limit."""
        _op = _arbiter.current_op()
        _deferred_any = False
        while pend and time.perf_counter() < deadline:
            if live and time.perf_counter() - last_move >= idle_ms / 1000.0:
                break
            if _op is not None and _arbiter.op_terminated(_op):
                if arb is not None:
                    arb[4] = True
                break
            _defer = False
            if arb is not None:
                _held0 = sum(1 for x in out if x is not None) + len(got)
                arb[0] = _arbiter.register(arena, arb[1], _held0)
                # an older request, announced by PP0 after this fill registered, still waits: a fill that holds
                # nothing does not compete for its room this round (PRIO = ALTER); it keeps its place and waits
                _defer = _held0 == 0 and not _arbiter.may_wait(arena, arb[1], since_ms=arb[3])
            time.sleep(0.025)
            rounds += 1
            if rounds % 40 == 0:
                # paced inside; a lost post is re-asked; the same read id (review A3)
                _read_room.post(arena, len(pend), site="room_wait", read_id=read_id)
            if _defer:
                # pgap re-review A-DEFER: the older owner still waits (registered) -- a deferred round is a lifesign of
                # this wait (bounded by its deadline), never idleness that ends it short of stems the owner fills
                last_move = time.perf_counter()
                _deferred_any = True
                continue
            try:
                self._arena_evict_to_disk(arena, max(256, len(pend)), need=len(pend))
            except Exception:  # noqa: BLE001
                pass
            _t_claim = _arbiter.now_ms()
            nxt = []
            for (i, st), (slot, status, gen) in zip(
                    pend, _fill_claim(arena, [st for _, st in pend], int(total_bytes))):
                if status == 0:
                    got.append((i, slot, gen, st))
                elif status == 2:
                    out[i] = slot
                elif status == 1:
                    # TF2 (NF h13 84e787ec96, P, pdflip-10-82): the
                    # slot this wait's eviction freed went to a PEER rank
                    # filling the SAME stem (PP2 pid854 claimed the 32-slot
                    # mamba arena's slot, PP0/PP1 got status 1). Dropped
                    # here, PP0's anchor read missed --
                    # MambaComponent:absent=58944, #TF told=0, full prefill
                    # of 59163 although all 921 KV pages had landed. A join
                    # is awaited like every other one (the caller's JOIN
                    # wait, which runs after this one).
                    _unclaim_fill_joins(arena, [(i, slot, gen)])
                    joined.append((i, slot, gen))
                elif status == 4:
                    nxt.append((i, st))
            _progress = len(nxt) < len(pend) or bool(got)
            if live and (len(nxt) < len(pend)):
                last_move = time.perf_counter()
            if rv is not None and _progress:
                rv[0] = _arbiter.now_ms()
            _held = sum(1 for x in out if x is not None) + len(got)
            if live and got:
                self._arena_fill_read_todo(arena, got, int(total_bytes), out, stats)
                read_now += len(got)
                got = []
            pend = nxt
            if not pend or _progress:
                continue
            if arb is not None and _held > 0 and not _arbiter.may_wait(arena, arb[1], since_ms=arb[3]):
                # review A3: hold-and-wait is PROVEN only by this fill's own futility evidence -- every P rank answered
                # after its last progress (and before this claim round) with nothing released, nothing in flight, no
                # room seen, no give-back pending: room that trickles in (a spill per serve) keeps it waiting. Without
                # ROOM-VERDICTS (switch off) a round without progress is all the evidence there is.
                if rv is None or _room_verdicts.futile(arena, rv[0], until_ms=_t_claim, rid=arb[1],
                                                       ignore_holders=True):
                    arb[2] = True
                    arb[5] = _held
                    break
            if rv is not None:
                ev = _room_verdicts.futile(arena, rv[0], until_ms=_t_claim,
                                           rid=arb[1] if arb is not None else _arbiter.current_rid())
                if ev:
                    rv[1] = ev
                    break
        if pend and _deferred_any:
            # pgap re-review A-DEFER: a fill that deferred to an older owner makes ONE last claim round before it ends
            # with stems pending -- what the owner completed meanwhile lands (complete), what it still fills is
            # joined, a free slot is claimed
            nxt = []
            for (i, st), (slot, status, gen) in zip(
                    pend, _fill_claim(arena, [st for _, st in pend], int(total_bytes))):
                if status == 0:
                    got.append((i, slot, gen, st))
                elif status == 2:
                    out[i] = slot
                elif status == 1:
                    _unclaim_fill_joins(arena, [(i, slot, gen)])
                    joined.append((i, slot, gen))
                else:
                    nxt.append((i, st))
            if live and got:
                self._arena_fill_read_todo(arena, got, int(total_bytes), out, stats)
                read_now += len(got)
                got = []
            pend = nxt
        return pend, got, read_now, rounds

    def _l3_read_with_progress(self, arena, pio, todo, paths, total_bytes: int, ptrs):
        """S23: ``l3_read_pages_parallel`` with the READER reporting progress: the claims of the batch get their
        progress clock touched (``arena.touch_progress``, generation-checked) before the read and by the reading
        worker threads after every sub-call of ``L3_TOUCH_PAGES`` pages (see there). The claim's progress clock used to
        move only at the complete at the END of the batch -- 754 pages took 1472 ms on D TP1, longer than
        the 1 s JOIN-IDLE bound, so a sibling thread or another rank joined on the claim saw 'no byte' and quarantined a
        LIVE reader (its completion refused, status 6). A reader that has just read a sub-call is the witness that it is
        alive; a reader that stops reading stops touching and is reaped as before. Full parallelism, no chunk barriers.
        Returns ``(rc per page, threads used)`` exactly like ``l3_read_pages_parallel``."""
        touch = getattr(arena, "touch_progress", None)
        slots = [t[1] for t in todo]
        gens = [t[2] for t in todo]
        # L3TOUCH-1021 (27B INT8 rc29b metal 21.10., port of 27B ec8f6fca34): every worker touched ALL claims of the batch
        # after every L3_TOUCH_PAGES pages and rebuilt two ctypes arrays of the whole batch per touch under the GIL --
        # quadratic in the page count (measured on the shm arena: 8.6 ms per touch of 32768 claims, 17.6 s for a 32768-
        # page fill). The arrays are built ONCE per read and the clock moves at most every L3_TOUCH_MIN_S (well inside the
        # 1 s JOIN-IDLE bound the touch exists for); the first and the last touch always run.
        _prep = {}
        _last = [0.0]

        def _touch(force: bool = False):
            if not callable(touch):
                return
            now = time.monotonic()
            if not force and now - _last[0] < L3_TOUCH_MIN_S:
                return
            _last[0] = now
            try:
                lib = getattr(arena, "_lib", None)
                base = getattr(arena, "_base", None)
                if lib is not None and base is not None and hasattr(lib, "arena_touch_progress"):
                    if "c" not in _prep:
                        n = len(slots)
                        _prep["c"] = (n, (ctypes.c_int64 * n)(*[int(x) for x in slots]),
                                      (ctypes.c_int64 * n)(*[int(x) for x in gens]))
                    n, c_sl, c_g = _prep["c"]
                    if n:
                        lib.arena_touch_progress(base, n, c_sl, c_g)
                else:
                    touch(slots, gens)
            except Exception:  # noqa: BLE001 - a witness never breaks a read
                pass

        from flliper.srt.mem_cache import l3_write_behind as _wb

        _wb.read_enter()   # S36: the read has priority over the L2 -> L3 write-behind
        try:
            if not callable(touch):
                return l3_read_pages_parallel(pio, paths, total_bytes, ptrs)
            _touch(force=True)
            _L3_PROGRESS.cb = _touch
            try:
                return l3_read_pages_parallel(pio, paths, total_bytes, ptrs)
            finally:
                _L3_PROGRESS.cb = None
                _touch(force=True)
        finally:
            _wb.read_exit()

    def _found_by_name(self) -> bool:
        """Every page's file is <shard>/<the page's name>.bin: none lies flat in the store from before, none has kept the name of an earlier rule. The page library finds them by itself then."""
        return not getattr(self, "_kept", None) and not self._flat_layout_present()

    def _known_paths(self, stems, pm: Optional[dict] = None) -> list:
        """WAKEEXT-1023 (write path, ``qwen-schreibpfad-stat-1023``): the file path of stems KNOWN to be on disk
        (a batched stat, ``exists`` or the read just found them) without a stat of its own. Without a legacy flat
        layout every file is sharded (new pages are always sharded; ``_flat_layout_present`` is decided once), so
        the path is ``_sharded_path``. With one, the batched stat's path map ``pm`` names it, else ``_existing_path``
        (one stat) as before. ``FLLIPER_HICACHE_L3_WRITE_NOSTAT=0`` = ``_existing_path`` per page."""
        if not write_nostat_on():
            return [self._existing_path(st) for st in stems]
        if not self._flat_layout_present():
            return [self._sharded_path(st) for st in stems]
        pm = pm or {}
        return [pm.get(st) or self._existing_path(st) for st in stems]

    def _touch_present(self, stems, pm: Optional[dict] = None) -> None:  # (the files' own times: LRUFileEvictor.keep_times)
        """WAKEEXT-1023: refresh the recency of pages a write found complete on disk. Was one ``_existing_path``
        (1-2 Python ``os.stat``) plus one ``os.utime`` per page, each a GIL hand-off in the rank process
        (``_batch_set_each``: hundreds to thousands of stems per backup batch). Now the paths come without a stat
        (:meth:`_known_paths`) and the eviction owner's mtime bump is ONE C call (``pageio.touch_paths``); the
        in-memory LRU and the journal ``T`` line are the evictor's ``touch`` as before (``mtime=False``)."""
        if not stems:
            return
        if not write_nostat_on():
            for st in stems:
                self._evictor.touch(st, self._existing_path(st))
            return
        if self._found_by_name():
            from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

            pio = _load_pageio()
            if pio is not None:
                if getattr(self._evictor, "enabled", False) and not getattr(self._evictor, "keep_times", False):
                    pio.touch_names(self.file_path, stems)
                self._evictor.touch_many([(st, None) for st in stems], mtime=False)
                return
        paths = self._known_paths(stems, pm)
        mtime = True
        if getattr(self._evictor, "enabled", False):
            try:
                from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

                _pio = _load_pageio()
                if getattr(self._evictor, "keep_times", False):
                    mtime = False
                elif _pio is not None and getattr(_pio, "has_touch_paths", False):
                    _pio.touch_paths(paths)
                    mtime = False
            except Exception:  # noqa: BLE001 -- best effort, the per-page utime below
                mtime = True
        many = getattr(self._evictor, "touch_many", None)      # L3-ONE-CALL: the journal's lines in blocks
        if callable(many):
            many(list(zip(stems, paths)), mtime=mtime)
            return
        for st, p in zip(stems, paths):
            self._evictor.touch(st, p, mtime=mtime)

    def _fill_read_paths(self, stems) -> list:
        """STOREREAD-1023: the file path of every stem a fill reads.

        Boot 15 of the 27B duo line (``..._1023_114625``, P PP0): L3 -> L2 fills of 1024 pages took
        3.2-5.1 s (200-316 pages/s, 6-10 MB/s) on XFS/NVMe. The read resolved each page's path with
        ``_existing_path`` -- one Python ``os.stat`` per page, i.e. one GIL release + re-acquire per page; beside a
        busy Python thread of the rank process (the scheduler loop, the background L3 evictor that unlinked 408k
        files) every re-acquire waits up to the switch interval (5 ms). Storeread probe on a copy of
        the store's pages (8192 cold pages, one busy Python thread): that stat pass alone 5.96-20.9 s = 381-1188
        pages/s, the C read itself 0.6-0.9 s. The fill's batched C stat (``_stat_stems``) has already found every
        stem it reads; its path is taken from there. A stem it did not record (a reaped join claimed fresh, a test
        double's stat) falls back to ``_existing_path``. ``FLLIPER_HICACHE_L3_FILL_NOSTAT=0`` = the per-page stat."""
        pm = getattr(_FILL_TL, "paths", None) or {}
        if not pm:
            return [self._existing_path(st) for st in stems]
        return [pm.get(st) or self._existing_path(st) for st in stems]

    def _arena_fill_read_todo(self, arena, todo, total_bytes: int, out, stats) -> None:
        """Read this fill's OWN claims from disk into their slots and
        complete them; ``out[index]`` gets the slot of every completed one."""
        if not todo:
            return
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio
        pio = _load_pageio()
        paths = self._fill_read_paths([st for _, _, _, st in todo])
        # L3-ONE-CALL (qwen-1225): what is done once a page AROUND the read is done once a fill. A call into C lets go of the interpreter's lock and has to get it back; beside a busy thread of the process (the
        # scheduler's) that is up to the switch interval, 5 ms. Three such calls a page -- its address, its reference, the generation the reference is booked under -- made 1 000 pages of 0.8 GB take 14 to 22 s beside
        # a thread that never waits, 1.1 to 1.7 s alone; the read itself is one call for all of them.
        _many = getattr(arena, "slot_ptrs", None)
        ptrs = _many([slot for _, slot, _, _ in todo]) if callable(_many) else [arena.slot_ptr(slot) for _, slot, _, _ in todo]
        _L3_PROGRESS.direct = None
        _t_read = time.perf_counter()
        rc, threads = self._l3_read_with_progress(arena, pio, todo, paths, int(total_bytes), ptrs)
        rc = list(rc)
        for k, r in enumerate(rc):
            if r == 5:                  # PAGE-SUM: released below like every page that could not be read
                self._l3_page_wrong(todo[k][3], paths[k], "fill")
        self._l3_page_sums_said(pio)
        stats["read_ms"] = float(stats.get("read_ms", 0.0)) + (time.perf_counter() - _t_read) * 1000.0
        _went = _L3_PROGRESS.direct     # L3-DIRECT: (reads past the page cache, of so many); None = another reader than the C threads' one
        if _went is not None:
            stats["direct"] = int(stats.get("direct", 0)) + _went[0]
            stats["reads"] = int(stats.get("reads", 0)) + _went[1]
        checked: dict = {}      # qwen-1224 (FORMHP-L3-CHECK): a state's CRC and its numbers in one pass, by several threads; what is made of them below is as it was
        if int(total_bytes) in _STATE_LAYOUTS:
            checked = {k: state_checked(arena.slot_view(int(todo[k][1]), int(total_bytes)), todo[k][3], int(total_bytes)) for k, r in enumerate(rc) if r == 0}
        if int(total_bytes) >= L3_CSUM_MIN_BYTES and l3_csum_on():
            for k, r in enumerate(rc):
                if r == 0 and not self._l3_csum_verify(arena, todo[k][1], todo[k][3], paths[k],
                                                       int(total_bytes), crc=checked.get(k, {}).get("crc32")):
                    rc[k] = -1   # L3-CSUM: a named miss -- released below like a failed read
        # formhp-l3finite-1102: a state blob read back that is not finite (persisted before the write check, or changed on disk) is
        # moved aside and missed -- released below like a failed read, never completed into L2
        if int(total_bytes) in _STATE_LAYOUTS:
            for k, r in enumerate(rc):
                if r == 0 and int(total_bytes) in _STATE_LAYOUTS and is_state_stem(todo[k][3]):
                    # K2B-1102: the file this fill read (inode, mtime) -- the device load check moves aside only this file
                    try:
                        _fs = os.stat(paths[k])
                        _rec = self.__dict__.setdefault("_l3_fill_stat", {})
                        _rec[todo[k][3]] = (int(_fs.st_ino), int(_fs.st_mtime_ns))
                        while len(_rec) > 4096:
                            _rec.pop(next(iter(_rec)))
                    except OSError:
                        pass
                if r == 0 and not self._l3_state_load_ok(arena, todo[k][1], todo[k][3], paths[k], int(total_bytes), rep=checked.get(k) or None):
                    rc[k] = -1
        ok = [k for k, r in enumerate(rc) if r == 0]
        bad = [(todo[k][1], todo[k][2]) for k, r in enumerate(rc) if r != 0]
        late = []
        filled = 0
        if ok:
            # S24 REF-BEFORE-COMPLETE (review 1018, probe P2): the reference is taken while the claim is still CLAIMED
            # (arena_ref_slots takes CLAIMED, arena.c:860), only then the slot is completed. It is never COMPLETE and
            # unreferenced, so no clock of any thread or rank process (TP0/TP1/TP2 share the arena) can take it between
            # the complete and the reference -- independent of every protection list, rank-agreed by construction (the
            # refcount sits in the shared header). The reference is taken AFTER the read, not at the claim: a
            # reference on a CLAIMED slot blocks the JOIN-IDLE reap (microseconds here, not the read).
            _pre = {}
            if isinstance(out, _RefOnLand):
                _took = _refs_one_call(arena, [int(todo[k][1]) for k in ok])
                if _took is not None:
                    _pre = {k: int(todo[k][1]) for k, t in zip(ok, _took) if t}
                else:
                    for k in ok:
                        try:
                            if int(arena.ref_slots([int(todo[k][1])], +1)) == 1:
                                _pre[k] = int(todo[k][1])
                        except Exception:  # noqa: BLE001 - the ref-on-land below
                            pass
            cs = arena.complete_slots([todo[k][1] for k in ok], [todo[k][2] for k in ok],
                                      [(0, int(total_bytes))])
            for k, c in zip(ok, cs):
                if c in (1, 2) and k in _pre:
                    out.adopt(todo[k][0], todo[k][1])
                    filled += 1
                    continue
                if k in _pre:
                    try:
                        arena.ref_slots([_pre[k]], -1)   # not ours to keep (reaped / recycled / refused)
                    except Exception:  # noqa: BLE001
                        pass
                if c in (1, 2):
                    out[todo[k][0]] = todo[k][1]
                    filled += 1
                elif c in (3, 6):
                    late.append((todo[k][1], int(c)))   # reaped / recycled under us: not ours
                    stats.setdefault("why", {})[todo[k][0]] = "late_complete"   # READ-DEPTH
                else:
                    bad.append((todo[k][1], todo[k][2]))
                    stats.setdefault("why", {})[todo[k][0]] = "read_failed"   # READ-DEPTH
        for k, r in enumerate(rc):
            if r != 0:
                stats.setdefault("why", {})[todo[k][0]] = "read_failed"   # READ-DEPTH
        if late:
            _note_late_complete([s for s, _ in late], [c for _, c in late])
        if bad:
            _fg = getattr(arena, "free_if_gen", None)
            if callable(_fg):
                _fg([s for s, _ in bad], [g for _, g in bad], reason="l3fill_complete_refused")
            else:
                _free_named(arena, [s for s, _ in bad], "l3fill_complete_refused")
        stats["filled"] += filled
        stats["todo"] += len(todo)
        stats["threads"] = max(int(stats["threads"]), int(threads or 0))

    def _arena_evict_to_disk(self, arena, want: int, need: Optional[int] = None) -> int:
        """Move up to `want` complete, unreferenced, unpinned pages from the
        arena to the disk store (the cold tier), then free their slots.

        (y3u 0930_002717, D TP0, pdflip-12-24, 3841 pages):
        the KV arena (6485 slots) held 3841 hand-off pages of 12-24 plus 2644
        park pages of pdflip-0-5 / pdflip-12-23 -- every slot kept by rule, none
        by reference. The wake's L3 fills for the two parks found it full and
        called this clock with the pins as its only keep list: six rounds of
        256 (want=max(256, 47|178) on each of the three ranks) took 1536
        slots in slot order, 12-24's page 0 among them; its read came back
        ``completed=0 of 3841 hit=3841``, HOLD-REFETCH, first token 3.88 s
        after the wake. Now the kept pages (``handoff_pending.keep_for`` of
        the pool that owns this arena) stay on the keep list: (i) up to
        ``want`` unkept pages; (ii) only when those fall short of ``need``
        (default ``want``), kept pages in hold order -- the rid read last
        first, each chain from its tail (``evict_ordered``).

        EVICT-KEEP (Port von 27B 3f7378473f; z30y12, P PP0
        ``ARENA-EVICT n=11 want=256``; NF y5l P PP0 ``ARENA-EVICT n=1..3
        want=256``): die Aufrufer setzen ``want`` auf mindestens 256, die
        MAMBA-Arena has 112 slots. With ``need`` = ``want`` stage (i) cleared
        each unheld page and stage (ii) after that the held anchors
        (``ARENA-REF-CENSUS slots=112 complete=0``; die D-Park-Resumes wachten
        without anchor on, W31, 381k tokens back to P). Therefore: ``want``
        at most one eighth of the arena (FULL/Draft unchanged, MAMBA 14);
        an explicit ``need`` (the real demand for a fill) lifts
        ``want`` again on it, otherwise ``need`` is the capped ``want``."""
        slots = int(getattr(arena, "slots", 0) or 0)
        if slots > 0:
            want = min(int(want), max(1, slots // 8))
        if need is None:
            need = int(want)
        else:
            want = max(int(want), int(need))
        if getattr(_FILL_CTX, "spare_kept", False):
            # S53r (review 19.10.): a SPECULATIVE fill (pdflip/l2_read_ahead.py, a request not yet on P) never
            # spends the kept hand-off / park pages (stage ii) -- only unkept pages make its room; what does
            # not fit ends the read-ahead. Set by no other caller: every real fill keeps its order.
            need = 0
        _en = getattr(type(self), "_evict_log_n", 0) + 1
        type(self)._evict_log_n = _en
        if _en <= 16 or _en % 64 == 0:
            # F3 (l3-qsa-paar-1106): slot_bytes names WHICH arena this clock ran
            # in. The KV arena and the QSA index arena carry the SAME slot count
            # here (15887 each), so without the width the line cannot tell the
            # two apart, and the exit that took a QSA index before its L3 copy
            # stayed invisible.
            logger.info("ARENA-EVICT n=%d want=%d need=%d slots=%d slot_bytes=%d arena=%s (arena clock: COMPLETE unreferenced slots go to disk and FREE -- xsn328)", _en, int(want), int(need), slots, int(getattr(arena, "slot_bytes", 0) or 0), str(getattr(arena, "path", "?")).rsplit("/", 1)[-1])
        pins = getattr(self, "pins", None)
        keep = []
        if pins is not None:
            try:
                keep = list(getattr(pins, "pinned_stems", lambda: [])())
            except Exception:  # noqa: BLE001
                keep = []
        keep += fill_protected_stems()   # SELF-EVICT: the read being filled
        # S109d:
        # the clock frees only pages that ALREADY have their L3 copy (the write-behind's published
        # record or the index) -- every other COMPLETE page is on the keep list and queued for the write-behind;
        # no stat, no write here. A candidate that turns out uncopied (a slot re-completed between the census and
        # the clock) is the old stage-iii loss, by name (dropped_without_l3).
        from flliper.srt.mem_cache import l3_secured as _l3s

        _unsec_lo = _l3s.unsecured_keys_lo(arena, self)
        if _unsec_lo.shape[0]:
            cands = self._arena_evict_candidates(arena, int(want), int(need), keep, extra_lo=_unsec_lo)
        else:
            cands = self._arena_evict_candidates(arena, int(want), int(need), keep)
        if not cands:
            if _unsec_lo.shape[0]:
                _n = getattr(type(self), "_s109d_clock_pending_n", 0) + 1
                type(self)._s109d_clock_pending_n = _n
                if _n <= 16 or _n % 256 == 0:
                    logger.info("S109d ARENA-EVICT PENDING n=%d unsecured=%d want=%d: no COMPLETE page with an L3 copy "
                                "to free -- queued for the write-behind, asked again at the next call", _n,
                                int(_unsec_lo.shape[0]), int(want))
            return 0
        _sec = _l3s.verify_candidates(arena, cands, self, writer="evict_clock")
        moved = int(_sec.get("written", 0))   # pages WRITTEN to disk by this call (as before; S109d: 0, the clock writes nothing)
        _mask = _sec.get("mask")
        if _mask is not None and not all(_mask):
            # S109-A3 (review 20.10.): a candidate without a copy (re-completed between the census and the clock) is NOT
            # freed: the hand-over writer copies it to L3 on its own thread and frees it then
            _hand = [c for c, k in zip(cands, _mask) if not k]
            cands = [c for c, k in zip(cands, _mask) if k]
            _l3s.hand_over(arena, _hand, self, "evict_clock")
            if not cands:
                return moved
        # ARENA-FREE-GEN (READ-DEPTH 1014): only this evictor's candidates, generation-bound
        from flliper.srt.mem_cache.storage.file.hicache_arena import free_evicted_named

        free_evicted_named(arena, [c[0] for c in cands], "evict_to_disk")
        arena.reap_stale()
        stems = getattr(arena, "_stems", {})
        for c in cands:
            stems.pop((c[1], c[2]), None)
        return moved

    @staticmethod
    def _arena_evict_candidates(arena, want: int, need: int, pin_stems, extra_lo=None) -> list:
        """the clock's candidates for ``_arena_evict_to_disk`` -- the
        pins always kept; the hand-off / park order of the pool that owns
        ``arena`` kept in stage (i) and spent in hold order in stage (ii).
        No pool with an order (P without a bound pool, a hermetic arena):
        the pins-only clock, byte for byte."""
        from flliper.srt.pdflip import handoff_pending as _hp

        try:
            pool = _hp.pool_for_arena(arena)
            order = _hp.keep_for(pool) if pool is not None else None
        except Exception:  # noqa: BLE001 - the order is an improvement, never a wall
            logger.warning("#248e ORDER unavailable for the clock evict", exc_info=True)
            order = None
        import numpy as _np_s109d

        _ex = None if extra_lo is None or not len(extra_lo) else _np_s109d.asarray(extra_lo, dtype=_np_s109d.uint64)
        if order is None or not len(order):
            if _ex is None:
                return list(arena.evict_candidates(want, keep_stems=pin_stems))
            return list(arena.evict_candidates(want, keep_stems=list(pin_stems or ()), keep_lo=_ex))
        _keep = order.keys if _ex is None else _np_s109d.union1d(_np_s109d.asarray(order.keys, dtype=_np_s109d.uint64), _ex)
        cands = list(arena.evict_candidates(want, keep_stems=pin_stems, keep_lo=_keep))
        if len(cands) < need:
            from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

            protect = stem_keys_lo(pin_stems) if pin_stems else None
            if _ex is not None:
                protect = _ex if protect is None else _np_s109d.union1d(_np_s109d.asarray(protect, dtype=_np_s109d.uint64), _ex)
            cands += _hp.evict_ordered(arena, order, need - len(cands), protect_lo=protect, site="l3fill")
        return cands

    def _l3_refresh_kept(self, stems, mtime: bool = True) -> int:
        """ZERO-ANCHOR 1015 (pdflip-40-179, boot 133855): D parked the sequence at
        14:09-14:10 (``#248 PARK-DEMOTE pool=kv pages=1832 written=8
        l3_pages=1832`` -- 1824 pages relied on copies already on disk, none
        refreshed), the arena then freed the kept slots against those copies
        (#248 stage ii), and the L3 LRU (``EVICTION-BG ... toward cap 150 GB``
        at 14:12 and 14:20) took the oldest files: at the resume P's claim
        found the KV only up to the shared fork (``#1028B kv=865``), the
        private tail gone from BOTH tiers. A copy that becomes the only copy of
        a kept page is the youngest the store has: touch it and its QSA twin.
        Returns how many stems were refreshed. Switch
        ``FLLIPER_PDFLIP_L3_REFRESH_KEPT`` (default ON)."""
        if os.environ.get("FLLIPER_PDFLIP_L3_REFRESH_KEPT", "1").strip().lower() in ("0", "false", "no", "off", ""):
            return 0
        ev = getattr(self, "_evictor", None)
        # review anchor0 B1: only the eviction OWNER keeps an LRU -- on every
        # other rank (PP1/PP2, TP1/TP2, the sibling group) touch is a no-op, so
        # nothing is computed there at all
        if ev is None or not stems or not getattr(ev, "enabled", False):
            return 0
        lru = getattr(ev, "_lru", None)
        group = list(dict.fromkeys(stems))
        if getattr(self, "canonical_qsa_page", None) is not None:
            try:
                group = [st for stem in group for st in [stem, *self._l3_sidecar_stems([stem])]]
            except Exception:  # noqa: BLE001 - no sidecar map, the pages alone
                pass
        if not mtime and lru is not None:
            # the in-memory form (claim room, scheduler thread) promotes
            # tracked entries only -- adopting an untracked file is an
            # os.stat, and this form does no disk I/O
            group = [st for st in group if st in lru]
        try:
            if mtime:
                self._touch_present(group)
            else:
                ev.touch_many([(st, None) for st in group], mtime=False)
        except Exception:  # noqa: BLE001 - recency is best effort
            return 0
        return len(group)

    def arena_secure_to_disk(self, arena, cands, writer: str = "claim_room") -> dict:
        """(d): give every EVICTING candidate ``(slot, key_lo, key_hi,
        total)`` an L3 copy before its slot is freed -- the disk half of
        ``_arena_evict_to_disk``, shared with the claim-time room of
        ``ArenaMHAHostPool._evict_for_claim``. A page already on disk is not
        written again. Returns ``{on_disk, written, lost}``: ``lost`` pages
        leave L2 with no copy in L3 (no stem recorded, the evictor refused the
        room, or the write failed) -- each is counted, never silent.

        Vision boot 0928 (pdflip-4-27, P PP0): the claim path freed
        COMPLETE pages with no disk copy (stage i, 49 unlogged drops on
        PP0 between); the probe had counted them, the
        read found neither slot nor file and ended at page 219 of 813."""
        out = {"on_disk": 0, "written": 0, "lost": 0, "unpaired": 0, "torn": 0}
        if not cands:
            return out
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio
        from flliper.srt.mem_cache.canonical_page_store import canonical_fsync_default

        pio = _load_pageio()
        stems = getattr(arena, "_stems", {})
        todo = []
        cand_stems = {}
        # L3-COMPLETE review A2 (16.10.): the CLAIMED lock sits in the sink, for every writer
        # (park_first_spill, flush_spill, last resort, K15 save): a slot in state 1 holds the bytes of
        # the owners that merged so far -- half a page. It is neither written nor counted as on disk
        # (an old file of its stem is no copy of it): ``incomplete``, added to ``lost`` (every caller
        # keeps its node). State 3 (EVICTING, the clock's candidates) stays allowed. An unreadable
        # header is fail-closed; an arena without the read (fixtures) keeps the old path.
        out["incomplete"] = 0
        states_fn = getattr(arena, "slot_states", None)
        if callable(states_fn):
            _slots = [int(c[0]) for c in cands]
            try:
                _st = [int(x) for x in states_fn(_slots)]
            except Exception:  # noqa: BLE001 - unreadable = not provably finished
                _st = [1] * len(_slots)
            _claimed = {sl for sl, st in zip(_slots, _st) if st == 1}
            if _claimed:
                out["incomplete"] = sum(1 for c in cands if int(c[0]) in _claimed)
                out["lost"] += out["incomplete"]
                cands = [c for c in cands if int(c[0]) not in _claimed]
                self._arena_claimed_n = getattr(self, "_arena_claimed_n", 0) + 1
                if self._arena_claimed_n <= 16 or self._arena_claimed_n % 256 == 0:
                    logger.warning("L3-COMPLETE-SINK n=%d writer=%s incomplete=%d: a CLAIMED slot (an "
                                   "owner's share missing) is neither written to L3 nor counted on disk",
                                   self._arena_claimed_n, writer, out["incomplete"])
        for slot, lo, hi, total in cands:
            stem = stems.get((lo, hi)) or arena.slot_stem(slot) or None
            cand_stems[slot] = stem
        on_disk = self._stat_stems([st for st in cand_stems.values() if st])
        look = self._l3_look(pio, cand_stems.values(), next((int(c[3]) for c in cands if c[3]), 0))
        bare = {s for s, x in (look or {}).items() if x in (1, 4)}      # FORMHP-L2-ROOM: written again
        if look is not None:
            on_disk = {s for s in on_disk if look.get(s) in (0, 3)}
        # QS: the pair rule before any KV byte moves (a KV page already on disk
        # keeps its copy; a new one is written only with its QSA index)
        allowed, pair = self._l3_pair_gate(
            arena, [st for st in cand_stems.values() if st and st not in on_disk], writer)
        _relied: list = []
        for slot, lo, hi, total in cands:
            stem = cand_stems.get(slot)
            if stem is None:
                # no stem recorded (a slot claimed before this build): the
                # page cannot be written by name -- LOGGED, it is lost to the
                # disk tier (boot xsn153: silent drops made followers see
                # "store_absent" behind PP0's verdict).
                self._arena_dropped_n = getattr(self, "_arena_dropped_n", 0) + 1
                if self._arena_dropped_n <= 8 or self._arena_dropped_n % 256 == 0:
                    logger.warning("[arena] evicting a page WITHOUT a stem (n=%d): not written to disk",
                                   self._arena_dropped_n)
                out["lost"] += 1
                continue
            if stem in on_disk:
                out["on_disk"] += 1
                _relied.append(stem)
                continue
            if stem not in allowed:
                # QS: its QSA index is in neither tier -- the KV page alone in
                # L3 would cap every claim there; both stay absent (counted
                # apart from `lost`: the W3 spill releases on lost == 0)
                out["unpaired"] += 1
                continue
            path = self._new_path(stem)
            if stem in bare and not self._l3_make_way([stem]):
                out["lost"] += 1
                continue
            if not self._evictor.reserve(
                stem, int(total), key=stem,
                owner_writes_whole_file=owner_write_covers_whole_file(
                    is_mla_model=self._key_geom["is_mla_model"],
                    canonical_extent_write=True,
                ),
            ):
                out["lost"] += 1
                continue
            self._ensure_shard_dir(path)
            todo.append((stem, slot, total, path, lo, hi))
        # ZERO-ANCHOR 1015: a page leaving L2 because L3 holds it makes that copy
        # the only one -- MRU in the OWNER's LRU (victim promotion for every L2
        # clearing with an L3 copy, not only kept spans). Owner rank only; the
        # in-memory form promotes tracked entries only and touches no file
        # (path computed, no stat, no utime) -- review anchor0 B1
        out["refreshed"] = self._l3_refresh_kept(_relied, mtime=False)
        # formhp-l3finite-1102: a state blob that is not finite leaves L2 WITHOUT an L3 copy (counted lost + nonfinite, named) -- never a
        # file with a valid CRC over poisoned bytes (02.11.: 83 such objects restored NaN in every later boot)
        out["nonfinite"] = 0
        _nf_bad, _nf_extras = self._l3_state_gate(arena, [(t[1], t[2], t[0]) for t in todo], writer)
        if _nf_bad:
            for _k in sorted(_nf_bad):
                self._evictor.abort(todo[_k][0])
            out["nonfinite"] = len(_nf_bad)
            out["lost"] += len(_nf_bad)
            _nf_extras = [e for _k, e in enumerate(_nf_extras) if _k not in _nf_bad]
            todo = [t for _k, t in enumerate(todo) if _k not in _nf_bad]
        if todo and pio is not None:
            crcs = [None] * len(todo)
            if l3_csum_on() and callable(getattr(arena, "slot_view", None)):
                for k_t, t in enumerate(todo):
                    if int(t[2]) >= L3_CSUM_MIN_BYTES:
                        crcs[k_t] = _crc32_of(arena.slot_view(int(t[1]), int(t[2])))
                # nemochonk-1224 (FORMHP-STATE-TWICE): another text's state leaves L2 without a copy, like a non-finite one
                _tw = self._l3_state_twice([(crcs[_k], int(t[2]), t[0], int(t[1])) for _k, t in enumerate(todo)], writer)
                if _tw:
                    for _k in sorted(_tw):
                        self._evictor.abort(todo[_k][0])
                    out["lost"] += len(_tw)
                    crcs, _nf_extras, todo = ([x for _k, x in enumerate(xs) if _k not in _tw] for xs in (crcs, _nf_extras, todo))
        if todo and pio is not None:
            statuses = pio.write_pages(
                [t[3] for t in todo], [int(t[2]) for t in todo],
                [((0, int(t[2])),) for t in todo],
                [int(arena._lib.arena_slot_ptr(arena._base, int(t[1]))) for t in todo],
                canonical_fsync_default(),
            )
            # ARENA-COPY-GEN: an EVICTING candidate (key known) must still be
            # EVICTING under its key after the copy -- otherwise something
            # freed and re-claimed it during the write and the file may hold
            # another page. A pinned COMPLETE candidate ii passes no
            # key, the W3 spill key 0/0) is held by its reference and is not
            # judged here.
            still = [True] * len(todo)
            judged = [k for k, t in enumerate(todo) if t[4] and t[5]]
            checker = getattr(arena, "slots_still", None)
            if judged and callable(checker):
                import numpy as np
                ok = checker(np.asarray([todo[k][1] for k in judged], dtype=np.int64),
                             np.asarray([int(todo[k][4]) for k in judged], dtype=np.uint64),
                             np.asarray([int(todo[k][5]) for k in judged], dtype=np.uint64),
                             _ARENA_STATE_EVICTING)
                for k, good in zip(judged, ok):
                    still[k] = bool(good)
            for k_t, ((stem, slot, total, path, _lo, _hi), st) in enumerate(zip(todo, statuses)):
                if not still[k_t]:
                    self._l3_unpublish_torn(stem, path, st, "evict")
                    out["torn"] += 1
                    continue
                if st == 0 and crcs[k_t] is not None:
                    l3_csum_write(path, crcs[k_t], int(total), extra=_nf_extras[k_t])
                if st in (0, 1, 2):
                    _enter(self._evictor, stem, st)
                    out["written"] += 1
                else:
                    self._evictor.abort(stem)
                    out["lost"] += 1
        elif todo:
            for stem, slot, total, path, _lo, _hi in todo:
                self._evictor.abort(stem)
            out["lost"] += len(todo)
        # L3-REUSE 0928 / QS: the KV page's QSA index went first (the gate)
        out["sidecar_written"] = pair["qsa_written"]
        out["sidecar_on_disk"] = pair["qsa_on_disk"]
        out["sidecar_absent"] = pair["qsa_busy"] + pair["qsa_missing"]
        return out

    def _l3_sidecar_stems(self, kv_stems) -> list:
        """The QSA index stems (``{hash}.qsa_indexer`` + suffix) of KV page
        stems (``{hash}`` + suffix). Empty without a canonical QSA window --
        a model without the sidecar, or a Form-A worker."""
        if getattr(self, "canonical_qsa_page", None) is None or not kv_stems:
            return []
        kv_sfx = self._suffix_for_key("k")[0]
        q_sfx = self._suffix_for_key(f"k.{PoolName.QSA_INDEXER}")[0]
        out = []
        for stem in kv_stems:
            if not stem or (kv_sfx and not stem.endswith(kv_sfx)):
                continue
            h = stem[: len(stem) - len(kv_sfx)] if kv_sfx else stem
            if not h or "." in h:
                continue
            out.append(f"{h}.{PoolName.QSA_INDEXER}{q_sfx}")
        return out

    @staticmethod
    def _l3_pair_twin_heal_on() -> bool:
        """F1 (l3-qsa-paar-1106) -- ``FLLIPER_L3_PAIR_TWIN_HEAL``, default ON.
        ``"0"`` = the pair gate trusts the shared L3 index alone (the 06.11.
        form): a QSA sidecar whose file IS on disk but whose stem the index does
        not name yet reads as absent, and every KV page of that pair is then
        held back for the rest of the boot."""
        return os.environ.get("FLLIPER_L3_PAIR_TWIN_HEAL", "1").strip().lower() \
            not in ("0", "false", "no", "off", "")

    def _l3_pair_twin_heal(self, stems: List[str]) -> set:
        """F1: give the shared L3 index one chance to catch up before a twin is
        called absent, exactly as :meth:`_l3wb_publish_heal` does for the
        write-behind's own publish (add, THEN stat -- linearizable against the
        LRU's ``os.remove`` -> ``idx.remove`` -> ``on_evict``).

        ``_stat_stems`` answers from the index first and says ``use_index``'s
        docstring: a stem it does not know is not on disk. That is right for a
        reader and wrong for this gate: the QSA sidecar of a fresh page is
        written by the backup thread (``batch_set_v2`` -> ``_batch_set_each``),
        and its ``#1459`` index add follows the chunk's write -- so inside that
        window the file exists while the index is silent, and the pair rule
        would hold the KV page although BOTH tiers could answer. A stem whose
        file really is gone is struck again by ``_stat_stems`` itself (it stats
        what the index named and removes what the disk does not hold), so the
        heal cannot leave a phantom behind. Returns the healed stems.
        """
        if not stems or not self._l3_pair_twin_heal_on():
            return set()
        try:
            idx = self._l3_index()
            if idx is not None:
                try:
                    idx.add(stems)
                except Exception:  # noqa: BLE001 -- without the index, stat alone
                    return {s for s in self._stat_stems(stems, use_index=False)}
                return {s for s in self._stat_stems(stems) if s}
            return {s for s in self._stat_stems(stems, use_index=False)}
        except Exception as exc:  # noqa: BLE001 -- an instrument-grade rescue, never a gate
            logger.warning("L3-SIDECAR-COUPLE twin heal skipped: %r", exc)
            return set()

    def _l3_pair_note(self, cnt: dict, writer: str) -> None:
        """F3/§3b live lines for the pair gate. ``L3PAIR ON`` once per state
        change with the window's inputs; ``FEATURE-EFFECT name=l3pair-twin``:
        metric = the SHARE of asked KV pages the gate held back in the window
        (``held / asked``, lower is better, Soll <= 0.05 -- the same 5 % the boot
        yardstick asks for: the share of recomputed prompt tokens in the first
        180 s after READY, FORMHP-REPREFILL ``computed=`` over the prompt sum).
        Counters: ``asked``, ``healed`` (twins the index did not name but the
        disk holds), ``held``, ``held_distinct`` (distinct held stems, not the
        per-pass sum), ``twin_absent``, ``reprefill_computed`` (the yardstick's
        numerator, from the REPREFILL census when it is up)."""
        try:
            from flliper.srt import feature_effect as _fe

            if "l3pair-twin" not in _fe._FEATURES:
                def _pair_verdict(f, win_s):
                    c = f.counters
                    n = int(f.seen.get("metric", 0))
                    held = sum(f.samples.get("metric", []) or [0.0])
                    # review B2 (07.11.): ``held_distinct`` is
                    # booked through _fe.count into f.counters below; samples only ever
                    # holds the observed share under "metric" -- reading it from samples
                    # pinned the counter at 0 forever.
                    extra = "asked=%d healed=%d held=%d held_distinct=%d twin_absent=%d" % (
                        int(c.get("asked", 0)), int(c.get("healed", 0)),
                        int(c.get("held", 0)), int(c.get("held_distinct", 0)),
                        int(c.get("twin_absent", 0)))
                    try:
                        from flliper.srt import formhp_reprefill as _rp

                        extra += " reprefill_computed=%d reqs=%d" % (
                            int(_rp._AGG.get("computed", 0)), int(_rp._AGG.get("reqs", 0)))
                    except Exception:  # noqa: BLE001 -- the yardstick's home may not be up yet
                        pass
                    if not n:
                        return "OK", "no gate pass in the window", extra
                    share = held / n
                    if share > 0.05:
                        return "IMPL_GAP", "%.3f of the asked KV pages held back (Soll 0.05)" % share, extra
                    return "OK", "%.3f of the asked KV pages held back" % share, extra

                _fe.register("l3pair-twin", "held_share", 0.05, None,
                             cost="one_batched_stat_per_gate_pass_that_the_index_could_not_answer",
                             lower_is_better=True, physics_src="measured(06.11._230ej_qsa_held_back_after_restart)",
                             verdict_fn=_pair_verdict)
            asked = int(cnt.get("kv", 0))
            held = int(cnt.get("kv_unpaired", 0))
            _fe.count("l3pair-twin", "asked", asked)
            _fe.count("l3pair-twin", "healed", int(cnt.get("twin_healed", 0)))
            _fe.count("l3pair-twin", "held", held)
            _fe.count("l3pair-twin", "twin_absent", int(cnt.get("qsa_missing", 0)))
            _distinct = getattr(self, "_l3_pair_distinct", None)
            if _distinct is not None:
                # ``count`` accumulates, so book only what this pass added: the counter
                # then equals the current cardinality of the distinct set, which is what
                # the verdict prints (review B2, 07.11.).
                _prev = int(getattr(self, "_l3_pair_distinct_booked", 0))
                _now = len(_distinct)
                if _now != _prev:
                    self._l3_pair_distinct_booked = _now
                    _fe.count("l3pair-twin", "held_distinct", _now - _prev)
            # EVICT-SPILL 1110 F0: the cause's effect line (the evictor books kept / kept_bytes): growth of the distinct held set per gate pass
            from flliper.srt.mem_cache.storage.file.lru_file_evictor import l2keep_fe_register as _l2k_reg

            _l2k_reg(_fe)
            _fe.observe("l3pair-l2keep", float(max(0, len(_distinct) - self.__dict__.get("_l2keep_distinct_seen", 0)))
                        if _distinct is not None else 0.0)
            if _distinct is not None:
                self._l2keep_distinct_seen = len(_distinct)
            _fe.observe("l3pair-twin", (held / asked) if asked else 0.0)
            state = ("on" if self._l3_pair_twin_heal_on() else "off", bool(held))
            said = getattr(type(self), "_L3PAIR_SAID", None)
            if said is None:
                said = type(self)._L3PAIR_SAID = {}
            if said.get("state") != state:
                type(self)._L3PAIR_SAID["state"] = state
                logger.info("L3PAIR %s fn=_l3_pair_gate twin-heal inputs: writer=%s asked=%d healed=%d held=%d "
                            "held_distinct=%d qsa_missing=%d (a twin the shared index does not name is stat'ed on "
                            "the disk before the KV page is held back; the pair rule itself is unchanged -- no KV "
                            "without its index)",
                            "ON" if state[0] == "on" else "BLOCKED reason=switch_off", writer, asked,
                            int(cnt.get("twin_healed", 0)), held,
                            len(getattr(self, "_l3_pair_distinct", ()) or ()), int(cnt.get("qsa_missing", 0)))
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _l3_pair_gate(self, arena, kv_stems, writer: str,
                      copy_sidecars: bool = True) -> Tuple[set, dict]:
        """QS (NF y4b 0114232648, P PP0, pdflip-52-142): ``#1028B FETCH
        CAP kv=1500 claimed=0 caps={qsa_indexer: 359}`` -- the store held 1500
        KV pages of the shared prefix but its QSA index only for 359, so the
        claim (the MINIMUM over the pools, QSA_INDEXER is ALL_PAGES) found no
        anchor below 359 and P prefilled 97088 tokens. The coupling
        (L3-REUSE 0928, rc12z13 ``kv=399 claimed=47``) ran AFTER the KV write and only counted
        a sibling it could not find: D logged ``qsa_absent`` 685 times
        (590 after a #248 PARK-DEMOTE, 95 after a claim room), P 57, and the
        L3 write-behind wrote KV pages with no look at their index at all.

        THE PAIR RULE, before any KV byte moves: a KV page of the canonical
        width goes to L3 only together with its QSA index -- already on disk,
        or copied from the QSA arena in this call. A page whose index is in
        neither tier (``missing``) or cannot be pinned now (``busy``) is NOT
        written: both are absent from L3, never KV alone. Returns ``(allowed
        KV stems, counts)``; every stem is allowed off the canonical KV width
        or without a QSA window (other models, Form-A workers). One
        ``L3-SIDECAR-COUPLE writer=...`` line names the writer whenever a KV
        page was held back (first 16 and every 256th otherwise).

        ``copy_sidecars`` False (the write-behind, whose QSA arena pass runs
        first under its own budget): the index is not copied here; a KV page
        whose index still waits in the QSA arena is ``qsa_pending`` (asked
        again next pass, not unpaired)."""
        stems = [s for s in dict.fromkeys(kv_stems or ()) if s]
        cnt = {"kv": len(stems), "qsa_on_disk": 0, "qsa_written": 0, "qsa_busy": 0,
               "qsa_missing": 0, "qsa_pending": 0, "kv_unpaired": 0, "kv_waiting": 0,
               "twin_healed": 0}
        try:  # formhp-e1fix-1103 v5b F-b2: after a nan / corruption incident no KV page goes to the persistent store this boot
            from flliper.srt.layers.moe import formhp_nan_response as _nr

            if stems and _nr.kv_l3_blocked():
                _nr.note_l3_blocked(len(stems))
                cnt["nan_blocked"] = len(stems)
                return set(), cnt
        except ImportError:
            pass
        try:
            kv = getattr(self, "_canonical_kv_extents", None)
            qsa = getattr(self, "canonical_qsa_page", None)
            if (kv is None or qsa is None or arena is None or not stems
                    or int(getattr(arena, "slot_bytes", -1)) != int(kv.total_bytes)):
                return set(stems), cnt
            twin = {}
            missing_q = set()
            for s in stems:
                q = self._l3_sidecar_stems([s])
                if q:
                    twin[s] = q[0]
            on = set(self._stat_stems(list(twin.values())))
            # F1 (l3-qsa-paar-1106): the index answers _stat_stems first, so a sidecar
            # the backup thread wrote in this very moment reads as absent -- heal it
            # off the disk before any KV page of the pair is held back.
            lag = [q for q in dict.fromkeys(twin.values()) if q not in on]
            healed = self._l3_pair_twin_heal(lag)
            if healed:
                on |= healed
                cnt["twin_healed"] = len(healed)
            cnt["qsa_on_disk"] = sum(1 for q in twin.values() if q in on)
            todo = [q for q in dict.fromkeys(twin.values()) if q not in on]
            waiting_q = set()
            if todo:
                q_arena = self._arena_for(int(qsa.total_bytes))
                if q_arena is None:
                    cnt["qsa_missing"] = len(todo)
                elif copy_sidecars:
                    r = self._arena_copy_pages_to_disk(q_arena, todo)
                    cnt["qsa_written"] = int(r.get("written", 0))
                    cnt["qsa_busy"] = int(r.get("busy", 0))
                    cnt["qsa_missing"] = int(r.get("missing", 0))
                    on |= set(self._stat_stems(todo))
                else:
                    for q, (slot, _st) in zip(todo, q_arena.find_slots(todo)):
                        if int(slot) >= 0:
                            waiting_q.add(q)
                    cnt["qsa_pending"] = len(waiting_q)
                    cnt["qsa_missing"] = len(todo) - len(waiting_q)
                    # EVICT-SPILL 1110 F1a: the twins in neither tier (not on disk, not in the QSA arena) -- their KV pages are
                    # UNPAIRABLE (final); the write-behind records them (l3_secured.mark_unpairable)
                    missing_q = {q for q in todo if q not in waiting_q}
            allowed = {s for s in stems if s not in twin or twin[s] in on}
            cnt["kv_waiting"] = sum(1 for s in stems if s in twin and twin[s] in waiting_q)
        except Exception as exc:  # noqa: BLE001 - no verdict = the pre-QS behaviour, named
            logger.warning("L3-SIDECAR-COUPLE gate failed writer=%s: %r", writer, exc)
            return set(stems), cnt
        cnt["kv_unpaired"] = len(stems) - len(allowed) - cnt["kv_waiting"]
        if missing_q and not copy_sidecars:
            cnt["unpairable_stems"] = [s for s in stems if s not in allowed and twin.get(s, "") in missing_q]
        # F3 (l3-qsa-paar-1106): WHICH stems. ``held_total`` is a per-pass sum and
        # cannot tell a boot that holds 256 fresh pages every pass from one that
        # holds the same 256 pages over and over -- both print a growing total.
        # The distinct set answers that (bounded: a boot that holds more than
        # ``_L3_PAIR_DISTINCT_MAX`` distinct stems has a bigger question than this
        # counter), and the first held stem of the pass names a stem that can be
        # joined against the arena census and the store's shard path.
        held_stems = [s for s in stems
                      if s not in allowed and twin.get(s, "") not in waiting_q]
        if held_stems:
            cnt["held_first"] = held_stems[0]
            distinct = getattr(self, "_l3_pair_distinct", None)
            if distinct is None:
                distinct = self._l3_pair_distinct = set()
            if len(distinct) < self._L3_PAIR_DISTINCT_MAX:
                distinct.update(held_stems)
        self._l3_pair_note(cnt, writer)
        per = getattr(self, "_l3_pair_n", None)
        if per is None:
            per = self._l3_pair_n = {}
        n = per.get(writer, 0) + 1
        per[writer] = n
        held = getattr(self, "_l3_pair_held", None)
        if held is None:
            held = self._l3_pair_held = {}
        held[writer] = held.get(writer, 0) + cnt["kv_unpaired"]
        loud = False
        if cnt["kv_unpaired"]:
            ln = getattr(self, "_l3_pair_loud", None)
            if ln is None:
                ln = self._l3_pair_loud = {}
            k = ln.get(writer, 0) + 1
            ln[writer] = k
            loud = k <= 32 or k % 256 == 0
        if loud or n <= 16 or n % 256 == 0:
            logger.info(
                "L3-SIDECAR-COUPLE writer=%s n=%d kv=%d qsa_on_disk=%d qsa_written=%d "
                "qsa_busy=%d qsa_pending=%d qsa_missing=%d kv_unpaired=%d held_total=%d "
                "held_distinct=%d twin_healed=%d held_first=%s (a KV "
                "page reaches L3 only with its QSA index; unpaired = held back, both absent "
                "from L3; held_distinct counts DISTINCT stems this process ever held, "
                "held_total sums them per pass)",
                writer, n, cnt["kv"], cnt["qsa_on_disk"], cnt["qsa_written"], cnt["qsa_busy"],
                cnt["qsa_pending"], cnt["qsa_missing"], cnt["kv_unpaired"], held[writer],
                len(getattr(self, "_l3_pair_distinct", ()) or ()), int(cnt["twin_healed"]),
                str(cnt.get("held_first", "-"))[:64],
            )
        return allowed, cnt

    def arena_copy_to_disk(self, arena, stems) -> dict:
        """#248 PARK-DEMOTE copy of ``stems`` (see
        :meth:`_arena_copy_pages_to_disk`) -- QS: only the KV pages whose QSA
        index reached L3 first (:meth:`_l3_pair_gate`); a held-back page stays
        in L2 and is asked again on the next demote pass."""
        stems = [s for s in dict.fromkeys(stems or ()) if s]
        allowed, cnt = self._l3_pair_gate(arena, stems, "park_demote")
        out = self._arena_copy_pages_to_disk(arena, [s for s in stems if s in allowed])
        out["unpaired"] = cnt["kv_unpaired"]
        out["sidecar_written"] = cnt["qsa_written"]
        out["sidecar_on_disk"] = cnt["qsa_on_disk"]
        out["sidecar_absent"] = cnt["qsa_busy"] + cnt["qsa_missing"]
        return out

    def _arena_copy_pages_to_disk(self, arena, stems) -> dict:
        """#248 PARK-DEMOTE: copy the COMPLETE arena pages of ``stems`` to the
        disk store WITHOUT freeing them -- ``_arena_evict_to_disk`` minus the
        free. The slot stays where it is; from now on a claim may free it
        without I/O (stage ii of ``_evict_for_claim``), and a later read takes
        it back from disk (``arena_fill_from_disk``).

        Each slot carries a transient reader reference while its bytes are
        written (raw, past this process's ledger: it is no holder), so no
        claim can free and refill it under the write; a slot whose key moved
        between the lookup and that reference is skipped. Runs on the D
        demoter's thread, never on a scheduler thread (H81). Returns
        ``{written, on_disk, absent, bytes}``.

        Everything here is done for all the pages at once. Page by page it was
        ten calls out of Python each (two lines of the journal, two questions
        for the disk's free space, two looks at the file, four at the arena and
        the index), 0.14 to 0.2 ms a page of which half held the interpreter's
        lock: a thread launching kernels beside it took 1.7 to 2.5 times as
        long. Beside this it takes up to 1.06 times as long."""
        # absent = missing (no slot in the arena at all) + busy (a slot that
        # was not in the ready state, held by another reference, or moved
        # between lookup and pin). The anchor pool keeps two candidate pages
        # of which only one exists (handoff_pending.ANCHOR_TAIL_KEYS), so its
        # other candidate is `missing` by design, not a lost page.
        out = {"written": 0, "on_disk": 0, "absent": 0, "missing": 0, "busy": 0, "bytes": 0}
        stems = [s for s in dict.fromkeys(stems or ()) if s]
        if not stems or arena is None:
            return out
        on_disk = self._stat_stems(stems)
        todo = [s for s in stems if s not in on_disk]
        out["on_disk"] = len(stems) - len(todo)
        # ZERO-ANCHOR 1015: the kept span now RELIES on these copies (stage ii
        # frees its slots without I/O) -- they and their QSA twins become MRU
        out["refreshed"] = self._l3_refresh_kept([s for s in stems if s in on_disk], mtime=True)
        if not todo:
            return out
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio
        from flliper.srt.mem_cache.canonical_page_store import canonical_fsync_default

        pio = _load_pageio()
        if pio is None:
            out["absent"] = out["busy"] = len(todo)
            return out
        slots, ok = arena.pin_stems(todo)
        out["missing"] = int((slots < 0).sum())
        out["absent"] = len(todo) - int(ok.sum())
        out["busy"] = out["absent"] - out["missing"]
        slots = slots[ok]
        try:
            total, ev = int(arena.slot_bytes), self._evictor
            keys, at = [s for s, y in zip(todo, ok.tolist()) if y], arena.slot_ptrs(slots.tolist())
            kept = getattr(self, "_kept", None)
            if kept:                                                        # (whose file is of an earlier rule, and there, keeps it)
                for s in [s for s in keys if s in kept]:
                    self._new_path(s)
            room = ev.reserve_many(keys, total, owner_writes_whole_file=owner_write_covers_whole_file(
                is_mla_model=self._key_geom["is_mla_model"], canonical_extent_write=True))
            keys, at = ([x for x, y in zip(xs, room) if y] for xs in (keys, at))
            wrote = pio.write_names(self.file_path, [kept.get(s, s) for s in keys] if kept else keys, total, at, canonical_fsync_default())
            done = [(k, st != 2, when, size) for k, st, when, size in zip(keys, *wrote) if st in (0, 1, 2)]     # (2: it was there already, complete, see _enter)
            for k in set(keys).difference(d[0] for d in done) if len(done) < len(keys) else ():
                ev.abort(k)
            ev.commit_many(done)
            out["written"], out["bytes"] = len(done), len(done) * total
        finally:
            arena.unpin(slots)
        return out

    def _l3_index(self):
        """The shared L3 stem index beside the arena, opened once
        (None without an arena dir, with the env off, or when the build
        failed).  Handed to the evictor, which keeps it exact."""
        idx = getattr(self, "_l3idx", None)
        if idx is not None or getattr(self, "_l3idx_tried", False):
            return idx
        self._l3idx_tried = True
        try:
            adir = self._arena_dir()
            if not adir:
                return None
            from flliper.srt.mem_cache.storage.file.l3_index import open_index
            # (boot weg2xsn216): NOT inside the arena dir -- every file
            # there is read as an arena of some slot size, and the index file
            # made the host tiers rebind against a phantom pool (HICACHE-INDEX
            # REFUSED on the first prefill).  A sibling dir instead.
            _idir = adir.rstrip("/") + "-l3idx"
            os.makedirs(_idir, exist_ok=True)
            idx = open_index(os.path.join(_idir, "l3idx.bin"))
            self._l3idx_whole = bool(idx is not None and idx.created and not self._l3p_on())     # (a store of this boot alone starts empty, as its index does)
            self._l3idx = idx
            if idx is not None:
                self._evictor.l3_index = idx
                logger.info("#1459 L3-INDEX %s at %s (cap %d, entries %d)",
                            "created" if idx.created else "joined", idx.path, idx.cap, idx.count())
                if idx.created and self._l3p_on():
                    # B1: never on the caller's thread -- the first caller may
                    # be the prefetch thread inside a group MIN collective
                    # (PREFETCH_CLAIM_REDUCE_BOUND_S), and a 150 GB store is
                    # ~2 M files. Queries before the seed completes see
                    # misses only (the index is an accelerator).
                    # NF review 3 (C): no background unlink during the seed walk (a stem the walk listed and the
                    # evictor then removed would be added back as a phantom); held here, BEFORE the thread and
                    # any first reserve(), released in the seed's finally
                    _pause = getattr(self._evictor, "pause_background_eviction", None)
                    if _pause is not None:
                        _pause(reason="seed")
                    threading.Thread(target=self._l3p_seed_index_held, args=(idx,),
                               name="l3p-index-seed", daemon=True).start()
        except Exception as exc:  # noqa: BLE001
            logger.warning("#1459 L3-INDEX n/a (%s: %s)", type(exc).__name__, exc)
        return idx

    def _l3p_seed_index_held(self, idx) -> int:
        """``_l3p_seed_index`` under the evictor's "seed" hold (taken by the caller), released however it ends."""
        try:
            return self._l3p_seed_index(idx)
        finally:
            _resume = getattr(self._evictor, "resume_background_eviction", None)
            if _resume is not None:
                _resume(reason="seed")

    def _l3p_seed_index(self, idx) -> int:
        """L3P: a freshly CREATED index starts empty, and "a stem missing here
        is NOT on disk" -- so every page a previous boot left in a persistent
        store would read as a miss. The creator seeds it from the directory
        (one walk, the same ``_iter_existing_files`` the evictor's census
        uses); joiners that query before the seed completes only see misses,
        never a wrong hit. ``FLLIPER_PDFLIP_L3_PERSIST=0`` skips it (the per-boot
        store is empty anyway)."""
        raw = (os.environ.get("FLLIPER_PDFLIP_L3_PERSIST", "") or "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return 0
        n, batch = 0, []
        t0 = time.monotonic()
        # NF metal rc12z30c: the seed was one more walk per boot. The
        # persistent index (snapshot + earlier boots' journals; this boot's
        # pages are added by the evictor as they commit) names the same stems.
        source = "walk"
        stems = None
        try:
            from flliper.srt.mem_cache.storage.file import store_journal as _sj

            if _sj.enabled():
                stems, why = _sj.index_stems(self.file_path, _sj.attach_epoch())
                source = "index" if stems is not None else f"walk ({why})"
        except Exception as exc:  # noqa: BLE001 -- fall back to the walk
            source = f"walk ({type(exc).__name__}: {exc})"
        # formhp-l3sweep-1102 (review 31): ``l3_listed`` answers from the index ALONE and feeds the L3-secured decision (what L2 /
        # the card may drop). A journal stem whose object file is gone (a crash between unlink and its E line, the 02.11. quarantine
        # of 83 poisoned GDN states) must never be seeded -- it would count as secured until a stat struck it. Journal batches are
        # stat'ed (the batched C stat, the disk alone) and only what is on disk is added; a walk lists the disk itself.
        sweep = stems is not None
        stale, stale_first, sweep_s = 0, None, 0.0

        def _add(b):
            nonlocal stale, stale_first, sweep_s
            if sweep:
                _ts = time.monotonic()
                present = self._stat_stems(b, use_index=False)
                sweep_s += time.monotonic() - _ts
                gone = [st for st in b if st not in present]
                if gone:
                    stale += len(gone)
                    stale_first = stale_first or gone[0]
                    try:
                        self._evictor.forget(gone)
                    except Exception:  # noqa: BLE001 -- bookkeeping
                        pass
                    b = [st for st in b if st in present]
            if b:
                idx.add(b)
            return len(b)

        page_of = getattr(self._evictor, "indexed_name", None) or (lambda name: name)
        try:
            for stem in (stems if stems is not None
                         else (st for st, _st in self._iter_existing_files())):
                batch.append(page_of(stem))                         # (the store's index names files, this one is asked for pages)
                if len(batch) >= 4096:
                    n += _add(batch)
                    batch = []
            if batch:
                n += _add(batch)
            self._l3idx_whole = True
        except Exception as exc:  # noqa: BLE001 -- the index is an accelerator; a partial seed is only misses
            logger.warning("L3-PERSIST index seed stopped after %d stems (%s: %s)",
                           n, type(exc).__name__, exc)
        if stale:
            logger.info("L3-INDEX-STALE seed: %d of %d journal stem(s) have no object file (first %s) -- not seeded, forgotten by the "
                        "evictor (never listed as L3-secured); stat sweep %.2f s", stale, stale + n, (stale_first or "")[:48], sweep_s)
        logger.info("L3-PERSIST index_seeded=%d stale=%d source=%s seed_s=%.1f sweep_s=%.2f dir=%s index=%s",
                    n, stale, source, time.monotonic() - t0, sweep_s, self.file_path, idx.path)
        return n

    def _l3sec_on_evict(self, stem: str) -> None:
        """The L3 LRU evictor took ``stem``'s file (``LRUFileEvictor`` on_evict, its own thread): the metadata cache
        forgets it (as before) and -- S109-A1 (review 20.10., R4/R5) -- the write-behind's published record of every
        arena slot that holds this stem is voided, so no spill reads the page as copied any more (the index
        entry went with the unlink; ``secured`` asks both). Memory only."""
        mc = getattr(self, "metadata_cache", None)
        if mc is not None:
            try:
                mc.remove(stem)
            except Exception:  # noqa: BLE001 -- the metadata cache is an accelerator
                pass
        try:
            from flliper.srt.mem_cache import l3_secured as _l3s

            for arena in list((getattr(self, "_arenas", None) or {}).values()):
                if arena is not None:
                    _n = _l3s.invalidate_stems(arena, [stem])
                    if _n:
                        try:   # INSTRUMENT (hf7d3 -> hf7d5): did this take hit a page the arena's reader references still hold (the tree)? by the class of the take
                            _held = 0
                            _sl = [int(x) for x, _st in arena.find_slots([stem]) if int(x) >= 0]
                            if _sl:
                                _held = sum(1 for r in arena.slot_refs(_sl) if int(r) > 0)
                            _kind = getattr(getattr(self, "_evictor", None), "_evict_kind_now", None) or "lru"
                            _l3s.note_evict_held(_kind, int(getattr(arena, "slot_bytes", 0) or 0), int(_n), _held)
                        except Exception:  # noqa: BLE001 -- an instrument
                            pass
                        # S109-A5-M (re-review): the L3 LRU took the file of a page still COMPLETE in L2 -- the
                        # write-behind copies it again (the rewrite trigger); counted so the ping-pong is visible
                        _l3s.note_taken(arena, stem)              # FORMHP-L3-ROOM: written again once
                        st = _l3s.LRU_L2_STATS
                        st["n"] += int(_n)
                        st["bytes"] += int(_n) * int(getattr(arena, "slot_bytes", 0) or 0)
                        if st["n"] <= 32 or st["n"] % 1024 == 0:
                            logger.info("S109-A5-M L3-LRU-TOOK-L2-PAGE n=%d bytes=%d (the L3 LRU unlinked the file of "
                                        "a page still COMPLETE in L2 -- the write-behind rewrites it, once until it is used again; "
                                        "bound: 0.9 x cap - foreign/pins > L2 bytes)", st["n"], st["bytes"])
        except Exception:  # noqa: BLE001 -- the AND with the index still answers "not on L3"
            logger.warning("S109-A1 l3sec invalidate on L3 evict failed", exc_info=True)
        try:  # formhp-chash-1103 review 90 F2: a page the C-hash release dropped from L2 lost its only store copy
            from flliper.srt import formhp_chash as _chash

            _chash.note_l3_unlink(stem)
        except Exception:  # noqa: BLE001 -- the release's persistence census catches it
            pass

    def _l3_relied_on(self, stem: str) -> bool:
        """FORMHP-L2-ROOM: the evictor asks before a file goes (``LRUFileEvictor._out_of_index_locked``, under its lock: no lock here)."""
        from flliper.srt.mem_cache import l2_room, l3_secured

        if not l3_secured.relied_on(self, stem):
            return False
        l2_room.STATS["cap_stood"] += 1
        return True

    def _pair_l2_live_states(self, stems) -> List[bool]:
        """EVICT-SPILL 1110 F0: is each stem COMPLETE (``find_states`` == 2) in an L2 arena THIS process has open (``self._arenas``)? The L3
        evictor's pair rule asks it for ``[kv_stem, qsa_stem]`` of a QSA victim (``LRUFileEvictor._pair_l2_keep_locked``). Called under the
        evictor's lock: C header reads only -- NO directory listing (``_stems_complete_in_l2`` globs the arena dir for arenas this process
        has not opened; the pair rule runs per victim and must not touch the disk), no Python lock. Raises on an unreadable header: the
        caller reads that as "no protection" (the rule as before F0)."""
        stems = list(stems)
        out = [False] * len(stems)
        for arena in list((getattr(self, "_arenas", None) or {}).values()):
            if arena is None:
                continue
            for i, st in enumerate(arena.find_states(stems)):
                if int(st) == 2:
                    out[i] = True
            if all(out):
                break
        return out

    def _stems_complete_in_l2(self, stems) -> List[bool]:
        """P0E: is each stem COMPLETE in an L2 arena of this store (``find_states`` == 2)? The same union ``front_store.StorePresence`` joins with the L3
        index: the arenas this process has open (``self._arenas``) AND every ``arena-*.bin`` under the arena dir (lookup-only ``ArenaView``, cached) -- a
        KV width this process has not opened yet, or the /dev/shm arena a crashed boot left behind, answers too. A page the write-behind has not copied to
        L3 yet is present here, so the anchor above it is not dead. An arena file that exists but cannot be joined (not initialised yet) or fails to answer
        = doubt = alive. Called under the L3 evictor's lock: C calls only, no Python lock -- see the lock-order note at ``_l3sec_on_policy_evict``."""
        import glob

        stems = list(stems)
        out = [False] * len(stems)
        asked = set()
        for arena in list((getattr(self, "_arenas", None) or {}).values()):
            if arena is None:
                continue
            asked.add(os.path.realpath(str(getattr(arena, "path", "") or "")))
            try:
                for i, st in enumerate(arena.find_states(stems)):
                    if int(st) == 2:
                        out[i] = True
            except Exception:  # noqa: BLE001 -- unreadable: alive
                return [True] * len(stems)
            if all(out):
                return out
        adir = self._arena_dir()
        if adir:
            views = self.__dict__.setdefault("_p0e_arena_views", {})
            for path in sorted(glob.glob(os.path.join(adir, "arena-*.bin"))):
                if os.path.realpath(path) in asked:
                    continue
                view = views.get(path)
                if view is None:
                    try:
                        from flliper.srt.mem_cache.storage.file.hicache_arena import ArenaView

                        view = views[path] = ArenaView(path)
                    except Exception:  # noqa: BLE001 -- exists but not joinable yet: doubt = alive
                        return [True] * len(stems)
                try:
                    for i, st in enumerate(view.find_states(stems)):
                        if int(st) == 2:
                            out[i] = True
                except Exception:  # noqa: BLE001
                    return [True] * len(stems)
                if all(out):
                    break
        return out

    def _l3sec_on_policy_evict(self, stem: str) -> None:
        """LOCK ORDER (review N2): called UNDER the L3 evictor's ``_lock`` (``_policy_evict_one_locked``). It must stay lock-free: only
        ``arena.find_slots`` / ``slot_gens_np`` (C calls) and a numpy write to a per-arena array. Taking ``l3_secured._LOCK`` or any
        other lock here would add the order evictor ``_lock`` -> that lock, which ``_l3sec_on_evict`` (also under the evictor lock) does not
        have today for the record writes it makes; check both before adding one.

        P0D Fix 2: the L3 evictor took the anchor ``stem`` by POLICY (path cap / share / past its grace): the arenas holding it decline the
        rewrite of that (slot, generation) (``l3_secured.decline_stems``) -- no anchor ping-pong. Memory only."""
        try:
            from flliper.srt.mem_cache import l3_secured as _l3s

            for arena in list((getattr(self, "_arenas", None) or {}).values()):
                if arena is not None:
                    _l3s.decline_stems(arena, [stem])
        except Exception:  # noqa: BLE001 -- without it the page is rewritten once
            pass

    def l3_index_whole(self) -> bool:
        """qwen-1224 (FORMHP-ANCHOR-KNOWN): does the stem index name EVERY file of the store, so that a stem it does not name is nowhere? True from the end of the seed on (the creator walks what earlier
        boots left, on a thread; the evictor books what comes and goes from then on). A seed that broke off, or an index another process made: False -- ask the disk."""
        return getattr(self, "_l3idx", None) is not None and bool(getattr(self, "_l3idx_whole", False))

    def l3_listed(self, stems: List[str]) -> List[bool]:
        """S109d: is each stem on the disk store, by the shared L3 stem index ALONE -- the evictor's exact
        bookkeeping (commit / evict / clear) in a shm table: memory, no stat, no open. Only an index this process has
        ALREADY opened is asked (``_l3idx``); none = nothing listed (fail closed: the caller keeps the page)."""
        idx = getattr(self, "_l3idx", None)
        if idx is None or not stems:
            return [False] * len(stems or ())
        try:
            return [bool(x) for x in idx.has(list(stems))]
        except Exception:  # noqa: BLE001 -- fail closed
            return [False] * len(stems)

    l3_listed._l3sec_ptrs_twin = True   # FLIPTIME-1023: ``l3_listed_ptrs`` below answers for it (l3_secured._listed_mask)

    def l3_listed_ptrs(self, ptrs, n: int):
        """FLIPTIME-1023: ``l3_listed`` over a ready ``char **`` (``ShmArena.slot_stem_ptrs``) -- int8 numpy array, 1 =
        listed; the same index, the same fail-closed answer (no index opened here = nothing listed). None = this index
        has no pointer form (a stand-in index): the caller asks ``l3_listed`` per stem instead."""
        import numpy as np

        n = max(0, int(n))
        idx = getattr(self, "_l3idx", None)
        if idx is None or n == 0:
            return np.zeros((n,), dtype=np.int8)
        fn = getattr(idx, "has_ptrs", None)
        if not callable(fn):
            return None
        try:
            return fn(ptrs, n)
        except Exception:  # noqa: BLE001 -- fail closed
            return np.zeros((n,), dtype=np.int8)

    def _stat_stems(self, stems: List[str], use_index: bool = True) -> dict:
        """``{stem: size}`` for the stems that are on disk; one C call when
        the helper is available, else ``_stat_stem`` each.
        The shared L3 index answers first -- only the stems it names
        are stat'ed; a stem it does not know is not on disk. ``use_index=False``
        (the seed's sweep, formhp-l3sweep-1102): the disk alone answers."""
        _left = getattr(self, "_l3_wrong_left", None)
        if _left:                       # PAGE-SUM: files with other bytes than were written that could not be put aside
            stems = [st for st in stems if st not in _left]
        if not stems:
            return {}
        _idx = self._l3_index() if use_index else None
        if _idx is not None:
            _present = _idx.has(stems)
            stems = [st for st, p in zip(stems, _present) if p]
            if not stems:
                return {}
        from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

        pio = _load_pageio()
        _pm = getattr(_FILL_TL, "paths", None)   # STOREREAD-1023: armed by a fill on this thread, else None
        if pio is None:
            out = {}
            for stem in stems:
                found = self._stat_stem(stem)
                if found is not None:
                    out[stem] = int(found[1])
                    if _pm is not None:
                        _pm[stem] = found[0]
            return out
        _name = _pm is None and self._found_by_name()                       # (nobody asks for a path: none is put together)
        _sh = [] if _name else [self._sharded_path(s) for s in stems]
        sizes = pio.stat_names(self.file_path, stems) if _name else pio.stat_sizes(_sh)
        out = {s: int(sz) for s, sz in zip(stems, sizes) if sz >= 0}
        if _pm is not None:
            _pm.update({s: p for s, p, sz in zip(stems, _sh, sizes) if sz >= 0})
        if len(out) < len(stems) and self._flat_layout_present():
            rest = [s for s in stems if s not in out]
            _fl = [self._flat_path(s) for s in rest]
            sizes = pio.stat_sizes(_fl)
            out.update({s: int(sz) for s, sz in zip(rest, sizes) if sz >= 0})
            if _pm is not None:
                _pm.update({s: p for s, p, sz in zip(rest, _fl, sizes) if sz >= 0})
        if _idx is not None and len(out) < len(stems):
            # 28.09.: the index named them, the disk does not have them (a
            # crash after an unlink, before its E line): a miss, and struck
            # from both indexes -- never a read of a page that is not there
            gone = [s for s in stems if s not in out]
            try:
                _idx.remove(gone)
                self._evictor.forget(gone)
            except Exception:  # noqa: BLE001 -- bookkeeping, never a gate on the read
                pass
            # formhp-l3stale-1102: NAMED (the 02.11. quarantine of 83 poisoned GDN states left their index entries): how many
            # entries the index named that the disk does not hold, struck here -- the first 16 occurrences, then every 256th
            _L3_STALE_SAID[0] += 1
            _n = _L3_STALE_SAID[0]
            if _n <= 16 or _n % 256 == 0:
                logger.info("L3-INDEX-STALE n=%d %d of %d stem(s) named by the L3 index are not on disk (first %s): a clean miss, struck "
                            "from the index and the evictor -- never read", _n, len(gone), len(stems), gone[0][:48])
            # PPHASE-GAPS-1024 (review SOLL 1, NOT done here): voiding the record of the struck stems turned
            # test_l3_reuse_after_restart_0928 test_b red (write-behind 16 -> 8 pages): the strike also fires for
            # stems this stat does not see at the sharded/flat path (the QSA sidecars of a pair), and a void there
            # stalls the KV pair gate. Residue, guarded by the memo-free free decision (verify_candidates).
        return out

    def forget_pages(self, hashes: List[str], draft: Optional[str] = None) -> List[str]:
        """(formhp_nan_purge) What was computed for these pages is wrong: nobody finds their copies in the arenas again -- the K/V, its index, the state behind the page, the draft's K/V (``draft``: its
        component's name). A node that is dropped gives its reference back and no more: the slot stays COMPLETE under its name, :meth:`batch_exists_v2` counts it for the next question and the
        write-behind takes it to the disk. -> the hashes whose slot somebody still reads, writes or holds: to be asked for again."""
        import numpy as np

        from flliper.srt.mem_cache.storage.file.hicache_arena import stem_keys_lo

        held: Dict[str, None] = {}
        for tail in ("", _QSA_TAIL, _MAMBA_TAIL, *((f".{draft}",) if draft else ())) if hashes and self._arena_dir() else ():
            key = hashes[0] + tail
            window = self._canonical_window(key)
            arena = self._arena_for(int(window.total_bytes)) if window is not None else None
            if arena is None:
                continue
            suffix = self._suffix_for_key(key)[0]
            stems = [f"{h}{tail}{suffix}" for h in hashes]
            slots, states = arena.find_slots_np(stems)
            at = np.flatnonzero((slots >= 0) & (states != 0))
            if not at.shape[0]:
                continue
            mine = slots[at]
            # (the key goes along: a slot that is somebody else's by now is left alone)
            got = np.asarray(arena.drop_unreferenced_gen(mine, arena.slot_gens_np(mine), key_lo=stem_keys_lo([stems[i] for i in at.tolist()]), reason="wrong_answer"))
            held.update(dict.fromkeys(hashes[i] for i in at[(got == 3) | (got == 4)].tolist()))
        return list(held)

    def _arena_kv_present_prefix(self, keys: List[str]) -> Optional[int]:
        """How many LEADING KV pages are COMPLETE in the L2 arena, from
        one C call; None when no arena / no canonical KV window (the caller
        keeps the per-key path). The pages beyond the answer may still be on
        the disk -- the caller checks that remainder the old way."""
        _pn = getattr(type(self), "_1439_present_n", 0) + 1
        type(self)._1439_present_n = _pn
        if not keys or not self._arena_dir() or self._canonical_kv_extents is None:
            if _pn <= 12 or _pn % 512 == 0:
                logger.info("#1439 ARENA-PRESENT n=%d keys=%d -> None (arena_dir=%s kv_extents=%s)", _pn, len(keys),
                            bool(self._arena_dir()), self._canonical_kv_extents is not None)
            return None
        arena = self._arena_for(int(self._canonical_kv_extents.total_bytes))
        if arena is None:
            if _pn <= 12 or _pn % 512 == 0:
                logger.info("#1439 ARENA-PRESENT n=%d keys=%d -> None (no arena for total=%d)", _pn, len(keys),
                            int(self._canonical_kv_extents.total_bytes))
            return None
        sfx = self._suffix_for_key(keys[0])[0]
        stems = [k + sfx for k in keys]
        n = 0
        _states = arena.find_states(stems)
        for st in _states:
            if st != 2:
                break
            n += 1
        # prefix trace (IN 26.09.): every distinct (keys, leading, first stem)
        # of a probe whose rest (keys - leading, in KEYS: one per token at the
        # 27B's page size 1) is >= the trace minimum -- the break stem is what
        # an ARENA-DROP's dropped keys are joined against.
        _traced = False
        if _prefix_trace.on() and len(keys) - n >= _prefix_trace.min_tokens():
            _traced = _prefix_trace.once("1439", len(keys), n, stems[0])
        if _traced or _pn <= 24 or _pn % 512 == 0:
            # xsn327/328: the dormant hit query answers 0 while P completed the
            # pages; xsn328 showed leading_complete=64 of 4314 -- name the state
            # at the break and the state census over the asked range.
            _hist = {}
            for st in _states:
                _hist[int(st)] = _hist.get(int(st), 0) + 1
            _brk = int(_states[n]) if n < len(_states) else -1
            _brk_stem = stems[n] if n < len(stems) else "-"
            # xsn334: the keys equal P's (first_mismatch=None) and pages 64.. are
            # still 'state 0' while dormant -- is the INDEX entry gone (slot -1)
            # or the slot FREE (slot >= 0)? Plus the arena's own counters.
            try:
                _fs2, _st2 = arena.find_slots_np(stems[n:n + 2]) if n < len(stems) else ([], [])
                _brk_slots = [(int(a), int(b)) for a, b in zip(list(_fs2), list(_st2))]
            except Exception as exc:  # noqa: BLE001
                _brk_slots = f"n/a:{type(exc).__name__}"
            try:
                _ast = arena.stats()
            except Exception as exc:  # noqa: BLE001
                _ast = f"n/a:{type(exc).__name__}"
            logger.info("#1439 ARENA-PRESENT n=%d keys=%d leading_complete=%d break_state=%d break_stem=%s break_slots=%s stats=%s census=%s first_stem=%s arena=%s%s",
                        _pn, len(keys), n, _brk, _brk_stem[:64], _brk_slots, _ast, sorted(_hist.items()), stems[0][:64], getattr(arena, "path", "?"),
                        (" trace=1 break_stem_full=%s" % _brk_stem) if _traced else "")
        return n

    def _readable_stems(self, stems: List[str]) -> List[str]:
        """The subset of ``stems`` a reader can serve (``_stem_readable``'s
        rule: canonical stems only at the canonical width), batched. A
        complete page in the shared arena counts before the disk is asked."""
        in_arena = set()
        if self._arena_dir() and stems:
            by_total: dict = {}
            for stem in stems:
                total = self._canonical_total_for_stem(stem)
                if total is not None:
                    by_total.setdefault(int(total), []).append(stem)
            for total, group in by_total.items():
                arena = self._arena_for(total)
                if arena is None:
                    continue
                for stem, hit in zip(group, arena.lookup(group)):
                    if hit:
                        in_arena.add(stem)
        rest = [s for s in stems if s not in in_arena]
        sizes = self._stat_stems(rest) if rest else {}
        out = [s for s in stems if s in in_arena]
        _first_missing = None
        for stem in rest:
            size = sizes.get(stem)
            if size is None:
                if _first_missing is None:
                    _first_missing = (stem, "no-file")
                continue
            total = self._canonical_total_for_stem(stem)
            if total is None or int(size) == int(total):
                out.append(stem)
            elif _first_missing is None:
                _first_missing = (stem, f"partial size={size} total={total}")
        if _first_missing is not None:
            # #1472 READ-TRACE: what the reader could NOT serve, and why.  The
            # short store reads on group D during the flip (weg2xsn229-231:
            # delivered 4095 of 98210, 20+ s after P served the prompt) had no
            # line naming the first unreadable page or the path that refused it.
            _n = getattr(type(self), "_1472_n", 0) + 1
            type(self)._1472_n = _n
            if _n <= 40 or _n % 200 == 0:
                logger.info("#1472 READ-TRACE n=%d asked=%d readable=%d arena_hits=%d first_missing=%s why=%s arena_dir=%s",
                            _n, len(stems), len(out), len(in_arena), _first_missing[0][:48], _first_missing[1],
                            bool(self._arena_dir()))
                _ok = set(out)
                self._log_claim_open(_n, [s for s in rest if s not in _ok])
        return out

    #: ZR-1: ARENA-CLAIM-OPEN looks at this many unreadable stems per short
    #: read and names at most CLAIM_OPEN_LINES of them
    CLAIM_OPEN_SCAN = 64
    CLAIM_OPEN_LINES = 4

    def _log_claim_open(self, n: int, missing: List[str]) -> None:
        """ZR-1 (y6h pdflip-4-14: READ-TRACE asked=24 readable=21, 3 pages
        CLAIMED for good): a short read names the writer census of every
        unreadable page that is CLAIMED in the arena -- who claimed it, who
        joined, who merged extents, how much of the page is covered and how
        many slots hold the same key (> 1 is the split ZR-1 closed in
        arena.c claim_slot). An instrument: it never raises, never gates."""
        if not missing or not self._arena_dir():
            return
        try:
            from flliper.srt.mem_cache.storage.file.hicache_arena import claim_open_text

            by_total: dict = {}
            for stem in missing[: self.CLAIM_OPEN_SCAN]:
                total = self._canonical_total_for_stem(stem)
                if total is not None:
                    by_total.setdefault(int(total), []).append(stem)
            shown = 0
            for total, group in by_total.items():
                arena = self._arena_for(total)
                if arena is None or not hasattr(arena, "claim_census"):
                    continue
                claimed = [(stem, slot) for stem, (slot, st) in zip(group, arena.find_slots(group))
                           if slot >= 0 and st == 1]
                if not claimed:
                    continue
                rows = arena.claim_census([slot for _, slot in claimed[: self.CLAIM_OPEN_LINES - shown]])
                for (stem, _), row in zip(claimed, rows):
                    logger.info("ARENA-CLAIM-OPEN n=%d %s", n, claim_open_text(stem, row))
                    shown += 1
                if shown >= self.CLAIM_OPEN_LINES:
                    return
        except Exception as exc:  # noqa: BLE001 - an instrument never raises
            logger.info("ARENA-CLAIM-OPEN n=%d failed: %r", n, exc)

    def _canonical_total_for_stem(self, stem: str) -> Optional[int]:
        """The canonical width a stem's file must have to be readable, or None."""
        if self._canonical_kv_extents is None:
            return None
        suffix = self.kv_config_suffix
        if not suffix or not stem.endswith(suffix):
            return None
        bare = stem[: -len(suffix)]
        if self.canonical_mamba_blob is not None and bare.endswith(
            f".{PoolName.MAMBA}"
        ):
            return int(self.canonical_mamba_blob.total_bytes)
        if self.canonical_draft_page is not None and self._is_draft_key(bare):
            return int(self.canonical_draft_page.total_bytes)
        if "." not in bare:
            return int(self._canonical_kv_extents.total_bytes)
        return None

    def _stem_readable(self, stem: str) -> bool:
        """Presence a reader can actually serve (0828).

        A canonical stem counts only when its file has the canonical width;
        a same-stem file of another width -- a leftover of a different format
        era in a long-lived store -- would pass an existence check and then
        refuse at `read_extents`, which is exactly the presence-vs-readability
        drift the 0828 specimen paid a full re-prefill for. Non-canonical
        stems keep the plain existence answer.
        """
        found = self._stat_stem(stem)
        if found is None:
            return False
        total = self._canonical_total_for_stem(stem)
        if total is None:
            return True
        return int(found[1]) == int(total)

    # (0828): occurrences of a refused presence probe, class-wide
    # so the rate limit survives a backend re-attach.
    _probe_mismatch_count = 0

    def _canonical_probe_mismatch(self) -> Optional[str]:
        """Fix 2 of the 0828 specimen: presence must not outrun readability.

        `batch_exists_v2` promised pages by bare file existence while the
        reader's window refused every one of them ("read target holds 32768
        bytes but this KV page window is 8192 bytes"), so the issuance saw
        hits the fetch could never deliver, the match collapsed to 0, and the
        anchor re-prefilled the WHOLE prefix. The compatibility between
        the window and the pool the read path actually fills therefore
        belongs in the probe itself: a store the current window cannot cut is
        an honest cold miss, never a promise.

        Returns the named mismatch, or None when the probe may answer. Pools
        this backend was never given (bare-backend unit tests, non-hybrid
        deployments) are not turned into a claim.
        """
        if self._canonical_kv_extents is None:
            return None
        pool = getattr(self, "mem_pool_host", None)
        if pool is not None:
            try:
                page = pool.get_dummy_flat_data_page()
                have = int(page.numel()) * int(page.element_size())
            except Exception:  # noqa: BLE001 - verification is best-effort
                have = None
            kv_ext = self._canonical_kv_extents
            want = (
                None if isinstance(kv_ext, CanonicalAbstainWindow)
                else int(kv_ext.buffer_bytes)
            )
            if have is not None and want is not None and have != want:
                return (
                    f"the KV window cuts {want} bytes but the bound host "
                    f"pool's page is {have} bytes"
                )
        blob = self.canonical_mamba_blob
        mamba_pool = (getattr(self, "registered_pools", None) or {}).get(
            PoolName.MAMBA
        )
        if blob is not None and mamba_pool is not None:
            try:
                page = mamba_pool.get_dummy_flat_data_page()
                have = int(page.numel()) * int(page.element_size())
            except Exception:  # noqa: BLE001 - verification is best-effort
                have = None
            if have is not None and have != int(blob.payload_bytes):
                return (
                    f"the mamba window cuts {blob.payload_bytes} bytes but "
                    f"the registered mamba pool's page is {have} bytes"
                )
        return None

    @_probe_timed
    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        mismatch = self._canonical_probe_mismatch()
        if mismatch is not None:
            HiCacheFile._probe_mismatch_count += 1
            n = HiCacheFile._probe_mismatch_count
            if n <= 3 or n % 100 == 0:
                logger.error(
                    "Canonical presence probe refused (occurrence %d): %s. "
                    "Answering 0 hits -- an honest cold miss -- instead of "
                    "promising pages the reader's window would refuse (the "
                    "0828 specimen: a #719 rebind without a window rebuild).",
                    n,
                    mismatch,
                )
            return PoolTransferResult(0, {}, keys_asked=len(keys))
        # (xsn199 D profile): the presence probe of a 100k prompt was
        # 27 % of D's re-admission -- 300k stems formatted, hashed and
        # looked up one by one in Python. Now: the leading KV prefix that is
        # COMPLETE in the arena comes from ONE C call (arena_find_stems, the
        # hash in C too); only what the arena does not hold goes through the
        # old per-key path, and the component pools are asked lazily for
        # exactly the pages the trailing rule inspects.
        kv_fast = self._arena_kv_present_prefix(keys)
        if kv_fast is not None:
            rest = keys[kv_fast:]
            # LONGEST-PREFIX means STOP AT THE FIRST MISS.  The probe
            # walked every remaining key through `_readable_stems` (Python per
            # stem: canonical width, arena lookup, stat) before it took the
            # prefix -- 94k stems for a fresh 100k prompt, ~1 s in the
            # scheduler thread of PP0 at every request change (py-spy
            # weg2xsn223: 150 of 3516 samples in _readable_stems/_stat_stems;
            # #1466 PASS-STALL input_ms 400-1400).  Chunked in key order, the
            # walk ends at the chunk holding the first miss: a new prompt costs
            # one chunk.
            kv_pages = kv_fast
            _CH = 512
            for _off in range(0, len(rest), _CH):
                _chunk = rest[_off:_off + _CH]
                existing_rest = self._collect_existing_component_keys(_chunk, None)
                _hit = next(
                    (i for i in range(len(_chunk))
                     if f"{self._get_component_key(_chunk[i])}.bin" not in existing_rest),
                    len(_chunk),
                )
                kv_pages += _hit
                if _hit < len(_chunk):
                    break
            # (xsn200 D profile): the trailing rule walked prefix_len
            # downwards asking has_component() per page -- for the mamba
            # blob that is up to one chunk (4096) of single lookups per pool,
            # 18 % of D's re-admission. One C call per pool over all kv_pages
            # stems answers every page at once; the disk is asked only for a
            # page the arena does not hold.
            _bulk: dict = {}
            _memo: dict = {}

            def _bulk_states(name: str):
                if name in _bulk:
                    return _bulk[name]
                states = None
                try:
                    if kv_pages and self._arena_dir():
                        k0 = keys[0] if name in (None, "__default__", PoolName.KV) else f"{keys[0]}.{name}"
                        win = self._canonical_window(k0)
                        arena = self._arena_for(int(win.total_bytes)) if win is not None else None
                        if arena is not None:
                            sfx = self._suffix_for_key(k0)[0]
                            tail = "" if name in (None, "__default__", PoolName.KV) else f".{name}"
                            stems = [f"{k}{tail}{sfx}" for k in keys[:kv_pages]]
                            states = arena.find_states(stems)
                except Exception:  # noqa: BLE001 - fall back to the per-page path
                    states = None
                _bulk[name] = states
                return states

            _l3bulk: dict = {}

            def _bulk_l3(name: str):
                """xsn362 (py-spy PP0, prefetch thread 517/1316 samples): the
                trailing rule asked has_component per page, and every page the
                arena does not hold went through _readable_stems([k]) -- a
                lookup, a canonical-width derivation and an L3 stat, one page at
                a time, ~4k times per pool for a fresh prompt. The shared L3
                index answers all pages of a pool in ONE call; a stem it does
                not list is on no disk, so the per-page path runs only for the
                stems it names."""
                if name in _l3bulk:
                    return _l3bulk[name]
                present = None
                try:
                    _idx = self._l3_index()
                    if _idx is not None and kv_pages:
                        stems = [self._get_component_key(k, name) for k in keys[:kv_pages]]
                        present = _idx.has(stems)
                except Exception:  # noqa: BLE001 - fall back to the per-page path
                    present = None
                _l3bulk[name] = present
                return present

            _rbulk: dict = {}
            def _bulk_readable(name: str, states, l3):
                """xsn381 (py-spy PP0, prefetch thread 320/1066 samples): every
                page the arena did not hold COMPLETE but the L3 index listed
                still went through _readable_stems([k]) one page at a time
                (an arena lookup, a width derivation, a stat -- per page).
                ONE batched call per pool for all such pages; the answer is a
                set the per-page rule reads."""
                if name in _rbulk:
                    return _rbulk[name]
                try:
                    idx = [i for i in range(kv_pages)
                           if not (states is not None and i < len(states) and states[i] == 2)
                           and not (l3 is not None and i < len(l3) and not l3[i])]
                    stems = [self._get_component_key(keys[i], name) for i in idx]
                    present = set(self._readable_stems(stems)) if stems else set()
                except Exception:  # noqa: BLE001 - fall back to the per-page path
                    present = None
                _rbulk[name] = present
                return present
            _chunked = probe_chunked_on()
            _l3c: dict = {}
            _rbc: dict = {}

            def _l3_chunk(name: str, c: int):
                """DP-NACHLAUF: the L3 presence of the pages of chunk ``c``."""
                key = (name, c)
                if key in _l3c:
                    return _l3c[key]
                present = None
                try:
                    _idx = self._l3_index()
                    lo, hi = c * PROBE_CHUNK_PAGES, min(kv_pages, (c + 1) * PROBE_CHUNK_PAGES)
                    if _idx is not None and hi > lo:
                        present = _idx.has([self._get_component_key(k, name) for k in keys[lo:hi]])
                except Exception:  # noqa: BLE001 - fall back to the per-page path
                    present = None
                _l3c[key] = present
                return present

            def _readable_chunk(name: str, c: int, states):
                """DP-NACHLAUF: ``_bulk_readable`` for the pages of chunk ``c``."""
                key = (name, c)
                if key in _rbc:
                    return _rbc[key]
                try:
                    lo, hi = c * PROBE_CHUNK_PAGES, min(kv_pages, (c + 1) * PROBE_CHUNK_PAGES)
                    # the bulk form consults L3 only where the arena answered
                    l3 = _l3_chunk(name, c) if states is not None else None
                    idx = [i for i in range(lo, hi)
                           if not (states is not None and i < len(states) and states[i] == 2)
                           and not (l3 is not None and (i - lo) < len(l3) and not l3[i - lo])]
                    stems = [self._get_component_key(keys[i], name) for i in idx]
                    present = set(self._readable_stems(stems)) if stems else set()
                except Exception:  # noqa: BLE001 - fall back to the per-page path
                    present = None
                _rbc[key] = present
                return present

            def has_component(page_idx: int, name: str) -> bool:
                states = _bulk_states(name)
                if states is not None and page_idx < len(states) and states[page_idx] == 2:
                    return True
                if _chunked:
                    if page_idx >= kv_pages:
                        # the bulk form's readable set spans [0, kv_pages):
                        # a page past it answered False after a derivation
                        return False
                    c = page_idx // PROBE_CHUNK_PAGES
                    if states is not None and page_idx < len(states):
                        l3c = _l3_chunk(name, c)
                        j = page_idx - c * PROBE_CHUNK_PAGES
                        if l3c is not None and j < len(l3c) and not l3c[j]:
                            return False   # neither COMPLETE in the arena nor on any disk
                    k = self._get_component_key(keys[page_idx], name)
                    v = _memo.get(k)
                    if v is None:
                        rb = _readable_chunk(name, c, states)
                        v = (k in rb) if rb is not None else bool(self._readable_stems([k]))
                        _memo[k] = v
                    return v
                l3 = None
                if states is not None and page_idx < len(states):
                    l3 = _bulk_l3(name)
                    if l3 is not None and page_idx < len(l3) and not l3[page_idx]:
                        return False   # neither COMPLETE in the arena nor on any disk
                k = self._get_component_key(keys[page_idx], name)
                v = _memo.get(k)
                if v is None:
                    rb = _bulk_readable(name, states, l3)
                    v = (k in rb) if rb is not None else bool(self._readable_stems([k]))
                    _memo[k] = v
                return v
        else:
            existing_files = self._collect_existing_component_keys(keys, pool_transfers)

            def has_component(page_idx: int, name: str) -> bool:
                return (
                    f"{self._get_component_key(keys[page_idx], name)}.bin" in existing_files
                )
            kv_pages = next(
                (
                    i
                    for i in range(len(keys))
                    if f"{self._get_component_key(keys[i])}.bin" not in existing_files
                ),
                len(keys),
            )

        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        final_pages = kv_pages
        #: pools whose boundary came back exactly 0 -- the set `hit_count`
        #: structurally cannot hold. See PoolTransferResult's arithmetic block.
        _zero_capped: list[str] = []

        # R13: THE MISS THAT LOOKS LIKE SILENCE.
        # `#1028B` below only fires when a COMPONENT cap moved the number
        # (`final_pages != kv_pages`). When the KV prefix itself is 0 the claim
        # is already zero and nothing prints -- so "storage genuinely has
        # nothing for this key" and "everything is fine" are the SAME log, which
        # is how a dead read path can look healthy for a whole campaign. Say it
        # once per occurrence, rate-limited, and say which of the two it is.
        if kv_pages == 0 and keys:
            self._1035r13_n = getattr(self, "_1035r13_n", 0) + 1
            if self._1035r13_n <= 40 or self._1035r13_n % 256 == 0:
                logger.warning(
                    "#1035 R13 EMPTY KV PREFIX n=%d: storage holds NO leading "
                    "page for this key set (keys=%d) -- an honest cold miss, "
                    "not a component cap. Distinguishing this from a capped "
                    "claim is the whole point: #1028B stays silent here "
                    "because final==kv==0.",
                    self._1035r13_n,
                    len(keys),
                )

        # AC (NF y3v 5327bdfa17, PP0, pdflip-23-56): THE TRAILING
        # ANCHOR IS SEARCHED BELOW THE OTHER CAPS, NOT BESIDE THEM. Each pool
        # used to take its boundary over the whole KV prefix and the claim
        # was their MIN: ``#1028B FETCH CAP kv=1350 claimed=716 caps={mamba:
        # 1350, qsa_indexer: 716}`` -- the mamba boundary sat at page 1349,
        # the QSA index was missing at page 716, so the claim ended at page
        # 715, where no recurrent anchor exists. The read loaded 716 KV
        # pages, its trailing mamba key named page 715 (absent), the
        # clamp then asked the same keys (``kv=716 ... mamba: (0, -1)``) and
        # cut told to 0: P re-prefilled 86598 tokens although anchors lay
        # inside the 716 readable pages. A trailing pool's contract is "the
        # last pages OF THE FINAL PREFIX", so its search starts at the cap
        # the all-pages pools leave. Order: every non-trailing pool first,
        # then the trailing ones within ``final_pages``. A presence-only pool
        # (``caps_claim`` False, the draft page) keeps its whole-prefix
        # boundary: its consumer decides from it and it caps nothing.
        def _trailing_boundary(transfer, limit: int) -> int:
            trailing = max(1, len(transfer.keys) if transfer.keys else 1)
            for prefix_len in range(int(limit), 0, -1):
                if all(
                    has_component(i, transfer.name)
                    for i in range(max(0, prefix_len - trailing), prefix_len)
                ):
                    return prefix_len
            return 0

        _ordered = sorted(
            pool_transfers or [],
            key=lambda t: (
                getattr(t, "caps_claim", True)
                and t.hit_policy != PoolHitPolicy.ALL_PAGES
            ),
        )
        _all_pages = kv_pages
        for transfer in _ordered:
            if final_pages == 0:
                break
            name = transfer.name
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (i for i in range(kv_pages) if not has_component(i, name)), kv_pages
                )
                if getattr(transfer, "caps_claim", True):
                    _all_pages = min(_all_pages, boundary)
            else:  # trailing_pages
                _limit = final_pages if getattr(transfer, "caps_claim", True) else kv_pages
                boundary = _trailing_boundary(transfer, _limit)
            if boundary:
                hit_count[name] = boundary
            if not getattr(transfer, "caps_claim", True):
                # Presence-only pool (the draft page). Its boundary is
                # reported above; the consumer decides trim vs. cold-by-name
                # from it, so it must not pull the KV claim down here.
                continue
            if not boundary:
                # THE ABSENCE THAT LOOKS LIKE CONSENT. `hit_count` records only
                # non-zero boundaries, so a pool capped to exactly 0 vanishes
                # from it and its `caps={}` reads as "nothing capped this" when
                # it means "this capped it to nothing". Recorded here as a NAME
                # rather than added to `hit_count`, because that dict is read by
                # live consumers (`mamba_component`, `swa_component`,
                # `unified_radix_cache`) and adding a zero entry would change a
                # decision. This list changes none.
                _zero_capped.append(str(name))
            final_pages = min(final_pages, boundary)

        # AC: two trailing pools (mamba + SWA) end at ONE page -- a later one
        # that lowered the claim moves the earlier one's search below it.
        _trail = [
            t for t in _ordered
            if getattr(t, "caps_claim", True) and t.hit_policy != PoolHitPolicy.ALL_PAGES
        ]
        _moved = len(_trail) > 1
        while _moved and final_pages > 0:
            _moved = False
            for t in _trail:
                b = _trailing_boundary(t, final_pages)
                if b != final_pages:
                    final_pages = b
                    if b:
                        hit_count[t.name] = b
                    _moved = True

        # #1028B THE CAP, NAMED. This `min` is the only place that decides how
        # much of an existing KV prefix a prefetch may actually claim, and it
        # printed NOTHING: measured 2026-08-30 on boot `boot_855_1028fence`,
        # the strings `final_pages`, `kv_pages`, `boundary=` and `hit_pages`
        # each occur 0 times in the whole 5.87 MB log. The consequence was
        # that a completion of 3072 against a 13179-token prompt could not be
        # attributed -- "the mamba anchors are too sparse" and "the KV prefix
        # in storage is short" produce the SAME number here and were not
        # separable from that boot at all.
        #
        # Both terms on one line, so the next boot answers it directly:
        # `kv` is the longest contiguous KV prefix present in storage and
        # `final` is what survives the component caps; when they differ, the
        # component named in `caps` is the binding constraint.
        if final_pages != kv_pages:
            self._1028b_n = getattr(self, "_1028b_n", 0) + 1
            if self._1028b_n <= 40 or self._1028b_n % 256 == 0:
                # `lost` is the REALISED loss of this claim: pages that exist
                # in storage and were given up. It is the quantity the
                # no-double-prefill law bounds at ONE chunk, so it is
                # printed as a number rather than left to be subtracted by
                # whoever reads the line.
                #
                # NOTE FOR THE READER OF `caps`: an empty dict does NOT mean
                # "no component cap applied". `hit_count[name]` is only
                # assigned `if boundary`, so a component whose boundary came
                # out 0 -- the total-miss case, which is exactly the one that
                # zeroes the claim -- leaves NO entry behind. Empty caps next
                # to final=0 therefore means "a component found no anchor in
                # this span at all", the opposite of "nothing capped it".
                # #1035b WHERE IS THE NEAREST ANCHOR? `claimed=0 caps={}` is
                # produced by two different worlds and the line above cannot
                # tell them apart:
                #   (i)  anchors ARE inside the queried range but not at a
                #        reachable trailing position -- a GRANULARITY problem,
                #        fixed by publishing anchors more often; or
                #   (ii) the queried range was cut SHORT of the nearest anchor
                #        -- a SPAN problem (the prefetch span is truncated, or
                #        the node boundary simply lies past the last queried
                #        key), where denser publication inside the span would
                #        change nothing.
                # Building the density step without separating these is exactly
                # the "fix an unverified root" move that has already cost this
                # strand two roots, so the discriminator is printed at the
                # failure point rather than argued: for each capped component,
                # how many of its blobs exist among the queried keys and the
                # DEEPEST index carrying one (-1 = none at all). Computed only
                # on the rate-limited logging path.
                _anchor_probe = {}
                # DP-NACHLAUF 02.10.: the discriminator answers `claimed=0`
                # only. N5m (5576ce0f16) printed n=3 with claimed=61343
                # lost=27 and paid has_component over all 72779 keys per pool
                # in PP0's prefetch thread -- the 100k->200k #969G derivations
                # inside the 1270-ms queue of the first P read after D->P.
                # With a non-zero claim the probe is skipped and says so.
                if final_pages and probe_chunked_on():
                    _anchor_probe = "skipped(claimed>0)"
                for _t in (pool_transfers or []) if isinstance(_anchor_probe, dict) else []:
                    if _t.name == PoolName.KV:
                        continue
                    _present = [
                        i for i in range(len(keys)) if has_component(i, _t.name)
                    ]
                    _anchor_probe[_t.name] = (
                        len(_present),
                        _present[-1] if _present else -1,
                    )
                logger.warning(
                    "#1028B FETCH CAP n=%d: kv=%d claimed=%d lost=%d caps=%s "
                    "keys=%d #1035b anchors_in_range(count,deepest_idx)=%s",
                    self._1028b_n,
                    kv_pages,
                    final_pages,
                    kv_pages - final_pages,
                    {k: v for k, v in hit_count.items() if k != PoolName.KV},
                    len(keys),
                    _anchor_probe,
                )

        return PoolTransferResult(
            final_pages,
            hit_count,
            keys_asked=len(keys),
            kv_uncapped=kv_pages,
            zero_capped_pools=tuple(_zero_capped),
            all_pages_uncapped=_all_pages,
        )

    def _log_key(self, pool_name: str, key: str) -> str:
        """The component stem for one pool's page -- READ AND WRITE ALIKE.

        The #969G instrument lives HERE now, because this is the funnel
        that is actually symmetric: ``_write_page`` and ``_read_page`` both call
        it, so a key printed here can be compared across the two directions.
        Its previous home (``_get_component_key``) has five call sites and none
        of them writes, so it observed read keys only and its silence meant
        nothing.

        NO RATE LIMIT, AND THE SUPPRESSED COUNT IS PRINTED. The old probe
        sampled ``_n <= 60 or _n % 1024`` and printed 602 lines against a
        population of 235520 on boot 30 -- 0.3 %, in which an absence proves
        nothing (denominator law). Sampling is kept only as an explicit cap with
        its own counter, so the log stays bounded AND the reader is told exactly
        how many keys were not shown.
        """
        out = key if pool_name == PoolName.KV else f"{key}.{pool_name}"
        _969g_trace("io", pool_name, out)
        return out

    def _read_buffer_pool(self, pool_name: str, host_pool):
        """The reusable read target for this pool, or None (today's path).

        Built lazily, once per registered pool, because the page size is the
        pool's and is only known here. ``0`` -- the default -- keeps the
        per-read fresh allocation exactly as it was.
        """
        capacity = int(envs.FLLIPER_HICACHE_READ_BUFFERS.get() or 0)
        if capacity <= 0:
            return None
        pools = getattr(self, "_read_buffers", None)
        if pools is not None and pool_name in pools:
            return pools[pool_name]
        # WAKE-PARALLEL: several aux threads may ask first at once -- one ring
        # per pool, never two pinned rings of which one leaks
        with _read_ring_lock:
            return self._read_buffer_pool_locked(pool_name, host_pool, capacity)

    def _read_buffer_pool_locked(self, pool_name: str, host_pool, capacity: int):
        pools = getattr(self, "_read_buffers", None)
        if pools is None:
            pools = self._read_buffers = {}
        pool = pools.get(pool_name)
        if pool is None:
            from flliper.srt.mem_cache.read_buffer_pool import ReadBufferPool

            probe = host_pool.get_dummy_flat_data_page()
            _page_bytes = int(probe.numel()) * int(probe.element_size())
            # Boot xsn130 (2026-09-15): the ring is per REGISTERED pool, and
            # the Mamba anchor pool's "page" is one 46.76 MiB state blob --
            # 256 of them pinned per rank = 11.7 GiB, six ranks, shmem
            # 30 -> 67 GiB inside 30 s, W98 PdFlipHostRateLatched stopped the
            # boot. The count is a KV-page count; every pool's ring is capped
            # by BYTES (FLLIPER_HICACHE_READ_BUFFER_MIB, default 64 MiB), so a
            # blob-sized page gets one or two buffers and a 32 KiB page keeps
            # its 256.
            try:
                _ring_mib = float(os.environ.get("FLLIPER_HICACHE_READ_BUFFER_MIB", "64"))
            except ValueError:
                _ring_mib = 64.0
            _cap = max(1, min(int(capacity), int((_ring_mib * (1 << 20)) // max(1, _page_bytes))))
            pool = ReadBufferPool(
                name=f"HiCache read buffers [{pool_name}]",
                flag="FLLIPER_HICACHE_READ_BUFFERS",
                capacity=_cap,
                page_bytes=_page_bytes,
                factory=host_pool.get_dummy_flat_data_page,
            )
            pools[pool_name] = pool
        return pool

    def _read_page(self, pool_name: str, key: str, host_pool, page_offset: int) -> bool:
        """Read one page from storage into host_pool at page_offset."""
        from flliper.srt.mem_cache.read_buffer_pool import borrowed

        storage_key = self._log_key(pool_name, key)
        buffers = self._read_buffer_pool(pool_name, host_pool)
        with borrowed(buffers, host_pool.get_dummy_flat_data_page) as target:
            data_page = self.get(storage_key, target)
            if data_page is None:
                return False
            host_pool.set_from_flat_data_page(page_offset, data_page)
        return True

    def _write_page(
        self, pool_name: str, key: str, host_pool, page_offset: int
    ) -> bool:
        """Write one page from host_pool at page_offset to storage as raw bytes."""
        storage_key = self._log_key(pool_name, key)
        data_page = host_pool.get_data_page(page_offset, flat=True)
        return self.set(storage_key, data_page)

    def _batch_io_v2(self, transfers: List[PoolTransfer], op_fn):
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            page_size = getattr(host_pool, "page_size", 1) or 1
            expected = len(keys) * page_size
            host_indices = transfer.host_indices

            if host_indices is None or host_indices.numel() != expected:
                logger.error(
                    "%s indices length mismatch for %s: expected %s, got %s",
                    op_fn.__name__,
                    transfer.name,
                    expected,
                    host_indices.numel() if host_indices is not None else 0,
                )
                results[transfer.name] = [False] * len(keys)
                continue

            # Stage 4b: a pool that lives in the arena resolves COMPLETE
            # blobs in place (slot id over the placeholder, no copy); only the
            # keys it does not hold go through the per-key read.
            pre = None
            resolver = getattr(host_pool, "arena_resolve_reads", None)
            # `op_fn is self._read_page` was always False -- a bound
            # method is a fresh object per attribute access -- so the resolver
            # never ran on the metal (xsn190/191) and every read fell into the
            # per-key copy. Compare by name.
            is_read = getattr(op_fn, "__name__", "") == "_read_page"
            if is_read and callable(resolver):
                try:
                    pre = resolver(self, host_indices, [self._log_key(transfer.name, k) for k in keys])
                except Exception:  # noqa: BLE001 - fall back to the copy path
                    logger.warning("#1427 arena resolve failed for %s", transfer.name, exc_info=True)
                    pre = None
            # S36 KV-DURCHLAUF: a KV-indexed page whose KV row is a DISK id (the arena was full, the KV page is read
            # through from L3 at the load) has no host row in this pool either: the QSA index sidecar is held open
            # for the load (or found in its arena) -- a hit; any other pool: a miss, never a copy into a row that
            # does not exist. Write side: the page is in the store already.
            if _kv_dl.any_disk(host_indices):
                pre = list(pre) if pre is not None else [None] * len(keys)
                first, ask = host_indices[::page_size].tolist(), []      # L3-ONE-CALL: one look at the tensor, not one a page
                for i, idx in enumerate(first):
                    if idx < _kv_dl.DISK_BASE or pre[i] is not None:
                        continue
                    if not is_read:
                        pre[i] = True
                    elif str(transfer.name) == str(PoolName.QSA_INDEXER):
                        ask.append(i)
                    else:
                        pre[i] = False
                for i, hit in zip(ask, self._kv_dl_attach_qsa(transfer.name, [keys[i] for i in ask], [first[i] for i in ask], page_size)):
                    pre[i] = hit
            # a placeholder or arena id is never a row the per-key copy
            # can land in -- on the READ side that is a miss (False), on the
            # write side the page is in the store already (True); the raise
            # inside the storage thread took a rank down (xsn191).
            _is_ph = getattr(host_pool, "is_placeholder", None)
            _is_ar = getattr(host_pool, "is_arena_id", None)
            def _one(i, key):
                if pre is not None and pre[i] is not None:
                    return pre[i]
                idx = host_indices[i * page_size].item()
                if callable(_is_ph) and _is_ph(idx):
                    return not is_read
                if callable(_is_ar) and _is_ar(idx):
                    return not is_read
                ok = op_fn(transfer.name, key, host_pool, idx)
                if ok and is_read:
                    self._qsa_sidecar_trace("read", transfer.name, key, host_pool, idx)
                return ok
            if is_read and getattr(op_fn, "__func__", None) is HiCacheFile._read_page:
                batched = self._batch_read_extra(
                    transfer.name, keys, host_pool, host_indices, page_size, pre, _is_ph, _is_ar
                )
                if batched is not None:
                    results[transfer.name] = batched
                    continue
            results[transfer.name] = [_one(i, key) for i, key in enumerate(keys)]
        return results

    def _kv_dl_attach_qsa(self, pool_name, keys, idxs, page_size: int) -> List[bool]:
        """S36: the QSA indexes of KV disk pages -- the L3 file held open in the disk page's registry entry, or its
        QSA arena slot COMPLETE (read through the backend at the load); False = a QSA miss (the read's QSA hit
        pages end here, as for an arena page). L3-ONE-CALL: one stat, one look into the arena and one open for all
        of them; it was two, one and one a page."""
        if not keys:
            return []
        ds = [(int(idx) - _kv_dl.disk_base(page_size)) // max(1, int(page_size)) for idx in idxs]
        stems = [self._get_suffixed_key(self._log_key(pool_name, key)) for key in keys]
        _prev = getattr(_FILL_TL, "paths", None)
        _FILL_TL.paths = pm = {}      # the batched stat names the paths
        try:
            self._stat_stems(stems, use_index=False)
        except Exception:  # noqa: BLE001 - no stat, no file
            pm.clear()
        finally:
            _FILL_TL.paths = _prev
        away = [j for j, st in enumerate(stems) if st not in pm]
        in_arena = [False] * len(stems)
        if away:
            try:
                win = getattr(self, "canonical_qsa_page", None)
                arena = (getattr(self, "_arenas", None) or {}).get(int(win.total_bytes)) if win is not None else None
                if arena is not None:
                    sl, stt = arena.find_slots_np([stems[j] for j in away])
                    for j, s_, t_ in zip(away, sl, stt):
                        in_arena[j] = int(s_) >= 0 and int(t_) == 2
            except Exception:  # noqa: BLE001
                in_arena = [False] * len(stems)
        return _kv_dl.REGISTRY.attach_qsa_many(ds, [pm.get(st) for st in stems], in_arena)

    def kv_dl_read_qsa_pages(self, ds, stage: torch.Tensor) -> None:
        """S36: the canonical QSA index pages of KV disk pages ``ds`` into ``stage`` rows (this rank's window of the
        installed ``canonical_qsa_page``): the held L3 file (``/proc/self/fd`` of the fd taken at the store read --
        the inode outlives an L3 unlink) or, for a page that was in its QSA arena, the arena/store via
        ``batch_get``. Anything unreadable stops by name (an empty index attends wrongly, x54 MISS) -- or, where the
        loader looks at it afterwards, its pass is taken back and the page computed again (FORMHP-PAGE-AGAIN)."""
        from flliper.srt import formhp_page_again as _again
        from flliper.srt.mem_cache.canonical_page_store import read_extents

        reg = _kv_dl.REGISTRY
        win = getattr(self, "canonical_qsa_page", None)
        store, held, bad = [], [], {}
        for j, d in enumerate(ds):
            e = reg.entry(d)
            if e is None or e.qsa_mode not in ("fd", "store"):
                raise RuntimeError(
                    f"PDFLIP KV-DURCHLAUF QSA LOAD REFUSED: disk page {d} carries no QSA index "
                    f"(mode={None if e is None else e.qsa_mode}) -- the read counted it as a QSA hit; stopping by "
                    "name instead of attending with an empty index (x54 MISS)")
            if e.qsa_mode == "fd" and win is not None and e.qsa_fd >= 0:
                held.append((j, d, e))
            else:
                store.append((j, d, e))
        if held:
            pio = _whole_page_io(win, stage[held[0][0]])
            if pio is not None and getattr(pio, "_has_fds", False):
                total, status = int(win.total_bytes), [4] * len(held)          # (one call for all of a request's, and each against its sum)
                for idx in _l3_returns.by_request([getattr(e, "whose", None) for _j, _d, e in held]):
                    part = [held[i] for i in idx]
                    with _l3_returns.to(getattr(part[0][2], "whose", None)):
                        got, _direct = pio.read_fds([e.qsa_fd for _j, _d, e in part], [0] * len(part), [total] * len(part), [int(stage[j].data_ptr()) for j, _d, _e in part], [e.qsa_path for _j, _d, e in part])
                    for i, st in zip(idx, got):
                        status[i] = st
            else:
                status = [0 if read_extents(f"/proc/self/fd/{e.qsa_fd}", win, stage[j]) else 4 for j, _d, e in held]
            bad.update({int(d): (int(s), e.qsa_path) for (_j, d, e), s in zip(held, status) if s != 0})
        for idx in _l3_returns.by_request([getattr(e, "whose", None) for _j, _d, e in store]):
            part = [store[i] for i in idx]
            with _l3_returns.to(getattr(part[0][2], "whose", None)):
                got = self.batch_get([self._log_key(PoolName.QSA_INDEXER, e.key) for _, _, e in part],
                                     [stage[j] for j, _, _ in part])
            bad.update({int(d): (4, None) for (_j, d, _e), page in zip(part, got) if page is None})
        if bad and not _again.kept(self, bad, "index"):
            d, (status, _path) = next(iter(bad.items()))
            raise RuntimeError(f"PDFLIP KV-DURCHLAUF QSA READ FAILED: {len(bad)} of {len(ds)} index page(s), first disk page {d} ({str(reg.entry(d).key)[:16]}, status {status})")

    def _extra_page_spec(self, pool_name, host_pool):
        """(numel, dtype) of one flat page of this extra pool -- probed once
        (``get_dummy_flat_data_page`` allocates a pinned page per call)."""
        specs = getattr(self, "_extra_page_specs", None)
        if specs is None:
            specs = self._extra_page_specs = {}
        spec = specs.get(pool_name)
        if spec is None:
            probe = host_pool.get_dummy_flat_data_page()
            spec = specs[pool_name] = (int(probe.numel()), probe.dtype)
        return spec

    def _batch_read_extra(self, pool_name, keys, host_pool, host_indices, page_size, pre, is_ph, is_ar):
        """The extra pools' pages of one prefetch in ONE ``batch_get``.

        NF z30e (ca2a9706ec, boot ...stvsyncbar1dauer09282117): PP0's store
        read is ``kv`` 1-3 ms (the arena addresses the KV pages in place) and
        ``extra`` 35-695 ms, linear in pages (~0.22 ms/page: 1275 pages 301 ms,
        256 pages 55 ms) -- the QSA index sidecar went through ``_read_page``
        one page at a time (window lookup, arena read of one stem, borrowed
        buffer, per-layer setter). ``batch_get`` serves the same pages with
        one arena call per width and one ``pageio.read_pages`` for the rest
        (the KV route since xsn134), into one staging block, then one
        ``set_from_flat_data_pages``. Same stores, same bytes, same misses;
        returns None when there is nothing to batch (the per-key path runs).
        """
        out: List[Optional[bool]] = [None] * len(keys)
        todo = []
        first = host_indices[::page_size].tolist()      # L3-ONE-CALL: torch, too, lets go of the interpreter's lock at every look
        for i, key in enumerate(keys):
            if pre is not None and pre[i] is not None:
                out[i] = pre[i]
                continue
            idx = int(first[i])
            if (callable(is_ph) and is_ph(idx)) or (callable(is_ar) and is_ar(idx)):
                out[i] = False  # a placeholder / arena id is never a copy target
                continue
            todo.append((i, key, idx))
        if len(todo) < 2:
            return None
        numel, dtype = self._extra_page_spec(pool_name, host_pool)
        # zeros, as the per-key path's fresh dummy page: an abstaining
        # window (F14) returns its target unread
        stage = torch.zeros((len(todo), numel), dtype=dtype)
        got = self.batch_get(
            [self._log_key(pool_name, key) for _, key, _ in todo],
            list(stage.unbind(0)),
        )
        ok_rows, ok_idx = [], []
        for j, ((i, key, idx), page) in enumerate(zip(todo, got)):
            out[i] = page is not None
            if page is not None:
                ok_rows.append(j)
                ok_idx.append(idx)
        if ok_idx:
            pages = stage if len(ok_rows) == len(todo) else stage[torch.tensor(ok_rows, dtype=torch.int64)]
            host_pool.set_from_flat_data_pages(ok_idx, pages)
            for (i, key, idx), page in zip(todo, got):
                if page is not None:
                    self._qsa_sidecar_trace("read", pool_name, key, host_pool, idx)
        n = getattr(self, "_1416g_n", 0) + 1
        self._1416g_n = n
        if n <= 8 or n % 256 == 0:
            logger.info(
                "#1416g EXTRA-BATCH-READ pool=%s pages=%d read=%d miss=%d pre=%d (n=%d): one "
                "batch_get + one set_from_flat_data_pages instead of a per-page read",
                str(pool_name), len(keys), len(ok_idx), len(todo) - len(ok_idx),
                sum(1 for v in (pre or ()) if v is not None), n,
            )
        return [bool(v) for v in out]

    def _qsa_sidecar_trace(self, side: str, pool_name, key: str, host_pool, idx: int) -> None:
        """fnFL2x56: the byte content of the index page, per layer
        block, on BOTH sides of the carrier -- `FLLIPER_QSA_SIDECAR_TRACE=N`
        prints the first N pages a process writes or reads. P prints the
        blocks of its own layers (in canonical order), D all twelve; equal
        sums for the same key on both sides prove the carrier, unequal ones
        name the side. Off by default (0)."""
        if str(pool_name) != str(PoolName.QSA_INDEXER):
            return
        try:
            budget = int(os.environ.get("FLLIPER_QSA_SIDECAR_TRACE", "0") or 0)
        except ValueError:
            budget = 0
        if budget <= 0:
            return
        # x57: one budget for both directions let D's own control writes use
        # up the read lines; the budget is PER SIDE.
        counters = getattr(self, "_qsa_trace_n", None)
        if counters is None:
            counters = self._qsa_trace_n = {"write": 0, "read": 0}
        if counters.get(side, 0) >= budget:
            return
        counters[side] = counters.get(side, 0) + 1
        try:
            page = host_pool.get_data_page(idx, flat=True)
            blocks = page.view(torch.uint8).reshape(int(host_pool.layer_num), -1).to(torch.int64)
            sums = blocks.sum(dim=1).tolist()
            head = page.view(torch.uint8)[:8].tolist()
            logger.info(
                "#106T qsa page %s key=%s idx=%d layers=%d block_sums=%s head=%s",
                side, str(key)[:20], int(idx), int(host_pool.layer_num), sums, head,
            )
        except Exception as exc:  # noqa: BLE001 -- an instrument never fails the IO
            logger.info("#106T qsa page %s key=%s idx=%d trace failed: %r", side, str(key)[:20], int(idx), exc)

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, self._read_page)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        """The extra pools (draft pages, mamba blobs) write through
        the same batched path as the KV pages -- boot xsn138 still spent
        the publish sweep's thread in _write_page -> get_data_page -> set,
        one Python canonical write per draft page."""
        results: dict[str, List[bool]] = {}
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            page_size = getattr(host_pool, "page_size", 1) or 1
            expected = len(keys) * page_size
            host_indices = transfer.host_indices
            if host_indices is None or host_indices.numel() != expected:
                logger.error(
                    "_write_page indices length mismatch for %s: expected %s, got %s",
                    transfer.name,
                    expected,
                    host_indices.numel() if host_indices is not None else 0,
                )
                results[transfer.name] = [False] * len(keys)
                continue
            starts = [int(host_indices[i * page_size]) for i in range(len(keys))]
            # K12 (index 72085): a paged mirror has num_host_pages rows; an id
            # past them (an A2 ORPHAN or placeholder KV id the transfer was
            # derived from) is refused by name for this transfer instead of an
            # IndexError in the backup thread.
            _rows = getattr(host_pool, "num_host_pages", None)
            _sps = getattr(host_pool, "slot_page_size", None)
            if isinstance(_rows, int) and isinstance(_sps, int) and _sps > 0:
                _bad = [s_ for s_ in starts if s_ < 0 or s_ // _sps >= _rows]
                if _bad:
                    logger.error(
                        "K12 STORE-WRITE HOST INDEX OUT OF RANGE pool=%s rows=%d first_bad_row=%d "
                        "bad_pages=%d of %d: no page of this transfer is written",
                        transfer.name, _rows, _bad[0] // _sps, len(_bad), len(starts),
                    )
                    results[transfer.name] = [False] * len(keys)
                    continue
            batched = getattr(host_pool, "get_data_pages", None)
            if batched is not None:
                pages = batched(starts)
            else:
                pages = [host_pool.get_data_page(s, flat=True) for s in starts]
            storage_keys = [self._log_key(transfer.name, key) for key in keys]
            results[transfer.name] = self._batch_set_each(storage_keys, pages)
            for key, start, ok in zip(keys, starts, results[transfer.name]):
                if ok:
                    self._qsa_sidecar_trace("write", transfer.name, key, host_pool, start)
        return results

    def capacity_stats(self) -> Optional[dict]:
        stats = self._evictor.stats()
        stats["file_path"] = self.file_path
        return stats

    def resize(
        self,
        *,
        max_size_bytes: Optional[int] = None,
        min_free_bytes: Optional[int] = None,
    ) -> Optional[dict]:
        stats = self._evictor.set_limits(
            max_size_bytes=max_size_bytes, min_free_bytes=min_free_bytes
        )
        stats["file_path"] = self.file_path
        return stats

    def check_disk_space(self, force: bool = False) -> bool:
        """Run the free-space watchdog; False means writes are stopped.

        Called from the storage worker loop so a filesystem that fills up is
        noticed while the backend is idle, not only when the next page happens
        to be written.
        """
        return self._evictor.check_free_space(force=force)

    def _own_suffixes(self) -> Tuple[str, ...]:
        """The ends of the names of every page the servers of this store have made: this group's under the rules of today and before, and what the groups wrote down in it."""
        from flliper.srt.mem_cache.storage.file import own_files

        return (*self._group_scan_suffixes(), *self._old_scan_suffixes(), *self._good_scan_suffixes(True), *own_files.recorded_suffixes(self.file_path))

    def clear(self, force: bool = False) -> bool:
        """Removes every page of this store, and nothing else that lies in its folder (``storage/file/own_files``)."""
        # L3P (review 28.09.): a PERSISTENT store (its launcher identity file is
        # present) is what the next boot reattaches to; one clear wipes every
        # page of this model identity -- the energy planner's cold-prefill flush
        # did exactly that on a measurement server of the same identity. Only an
        # explicit force clears it.
        if not force and os.path.isfile(os.path.join(self.file_path, "L3_IDENTITY.json")):
            logger.error(
                "W166 PdFlipL3ClearRefused: HiCacheFile store %s is the persistent L3 store of "
                "this model identity (L3_IDENTITY.json); a clear would remove every page the "
                "next boot reattaches to. Refused -- clear with force=true "
                "(POST /hicache/storage-backend/clear?force=1) if that is meant.",
                self.file_path,
            )
            return False
        # NF review 2 (L3 evict off-path): no background unlink races this walk (evictor.clear resumes it)
        _pause = getattr(self._evictor, "pause_background_eviction", None)
        if _pause is not None:
            _pause(reason="clear")  # released by evictor.clear()
        _idx = self._l3_index()
        if _idx is not None:
            _idx.clear()  #
        try:
            from flliper.srt.mem_cache.storage.file import own_files

            gone, freed, left = own_files.remove(self.file_path, self._own_suffixes(), page_shard)
            self._evictor.clear(left.bytes)
            if self.metadata_cache is not None:
                self.metadata_cache.clear()
            # PPHASE-GAPS-1024 (review SOLL 1): every file is gone -- the shared record of every arena this backend
            # opened says so too (before, it kept saying "copied": A5 class, and a warm census memo then read the
            # whole arena as secured)
            try:
                from flliper.srt.mem_cache import l3_secured as _l3s

                for _arena in list((getattr(self, "_arenas", None) or {}).values()):
                    if _arena is not None:
                        _l3s.void_all(_arena)
            except Exception as exc:  # noqa: BLE001 -- named; the free decision re-asks the (empty) index anyway
                logger.warning("PPHASE-GAPS-1024 L3SEC-VOID-ALL at clear failed: %r", exc)
            logger.info("Cleared all entries in HiCacheFile storage: %d files, %.1f GB in %s", gone, freed / 1e9, self.file_path)
            if left.files or left.folders:
                logger.warning("HICACHE-CLEAR %s: %s", self.file_path, own_files.say(left))
            return True
        except Exception as e:
            logger.error(f"Failed to clear HiCacheFile storage: {e}")
            return False



def clear_storage(backend, force: bool = False) -> bool:
    """Clear a storage backend; ``force`` reaches a backend whose ``clear``
    takes it (HiCacheFile: a persistent L3 store refuses without it). A backend
    returning None counts as done (the upstream contract)."""
    try:
        ok = backend.clear(force=force)
    except TypeError:
        ok = backend.clear()
    return ok is not False


class FormAWorkerNullStorage(HiCacheStorage):
    """The storage tier of a Form A EXPERT WORKER (fnFL2 v16, 21.09.).

    A worker holds no attention layer, so its KV host pool is 0 bytes/token
    and the canonical page store refuses it a window ("a rank with no bytes
    ... must not take part in the protocol"). It still runs the SAME HiCache
    control path as the attention host: the prefetch progress is MIN-reduced
    over the whole tp group (hiradix_cache._all_reduce_attn_groups falls
    back to tp_group when the attention groups are trivial), so a worker
    without a storage tier would hang the host in that collective, and a
    worker answering "miss" would drag every group decision to zero and
    starve the P->D KV carrier. This backend therefore claims every page
    (the MIN is decided by the host, which holds the bytes), moves nothing,
    and writes nothing -- the store's completeness markers come from the
    ranks that own bytes.
    """

    #: fnFL2x22: in the PACKED claim vote ([claim, -claim] MIN, cache_controller
    #: .encode_claim_vote) "claims every page" is not neutral -- it would set
    #: the group's MAX and the host's anchor-capped claim beside it reads as a
    #: rank disagreement (W-STOP). A tier with no bytes abstains instead.
    abstains_from_claim_vote = True

    def __init__(self, storage_config=None):
        self.storage_config = storage_config
        self.mem_pool_host = None
        self.registered_pools = {}
        self.canonical_kv_page = None
        self.canonical_mamba_blob = None
        self.canonical_draft_page = None

    # --- v1 ---------------------------------------------------------
    def get(self, key, target_location=None, target_sizes=None):
        return target_location

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        if target_locations is not None:
            return list(target_locations)
        return [b""] * len(keys)

    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool:
        return True

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None) -> bool:
        return True

    def exists(self, key: str) -> bool:
        return True

    def batch_exists(self, keys, extra_info=None) -> int:
        return len(keys)

    # --- v2 ---------------------------------------------------------
    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        return PoolTransferResult(
            kv_hit_pages=len(keys),
            extra_pool_hit_pages={
                str(t.name): len(t.keys or []) for t in (pool_transfers or [])
            },
            keys_asked=len(keys),
        )

    def batch_get_v2(self, transfers, extra_info=None):
        return {str(t.name): [True] * len(t.keys or []) for t in transfers}

    def batch_set_v2(self, transfers, extra_info=None):
        return {str(t.name): [True] * len(t.keys or []) for t in transfers}

    # --- housekeeping ------------------------------------------------
    def register_mem_pool_host(self, mem_pool_host):
        self.mem_pool_host = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        self.registered_pools[host_pool_name] = host_pool

    def get_stats(self):
        return None

    def clear(self) -> None:
        return None

    def close(self) -> None:
        return None

    def check_disk_space(self, force: bool = False) -> bool:
        return True


#: L3-FAST (28.09.): parallel page reads on the STORE path (the prefetch aux
#: thread / a fill caller), never in the scheduler's round. pageio releases the
#: GIL once per call, so N calls on N threads read N files at a time -- measured
#: on the 27B store (445k 32-KiB pages, NVMe): 1 call 11.7k pages/s, 8 threads
#: 62k, 16 threads 106k, 32 threads 115k. FLLIPER_HICACHE_L3_READ_THREADS
#: (default 16; 1 = the serial single call as before).
L3_READ_THREADS_ENV = "FLLIPER_HICACHE_L3_READ_THREADS"
L3_READ_THREADS_DEFAULT = 16
L3_PARALLEL_MIN_PAGES = 64
#: STOREREAD-1023 (27B duo boot 15, 1023_114625): the pool path re-entered Python after every 16 pages on each of
#: its 16 threads; beside a busy Python thread every re-entry waits for the GIL. Default ON: the whole batch is read
#: by C threads in ONE ctypes call (``pageio.read_pages_mt``), the caller reports progress <= 10/s and only when the
#: C page counter moved. Probe on a copy of the store (8192 cold pages, one busy Python thread): 381-1188 pages/s
#: (pool path + per-page stat) -> 15.9-23.8k pages/s. "0" = the pool path.
L3_READ_MT_ENV = "FLLIPER_HICACHE_L3_READ_MT"
#: STOREREAD-1023: the fill takes each page's path from its batched C stat instead of one Python os.stat per page
#: (``HiCacheFile._fill_read_paths``). Default ON, "0" = the per-page stat.
L3_FILL_NOSTAT_ENV = "FLLIPER_HICACHE_L3_FILL_NOSTAT"


#: L3-DIRECT (qwen-1225): the store's reads go past the page cache, as the store of the Mistral models reads (pageio.c says why and how). Read at every fill (also in the runtime switch file); "0" = buffered.
L3_READ_DIRECT_ENV = "FLLIPER_HICACHE_L3_READ_DIRECT"


def _env_on(name: str) -> bool:
    return (os.environ.get(name, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def l3_read_mt_on() -> bool:
    return _env_on(L3_READ_MT_ENV)


def l3_read_direct_on() -> bool:
    return _env_on(L3_READ_DIRECT_ENV)


_BUFFERED_N = [0]


def _note_buffered(n: int, of: int, where: str) -> None:
    """L3-DIRECT: reads the filesystem did not give past the page cache. They came the buffered way, their bytes are right; a store that always does this gains nothing here."""
    _BUFFERED_N[0] += 1
    k = _BUFFERED_N[0]
    if k <= 4 or k % 256 == 0:
        logger.warning("L3-DIRECT %d of %d reads of a fill took the page cache: O_DIRECT was refused or ended early on %s (n=%d; %s=0 = every read buffered)", n, of, where, k, L3_READ_DIRECT_ENV)


def fill_read_nostat_on() -> bool:
    return _env_on(L3_FILL_NOSTAT_ENV)


#: WAKEEXT-1023: the write path's recency touch of pages already on disk without a Python stat per page and with
#: one C utime call (``HiCacheFile._touch_present``). Default ON, "0" = ``_existing_path`` + ``os.utime`` per page.
L3_WRITE_NOSTAT_ENV = "FLLIPER_HICACHE_L3_WRITE_NOSTAT"


def write_nostat_on() -> bool:
    return _env_on(L3_WRITE_NOSTAT_ENV)
_l3_pool = None
_l3_pool_n = 0
_l3_pool_lock = threading.Lock()
_read_ring_lock = threading.Lock()


def l3_read_threads() -> int:
    try:
        n = int(os.environ.get(L3_READ_THREADS_ENV, "") or L3_READ_THREADS_DEFAULT)
    except ValueError:
        n = L3_READ_THREADS_DEFAULT
    return max(1, min(64, n))


def _l3_executor(n: int):
    global _l3_pool, _l3_pool_n
    with _l3_pool_lock:
        if _l3_pool is None or _l3_pool_n != n:
            from concurrent.futures import ThreadPoolExecutor

            _l3_pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="l3-read")
            _l3_pool_n = n
        return _l3_pool


#: BS (28.09., 27B rc12z26 P): a page at least this large (the 27B
#: Mamba anchor blob, 78446592 B) is read in pieces of L3_SPLIT_CHUNK_BYTES by
#: the pool -- "L3->L2 fill: 1 of 1 pages ... threads=1 ms=281" was 72 %
#: of that request's read. Desk, same XFS NVMe, cold file, fresh shm target:
#: one pread 52 ms (1.5 GB/s), 8 x 4 MiB 23 ms (3.3 GB/s).
L3_SPLIT_MIN_BYTES = 8 << 20
L3_SPLIT_CHUNK_BYTES = 4 << 20


def _l3_read_split(pio, paths, total_bytes: int, ptrs, k: int, progress=None):
    """Every page of ``paths`` in ``L3_SPLIT_CHUNK_BYTES`` pieces across ``k``
    pool threads, each piece a pread at its offset into the page's own target
    (``ptrs[i] + off``); a page's status is its first failing piece's (the
    size check runs per piece against the whole file)."""
    total = int(total_bytes)
    pieces = [(i, off, min(L3_SPLIT_CHUNK_BYTES, total - off))
              for i in range(len(paths)) for off in range(0, total, L3_SPLIT_CHUNK_BYTES)]
    k = min(k, len(pieces))
    groups = [pieces[g::k] for g in range(k)]

    def one(group):
        # S23: sub-calls of ``L3_TOUCH_PAGES`` pieces, the reader's progress after each (worker thread)
        out = []
        step = max(1, int(L3_TOUCH_PAGES))
        for a in range(0, len(group), step):
            g = group[a:a + step]
            out += list(pio.read_pages([paths[i] for i, _o, _l in g], [total] * len(g),
                                       [((o, l),) for _i, o, l in g],
                                       [int(ptrs[i]) + o for i, o, _l in g], True))
            if progress is not None:
                progress()
        return out

    rc = [0] * len(paths)
    for group, res in zip(groups, _l3_executor(k).map(_l3_returns.carried(one), groups)):
        for (i, _o, _l), r in zip(group, res):
            if r != 0 and rc[i] == 0:
                rc[i] = r
    return rc, k


def _whole_page_io(window, target):
    """The C helper, where ``target`` takes the page whole and in one piece (what a PAGE-SUM can be checked against), else None."""
    from flliper.srt.mem_cache.storage.file.pageio import load as _load_pageio

    total = int(window.total_bytes)
    if tuple(window.extents) != ((0, total),) or target is None or not target.is_contiguous() or int(target.numel()) * int(target.element_size()) != total or target.device.type != "cpu":
        return None
    return _load_pageio()


def _promote(arena, width: int, pages) -> list:
    """Pages just read from the disk, ``[(stem, window, its bytes), ..]``, into the shared arena in one call -> the ones a full arena refused."""
    st = arena.write([p[0] for p in pages], [width] * len(pages), [tuple(p[1].extents) for p in pages], [int(p[2].data_ptr()) for p in pages])
    return [p for p, s in zip(pages, st) if s == 4]


#: L3-DIRECT: from so many pages on a window read is shared out among the C threads
L3_WINDOWS_MIN_PAGES = 8


def _read_windows(pio, paths, totals, extents, ptrs, touch: bool):
    """The canonical windows of one ``batch_get`` -- pages of any widths, each with extents of its own -- on the readers of :func:`l3_read_threads`, past the page cache where that is on. The index pages of a
    conversation that came back were read one behind the other: 1 602 of them and the state took 514 ms, a fifth of the whole read (the Qwen, 24.12.2026). Status per page as ``PageIO.read_pages``."""
    n = len(paths)
    k = min(l3_read_threads(), n)
    if n < L3_WINDOWS_MIN_PAGES or k <= 1 or not l3_read_mt_on() or not getattr(pio, "has_read_mt", False):
        return pio.read_pages(paths, totals, extents, ptrs, touch)
    return pio.read_pages_mt(paths, totals, extents, ptrs, touch, k, direct=l3_read_direct_on())


def _l3_read_mt(pio, paths, total: int, ptrs, k: int, progress=None):
    """STOREREAD-1023: ``l3_read_pages_parallel`` as ONE ``pageio.read_pages_mt`` call -- the same entries (a page,
    or for a page of ``L3_SPLIT_MIN_BYTES`` or more its ``L3_SPLIT_CHUNK_BYTES`` pieces, BS), the same statuses
    (a split page takes its first failing piece's), the same touch; ``(status per page, threads used)``. L3-DIRECT:
    how many of the reads went past the page cache is left in ``_L3_PROGRESS.direct`` as (that many, of so many)."""
    n = len(paths)
    direct, went = l3_read_direct_on(), []
    if total >= L3_SPLIT_MIN_BYTES:
        pieces = [(i, off, min(L3_SPLIT_CHUNK_BYTES, total - off))
                  for i in range(n) for off in range(0, total, L3_SPLIT_CHUNK_BYTES)]
        kk = min(k, len(pieces))
        st = pio.read_pages_mt([paths[i] for i, _o, _l in pieces], [total] * len(pieces),
                               [((o, l),) for _i, o, l in pieces], [int(ptrs[i]) + o for i, o, _l in pieces],
                               True, kk, progress=progress, poll_s=L3_TOUCH_MIN_S, direct=direct, went_direct=went)
        _L3_PROGRESS.direct = (sum(went), len(went))
        rc = [0] * n
        for (i, _o, _l), r in zip(pieces, st):
            if r != 0 and rc[i] == 0:
                rc[i] = r
        return rc, kk
    kk = min(k, n)
    st = pio.read_pages_mt(list(paths), [total] * n, [((0, total),)] * n, list(ptrs), True, kk,
                           progress=progress, poll_s=L3_TOUCH_MIN_S, direct=direct, went_direct=went)
    _L3_PROGRESS.direct = (sum(went), len(went))
    return list(st), kk


#: S23: pages per pageio sub-call of an L3 read. The READING worker thread reports progress after each sub-call
#: (``arena.touch_progress`` of the batch's claims), so the touch grain is one sub-call -- far below the 1 s JOIN-IDLE
#: bound even on a cold disk (metal: 65 pages 1189 ms = 18 ms/page, 16 pages = ~0.3 s) -- while the batch keeps the
#: full parallelism of ``l3_read_pages_parallel`` (no chunk barriers, no serial tail chunk below L3_PARALLEL_MIN_PAGES).
L3_TOUCH_PAGES = 16
#: L3TOUCH-1021: the reader moves its claims' progress clock at most this often (JOIN-IDLE bound 1 s)
L3_TOUCH_MIN_S = 0.1
_L3_PROGRESS = threading.local()    # the caller's progress callback, read by ``l3_read_pages_parallel`` in the caller thread


def l3_read_pages_parallel(pio, paths, total_bytes: int, ptrs, threads: Optional[int] = None):
    """``(status per page, threads used)`` -- the pages read into ``ptrs``
    split across ``threads`` concurrent pageio calls (strided, so every call
    gets a spread of the batch); status as ``PageIO.read_pages``. A page of
    ``L3_SPLIT_MIN_BYTES`` or more is itself read in pieces (BS)."""
    n = len(paths)
    k = l3_read_threads() if threads is None else max(1, int(threads))
    ext = ((0, int(total_bytes)),)
    progress = getattr(_L3_PROGRESS, "cb", None)     # S23: set by ``_l3_read_with_progress`` for this call only
    step = max(1, int(L3_TOUCH_PAGES))
    if k > 1 and n and l3_read_mt_on() and getattr(pio, "has_read_mt", False):
        return _l3_read_mt(pio, paths, int(total_bytes), ptrs, k, progress)
    if k > 1 and n and int(total_bytes) >= L3_SPLIT_MIN_BYTES:
        return _l3_read_split(pio, paths, total_bytes, ptrs, k, progress)
    if k <= 1 or n < L3_PARALLEL_MIN_PAGES:
        if progress is None or n <= step:
            return pio.read_pages(paths, [int(total_bytes)] * n, [ext] * n, ptrs, True), 1
        rc1 = []
        for a in range(0, n, step):
            m = len(paths[a:a + step])
            rc1 += list(pio.read_pages(paths[a:a + step], [int(total_bytes)] * m, [ext] * m, ptrs[a:a + step], True))
            progress()
        return rc1, 1
    k = min(k, n)
    groups = [list(range(g, n, k)) for g in range(k)]

    def one(idx):
        if progress is None:
            return pio.read_pages([paths[i] for i in idx], [int(total_bytes)] * len(idx),
                                  [ext] * len(idx), [ptrs[i] for i in idx], True)
        out = []
        for a in range(0, len(idx), step):       # S23: the worker thread reports progress after each sub-call
            sub = idx[a:a + step]
            out += list(pio.read_pages([paths[i] for i in sub], [int(total_bytes)] * len(sub),
                                       [ext] * len(sub), [ptrs[i] for i in sub], True))
            progress()
        return out

    rc = [4] * n
    for idx, res in zip(groups, _l3_executor(k).map(_l3_returns.carried(one), groups)):
        for i, r in zip(idx, res):
            rc[i] = r
    return rc, k
